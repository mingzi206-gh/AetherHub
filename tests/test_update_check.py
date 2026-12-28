"""Unit and integration tests for non-blocking update check, UI/API surfacing, MCP status, and explicit `aetherhub upgrade`."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from aiohttp.test_utils import TestClient, TestServer

import aetherhub_paths
import app as backend_app
from bootstrap import configuration
from compute import update_check
import desktop
import mcp_server


class TestUpdateCheckCore(unittest.TestCase):
    def setUp(self):
        update_check.clear_memory_cache()

    def tearDown(self):
        update_check.clear_memory_cache()

    def test_parse_version_and_is_newer_filters_prereleases(self):
        self.assertEqual(update_check.parse_version('0.4.1'), (0, 4, 1, 1, 0))
        self.assertEqual(update_check.parse_version('v1.2.3'), (1, 2, 3, 1, 0))
        self.assertEqual(update_check.parse_version('0.5.0rc1'), (0, 5, 0, 0, 1))
        self.assertIsNone(update_check.parse_version('not-a-version'))

        self.assertTrue(update_check.is_newer_version('0.4.2', '0.4.1'))
        self.assertTrue(update_check.is_newer_version('1.0.0', '0.9.9'))
        self.assertFalse(update_check.is_newer_version('0.4.1', '0.4.1'))
        self.assertFalse(update_check.is_newer_version('0.4.0', '0.4.1'))
        # Stable install should not be nagged by prerelease
        self.assertFalse(update_check.is_newer_version('0.5.0rc1', '0.4.1'))
        # Prerelease install can upgrade to final or newer prerelease
        self.assertTrue(update_check.is_newer_version('0.5.0', '0.5.0rc1'))
        self.assertTrue(update_check.is_newer_version('0.5.0rc2', '0.5.0rc1'))

    def test_detect_install_mode_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            git_dir = base / 'repo'
            (git_dir / '.git').mkdir(parents=True)
            portable_dir = base / 'portable'
            portable_dir.mkdir(parents=True)
            (portable_dir / 'model-manifests.json').write_text('{}', encoding='utf8')
            site_dir = base / 'venv' / 'lib' / 'python3.12' / 'site-packages' / 'aetherhub'
            site_dir.mkdir(parents=True)

            # uvx transient cache path
            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=True):
                self.assertEqual(
                    update_check.detect_install_mode(code_root=site_dir, executable='/home/u/.cache/uv/archive-v0/abc/bin/python'),
                    'uvx',
                )
            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=False):
                self.assertEqual(
                    update_check.detect_install_mode(code_root=site_dir, executable='/home/u/.local/share/uv/tools/aetherhub/bin/python'),
                    'uv_tool',
                )
                self.assertEqual(
                    update_check.detect_install_mode(code_root=site_dir, executable=r'C:\Users\u\AppData\Roaming\uv\tools\aetherhub\Scripts\python.exe'),
                    'uv_tool',
                )
                self.assertEqual(
                    update_check.detect_install_mode(code_root=site_dir, executable='/usr/bin/python3'),
                    'pip',
                )
                self.assertEqual(
                    update_check.detect_install_mode(code_root=git_dir, executable='/usr/bin/python3'),
                    'git_checkout',
                )
                self.assertEqual(
                    update_check.detect_install_mode(code_root=portable_dir, executable='/usr/bin/python3'),
                    'portable_zip',
                )

    def test_24h_cache_and_force_refresh_and_opt_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            calls = {'n': 0}

            def fake_fetch():
                calls['n'] += 1
                return (f'0.5.{calls["n"]}', f'https://github.com/mingzi206-gh/AetherHub/releases/tag/v0.5.{calls["n"]}', 'pypi')

            # Before first check: cached_update_status performs ZERO network I/O
            cold = update_check.cached_update_status(data_dir, current_version='0.4.1', env={})
            self.assertEqual(calls['n'], 0)
            self.assertFalse(cold['update_available'])
            self.assertEqual(cold['latest_version'], '')

            t0 = 1_800_000_000.0
            first = update_check.check_for_updates(data_dir, fetch_fn=fake_fetch, current_version='0.4.1', now=t0, env={})
            self.assertEqual(calls['n'], 1)
            self.assertTrue(first['update_available'])
            self.assertEqual(first['latest_version'], '0.5.1')
            self.assertTrue((data_dir / 'private' / 'update-check.json').is_file())

            # Within 24h TTL: cache hit (even after memory cache cleared -> reads disk cache)
            update_check.clear_memory_cache()
            second = update_check.check_for_updates(data_dir, fetch_fn=fake_fetch, current_version='0.4.1', now=t0 + 3600, env={})
            self.assertEqual(calls['n'], 1)
            self.assertEqual(second['latest_version'], '0.5.1')

            # Force refresh bypasses TTL
            forced = update_check.check_for_updates(data_dir, force=True, fetch_fn=fake_fetch, current_version='0.4.1', now=t0 + 3601, env={})
            self.assertEqual(calls['n'], 2)
            self.assertEqual(forced['latest_version'], '0.5.2')

            # After 24h TTL expires: fetches again (forced updated checked_at to t0 + 3601)
            expired = update_check.check_for_updates(data_dir, fetch_fn=fake_fetch, current_version='0.4.1', now=t0 + 95000, env={})
            self.assertEqual(calls['n'], 3)
            self.assertEqual(expired['latest_version'], '0.5.3')

            # Opt-out via env var or config
            opt_env = update_check.check_for_updates(
                data_dir,
                force=True,
                fetch_fn=fake_fetch,
                current_version='0.4.1',
                env={'AETHERHUB_DISABLE_UPDATE_CHECK': '1'},
            )
            self.assertTrue(opt_env['disabled'])
            self.assertFalse(opt_env['update_available'])
            self.assertEqual(calls['n'], 3)

            opt_cfg = update_check.cached_update_status(data_dir, config={'disable_update_check': True}, current_version='0.4.1', env={})
            self.assertTrue(opt_cfg['disabled'])
            self.assertFalse(opt_cfg['update_available'])

            # Cancelled check must never write to disk (prevents tempdir cleanup race on app teardown)
            import threading
            cancel_dir = Path(tmp) / 'cancelled_app'
            cancel_dir.mkdir(parents=True)
            ev = threading.Event()
            ev.set()
            update_check.check_for_updates(
                cancel_dir,
                force=True,
                fetch_fn=fake_fetch,
                current_version='0.4.1',
                now=t0 + 100000,
                env={},
                cancel_event=ev,
            )
            self.assertFalse((cancel_dir / 'private' / 'update-check.json').exists())

    def test_fetch_latest_version_pypi_primary_and_github_fallback(self):
        class _Resp:
            def __init__(self, status_code, payload):
                self.status_code = status_code
                self._payload = payload

            def json(self):
                return self._payload

        class _Client:
            def __init__(self, responses):
                self._responses = list(responses)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def get(self, url, **_kwargs):
                nxt = self._responses.pop(0)
                if isinstance(nxt, Exception):
                    raise nxt
                return nxt

        # PyPI primary succeeds
        with mock.patch('gateway.session', return_value=_Client([_Resp(200, {'info': {'version': '0.4.9'}})])):
            ver, url, src = update_check.fetch_latest_version(timeout=1.0)
            self.assertEqual(ver, '0.4.9')
            self.assertEqual(src, 'pypi')
            self.assertEqual(url, 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v0.4.9')

        # PyPI fails -> GitHub Releases fallback succeeds
        with mock.patch(
            'gateway.session',
            return_value=_Client([
                ConnectionError('offline pypi'),
                _Resp(200, {'tag_name': 'v0.4.8', 'html_url': 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v0.4.8'}),
            ]),
        ):
            ver, url, src = update_check.fetch_latest_version(timeout=1.0)
            self.assertEqual(ver, '0.4.8')
            self.assertEqual(src, 'github')
            self.assertIn('/v0.4.8', url)

        # Offline silence in check_for_updates: preserves no crash and surfaces error cleanly
        with tempfile.TemporaryDirectory() as tmp:
            res = update_check.check_for_updates(
                Path(tmp),
                force=True,
                fetch_fn=lambda: (_ for _ in ()).throw(RuntimeError('network unreachable')),
                current_version='0.4.1',
                env={},
            )
            self.assertFalse(res['update_available'])
            self.assertIn('network unreachable', res['error'])

    def test_run_explicit_upgrade_guardrails_and_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            site_dir = data_dir / 'site-packages' / 'aetherhub'
            site_dir.mkdir(parents=True)
            portable_dir = data_dir / 'portable'
            portable_dir.mkdir(parents=True)
            (portable_dir / 'model-manifests.json').write_text('{}', encoding='utf8')

            fetch_new = lambda: ('0.5.0', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v0.5.0', 'pypi')
            fetch_same = lambda: ('0.4.1', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v0.4.1', 'pypi')

            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=False):
                # 1. Already up to date
                r_same = update_check.run_explicit_upgrade(
                    data_dir,
                    fetch_fn=fetch_same,
                    code_root=site_dir,
                    executable='/usr/bin/python3',
                    current_version='0.4.1',
                    env={},
                )
                self.assertTrue(r_same['ok'])
                self.assertEqual(r_same['status'], 'up_to_date')

                # 2. Check only
                r_chk = update_check.run_explicit_upgrade(
                    data_dir,
                    check_only=True,
                    fetch_fn=fetch_new,
                    code_root=site_dir,
                    executable='/usr/bin/python3',
                    current_version='0.4.1',
                    env={},
                )
                self.assertTrue(r_chk['ok'])
                self.assertEqual(r_chk['status'], 'update_available')

                # 3. Refuses while active workloads are running
                r_busy = update_check.run_explicit_upgrade(
                    data_dir,
                    active_work=['service:Qwen3.5-4B (colab)'],
                    fetch_fn=fetch_new,
                    code_root=site_dir,
                    executable='/usr/bin/python3',
                    current_version='0.4.1',
                    env={},
                )
                self.assertFalse(r_busy['ok'])
                self.assertEqual(r_busy['status'], 'busy')
                self.assertIn('service:Qwen3.5-4B (colab)', r_busy['active_work'])

                # 4. --force overrides busy guardrail and runs pip upgrade
                ran_cmds: list[list[str]] = []

                def fake_runner(argv):
                    ran_cmds.append(list(argv))
                    return subprocess.CompletedProcess(argv, 0, stdout='Successfully installed aetherhub-0.5.0', stderr='')

                r_pip = update_check.run_explicit_upgrade(
                    data_dir,
                    force=True,
                    active_work=['service:Qwen3.5-4B (colab)'],
                    runner=fake_runner,
                    fetch_fn=fetch_new,
                    code_root=site_dir,
                    executable='/opt/venv/bin/python',
                    current_version='0.4.1',
                    env={},
                )
                self.assertTrue(r_pip['ok'])
                self.assertEqual(r_pip['status'], 'upgraded')
                self.assertEqual(ran_cmds[-1], ['/opt/venv/bin/python', '-m', 'pip', 'install', '-U', 'aetherhub'])

                # 5. uv_tool runs `uv tool upgrade aetherhub`
                r_uv = update_check.run_explicit_upgrade(
                    data_dir,
                    runner=fake_runner,
                    which_fn=lambda name: '/usr/local/bin/uv' if name == 'uv' else None,
                    fetch_fn=fetch_new,
                    code_root=site_dir,
                    executable='/home/u/.local/share/uv/tools/aetherhub/bin/python',
                    current_version='0.4.1',
                    env={},
                )
                self.assertTrue(r_uv['ok'])
                self.assertEqual(r_uv['status'], 'upgraded')
                self.assertEqual(ran_cmds[-1], ['/usr/local/bin/uv', 'tool', 'upgrade', 'aetherhub'])

                # 6. Portable ZIP returns manual_required with safe data-preservation note
                r_zip = update_check.run_explicit_upgrade(
                    data_dir,
                    fetch_fn=fetch_new,
                    code_root=portable_dir,
                    executable='/usr/bin/python3',
                    current_version='0.4.1',
                    env={},
                )
                self.assertTrue(r_zip['ok'])
                self.assertEqual(r_zip['status'], 'manual_required')
                self.assertIn('private/', r_zip['message'])


class TestUpdateCheckIntegration(unittest.TestCase):
    def setUp(self):
        update_check.clear_memory_cache()

    def tearDown(self):
        update_check.clear_memory_cache()

    def test_app_state_and_update_status_endpoints(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                cfg = configuration(data_dir)
                with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}, clear=False):
                    app = backend_app.create_app(cfg)
                    host_headers = {'Host': f"127.0.0.1:{cfg['port']}"}
                    async with TestClient(TestServer(app)) as client:
                        # /api/state exposes cached update object without hitting network
                        with mock.patch('compute.update_check.fetch_latest_version', side_effect=AssertionError('must not call network')):
                            r_state = await client.get('/api/state', headers=host_headers)
                            self.assertEqual(r_state.status, 200)
                            body = await r_state.json()
                            self.assertEqual(body['app_version'], aetherhub_paths.APP_VERSION)
                            self.assertIn('update', body)
                            self.assertEqual(body['update']['current_version'], aetherhub_paths.APP_VERSION)
                            self.assertFalse(body['update']['update_available'])

                            r_cached = await client.get('/api/update/status', headers=host_headers)
                            self.assertEqual(r_cached.status, 200)
                            cached_body = await r_cached.json()
                            self.assertEqual(cached_body['current_version'], aetherhub_paths.APP_VERSION)

                        # /api/update/status?refresh=1 performs forced check and updates subsequent /api/state
                        with mock.patch(
                            'compute.update_check.fetch_latest_version',
                            return_value=('9.9.9', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v9.9.9', 'pypi'),
                        ):
                            r_ref = await client.get('/api/update/status?refresh=1', headers=host_headers)
                            self.assertEqual(r_ref.status, 200)
                            ref_body = await r_ref.json()
                            self.assertTrue(ref_body['update_available'])
                            self.assertEqual(ref_body['latest_version'], '9.9.9')

                        r_state2 = await client.get('/api/state', headers=host_headers)
                        body2 = await r_state2.json()
                        self.assertTrue(body2['update']['update_available'])
                        self.assertEqual(body2['update']['latest_version'], '9.9.9')

        asyncio.run(_run())

    def test_cli_doctor_and_upgrade_and_mcp_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            # Pre-seed disk cache with a newer release
            update_check.check_for_updates(
                data_dir,
                force=True,
                fetch_fn=lambda: ('9.9.9', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v9.9.9', 'pypi'),
                now=time.time(),
                env={},
            )

            # 1. `aetherhub doctor --json` surfaces `update`
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = desktop.main(['doctor', '--home', str(data_dir), '--port', '18996', '--json'])
            self.assertEqual(rc, 0)
            doc = json.loads(buf.getvalue())
            self.assertIn('update', doc)
            self.assertTrue(doc['update']['update_available'])
            self.assertEqual(doc['update']['latest_version'], '9.9.9')

            # 2. `aetherhub upgrade --check --json` works cleanly with mocked fetch
            buf2 = io.StringIO()
            with mock.patch(
                'compute.update_check.fetch_latest_version',
                return_value=('9.9.9', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v9.9.9', 'pypi'),
            ):
                with redirect_stdout(buf2):
                    rc2 = desktop.main(['upgrade', '--check', '--home', str(data_dir), '--port', '18996', '--json'])
            self.assertEqual(rc2, 0)
            upg = json.loads(buf2.getvalue())
            self.assertTrue(upg['ok'])
            self.assertEqual(upg['status'], 'update_available')
            self.assertEqual(upg['update']['latest_version'], '9.9.9')

            # 3. MCP `aetherhub_status` surfaces compact `update`
            fake_client = mock.MagicMock()
            fake_client.get.return_value = {
                'app_version': aetherhub_paths.APP_VERSION,
                'update': {
                    'current_version': aetherhub_paths.APP_VERSION,
                    'latest_version': '9.9.9',
                    'update_available': True,
                    'install_mode': 'uv_tool',
                    'upgrade_command': 'uv tool upgrade aetherhub',
                    'release_url': 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v9.9.9',
                },
                'gateway': {'base_url': 'http://127.0.0.1:18090/v1', 'active_count': 0, 'healthy_count': 0},
                'release': {'batches': []},
                'health': {'services': {}},
                'alerts': [],
            }
            srv = mcp_server.AetherHubMcpServer(fake_client)
            status_out = srv._tool_status({})
            self.assertEqual(status_out['app_version'], aetherhub_paths.APP_VERSION)
            self.assertTrue(status_out['update']['update_available'])
            self.assertEqual(status_out['update']['latest_version'], '9.9.9')
            self.assertEqual(status_out['update']['upgrade_command'], 'uv tool upgrade aetherhub')


class TestOneClickAutoUpdate(unittest.TestCase):
    def setUp(self):
        update_check.clear_memory_cache()

    def tearDown(self):
        update_check.clear_memory_cache()

    def test_start_in_app_update_all_install_modes_and_git_dirty_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data_dir = base / 'data'
            data_dir.mkdir()
            site_dir = base / 'venv' / 'lib' / 'python3.12' / 'site-packages' / 'aetherhub'
            site_dir.mkdir(parents=True)
            git_dir = base / 'repo'
            (git_dir / '.git').mkdir(parents=True)

            fetch_new = lambda: ('0.5.0', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v0.5.0', 'pypi')
            spawned: list[list[str]] = []

            def fake_spawn(argv):
                spawned.append(list(argv))

            def fake_which(name):
                return f'/usr/local/bin/{name}' if name in {'uv', 'uvx', 'git'} else None

            # 1. uv_tool mode
            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=False):
                r_uv = update_check.start_in_app_update(
                    data_dir,
                    fetch_fn=fetch_new,
                    which_fn=fake_which,
                    spawn_fn=fake_spawn,
                    code_root=site_dir,
                    executable='/home/u/.local/share/uv/tools/aetherhub/bin/python',
                    current_version='0.4.3',
                    parent_pid=12345,
                    headless=False,
                    env={},
                )
            self.assertTrue(r_uv['ok'])
            self.assertEqual(r_uv['status'], 'updating')
            self.assertEqual(r_uv['install_mode'], 'uv_tool')
            self.assertTrue(r_uv['will_restart'])
            script_text = Path(r_uv['updater_script']).read_text(encoding='utf-8')
            self.assertIn('/usr/local/bin/uv', script_text)
            self.assertIn('tool', script_text)
            self.assertIn('upgrade', script_text)

            # 2. pip mode
            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=False):
                r_pip = update_check.start_in_app_update(
                    data_dir,
                    fetch_fn=fetch_new,
                    which_fn=fake_which,
                    spawn_fn=fake_spawn,
                    code_root=site_dir,
                    executable='/opt/venv/bin/python',
                    current_version='0.4.3',
                    parent_pid=12345,
                    headless=True,
                    env={},
                )
            self.assertTrue(r_pip['ok'])
            self.assertEqual(r_pip['install_mode'], 'pip')
            pip_script = Path(r_pip['updater_script']).read_text(encoding='utf-8')
            self.assertIn('pip', pip_script)
            self.assertIn('serve', pip_script)

            # 3. uvx mode
            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=True):
                r_uvx = update_check.start_in_app_update(
                    data_dir,
                    fetch_fn=fetch_new,
                    which_fn=fake_which,
                    spawn_fn=fake_spawn,
                    code_root=site_dir,
                    executable='/home/u/.cache/uv/archive-v0/x/bin/python',
                    current_version='0.4.3',
                    parent_pid=12345,
                    headless=False,
                    env={},
                )
            self.assertTrue(r_uvx['ok'])
            self.assertEqual(r_uvx['install_mode'], 'uvx')
            uvx_script = Path(r_uvx['updater_script']).read_text(encoding='utf-8')
            self.assertIn('--refresh', uvx_script)

            # 4. git_checkout dirty worktree refuses safely without spawning anything
            spawn_before = len(spawned)
            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=False):
                r_dirty = update_check.start_in_app_update(
                    data_dir,
                    fetch_fn=fetch_new,
                    which_fn=fake_which,
                    spawn_fn=fake_spawn,
                    git_dirty_fn=lambda _p: (True, ' M app.py'),
                    code_root=git_dir,
                    executable='/usr/bin/python3',
                    current_version='0.4.3',
                    parent_pid=12345,
                    env={},
                )
            self.assertFalse(r_dirty['ok'])
            self.assertEqual(r_dirty['status'], 'dirty_git_worktree')
            self.assertEqual(len(spawned), spawn_before)

            # 5. git_checkout clean worktree runs `git pull --ff-only`
            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=False):
                r_clean = update_check.start_in_app_update(
                    data_dir,
                    fetch_fn=fetch_new,
                    which_fn=fake_which,
                    spawn_fn=fake_spawn,
                    git_dirty_fn=lambda _p: (False, ''),
                    code_root=git_dir,
                    executable='/usr/bin/python3',
                    current_version='0.4.3',
                    parent_pid=12345,
                    headless=False,
                    env={},
                )
            self.assertTrue(r_clean['ok'])
            self.assertEqual(r_clean['install_mode'], 'git_checkout')
            git_script = Path(r_clean['updater_script']).read_text(encoding='utf-8')
            self.assertIn('--ff-only', git_script)

    def test_portable_zip_sha256_zipslip_deps_and_live_overlay_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            portable = base / 'portable'
            portable.mkdir()
            (portable / 'app.py').write_text('# old app 0.4.3\n', encoding='utf-8')
            (portable / 'web').mkdir()
            (portable / 'web' / 'index.html').write_text('<h1>old</h1>', encoding='utf-8')
            (portable / 'pyproject.toml').write_text(
                '[project]\nname = "aetherhub"\nversion = "0.4.3"\ndependencies = ["aiohttp>=3.11", "requests>=2.32"]\n',
                encoding='utf-8',
            )
            (portable / 'private').mkdir()
            (portable / 'private' / 'user-state.json').write_text('{"keep": true}', encoding='utf-8')
            (portable / 'config.json').write_text('{"port": 18090}', encoding='utf-8')
            (portable / 'runtime').mkdir()
            (portable / 'runtime' / 'sentinel.txt').write_text('embedded-runtime-v1', encoding='utf-8')

            def _make_zip(dest: Path, entries: dict[str, bytes], *, symlink_name: str | None = None) -> str:
                with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
                    for rel, content in entries.items():
                        zf.writestr(rel, content)
                    if symlink_name:
                        zi = zipfile.ZipInfo(symlink_name)
                        zi.external_attr = (0o120777 << 16)
                        zf.writestr(zi, b'/etc/passwd')
                return hashlib.sha256(dest.read_bytes()).hexdigest()

            # A. Reject SHA256 mismatch fail-closed
            good_src = base / 'good.zip'
            good_sha = _make_zip(
                good_src,
                {
                    'AetherHub-v0.5.0-Windows-Lite/app.py': b'# new app 0.5.0\n',
                    'AetherHub-v0.5.0-Windows-Lite/web/index.html': b'<h1>v0.5.0</h1>',
                    'AetherHub-v0.5.0-Windows-Lite/pyproject.toml': (
                        b'[project]\nname = "aetherhub"\nversion = "0.5.0"\ndependencies = ["aiohttp>=3.11", "requests>=2.32"]\n'
                    ),
                    # Attempt to overwrite preserved user files (updater MUST skip these!)
                    'AetherHub-v0.5.0-Windows-Lite/private/user-state.json': b'{"keep": false}',
                    'AetherHub-v0.5.0-Windows-Lite/config.json': b'{"port": 9999}',
                    'AetherHub-v0.5.0-Windows-Lite/runtime/sentinel.txt': b'clobbered',
                },
            )

            def dl_bad_sha(url: str, dest: Path) -> None:
                if url.endswith('SHA256SUMS.txt'):
                    dest.write_text(('0' * 64) + '  AetherHub-v0.5.0-Windows-Lite.zip\n', encoding='utf-8')
                else:
                    dest.write_bytes(good_src.read_bytes())

            with self.assertRaisesRegex(RuntimeError, 'SHA256_MISMATCH'):
                update_check._stage_portable_archive(
                    portable,
                    '0.5.0',
                    code_root=portable,
                    platform_name='win32',
                    download_fn=dl_bad_sha,
                )

            # B. Reject ZipSlip traversal
            slip_src = base / 'slip.zip'
            slip_sha = _make_zip(slip_src, {'../outside.txt': b'evil'})

            def dl_slip(url: str, dest: Path) -> None:
                if url.endswith('SHA256SUMS.txt'):
                    dest.write_text(f'{slip_sha}  AetherHub-v0.5.0-Windows-Lite.zip\n', encoding='utf-8')
                else:
                    dest.write_bytes(slip_src.read_bytes())

            with self.assertRaisesRegex(RuntimeError, 'UNSAFE_ARCHIVE_ENTRY'):
                update_check._stage_portable_archive(
                    portable,
                    '0.5.0',
                    code_root=portable,
                    platform_name='win32',
                    download_fn=dl_slip,
                )

            # C. Reject symlink entries
            sym_src = base / 'sym.zip'
            sym_sha = _make_zip(sym_src, {'app.py': b'x'}, symlink_name='evil_link')

            def dl_sym(url: str, dest: Path) -> None:
                if url.endswith('SHA256SUMS.txt'):
                    dest.write_text(f'{sym_sha}  AetherHub-v0.5.0-Windows-Lite.zip\n', encoding='utf-8')
                else:
                    dest.write_bytes(sym_src.read_bytes())

            with self.assertRaisesRegex(RuntimeError, 'UNSAFE_ARCHIVE_ENTRY'):
                update_check._stage_portable_archive(
                    portable,
                    '0.5.0',
                    code_root=portable,
                    platform_name='win32',
                    download_fn=dl_sym,
                )

            # D. Reject new required dependencies in pyproject.toml
            dep_src = base / 'dep.zip'
            dep_sha = _make_zip(
                dep_src,
                {
                    'AetherHub-v0.5.0-Windows-Lite/app.py': b'# 0.5.0\n',
                    'AetherHub-v0.5.0-Windows-Lite/pyproject.toml': (
                        b'[project]\nname = "aetherhub"\nversion = "0.5.0"\n'
                        b'dependencies = ["aiohttp>=3.11", "requests>=2.32", "new_magic_pkg>=1.0"]\n'
                    ),
                },
            )

            def dl_new_dep(url: str, dest: Path) -> None:
                if url.endswith('SHA256SUMS.txt'):
                    dest.write_text(f'{dep_sha}  AetherHub-v0.5.0-Windows-Lite.zip\n', encoding='utf-8')
                else:
                    dest.write_bytes(dep_src.read_bytes())

            with mock.patch('agent_bridge._is_transient_uvx_env', return_value=False):
                r_dep = update_check.start_in_app_update(
                    portable,
                    fetch_fn=lambda: ('0.5.0', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v0.5.0', 'pypi'),
                    stage_portable_fn=lambda d, v, c: update_check._stage_portable_archive(
                        d, v, code_root=c, platform_name='win32', download_fn=dl_new_dep
                    ),
                    code_root=portable,
                    executable=sys.executable,
                    current_version='0.4.3',
                    platform_name='win32',
                    env={},
                )
            self.assertFalse(r_dep['ok'])
            self.assertEqual(r_dep['status'], 'deps_changed')
            self.assertIn('new-magic-pkg', r_dep['added_dependencies'])

            # E. Valid SHA256 staging + REAL execution of generated detached updater script!
            def dl_good(url: str, dest: Path) -> None:
                if url.endswith('SHA256SUMS.txt'):
                    dest.write_text(f'{good_sha}  AetherHub-v0.5.0-Windows-Lite.zip\n', encoding='utf-8')
                else:
                    dest.write_bytes(good_src.read_bytes())

            staged_arc, staged_kind, strip_pref = update_check._stage_portable_archive(
                portable,
                '0.5.0',
                code_root=portable,
                platform_name='win32',
                download_fn=dl_good,
            )
            self.assertEqual(staged_kind, 'zip')
            self.assertEqual(strip_pref, 'AetherHub-v0.5.0-Windows-Lite')

            script_path = update_check._write_detached_updater_script(
                portable,
                {
                    'parent_pid': 0,
                    'install_mode': 'portable_zip',
                    'target_version': '0.5.0',
                    'data_dir': str(portable),
                    'code_root': str(portable),
                    'upgrade_argv': [],
                    'upgrade_cwd': str(portable),
                    'portable_archive': str(staged_arc),
                    'portable_kind': staged_kind,
                    'portable_strip_prefix': strip_pref,
                    'preserve_top_names': sorted(update_check.PORTABLE_PRESERVE_TOP_NAMES),
                    'relaunch_argv': [],
                    'fallback_relaunch_argv': [],
                    'relaunch_cwd': str(portable),
                    'relaunch_fallback_bin': '',
                    'headless': True,
                    'log_path': str(portable / 'logs' / 'updater.log'),
                    'staging_dir': str(staged_arc.parent),
                },
            )
            env_child = os.environ.copy()
            env_child['AETHERHUB_UPDATER_NO_DIALOG'] = '1'
            proc = subprocess.run([sys.executable, str(script_path)], capture_output=True, text=True, env=env_child, timeout=20)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            # Updated code & web files
            self.assertEqual((portable / 'app.py').read_text(encoding='utf-8'), '# new app 0.5.0\n')
            self.assertEqual((portable / 'web' / 'index.html').read_text(encoding='utf-8'), '<h1>v0.5.0</h1>')
            # Preserved private/, config.json, runtime/ untouched
            self.assertEqual((portable / 'private' / 'user-state.json').read_text(encoding='utf-8'), '{"keep": true}')
            self.assertEqual((portable / 'config.json').read_text(encoding='utf-8'), '{"port": 18090}')
            self.assertEqual((portable / 'runtime' / 'sentinel.txt').read_text(encoding='utf-8'), 'embedded-runtime-v1')
            # Staging cleaned up & script self-deleted & log written
            self.assertFalse(staged_arc.parent.exists())
            self.assertFalse(script_path.exists())
            self.assertIn('Upgrade step succeeded.', (portable / 'logs' / 'updater.log').read_text(encoding='utf-8'))

    def test_update_apply_http_endpoint_security_busy_guard_and_shutdown_hook(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                data_dir = Path(tmp)
                cfg = configuration(data_dir)
                shutdown_called = {'count': 0}

                def on_shutdown():
                    shutdown_called['count'] += 1

                with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}, clear=False):
                    app = backend_app.create_app(cfg)
                    app[backend_app.SHUTDOWN_HOOK_KEY] = on_shutdown
                    host_hdr = f"127.0.0.1:{cfg['port']}"
                    async with TestClient(TestServer(app)) as client:
                        state_resp = await client.get('/api/state', headers={'Host': host_hdr})
                        self.assertEqual(state_resp.status, 200)
                        csrf = (await state_resp.json())['csrf']
                        auth_headers = {
                            'Host': host_hdr,
                            'Origin': f'http://{host_hdr}',
                            'X-Workbench-Token': csrf,
                        }

                        # 1. Proxy-forwarded request rejected with 403
                        r_proxy = await client.post(
                            '/api/update/apply',
                            headers={**auth_headers, 'X-Forwarded-For': '203.0.113.10'},
                            json={'force': False},
                        )
                        self.assertEqual(r_proxy.status, 403)
                        self.assertEqual(shutdown_called['count'], 0)

                        # 2. Non-boolean `force` rejected with 400
                        r_bad = await client.post(
                            '/api/update/apply',
                            headers=auth_headers,
                            json={'force': 'yes'},
                        )
                        self.assertEqual(r_bad.status, 400)

                        # 3. Active Colab queue triggers 409 busy guardrail without triggering shutdown
                        fake_fetch = lambda **_kw: ('9.9.9', 'https://github.com/mingzi206-gh/AetherHub/releases/tag/v9.9.9', 'pypi')
                        with mock.patch.object(app[backend_app.COLAB_QUEUE_KEY], 'status', return_value={'running': True}), \
                             mock.patch('compute.update_check.fetch_latest_version', side_effect=fake_fetch):
                            r_busy = await client.post(
                                '/api/update/apply',
                                headers=auth_headers,
                                json={'force': False},
                            )
                            self.assertEqual(r_busy.status, 409)
                            busy_body = await r_busy.json()
                            self.assertEqual(busy_body['status'], 'busy')
                            self.assertIn('colab_queue:active', busy_body['active_work'])
                            self.assertEqual(shutdown_called['count'], 0)

                        # 4. Idle (or force=True) returns 200 updating and invokes graceful shutdown hook
                        fake_ok = {
                            'ok': True,
                            'status': 'updating',
                            'current_version': aetherhub_paths.APP_VERSION,
                            'target_version': '9.9.9',
                            'install_mode': 'uv_tool',
                            'will_restart': True,
                            'message': 'updating',
                        }
                        with mock.patch('compute.update_check.start_in_app_update', return_value=fake_ok) as m_start:
                            r_ok = await client.post(
                                '/api/update/apply',
                                headers=auth_headers,
                                json={'force': True},
                            )
                            self.assertEqual(r_ok.status, 200)
                            ok_body = await r_ok.json()
                            self.assertTrue(ok_body['ok'])
                            self.assertTrue(ok_body['will_restart'])
                            self.assertTrue(m_start.called)
                            await asyncio.sleep(0.45)
                            self.assertEqual(shutdown_called['count'], 1)

                # 5. Non-loopback bind host (0.0.0.0) refuses /api/update/apply with 403 even for authenticated admin
                cfg_lan = configuration(data_dir)
                cfg_lan['host'] = '0.0.0.0'
                lan_tok = 'test-lan-' + 'admin-pass'
                cfg_lan['admin_token'] = lan_tok
                with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}, clear=False):
                    app_lan = backend_app.create_app(cfg_lan)
                    host_hdr = f"127.0.0.1:{cfg_lan['port']}"
                    lan_auth = {'Host': host_hdr, 'X-AetherHub-Admin-Token': lan_tok}
                    async with TestClient(TestServer(app_lan)) as client:
                        state_resp = await client.get('/api/state', headers=lan_auth)
                        self.assertEqual(state_resp.status, 200)
                        csrf = (await state_resp.json())['csrf']
                        r_lan = await client.post(
                            '/api/update/apply',
                            headers={**lan_auth, 'Origin': f'http://{host_hdr}', 'X-Workbench-Token': csrf},
                            json={'force': False},
                        )
                        self.assertEqual(r_lan.status, 403)

        asyncio.run(_run())


if __name__ == '__main__':
    unittest.main()
