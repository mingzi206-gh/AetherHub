"""Unit and integration tests for non-blocking update check, UI/API surfacing, MCP status, and explicit `aetherhub upgrade`."""
from __future__ import annotations

import asyncio
import io
import json
import subprocess
import tempfile
import time
import unittest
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


if __name__ == '__main__':
    unittest.main()
