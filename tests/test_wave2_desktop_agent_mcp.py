"""Wave 2 tests covering C14, C15, C16 (MCP redaction), paid-GPU guardrails, Radeon credits, and OAuth/doc transparency."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import tomllib
import types
import unittest
from unittest import mock

import agent_bridge
import bootstrap
from compute import builtin_browser
from compute import modelscope as compute_modelscope
import desktop
import mcp_server

ROOT = Path(__file__).resolve().parent.parent


def _load_sync_wheel_assets_module():
    path = ROOT / 'scripts' / 'sync_wheel_assets.py'
    spec = importlib.util.spec_from_file_location('_test_sync_wheel_assets', path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


# =============================================================================
# C14: Upgrade-frozen scripts, Day-0 port fallback, SKILL sync, Codex TOML, run claude
# =============================================================================


class C14UpgradePortSkillTomlClaudeTests(unittest.TestCase):
    def test_load_image_core_prefers_packaged_asset_over_frozen_user_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp) / 'modelscope-image'
            img_dir.mkdir(parents=True)
            stale_copy = img_dir / 'recovery_core.py'
            stale_copy.write_text('STALE_SENTINEL = "FROZEN_DAY0_COPY"\n', encoding='utf8')

            prev_mod = sys.modules.pop('_workbench_image_recovery', None)
            try:
                loaded = compute_modelscope.load_image_core({'image_root': str(img_dir)})
                self.assertFalse(hasattr(loaded, 'STALE_SENTINEL'))
                loaded_path = Path(loaded.__file__).resolve()
                self.assertEqual(loaded_path.name, 'recovery_core.py')
                self.assertNotEqual(loaded_path, stale_copy.resolve())
            finally:
                sys.modules.pop('_workbench_image_recovery', None)
                if prev_mod is not None:
                    sys.modules['_workbench_image_recovery'] = prev_mod

            # Only when the packaged asset is unavailable should load_image_core fall back to image_root.
            prev_mod2 = sys.modules.pop('_workbench_image_recovery', None)
            try:
                missing_pkg = Path(tmp) / 'nonexistent' / 'recovery_core.py'
                with mock.patch('aetherhub_paths.asset_path', return_value=missing_pkg):
                    fallback = compute_modelscope.load_image_core({'image_root': str(img_dir)})
                self.assertEqual(getattr(fallback, 'STALE_SENTINEL', None), 'FROZEN_DAY0_COPY')
            finally:
                sys.modules.pop('_workbench_image_recovery', None)
                if prev_mod2 is not None:
                    sys.modules['_workbench_image_recovery'] = prev_mod2

    def test_bootstrap_day0_never_persists_random_port_and_refreshes_templates_preserving_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'wb'
            # Occupy a chosen default port while running Day-0 bootstrap
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as blocker:
                blocker.bind(('127.0.0.1', 0))
                blocker.listen(1)
                busy_port = blocker.getsockname()[1]

                with mock.patch.object(bootstrap, 'DEFAULT_PORT', busy_port):
                    cfg1 = bootstrap.configuration(root)
                    persisted = json.loads((root / 'config.json').read_text(encoding='utf8'))
                    self.assertEqual(cfg1['port'], busy_port)
                    self.assertEqual(persisted['port'], busy_port)
                    # Calling configuration() twice remains idempotent
                    self.assertEqual(bootstrap.configuration(root), cfg1)

                # Runtime fallback port picks an available nearby port without touching config.json
                rt_port = bootstrap.pick_runtime_port('127.0.0.1', busy_port, fallback_span=10)
                self.assertNotEqual(rt_port, busy_port)
                self.assertEqual(json.loads((root / 'config.json').read_text(encoding='utf8'))['port'], busy_port)

            # Simulate an upgrade where copied template files are stale while private/ holds live user state
            image_dir = Path(cfg1['image_root'])
            private_session = image_dir / 'private' / 'gateway-session.json'
            private_session.write_text('{"instance": "keep-me-intact"}', encoding='utf8')
            stale_script = image_dir / 'cloud_recovery.py'
            stale_script.write_text('# OLD FROZEN VERSION\n', encoding='utf8')
            stale_wf = image_dir / 'workflow-ui.json'
            stale_wf.write_text('{"old": true}', encoding='utf8')

            bootstrap.configuration(root)
            pkg_cloud = (ROOT / 'recipes' / 'modelscope' / 'cloud_recovery.py').read_bytes()
            pkg_wf = (ROOT / 'recipes' / 'qwen-image' / 'workflow-ui.json').read_bytes()
            self.assertEqual(stale_script.read_bytes(), pkg_cloud)
            self.assertEqual(stale_wf.read_bytes(), pkg_wf)
            self.assertEqual(json.loads(private_session.read_text(encoding='utf8')), {'instance': 'keep-me-intact'})

    def test_load_skill_markdown_prefers_source_and_sync_wheel_assets_check_detects_drift(self):
        src_skill = ROOT / 'aetherhub_assets' / 'skill' / 'SKILL.md'
        bundle_skill = ROOT / 'aetherhub_assets' / 'bundle' / 'skill' / 'SKILL.md'
        self.assertTrue(src_skill.is_file())
        if bundle_skill.is_file():
            self.assertEqual(src_skill.read_bytes(), bundle_skill.read_bytes())

        # Even if asset_path() returns a stale bundled copy, load_skill_markdown() prefers source SKILL.md
        with tempfile.TemporaryDirectory() as tmp:
            stale_skill = Path(tmp) / 'SKILL.md'
            stale_skill.write_text('# STALE BUNDLED SKILL\n', encoding='utf8')
            with mock.patch('aetherhub_paths.asset_path', return_value=stale_skill):
                loaded = agent_bridge.load_skill_markdown()
            self.assertEqual(loaded, src_skill.read_text(encoding='utf8'))
            self.assertNotIn('STALE BUNDLED SKILL', loaded)

        sync_mod = _load_sync_wheel_assets_module()
        if bundle_skill.is_file():
            ok_live, issues_live = sync_mod.check_sync(skill_only=True)
            self.assertTrue(ok_live, issues_live)

        # Full check_sync detects missing, drifted, extra, and forbidden files in an isolated fake repo
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / 'repo'
            fake_bundle = fake_root / 'aetherhub_assets' / 'bundle'
            (fake_root / 'web').mkdir(parents=True)
            (fake_root / 'web' / 'index.html').write_text('<html>ok</html>', encoding='utf8')
            (fake_root / 'recipes' / 'demo').mkdir(parents=True)
            (fake_root / 'recipes' / 'demo' / 'r.py').write_text('x = 1\n', encoding='utf8')
            (fake_root / 'aetherhub_assets' / 'skill').mkdir(parents=True)
            (fake_root / 'aetherhub_assets' / 'skill' / 'SKILL.md').write_text('# Skill v2\n', encoding='utf8')
            (fake_root / 'model-manifests.json').write_text('{}', encoding='utf8')

            sync_mod.sync(root=fake_root, bundle=fake_bundle)
            ok, issues = sync_mod.check_sync(root=fake_root, bundle=fake_bundle)
            self.assertTrue(ok, issues)

            # Mutate skill in source -> drift detected
            (fake_root / 'aetherhub_assets' / 'skill' / 'SKILL.md').write_text('# Skill v3\n', encoding='utf8')
            ok2, issues2 = sync_mod.check_sync(root=fake_root, bundle=fake_bundle)
            self.assertFalse(ok2)
            self.assertTrue(any('skill/SKILL.md' in i for i in issues2), issues2)

            # Re-sync skill only -> skill_only check passes
            sync_mod.sync(root=fake_root, bundle=fake_bundle, skill_only=True)
            ok3, issues3 = sync_mod.check_sync(root=fake_root, bundle=fake_bundle, skill_only=True)
            self.assertTrue(ok3, issues3)

            # Extra stale file & forbidden .env detected
            (fake_bundle / 'recipes' / 'demo' / 'stale.py').write_text('old', encoding='utf8')
            (fake_bundle / '.env').write_text('NO=1', encoding='utf8')
            ok4, issues4 = sync_mod.check_sync(root=fake_root, bundle=fake_bundle)
            self.assertFalse(ok4)
            self.assertTrue(any('stale.py' in i for i in issues4), issues4)
            self.assertTrue(any('.env' in i for i in issues4), issues4)

    def test_codex_toml_preserves_array_of_tables_and_handles_quoted_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            codex_dir = home / '.codex'
            codex_dir.mkdir(parents=True)
            cfg_path = codex_dir / 'config.toml'
            cfg_path.write_text(
                '# Keep top comment\n'
                'model = "gpt-5"\n'
                'note = """\n'
                '[mcp_servers.aetherhub]\n'
                'literal inside multiline string\n'
                '"""\n\n'
                '[mcp_servers."aetherhub"] # legacy quoted key\n'
                'command = "old-cmd"\n'
                'args = ["--old"]\n\n'
                '[mcp_servers.\'aetherhub\'.env]\n'
                'OLD_VAR = "1"\n\n'
                '[[profiles]] # must survive!\n'
                'name = "fast"\n'
                'model = "gpt-5-mini"\n\n'
                '[[projects."C:\\\\work]demo".hooks]]\n'
                'event = "post_edit"\n'
                'cmd = "pytest"\n\n'
                '[mcp_servers.aetherhub_extra]\n'
                'command = "keep-neighbor"\n'
                'args = []\n',
                encoding='utf8',
            )

            agent_bridge.install_agent('codex', url='http://127.0.0.1:18090', home=home)
            raw = cfg_path.read_text(encoding='utf8')
            parsed = tomllib.loads(raw)
            self.assertEqual(parsed['profiles'], [{'name': 'fast', 'model': 'gpt-5-mini'}])
            self.assertEqual(
                parsed['projects']['C:\\work]demo']['hooks'],
                [{'event': 'post_edit', 'cmd': 'pytest'}],
            )
            self.assertEqual(parsed['mcp_servers']['aetherhub_extra']['command'], 'keep-neighbor')
            self.assertIn('[mcp_servers.aetherhub]', parsed['note'])
            self.assertIn('http://127.0.0.1:18090', parsed['mcp_servers']['aetherhub']['args'])
            self.assertNotIn('OLD_VAR', parsed['mcp_servers']['aetherhub'].get('env', {}))

            # Uninstall must remove ONLY mcp_servers.aetherhub and preserve every [[...]] table after it
            agent_bridge.uninstall_agent('codex', home=home)
            parsed_after = tomllib.loads(cfg_path.read_text(encoding='utf8'))
            self.assertNotIn('aetherhub', parsed_after['mcp_servers'])
            self.assertEqual(parsed_after['profiles'], [{'name': 'fast', 'model': 'gpt-5-mini'}])
            self.assertEqual(
                parsed_after['projects']['C:\\work]demo']['hooks'],
                [{'event': 'post_edit', 'cmd': 'pytest'}],
            )
            self.assertEqual(parsed_after['mcp_servers']['aetherhub_extra']['command'], 'keep-neighbor')

    def test_run_claude_unsets_anthropic_api_key_in_child_env(self):
        fake_host_key = 'sk-ant-' + 'host-existing-key-conflict-test'
        fake_gw_key = 'sk-ah-' + 'gateway-token-for-claude-test'
        spec = {
            'agent': 'claude',
            'model': 'qwen3-coder',
            'service_id': 'svc-1',
            'gateway_url': 'http://127.0.0.1:18090',
            'argv': ['/usr/bin/claude', '-p', 'hi'],
            'env_overrides': {
                'ANTHROPIC_BASE_URL': 'http://127.0.0.1:18090',
                'ANTHROPIC_AUTH_TOKEN': fake_gw_key,
                'ANTHROPIC_MODEL': 'qwen3-coder',
                'ANTHROPIC_SMALL_FAST_MODEL': 'qwen3-coder',
            },
            'env_unset': ['ANTHROPIC_API_KEY'],
            'tool_probe': {'supported': True},
        }
        captured_env = {}

        def fake_run(argv, env=None, check=False):
            captured_env.update(env or {})
            return subprocess.CompletedProcess(argv, 0)

        with (
            mock.patch.dict(os.environ, {'ANTHROPIC_API_KEY': fake_host_key, 'KEEP_ME': 'yes'}),
            mock.patch.object(agent_bridge, 'build_agent_launch_spec', return_value=spec),
            mock.patch.object(agent_bridge.subprocess, 'run', side_effect=fake_run),
        ):
            rc = agent_bridge.run_coding_agent('claude')
        self.assertEqual(rc, 0)
        self.assertNotIn('ANTHROPIC_API_KEY', captured_env)
        self.assertEqual(captured_env['ANTHROPIC_AUTH_TOKEN'], fake_gw_key)
        self.assertEqual(captured_env['KEEP_ME'], 'yes')

        # build_agent_launch_spec itself also advertises env_unset=['ANTHROPIC_API_KEY']
        class _StubClient:
            def get(self, _p):
                return {'gateway': {'models': [{'id': 'svc-1', 'model': 'qwen3', 'healthy': True}], 'aliases': {}, 'settings': {}}}

            def post(self, p, _b=None):
                if p == '/api/gateway/key':
                    return {'api_key': fake_gw_key}
                return {'supported': True}

        built = agent_bridge.build_agent_launch_spec(
            'claude',
            client=_StubClient(),
            which_fn=lambda name: '/usr/bin/' + name,
        )
        self.assertIn('ANTHROPIC_API_KEY', built['env_unset'])


# =============================================================================
# C15: Desktop/Daemon exit race, non-owner guard, _cli_stop, takeover, builtin_browser, CREATE_NO_WINDOW
# =============================================================================


class _FakeEvents:
    def __init__(self):
        self._cbs = []

    def __iadd__(self, cb):
        self._cbs.append(cb)
        return self


class _FakeWindow:
    def __init__(self, on_destroy=None):
        self.events = types.SimpleNamespace(closing=_FakeEvents(), shown=_FakeEvents())
        self.destroyed = False
        self._on_destroy = on_destroy

    def destroy(self):
        self.destroyed = True
        if callable(self._on_destroy):
            self._on_destroy()

    def hide(self):
        pass

    def show(self):
        pass

    def restore(self):
        pass


class C15DesktopDaemonLifecycleAndBrowserTests(unittest.TestCase):
    def tearDown(self):
        builtin_browser.unregister_host()

    def _make_fake_gui_modules(self, *, quit_from_tray_thread: bool = True):
        started = threading.Event()
        unblock = threading.Event()
        win = _FakeWindow(on_destroy=unblock.set)
        tray_menu_items = []

        fake_webview = types.ModuleType('webview')
        fake_webview.create_window = lambda *a, **kw: win

        def _fake_start(**_kw):
            started.set()
            unblock.wait(timeout=5.0)

        fake_webview.start = _fake_start

        fake_pystray = types.ModuleType('pystray')

        class _FakeMenuItem:
            def __init__(self, label, action=None, default=False):
                self.label = label
                self.action = action
                self.default = default

        class _FakeMenu:
            SEPARATOR = object()

            def __init__(self, *items):
                self.items = items
                tray_menu_items.extend(items)

        class _FakeIcon:
            def __init__(self, name, icon, title, menu):
                self.name = name
                self.title = title
                self.menu = menu
                self.stopped = False

            def run(self):
                started.wait(timeout=3.0)
                if quit_from_tray_thread:
                    quit_item = [it for it in self.menu.items if isinstance(it, _FakeMenuItem)][-1]
                    if callable(quit_item.action):
                        quit_item.action()

            def stop(self):
                self.stopped = True

        fake_pystray.Menu = _FakeMenu
        fake_pystray.MenuItem = _FakeMenuItem
        fake_pystray.Icon = _FakeIcon
        return fake_webview, fake_pystray, win, tray_menu_items

    def test_desktop_non_owner_quit_never_kills_external_daemon_local_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'host': '127.0.0.1', 'port': 18991, 'workbench_root': str(root)}
            fake_webview, fake_pystray, win, _ = self._make_fake_gui_modules(quit_from_tray_thread=True)

            busy_state = {
                'app': 'aetherhub',
                'app_version': '0.3.2',
                'gateway': {'models': [{'model': 'qwen-local'}]},
                'jobs': [],
                'cloud_tasks': [],
            }
            with (
                mock.patch.dict(sys.modules, {'webview': fake_webview, 'pystray': fake_pystray}),
                mock.patch.object(desktop, '_acquire_single_instance_mutex', return_value=(None, True)),
                mock.patch.object(desktop, '_create_show_event', return_value=None),
                mock.patch.object(desktop, '_probe_existing_aetherhub', return_value=busy_state),
                mock.patch.object(desktop, 'BackendServer') as m_server_cls,
                mock.patch.object(desktop, '_cleanup_managed_local_children') as m_cleanup,
            ):
                rc = desktop.run_desktop(cfg, headless=False, browser_mode=False, data_root=root)

            self.assertEqual(rc, 0)
            self.assertTrue(win.destroyed)
            m_server_cls.assert_not_called()
            m_cleanup.assert_not_called()

    def test_desktop_owner_tray_quit_runs_cleanup_on_main_thread_not_daemon_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'host': '127.0.0.1', 'port': 18992, 'workbench_root': str(root)}
            fake_webview, fake_pystray, win, _ = self._make_fake_gui_modules(quit_from_tray_thread=True)

            events: list[tuple[str, bool]] = []

            class _FakeServer:
                def __init__(self, _cfg):
                    pass

                def start(self):
                    events.append(('start', threading.current_thread() is threading.main_thread()))

                def stop(self):
                    events.append(('stop', threading.current_thread() is threading.main_thread()))

            def _record_cleanup(_cfg, _logger=None):
                events.append(('cleanup_children', threading.current_thread() is threading.main_thread()))

            with (
                mock.patch.dict(sys.modules, {'webview': fake_webview, 'pystray': fake_pystray}),
                mock.patch.object(desktop, '_acquire_single_instance_mutex', return_value=(None, True)),
                mock.patch.object(desktop, '_create_show_event', return_value=None),
                mock.patch.object(desktop, '_create_stop_event', return_value=None),
                mock.patch.object(desktop, '_probe_existing_aetherhub', return_value=None),
                mock.patch.object(desktop, '_port_in_use', return_value=False),
                mock.patch.object(desktop, 'BackendServer', _FakeServer),
                mock.patch.object(desktop, '_cleanup_managed_local_children', side_effect=_record_cleanup),
            ):
                rc = desktop.run_desktop(cfg, headless=False, browser_mode=False, data_root=root)

            self.assertEqual(rc, 0)
            self.assertTrue(win.destroyed)
            self.assertEqual(events, [
                ('start', True),
                ('stop', True),
                ('cleanup_children', True),
            ])

    def test_headless_and_browser_mode_cleanup_only_when_owning_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'host': '127.0.0.1', 'port': 18993, 'workbench_root': str(root)}

            for mode_kwargs in ({'headless': True, 'browser_mode': False}, {'headless': False, 'browser_mode': True}):
                stopped = []
                cleaned = []

                class _Srv:
                    def __init__(self, _c):
                        pass

                    def start(self):
                        pass

                    def stop(self):
                        stopped.append(True)

                with (
                    mock.patch.object(desktop, '_probe_existing_aetherhub', return_value=None),
                    mock.patch.object(desktop, '_port_in_use', return_value=False),
                    mock.patch.object(desktop, '_create_stop_event', return_value=None),
                    mock.patch.object(desktop, '_wait_until_stopped', return_value=None),
                    mock.patch.object(desktop, 'BackendServer', _Srv),
                    mock.patch.object(desktop.webbrowser, 'open', return_value=True),
                    mock.patch.object(desktop, '_cleanup_managed_local_children', side_effect=lambda *a: cleaned.append(True)),
                ):
                    rc = desktop.run_desktop(cfg, data_root=root, **mode_kwargs)
                self.assertEqual(rc, 0)
                self.assertEqual(stopped, [True], mode_kwargs)
                self.assertEqual(cleaned, [True], mode_kwargs)

            # browser_mode attaching to existing server (owns_server=False) must NOT cleanup children
            cleaned_attach = []
            with (
                mock.patch.object(desktop, '_probe_existing_aetherhub', return_value={'app': 'aetherhub'}),
                mock.patch.object(desktop.webbrowser, 'open', return_value=True),
                mock.patch.object(desktop, '_cleanup_managed_local_children', side_effect=lambda *a: cleaned_attach.append(True)),
            ):
                rc2 = desktop.run_desktop(cfg, headless=False, browser_mode=True, data_root=root)
            self.assertEqual(rc2, 0)
            self.assertEqual(cleaned_attach, [])

    def test_desktop_takes_over_idle_headless_daemon_and_falls_back_port_without_mutating_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = bootstrap.configuration(root)
            # Seed idle headless daemon metadata
            desktop._server_meta_path(root).parent.mkdir(parents=True, exist_ok=True)
            desktop._server_meta_path(root).write_text(
                json.dumps({'pid': 42424, 'mode': 'headless', 'version': '0.3.1', 'port': cfg['port']}),
                encoding='utf8',
            )
            fake_webview, fake_pystray, _, _ = self._make_fake_gui_modules(quit_from_tray_thread=True)
            idle_state = {'app': 'aetherhub', 'app_version': '0.3.1', 'gateway': {'models': []}, 'jobs': [], 'cloud_tasks': []}
            started_ports = []

            class _FakeServer:
                def __init__(self, c):
                    started_ports.append(c['port'])

                def start(self):
                    pass

                def stop(self):
                    pass

            with (
                mock.patch.dict(sys.modules, {'webview': fake_webview, 'pystray': fake_pystray}),
                mock.patch.object(desktop, '_acquire_single_instance_mutex', return_value=(None, True)),
                mock.patch.object(desktop, '_create_show_event', return_value=None),
                mock.patch.object(desktop, '_create_stop_event', return_value=None),
                mock.patch.object(desktop, '_probe_existing_aetherhub', return_value=idle_state),
                mock.patch.object(desktop, '_request_graceful_stop', return_value={'ok': True, 'stopped': True, 'method': 'win32_stop_event'}) as m_stop,
                mock.patch.object(desktop, '_port_in_use', return_value=False),
                mock.patch.object(desktop, 'BackendServer', _FakeServer),
                mock.patch.object(desktop, '_cleanup_managed_local_children'),
            ):
                rc = desktop.run_desktop(cfg, headless=False, browser_mode=False, data_root=root)

            self.assertEqual(rc, 0)
            m_stop.assert_called_once()
            self.assertEqual(started_ports, [cfg['port']])

            # Runtime port conflict fallback does NOT modify config.json on disk
            started_ports.clear()
            with (
                mock.patch.object(desktop, '_probe_existing_aetherhub', return_value=None),
                mock.patch.object(desktop, '_port_in_use', return_value=True),
                mock.patch.object(desktop, 'pick_runtime_port', return_value=18095),
                mock.patch.object(desktop, '_create_stop_event', return_value=None),
                mock.patch.object(desktop, '_wait_until_stopped', return_value=None),
                mock.patch.object(desktop, 'BackendServer', _FakeServer),
                mock.patch.object(desktop, '_cleanup_managed_local_children'),
            ):
                rc2 = desktop.run_desktop(cfg, headless=True, data_root=root, explicit_port=False)
            self.assertEqual(rc2, 0)
            self.assertEqual(started_ports, [18095])
            self.assertEqual(json.loads((root / 'config.json').read_text(encoding='utf8'))['port'], 18090)

    def test_cli_stop_verifies_cmdline_refuses_unrelated_pid_and_prefers_graceful_shutdown(self):
        # Command line classifier accuracy
        self.assertTrue(desktop._cmdline_is_aetherhub_server(['python.exe', '-B', 'D:\\app\\desktop.py', 'serve']))
        self.assertTrue(desktop._cmdline_is_aetherhub_server(['C:\\venv\\Scripts\\aetherhub.exe', 'serve', '--daemon']))
        self.assertTrue(desktop._cmdline_is_aetherhub_server(['python3', '-m', 'desktop']))
        self.assertFalse(desktop._cmdline_is_aetherhub_server(['C:\\Windows\\System32\\notepad.exe']))
        self.assertFalse(desktop._cmdline_is_aetherhub_server(['python.exe', 'mcp_server.py', '--url', 'http://127.0.0.1:18090']))
        self.assertFalse(desktop._cmdline_is_aetherhub_server(['aetherhub-mcp.exe', '--url', 'http://127.0.0.1:18090']))
        self.assertFalse(desktop._cmdline_is_aetherhub_server(['chrome.exe', 'http://127.0.0.1:18090']))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid_file = desktop._server_pid_path(root)
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            pid_file.write_text('55555', encoding='utf8')

            class _FakeUnrelatedProc:
                def __init__(self, _pid):
                    self.terminated = False

                def status(self):
                    return 'running'

                def cmdline(self):
                    return ['C:\\Windows\\System32\\notepad.exe']

                def name(self):
                    return 'notepad.exe'

                def terminate(self):
                    self.terminated = True

                def kill(self):
                    self.terminated = True

            import psutil
            with (
                mock.patch.object(psutil, 'Process', _FakeUnrelatedProc),
                mock.patch.object(os, 'kill') as m_os_kill,
            ):
                rc = desktop._cli_stop(root)
            self.assertEqual(rc, 1)
            m_os_kill.assert_not_called()
            self.assertFalse(pid_file.exists())

            # Graceful HTTP shutdown preferred for verified AetherHub PID
            pid_file.write_text('66666', encoding='utf8')
            with (
                mock.patch.object(desktop, '_verify_aetherhub_pid', return_value=(True, 'ok')),
                mock.patch.object(desktop, '_try_http_graceful_shutdown', return_value=True) as m_http_stop,
                mock.patch.object(desktop, '_wait_pid_exit', return_value=True),
                mock.patch.object(os, 'kill') as m_os_kill2,
            ):
                rc2 = desktop._cli_stop(root, config={'host': '127.0.0.1', 'port': 18090, 'workbench_root': str(root)})
            self.assertEqual(rc2, 0)
            m_http_stop.assert_called_once()
            m_os_kill2.assert_not_called()
            self.assertFalse(pid_file.exists())

    def test_http_graceful_shutdown_checks_installation_fingerprint_and_uses_runtime_meta_port(self):
        """Real dual-instance test: stopping root_b on fallback port MUST NOT stop root_a on default port."""
        import asyncio
        from aiohttp import web
        import app as web_app
        import jobs

        with tempfile.TemporaryDirectory() as tmp:
            root_a = Path(tmp) / 'inst_a'
            root_b = Path(tmp) / 'inst_b'
            root_a.mkdir()
            root_b.mkdir()

            with socket.socket() as sa, socket.socket() as sb:
                sa.bind(('127.0.0.1', 0))
                sb.bind(('127.0.0.1', 0))
                port_a = sa.getsockname()[1]
                port_b = sb.getsockname()[1]

            hook_a_event = threading.Event()
            hook_b_event = threading.Event()
            ready = threading.Event()
            stop_box = {}

            def _serve_both():
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                stop_ev = asyncio.Event()
                stop_box['loop'] = loop
                stop_box['ev'] = stop_ev

                async def _run():
                    cfg_a = {'host': '127.0.0.1', 'port': port_a, 'workbench_root': str(root_a)}
                    cfg_b = {'host': '127.0.0.1', 'port': port_b, 'workbench_root': str(root_b)}
                    app_a = web_app.create_app(cfg_a, jobs.JobManager(root_a, cfg_a))
                    app_b = web_app.create_app(cfg_b, jobs.JobManager(root_b, cfg_b))
                    app_a[web_app.SHUTDOWN_HOOK_KEY] = hook_a_event.set
                    app_b[web_app.SHUTDOWN_HOOK_KEY] = hook_b_event.set

                    runner_a = web.AppRunner(app_a)
                    runner_b = web.AppRunner(app_b)
                    await runner_a.setup()
                    await runner_b.setup()
                    await web.TCPSite(runner_a, '127.0.0.1', port_a).start()
                    await web.TCPSite(runner_b, '127.0.0.1', port_b).start()
                    ready.set()
                    await stop_ev.wait()
                    await runner_b.cleanup()
                    await runner_a.cleanup()

                loop.run_until_complete(_run())
                loop.close()

            prev_pause = os.environ.get('AETHERHUB_PAUSE_STATUS_PROBES')
            os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = '1'
            th = threading.Thread(target=_serve_both, daemon=True)
            th.start()
            try:
                self.assertTrue(ready.wait(timeout=10))
                # 1) Direct cross-instance HTTP shutdown targeting port_a with root_b MUST be rejected
                ok_cross = desktop._try_http_graceful_shutdown(
                    {'host': '127.0.0.1', 'port': port_a, 'workbench_root': str(root_b)},
                    root_b,
                )
                self.assertFalse(ok_cross)
                self.assertFalse(hook_a_event.wait(timeout=0.1))

                # 2) Instance B config.json still lists default port_a, while server-meta.json records fallback port_b
                desktop._server_meta_path(root_b).parent.mkdir(parents=True, exist_ok=True)
                desktop._server_meta_path(root_b).write_text(
                    json.dumps({'pid': 77777, 'mode': 'headless', 'host': '127.0.0.1', 'port': port_b}),
                    encoding='utf8',
                )
                with (
                    mock.patch.object(desktop, '_verify_aetherhub_pid', return_value=(True, 'ok')),
                    mock.patch.object(desktop, '_wait_pid_exit', return_value=True),
                ):
                    rc_b = desktop._cli_stop(
                        root_b,
                        config={'host': '127.0.0.1', 'port': port_a, 'workbench_root': str(root_b)},
                    )
                self.assertEqual(rc_b, 0)
                self.assertTrue(hook_b_event.wait(timeout=2.0), 'Instance B must be stopped via runtime fallback port_b')
                self.assertFalse(hook_a_event.wait(timeout=0.1), 'Instance A must never be stopped when stopping Instance B')
            finally:
                if 'loop' in stop_box and 'ev' in stop_box:
                    stop_box['loop'].call_soon_threadsafe(stop_box['ev'].set)
                th.join(timeout=5)
                if prev_pause is None:
                    os.environ.pop('AETHERHUB_PAUSE_STATUS_PROBES', None)
                else:
                    os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = prev_pause

    def test_builtin_browser_host_rejects_foreign_pid_and_dead_host(self):
        class _Host:
            def __init__(self, alive=True):
                self._alive = alive
                self.opened = []

            def is_alive(self):
                return self._alive

            def has_window(self, _k):
                return True

            def open_window(self, key, url, title, **_kw):
                self.opened.append((key, url, title))
                return True

            def get_cookies(self, _k):
                return []

            def close_window(self, _k):
                return True

        # Foreign PID (simulating forked child or cross-process leak) must report unavailable & clear host
        foreign_host = _Host(alive=True)
        builtin_browser.register_host(foreign_host, pid=os.getpid() + 99999)
        self.assertFalse(builtin_browser.is_available())
        self.assertFalse(builtin_browser.open_platform_window('modelscope', 'https://www.modelscope.cn/my/mynotebook'))
        self.assertFalse(builtin_browser.has_open_window('modelscope'))
        self.assertIsNone(builtin_browser.extract_window_cookies('modelscope'))
        self.assertEqual(foreign_host.opened, [])

        # Dead host in same PID reports unavailable
        dead_host = _Host(alive=False)
        builtin_browser.register_host(dead_host)
        self.assertFalse(builtin_browser.is_available())
        self.assertFalse(builtin_browser.open_platform_window('modelscope', 'https://www.modelscope.cn/my/mynotebook'))

        # Live host in same PID works and reports same_process=True
        live_host = _Host(alive=True)
        builtin_browser.register_host(live_host)
        self.assertTrue(builtin_browser.is_available())
        diag = builtin_browser.host_diagnostics()
        self.assertTrue(diag['available'])
        self.assertTrue(diag['same_process'])
        self.assertEqual(diag['host_pid'], os.getpid())

    def test_mcp_default_spawn_daemon_passes_create_no_window_on_windows(self):
        captured_kwargs = {}

        def fake_run(_cmd, **kwargs):
            captured_kwargs.update(kwargs)
            return subprocess.CompletedProcess(_cmd, 0)

        client = mcp_server.AetherHubClient('http://127.0.0.1:18999', auto_start=True)
        with (
            mock.patch.object(mcp_server, '_is_windows_platform', return_value=True),
            mock.patch.object(mcp_server.subprocess, 'CREATE_NO_WINDOW', 0x08000000, create=True),
            mock.patch.object(mcp_server.subprocess, 'run', side_effect=fake_run),
            mock.patch.object(client._opener, 'open', side_effect=OSError('stop polling')),
            mock.patch.object(mcp_server.time, 'monotonic', side_effect=[0.0, 99.0]),
        ):
            client._default_spawn_daemon()
        self.assertEqual(captured_kwargs.get('creationflags'), 0x08000000)


# =============================================================================
# C16 MCP Redaction + @yuntianming10 Paid Guardrails + Radeon Credits + Docs
# =============================================================================


class C16McpRedactionPaidGuardrailRadeonCreditsTests(unittest.TestCase):
    def test_mcp_redacts_all_secret_types_in_normal_and_exception_paths(self):
        # Runtime-concatenated synthetic secrets (never write complete secret literals in source)
        fake_ms_prefix = 'ms-' + 'modelscope_access_token_987654'
        fake_ms_uuid = 'a1b2c3d4-' + 'e5f6-7890-abcd-ef1234567890'
        fake_rcc = 'rcc_' + 'radeon_cli_secret_123456'
        fake_kg_tok = 'KGAT_' + 'kaggle_oauth_api_token_abcdef'
        fake_kg_key = 'deadbeef' + '0123456789abcdef01234567'
        fake_google = 'ya29.' + 'a0AfH6SM_fake_google_oauth_token'
        fake_bearer = 'opaque_bearer_' + 'secret_value_xyz123'
        fake_cookie = 'ms_session_cookie_' + 'secret_val_456'
        fake_env_ms = 'env_modelscope_' + 'runtime_secret_777'

        leaked_msg = (
            f'Upstream failed: {fake_ms_prefix} AccessToken={fake_ms_uuid} '
            f'{fake_rcc} {fake_kg_tok} {{"username":"alice","key":"{fake_kg_key}"}} '
            f'{fake_google} Authorization: Bearer {fake_bearer} '
            f'Cookie: m_session_id={fake_cookie}; other=1 '
            f'raw_env={fake_env_ms}'
        )

        class _ExplodingClient:
            def get(self, _path):
                raise RuntimeError(leaked_msg)

        srv = mcp_server.AetherHubMcpServer(_ExplodingClient())  # type: ignore[arg-type]
        with mock.patch.dict(os.environ, {'MODELSCOPE_API_TOKEN': fake_env_ms}):
            # 1) Exception path in dispatch_tool MUST be redacted
            err_payload, is_err = srv.dispatch_tool('aetherhub_status', {})
            self.assertTrue(is_err)
            err_text = json.dumps(err_payload)
            for secret in (
                fake_ms_prefix,
                fake_ms_uuid,
                fake_rcc,
                fake_kg_tok,
                fake_kg_key,
                fake_google,
                fake_bearer,
                fake_cookie,
                fake_env_ms,
            ):
                self.assertNotIn(secret, err_text, f'Secret leaked in exception output: {secret}')
            self.assertIn('[REDACTED]', err_text)

            # 2) Normal path also strips sensitive keys & redacts values
            normal = mcp_server.redact_secrets({
                'ok': True,
                'rcc_token': fake_rcc,
                'kaggle_key': fake_kg_key,
                'authorization': f'Bearer {fake_bearer}',
                'log': leaked_msg,
            })
            normal_text = json.dumps(normal)
            self.assertNotIn('rcc_token', normal)
            self.assertNotIn('kaggle_key', normal)
            self.assertNotIn('authorization', normal)
            for secret in (fake_ms_prefix, fake_ms_uuid, fake_rcc, fake_kg_tok, fake_kg_key, fake_bearer, fake_cookie, fake_env_ms):
                self.assertNotIn(secret, normal_text)

            # 3) handle_message unknown method error also redacts
            rpc_resp = srv.handle_message({'jsonrpc': '2.0', 'id': 9, 'method': f'bad/{fake_rcc}'})
            self.assertNotIn(fake_rcc, json.dumps(rpc_resp))

    def test_paid_guardrail_blocks_all_bypass_paths_unless_env_enabled(self):
        class _StubClient:
            def __init__(self, runtimes):
                self.runtimes = list(runtimes)
                self.posts = []

            def get(self, path):
                if path.startswith('/api/colab/runtimes'):
                    return {'ok': True, 'runtimes': list(self.runtimes)}
                if path == '/api/compute/status':
                    return {'platforms': {'colab-a100': {'login': 'ready'}, 'colab-t4': {'login': 'ready'}}}
                if path == '/api/state':
                    return {'release': {'batches': []}}
                return {}

            def post(self, path, body=None):
                self.posts.append((path, dict(body or {})))
                if path == '/api/deployments':
                    return {'id': 'batch-1'}
                if path == '/api/colab/runtimes/adopt':
                    return {'ok': True, 'lease': {'endpoint': (body or {}).get('endpoint') or 'ep'}}
                if path == '/api/colab/runtimes/unassign':
                    return {'ok': True, 'released': True}
                if path == '/api/cloud/tasks':
                    return {'submitted': True, 'task': {'task_id': 't_1'}}
                return {'ok': True}

        runtimes = [
            {'account': 'token.account3.json', 'account_label': 'account3', 'endpoint': 'ep-a100', 'accelerator': 'A100'},
            {'account': 'token.account1.json', 'account_label': 'account1', 'endpoint': 'ep-t4', 'accelerator': 'T4'},
        ]
        client = _StubClient(runtimes)
        srv = mcp_server.AetherHubMcpServer(client)  # type: ignore[arg-type]

        clean_env = {k: v for k, v in os.environ.items() if k != 'AETHERHUB_MCP_ALLOW_PAID'}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            # 1) Deploy on paid machines blocked EVEN IF agent passes allow_paid=True
            for mach in ('colab-a100', 'colab-g4', 'colab-h100', 'colab-l4', 'colab-pro'):
                res, is_err = srv.dispatch_tool('aetherhub_deploy', {'model': 'qwen', 'machine': mach, 'allow_paid': True})
                self.assertFalse(is_err)
                self.assertTrue(res['blocked_by_guardrail'], mach)
                self.assertEqual(res['guardrail_env'], 'AETHERHUB_MCP_ALLOW_PAID')
                self.assertIn('AETHERHUB_MCP_ALLOW_PAID=1', res['reason'])

            # 2) Deploy bypass via colab-t4 + colab_gpu_order=['A100'] blocked
            res_bypass, _ = srv.dispatch_tool('aetherhub_deploy', {
                'model': 'qwen',
                'machine': 'colab-t4',
                'colab_gpu_order': ['A100'],
                'allow_paid': True,
            })
            self.assertTrue(res_bypass['blocked_by_guardrail'])

            # 3) Colab adopt / lease / allocate on paid A100 blocked
            for act in ('adopt', 'lease'):
                r_adopt, is_err = srv.dispatch_tool('aetherhub_colab_runtimes', {
                    'action': act,
                    'account': 'account3',
                    'endpoint': 'ep-a100',
                    'reserve_minutes': 20,
                })
                self.assertFalse(is_err)
                self.assertTrue(r_adopt['blocked_by_guardrail'], act)
                self.assertIn('AETHERHUB_MCP_ALLOW_PAID=1', r_adopt['reason'])

            r_alloc, is_err = srv.dispatch_tool('aetherhub_colab_runtimes', {'action': 'allocate'})
            self.assertFalse(is_err)
            self.assertTrue(r_alloc['blocked_by_guardrail'])

            # 4) Cloud task submit on paid A100 OR unverified/new Colab runtime blocked
            r_task_paid, is_err = srv.dispatch_tool('aetherhub_cloud_task', {
                'action': 'submit',
                'target': 'colab',
                'account': 'account3',
                'endpoint': 'ep-a100',
                'command': 'python train.py',
            })
            self.assertFalse(is_err)
            self.assertTrue(r_task_paid['blocked_by_guardrail'])
            self.assertIn('AETHERHUB_MCP_ALLOW_PAID=1', r_task_paid['reason'])

            r_task_new, _ = srv.dispatch_tool('aetherhub_cloud_task', {
                'action': 'submit',
                'target': 'colab',
                'endpoint': 'ep-does-not-exist-yet',
                'command': 'python train.py',
            })
            self.assertTrue(r_task_new['blocked_by_guardrail'])
            self.assertEqual(client.posts, [])

            # 5) Safe/free paths remain allowed: unassign paid GPU, adopt free T4, cloud_task on free T4 & SSH
            r_unassign, is_err = srv.dispatch_tool('aetherhub_colab_runtimes', {
                'action': 'unassign',
                'account': 'account3',
                'endpoint': 'ep-a100',
            })
            self.assertFalse(is_err)
            self.assertTrue(r_unassign['released'])

            r_t4_adopt, is_err = srv.dispatch_tool('aetherhub_colab_runtimes', {
                'action': 'adopt',
                'account': 'account1',
                'endpoint': 'ep-t4',
                'reserve_minutes': 15,
            })
            self.assertFalse(is_err)
            self.assertTrue(r_t4_adopt['ok'])

            r_t4_task, is_err = srv.dispatch_tool('aetherhub_cloud_task', {
                'action': 'submit',
                'target': 'colab',
                'account': 'account1',
                'endpoint': 'ep-t4',
                'command': 'echo free',
            })
            self.assertFalse(is_err)
            self.assertTrue(r_t4_task['submitted'])

            r_ssh_task, is_err = srv.dispatch_tool('aetherhub_cloud_task', {
                'action': 'submit',
                'target': 'ssh:my-rig',
                'command': 'echo ssh',
            })
            self.assertFalse(is_err)
            self.assertTrue(r_ssh_task['submitted'])

        # 6) When host sets AETHERHUB_MCP_ALLOW_PAID=1, paid deploy, adopt, and cloud_task succeed
        client.posts.clear()
        with mock.patch.dict(os.environ, {'AETHERHUB_MCP_ALLOW_PAID': '1'}):
            d_ok, is_err = srv.dispatch_tool('aetherhub_deploy', {'model': 'qwen', 'machine': 'colab-a100', 'allow_paid': True})
            self.assertFalse(is_err)
            self.assertTrue(d_ok['submitted'])

            a_ok, is_err = srv.dispatch_tool('aetherhub_colab_runtimes', {
                'action': 'adopt',
                'account': 'account3',
                'endpoint': 'ep-a100',
                'reserve_minutes': 20,
            })
            self.assertFalse(is_err)
            self.assertTrue(a_ok['ok'])

            t_ok, is_err = srv.dispatch_tool('aetherhub_cloud_task', {
                'action': 'submit',
                'target': 'colab',
                'account': 'account3',
                'endpoint': 'ep-a100',
                'command': 'python train.py',
            })
            self.assertFalse(is_err)
            self.assertTrue(t_ok['submitted'])

    def test_compute_status_surfaces_radeon_remaining_credits_and_quota_state(self):
        class _StubClient:
            def __init__(self, comp_payload, state_payload):
                self._comp = comp_payload
                self._state = state_payload

            def get(self, path):
                if path.startswith('/api/compute/status'):
                    return self._comp
                if path == '/api/state':
                    return self._state
                raise AssertionError(path)

        # Case 1: Reported numeric Radeon credits
        srv1 = mcp_server.AetherHubMcpServer(_StubClient(
            {'refreshing': False, 'platforms': {
                'radeon': {
                    'login': 'ready',
                    'runtime': 'stopped',
                    'quota': {'remaining': 142.5, 'unit': 'credits'},
                    'quota_state': 'reported',
                    'pool_status': {'queue_size': 2},
                },
            }},
            {'local': {}, 'release': {'machines': []}, 'health': {'services': {}}},
        ))  # type: ignore[arg-type]
        out1, err1 = srv1.dispatch_tool('aetherhub_compute_status', {})
        self.assertFalse(err1)
        self.assertEqual(out1['radeon_credits']['remaining'], 142.5)
        self.assertEqual(out1['radeon_credits']['unit'], 'credits')
        self.assertEqual(out1['radeon_credits']['quota_state'], 'reported')
        self.assertIn('142.5', out1['radeon_credits']['summary'])
        self.assertEqual(out1['cloud_platforms']['radeon']['credits_remaining'], 142.5)

        # Case 2: Unlimited credits
        srv2 = mcp_server.AetherHubMcpServer(_StubClient(
            {'refreshing': False, 'platforms': {'radeon': {'login': 'ready', 'runtime': 'running', 'unlimited_credits': True}}},
            {'local': {}, 'release': {'machines': []}, 'health': {'services': {}}},
        ))  # type: ignore[arg-type]
        out2, _ = srv2.dispatch_tool('aetherhub_compute_status', {})
        self.assertTrue(out2['radeon_credits']['unlimited'])
        self.assertEqual(out2['radeon_credits']['quota_state'], 'unlimited')

        # Case 3: Fallback from live service health credits_remaining
        srv3 = mcp_server.AetherHubMcpServer(_StubClient(
            {'refreshing': False, 'platforms': {'radeon': {'login': 'ready', 'runtime': 'running', 'quota': None}}},
            {'local': {}, 'release': {'machines': []}, 'health': {'services': {'svc-rad': {'credits_remaining': 88}}}},
        ))  # type: ignore[arg-type]
        out3, _ = srv3.dispatch_tool('aetherhub_compute_status', {})
        self.assertEqual(out3['radeon_credits']['remaining'], 88)
        self.assertEqual(out3['radeon_credits']['quota_state'], 'reported')
        self.assertEqual(out3['cloud_platforms']['radeon']['quota'], {'remaining': 88, 'unit': 'credits'})

        # Case 4: Unconfigured Radeon
        srv4 = mcp_server.AetherHubMcpServer(_StubClient(
            {'refreshing': False, 'platforms': {'radeon': {'login': 'unconfigured', 'runtime': 'unknown', 'quota': None}}},
            {'local': {}, 'release': {'machines': []}, 'health': {'services': {}}},
        ))  # type: ignore[arg-type]
        out4, _ = srv4.dispatch_tool('aetherhub_compute_status', {})
        self.assertIsNone(out4['radeon_credits']['remaining'])
        self.assertEqual(out4['radeon_credits']['quota_state'], 'unconfigured')

    def test_docs_and_skills_document_oauth_scopes_modelscope_token_and_local_storage(self):
        readme_en = (ROOT / 'README.md').read_text(encoding='utf8')
        readme_zh = (ROOT / 'README_ZH.md').read_text(encoding='utf8')
        skill_src = (ROOT / 'aetherhub_assets' / 'skill' / 'SKILL.md').read_text(encoding='utf8')
        bundle_skill_path = ROOT / 'aetherhub_assets' / 'bundle' / 'skill' / 'SKILL.md'
        if bundle_skill_path.is_file():
            self.assertEqual(skill_src, bundle_skill_path.read_text(encoding='utf8'))
        for doc_name, text in [('README.md', readme_en), ('README_ZH.md', readme_zh), ('SKILL.md', skill_src)]:
            self.assertIn('AccessToken', text, doc_name)
            self.assertIn('drive.file', text, doc_name)
            self.assertIn('resources.admin:*', text, doc_name)
            self.assertIn('AETHERHUB_MCP_ALLOW_PAID=1', text, doc_name)


if __name__ == '__main__':
    unittest.main()
