"""Unit and integration tests for Track 2 desktop memory slimming (WebView2 tray auto-park & ultra-light tray mode)."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from aiohttp.test_utils import TestClient, TestServer

import app as backend_app
from bootstrap import configuration
import desktop


class _EventSlot:
    def __init__(self):
        self._handlers = []

    def __iadd__(self, fn):
        self._handlers.append(fn)
        return self

    def fire(self):
        res = None
        for fn in list(self._handlers):
            res = fn()
        return res


class TestDesktopMemorySlimming(unittest.TestCase):
    def test_mode_resolution_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / 'config.json'
            cfg_path.write_text(json.dumps({'port': 18090, 'custom_keep': 'ok'}), encoding='utf8')
            cfg = {'port': 18090, 'workbench_root': str(root)}

            self.assertEqual(desktop._resolve_desktop_mode(cfg, env={}), 'native')
            self.assertEqual(desktop._resolve_desktop_mode(cfg, tray_browser_flag=True, env={}), 'tray_browser')
            self.assertEqual(desktop._resolve_desktop_mode(cfg, env={'AETHERHUB_DESKTOP_MODE': 'tray_browser'}), 'tray_browser')
            self.assertEqual(
                desktop._resolve_desktop_mode(cfg, native_flag=True, env={'AETHERHUB_DESKTOP_MODE': 'tray_browser'}),
                'native',
            )

            saved = desktop.save_desktop_mode_preference(root, cfg, 'tray_browser', tray_suspend_sec=8.0)
            self.assertEqual(saved['desktop_mode'], 'tray_browser')
            self.assertEqual(saved['tray_suspend_sec'], 8.0)
            reloaded = json.loads(cfg_path.read_text(encoding='utf8'))
            self.assertEqual(reloaded['desktop_mode'], 'tray_browser')
            self.assertEqual(reloaded['desktop_tray_suspend_sec'], 8.0)
            self.assertEqual(reloaded['custom_keep'], 'ok')
            self.assertEqual(desktop._resolve_desktop_mode(reloaded, env={}), 'tray_browser')

    def test_native_mode_parks_hidden_webview_and_restores_on_show(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'host': '127.0.0.1', 'port': 18995, 'workbench_root': str(root), 'desktop_tray_suspend_sec': 0.05}
            loaded_urls: list[str] = []
            hidden_calls: list[bool] = []
            shown_calls: list[bool] = []
            suspended_calls: list[bool] = []
            trimmed_calls: list[bool] = []
            tray_actions: dict = {}

            class _FakeWin:
                def __init__(self):
                    self.events = types.SimpleNamespace(closing=_EventSlot(), shown=_EventSlot(), closed=_EventSlot(), loaded=_EventSlot())
                    self.destroyed = False

                def hide(self):
                    hidden_calls.append(True)

                def show(self):
                    shown_calls.append(True)

                def restore(self):
                    pass

                def load_url(self, u):
                    loaded_urls.append(str(u))

                def destroy(self):
                    self.destroyed = True

            win = _FakeWin()

            class _FakeMenuItem:
                def __init__(self, label, action, default=False):
                    self.label = label
                    self.action = action
                    tray_actions[label] = action

            class _FakeMenu:
                SEPARATOR = object()

                def __init__(self, *items):
                    self.items = items

            class _FakeIcon:
                def __init__(self, name, img, title, menu):
                    self.stopped = threading.Event()

                def run(self):
                    self.stopped.wait(timeout=5.0)

                def stop(self):
                    self.stopped.set()

            fake_pystray = types.ModuleType('pystray')
            fake_pystray.Menu = _FakeMenu
            fake_pystray.MenuItem = _FakeMenuItem
            fake_pystray.Icon = _FakeIcon

            def _fake_start(**_kwargs):
                # 1. User clicks X -> hides window and schedules auto-park
                self.assertFalse(win.events.closing.fire())
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and 'about:blank' not in loaded_urls:
                    time.sleep(0.02)
                self.assertTrue(hidden_calls)
                self.assertIn('about:blank', loaded_urls)
                self.assertTrue(suspended_calls)
                self.assertTrue(trimmed_calls)

                # 2. User double-clicks tray icon -> shows window BEFORE reloading app URL
                events_order: list[str] = []
                orig_show = win.show
                orig_load = win.load_url

                def _track_show():
                    events_order.append('show')
                    orig_show()

                def _track_load(u):
                    events_order.append(f'load:{u}')
                    orig_load(u)

                win.show = _track_show
                win.load_url = _track_load
                tray_actions['打开 AetherHub']()
                self.assertTrue(shown_calls)
                self.assertEqual(loaded_urls[-1], 'http://127.0.0.1:18995/?desktop=1')
                self.assertEqual(events_order[:2], ['show', 'load:http://127.0.0.1:18995/?desktop=1'])

                # 3. Quit cleanly
                for lbl, fn in tray_actions.items():
                    if '退出' in lbl or '关闭桌面窗口' in lbl:
                        fn()
                        break

            fake_webview = types.ModuleType('webview')
            fake_webview.create_window = lambda *_a, **_kw: win
            fake_webview.start = _fake_start

            class _FakeServer:
                def __init__(self, _c):
                    pass

                def start(self):
                    pass

                def stop(self):
                    pass

            with (
                mock.patch.dict(sys.modules, {'webview': fake_webview, 'pystray': fake_pystray}),
                mock.patch.object(desktop, '_acquire_single_instance_mutex', return_value=(None, True)),
                mock.patch.object(desktop, '_create_show_event', return_value=None),
                mock.patch.object(desktop, '_create_stop_event', return_value=None),
                mock.patch.object(desktop, '_probe_existing_aetherhub', return_value=None),
                mock.patch.object(desktop, '_port_in_use', return_value=False),
                mock.patch.object(desktop, 'BackendServer', _FakeServer),
                mock.patch.object(desktop, '_try_suspend_edge_webview', side_effect=lambda *a, **k: suspended_calls.append(True) or True),
                mock.patch.object(desktop, '_trim_process_memory', side_effect=lambda *a, **k: trimmed_calls.append(True) or True),
                mock.patch.object(desktop, '_cleanup_managed_local_children'),
            ):
                rc = desktop.run_desktop(cfg, headless=False, browser_mode=False, tray_browser=False, data_root=root)

            self.assertEqual(rc, 0)
            self.assertTrue(win.destroyed)

    def test_ultra_light_tray_browser_mode_never_imports_webview(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'host': '127.0.0.1', 'port': 18996, 'workbench_root': str(root)}
            opened_urls: list[str] = []
            menu_labels: list[str] = []

            class _FakeMenuItem:
                def __init__(self, label, action, default=False):
                    self.label = label
                    self.action = action
                    menu_labels.append(label)

            class _FakeMenu:
                SEPARATOR = object()

                def __init__(self, *items):
                    self.items = items

            class _FakeIcon:
                def __init__(self, name, img, title, menu):
                    self.menu = menu
                    self.stopped = threading.Event()

                def run(self):
                    # Immediately trigger quit menu item cleanly
                    for item in self.menu.items:
                        if getattr(item, 'label', '').startswith('退出'):
                            item.action()
                            break

                def stop(self):
                    self.stopped.set()

            fake_pystray = types.ModuleType('pystray')
            fake_pystray.Menu = _FakeMenu
            fake_pystray.MenuItem = _FakeMenuItem
            fake_pystray.Icon = _FakeIcon

            class _FakeServer:
                def __init__(self, _c):
                    pass

                def start(self):
                    pass

                def stop(self):
                    pass

            # Setting sys.modules['webview'] = None causes `import webview` to raise ModuleNotFoundError!
            with (
                mock.patch.dict(sys.modules, {'webview': None, 'pystray': fake_pystray}),
                mock.patch.object(desktop, '_acquire_single_instance_mutex', return_value=(None, True)),
                mock.patch.object(desktop, '_create_show_event', return_value=None),
                mock.patch.object(desktop, '_create_stop_event', return_value=None),
                mock.patch.object(desktop, '_probe_existing_aetherhub', return_value=None),
                mock.patch.object(desktop, '_port_in_use', return_value=False),
                mock.patch.object(desktop, 'BackendServer', _FakeServer),
                mock.patch.object(desktop.webbrowser, 'open', side_effect=lambda u: opened_urls.append(u) or True),
                mock.patch.object(desktop, '_cleanup_managed_local_children'),
            ):
                rc = desktop.run_desktop(cfg, headless=False, browser_mode=False, tray_browser=True, data_root=root)

            self.assertEqual(rc, 0)
            self.assertEqual(opened_urls, ['http://127.0.0.1:18996'])
            self.assertTrue(any('切换为独立桌面窗口' in lbl for lbl in menu_labels))

    def test_desktop_runtime_and_mode_http_endpoints(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                cfg = configuration(root)
                shutdown_hits = {'n': 0}

                with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}, clear=False):
                    app = backend_app.create_app(cfg)
                    app[backend_app.SHUTDOWN_HOOK_KEY] = lambda: shutdown_hits.__setitem__('n', shutdown_hits['n'] + 1)
                    host_hdr = f"127.0.0.1:{cfg['port']}"
                    async with TestClient(TestServer(app)) as client:
                        st = await client.get('/api/state', headers={'Host': host_hdr})
                        csrf = (await st.json())['csrf']
                        headers = {'Host': host_hdr, 'Origin': f'http://{host_hdr}', 'X-Workbench-Token': csrf}

                        # 1. Proxy-forwarded request rejected with 403
                        r_forb = await client.get('/api/desktop/runtime', headers={**headers, 'X-Forwarded-For': '1.2.3.4'})
                        self.assertEqual(r_forb.status, 403)

                        # 2. Live memory & runtime telemetry succeeds on loopback
                        r_rt = await client.get('/api/desktop/runtime', headers={'Host': host_hdr})
                        self.assertEqual(r_rt.status, 200)
                        rt_body = await r_rt.json()
                        self.assertTrue(rt_body['supported'])
                        self.assertEqual(rt_body['desktop_mode'], 'native')
                        self.assertIn('memory_mb', rt_body)

                        # 3. Switching mode with restart=True while Colab queue is busy returns 409
                        with mock.patch.object(app[backend_app.COLAB_QUEUE_KEY], 'status', return_value={'running': True}):
                            r_busy = await client.post(
                                '/api/desktop/mode',
                                headers=headers,
                                json={'mode': 'tray_browser', 'restart': True},
                            )
                            self.assertEqual(r_busy.status, 409)
                            self.assertEqual(shutdown_hits['n'], 0)

                        # 4. Switching mode while idle persists config, spawns relaunch, and invokes shutdown hook
                        spawned = []
                        with mock.patch.object(desktop, 'spawn_mode_relaunch', side_effect=lambda *a, **kw: spawned.append(a[2])):
                            r_ok = await client.post(
                                '/api/desktop/mode',
                                headers=headers,
                                json={'mode': 'tray_browser', 'tray_suspend_sec': 10, 'restart': True},
                            )
                            self.assertEqual(r_ok.status, 200)
                            body_ok = await r_ok.json()
                            self.assertEqual(body_ok['desktop_mode'], 'tray_browser')
                            self.assertTrue(body_ok['will_restart'])
                            self.assertEqual(spawned, ['tray_browser'])
                            await asyncio.sleep(0.45)
                            self.assertEqual(shutdown_hits['n'], 1)

        asyncio.run(_run())


if __name__ == '__main__':
    unittest.main()
