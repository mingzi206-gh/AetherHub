"""Unit tests for zero-bloat built-in WebView2 child windows (login, cookie sync, boot pages)."""
from http.cookies import SimpleCookie
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from compute import builtin_browser
from compute import modelscope as compute_modelscope
from compute import radeon as compute_radeon
import desktop
import release


class _FakeWebviewHost:
    def __init__(self):
        self.opened: list[tuple[str, str, str]] = []
        self.opened_details: list[dict] = []
        self.closed: list[str] = []
        self.open_keys: set[str] = set()
        self.cookies_by_key: dict[str, list] = {}

    def has_window(self, key: str) -> bool:
        return key in self.open_keys

    def open_window(
        self,
        key: str,
        url: str,
        title: str,
        *,
        width: int = 1320,
        height: int = 840,
        seed_cookies=None,
    ) -> bool:
        self.opened.append((key, url, title))
        self.opened_details.append({
            'key': key,
            'url': url,
            'title': title,
            'width': width,
            'height': height,
            'seed_cookies': list(seed_cookies) if seed_cookies is not None else [],
        })
        self.open_keys.add(key)
        return True

    def get_cookies(self, key: str):
        if key not in self.open_keys:
            return None
        return self.cookies_by_key.get(key, [])

    def close_window(self, key: str) -> bool:
        was_open = key in self.open_keys
        self.open_keys.discard(key)
        self.closed.append(key)
        return was_open


def _make_simple_cookie(name: str, value: str, domain: str, *, httponly: bool = True, secure: bool = True):
    c = SimpleCookie()
    c[name] = value
    c[name]['domain'] = domain
    c[name]['path'] = '/'
    c[name]['expires'] = 'Fri, 31 Dec 2030 23:59:59 GMT'
    if httponly:
        c[name]['httponly'] = True
    if secure:
        c[name]['secure'] = True
    return c


class BuiltinBrowserTests(unittest.TestCase):
    def tearDown(self):
        builtin_browser.unregister_host()

    def test_url_routing_keeps_google_oauth_and_general_links_external(self):
        self.assertEqual(
            builtin_browser.is_builtin_platform_url('https://modelscope.cn/my/mynotebook')[0],
            'modelscope',
        )
        self.assertEqual(
            builtin_browser.is_builtin_platform_url('https://www.modelscope.cn/my/mynotebook')[0],
            'modelscope',
        )
        self.assertEqual(
            builtin_browser.is_builtin_platform_url('https://developer.amd.com.cn/radeon/')[0],
            'radeon',
        )
        # Google OAuth blocks embedded WebViews -> must NEVER match built-in subwindow.
        self.assertIsNone(builtin_browser.is_builtin_platform_url('https://accounts.google.com/o/oauth2/auth'))
        self.assertIsNone(builtin_browser.is_builtin_platform_url('https://huggingface.co/unsloth'))
        self.assertIsNone(builtin_browser.is_builtin_platform_url('http://127.0.0.1:18189/'))

    def test_parse_pywebview_simple_cookies_preserves_httponly_and_filters_domains(self):
        raw = [
            _make_simple_cookie('m_session_id', 'tok123', '.modelscope.cn', httponly=True, secure=True),
            _make_simple_cookie('other_site', 'ignore', '.example.com', httponly=False, secure=False),
        ]
        parsed = builtin_browser.parse_pywebview_cookies(raw, {'modelscope.cn', 'www.modelscope.cn'})
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]['name'], 'm_session_id')
        self.assertEqual(parsed[0]['value'], 'tok123')
        self.assertTrue(parsed[0]['httpOnly'])
        self.assertTrue(parsed[0]['secure'])
        self.assertIsNotNone(parsed[0]['expires'])

    def test_desktop_bridge_routes_modelscope_and_radeon_to_builtin_window(self):
        host = _FakeWebviewHost()
        builtin_browser.register_host(host)
        bridge = desktop.DesktopBridge('http://127.0.0.1:18090', lambda: None)

        with mock.patch.object(desktop.webbrowser, 'open') as ext_open:
            self.assertTrue(bridge.open_external('https://modelscope.cn/my/mynotebook'))
            self.assertTrue(bridge.open_external('https://developer.amd.com.cn/radeon/'))
            ext_open.assert_not_called()
            self.assertEqual([x[0] for x in host.opened], ['modelscope', 'radeon'])
            # Bare modelscope.cn is normalized to www.modelscope.cn for reliable Chinese + cookie matching.
            self.assertEqual(host.opened[0][1], 'https://www.modelscope.cn/my/mynotebook')

            # External OAuth & HF links still open in system browser.
            self.assertTrue(bridge.open_external('https://accounts.google.com/o/oauth2/auth'))
            ext_open.assert_called_once_with('https://accounts.google.com/o/oauth2/auth')

    def test_url_normalization_and_saved_cookie_preseeding(self):
        self.assertEqual(
            builtin_browser.normalize_platform_url('modelscope', 'https://modelscope.cn/my/mynotebook?tab=1'),
            'https://www.modelscope.cn/my/mynotebook?tab=1',
        )
        self.assertEqual(
            builtin_browser.normalize_platform_url('radeon', 'https://developer.amd.com.cn/radeon'),
            'https://developer.amd.com.cn/radeon/',
        )

        future_exp = time.time() + 3600
        past_exp = time.time() - 3600

        class _FakeStore:
            def __init__(self, items):
                self._items = items

            def load(self):
                return list(self._items)

        class _FakeCore:
            @staticmethod
            def LoginStore(_root):
                return _FakeStore([
                    {'name': 'm_session_id', 'value': 'ms-ok', 'domain': '.modelscope.cn', 'path': '/', 'expires': future_exp},
                    {'name': 'expired_tok', 'value': 'old', 'domain': '.modelscope.cn', 'path': '/', 'expires': past_exp},
                    {'name': 'modelscope-locale', 'value': 'en_US', 'domain': '.modelscope.cn', 'path': '/'},
                ])

        cfg = {'image_root': 'D:/fake-img', 'workbench_root': 'D:/fake-wb'}
        with mock.patch.object(compute_modelscope, 'load_image_core', return_value=_FakeCore):
            ms_seeded = builtin_browser.load_saved_platform_cookies('modelscope', cfg)
            names = {c['name']: c['value'] for c in ms_seeded}
            self.assertEqual(names.get('m_session_id'), 'ms-ok')
            self.assertNotIn('expired_tok', names)
            self.assertEqual(names.get('modelscope-locale'), 'zh_CN')

            # Explicit re-login omits session cookies but still enforces Chinese locale.
            ms_relogin = builtin_browser.load_saved_platform_cookies('modelscope', cfg, include_session=False)
            self.assertEqual([(c['name'], c['value']) for c in ms_relogin], [('modelscope-locale', 'zh_CN')])

        fake_rad_store = _FakeStore([
            {'name': '__Host-oneclick-china-production', 'value': 'rd-ok', 'domain': 'developer.amd.com.cn', 'path': '/', 'secure': True, 'expires': future_exp},
            {'name': 'stale', 'value': 'dead', 'domain': '.amd.com.cn', 'path': '/', 'expires': past_exp},
        ])
        with mock.patch.object(compute_modelscope, 'secret_store', return_value=fake_rad_store):
            rad_seeded = builtin_browser.load_saved_platform_cookies('radeon', cfg)
            self.assertEqual([c['name'] for c in rad_seeded], ['__Host-oneclick-china-production'])

    def test_window_sizing_clamp_and_popup_classification(self):
        # 1440x960 logical screen fits full 1320x840 desktop layout (covers ModelScope 1280px navbar).
        self.assertEqual(desktop._clamp_child_window_size(1320, 840, screen_logical=(1440, 960)), (1320, 840))
        # Smaller 1280x720 laptop display clamps cleanly with taskbar margin.
        self.assertEqual(desktop._clamp_child_window_size(1320, 840, screen_logical=(1280, 720)), (1232, 656))
        self.assertTrue(desktop._should_allow_native_popup('https://auth.alipay.com/login/index.htm'))
        self.assertTrue(desktop._should_allow_native_popup('about:blank'))
        self.assertFalse(desktop._should_allow_native_popup('https://www.modelscope.cn/my/mynotebook'))
        self.assertTrue(desktop._same_platform_url('https://modelscope.cn/home', 'https://www.modelscope.cn/my/mynotebook'))
        self.assertFalse(desktop._same_platform_url('https://example.com/', 'https://www.modelscope.cn/my/mynotebook'))

    def test_modelscope_builtin_login_opens_window_and_auto_watcher_completes(self):
        host = _FakeWebviewHost()
        builtin_browser.register_host(host)
        saved_cookies = []
        auth_done = threading.Event()

        class _FakeCore:
            class UserError(Exception):
                pass

            class ModelScopeClient:
                def __init__(self, image_root, cookies=None):
                    self.cookies = cookies or []

                def notebooks(self):
                    if not any(c.get('name') == 'm_session_id' for c in self.cookies):
                        raise _FakeCore.UserError('not logged in')
                    return []

                def save_login(self):
                    saved_cookies.extend(self.cookies)

        with tempfile.TemporaryDirectory() as tmp:
            cfg = {'image_root': tmp, 'workbench_root': tmp}
            orig_start = builtin_browser.start_login_watcher

            def _fast_watcher(key, domains, verify_fn, *, on_success=None, **_kw):
                return orig_start(key, domains, verify_fn, on_success=on_success, timeout_sec=5.0, poll_interval=0.05)

            with (
                mock.patch.object(compute_modelscope, 'load_image_core', return_value=_FakeCore),
                mock.patch.object(builtin_browser, 'start_login_watcher', side_effect=_fast_watcher),
            ):
                res = compute_modelscope.interactive_modelscope_login(
                    Path(tmp), cfg, on_authenticated=auth_done.set
                )
                self.assertFalse(res['authenticated'])
                self.assertEqual(res['via'], 'builtin_webview')
                self.assertTrue(host.has_window('modelscope'))

                # Simulate user completing login in built-in WebView2 window.
                host.cookies_by_key['modelscope'] = [
                    _make_simple_cookie('m_session_id', 'ms-live-cookie', '.modelscope.cn')
                ]
                self.assertTrue(auth_done.wait(timeout=3.0))
                self.assertTrue(any(c['name'] == 'm_session_id' for c in saved_cookies))
                self.assertFalse(host.has_window('modelscope'))

    def test_radeon_builtin_login_immediate_import_when_window_open(self):
        host = _FakeWebviewHost()
        builtin_browser.register_host(host)
        host.open_window('radeon', 'https://developer.amd.com.cn/radeon/', 'Radeon')
        host.cookies_by_key['radeon'] = [
            _make_simple_cookie('access_token', 'rd-tok', 'developer.amd.com.cn')
        ]

        class _FakeResp:
            status_code = 200

            def json(self):
                return {'status': 'stopped'}

        class _FakeSess:
            def __init__(self):
                self.headers = {}
                self.cookies = mock.MagicMock()

            def get(self, *_a, **_kw):
                return _FakeResp()

        saved_store = mock.MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {'workbench_root': tmp}
            with (
                mock.patch.object(compute_radeon, 'session', return_value=_FakeSess()),
                mock.patch.object(compute_modelscope, 'secret_store', return_value=saved_store),
            ):
                res = compute_radeon.interactive_radeon_login(Path(tmp), cfg)
                self.assertTrue(res['authenticated'])
                self.assertEqual(res['via'], 'builtin_webview')
                saved_store.save.assert_called_once()
                self.assertFalse(host.has_window('radeon'))

    def test_release_open_boot_page_prefers_builtin_webview(self):
        host = _FakeWebviewHost()
        builtin_browser.register_host(host)
        with mock.patch('webbrowser.open') as ext_open:
            ok_ms = release.Release._open_boot_page({'_allow_boot_page_in_tests': True}, 'modelscope-nvidia')
            ok_rd = release.Release._open_boot_page({'_allow_boot_page_in_tests': True}, 'radeon')
            self.assertTrue(ok_ms)
            self.assertTrue(ok_rd)
            ext_open.assert_not_called()
            self.assertEqual([x[0] for x in host.opened], ['modelscope', 'radeon'])


if __name__ == '__main__':
    unittest.main()
