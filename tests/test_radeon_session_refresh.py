"""Unit tests for Radeon Cloud automatic session refresh, cookie expiry filtering, and quota parsing."""
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compute import radeon as compute_radeon
import compute_status


class _FakeStore:
    def __init__(self, path: Path, cookies):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text('{}', encoding='utf8')
        self.cookies = list(cookies)
        self.saves = []

    def load(self):
        return list(self.cookies)

    def save(self, cookies):
        self.cookies = list(cookies)
        self.saves.append(list(cookies))


class _FakeResp:
    def __init__(self, status_code, body=None, cookies=None):
        self.status_code = status_code
        self._body = body
        self.cookies = cookies or {}

    def json(self):
        return self._body


class RadeonSessionRefreshTests(unittest.TestCase):
    def test_apply_cookies_drops_expired_access_token_and_preserves_long_lived(self):
        now = time.time()
        cookies = [
            {'name': 'sso_access_token_prod', 'value': 'old', 'domain': '.amd.com.cn', 'path': '/', 'expires': now - 60},
            {'name': 'sso_refresh_token_prod', 'value': 'ref', 'domain': '.amd.com.cn', 'path': '/', 'expires': now + 86400},
            {'name': '__Host-oneclick-china-production', 'value': 'host', 'domain': 'developer.amd.com.cn', 'path': '/', 'secure': True, 'expires': now + 86400},
        ]
        s = requests.Session()
        compute_radeon._apply_cookies(s, cookies, drop_expired=True)
        names = {c.name for c in s.cookies}
        self.assertNotIn('sso_access_token_prod', names)
        self.assertIn('sso_refresh_token_prod', names)
        self.assertIn('__Host-oneclick-china-production', names)

    def test_tier1_http_sso_refresh_recovers_from_401_and_saves_cookies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = time.time()
            store = _FakeStore(root / 'private/radeon-login.dpapi.json', [
                {'name': 'sso_access_token_prod', 'value': 'stale', 'domain': '.amd.com.cn', 'path': '/', 'expires': now - 10},
                {'name': 'sso_refresh_token_prod', 'value': 'ref1', 'domain': '.amd.com.cn', 'path': '/', 'expires': now + 86400},
            ])

            class FakeSession:
                def __init__(self):
                    self.headers = {}
                    self.cookies = requests.cookies.RequestsCookieJar()

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def get(self, url, **kwargs):
                    if url == compute_radeon.RADEON_SSO_LOGIN_URL:
                        self.cookies.set('sso_access_token_prod', 'fresh-tok', domain='.amd.com.cn', path='/', expires=now + 43200)
                        return _FakeResp(200)
                    if url == compute_radeon.RADEON_HOME_URL:
                        return _FakeResp(200)
                    if url == compute_radeon.RADEON_STATUS_URL:
                        if self.cookies.get('sso_access_token_prod') == 'fresh-tok':
                            return _FakeResp(200, {'status': 'ready', 'ready': True, 'credits_remaining': 42.5})
                        return _FakeResp(401, {'detail': 'Login required'})
                    return _FakeResp(404)

            state, data, cookies = compute_radeon.radeon_status_with_refresh(
                {'workbench_root': str(root)},
                secret_store_fn=lambda c, p: store,
                session_fn=FakeSession,
                allow_browser_fallback=False,
                root=root,
            )
            self.assertEqual(state, 'ready')
            self.assertEqual(data['credits_remaining'], 42.5)
            self.assertEqual(len(store.saves), 1)
            saved_map = {c['name']: c['value'] for c in store.cookies}
            self.assertEqual(saved_map.get('sso_access_token_prod'), 'fresh-tok')
            self.assertEqual(saved_map.get('sso_refresh_token_prod'), 'ref1')

    def test_tier2_chrome_fallback_recovers_when_http_sso_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            now = time.time()
            store = _FakeStore(root / 'private/radeon-login.dpapi.json', [
                {'name': 'sso_access_token_prod', 'value': 'dead', 'domain': '.amd.com.cn', 'path': '/', 'expires': now + 1000},
            ])

            class FakeSession:
                def __init__(self):
                    self.headers = {}
                    self.cookies = requests.cookies.RequestsCookieJar()

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def get(self, url, **kwargs):
                    if url == compute_radeon.RADEON_STATUS_URL and self.cookies.get('sso_access_token_prod') == 'from-chrome':
                        return _FakeResp(200, {'status': 'ready', 'ready': True, 'credits_remaining': 88})
                    return _FakeResp(401, {'detail': 'Login required'})

            def fake_browser_cookies(discovery, urls, domains):
                return [{'name': 'sso_access_token_prod', 'value': 'from-chrome', 'domain': '.amd.com.cn', 'path': '/', 'expires': now + 43200}]

            state, data, _ = compute_radeon.radeon_status_with_refresh(
                {'workbench_root': str(root), 'browser_discovery': 'chrome'},
                secret_store_fn=lambda c, p: store,
                session_fn=FakeSession,
                browser_cookies_fn=fake_browser_cookies,
                root=root,
            )
            self.assertEqual(state, 'ready')
            self.assertEqual(data['credits_remaining'], 88)
            self.assertEqual(store.saves[-1][0]['value'], 'from-chrome')

    def test_compute_status_radeon_reports_credits_remaining(self):
        with mock.patch.object(
            compute_radeon,
            'radeon_status_with_refresh',
            return_value=('ready', {'status': 'ready', 'ready': True, 'credits_remaining': 123.5}, []),
        ):
            snap = compute_status.radeon({})
        self.assertEqual(snap['login'], 'ready')
        self.assertEqual(snap['runtime'], 'running')
        self.assertEqual(snap['quota'], {'remaining': 123.5, 'unit': 'credits'})
        self.assertEqual(snap['quota_state'], 'reported')


if __name__ == '__main__':
    unittest.main()
