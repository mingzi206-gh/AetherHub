"""Tests for AetherHub v0.2.4: ModelScope official AccessToken login, auto-refresh on expiry, CLI & HTTP routes."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase
import requests

import app as app_mod
from bootstrap import configuration
from compute import modelscope as compute_ms
import compute_status
import desktop
from gateway import Attention


class _FakeLoginResp:
    def __init__(self, status_code=200, body=None, cookies=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body if body is not None else {'Success': True, 'Code': 200, 'Data': {'Username': 'tester'}}
        self._cookies = cookies or {}

    def json(self):
        return self._body


class _FakeHttpSession:
    def __init__(self, *, status_code=200, set_session_cookie=True):
        self.cookies = requests.cookies.RequestsCookieJar()
        self._status_code = status_code
        self._set_session_cookie = set_session_cookie
        self.calls = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json))
        if self._status_code == 200 and self._set_session_cookie:
            self.cookies.set('m_session_id', 'ms_' + 'live_session_024', domain='.modelscope.cn', path='/')
            self.cookies.set('csrf_token', 'csrf_' + '024', domain='.modelscope.cn', path='/')
        return _FakeLoginResp(self._status_code)

    def close(self):
        pass


class _FakeCoreModule:
    class UserError(Exception):
        pass

    class LoginRequired(UserError):
        pass

    def __init__(self, *, notebooks_rows=None, expire_first=False):
        self.saved_cookies = []
        self.notebooks_rows = notebooks_rows if notebooks_rows is not None else [
            {'InstanceId': 'nb-amd-1', 'AcceleratorType': 'AMD', 'ResourceType': 'free', 'Status': 'Stopped'},
            {'InstanceId': 'nb-gpu-1', 'AcceleratorType': 'GPU', 'ResourceType': 'free', 'Status': 'Running'},
        ]
        self.expire_first = expire_first
        self.calls = 0
        parent = self

        class _Client:
            def __init__(self, root, cookies=None):
                self.root = Path(root)
                self.cookies = cookies

            def notebooks(self):
                parent.calls += 1
                if parent.expire_first and parent.calls == 1 and self.cookies is None:
                    raise _FakeCoreModule.LoginRequired('expired')
                return list(parent.notebooks_rows)

            def save_login(self):
                parent.saved_cookies.append(self.cookies)
                p = self.root / 'private' / 'modelscope-login.dpapi.json'
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text('{"saved":true}', encoding='utf8')

        self.ModelScopeClient = _Client


class TestModelScopeOfficialTokenLogin(unittest.TestCase):
    def test_login_with_token_exchanges_session_saves_token_and_auto_refreshes_on_expiry(self):
        synth_tok = 'ms_' + 'official_admin_token_024'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg = configuration(tmp_root)
            cfg['image_root'] = str(tmp_root)
            fake_core = _FakeCoreModule()

            res = compute_ms.login_modelscope_with_token(
                cfg,
                synth_tok,
                root=tmp_root,
                session_fn=lambda: _FakeHttpSession(),
                load_image_core_fn=lambda _c: fake_core,
            )
            self.assertTrue(res['authenticated'])
            self.assertEqual(res['via'], 'access_token')
            self.assertTrue(res['auto_refresh'])
            self.assertEqual(res['notebooks_count'], 2)
            self.assertTrue(compute_ms.has_modelscope_access_token(cfg, root=tmp_root))
            self.assertEqual(compute_ms.load_modelscope_access_token(cfg, root=tmp_root), synth_tok)

            # Reject missing m_session_id in response
            with self.assertRaises(Attention):
                compute_ms.login_modelscope_with_token(
                    cfg,
                    synth_tok,
                    root=tmp_root,
                    session_fn=lambda: _FakeHttpSession(set_session_cookie=False),
                    load_image_core_fn=lambda _c: fake_core,
                )

            # compute_status.modelscope auto-refreshes silently when session expires
            expiring_core = _FakeCoreModule(expire_first=True)
            with (
                mock.patch('providers.load_image_core', return_value=expiring_core),
                mock.patch.object(compute_ms, 'load_image_core', return_value=expiring_core),
                mock.patch.object(compute_ms, 'session', side_effect=lambda: _FakeHttpSession()),
            ):
                snaps = compute_status.modelscope(cfg)
            self.assertEqual(snaps['modelscope-nvidia']['login'], 'ready')
            self.assertEqual(snaps['modelscope-nvidia']['runtime'], 'running')
            self.assertEqual(snaps['modelscope-nvidia']['auth_mode'], 'token')
            self.assertEqual(snaps['modelscope-amd']['runtime'], 'stopped')

    def test_cli_auth_modelscope_token_file_and_doctor(self):
        synth_tok = 'ms_' + 'cli_token_file_024'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            tf = tmp_root / 'ms-tok.json'
            tf.write_text(json.dumps({'token': synth_tok}), encoding='utf8')
            out = io.StringIO()
            with mock.patch.object(
                compute_ms,
                'login_modelscope_with_token',
                return_value={'saved': True, 'authenticated': True, 'via': 'access_token', 'auto_refresh': True},
            ) as m_login:
                with mock.patch('sys.stdout', out):
                    rc = desktop.main(['auth', 'modelscope', '--token-file', str(tf), '--home', str(tmp_root)])
            self.assertEqual(rc, 0)
            self.assertEqual(m_login.call_args.args[1], synth_tok)
            body = json.loads(out.getvalue())
            self.assertTrue(body['ok'])
            self.assertEqual(body['via'], 'access_token')
            self.assertNotIn(synth_tok, out.getvalue())


class TestHttpModelScopeTokenRoute(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        cfg = configuration(self._root)
        cfg['host'] = '0.0.0.0'
        cfg['admin_token'] = 'ah-v024-' + 'admin-secret'
        self._admin_tok = cfg['admin_token']
        return app_mod.create_app(cfg)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_http_login_modelscope_accepts_access_token(self):
        base_h = {'X-AetherHub-Admin-Token': self._admin_tok}
        r_st = await self.client.get('/api/state', headers=base_h)
        csrf = (await r_st.json())['csrf']
        post_h = {**base_h, 'X-Workbench-Token': csrf}

        synth_tok = 'ms_' + 'http_token_024'
        with mock.patch.object(
            compute_ms,
            'login_modelscope_with_token',
            return_value={'saved': True, 'authenticated': True, 'via': 'access_token', 'message': 'ok'},
        ) as m_tok:
            r = await self.client.post(
                '/api/compute/login/modelscope',
                json={'access_token': synth_tok},
                headers=post_h,
            )
            self.assertEqual(r.status, 200)
            data = await r.json()
            self.assertTrue(data['authenticated'])
            self.assertEqual(data['via'], 'access_token')
            self.assertEqual(m_tok.call_args.args[1], synth_tok)


if __name__ == '__main__':
    unittest.main()
