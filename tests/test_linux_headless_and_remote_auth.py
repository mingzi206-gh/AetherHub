"""Tests for Linux/Meta Muse headless mode, remote admin-token auth, cookie import, Cloudflare TLS retry, and Colab stop ownership."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase
import requests

import app as app_mod
import colab_shutdown
from compute import modelscope as compute_modelscope
from compute import radeon as compute_radeon
import desktop
import language_options


class LinuxHeadlessAndLiveBugfixTests(unittest.TestCase):
    def test_verify_connection_retries_transient_https_ssl_error_on_quick_tunnel(self):
        calls = {'n': 0}

        class _OkResp:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return {'data': [{'id': 'workbench/qwen4-heresy-q4:q4_k_m'}], 'default_generation_settings': {'n_ctx': 16384}}

        class _FakeClient:
            def get(self, url, **_kw):
                if url.endswith('/models'):
                    calls['n'] += 1
                    if calls['n'] < 3:
                        raise requests.exceptions.SSLError('SSLEOFError during Cloudflare cert propagation')
                    return _OkResp()
                return _OkResp()

        sel = {'provider': 'colab-t4', 'model': 'qwen4-heresy-q4', 'context': 16384}
        val = {'base_url': 'https://example-quick.trycloudflare.com/v1', 'api_key': 'k', 'engine': 'llama.cpp'}
        with (
            mock.patch.object(language_options, 'session', return_value=_FakeClient()),
            mock.patch.object(language_options.time, 'sleep'),
        ):
            out = language_options.verify_connection(val, sel, chat=False)
        self.assertEqual(calls['n'], 3)
        self.assertTrue(out['passed'])
        self.assertEqual(out['context'], 16384)

    def test_colab_stop_script_recognizes_detached_server_pid_when_setup_exited(self):
        src = colab_shutdown.stop_script('/content/ai-workbench-qwen4-16384', 23766, 'colab-t4:qwen4:16384')
        compile(src, 'colab-stop-check', 'exec')
        self.assertIn("('tunnel_watchdog.pid','cloudflared.pid','server.pid')", src)
        self.assertIn('child_pids.append(cpid)', src)
        self.assertIn('owned_pid=True', src)

    def test_headless_cookie_header_parsing_and_import_for_radeon_and_modelscope(self):
        # Test Radeon Cookie header parsing (auto-assigns .amd.com.cn to sso_* cookies)
        parsed = compute_radeon.parse_cookie_input(
            'Cookie: __Host-oneclick-china-production=abc123; sso_access_token_prod=xyz789; foo=bar',
            'developer.amd.com.cn',
            compute_radeon.RADEON_DOMAINS,
        )
        by_name = {c['name']: c for c in parsed}
        self.assertEqual(by_name['__Host-oneclick-china-production']['domain'], 'developer.amd.com.cn')
        self.assertEqual(by_name['sso_access_token_prod']['domain'], '.amd.com.cn')

        # Test Radeon import saves verified cookies without echoing plaintext values
        class _OkSess:
            def __init__(self):
                self.headers = {}
                self.cookies = mock.MagicMock()

            def get(self, *_a, **_kw):
                r = mock.MagicMock()
                r.status_code = 200
                r.json.return_value = {'status': 'not_found'}
                return r

            def close(self):
                pass

        saved_store = mock.MagicMock()
        res_r = compute_radeon.import_radeon_cookie_header(
            {},
            '__Host-oneclick-china-production=secret_val_123',
            secret_store_fn=lambda *_a, **_kw: saved_store,
            session_fn=_OkSess,
        )
        self.assertTrue(res_r['authenticated'])
        self.assertEqual(res_r['via'], 'cookie_import')
        self.assertNotIn('secret_val_123', json.dumps(res_r))
        saved_store.save.assert_called_once()

        # Test ModelScope cookie header import
        saved_ms = []

        class _FakeCore:
            class UserError(Exception):
                pass

            class ModelScopeClient:
                def __init__(self, _root, cookies=None):
                    self.cookies = cookies or []

                def notebooks(self):
                    if not any(c['name'] == 'm_session_id' for c in self.cookies):
                        raise _FakeCore.UserError('missing session')
                    return []

                def save_login(self):
                    saved_ms.extend(self.cookies)

        res_m = compute_modelscope.import_modelscope_cookie_header(
            {'image_root': '/tmp/fake'},
            'm_session_id=ms_secret_999; csrf_token=tok1',
            load_image_core_fn=lambda _cfg: _FakeCore,
        )
        self.assertTrue(res_m['authenticated'])
        self.assertEqual(res_m['via'], 'cookie_import')
        self.assertNotIn('ms_secret_999', json.dumps(res_m))
        self.assertTrue(any(c['name'] == 'm_session_id' for c in saved_ms))

    def test_oss_linux_and_windows_packaging_artifacts_present_and_clean(self):
        root = Path(__file__).resolve().parent.parent
        required = [
            'LICENSE',
            'NOTICE',
            'README.md',
            'README_ZH.md',
            'SECURITY.md',
            'CONTRIBUTING.md',
            'pyproject.toml',
            'Dockerfile',
            'docker-compose.yml',
            'deploy/aetherhub.service',
            'scripts/install-linux.sh',
            'scripts/build-windows-portable.ps1',
            '.gitattributes',
            '.github/workflows/ci.yml',
            '.github/workflows/release.yml',
        ]
        for rel in required:
            p = root / rel
            self.assertTrue(p.is_file(), f'Missing OSS packaging artifact: {rel}')
            text = p.read_text(encoding='utf8')
            self.assertNotIn('C:\\Users\\', text, f'Personal Windows path leaked in {rel}')
            self.assertNotIn('D:\\github', text, f'Personal workspace path leaked in {rel}')
            self.assertNotIn('D:/github', text, f'Personal workspace path leaked in {rel}')


class RemoteAdminTokenAuthTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.admin_secret = 'ah-test-' + 'remote-' + 'token-998877'
        cfg = {
            'host': '0.0.0.0',
            'port': 18099,
            'workbench_root': self._tmp.name,
            'image_root': self._tmp.name,
            'admin_token': self.admin_secret,
            'local_runtime': {'ollama_url': 'http://127.0.0.1:11434', 'llama_url': '', 'llama_server_path': '', 'engine': 'auto'},
        }
        return app_mod.create_app(cfg)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_non_loopback_mode_requires_admin_token_and_supports_cookie_login(self):
        # 1) Unauthenticated access to / and /api/state is blocked with 401
        r_home = await self.client.get('/')
        self.assertEqual(r_home.status, 401)
        self.assertIn('AetherHub', await r_home.text())

        r_state = await self.client.get('/api/state')
        self.assertEqual(r_state.status, 401)

        # 2) Auth status reports required=True, authenticated=False
        r_st = await self.client.get('/api/auth/status')
        self.assertEqual(r_st.status, 200)
        st_json = await r_st.json()
        self.assertTrue(st_json['required'])
        self.assertFalse(st_json['authenticated'])

        # 3) Header token unlocks /api/state and reports runtime_env.remote_auth=True
        r_ok = await self.client.get('/api/state', headers={'X-AetherHub-Admin-Token': self.admin_secret})
        self.assertEqual(r_ok.status, 200)
        ok_data = await r_ok.json()
        self.assertTrue(ok_data['runtime_env']['remote_auth'])

        # 4) Wrong login rejected; valid /api/auth/login sets HttpOnly cookie allowing subsequent GET /api/state
        r_bad = await self.client.post('/api/auth/login', json={'token': 'wrong'})
        self.assertEqual(r_bad.status, 401)

        r_login = await self.client.post('/api/auth/login', json={'token': self.admin_secret})
        self.assertEqual(r_login.status, 200)
        r_after = await self.client.get('/api/state')
        self.assertEqual(r_after.status, 200)

        # 5) /v1/models remains gated by its own gateway API key (not admin token)
        r_v1 = await self.client.get('/v1/models')
        self.assertEqual(r_v1.status, 401)


if __name__ == '__main__':
    unittest.main()
