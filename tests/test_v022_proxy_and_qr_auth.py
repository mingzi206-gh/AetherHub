"""Tests for AetherHub v0.2.2: sandbox HTTP(S)_PROXY + MITM CA adaptation and zero-tunnel chat QR login (--qr)."""
import asyncio
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase

import app as app_mod
from bootstrap import configuration
from compute import remote_browser_auth
import desktop
import gateway


class TestSandboxProxyAndMitmCa(unittest.TestCase):
    def test_gateway_session_respects_env_proxy_and_ssl_cert_while_bypassing_loopback(self):
        clean_env = {k: v for k, v in os.environ.items() if k.upper() not in {
            'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE',
        }}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            s_direct = gateway.session()
            self.assertFalse(s_direct.trust_env)
            self.assertIsNone(remote_browser_auth.resolve_playwright_proxy())
            self.assertFalse(remote_browser_auth.should_ignore_https_errors())

        with tempfile.TemporaryDirectory() as tmp:
            ca_file = Path(tmp) / 'mitm-ca.pem'
            ca_file.write_text('-----BEGIN CERTIFICATE-----\nTEST\n-----END CERTIFICATE-----\n', encoding='utf8')
            proxy_env = {
                **clean_env,
                'HTTPS_PROXY': 'http://alice:s%40cret@10.0.0.5:8080',
                'SSL_CERT_FILE': str(ca_file),
            }
            with mock.patch.dict(os.environ, proxy_env, clear=True):
                s_proxy = gateway.session()
                self.assertTrue(s_proxy.trust_env)

                ext = s_proxy.merge_environment_settings('https://developer.amd.com.cn/radeon/api/cli/account', {}, None, True, None)
                self.assertEqual(ext['proxies'].get('https'), 'http://alice:s%40cret@10.0.0.5:8080')
                self.assertEqual(ext['verify'], str(ca_file))

                local = s_proxy.merge_environment_settings('http://127.0.0.1:18090/api/state', {}, None, True, None)
                self.assertIsNone(local['proxies'].get('http'))
                self.assertIsNone(local['proxies'].get('https'))

                pw_proxy = remote_browser_auth.resolve_playwright_proxy()
                self.assertEqual(pw_proxy['server'], 'http://10.0.0.5:8080')
                self.assertEqual(pw_proxy['username'], 'alice')
                self.assertEqual(pw_proxy['password'], 's@cret')
                self.assertIn('127.0.0.1', pw_proxy['bypass'])
                # C18: regular HTTPS_PROXY / SSL_CERT_FILE must never silently disable TLS verification
                self.assertFalse(remote_browser_auth.should_ignore_https_errors())
            with mock.patch.dict(os.environ, {**proxy_env, 'AETHERHUB_REMOTE_AUTH_INSECURE_TLS': '1'}, clear=True):
                self.assertTrue(remote_browser_auth.should_ignore_https_errors())


class _FakeQrDriver:
    def __init__(self):
        self.started = False
        self.qr_activated = False
        self.actions = []
        self.cookies = []
        self.closed = False

    async def start(self):
        self.started = True

    async def activate_qr_view(self):
        self.qr_activated = True

    async def capture_qr(self, out_qr: Path, out_page: Path):
        # Minimal valid 1x1 PNG header bytes
        png = b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR'
        out_qr.write_bytes(png)
        out_page.write_bytes(png)
        return {'cropped': True, 'url': 'https://www.modelscope.cn/login'}

    async def perform_action(self, cmd):
        self.actions.append(cmd)
        if cmd.get('action') == 'type' and cmd.get('text') == '654321':
            self.cookies = [
                {
                    'name': 'm_session_id',
                    'value': 'ms_' + 'qr_httponly_cookie_v022',
                    'domain': '.modelscope.cn',
                    'path': '/',
                    'httpOnly': True,
                    'secure': True,
                }
            ]

    async def get_cookies(self):
        return list(self.cookies)

    async def close(self):
        self.closed = True


class TestZeroTunnelQrLoginLifecycle(unittest.TestCase):
    def test_qr_session_captures_png_handles_actions_and_cleans_up_on_login(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                cfg = configuration(tmp_root)
                driver = _FakeQrDriver()
                saved = []

                def _fake_save(_cfg, prov, cookies, *, root):
                    saved.append((prov, cookies))
                    return {'storage': 'encrypted', 'message': '魔搭扫码登录成功'}

                with mock.patch.object(remote_browser_auth, '_save_captured_cookies', side_effect=_fake_save):
                    task = asyncio.create_task(
                        remote_browser_auth.run_qr_login_session(
                            cfg,
                            'modelscope',
                            ttl_sec=60,
                            root=tmp_root,
                            driver_factory=lambda: driver,
                        )
                    )
                    # Wait until QR PNG is published
                    st = {}
                    for _ in range(40):
                        st = remote_browser_auth.read_remote_auth_status(cfg, root=tmp_root)
                        if st.get('status') == 'waiting' and st.get('qr_image'):
                            break
                        await asyncio.sleep(0.1)
                    self.assertEqual(st.get('mode'), 'qr')
                    self.assertTrue(Path(st['qr_image']).is_file())
                    self.assertTrue(Path(st['page_image']).is_file())
                    self.assertTrue(driver.qr_activated)

                    # Send refresh, click, and type actions cleanly via helper thread
                    r_ref = await asyncio.to_thread(remote_browser_auth.send_remote_auth_action, cfg, 'refresh', root=tmp_root)
                    self.assertTrue(r_ref['ok'])
                    r_clk = await asyncio.to_thread(remote_browser_auth.send_remote_auth_action, cfg, 'click', x=520, y=310, root=tmp_root)
                    self.assertTrue(r_clk['ok'])
                    r_typ = await asyncio.to_thread(remote_browser_auth.send_remote_auth_action, cfg, 'type', text='654321', root=tmp_root)
                    self.assertTrue(r_typ['ok'])

                    res = await asyncio.wait_for(task, timeout=10)
                    self.assertTrue(res['ok'])
                    self.assertEqual(res['status'], 'authorized')
                    self.assertTrue(driver.closed)
                    self.assertEqual(len(saved), 1)
                    self.assertEqual(saved[0][1][0]['name'], 'm_session_id')
                    # Temporary QR/page PNGs must be scrubbed on completion
                    self.assertFalse(Path(st['qr_image']).exists())
                    self.assertFalse(Path(st['page_image']).exists())

        asyncio.run(_run())


class TestQrCliAndHttpEndpoints(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        cfg = configuration(self._root)
        cfg['host'] = '0.0.0.0'
        cfg['admin_token'] = 'ah-v022-' + 'admin-tok'
        self._admin_tok = cfg['admin_token']
        return app_mod.create_app(cfg)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_qr_cli_start_and_http_qr_image_and_action_routes(self):
        # 1) CLI `aetherhub auth modelscope --qr --start` passes mode='qr', use_tunnel=False
        fake_res = {
            'ok': True,
            'mode': 'qr',
            'status': 'waiting',
            'qr_image': str(self._root / 'private/modelscope-qr.png'),
        }
        out = io.StringIO()
        with mock.patch.object(remote_browser_auth, 'start_remote_auth_daemon', return_value=fake_res) as m_start:
            with mock.patch('sys.stdout', out):
                rc = desktop.main(['auth', 'modelscope', '--qr', '--start', '--home', str(self._root)])
        self.assertEqual(rc, 0)
        self.assertEqual(m_start.call_args.kwargs.get('mode'), 'qr')
        self.assertFalse(m_start.call_args.kwargs.get('use_tunnel'))
        self.assertEqual(json.loads(out.getvalue())['mode'], 'qr')

        # 2) HTTP /api/compute/auth/remote-browser/qr serves PNG with no-store
        qr_file = self._root / 'private/modelscope-qr.png'
        qr_file.parent.mkdir(parents=True, exist_ok=True)
        qr_file.write_bytes(b'\x89PNG\r\n\x1a\nFAKEQR')
        remote_browser_auth._write_status(self._root, {
            'status': 'waiting',
            'mode': 'qr',
            'qr_image': str(qr_file),
            'expires_at': 4102444800,
        })
        base_h = {'X-AetherHub-Admin-Token': self._admin_tok}
        r_qr = await self.client.get('/api/compute/auth/remote-browser/qr', headers=base_h)
        self.assertEqual(r_qr.status, 200)
        self.assertEqual(r_qr.content_type, 'image/png')
        self.assertEqual(r_qr.headers.get('Cache-Control'), 'no-store')
        self.assertTrue((await r_qr.read()).startswith(b'\x89PNG'))

        # 3) HTTP /api/compute/auth/remote-browser/action dispatches cleanly
        r_st = await self.client.get('/api/state', headers=base_h)
        csrf = (await r_st.json())['csrf']
        post_h = {**base_h, 'X-Workbench-Token': csrf}
        with mock.patch.object(remote_browser_auth, 'send_remote_auth_action', return_value={'ok': True, 'status': 'waiting'}) as m_act:
            r_act = await self.client.post('/api/compute/auth/remote-browser/action', json={'action': 'refresh'}, headers=post_h)
            self.assertEqual(r_act.status, 200)
            self.assertTrue((await r_act.json())['ok'])
            self.assertEqual(m_act.call_args.args[1], 'refresh')


if __name__ == '__main__':
    unittest.main()
