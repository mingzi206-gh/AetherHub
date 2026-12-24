"""Tests for AetherHub v0.2.1: ephemeral HTTPS tunnel failover + headless Playwright remote browser login canvas."""
import asyncio
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import aiohttp
from aiohttp.test_utils import AioHTTPTestCase

import app as app_mod
from bootstrap import configuration
from compute import ephemeral_tunnel, remote_browser_auth
import desktop


class TestDomainAllowlistAndTunnelFailover(unittest.TestCase):
    def test_strict_domain_allowlist_blocks_ssrf_and_unrelated_hosts(self):
        # Allowed ModelScope & Aliyun / QR login domains
        self.assertTrue(remote_browser_auth.is_url_allowed('modelscope', 'https://www.modelscope.cn/login'))
        self.assertTrue(remote_browser_auth.is_url_allowed('modelscope', 'https://account.aliyun.com/login/login.htm'))
        self.assertTrue(remote_browser_auth.is_url_allowed('modelscope', 'https://auth.alipay.com/login/index.htm'))
        self.assertTrue(remote_browser_auth.is_url_allowed('modelscope', 'https://login.dingtalk.com/oauth2/auth'))
        self.assertTrue(remote_browser_auth.is_url_allowed('modelscope', 'https://open.weixin.qq.com/connect/qrconnect'))
        self.assertTrue(remote_browser_auth.is_url_allowed('modelscope', 'about:blank'))

        # Blocked SSRF / private / file / arbitrary external sites
        for blocked in (
            'file:///etc/passwd',
            'http://127.0.0.1:18090/api/state',
            'http://localhost:8080/',
            'http://169.254.169.254/latest/meta-data/',
            'http://10.0.0.1/admin',
            'http://192.168.1.1/',
            'https://evil-modelscope.cn.attacker.com/login',
            'https://example.com/',
            'javascript:alert(1)',
        ):
            self.assertFalse(remote_browser_auth.is_url_allowed('modelscope', blocked), f'Should block {blocked}')

    def test_ephemeral_tunnel_failover_chain_prefers_ssh_when_cloudflared_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tun = ephemeral_tunnel.EphemeralTunnel(19991, data_root=Path(tmp), allow_download_cf=False)
            tried = []

            def _fake_spawn(provider, cmd, pattern, **kw):
                tried.append(provider)
                if provider == 'pinggy':
                    tun.public_url = 'https://demo-123.a.free.pinggy.link'
                    tun.provider = 'pinggy'
                    return tun.public_url
                return ''

            with (
                mock.patch.object(ephemeral_tunnel, 'find_cloudflared', return_value=None),
                mock.patch('shutil.which', return_value='/usr/bin/ssh'),
                mock.patch.object(tun, '_try_spawn', side_effect=_fake_spawn),
            ):
                url, prov = tun.start()
            self.assertEqual(tried, ['localhost.run', 'pinggy'])
            self.assertEqual(prov, 'pinggy')
            self.assertEqual(url, 'https://demo-123.a.free.pinggy.link')


class _MockBrowserDriver:
    """In-memory mock Playwright driver for full live aiohttp HTTP + WebSocket end-to-end tests."""

    def __init__(self, *, inject_cookie_after_text=True):
        self.inputs = []
        self.closed = False
        self.cookies = []
        self._on_frame = None
        self._inject_cookie_after_text = inject_cookie_after_text

    async def start(self, on_frame):
        self._on_frame = on_frame
        await on_frame('ZmFrZWpwZWc=')  # base64("fakejpeg")

    async def handle_input(self, msg):
        self.inputs.append(msg)
        if self._inject_cookie_after_text and msg.get('type') == 'text':
            # Simulate ModelScope setting HttpOnly m_session_id after user completes SMS/QR login
            self.cookies = [
                {
                    'name': 'm_session_id',
                    'value': 'ms_' + 'httponly_live_session_999',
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


class TestRemoteBrowserLoginLiveWebSocket(unittest.TestCase):
    def test_live_websocket_canvas_captures_httponly_cookie_and_auto_destructs(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                cfg = configuration(tmp_root)
                driver = _MockBrowserDriver()
                saved_calls = []

                def _fake_save(_cfg, prov, cookies, *, root):
                    saved_calls.append((prov, cookies))
                    return {'storage': 'encrypted', 'message': '魔搭登录态已保存'}

                with mock.patch.object(remote_browser_auth, '_save_captured_cookies', side_effect=_fake_save):
                    server_task = asyncio.create_task(
                        remote_browser_auth.run_remote_login_server(
                            cfg,
                            'modelscope',
                            use_tunnel=False,
                            ttl_sec=60,
                            root=tmp_root,
                            driver_factory=lambda: driver,
                        )
                    )
                    # Wait until status file publishes the one-time login_url
                    login_url = ''
                    for _ in range(40):
                        st = remote_browser_auth.read_remote_auth_status(cfg, root=tmp_root)
                        if st.get('status') == 'waiting' and st.get('login_url'):
                            login_url = st['login_url']
                            break
                        await asyncio.sleep(0.1)
                    self.assertTrue(login_url.startswith('http://127.0.0.1:'))

                    base, token = login_url.rsplit('/s/', 1)
                    async with aiohttp.ClientSession() as client:
                        # Wrong token must 404
                        async with client.get(f'{base}/s/wrong-token-123') as bad_r:
                            self.assertEqual(bad_r.status, 404)

                        # Valid one-time token serves interactive canvas HTML with no-store
                        async with client.get(login_url) as ok_r:
                            self.assertEqual(ok_r.status, 200)
                            self.assertEqual(ok_r.headers.get('Cache-Control'), 'no-store')
                            html = await ok_r.text()
                            self.assertIn('一次性安全登录窗', html)

                        # Connect WebSocket, receive frame, simulate slider drag + SMS text entry
                        ws_url = login_url.replace('http://', 'ws://') + '/ws'
                        done_msg = None
                        async with client.ws_connect(ws_url) as ws:
                            first = await ws.receive_json(timeout=5)
                            self.assertEqual(first['type'], 'frame')
                            self.assertEqual(first['data'], 'ZmFrZWpwZWc=')

                            await ws.send_json({'type': 'mousedown', 'x': 100, 'y': 200})
                            await ws.send_json({'type': 'mousemove', 'x': 260, 'y': 200})
                            await ws.send_json({'type': 'mouseup', 'x': 260, 'y': 200})
                            await ws.send_json({'type': 'text', 'text': '123456'})

                            async for m in ws:
                                if m.type == aiohttp.WSMsgType.TEXT:
                                    payload = json.loads(m.data)
                                    if payload.get('type') == 'done':
                                        done_msg = payload
                                        break

                    res = await asyncio.wait_for(server_task, timeout=10)
                    self.assertTrue(res['ok'])
                    self.assertEqual(res['status'], 'authorized')
                    self.assertTrue(res['authenticated'])
                    self.assertIsNotNone(done_msg)
                    self.assertTrue(driver.closed)
                    self.assertEqual(len(saved_calls), 1)
                    self.assertEqual(saved_calls[0][0], 'modelscope')
                    self.assertEqual(saved_calls[0][1][0]['name'], 'm_session_id')
                    self.assertTrue(any(ev.get('type') == 'mousemove' for ev in driver.inputs))

        asyncio.run(_run())

    def test_cancel_event_destroys_session_immediately(self):
        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                tmp_root = Path(tmp)
                cfg = configuration(tmp_root)
                driver = _MockBrowserDriver(inject_cookie_after_text=False)
                server_task = asyncio.create_task(
                    remote_browser_auth.run_remote_login_server(
                        cfg,
                        'modelscope',
                        use_tunnel=False,
                        ttl_sec=60,
                        root=tmp_root,
                        driver_factory=lambda: driver,
                    )
                )
                login_url = ''
                for _ in range(40):
                    st = remote_browser_auth.read_remote_auth_status(cfg, root=tmp_root)
                    if st.get('status') == 'waiting' and st.get('login_url'):
                        login_url = st['login_url']
                        break
                    await asyncio.sleep(0.1)
                self.assertTrue(login_url)

                async with aiohttp.ClientSession() as client:
                    async with client.ws_connect(login_url.replace('http://', 'ws://') + '/ws') as ws:
                        await ws.receive_json(timeout=5)
                        await ws.send_json({'type': 'cancel'})
                        closed_msg = await ws.receive_json(timeout=5)
                        self.assertEqual(closed_msg['type'], 'closed')

                res = await asyncio.wait_for(server_task, timeout=10)
                self.assertFalse(res['ok'])
                self.assertEqual(res['status'], 'cancelled')
                self.assertTrue(driver.closed)

        asyncio.run(_run())


class TestCliAndHttpRemoteBrowserRoutes(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        cfg = configuration(self._root)
        cfg['host'] = '0.0.0.0'
        cfg['admin_token'] = 'ah-v021-' + 'test-admin-secret'
        self._admin_tok = cfg['admin_token']
        return app_mod.create_app(cfg)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_http_remote_browser_start_status_stop_and_cli_status(self):
        base_headers = {'X-AetherHub-Admin-Token': self._admin_tok}
        r_state = await self.client.get('/api/state', headers=base_headers)
        self.assertEqual(r_state.status, 200)
        csrf = (await r_state.json())['csrf']
        headers = {'X-AetherHub-Admin-Token': self._admin_tok, 'X-Workbench-Token': csrf}

        r_idle = await self.client.get('/api/compute/auth/remote-browser/status', headers=base_headers)
        self.assertEqual(r_idle.status, 200)
        self.assertEqual((await r_idle.json())['status'], 'idle')

        fake_started = {
            'ok': True,
            'session_id': 'rb_demo',
            'provider': 'modelscope',
            'status': 'waiting',
            'login_url': 'https://demo.lhr.life/s/abc',
            'authenticated': False,
        }
        with mock.patch.object(remote_browser_auth, 'start_remote_auth_daemon', return_value=fake_started):
            r_start = await self.client.post(
                '/api/compute/auth/remote-browser/start',
                json={'provider': 'modelscope', 'tunnel': True},
                headers=headers,
            )
            self.assertEqual(r_start.status, 200)
            body = await r_start.json()
            self.assertEqual(body['login_url'], 'https://demo.lhr.life/s/abc')

        r_stop = await self.client.post('/api/compute/auth/remote-browser/stop', json={}, headers=headers)
        self.assertEqual(r_stop.status, 200)
        self.assertTrue((await r_stop.json())['ok'])

        # CLI `aetherhub auth modelscope --status --home <tmp>` returns clean JSON
        out = io.StringIO()
        with mock.patch('sys.stdout', out):
            rc = desktop.main(['auth', 'modelscope', '--status', '--home', str(self._root)])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(out.getvalue())['status'], 'idle')


if __name__ == '__main__':
    unittest.main()
