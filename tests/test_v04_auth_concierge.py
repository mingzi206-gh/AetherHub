"""Tests for AetherHub v0.4 M1: Zero-Friction Agent-Assisted Auth Concierge."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlsplit
import urllib.error
import urllib.request

from aiohttp.test_utils import AioHTTPTestCase

import app as app_mod
from bootstrap import configuration
from compute import auth_concierge


class AuthConciergeUnitTests(unittest.TestCase):
    def test_safe_open_browser_validates_scheme_and_host(self):
        opened: list[str] = []
        with mock.patch.object(auth_concierge.webbrowser, 'open', side_effect=lambda u, new=2: opened.append(u) or True):
            self.assertTrue(auth_concierge.safe_open_browser('https://accounts.google.com/o/oauth2/auth'))
            self.assertTrue(auth_concierge.safe_open_browser('http://127.0.0.1:18090/auth/vault?session=abc'))
            self.assertTrue(auth_concierge.safe_open_browser('http://localhost:8123/'))
            self.assertFalse(auth_concierge.safe_open_browser('file:///etc/passwd'))
            self.assertFalse(auth_concierge.safe_open_browser('javascript:alert(1)'))
            self.assertFalse(auth_concierge.safe_open_browser('http://evil.example.com/steal'))
        self.assertEqual(len(opened), 3)

    def test_colab_loopback_oauth_end_to_end_and_csrf_state_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            captured_browser: list[str] = []
            authed_events: list[str] = []
            completed_calls: list[tuple[str, str]] = []

            def fake_start(c, label, *, root=None, redirect_uri='', state=''):
                self.assertTrue(redirect_uri.startswith('http://localhost:'))
                self.assertTrue(len(state) >= 16)
                return {
                    'flow_id': 'colab_flow_01',
                    'account': f'token.{label}.json',
                    'label': label,
                    'auth_url': f'https://accounts.google.com/o/oauth2/v2/auth?redirect_uri={redirect_uri}&state={state}',
                    'state': state,
                    'redirect_uri': redirect_uri,
                }

            def fake_complete(c, flow_id, code, *, root=None):
                completed_calls.append((flow_id, code))
                return {'ok': True, 'account': 'token.acc1.json', 'label': 'acc1'}

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                on_authenticated=authed_events.append,
                open_browser_fn=lambda u: captured_browser.append(u) or True,
                display_fn=lambda: True,
            )
            try:
                with (
                    mock.patch.object(auth_concierge.compute_colab, 'start_colab_oauth', side_effect=fake_start),
                    mock.patch.object(auth_concierge.compute_colab, 'complete_colab_oauth', side_effect=fake_complete),
                ):
                    started = mgr.start('colab', mode='loopback', open_browser=True, label='acc1')
                    self.assertEqual(started['mode'], 'loopback')
                    self.assertTrue(started['opened_browser'])
                    self.assertEqual(len(captured_browser), 1)
                    fid = started['flow_id']

                    qs = parse_qs(urlsplit(started['auth_url']).query)
                    redirect_uri = qs['redirect_uri'][0]
                    valid_state = qs['state'][0]

                    # 1. Bad CSRF state must be rejected (HTTP 400) and leave flow pending
                    with self.assertRaises(urllib.error.HTTPError) as ctx_err:
                        urllib.request.urlopen(f'{redirect_uri}?state=wrong-state&code=bad', timeout=5)
                    self.assertEqual(ctx_err.exception.code, 400)
                    st_mid = mgr.poll(fid, provider='colab')
                    self.assertFalse(st_mid['authenticated'])
                    self.assertEqual(st_mid['status'], 'pending')

                    # 2. Valid state + code completes OAuth automatically without chat paste
                    synth_code = '4/' + '0AX4XfWh_synth_loopback_code'
                    with urllib.request.urlopen(f'{redirect_uri}?state={valid_state}&code={synth_code}', timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                        body = resp.read().decode('utf-8')
                        self.assertIn('AetherHub 已连接', body)

                    st_done = mgr.poll(fid, provider='colab')
                    self.assertTrue(st_done['authenticated'])
                    self.assertEqual(st_done['status'], 'authenticated')
                    self.assertEqual(st_done['label'], 'acc1')
                    self.assertEqual(completed_calls, [('colab_flow_01', synth_code)])
                    self.assertEqual(authed_events, ['colab'])
            finally:
                mgr.shutdown()

    def test_kaggle_loopback_oauth_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            completed: list[str] = []

            def fake_kg_start(c, *, root=None, redirect_uri=''):
                self.assertTrue(redirect_uri.startswith('http://localhost:'))
                return {
                    'status': 'authorization_required',
                    'provider': 'kaggle',
                    'state': 'kg_csrf_state_999',
                    'redirect_uri': redirect_uri,
                    'auth_url': f'https://www.kaggle.com/oauth/authorize?redirect_uri={redirect_uri}&state=kg_csrf_state_999',
                }

            def fake_kg_finish(c, code, *, root=None):
                completed.append(code)
                return {'ok': True, 'provider': 'kaggle', 'username': 'chief_kg', 'message': 'ok'}

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda u: True,
                display_fn=lambda: True,
            )
            try:
                with (
                    mock.patch.object(auth_concierge, '_discover_kaggle_credential', return_value=(False, '')),
                    mock.patch.object(auth_concierge.compute_auth_sync, 'start_kaggle_headless_oauth', side_effect=fake_kg_start),
                    mock.patch.object(auth_concierge.compute_auth_sync, 'finish_kaggle_headless_oauth', side_effect=fake_kg_finish),
                ):
                    started = mgr.start('kaggle', mode='loopback', open_browser=True)
                    self.assertEqual(started['mode'], 'loopback')
                    qs = parse_qs(urlsplit(started['auth_url']).query)
                    redirect_uri = qs['redirect_uri'][0]
                    synth_code = 'kg_' + 'verify_code_42'
                    with urllib.request.urlopen(f'{redirect_uri}?state=kg_csrf_state_999&code={synth_code}', timeout=5) as resp:
                        self.assertEqual(resp.status, 200)
                    polled = mgr.poll(started['flow_id'], provider='kaggle')
                    self.assertTrue(polled['authenticated'])
                    self.assertEqual(polled['username'], 'chief_kg')
                    self.assertEqual(completed, [synth_code])
            finally:
                mgr.shutdown()

    def test_headless_mode_degrades_gracefully_without_opening_browser(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            opened: list[str] = []
            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda u: opened.append(u) or True,
                display_fn=lambda: False,
            )
            try:
                with (
                    mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False),
                    mock.patch.object(auth_concierge.compute_colab, 'start_colab_oauth', return_value={
                        'flow_id': 'cb_remote_1',
                        'account': 'token.acc1.json',
                        'label': 'acc1',
                        'auth_url': 'https://accounts.google.com/o/oauth2/auth?token_usage=remote',
                    }),
                ):
                    ms = mgr.start('modelscope')
                    self.assertEqual(ms['action'], 'cli_required')
                    self.assertIn('--token-stdin', ms['command'])
                    self.assertIn('--qr', ms['qr_command'])

                    cb = mgr.start('colab', label='acc1')
                    self.assertEqual(cb['mode'], 'remote_code')
                    self.assertFalse(cb['opened_browser'])
                    self.assertEqual(opened, [])
            finally:
                mgr.shutdown()


class AuthConciergeHttpVaultTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        cfg = configuration(self._root)
        cfg['host'] = '127.0.0.1'
        cfg['port'] = 18090
        cfg['image_root'] = str(self._root / 'private' / 'modelscope-image')
        os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = '1'
        self._app = app_mod.create_app(cfg)
        return self._app

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def _csrf_headers(self) -> dict[str, str]:
        resp = await self.client.get('/api/state')
        self.assertEqual(resp.status, 200)
        data = await resp.json()
        return {
            'X-Workbench-Token': data['csrf'],
            'Origin': f'http://127.0.0.1:{self.server.port}',
        }

    async def test_modelscope_local_vault_dual_lane_csrf_and_zero_secret_leak(self):
        # Override app bind port & allowed_origins to match test server port cleanly via Host header
        concierge = self._app[app_mod.AUTH_CONCIERGE_KEY]
        concierge._has_display = lambda: True
        concierge._open_browser = lambda _url: True

        # Fetch CSRF token via Host: 127.0.0.1:18090 (matching configured loopback_hosts)
        base_hdr = {'Host': '127.0.0.1:18090'}
        st_resp = await self.client.get('/api/state', headers=base_hdr)
        self.assertEqual(st_resp.status, 200)
        csrf_tok = (await st_resp.json())['csrf']
        api_hdr = {
            'Host': '127.0.0.1:18090',
            'Origin': 'http://127.0.0.1:18090',
            'X-Workbench-Token': csrf_tok,
        }

        # 1. Start ModelScope local_vault flow
        with mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False):
            r_start = await self.client.post(
                '/api/compute/auth/concierge/start',
                headers=api_hdr,
                json={'provider': 'modelscope', 'mode': 'local_vault', 'open_browser': False, 'force': True},
            )
        self.assertEqual(r_start.status, 200)
        start_data = await r_start.json()
        self.assertEqual(start_data['mode'], 'local_vault')
        sid = start_data['flow_id']

        # 2. Fetch /auth/vault HTML directly (no X-Workbench-Token required!)
        with mock.patch.object(auth_concierge.builtin_browser, 'is_available', return_value=True):
            r_page = await self.client.get(f'/auth/vault?session={sid}', headers=base_hdr)
        self.assertEqual(r_page.status, 200)
        self.assertEqual(r_page.headers.get('Cache-Control'), 'no-store')
        html_text = await r_page.text()
        self.assertIn('btnDesktopQr', html_text)
        self.assertNotIn(csrf_tok, html_text)  # Never expose admin workbench CSRF to vault page
        m_csrf = re.search(r'const CSRF = "([^"]+)"', html_text)
        self.assertIsNotNone(m_csrf)
        vault_csrf = m_csrf.group(1)

        # 3. Cross-origin POST to /auth/vault/submit must be blocked with 403
        r_evil = await self.client.post(
            '/auth/vault/submit',
            headers={'Host': '127.0.0.1:18090', 'Origin': 'https://evil.example'},
            json={'session': sid, 'csrf_token': vault_csrf, 'token': 'ms_' + 'evil_attempt'},
        )
        self.assertEqual(r_evil.status, 403)

        # 4. Bad vault CSRF must be rejected (409)
        r_bad_csrf = await self.client.post(
            '/auth/vault/submit',
            headers={'Host': '127.0.0.1:18090', 'Origin': 'http://127.0.0.1:18090'},
            json={'session': sid, 'csrf_token': 'bad-csrf', 'token': 'ms_' + 'valid_tok_04'},
        )
        self.assertEqual(r_bad_csrf.status, 409)

        # 5. Valid submission authenticates ModelScope and never leaks raw secret in poll output
        synth_ms_token = 'ms_' + 'secret_never_leak_v04'
        saved_tokens: list[str] = []

        def fake_ms_login(cfg, tok, *, save_token=True, root=None):
            saved_tokens.append(tok)
            return {'authenticated': True, 'via': 'access_token', 'message': '魔搭已连接'}

        with mock.patch.object(auth_concierge.compute_ms, 'login_modelscope_with_token', side_effect=fake_ms_login):
            r_ok = await self.client.post(
                '/auth/vault/submit',
                headers={'Host': '127.0.0.1:18090', 'Origin': 'http://127.0.0.1:18090'},
                json={'session': sid, 'csrf_token': vault_csrf, 'token': synth_ms_token},
            )
        self.assertEqual(r_ok.status, 200)
        ok_data = await r_ok.json()
        self.assertTrue(ok_data['authenticated'])
        self.assertEqual(saved_tokens, [synth_ms_token])
        self.assertNotIn(synth_ms_token, json.dumps(ok_data))

        # 6. Poll returns authenticated=True with zero token leak
        r_poll = await self.client.post(
            '/api/compute/auth/concierge/poll',
            headers=api_hdr,
            json={'provider': 'modelscope', 'flow_id': sid},
        )
        self.assertEqual(r_poll.status, 200)
        poll_data = await r_poll.json()
        self.assertTrue(poll_data['authenticated'])
        self.assertEqual(poll_data['via'], 'local_vault')
        self.assertNotIn(synth_ms_token, json.dumps(poll_data))

    async def test_modelscope_vault_desktop_qr_fallback_lane(self):
        concierge = self._app[app_mod.AUTH_CONCIERGE_KEY]
        concierge._has_display = lambda: True
        concierge._open_browser = lambda _url: True

        base_hdr = {'Host': '127.0.0.1:18090'}
        csrf_tok = (await (await self.client.get('/api/state', headers=base_hdr)).json())['csrf']
        api_hdr = {'Host': '127.0.0.1:18090', 'Origin': 'http://127.0.0.1:18090', 'X-Workbench-Token': csrf_tok}

        with mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False):
            start_data = await (await self.client.post(
                '/api/compute/auth/concierge/start',
                headers=api_hdr,
                json={'provider': 'modelscope', 'mode': 'local_vault', 'open_browser': False, 'force': True},
            )).json()
        sid = start_data['flow_id']

        with mock.patch.object(auth_concierge.builtin_browser, 'is_available', return_value=True):
            html_text = await (await self.client.get(f'/auth/vault?session={sid}', headers=base_hdr)).text()
        vault_csrf = re.search(r'const CSRF = "([^"]+)"', html_text).group(1)

        def fake_interactive(root, cfg, *, on_authenticated=None):
            if callable(on_authenticated):
                on_authenticated()
            return {'ok': True, 'message': 'opened'}

        with (
            mock.patch.object(auth_concierge.builtin_browser, 'is_available', return_value=True),
            mock.patch.object(auth_concierge.compute_ms, 'interactive_modelscope_login', side_effect=fake_interactive),
        ):
            r_qr = await self.client.post(
                '/auth/vault/desktop-login',
                headers={'Host': '127.0.0.1:18090', 'Origin': 'http://127.0.0.1:18090'},
                json={'session': sid, 'csrf_token': vault_csrf},
            )
            self.assertEqual(r_qr.status, 200)

        poll_data = await (await self.client.post(
            '/api/compute/auth/concierge/poll',
            headers=api_hdr,
            json={'provider': 'modelscope', 'flow_id': sid},
        )).json()
        self.assertTrue(poll_data['authenticated'])
        self.assertEqual(poll_data['via'], 'desktop_webview')


if __name__ == '__main__':
    unittest.main()
