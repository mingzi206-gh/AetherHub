"""Wave 1 tests for C8 (expired-credential loop + Colab slot protection + non-desktop Chromium watcher)
and C9 (cross-OS macOS/Linux/Windows/UV_CACHE_DIR transient uvx MCP config resolution)."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import tomllib
import unittest
from unittest import mock

import agent_bridge
from bootstrap import configuration
from compute import auth_concierge, radeon_rcc
from gateway import Attention
import mcp_server


def _make_jwt(payload: dict) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"none","typ":"JWT"}').rstrip(b'=').decode('ascii')
    body = base64.urlsafe_b64encode(json.dumps(payload).encode('utf8')).rstrip(b'=').decode('ascii')
    return '.'.join([hdr, body, 'sig'])


class _FakeHttpResp:
    def __init__(self, status_code: int = 200, body=None, text: str = ''):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body
        if body is not None:
            raw = json.dumps(body).encode('utf8')
            self.content = raw
            self.text = raw.decode('utf8')
        else:
            self.text = text
            self.content = text.encode('utf8')

    def json(self):
        if self._body is None:
            raise ValueError('no json')
        return self._body


class _FakeSession:
    def __init__(self, handler):
        self._handler = handler

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def get(self, url, **kwargs):
        return self._handler('GET', url, kwargs)

    def post(self, url, **kwargs):
        return self._handler('POST', url, kwargs)

    def close(self):
        pass


class _FakePopen:
    """ controllable mock subprocess.Popen for testing single-launch Chromium watcher."""

    def __init__(self, *, exit_after_polls: int | None = None):
        self._exit_after_polls = exit_after_polls
        self.poll_calls = 0
        self.returncode: int | None = None
        self.terminated = False
        self.killed = False
        self.wait_calls = 0

    def poll(self):
        self.poll_calls += 1
        if self.returncode is not None:
            return self.returncode
        if self._exit_after_polls is not None and self.poll_calls >= self._exit_after_polls:
            self.returncode = 0
            return 0
        return None

    def terminate(self):
        self.terminated = True
        self.returncode = 0

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.returncode is None:
            self.returncode = 0
        return self.returncode


# =============================================================================
# C8-1: Deploy <-> Auth Flow Expired Credential Loop + Colab Slot Protection
# =============================================================================


class C8DeployAndRccExpiryTests(unittest.TestCase):
    def test_mcp_deploy_expired_returns_force_true_and_next_action(self):
        class _StubClient:
            def __init__(self, platforms):
                self._platforms = platforms
                self.posted = []

            def get(self, path):
                if path == '/api/compute/status':
                    return {'platforms': self._platforms}
                raise AssertionError(f'unexpected GET {path}')

            def post(self, path, body=None):
                self.posted.append((path, body))
                return {'ok': True}

        for machine, expected_provider in [
            ('radeon', 'radeon'),
            ('modelscope-amd', 'modelscope'),
            ('kaggle', 'kaggle'),
            ('colab-t4', 'colab'),
        ]:
            client = _StubClient({machine: {'login': 'expired', 'runtime': 'stopped'}})
            srv = mcp_server.AetherHubMcpServer(client)
            res = srv._tool_deploy({'model': 'qwen4-heresy-q4', 'machine': machine})
            self.assertFalse(res['submitted'])
            self.assertTrue(res['auth_required'])
            self.assertEqual(res['provider'], expected_provider)
            self.assertEqual(res['login_state'], 'expired')
            self.assertTrue(res['force'])
            self.assertEqual(res['next_action']['tool'], 'aetherhub_auth_flow')
            self.assertEqual(
                res['next_action']['arguments'],
                {
                    'provider': expected_provider,
                    'action': 'start',
                    'open_browser': True,
                    'force': True,
                },
            )
            self.assertIn('force=true', res['next_step'])
            self.assertIn('expired', res['reason'].lower())
            self.assertEqual(client.posted, [])

        # Unconfigured provider does not require force=True
        client_unconf = _StubClient({'radeon': {'login': 'unconfigured', 'runtime': 'stopped'}})
        srv_unconf = mcp_server.AetherHubMcpServer(client_unconf)
        res_unconf = srv_unconf._tool_deploy({'model': 'qwen4-heresy-q4', 'machine': 'radeon'})
        self.assertTrue(res_unconf['auth_required'])
        self.assertFalse(res_unconf['force'])
        self.assertNotIn('force', res_unconf['next_action']['arguments'])

    def test_mcp_auth_flow_start_omits_default_account1_label_when_unspecified(self):
        posted_bodies = []

        class _StubClient:
            def post(self, path, body=None):
                posted_bodies.append((path, body))
                return {'ok': True, 'status': 'pending'}

        srv = mcp_server.AetherHubMcpServer(_StubClient())
        srv._tool_auth_flow({'provider': 'colab', 'action': 'start'})
        self.assertEqual(posted_bodies[0][0], '/api/compute/auth/concierge/start')
        self.assertNotIn('label', posted_bodies[0][1])

        srv._tool_auth_flow({'provider': 'colab', 'action': 'start', 'label': 'work-gpu'})
        self.assertEqual(posted_bodies[1][1]['label'], 'work-gpu')

    def test_radeon_rcc_has_credential_checks_expires_at_and_401_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            tok_expired = 'rcc_' + 'expired_tok_001'
            tok_fresh = 'rcc_' + 'fresh_tok_002'

            # 1. Expired ISO expires_at -> has_rcc_credential returns False
            radeon_rcc.save_rcc_credential(
                cfg,
                {'access_token': tok_expired, 'expires_at': '2020-01-01T00:00:00Z'},
                root=root,
            )
            with mock.patch.object(radeon_rcc, '_load_external_rcc_cli_token', return_value=None):
                self.assertFalse(radeon_rcc.has_rcc_credential(cfg, root=root))
                self.assertIsNone(radeon_rcc.load_rcc_credential(cfg, root=root))
                raw = radeon_rcc.load_rcc_credential(cfg, root=root, include_expired=True)
                self.assertIsNotNone(raw)
                self.assertEqual(raw['access_token'], tok_expired)

            # 2. Future expires_at -> valid, until probe receives HTTP 401
            radeon_rcc.save_rcc_credential(
                cfg,
                {'access_token': tok_fresh, 'expires_at': '2099-01-01T00:00:00Z'},
                root=root,
            )
            with mock.patch.object(radeon_rcc, '_load_external_rcc_cli_token', return_value=None):
                self.assertTrue(radeon_rcc.has_rcc_credential(cfg, root=root))
                probe = radeon_rcc.rcc_probe_account_and_instance(
                    cfg,
                    root=root,
                    session_factory=lambda: _FakeSession(lambda *_a: _FakeHttpResp(401, {'detail': 'expired'})),
                )
                self.assertFalse(probe['authenticated'])
                self.assertEqual(probe['reason'], 'token_expired')
                # Token file is now marked expired -> no longer short-circuits as valid
                self.assertFalse(radeon_rcc.has_rcc_credential(cfg, root=root))

            # 3. Re-saving a fresh token clears expired flag
            radeon_rcc.save_rcc_credential(
                cfg,
                {'access_token': 'rcc_' + 'renewed_tok_003', 'expires_at': '2099-06-01T00:00:00Z'},
                root=root,
            )
            with mock.patch.object(radeon_rcc, '_load_external_rcc_cli_token', return_value=None):
                self.assertTrue(radeon_rcc.has_rcc_credential(cfg, root=root))


class C8AuthConciergeExpiryAndColabSlotTests(unittest.TestCase):
    def test_expired_radeon_rcc_enters_reauth_instead_of_looping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            radeon_rcc.save_rcc_credential(
                cfg,
                {'access_token': 'rcc_' + 'stale_rcc_99', 'expires_at': '2021-05-01T00:00:00Z'},
                root=root,
            )
            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda _u: True,
                display_fn=lambda: True,
            )
            try:
                with (
                    mock.patch.object(radeon_rcc, '_load_external_rcc_cli_token', return_value=None),
                    mock.patch.object(
                        auth_concierge.compute_radeon_rcc,
                        'start_rcc_auth',
                        return_value={
                            'transaction_id': 'tx_reauth_1',
                            'verification_url': 'https://developer.amd.com.cn/radeon/cli/auth?tx=tx_reauth_1',
                            'interval': 2,
                        },
                    ) as m_start,
                ):
                    disc = mgr.discover()
                    self.assertFalse(disc['providers']['radeon']['authenticated'])

                    # Even without force=True, expired local RCC file must trigger fresh auth!
                    started = mgr.start('radeon', force=False)
                    self.assertFalse(started['authenticated'])
                    self.assertEqual(started['status'], 'pending')
                    self.assertEqual(started['transaction_id'], 'tx_reauth_1')
                    self.assertEqual(m_start.call_count, 1)
            finally:
                mgr.shutdown()

    def test_expired_modelscope_cookie_and_failed_token_refresh_enter_reauth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            cfg['image_root'] = str(root / 'private' / 'modelscope-image')
            cookie_file = Path(cfg['image_root']) / 'private' / 'modelscope-login.dpapi.json'
            cookie_file.parent.mkdir(parents=True, exist_ok=True)
            # Non-empty cookie file (>2 bytes) whose m_session_id has expired
            cookie_file.write_text(
                json.dumps([{'name': 'm_session_id', 'value': 'old_sid', 'expires': 1_600_000_000}]),
                encoding='utf8',
            )

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda _u: True,
                display_fn=lambda: True,
            )
            try:
                # 1. Expired cookie + no token -> enters local_vault reauth (never returns authenticated=True)
                with mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False):
                    disc = mgr.discover()
                    self.assertFalse(disc['providers']['modelscope']['authenticated'])
                    res = mgr.start('modelscope', open_browser=False, force=False)
                    self.assertFalse(res['authenticated'])
                    self.assertEqual(res['mode'], 'local_vault')

                # 2. Expired cookie + token refresh returns False -> must NOT lie authenticated=True
                with (
                    mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=True),
                    mock.patch.object(
                        auth_concierge.compute_ms,
                        'refresh_modelscope_session_from_token',
                        return_value=False,
                    ) as m_refresh,
                ):
                    res2 = mgr.start('modelscope', open_browser=False, force=False)
                    self.assertEqual(m_refresh.call_count, 1)
                    self.assertFalse(res2['authenticated'])
                    self.assertEqual(res2['mode'], 'local_vault')

                # 3. Live status_provider reporting expired overrides even a non-expired cookie file
                cookie_file.write_text(
                    json.dumps([{'name': 'm_session_id', 'value': 'still_unexpired_ts', 'expires': 4_102_444_800}]),
                    encoding='utf8',
                )
                mgr_live = auth_concierge.AuthConciergeManager(
                    cfg,
                    root=root,
                    open_browser_fn=lambda _u: True,
                    display_fn=lambda: True,
                    status_provider=lambda: {
                        'platforms': {
                            'modelscope-amd': {'login': 'expired'},
                            'modelscope-nvidia': {'login': 'expired'},
                        }
                    },
                )
                try:
                    with mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False):
                        res3 = mgr_live.start('modelscope', open_browser=False, force=False)
                        self.assertFalse(res3['authenticated'])
                        self.assertEqual(res3['mode'], 'local_vault')
                finally:
                    mgr_live.shutdown()
            finally:
                mgr.shutdown()

    def test_forced_modelscope_vault_poll_does_not_false_positive_on_unchanged_old_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            cfg['image_root'] = str(root / 'private' / 'modelscope-image')
            tok_file = root / 'private' / 'modelscope-token.json'
            tok_file.parent.mkdir(parents=True, exist_ok=True)
            tok_file.write_text(json.dumps({'token': 'ms_' + 'old_revoked_token'}), encoding='utf8')

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda _u: True,
                display_fn=lambda: True,
            )
            try:
                started = mgr.start('modelscope', open_browser=False, force=True)
                self.assertEqual(started['mode'], 'local_vault')
                fid = started['flow_id']

                # Unchanged old token must keep poll in pending state
                polled1 = mgr.poll(fid, provider='modelscope')
                self.assertFalse(polled1['authenticated'])
                self.assertEqual(polled1['status'], 'pending')

                # Writing a brand-new token externally completes the forced flow
                tok_file.write_text(json.dumps({'token': 'ms_' + 'brand_new_token_2026'}), encoding='utf8')
                polled2 = mgr.poll(fid, provider='modelscope')
                self.assertTrue(polled2['authenticated'])
                self.assertEqual(polled2['status'], 'authenticated')
            finally:
                mgr.shutdown()

    def test_expired_kaggle_oauth_and_corrupt_kaggle_json_not_treated_as_authenticated(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            kdir = fake_home / '.kaggle'
            kdir.mkdir(parents=True)

            # Corrupt/incomplete kaggle.json
            (kdir / 'kaggle.json').write_text('{}', encoding='utf8')
            # Expired JSON access_token
            (kdir / 'access_token').write_text(
                json.dumps({'access_token': 'kg_' + 'old', 'expires_at': '2020-01-01T00:00:00Z'}),
                encoding='utf8',
            )
            with mock.patch.dict('os.environ', {}, clear=True):
                ok, via = auth_concierge._discover_kaggle_credential(home_dir=fake_home)
                self.assertFalse(ok)
                self.assertEqual(via, '')

                # Expired JWT access_token
                (kdir / 'access_token').write_text(_make_jwt({'exp': 1_600_000_000}), encoding='utf8')
                ok_jwt, _ = auth_concierge._discover_kaggle_credential(home_dir=fake_home)
                self.assertFalse(ok_jwt)

                # Valid future JWT access_token
                (kdir / 'access_token').write_text(_make_jwt({'exp': 4_102_444_800}), encoding='utf8')
                ok_valid, via_valid = auth_concierge._discover_kaggle_credential(home_dir=fake_home)
                self.assertTrue(ok_valid)
                self.assertEqual(via_valid, 'kaggle_oauth')

    def test_kaggle_credentials_json_and_custom_paths_discovered_and_expiry_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'wb'
            fake_home = Path(tmp) / 'home'
            kdir = fake_home / '.kaggle'
            kdir.mkdir(parents=True)
            cfg = configuration(root)

            # 1. Valid kaggle>=2.2.5 ~/.kaggle/credentials.json (with refresh_token)
            cred_file = kdir / 'credentials.json'
            cred_file.write_text(
                json.dumps({
                    'username': 'chief_kg225',
                    'refresh_token': 'kgrt_' + 'valid_refresh_225',
                    'access_token': 'kgat_' + 'short_tok',
                    'access_token_expiration': '2020-01-01T00:00:00Z',
                }),
                encoding='utf8',
            )
            clean_env = {'HOME': str(fake_home), 'USERPROFILE': str(fake_home)}
            with mock.patch.dict('os.environ', clean_env, clear=True):
                ok, via = auth_concierge._discover_kaggle_credential(home_dir=fake_home, config=cfg, root=root)
                self.assertTrue(ok)
                self.assertEqual(via, 'kaggle_oauth')

                disc = auth_concierge.discover_providers(cfg, root=root, home_dir=fake_home)
                self.assertTrue(disc['providers']['kaggle']['authenticated'])
                self.assertEqual(disc['providers']['kaggle']['via'], 'kaggle_oauth')

                mgr = auth_concierge.AuthConciergeManager(
                    cfg,
                    root=root,
                    open_browser_fn=lambda _u: True,
                    display_fn=lambda: True,
                )
                try:
                    with mock.patch.object(Path, 'home', return_value=fake_home):
                        started = mgr.start('kaggle', force=False)
                        self.assertTrue(started['authenticated'])
                        self.assertEqual(started['via'], 'kaggle_oauth')
                finally:
                    mgr.shutdown()

                # 2. Expired credentials.json (no refresh_token & past access_token_expiration) -> must NOT reuse
                cred_file.write_text(
                    json.dumps({
                        'username': 'chief_kg225',
                        'access_token': 'kgat_' + 'expired_only',
                        'access_token_expiration': '2020-01-01T00:00:00Z',
                    }),
                    encoding='utf8',
                )
                ok_exp, via_exp = auth_concierge._discover_kaggle_credential(home_dir=fake_home, config=cfg, root=root)
                self.assertFalse(ok_exp)
                self.assertEqual(via_exp, '')

                disc_exp = auth_concierge.discover_providers(cfg, root=root, home_dir=fake_home)
                self.assertFalse(disc_exp['providers']['kaggle']['authenticated'])

                # 3. Private AetherHub private/kaggle-credentials.json & KAGGLE_CONFIG_DIR discovery
                cred_file.unlink()
                priv_cred = root / 'private' / 'kaggle-credentials.json'
                priv_cred.parent.mkdir(parents=True, exist_ok=True)
                priv_cred.write_text(
                    json.dumps({'refresh_token': 'kgrt_' + 'priv_refresh'}),
                    encoding='utf8',
                )
                ok_priv, via_priv = auth_concierge._discover_kaggle_credential(home_dir=fake_home, config=cfg, root=root)
                self.assertTrue(ok_priv)
                self.assertEqual(via_priv, 'kaggle_oauth')

                priv_cred.unlink()
                custom_cfg_dir = Path(tmp) / 'custom_kaggle_dir'
                custom_cfg_dir.mkdir(parents=True)
                (custom_cfg_dir / 'my_oauth_cred.json').write_text(
                    json.dumps({'refresh_token': 'kgrt_' + 'custom_dir_refresh'}),
                    encoding='utf8',
                )
                with mock.patch.dict(
                    'os.environ',
                    {**clean_env, 'KAGGLE_CONFIG_DIR': str(custom_cfg_dir)},
                    clear=True,
                ):
                    ok_custom, via_custom = auth_concierge._discover_kaggle_credential(
                        home_dir=fake_home, config=cfg, root=root
                    )
                    self.assertTrue(ok_custom)
                    self.assertEqual(via_custom, 'kaggle_oauth')

    def test_colab_default_label_auto_increments_without_overwriting_account1(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            colab_dir = root / 'private' / 'colab'
            colab_dir.mkdir(parents=True, exist_ok=True)
            seen_labels: list[str] = []

            def _fake_start(_c, label, *, root=None, redirect_uri='', state=''):
                seen_labels.append(label)
                return {
                    'flow_id': f'cb_{label}_{len(seen_labels)}',
                    'account': f'token.{label}.json',
                    'label': label,
                    'auth_url': f'https://accounts.google.com/o/oauth2/auth?state={state}',
                }

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda _u: True,
                display_fn=lambda: False,  # remote_code mode avoids spawning loopback servers
            )
            try:
                # Isolate _discover_colab_accounts to our temp private/colab directory
                def _isolated_discover(c, *, root=None, include_invalid=False, now=None):
                    out = []
                    for p in sorted(colab_dir.glob('token.*.json')):
                        if include_invalid or auth_concierge._is_colab_token_valid(p, now=time.time()):
                            out.append(p.name[len('token.'):-len('.json')])
                    return out

                with (
                    mock.patch.object(auth_concierge, '_discover_colab_accounts', side_effect=_isolated_discover),
                    mock.patch.object(auth_concierge.compute_colab, 'start_colab_oauth', side_effect=_fake_start),
                ):
                    # 1. Empty directory -> picks account1
                    r1 = mgr.start('colab')
                    self.assertEqual(r1['label'], 'account1')

                    # 2. Seed token.account1.json -> next default call allocates account2 (no silent overwrite!)
                    (colab_dir / 'token.account1.json').write_text(
                        json.dumps({'refresh_token': 'rt_' + 'acc1'}),
                        encoding='utf8',
                    )
                    r2 = mgr.start('colab')
                    self.assertEqual(r2['label'], 'account2')

                    # 3. HTTP route default label='account1' with force=False ALSO protects account1 -> account2
                    r2_route = mgr.start('colab', label='account1', force=False)
                    self.assertEqual(r2_route['label'], 'account2')

                    # 4. Seed token.account2.json as well -> allocates account3
                    (colab_dir / 'token.account2.json').write_text(
                        json.dumps({'refresh_token': 'rt_' + 'acc2'}),
                        encoding='utf8',
                    )
                    r3 = mgr.start('colab')
                    self.assertEqual(r3['label'], 'account3')

                    # 5. Explicit force=True allows overwriting account1
                    r_force = mgr.start('colab', force=True)
                    self.assertEqual(r_force['label'], 'account1')

                    # 6. Explicit custom label is honored verbatim
                    r_custom = mgr.start('colab', label='pro-extra')
                    self.assertEqual(r_custom['label'], 'pro-extra')
            finally:
                mgr.shutdown()


# =============================================================================
# C8-2: Non-Desktop /auth/vault Single-Launch Chromium Watcher (No 2.5s Bomb)
# =============================================================================


class C8NonDesktopChromiumWatcherTests(unittest.TestCase):
    def test_single_launch_and_clean_close_on_auth_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            cfg['image_root'] = str(root / 'private' / 'modelscope-image')
            launches: list[_FakePopen] = []
            poll_attempts = {'count': 0}
            authed_events: list[str] = []

            def _fake_launch(data_dir: Path):
                proc = _FakePopen()
                launches.append(proc)
                return proc, data_dir / 'private' / 'modelscope-browser'

            def _fake_poll(_profile: Path, _cfg: dict) -> bool:
                poll_attempts['count'] += 1
                # Simulate slow browser startup + QR scan: first 4 polls return False, 5th succeeds
                return poll_attempts['count'] >= 5

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                on_authenticated=authed_events.append,
                open_browser_fn=lambda _u: True,
                display_fn=lambda: True,
                launch_ms_browser_fn=_fake_launch,
                poll_ms_browser_fn=_fake_poll,
                chromium_poll_interval=0.01,
            )
            try:
                with (
                    mock.patch.object(auth_concierge.builtin_browser, 'is_available', return_value=False),
                    mock.patch.object(auth_concierge, '_has_local_chromium', return_value=True),
                    mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False),
                    mock.patch.object(
                        auth_concierge.compute_ms,
                        'interactive_modelscope_login',
                        side_effect=AssertionError('interactive_modelscope_login must NEVER be called in non-desktop mode'),
                    ),
                ):
                    started = mgr.start('modelscope', mode='local_vault', open_browser=False, force=True)
                    sid = started['flow_id']
                    csrf = mgr._flows[sid]['csrf_token']

                    res = mgr.trigger_vault_desktop_login(session_id=sid, csrf_token=csrf)
                    self.assertTrue(res['ok'])
                    self.assertEqual(res['via'], 'chromium_qr')

                    # Clicking again while browser is still alive must NOT spawn a 2nd browser
                    res_dup = mgr.trigger_vault_desktop_login(session_id=sid, csrf_token=csrf)
                    self.assertTrue(res_dup['ok'])
                    self.assertEqual(len(launches), 1)

                    watcher = mgr._flows[sid].get('_watcher_thread')
                    self.assertIsNotNone(watcher)
                    watcher.join(timeout=3.0)
                    self.assertFalse(watcher.is_alive())

                    # Exactly ONE browser launch, polled 5 times, cleanly terminated on success
                    self.assertEqual(len(launches), 1)
                    self.assertEqual(poll_attempts['count'], 5)
                    self.assertTrue(launches[0].terminated)
                    self.assertEqual(authed_events, ['modelscope'])

                    polled = mgr.poll(sid, provider='modelscope')
                    self.assertTrue(polled['authenticated'])
                    self.assertEqual(polled['status'], 'authenticated')
                    self.assertEqual(polled['via'], 'chromium_qr')
            finally:
                mgr.shutdown()

    def test_user_closing_browser_stops_watcher_immediately_without_relaunch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            cfg['image_root'] = str(root / 'private' / 'modelscope-image')
            launches: list[_FakePopen] = []

            def _fake_launch(data_dir: Path):
                # Simulates user closing the Chrome window after 2 poll checks
                proc = _FakePopen(exit_after_polls=2)
                launches.append(proc)
                return proc, data_dir / 'private' / 'modelscope-browser'

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda _u: True,
                display_fn=lambda: True,
                launch_ms_browser_fn=_fake_launch,
                poll_ms_browser_fn=lambda _p, _c: False,
                chromium_poll_interval=0.01,
            )
            try:
                with (
                    mock.patch.object(auth_concierge.builtin_browser, 'is_available', return_value=False),
                    mock.patch.object(auth_concierge, '_has_local_chromium', return_value=True),
                    mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False),
                ):
                    started = mgr.start('modelscope', mode='local_vault', open_browser=False, force=True)
                    sid = started['flow_id']
                    csrf = mgr._flows[sid]['csrf_token']

                    mgr.trigger_vault_desktop_login(session_id=sid, csrf_token=csrf)
                    watcher = mgr._flows[sid].get('_watcher_thread')
                    self.assertIsNotNone(watcher)
                    watcher.join(timeout=3.0)
                    self.assertFalse(watcher.is_alive())

                    # Launched exactly once and never relaunched after window closed
                    self.assertEqual(len(launches), 1)
                    polled = mgr.poll(sid, provider='modelscope')
                    self.assertFalse(polled['authenticated'])
                    self.assertEqual(polled['status'], 'cancelled')
            finally:
                mgr.shutdown()

    def test_browser_launch_failure_ends_session_without_spawning_watcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            poll_called = {'count': 0}

            def _failing_launch(_data_dir: Path):
                raise Attention('browser binary cannot start')

            def _never_poll(_p: Path, _c: dict) -> bool:
                poll_called['count'] += 1
                return False

            mgr = auth_concierge.AuthConciergeManager(
                cfg,
                root=root,
                open_browser_fn=lambda _u: True,
                display_fn=lambda: True,
                launch_ms_browser_fn=_failing_launch,
                poll_ms_browser_fn=_never_poll,
                chromium_poll_interval=0.01,
            )
            try:
                with (
                    mock.patch.object(auth_concierge.builtin_browser, 'is_available', return_value=False),
                    mock.patch.object(auth_concierge, '_has_local_chromium', return_value=True),
                    mock.patch.object(auth_concierge.compute_ms, 'has_modelscope_access_token', return_value=False),
                ):
                    started = mgr.start('modelscope', mode='local_vault', open_browser=False, force=True)
                    sid = started['flow_id']
                    csrf = mgr._flows[sid]['csrf_token']

                    with self.assertRaises(Attention):
                        mgr.trigger_vault_desktop_login(session_id=sid, csrf_token=csrf)

                    self.assertNotIn('_watcher_thread', mgr._flows[sid])
                    self.assertEqual(poll_called['count'], 0)
                    polled = mgr.poll(sid, provider='modelscope')
                    self.assertEqual(polled['status'], 'failed')
                    self.assertFalse(polled['authenticated'])
            finally:
                mgr.shutdown()

    def test_phase1_launch_and_phase2_readonly_cookie_poll_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            cfg['image_root'] = str(root / 'private' / 'modelscope-image')

            # Pre-seed stale DevToolsActivePort to verify Phase 1 unlinks it before launching
            stale_profile = root / 'private' / 'modelscope-browser'
            stale_profile.mkdir(parents=True, exist_ok=True)
            stale_marker = stale_profile / 'DevToolsActivePort'
            stale_marker.write_text('9999\n/devtools/browser/stale\n', encoding='utf8')

            popen_args = []
            fake_proc = _FakePopen()

            def _fake_popen(argv):
                popen_args.append(argv)
                return fake_proc

            proc, profile = auth_concierge.launch_modelscope_chromium_browser(
                root,
                browser_finder=lambda: Path('/usr/bin/google-chrome'),
                popen_fn=_fake_popen,
            )
            self.assertIs(proc, fake_proc)
            self.assertEqual(len(popen_args), 1)
            self.assertFalse(stale_marker.exists())
            self.assertIn('--remote-debugging-port=0', popen_args[0])

            # Phase 2: returns False cleanly when DevToolsActivePort is missing (never calls Popen!)
            self.assertFalse(auth_concierge.poll_modelscope_chromium_cookies(profile, cfg))

            # Phase 2: reads active DevToolsActivePort, verifies via ModelScopeClient, saves login
            (profile / 'DevToolsActivePort').write_text('9222\n/devtools/browser/abc-123\n', encoding='utf8')
            saved_flag = {'saved': False}

            class _FakeCore:
                class UserError(Exception):
                    pass

                class ModelScopeClient:
                    def __init__(self, image_root, cookies=None):
                        self.image_root = image_root
                        self.cookies = cookies

                    def notebooks(self):
                        return []

                    def save_login(self):
                        saved_flag['saved'] = True

            ok = auth_concierge.poll_modelscope_chromium_cookies(
                profile,
                cfg,
                session_fn=lambda: _FakeSession(
                    lambda _m, _u, _kw: _FakeHttpResp(
                        200, {'webSocketDebuggerUrl': 'ws://127.0.0.1:9222/devtools/browser/abc-123'}
                    )
                ),
                browser_cookies_fn=lambda _ws, _urls, _doms: [{'name': 'm_session_id', 'value': 'ms_ok'}],
                load_image_core_fn=lambda _cfg: _FakeCore,
            )
            self.assertTrue(ok)
            self.assertTrue(saved_flag['saved'])

            # Missing browser binary fails immediately with Attention
            with self.assertRaises(Attention):
                auth_concierge.launch_modelscope_chromium_browser(root, browser_finder=lambda: None)


# =============================================================================
# C9: Cross-OS macOS / Linux / Windows / UV_CACHE_DIR Transient uvx Detection
# =============================================================================


class C9TransientUvxEnvTests(unittest.TestCase):
    def test_detects_macos_linux_windows_and_custom_uv_cache_dir_without_false_positives(self):
        transient_cases = [
            # macOS (Library/Caches/uv/archive-v0/...)
            ('/Users/alice/Library/Caches/uv/archive-v0/9a8b7c6d/bin/python3', {}),
            ('/Users/Alice/LIBRARY/CACHES/UV/ARCHIVE-V0/AbCdEf/bin/python', {}),
            # Linux (~/.cache/uv/archive-v0/... and environments-v2)
            ('/home/alice/.cache/uv/archive-v0/1234abcd/bin/python', {}),
            ('/home/alice/.cache/uv/environments-v2/aetherhub-9f8e/bin/python', {}),
            # Windows (%LOCALAPPDATA%\uv\cache\archive-v0\...)
            (r'C:\Users\alice\AppData\Local\uv\cache\archive-v0\deadbeef\Scripts\python.exe', {}),
            # Container / CI uv-cache
            ('/tmp/uv-cache/archive-v0/cafebabe/bin/python', {}),
            # Custom UV_CACHE_DIR without 'uv' or 'cache' in path segments
            ('/opt/fast-nvme/pkg-store/archive-v0/beef1234/bin/python', {'UV_CACHE_DIR': '/opt/fast-nvme/pkg-store'}),
            ('/opt/fast-nvme/pkg-store/environments-v2/beef1234/bin/python', {'UV_CACHE_DIR': '/opt/fast-nvme/pkg-store'}),
            (
                r'D:\nvme\my-uv-tmp\archive-v0\abc123\Scripts\python.exe',
                {'UV_CACHE_DIR': r'D:\nvme\my-uv-tmp'},
            ),
            # XDG_CACHE_HOME custom location
            ('/data/xdg/uv/archive-v0/xyz999/bin/python', {'XDG_CACHE_HOME': '/data/xdg'}),
        ]
        for exe, env in transient_cases:
            with self.subTest(exe=exe, env=env):
                self.assertTrue(agent_bridge._is_transient_uvx_env(exe, env=env))

        persistent_cases = [
            # Persistent `uv tool install aetherhub`
            ('/home/alice/.local/share/uv/tools/aetherhub/bin/python', {}),
            ('/Users/alice/.local/share/uv/tools/aetherhub/bin/python3', {}),
            # Project virtualenvs
            ('/Users/alice/work/aetherhub/.venv/bin/python', {}),
            (r'D:\projects\aetherhub\.venv\Scripts\python.exe', {}),
            # System python
            ('/usr/bin/python3', {}),
        ]
        for exe, env in persistent_cases:
            with self.subTest(persistent_exe=exe):
                self.assertFalse(agent_bridge._is_transient_uvx_env(exe, env=env))

    def test_resolve_mcp_command_never_hardcodes_archive_v0_even_when_uvx_not_on_path(self):
        cases = [
            ('/Users/alice/Library/Caches/uv/archive-v0/9a8b7c/bin/python3', {}),
            ('/home/alice/.cache/uv/archive-v0/9a8b7c/bin/python', {}),
            (r'C:\Users\alice\AppData\Local\uv\cache\archive-v0\9a8b7c\Scripts\python.exe', {}),
            ('/mnt/scratch/custom-store/archive-v0/9a8b7c/bin/python', {'UV_CACHE_DIR': '/mnt/scratch/custom-store'}),
        ]
        for exe, env in cases:
            with self.subTest(exe=exe):
                cmd, args = agent_bridge.resolve_mcp_command(
                    'http://127.0.0.1:18090',
                    executable=exe,
                    which_fn=lambda name: '/opt/homebrew/bin/uvx' if name == 'uvx' else None,
                    env=env,
                )
                self.assertEqual(cmd, '/opt/homebrew/bin/uvx')
                self.assertEqual(args, ['--from', 'aetherhub', 'aetherhub-mcp', '--url', 'http://127.0.0.1:18090'])

                # Even if which('uvx') returns None, must fall back to bare 'uvx' instead of archive-v0!
                cmd_fb, args_fb = agent_bridge.resolve_mcp_command(
                    'http://127.0.0.1:18090',
                    executable=exe,
                    which_fn=lambda _name: None,
                    env=env,
                )
                self.assertEqual(cmd_fb, 'uvx')
                self.assertEqual(args_fb, ['--from', 'aetherhub', 'aetherhub-mcp', '--url', 'http://127.0.0.1:18090'])
                self.assertNotIn('archive-v0', cmd_fb + ' '.join(args_fb))

    def test_install_agent_writes_stable_uvx_and_aetherhub_home_across_all_agents(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            (fake_home / '.gemini' / 'config').mkdir(parents=True)
            (fake_home / '.claude').mkdir(parents=True)
            (fake_home / '.codex').mkdir(parents=True)
            (fake_home / '.cursor').mkdir(parents=True)

            custom_ah_home = str((fake_home / 'my-aetherhub-data').resolve())
            macos_uvx_exe = '/Users/alice/Library/Caches/uv/archive-v0/9a8b7c6d/bin/python3'

            res = agent_bridge.install_agent(
                'all',
                url='http://127.0.0.1:18090',
                home=fake_home,
                executable=macos_uvx_exe,
                which_fn=lambda name: 'uvx' if name == 'uvx' else None,
                env={'AETHERHUB_HOME': custom_ah_home},
            )
            self.assertEqual(res['mcp_command'], 'uvx')
            self.assertEqual(res['mcp_args'], ['--from', 'aetherhub', 'aetherhub-mcp', '--url', 'http://127.0.0.1:18090'])
            self.assertEqual(res['mcp_env'], {'AETHERHUB_HOME': custom_ah_home})

            # 1. Claude JSON
            claude_raw = (fake_home / '.claude.json').read_text(encoding='utf8')
            self.assertNotIn('archive-v0', claude_raw)
            claude_cfg = json.loads(claude_raw)['mcpServers']['aetherhub']
            self.assertEqual(claude_cfg['command'], 'uvx')
            self.assertEqual(claude_cfg['args'], ['--from', 'aetherhub', 'aetherhub-mcp', '--url', 'http://127.0.0.1:18090'])
            self.assertEqual(claude_cfg['env']['AETHERHUB_HOME'], custom_ah_home)

            # 2. Cursor JSON
            cursor_raw = (fake_home / '.cursor' / 'mcp.json').read_text(encoding='utf8')
            self.assertNotIn('archive-v0', cursor_raw)
            cursor_cfg = json.loads(cursor_raw)['mcpServers']['aetherhub']
            self.assertEqual(cursor_cfg['command'], 'uvx')
            self.assertEqual(cursor_cfg['env']['AETHERHUB_HOME'], custom_ah_home)

            # 3. Antigravity mcp_config.json
            ag_raw = (fake_home / '.gemini' / 'config' / 'plugins' / 'aetherhub' / 'mcp_config.json').read_text(encoding='utf8')
            self.assertNotIn('archive-v0', ag_raw)
            ag_cfg = json.loads(ag_raw)['mcpServers']['aetherhub']
            self.assertEqual(ag_cfg['command'], 'uvx')
            self.assertEqual(ag_cfg['env']['AETHERHUB_HOME'], custom_ah_home)

            # 4. Codex TOML (including [mcp_servers.aetherhub.env] and clean uninstall)
            codex_raw = (fake_home / '.codex' / 'config.toml').read_text(encoding='utf8')
            self.assertNotIn('archive-v0', codex_raw)
            codex_parsed = tomllib.loads(codex_raw)
            codex_ah = codex_parsed['mcp_servers']['aetherhub']
            self.assertEqual(codex_ah['command'], 'uvx')
            self.assertEqual(codex_ah['args'], ['--from', 'aetherhub', 'aetherhub-mcp', '--url', 'http://127.0.0.1:18090'])
            self.assertEqual(codex_ah['env']['AETHERHUB_HOME'], custom_ah_home)

            # Linux uvx without explicit AETHERHUB_HOME still attaches default ~/.aetherhub
            linux_uvx_exe = '/home/alice/.cache/uv/archive-v0/deadbeef/bin/python'
            res_linux = agent_bridge.install_agent(
                'claude',
                url='http://127.0.0.1:18090',
                home=fake_home,
                executable=linux_uvx_exe,
                which_fn=lambda _n: None,
                env={},
            )
            self.assertEqual(res_linux['mcp_command'], 'uvx')
            self.assertEqual(res_linux['mcp_env']['AETHERHUB_HOME'], str((fake_home / '.aetherhub').resolve()))

            # Uninstall Codex removes both [mcp_servers.aetherhub] and [mcp_servers.aetherhub.env]
            agent_bridge.uninstall_agent('codex', home=fake_home)
            self.assertEqual((fake_home / '.codex' / 'config.toml').read_text(encoding='utf8').strip(), '')


if __name__ == '__main__':
    unittest.main()
