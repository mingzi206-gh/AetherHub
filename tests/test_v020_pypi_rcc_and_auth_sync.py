"""Tests for AetherHub v0.2.0: PyPI dual-mode paths, Radeon RCC device-link auth, encrypted auth sync, CLI doctor, and Colab tunnel fallback."""
import ast
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase

import aetherhub_paths
import app as app_mod
from bootstrap import configuration
from compute import auth_sync, radeon_rcc
import compute_status
import desktop
from gateway import Attention
import release

ROOT = Path(__file__).resolve().parent.parent


class _FakeResp:
    def __init__(self, status_code=200, body=None, headers=None, text=''):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body
        self.headers = headers or {}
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
    def __init__(self, handlers):
        self._handlers = handlers
        self.calls = []

    def _dispatch(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        for key, fn in self._handlers.items():
            m, suffix = key
            if m == method and url.endswith(suffix):
                return fn(url, kwargs) if callable(fn) else fn
        return _FakeResp(404, {'detail': 'not found'})

    def get(self, url, **kwargs):
        return self._dispatch('GET', url, **kwargs)

    def post(self, url, **kwargs):
        return self._dispatch('POST', url, **kwargs)

    def delete(self, url, **kwargs):
        return self._dispatch('DELETE', url, **kwargs)

    def close(self):
        pass


class TestPathsAndPackaging(unittest.TestCase):
    def test_site_packages_detection_and_data_root(self):
        fake_site = Path('/usr/local/lib/python3.12/site-packages')
        self.assertTrue(aetherhub_paths.is_site_packages_install(fake_site))
        self.assertFalse(aetherhub_paths.is_site_packages_install(ROOT))

        with tempfile.TemporaryDirectory() as tmp:
            explicit = Path(tmp) / 'custom-home'
            self.assertEqual(
                aetherhub_paths.default_data_root(explicit, code_root=ROOT),
                explicit.resolve(),
            )
            with mock.patch.dict('os.environ', {'AETHERHUB_HOME': str(explicit)}, clear=False):
                self.assertEqual(
                    aetherhub_paths.default_data_root(None, code_root=ROOT),
                    explicit.resolve(),
                )
            with mock.patch.dict('os.environ', {}, clear=False):
                os_env = dict(__import__('os').environ)
                os_env.pop('AETHERHUB_HOME', None)
                with mock.patch.dict('os.environ', os_env, clear=True):
                    self.assertEqual(
                        aetherhub_paths.default_data_root(None, code_root=ROOT),
                        ROOT.resolve(),
                    )
                    self.assertEqual(
                        aetherhub_paths.default_data_root(None, code_root=fake_site),
                        (Path.home() / '.aetherhub').resolve(),
                    )

    def test_publish_pypi_workflow_and_worker_invariants(self):
        wf_path = ROOT / '.github/workflows/publish-pypi.yml'
        self.assertTrue(wf_path.is_file())
        wf_text = wf_path.read_text(encoding='utf8')
        self.assertIn('scripts/sync_wheel_assets.py', wf_text)
        self.assertIn('pypa/gh-action-pypi-publish@release/v1', wf_text)
        self.assertIn('https://pypi.org/p/aetherhub', wf_text)
        self.assertNotIn('C:\\Users', wf_text)

        worker_src = (ROOT / 'colab_llama_worker.py').read_text(encoding='utf8')
        ast.parse(worker_src)
        # Ensure only one top-level `ROOT =` line exists (embedded watchdog must use WATCH_ROOT).
        root_lines = [ln for ln in worker_src.splitlines() if ln.startswith('ROOT =')]
        self.assertEqual(len(root_lines), 1)
        self.assertIn('a.pinggy.io', worker_src)
        self.assertIn('nokey@localhost.run', worker_src)


class TestRadeonRccFlow(unittest.TestCase):
    def test_start_poll_probe_create_open_delete_and_status_fallback(self):
        synth_tok = 'rcc_' + 'live_test_token_001'
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg = configuration(tmp_root)
            ver_url = 'https://developer.amd.com.cn/radeon/cli/auth?tx=tx_123'
            poll_state = {'step': 0}

            def _poll_handler(_url, _kw):
                poll_state['step'] += 1
                if poll_state['step'] == 1:
                    return _FakeResp(200, {'status': 'pending', 'interval': 2})
                return _FakeResp(200, {
                    'status': 'authorized',
                    'access_token': synth_tok,
                    'expires_at': '2030-01-01T00:00:00Z',
                    'user': {'email': 'dev@example.com'},
                })

            handlers = {
                ('POST', '/api/cli/auth/start'): _FakeResp(200, {
                    'transaction_id': 'tx_123',
                    'secret': 'sec_' + 'abc123',
                    'verification_uri_complete': ver_url,
                    'expires_at': '2030-01-01T00:10:00Z',
                    'interval': 2,
                }),
                ('POST', '/api/cli/auth/poll'): _poll_handler,
                ('GET', '/api/cli/account'): _FakeResp(200, {'credits': 88.5, 'user': {'name': 'tester'}}),
                ('GET', '/api/cli/instances/current'): _FakeResp(200, {'status': 'running', 'instance_id': 'inst-99', 'ready': True}),
                ('GET', '/api/cli/capabilities'): _FakeResp(200, {'ssh': True}),
                ('GET', '/api/cli/catalog'): _FakeResp(200, {
                    'resource_pools': [{'pod_type': 'one-click'}],
                    'resource_templates': [{'name': 'resource-16c55g1u'}],
                }),
                ('POST', '/api/cli/instances'): _FakeResp(202, {'instance_id': 'inst-99', 'status': 'queued'}),
                ('POST', '/api/cli/instances/current/open'): _FakeResp(405, {'detail': 'method not allowed'}),
                ('GET', '/api/cli/instances/current/open'): _FakeResp(
                    302, headers={'Location': 'https://jupyter.anruicloud.com/_auth/start#ticket=t1'}
                ),
                ('DELETE', '/api/cli/instances/current'): _FakeResp(204),
                ('POST', '/api/cli/auth/logout'): _FakeResp(200, {'ok': True}),
            }
            sess_factory = lambda: _FakeSession(handlers)

            started = radeon_rcc.start_rcc_auth(cfg, site='china', root=tmp_root, session_factory=sess_factory)
            self.assertEqual(started['transaction_id'], 'tx_123')
            self.assertEqual(started['verification_url'], ver_url)

            p1 = radeon_rcc.poll_rcc_auth(cfg, transaction_id='tx_123', root=tmp_root, session_factory=sess_factory)
            self.assertEqual(p1['status'], 'pending')
            self.assertFalse(p1['authenticated'])

            p2 = radeon_rcc.poll_rcc_auth(cfg, transaction_id='tx_123', root=tmp_root, session_factory=sess_factory)
            self.assertTrue(p2['authenticated'])
            self.assertTrue(radeon_rcc.has_rcc_credential(cfg, root=tmp_root))

            # Reject Token Factory rc-* keys
            with self.assertRaises(Attention):
                radeon_rcc.save_rcc_credential(cfg, {'access_token': 'rc-' + 'tokenfactory'}, root=tmp_root)

            probe = radeon_rcc.rcc_probe_account_and_instance(cfg, root=tmp_root, session_factory=sess_factory)
            self.assertTrue(probe['authenticated'])
            self.assertEqual(probe['credits'], 88.5)

            created = radeon_rcc.rcc_create_instance(cfg, root=tmp_root, session_factory=sess_factory)
            self.assertEqual(created['status'], 'queued')

            opened = radeon_rcc.rcc_open_current_instance(cfg, root=tmp_root, session_factory=sess_factory)
            self.assertIn('jupyter.anruicloud.com', opened['url'])

            # compute_status.radeon falls back to RCC cleanly when no browser cookie exists
            with mock.patch.object(radeon_rcc, 'rcc_probe_account_and_instance', return_value=probe):
                with mock.patch('compute.radeon.radeon_status_with_refresh', return_value=('unconfigured', None, None)):
                    st = compute_status.radeon(cfg)
            self.assertEqual(st['login'], 'ready')
            self.assertEqual(st['auth_mode'], 'rcc')
            self.assertEqual(st['runtime'], 'running')
            self.assertEqual(st['quota']['remaining'], 88.5)
            self.assertTrue(st['auto_launch'])

            deleted = radeon_rcc.rcc_delete_instance(cfg, root=tmp_root, session_factory=sess_factory)
            self.assertTrue(deleted['destroyed'])

            radeon_rcc.rcc_logout(cfg, root=tmp_root, session_factory=sess_factory)
            self.assertFalse(radeon_rcc.has_rcc_credential(cfg, root=tmp_root))

    def test_wait_radeon_uses_rcc_queue_when_cookie_unconfigured(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = configuration(Path(tmp))
            cfg['radeon_queue_retry_sec'] = 5
            probes = [
                {'authenticated': True, 'instance': {'status': 'not_found'}},
                {'authenticated': True, 'instance': {'status': 'running', 'ready': True}},
            ]
            idx = {'i': 0}

            def _fake_probe(_cfg):
                val = probes[min(idx['i'], len(probes) - 1)]
                idx['i'] += 1
                return val

            msgs = []
            cancel = threading.Event()
            svc = object.__new__(release.Release)
            with mock.patch('compute.radeon.radeon_status_with_refresh', return_value=('unconfigured', None, None)):
                with mock.patch.object(radeon_rcc, 'has_rcc_credential', return_value=True):
                    with mock.patch.object(radeon_rcc, 'rcc_probe_account_and_instance', side_effect=_fake_probe):
                        with mock.patch.object(radeon_rcc, 'rcc_create_instance', return_value={'status': 'queued'}) as m_create:
                            with mock.patch.object(cancel, 'wait', return_value=False):
                                svc.wait_radeon(cfg, msgs.append, cancel)
            self.assertEqual(m_create.call_count, 1)
            self.assertTrue(any('RCC' in m for m in msgs))


class TestEncryptedAuthSyncAndPairing(unittest.TestCase):
    def test_encrypt_decrypt_roundtrip_and_tamper_rejection(self):
        payload = {'radeon_rcc': {'access_token': 'rcc_' + 'secret_xyz', 'base_url': 'https://developer.amd.com.cn/radeon'}}
        code = auth_sync.generate_pairing_code()
        env = auth_sync.encrypt_sync_envelope(payload, code, ttl_sec=300)
        raw_str = json.dumps(env)
        self.assertNotIn('secret_xyz', raw_str)

        decoded = auth_sync.decrypt_sync_envelope(env, code)
        self.assertEqual(decoded, payload)

        with self.assertRaises(Attention):
            auth_sync.decrypt_sync_envelope(env, 'WRONG-CODE')

        tampered = dict(env, ciphertext='A' + env['ciphertext'][1:])
        with self.assertRaises(Attention):
            auth_sync.decrypt_sync_envelope(tampered, code)

        with self.assertRaises(Attention):
            auth_sync.decrypt_sync_envelope(env, code, now=int(time.time()) + 5000)

    def test_pairing_manager_single_use_and_lockout(self):
        mgr = auth_sync.PairingManager()
        started = mgr.start(ttl_sec=300)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = configuration(Path(tmp))
            synth_payload = {'radeon_rcc': {'access_token': 'rcc_' + 'pair_ok_99', 'base_url': 'https://developer.amd.com.cn/radeon'}}
            env = auth_sync.encrypt_sync_envelope(synth_payload, started['code'], ttl_sec=300)
            res = mgr.consume_push(cfg, pair_id=started['pair_id'], code=started['code'], envelope=env, root=Path(tmp))
            self.assertTrue(res['ok'])
            self.assertIn('radeon_rcc', res['imported'])
            self.assertTrue(radeon_rcc.has_rcc_credential(cfg, root=Path(tmp)))

            # Second use must fail (single-use)
            with self.assertRaises(Attention):
                mgr.consume_push(cfg, pair_id=started['pair_id'], code=started['code'], envelope=env, root=Path(tmp))

        # 5 wrong attempts lock out
        s2 = mgr.start(ttl_sec=300)
        for _ in range(6):
            with self.assertRaises(Attention):
                mgr.consume_push({}, pair_id=s2['pair_id'], code='AAAA-BBBB', envelope={})

    def test_kaggle_headless_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = auth_sync.configure_kaggle_headless('alice', 'kg_' + 'key_12345', home_dir=Path(tmp))
            self.assertTrue(res['ok'])
            saved = json.loads((Path(tmp) / '.kaggle' / 'kaggle.json').read_text(encoding='utf8'))
            self.assertEqual(saved['username'], 'alice')
            self.assertEqual(saved['key'], 'kg_' + 'key_12345')


class TestCliDoctorAndVersion(unittest.TestCase):
    def test_cli_version_and_doctor_json(self):
        buf = io.StringIO()
        with mock.patch('sys.stdout', buf):
            with self.assertRaises(SystemExit) as cm:
                desktop.main(['--version'])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn(aetherhub_paths.APP_VERSION, buf.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with mock.patch('sys.stdout', out):
                rc = desktop.main(['doctor', '--home', tmp, '--port', '18997', '--json'])
            self.assertEqual(rc, 0)
            data = json.loads(out.getvalue())
            self.assertTrue(data['ok'])
            self.assertEqual(data['version'], aetherhub_paths.APP_VERSION)
            self.assertTrue(data['web_ui_ready'])
            self.assertTrue(data['catalog_ready'])
            self.assertIn('aetherhub', data['mcp_config']['mcpServers'])


class TestHttpAuthSyncRoutes(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        cfg = configuration(self._root)
        cfg['host'] = '0.0.0.0'
        cfg['admin_token'] = 'ah-test-' + 'admin-secret-token'
        self._admin_tok = cfg['admin_token']
        return app_mod.create_app(cfg)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_pair_push_and_sync_routes_with_remote_admin_token(self):
        # 1. Start pairing requires admin token
        r_unauth = await self.client.post('/api/compute/auth/pair/start', json={'ttl_sec': 300})
        self.assertEqual(r_unauth.status, 401)

        # Fetch CSRF token via authenticated /api/state
        r_state = await self.client.get(
            '/api/state',
            headers={'X-AetherHub-Admin-Token': self._admin_tok},
        )
        self.assertEqual(r_state.status, 200)
        state_data = await r_state.json()
        auth_headers = {
            'X-AetherHub-Admin-Token': self._admin_tok,
            'X-Workbench-Token': state_data['csrf'],
        }

        r_start = await self.client.post(
            '/api/compute/auth/pair/start',
            json={'ttl_sec': 300},
            headers=auth_headers,
        )
        self.assertEqual(r_start.status, 200)
        pair_data = await r_start.json()
        self.assertIn('pair_id', pair_data)
        self.assertIn('code', pair_data)

        # 2. Pair push works WITHOUT admin token or CSRF (authenticated by one-time code + MAC)
        synth_payload = {'radeon_rcc': {'access_token': 'rcc_' + 'http_pair_77', 'base_url': 'https://developer.amd.com.cn/radeon'}}
        env = auth_sync.encrypt_sync_envelope(synth_payload, pair_data['code'], ttl_sec=300)
        r_push = await self.client.post(
            '/api/compute/auth/pair/push',
            json={'pair_id': pair_data['pair_id'], 'code': pair_data['code'], 'envelope': env},
        )
        self.assertEqual(r_push.status, 200)
        push_body = await r_push.json()
        self.assertTrue(push_body['ok'])
        self.assertIn('radeon_rcc', push_body['imported'])

        # 3. Export encrypted sync bundle via HTTP (requires explicit passcode; response never echoes passcode)
        r_exp_missing = await self.client.post(
            '/api/compute/auth/sync-export',
            json={'providers': ['radeon'], 'ttl_sec': 600},
            headers=auth_headers,
        )
        self.assertEqual(r_exp_missing.status, 409)

        export_passcode = auth_sync.generate_pairing_code()
        r_exp = await self.client.post(
            '/api/compute/auth/sync-export',
            json={'providers': ['radeon'], 'ttl_sec': 600, 'passcode': export_passcode},
            headers=auth_headers,
        )
        self.assertEqual(r_exp.status, 200)
        exp_data = await r_exp.json()
        self.assertIn('radeon_rcc', exp_data['included'])
        self.assertNotIn('passcode', exp_data)
        self.assertNotIn(export_passcode, json.dumps(exp_data))
        self.assertNotIn('http_pair_77', json.dumps(exp_data))

        r_imp = await self.client.post(
            '/api/compute/auth/sync-import',
            json={'envelope': exp_data['envelope'], 'passcode': export_passcode},
            headers=auth_headers,
        )
        self.assertEqual(r_imp.status, 200)
        imp_data = await r_imp.json()
        self.assertTrue(imp_data['ok'])


if __name__ == '__main__':
    unittest.main()
