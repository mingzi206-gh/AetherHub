"""Regression tests for first-principles control-plane hardening (v0.2.6)."""
from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

import requests

from bootstrap import configuration
from compute import ephemeral_tunnel, kaggle as compute_kaggle, radeon as compute_radeon, radeon_rcc, radeon_tasks, remote_browser_auth
import compute_status
import desktop
from engines import strata as strata_engine
from gateway import Attention
import language_options
import managed_services
import model_catalog as catalog
import modelscope_adapter
import release
import service_lifecycle


class _Resp:
    def __init__(self, status_code=200, payload=None, text='', cookies=None, url=''):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else '')
        self.content = self.text.encode('utf8')
        self.ok = 200 <= status_code < 300
        self.cookies = cookies or []
        self.url = url

    def json(self):
        if self._payload is not None:
            return self._payload
        return json.loads(self.text)

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f'HTTP {self.status_code}')


class TestFracture1AuthAuthorityAndRouting(unittest.TestCase):
    def test_wait_radeon_falls_back_to_rcc_when_cookie_expired(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = configuration(Path(tmp))
            cfg['radeon_queue_retry_sec'] = 5
            probes = [
                {'authenticated': True, 'instance': {'status': 'allocating', 'queue_position': 34, 'queue_size': 50, 'phase': 'waiting_for_gpu'}},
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
            with mock.patch('compute.radeon.radeon_status_with_refresh', return_value=('expired', None, None)):
                with mock.patch.object(radeon_rcc, 'has_rcc_credential', return_value=True):
                    with mock.patch.object(radeon_rcc, 'rcc_probe_account_and_instance', side_effect=_fake_probe):
                        with mock.patch.object(cancel, 'wait', return_value=False):
                            svc.wait_radeon(cfg, msgs.append, cancel)
            self.assertTrue(any('#34/50' in m and 'waiting_for_gpu' in m for m in msgs), msgs)

    def test_radeon_notebook_rcc_does_not_recreate_cookie_file_even_on_expired_cookie(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = configuration(tmp_path)
            saved_cookies = []

            class FakeStore:
                def __init__(self, path):
                    self.path = path

                def load(self):
                    return []

                def save(self, data):
                    saved_cookies.append(data)

            fake_store = FakeStore(tmp_path / 'private/radeon-login.dpapi.json')
            fake_store.path.parent.mkdir(parents=True, exist_ok=True)
            fake_store.path.write_text('[]', encoding='utf8')

            class FakeSess:
                def __init__(self):
                    self.headers = {}
                    self.cookies = []

                def get(self, url, **kw):
                    html = '<script id="jupyter-config-data">{"baseUrl": "/user/inst-123/"}</script>'
                    return _Resp(200, text=html, url='https://jupyter.anruicloud.com/user/inst-123/lab')

                def close(self):
                    pass

            with mock.patch.object(radeon_rcc, 'has_rcc_credential', return_value=True):
                with mock.patch.object(
                    radeon_rcc,
                    'rcc_probe_account_and_instance',
                    return_value={'authenticated': True, 'instance': {'status': 'running', 'ready': True, 'instance_id': 'inst-123'}},
                ):
                    with mock.patch.object(
                        radeon_rcc,
                        'rcc_open_current_instance',
                        return_value={'url': 'https://jupyter.anruicloud.com/open', 'instance_id': 'inst-123'},
                    ):
                        with mock.patch('compute.radeon.Notebook.request', return_value=_Resp(200, payload=[])):
                            gw = compute_radeon.radeon_notebook(
                                cfg,
                                lambda *_: None,
                                secret_store_fn=lambda *_a, **_kw: fake_store,
                                session_fn=FakeSess,
                            )
            self.assertIsNotNone(gw)
            # Critical invariant: RCC path must NEVER write/recreate radeon-login.dpapi.json!
            self.assertEqual(saved_cookies, [])

    def test_auth_radeon_status_does_not_leak_modelscope_remote_browser_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            cfg = configuration(data_dir)
            # Plant a ModelScope remote browser status file
            st_path = remote_browser_auth.status_file_path(cfg, data_dir)
            st_path.parent.mkdir(parents=True, exist_ok=True)
            st_path.write_text(json.dumps({
                'provider': 'modelscope',
                'status': 'waiting',
                'authenticated': False,
                'login_url': 'https://example.pinggy.link/s/abc',
            }), encoding='utf8')

            # Provider-scoped helper isolates ModelScope from Radeon
            iso = remote_browser_auth.read_remote_auth_status(cfg, root=data_dir, provider='radeon')
            self.assertEqual(iso['provider'], 'radeon')
            self.assertEqual(iso['status'], 'idle')

            # CLI `aetherhub auth radeon --status` queries Radeon RCC, not ModelScope remote browser file
            args = mock.MagicMock(
                web=False, qr=False, setup=False, status=True, stop=False,
                refresh=False, click='', drag='', type_text='', press_key='',
                logout=False, start=False, poll='', site='china', no_open=True, headless=True,
                token='', token_stdin=False, token_file='',
            )
            buf = io.StringIO()
            with mock.patch.object(radeon_rcc, 'has_rcc_credential', return_value=True):
                with mock.patch.object(
                    radeon_rcc,
                    'rcc_probe_account_and_instance',
                    return_value={'authenticated': True, 'credits': 42.0, 'instance': {'status': 'allocating'}},
                ):
                    with mock.patch('sys.stdout', buf):
                        rc = desktop._cli_auth(cfg, 'radeon', args, data_dir)
            self.assertEqual(rc, 0)
            out = json.loads(buf.getvalue())
            self.assertEqual(out['provider'], 'radeon')
            self.assertEqual(out['auth_mode'], 'rcc')
            self.assertTrue(out['authenticated'])

    def test_release_spec_normalizes_bare_colab_account_label(self):
        svc = object.__new__(release.Release)
        svc.config = {}
        svc.data = {'machines': {}}
        svc.machines = mock.MagicMock()
        spec1 = svc.spec({'model': 'qwen4-heresy-q4', 'machine': 'colab-t4', 'colab_account': 'account1'})
        spec2 = svc.spec({'model': 'qwen4-heresy-q4', 'machine': 'colab-t4', 'colab_account': 'token.account1.json'})
        self.assertEqual(spec1['colab_account'], 'token.account1.json')
        self.assertEqual(spec2['colab_account'], 'token.account1.json')
        with self.assertRaises(Attention):
            svc.spec({'model': 'qwen4-heresy-q4', 'machine': 'colab-t4', 'colab_account': 'bad/../../name'})

    def test_ephemeral_tunnel_healthz_rejects_redirects_and_404(self):
        class FakeSess:
            def __init__(self, responses):
                self._resps = list(responses)

            def get(self, *_a, **_kw):
                return self._resps.pop(0) if len(self._resps) > 1 else self._resps[0]

            def close(self):
                pass

        with mock.patch.object(ephemeral_tunnel, 'has_explicit_env_proxy', return_value=True):
            with mock.patch.object(ephemeral_tunnel, 'gateway_session', return_value=FakeSess([_Resp(302), _Resp(404)])):
                with mock.patch('time.sleep', return_value=None):
                    self.assertFalse(ephemeral_tunnel._is_url_reachable('https://dashboard.pinggy.io', wait_sec=0.05))
            with mock.patch.object(ephemeral_tunnel, 'gateway_session', return_value=FakeSess([_Resp(200, payload={'ok': True})])):
                self.assertTrue(ephemeral_tunnel._is_url_reachable('https://abc.run.pinggy-free.link', wait_sec=0.2))

    def test_modelscope_adapter_auto_refreshes_on_login_required(self):
        class FakeLoginRequired(Exception):
            pass

        class FakeUserError(Exception):
            pass

        calls = {'n': 0}

        class FakeClient:
            def __init__(self, root):
                self.root = Path(root)

            def notebooks(self):
                calls['n'] += 1
                if calls['n'] == 1:
                    raise FakeLoginRequired('expired')
                return [{
                    'AcceleratorType': 'GPU',
                    'ResourceType': 'free',
                    'Status': 'Running',
                    'Url': {'WebIDEUrl': 'https://dsw.example/ide/foo'},
                }]

            def gateway(self, _nb):
                return mock.MagicMock(state={'api': 'https://dsw.example/', 'cookies': []})

        fake_core = mock.MagicMock(LoginRequired=FakeLoginRequired, UserError=FakeUserError, ModelScopeClient=FakeClient)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = configuration(Path(tmp))
            with mock.patch('providers.load_image_core', return_value=fake_core):
                with mock.patch('compute.modelscope.refresh_modelscope_session_from_token', return_value=True) as m_ref:
                    gw, _folder = modelscope_adapter.connect(
                        cfg,
                        {'provider': 'modelscope-nvidia', 'model': 'qwen4-heresy-q4', 'context': 8192},
                        lambda *_: None,
                    )
            self.assertEqual(m_ref.call_count, 1)
            self.assertEqual(calls['n'], 2)
            self.assertIsNotNone(gw)


class TestFracture2LegacyModelsAndHeadlessPackaging(unittest.TestCase):
    def test_deepseek9_on_radeon_uses_modern_manifest_pipeline(self):
        sel_radeon = {'provider': 'radeon', 'model': 'deepseek9-q4', 'context': 8192}
        sel_colab = {'provider': 'colab-t4', 'model': 'deepseek9-q4', 'context': 32768}
        self.assertTrue(catalog.is_new(sel_radeon))
        self.assertFalse(catalog.is_new(sel_colab))
        dep = catalog.deployment(sel_radeon)
        self.assertEqual(dep['remote_port'], 18216)
        self.assertEqual(dep['local_port'], 21416)

    def test_missing_language_root_never_raises_raw_keyerror(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = configuration(Path(tmp))
            self.assertNotIn('language_root', cfg)
            # recover_radeon_language raises friendly Attention (never KeyError)
            with self.assertRaises(Attention):
                compute_radeon.recover_radeon_language(cfg, lambda *_: None, threading.Event())
            # managed_services.language_record & service_lifecycle.stop_bridges do not crash
            rec = managed_services.language_record(cfg, {'provider': 'radeon', 'model': 'qwen27-q6', 'context': 131072})
            self.assertEqual(rec['provider'], 'radeon')
            stop_res = service_lifecycle.stop_bridges(cfg, rec)
            self.assertEqual(stop_res, {'state': 'no_local_bridge'})


class TestFracture3And4ProvisioningQueueAndStrata(unittest.TestCase):
    def test_rcc_create_instance_auto_registers_ssh_key_and_degrades_cleanly(self):
        posted = []

        class FakeSess:
            def get(self, url, **_kw):
                if url.endswith('/api/cli/catalog'):
                    return _Resp(200, payload={
                        'ssh_configured': False,
                        'resource_pools': [{'pod_type': 'one-click'}],
                        'resource_templates': [{'name': 'resource-16c55g1u'}],
                    })
                return _Resp(404)

            def post(self, url, json=None, **_kw):
                posted.append((url, json))
                if url.endswith('/api/cli/ssh-key'):
                    return _Resp(200, payload={'ok': True})
                if url.endswith('/api/cli/instances'):
                    return _Resp(202, payload={'status': 'allocating', 'queue_position': 12, 'queue_size': 50})
                return _Resp(404)

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            cfg = configuration(Path(tmp))
            with mock.patch.object(radeon_rcc, 'load_rcc_credential', return_value={'access_token': 'tok', 'base_url': 'https://developer.amd.com.cn/radeon'}):
                with mock.patch.object(radeon_rcc, '_find_or_create_ssh_public_key', return_value='ssh-ed25519 AAAA test@local'):
                    res = radeon_rcc.rcc_create_instance(cfg, root=Path(tmp), session_factory=FakeSess)
        self.assertEqual(res['status'], 'queued')
        self.assertTrue(res['ssh_key_uploaded'])
        self.assertEqual(res['queue']['queue_position'], 12)
        self.assertTrue(any(u.endswith('/api/cli/ssh-key') for u, _ in posted))

    def test_allocating_status_maps_to_starting_and_wait_rcc_tolerates_network_blip(self):
        self.assertEqual(compute_status.notebook_state('allocating'), 'starting')
        with tempfile.TemporaryDirectory() as tmp:
            cfg = configuration(Path(tmp))
            probes = [
                {'authenticated': False, 'reason': 'network_error:timeout'},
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
            with mock.patch.object(radeon_rcc, 'rcc_probe_account_and_instance', side_effect=_fake_probe):
                with mock.patch.object(cancel, 'wait', return_value=False):
                    svc._wait_radeon_via_rcc(cfg, msgs.append, cancel)
            self.assertTrue(any('波动' in m for m in msgs), msgs)

    def test_strata_urls_and_worker_source_syntax(self):
        bin_urls, src_urls = strata_engine.strata_artifact_urls('v0.2.29', 'rocm', mirror_base='https://hf-mirror.com/strata')
        self.assertTrue(bin_urls[0].startswith('https://hf-mirror.com/strata/'))
        self.assertTrue(any('gh-proxy.org' in u for u in bin_urls))
        self.assertTrue(any('cdn.gh-proxy.org' in u for u in src_urls))
        src = strata_engine.build_strata_worker_source(release='v0.2.29', backend='rocm', arch='qwen4exp_q4_lite')
        ast.parse(src)


class TestFracture5CompileResilienceAndKaggleObservability(unittest.TestCase):
    def test_poll_detached_worker_survives_transient_liveness_timeout_during_compile(self):
        states = iter([{'stage': 'compiling_hip_engine'}] * 15 + [{'stage': 'ready'}])

        class FakeGW:
            def __init__(self):
                self.run_calls = 0

            def read(self, _name, default=None):
                return next(states, {'stage': 'ready'})

            def run(self, _code, timeout=35):
                self.run_calls += 1
                raise requests.exceptions.ReadTimeout('read timeout=12')

        gw = FakeGW()
        msgs = []
        with mock.patch('time.sleep', return_value=None):
            final = radeon_tasks.poll_detached_worker(
                gw,
                remote_root='/workspace/demo',
                emit=msgs.append,
                poll_interval=0.01,
                liveness_check_every=4,
                max_consecutive_errors=12,
            )
        self.assertEqual(final['stage'], 'ready')
        self.assertGreaterEqual(gw.run_calls, 1)
        self.assertTrue(any('探活响应较慢' in str(m) for m in msgs), msgs)

    def test_verify_connection_retries_transient_readtimeout_on_loopback_bridge(self):
        calls = {'n': 0}

        class FakeSess:
            def get(self, url, **_kw):
                calls['n'] += 1
                if url.endswith('/models') and calls['n'] == 1:
                    raise requests.exceptions.ReadTimeout('read timeout=12')
                if url.endswith('/models'):
                    return _Resp(200, payload={'data': [{'id': 'workbench/qwen4-heresy-q4:q4_k_m'}]})
                if url.endswith('/props'):
                    return _Resp(200, payload={'default_generation_settings': {'n_ctx': 8192}})
                return _Resp(404)

        sel = {'provider': 'radeon', 'model': 'qwen4-heresy-q4', 'context': 8192}
        with mock.patch('language_options.session', return_value=FakeSess()):
            with mock.patch('time.sleep', return_value=None):
                res = language_options.verify_connection(
                    {'base_url': 'http://127.0.0.1:21301/v1', 'api_key': 'k', 'engine': 'llama.cpp'},
                    sel,
                    chat=False,
                )
        self.assertGreaterEqual(calls['n'], 3)
        self.assertEqual(res['context'], 8192)

    def test_kaggle_surfaces_failure_message_instead_of_silent_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = configuration(tmp_path)
            cfg['language_selection'] = {'provider': 'kaggle', 'model': 'qwen4-heresy-q4', 'context': 8192}
            api = mock.MagicMock()
            api.config_values = {'username': 'tester'}
            api.get_config_value.return_value = 'tester'
            api.kernels_status.return_value = {'status': 'ERROR', 'failureMessage': 'CUDA out of memory during startup'}
            with self.assertRaises(Attention) as ctx:
                compute_kaggle.prepare_kaggle(
                    cfg,
                    lambda *_: None,
                    threading.Event(),
                    candidate_fn=lambda _c: cfg['language_selection'],
                    connection_path_fn=lambda _c, _s: tmp_path / 'conn.json',
                    private_root_fn=lambda _c: tmp_path,
                    verify_connection_fn=lambda *_a, **_kw: None,
                    kaggle_api_fn=lambda _c: api,
                    initial_kernel_state_fn=lambda _a, _r: 'RUNNING',
                    kernel_state_fn=lambda r: r['status'],
                    parse_endpoint_fn=lambda _t: None,
                    pushed_kernel_ref_fn=lambda _r, ref, *_a: ref,
                    kaggle_service_source_fn=lambda *_a, **_kw: 'print("hi")',
                    root=compute_kaggle.ROOT,
                )
            self.assertIn('CUDA out of memory', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
