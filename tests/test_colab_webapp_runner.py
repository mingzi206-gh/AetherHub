"""Unit tests for colab_webapp_runner ownership safety and compute.colab_apps."""
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import colab_webapp_runner
from compute import colab_apps


class _FakeResponse:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f'HTTP {self.status_code}')


class _FakeAssignment:
    def __init__(self, acc_name, url, endpoint='m-s-ep1'):
        self.accelerator = types.SimpleNamespace(name=acc_name)
        self.runtime_proxy_info = types.SimpleNamespace(url=url, token='tok-1')
        self.endpoint = endpoint


class ColabWebAppRunnerTests(unittest.TestCase):
    def test_read_owner_state_distinguishes_missing_vs_error(self):
        assignment = _FakeAssignment('A100', 'https://proxy.example/1')

        with mock.patch.object(colab_webapp_runner, '_contents_request', return_value=_FakeResponse(404)):
            self.assertEqual(colab_webapp_runner._read_owner_state(object(), assignment), ('missing', None))

        with mock.patch.object(colab_webapp_runner, '_contents_request', side_effect=TimeoutError('proxy timeout')):
            state, reason = colab_webapp_runner._read_owner_state(object(), assignment)
            self.assertEqual(state, 'error')
            self.assertIn('proxy timeout', reason)

        with mock.patch.object(colab_webapp_runner, '_contents_request', return_value=_FakeResponse(503)):
            self.assertEqual(colab_webapp_runner._read_owner_state(object(), assignment), ('error', 'HTTP 503'))

        owner_doc = {'project': 'ai-workbench', 'deployment_id': 'colab-a100:colab-h3-comfy'}
        ok_resp = _FakeResponse(200, {'content': json.dumps(owner_doc)})
        with mock.patch.object(colab_webapp_runner, '_contents_request', return_value=ok_resp):
            self.assertEqual(colab_webapp_runner._read_owner_state(object(), assignment), ('ok', owner_doc))

    def _run_deploy_with_fakes(self, assignments, owner_states, accelerators, adopt_existing=True):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            worker_file = tmp_path / 'worker.py'
            worker_file.write_text('print("ok")\n', encoding='utf8')
            result_file = tmp_path / 'result.json'

            assigned_calls = []
            written_owners = []

            class FakeClient:
                def __init__(self, prod, sess):
                    pass

                def list_assignments(self):
                    return list(assignments)

                def get_consumption_user_info(self):
                    return types.SimpleNamespace(paid_compute_units_balance=50.0)

                def assign(self, uid, variant=None, accelerator=None, shape=None):
                    assigned_calls.append((accelerator, shape))
                    return _FakeAssignment(accelerator, 'https://proxy.example/new', endpoint='m-s-new')

            fake_settings = types.ModuleType('settings')
            fake_settings.PROXIES = {}
            fake_settings.CONFIG_DIR = str(tmp_path)
            fake_settings.ACCOUNTS = ['acc1.json']

            fake_persist = types.ModuleType('_colab_persist_drive')
            fake_persist.credentials = lambda acc: (None, object())
            fake_persist.execute_script = lambda sess, url, token, code, name, timeout=60: 'COLAB_VM: ok'

            fake_colab_cli = types.ModuleType('colab_cli')
            fake_colab_client = types.ModuleType('colab_cli.client')
            fake_colab_client.Accelerator = types.SimpleNamespace(H100='H100', G4='G4', A100='A100', L4='L4', T4='T4')
            fake_colab_client.Client = FakeClient
            fake_colab_client.Prod = lambda: object()
            fake_colab_client.Shape = types.SimpleNamespace(HIGH_RAM='HIGH_RAM')
            fake_colab_client.Variant = types.SimpleNamespace(GPU='GPU')

            def fake_owner_state(sess, a):
                return owner_states.get(a.runtime_proxy_info.url, ('missing', None))

            def fake_write_owner(sess, a, dep_id, remote_root):
                written_owners.append((a.runtime_proxy_info.url, a.accelerator.name, dep_id))
                return {'project': 'ai-workbench', 'deployment_id': dep_id, 'runtime_id': 'rid-' + a.accelerator.name}

            control = {
                'replica_root': str(tmp_path),
                'account': 'acc1.json',
                'deployment_id': 'colab-a100:colab-h3-comfy',
                'remote_root': '/content/h3-comfy',
                'worker_script': str(worker_file),
                'accelerators': accelerators,
                'adopt_existing': adopt_existing,
                'result_file': str(result_file),
                'timeout': 30,
            }

            with mock.patch.dict(sys.modules, {
                'settings': fake_settings,
                '_colab_persist_drive': fake_persist,
                'colab_cli': fake_colab_cli,
                'colab_cli.client': fake_colab_client,
            }), mock.patch.object(colab_webapp_runner, '_read_owner_state', side_effect=fake_owner_state), \
                mock.patch.object(colab_webapp_runner, '_write_owner', side_effect=fake_write_owner), \
                mock.patch.object(colab_webapp_runner, '_read_remote_json', return_value={'stage': 'ready', 'cf_url': 'https://try.example'}):
                colab_webapp_runner._deploy(control)

            return json.loads(result_file.read_text(encoding='utf8')), assigned_calls, written_owners

    def test_adopt_existing_skips_error_and_disallowed_gpu(self):
        # L4 is not in allowed ['A100'], and A100 has a transient error -> must NOT adopt either; must assign fresh A100
        a_l4 = _FakeAssignment('L4', 'https://proxy.example/l4')
        a_err = _FakeAssignment('A100', 'https://proxy.example/err')
        res, assigned, written = self._run_deploy_with_fakes(
            assignments=[a_l4, a_err],
            owner_states={
                'https://proxy.example/l4': ('missing', None),
                'https://proxy.example/err': ('error', 'HTTP 503'),
            },
            accelerators=['A100'],
            adopt_existing=True,
        )
        self.assertEqual(res['accelerator'], 'A100')
        self.assertEqual(len(assigned), 1)
        self.assertEqual(written, [('https://proxy.example/new', 'A100', 'colab-a100:colab-h3-comfy')])

    def test_adopt_existing_adopts_only_explicit_missing_allowed_gpu(self):
        a_h100 = _FakeAssignment('H100', 'https://proxy.example/h100')
        res, assigned, written = self._run_deploy_with_fakes(
            assignments=[a_h100],
            owner_states={'https://proxy.example/h100': ('missing', None)},
            accelerators=['H100', 'A100'],
            adopt_existing=True,
        )
        self.assertEqual(res['accelerator'], 'H100')
        self.assertEqual(assigned, [])
        self.assertEqual(written, [('https://proxy.example/h100', 'H100', 'colab-a100:colab-h3-comfy')])

    def test_colab_apps_uses_dynamic_accelerator_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            wb_root = Path(tmp)
            spec = {
                'provider': 'colab-a100',
                'id': 'colab-h3-comfy',
                'slug': 'h3-comfy',
                'worker_script': 'recipes/h3-comfy-colab/setup_worker.py',
                'health_path': '/system_stats',
                'space_id': 'colab-a100',
            }

            def fake_cmd(args, emit, cancel, timeout=None):
                ctrl = json.loads(Path(args[-1]).read_text(encoding='utf8'))
                Path(ctrl['result_file']).write_text(json.dumps({
                    'ok': True,
                    'ui_url': 'https://h100.trycloudflare.com',
                    'endpoint': 'm-s-h100',
                    'runtime_id': 'rid-1',
                    'accelerator': 'H100',
                }), encoding='utf8')

            out = colab_apps.deploy_colab_webapp(
                {'workbench_root': str(wb_root)}, {}, {}, spec, lambda m: None, None, command_fn=fake_cmd
            )
            self.assertEqual(out['colab_accelerator'], 'H100')
            self.assertEqual(out['entry_links'][0]['label'], '打开 ComfyUI (Colab H100)')

            logs = []
            colab_apps.stop_colab_webapp(
                {'workbench_root': str(wb_root)},
                {'id': 'svc1', 'colab_accelerator': 'H100', 'colab_runtime_id': 'rid-1'},
                logs.append,
                None,
                command_fn=lambda args, emit, cancel, timeout=None: None,
            )
            self.assertTrue(any('H100' in line for line in logs))

    def test_providers_command_streams_sanitized_output_and_surfaces_failure_reason(self):
        import threading
        import colab_adapter
        import providers
        from gateway import Attention

        emitted = []
        cancel = threading.Event()
        code = (
            "import sys; "
            "print('progress: Bearer secret-token-123 sk-abcdef123456', flush=True); "
            "print('Colab 未完成：ColabRequestError HTTP 403', flush=True); "
            "sys.exit(1)"
        )
        with self.assertRaises(Attention) as caught:
            providers.command([sys.executable, '-c', code], emitted.append, cancel, timeout=15)
        self.assertTrue(any('[redacted]' in line for line in emitted))
        self.assertFalse(any('secret-token-123' in line or 'sk-abcdef123456' in line for line in emitted))
        self.assertIn('Colab 未完成：ColabRequestError HTTP 403', str(caught.exception))

        class ColabRequestError(Exception):
            status_code = 429

        msg = colab_adapter._safe_colab_error(ColabRequestError('quota exceeded at https://colab.internal/secret?token=abc'))
        self.assertIn('HTTP 429', msg)
        self.assertIn('免费 GPU 额度受限', msg)
        self.assertNotIn('https://colab.internal', msg)
        self.assertNotIn('token=abc', msg)


if __name__ == '__main__':
    unittest.main()
