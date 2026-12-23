"""Platform identity, failure isolation, shared GPU use, and real HTTP forwarding."""
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

import requests

from gateway import Attention
from model_catalog import public, validate
import modelscope_adapter as adapter
from notebook_model_bridge import create_server


class ModelScopeTests(unittest.TestCase):
    def test_three_original_platform_choices_have_separate_hardware_and_model_combinations(self):
        providers = {p['id']: p for p in public({})['providers']}
        self.assertTrue({'radeon', 'modelscope-nvidia', 'modelscope-amd'} <= providers.keys())
        self.assertEqual(validate({'provider': 'modelscope-nvidia', 'model': 'qwen27-q4'})['context'], 32768)
        self.assertEqual(validate({'provider': 'modelscope-amd', 'model': 'qwen27-q6'})['context'], 131072)
        self.assertIn('24GB', providers['modelscope-nvidia']['name'])
        self.assertIn('192GB', providers['modelscope-amd']['name'])

    def test_notebook_selection_uses_accelerator_and_rejects_offline_and_ambiguous_instances(self):
        rows = [{'InstanceId': 'cpu', 'AcceleratorType': 'CPU', 'ResourceType': 'free', 'Status': 'Running'},
                {'InstanceId': 'nv', 'AcceleratorType': 'GPU', 'ResourceType': 'free', 'Status': 'Running'},
                {'InstanceId': 'amd', 'AcceleratorType': 'AMD', 'ResourceType': 'free', 'Status': 'Running'}]
        self.assertEqual(adapter.choose_notebook(rows, 'modelscope-nvidia')['InstanceId'], 'nv')
        self.assertEqual(adapter.choose_notebook(rows, 'modelscope-amd')['InstanceId'], 'amd')
        rows[1]['Status'] = 'Stopped'
        with self.assertRaisesRegex(Attention, 'NVIDIA.*已停止'):
            adapter.choose_notebook(rows, 'modelscope-nvidia')
        rows[2]['Status'] = 'Failed'
        with self.assertRaisesRegex(Attention, 'AMD.*启动失败'):
            adapter.choose_notebook(rows, 'modelscope-amd')
        rows[1]['Status'] = 'Running'
        rows.append(dict(rows[1], InstanceId='nv2'))
        with self.assertRaisesRegex(Attention, '唯一'):
            adapter.choose_notebook(rows, 'modelscope-nvidia')
        self.assertEqual(adapter.choose_notebook(rows, 'modelscope-nvidia', 'nv2')['InstanceId'], 'nv2')

    def test_offline_platform_never_opens_gateway_or_starts_downloads(self):
        class UserError(Exception):
            pass
        client = Mock()
        client.notebooks.return_value = [{'InstanceId': 'amd', 'AcceleratorType': 'AMD',
                                          'ResourceType': 'free', 'Status': 'Failed'}]
        core = Mock(UserError=UserError)
        core.ModelScopeClient.return_value = client
        config = {'image_root': 'existing-image', 'language_selection': {'provider': 'modelscope-amd',
                  'model': 'qwen27-q6', 'context': 131072}, 'active_language': {'provider': 'kaggle'}}
        with patch('providers.load_image_core', return_value=core), patch.object(adapter, 'prepare_amd') as prepare:
            with self.assertRaisesRegex(Attention, '启动失败'):
                adapter.prepare_modelscope(config, lambda x: None, threading.Event())
            client.gateway.assert_not_called()
            prepare.assert_not_called()
            self.assertEqual(config['active_language']['provider'], 'kaggle')

    def test_shared_nvidia_gpu_blocks_image_service_and_other_workloads(self):
        spec = importlib.util.spec_from_file_location('modelscope_nv_test', Path(__file__).resolve().parent.parent / 'modelscope-nvidia-worker.py')
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        cards = [{'name': 'NVIDIA A10', 'total_mib': 23028, 'free_mib': 22500}]
        worker.validate_capacity(cards, False)
        with self.assertRaisesRegex(RuntimeError, 'ComfyUI'):
            worker.validate_capacity(cards, True)
        cards[0]['free_mib'] = 3000
        with self.assertRaisesRegex(RuntimeError, 'free VRAM'):
            worker.validate_capacity(cards, False)
        worker.validate_capacity(cards, False, already_loaded=True)

    def test_amd_hardware_mismatch_stops_before_setup(self):
        gateway = Mock()
        def inspect(code, **kwargs):
            compile(code, 'cloud-inspection.py', 'exec')
            return {'gpu_ok': False, 'architectures': ['gfx1100']}
        gateway.run.side_effect = inspect
        with patch('providers.ensure_cache') as cache:
            with self.assertRaisesRegex(Attention, 'gfx942'):
                adapter.prepare_amd(gateway, {}, lambda x: None, threading.Event())
            cache.assert_not_called()
            gateway.put.assert_not_called()

    def test_legacy_starter_handles_idempotent_success_exit(self):
        class Gateway:
            def run(self, code, **kwargs):
                values = {}
                exec(compile(code, 'starter', 'exec'), values)
                return values['result']
        self.assertTrue(adapter.run_starter(Gateway(), 'raise SystemExit(0)')['scheduled'])
        with self.assertRaisesRegex(RuntimeError, 'starter failed'):
            adapter.run_starter(Gateway(), 'raise SystemExit(1)')


class NotebookBridgeTests(unittest.TestCase):
    def test_private_proxy_refreshes_its_notebook_and_forwards_json_and_sse(self):
        seen = []
        class Upstream(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                seen.append(('GET', self.path))
                if self.path.startswith('/notebook/gateway-login?'):
                    self.send_response(204)
                    self.send_header('Set-Cookie', 'session=ready; Path=/')
                    self.end_headers()
                elif self.headers.get('Cookie') != 'session=ready':
                    self.send_response(302)
                    self.end_headers()
                else:
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.end_headers()
                    self.wfile.write(b'{"models":[{"name":"fixture","context_length":32768}]}' if self.path.endswith('/api/ps')
                                     else b'{"data":[{"id":"qwen38-27b-uncensored-q6"}]}')
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                seen.append(('POST', self.path, body, self.headers.get('Authorization')))
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream' if body.get('stream') else 'application/json')
                self.end_headers()
                if body.get('stream'):
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"323"}}]}\n\ndata: [DONE]\n\n')
                else:
                    self.wfile.write(b'{"choices":[{"message":{"content":"323"}}]}')
        upstream = ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = {'api': f'http://127.0.0.1:{upstream.server_port}/notebook/',
                     'login_base': f'http://127.0.0.1:{upstream.server_port}/notebook/', 'cookies': {'session': 'expired'}}
            (root / 'gateway.json').write_text(json.dumps(state))
            (root / 'token.json').write_text(json.dumps({'tokenResponse': {'Data': {'Result': {'Token': 'owner-test-token'}}}}))
            (root / 'connection.json').write_text(json.dumps({'local_port': 0, 'remote_port': 18081, 'api_key': 'owner-test-key',
                'engine': 'ollama', 'gateway_session': str(root / 'gateway.json'), 'token_entry': str(root / 'token.json')}))
            bridge = create_server(root / 'connection.json')
            threading.Thread(target=bridge.serve_forever, daemon=True).start()
            base = f'http://127.0.0.1:{bridge.server_port}'
            client = requests.Session()
            client.trust_env = False
            headers = {'Authorization': 'Bearer owner-test-key'}
            try:
                self.assertEqual(client.get(base + '/v1/models', timeout=5).status_code, 401)
                self.assertEqual(seen, [])
                r = client.get(base + '/v1/models', headers=headers, timeout=5)
                self.assertEqual(r.json()['data'][0]['id'], 'qwen38-27b-uncensored-q6')
                self.assertTrue(any('/gateway-login?' in x[1] for x in seen))
                self.assertEqual(json.loads((root / 'gateway.json').read_text())['cookies']['session'], 'ready')
                self.assertEqual(client.get(base + '/api/ps', headers=headers, timeout=5).json()['models'][0]['context_length'], 32768)
                self.assertEqual(seen[-1][1], '/notebook/proxy/18081/api/ps')
                payload = {'model': 'qwen38-27b-uncensored-q6', 'messages': [{'role': 'user', 'content': '17乘19'}],
                           'tools': [{'type': 'function', 'function': {'name': 'get_menu'}}], 'reasoning_effort': 'none'}
                r = client.post(base + '/v1/chat/completions', headers=headers, json=payload, timeout=5)
                self.assertEqual(r.json()['choices'][0]['message']['content'], '323')
                self.assertEqual(seen[-1][2], payload)
                self.assertEqual(seen[-1][3], 'Bearer owner-test-key')
                r = client.post(base + '/v1/chat/completions', headers=headers, json={**payload, 'stream': True}, timeout=5)
                self.assertIn('data: [DONE]', r.text)
                self.assertIn('323', r.text)
                self.assertEqual(client.get(base + '/api/ps?path=../../create', headers=headers, timeout=5).status_code, 404)
                self.assertEqual(client.get(base + '/api/create', headers=headers, timeout=5).status_code, 404)
                self.assertEqual(client.get(base + '/api/ps', timeout=5).status_code, 401)
                before=len(seen)
                self.assertEqual(client.get(base + '/api/ps', headers={'Authorization':'Bearer wrong-fixture'}, timeout=5).status_code, 401)
                self.assertEqual(len(seen),before)
                self.assertEqual(client.post(base + '/api/ps', headers=headers, json={}, timeout=5).status_code, 405)
                config = json.loads((root / 'connection.json').read_text())
                config['engine'] = 'llama.cpp'
                (root / 'connection.json').write_text(json.dumps(config))
                self.assertEqual(client.get(base + '/api/ps', headers=headers, timeout=5).status_code, 404)
            finally:
                client.close()
                bridge.shutdown()
                bridge.server_close()
                upstream.shutdown()
                upstream.server_close()


if __name__ == '__main__':
    unittest.main()
