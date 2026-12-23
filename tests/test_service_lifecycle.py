import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import requests

from gateway import Attention
from jobs import JobManager
import language_options
import managed_services as managed
import service_lifecycle as lifecycle


class LifecycleTests(unittest.TestCase):
    def config(self, folder):
        return {'workbench_root': str(folder), 'tavern_root': str(folder / 'tavern'),
                'modules': [{'id': 'tingyulou', 'title': '听雨楼', 'application': 'SillyTavern'}],
                'external_app': {'application': 'SillyTavern', 'url': 'http://127.0.0.1:8000/'}}

    def record(self, identity, kind='video'):
        return {'id': identity, 'kind': kind, 'title': identity, 'provider': 'test-provider',
                'platform': 'controlled test resource', 'consumers': ['video-editor'],
                'connection_file': 'private-test-path', 'api_key': 'must-not-enter-ui'}

    def test_registry_accepts_model_types_independently_of_tavern_without_exposing_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(Path(tmp))
            for kind in ['language', 'image', 'video', 'audio', 'embedding']:
                managed.register(config, self.record(kind, kind))
            values = managed.public(config)
            self.assertEqual({v['kind'] for v in values}, {'language', 'image', 'video', 'audio', 'embedding'})
            self.assertNotIn('api_key', json.dumps(values))
            self.assertNotIn('private-test-path', json.dumps(values))

    def test_stopping_one_model_preserves_other_services_and_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(Path(tmp))
            for identity in ['image-service', 'video-service']:
                managed.register(config, self.record(identity))
            with patch.object(lifecycle, 'stop_model', return_value={'state': 'stopped'}) as stop, \
                 patch.object(lifecycle, 'stop_bridges'), patch.object(lifecycle, 'release_resources') as resources:
                manager = JobManager(tmp, config)
                manager.start('stop_service', target='video-service')
                manager.thread.join(3)
                self.assertEqual(manager.snapshot()['state'], 'success')
                self.assertEqual(stop.call_args.args[1]['id'], 'video-service')
                self.assertEqual(stop.call_count, 1)
                resources.assert_not_called()
                self.assertEqual(managed.find(config, 'video-service')['state'], 'stopped')
                self.assertNotIn('state', managed.find(config, 'image-service'))

    def test_core_shutdown_reports_partial_result_and_preserves_control_plane(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.config(Path(tmp))
            managed.register(config, self.record('video-service'))
            with patch.object(lifecycle, 'stop_model', side_effect=Attention('仍有任务')):
                manager = JobManager(tmp, config)
                manager.start('shutdown_all')
                manager.thread.join(3)
                self.assertEqual(manager.snapshot()['state'], 'attention')
                report = json.loads((Path(tmp) / 'logs/shutdown-last.json').read_text(encoding='utf8'))
                self.assertIn('仍有任务', report['remaining'][0])
                self.assertTrue(report['control_plane_preserved'])

    def test_gpu_is_not_stopped_when_any_registered_service_on_it_remains_busy(self):
        config = {'_close_records': [dict(self.record('a'), provider='modelscope-nvidia'),
                                    dict(self.record('b'), provider='modelscope-nvidia')],
                  '_close_blocked_instances': ['b'], '_close_manual': []}
        client = Mock()
        row = {'InstanceId': 'owned-gpu', 'Status': 'Running', 'AcceleratorType': 'GPU'}
        with patch.object(lifecycle, 'modelscope_target', return_value=(client, row, 'owned-gpu')):
            lifecycle.release_resources(config, lambda x: None, threading.Event())
        client.session.put.assert_not_called()
        self.assertTrue(any('仍有未停止' in s for s in config['_close_manual']))

    def test_foreign_or_reused_pid_is_never_terminated(self):
        with tempfile.TemporaryDirectory() as tmp:
            pid = Path(tmp) / 'pid'
            pid.write_text('1234')
            process = Mock()
            process.cmdline.return_value = ['python', str(Path(tmp) / 'unrelated.py')]
            with patch('psutil.Process', return_value=process):
                with self.assertRaisesRegex(Attention, '其他程序'):
                    lifecycle.stop_local(pid, Path(tmp) / 'owned.py')
            process.terminate.assert_not_called()

    def test_common_bridge_script_with_another_deployment_argument_is_not_stopped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid = root / 'pid'
            pid.write_text('1234')
            process = Mock()
            process.cmdline.return_value = ['python', str(root / 'bridge.py'), str(root / 'other.json')]
            with patch('psutil.Process', return_value=process):
                with self.assertRaisesRegex(Attention, '部署参数'):
                    lifecycle.stop_local(pid, root / 'bridge.py', [root / 'expected.json'])
            process.terminate.assert_not_called()

    def test_unconfigured_video_stop_cannot_reuse_the_language_process(self):
        record = dict(self.record('video-service'), provider='modelscope-amd')
        with patch.object(lifecycle, 'modelscope_target') as connect:
            with self.assertRaisesRegex(Attention, '独立停止描述'):
                lifecycle.stop_model({}, record, lambda x: None, threading.Event())
            connect.assert_not_called()

    def test_resource_stop_waits_for_platform_confirmation_and_deduplicates_shared_gpu(self):
        config = {'_close_records': [dict(self.record('a'), provider='modelscope-nvidia'),
                                    dict(self.record('b'), provider='modelscope-nvidia')],
                  '_close_blocked_instances': [], '_close_manual': []}
        client = Mock()
        client.session.put.return_value.json.return_value = {'Success': True}
        row = {'InstanceId': 'owned-gpu', 'Status': 'Running', 'AcceleratorType': 'GPU'}
        client.notebooks.return_value = [dict(row, Status='Stopped')]
        cancel = Mock()
        cancel.is_set.return_value = False
        cancel.wait.return_value = False
        with patch.object(lifecycle, 'modelscope_target', return_value=(client, row, 'owned-gpu')):
            result = lifecycle.release_resources(config, lambda x: None, cancel)
        self.assertEqual(client.session.put.call_count, 1)
        self.assertEqual(result['resources'], [{'instance': 'owned-gpu', 'state': 'stopped'}])
        client.notebooks.return_value = [dict(row, Status='Stopping')]
        config['_close_manual'] = []
        with patch.object(lifecycle, 'modelscope_target', return_value=(client, row, 'owned-gpu')):
            result = lifecycle.release_resources(config, lambda x: None, cancel)
        self.assertEqual(result['resources'], [])
        self.assertTrue(any('仍未确认' in s for s in config['_close_manual']))

    def test_real_owned_local_child_is_stopped_idempotently(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / 'owned.py'
            script.write_text('import time\ntime.sleep(60)\n')
            process = subprocess.Popen([sys.executable, str(script)], creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            (root / 'pid').write_text(str(process.pid))
            try:
                self.assertEqual(lifecycle.stop_local(root / 'pid', script)['state'], 'stopped')
                process.wait(5)
                self.assertEqual(lifecycle.stop_local(root / 'pid', script)['state'], 'already_stopped')
            finally:
                if process.poll() is None:
                    process.terminate()

    def test_remote_stop_script_compiles_without_deleting_model_or_output_files(self):
        source = lifecycle.remote_stop_code('/mnt/workspace/owned-model', 'video', [('server.pid', 'runtime/server')])
        compile(source, 'remote-stop', 'exec')
        self.assertNotIn('unlink(', source)
        self.assertNotIn('rmtree(', source)

    def test_kaggle_shutdown_endpoint_requires_key_and_post(self):
        recipe_path = Path(__file__).resolve().parent.parent / 'recipes/kaggle/service.py'
        original = recipe_path.read_text(encoding='utf8')
        old_key = '__WORKBENCH_KEY__'
        source = language_options.kaggle_service_source(original, old_key, 'controlled-test-key')
        tree = ast.parse(source)
        compile(tree, 'kaggle-worker', 'exec')
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Gateway')
        import hmac
        event = threading.Event()
        namespace = {'BaseHTTPRequestHandler': BaseHTTPRequestHandler, 'hmac': hmac, 'json': json,
                     'KEY': 'controlled-test-key', '_workbench_stop': event}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'gateway-test', 'exec'), namespace)
        server = ThreadingHTTPServer(('127.0.0.1', 0), namespace['Gateway'])
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = requests.Session()
        client.trust_env = False
        base = f'http://127.0.0.1:{server.server_port}/v1/workbench'
        headers = {'Authorization': 'Bearer controlled-test-key'}
        try:
            self.assertEqual(client.post(base + '/shutdown', timeout=5).status_code, 401)
            self.assertFalse(event.is_set())
            self.assertEqual(client.get(base + '/shutdown', headers=headers, timeout=5).status_code, 405)
            self.assertFalse(event.is_set())
            self.assertEqual(client.get(base + '/lifecycle', headers=headers, timeout=5).json()['project'], 'ai-workbench')
            self.assertEqual(client.post(base + '/shutdown', headers=headers, timeout=5).status_code, 202)
            # The handler flushes the acknowledgment before setting the event.
            self.assertTrue(event.wait(timeout=1), 'Accepted shutdown did not signal the worker')
        finally:
            client.close()
            server.shutdown()
            server.server_close()


if __name__ == '__main__':
    unittest.main()
