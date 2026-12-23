"""End-to-end tests for AetherHub v2: unified /v1 gateway, local GPU runtime, SSE, quick chat, and desktop shell."""
import asyncio
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from app import create_app
from compute import local as local_compute
import desktop
from gateway import Attention
from jobs import JobManager


def _free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class AetherHubV2GatewayAndLocalTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.port = _free_port()
        self.origin = f'http://127.0.0.1:{self.port}'
        self.config = {
            'host': '127.0.0.1',
            'port': self.port,
            'local_runtime': {
                'ollama_url': 'http://127.0.0.1:1',
                'llama_url': '',
                'llama_server_path': '',
                'engine': 'auto',
            },
        }
        self.manager = JobManager(self.root, self.config)
        self.probe_patch = patch('providers.probe', return_value={})
        self.probe_patch.start()
        self.addCleanup(self.probe_patch.stop)
        self.gpu_patch = patch('compute.local.detect_gpus', return_value=[
            {'index': 0, 'uuid': 'local-gpu-0', 'name': 'RTX 4090 Fixture', 'vendor': 'NVIDIA', 'total_mib': 24576, 'free_mib': 23000}
        ])
        self.gpu_patch.start()
        self.addCleanup(self.gpu_patch.stop)

        self.client = TestClient(
            TestServer(create_app(self.config, self.manager), host='127.0.0.1', port=self.port)
        )
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

        state = await (await self.client.get('/api/state')).json()
        self.csrf = state['csrf']
        self.headers = {'Origin': self.origin, 'X-Workbench-Token': self.csrf}

    async def test_master_gateway_key_routes_multiple_models_and_rotates(self):
        seen = []

        async def mock_upstream(request):
            tag = request.match_info['tag']
            body = await request.json()
            seen.append((tag, body['model'], bool(body.get('stream'))))
            if body.get('stream'):
                resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
                await resp.prepare(request)
                await resp.write(f'data: {{"model":"{body["model"]}","choices":[{{"delta":{{"content":"hello-{tag}"}}}}]}}\n\n'.encode())
                await resp.write(b'data: [DONE]\n\n')
                await resp.write_eof()
                return resp
            return web.json_response({'model': body['model'], 'choices': [{'message': {'content': f'reply-{tag}'}}]})

        up = web.Application()
        up.router.add_post('/{tag}/chat/completions', mock_upstream)
        server = TestServer(up)
        await server.start_server()
        self.addAsyncCleanup(server.close)

        rel = self.manager.release
        rel.data['services']['wb-alpha'] = {
            'id': 'wb-alpha', 'kind': 'language', 'title': 'Model Alpha', 'machine': 'local-gpu',
            'status': 'ready', 'key': 'sk-single-alpha', 'client_model_id': 'alpha-7b-11111111',
            'model': 'internal-alpha', 'api_key': '', 'base_url': str(server.make_url('/alpha')),
        }
        rel.data['services']['wb-beta'] = {
            'id': 'wb-beta', 'kind': 'language', 'title': 'Model Beta', 'machine': 'kaggle',
            'status': 'ready', 'key': 'sk-single-beta', 'client_model_id': 'beta-14b-22222222',
            'model': 'internal-beta', 'api_key': '', 'base_url': str(server.make_url('/beta')),
        }
        rel.save()

        # State never leaks gateway key or scoped keys
        raw_state = await (await self.client.get('/api/state')).text()
        self.assertNotIn(rel.data['gateway_key'], raw_state)
        self.assertNotIn('sk-single-alpha', raw_state)

        # Fetch Master Gateway Key
        gw_resp = await self.client.post('/api/gateway/key', json={}, headers=self.headers)
        self.assertEqual(gw_resp.status, 200)
        gw = await gw_resp.json()
        master_headers = {'Authorization': 'Bearer ' + gw['api_key']}

        # Master key lists BOTH ready models
        models_resp = await self.client.get('/v1/models', headers=master_headers)
        self.assertEqual(models_resp.status, 200)
        ids = {m['id'] for m in (await models_resp.json())['data']}
        self.assertEqual(ids, {'alpha-7b-11111111', 'beta-14b-22222222'})

        # Master key routes non-streaming & streaming requests to each respective upstream
        r1 = await self.client.post('/v1/chat/completions', json={'model': 'alpha-7b-11111111', 'messages': [{'role': 'user', 'content': 'hi'}]}, headers=master_headers)
        self.assertEqual(r1.status, 200)
        d1 = await r1.json()
        self.assertEqual(d1['model'], 'alpha-7b-11111111')
        self.assertEqual(d1['choices'][0]['message']['content'], 'reply-alpha')

        r2 = await self.client.post('/v1/chat/completions', json={'model': 'beta-14b-22222222', 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}]}, headers=master_headers)
        self.assertEqual(r2.status, 200)
        t2 = await r2.text()
        self.assertIn('beta-14b-22222222', t2)
        self.assertIn('hello-beta', t2)

        # Quick Test Chat proxy streams SSE + metrics event
        chat_resp = await self.client.post(
            '/api/services/chat',
            json={'service_id': 'wb-alpha', 'messages': [{'role': 'user', 'content': 'ping'}]},
            headers=self.headers,
        )
        self.assertEqual(chat_resp.status, 200)
        chat_body = await chat_resp.text()
        self.assertIn('hello-alpha', chat_body)
        self.assertIn('event: metrics', chat_body)
        self.assertIn('ttft_ms', chat_body)

        # Rotate Master Key -> old key returns 401, new key works
        rot = await (await self.client.post('/api/gateway/rotate', json={}, headers=self.headers)).json()
        self.assertNotEqual(rot['api_key'], gw['api_key'])
        self.assertEqual((await self.client.get('/v1/models', headers=master_headers)).status, 401)
        self.assertEqual((await self.client.get('/v1/models', headers={'Authorization': 'Bearer ' + rot['api_key']})).status, 200)

    async def test_local_ollama_deployment_verify_and_stop(self):
        unloaded = []

        async def mock_ollama(request):
            if request.path == '/api/tags':
                return web.json_response({'models': [{'name': 'qwen2.5:7b', 'size': 4_700_000_000, 'details': {'quantization_level': 'Q4_K_M'}}]})
            if request.path == '/api/ps':
                return web.json_response({'models': [{'name': 'qwen2.5:7b', 'context_length': 8192}]})
            if request.path == '/api/generate':
                body = await request.json()
                if body.get('keep_alive') == 0:
                    unloaded.append(body.get('model'))
                return web.json_response({'done': True})
            if request.path == '/v1/chat/completions':
                return web.json_response({'model': 'qwen2.5:7b', 'choices': [{'message': {'content': '323'}}]})
            raise web.HTTPNotFound()

        ollama = web.Application()
        ollama.router.add_route('*', '/{tail:.*}', mock_ollama)
        server = TestServer(ollama)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        ollama_url = str(server.make_url('')).rstrip('/')

        # Configure local Ollama URL via API
        save_resp = await self.client.post(
            '/api/compute/local',
            json={'ollama_url': ollama_url, 'llama_url': '', 'llama_server_path': '', 'engine': 'ollama'},
            headers=self.headers,
        )
        self.assertEqual(save_resp.status, 200)
        local_data = (await save_resp.json())['local']
        self.assertTrue(local_data['ollama']['running'])
        self.assertEqual(local_data['ollama']['models'][0]['name'], 'qwen2.5:7b')

        # Deploy local Ollama tag through unified /api/deployments
        dep_resp = await self.client.post(
            '/api/deployments',
            json={'rows': [{'model': 'ollama:qwen2.5:7b', 'machine': 'local-gpu', 'context': 8192}]},
            headers=self.headers,
        )
        self.assertEqual(dep_resp.status, 200)
        await asyncio.to_thread(self.manager.thread.join, 8)

        snap = self.manager.release.snapshot()
        self.assertEqual(snap['services'][0]['status'], 'ready')
        self.assertEqual(snap['services'][0]['machine'], 'local-gpu')
        svc_id = snap['services'][0]['id']

        # Stop local Ollama service -> unloads VRAM cleanly
        stop_resp = await self.client.post('/api/services/stop', json={'id': svc_id}, headers=self.headers)
        self.assertEqual(stop_resp.status, 200)
        await asyncio.to_thread(self.manager.thread.join, 5)
        self.assertEqual(unloaded, ['qwen2.5:7b'])
        self.assertEqual(self.manager.release.data['services'][svc_id]['status'], 'stopped')

    async def test_pause_toggle_stop_missing_row_and_sse_ready(self):
        # Toggle cloud status probe pause live
        r = await self.client.post('/api/compute/pause', json={'paused': True}, headers=self.headers)
        self.assertEqual(r.status, 200)
        self.assertTrue((await r.json())['paused'])
        cs = await (await self.client.get('/api/compute/status')).json()
        self.assertTrue(cs['paused'])
        self.assertIn('local-gpu', cs['platforms'])

        # Missing batch row on cloud stop returns clean 409 Attention (not 500 StopIteration)
        self.manager.release.data['services']['wb-orphan'] = {
            'id': 'wb-orphan', 'kind': 'language', 'title': 'Orphan', 'machine': 'kaggle', 'status': 'ready',
        }
        stop_orphan = await self.client.post('/api/services/stop', json={'id': 'wb-orphan'}, headers=self.headers)
        self.assertEqual(stop_orphan.status, 409)

        # SSE /api/events emits ready event cleanly
        async with self.client.get('/api/events') as sse:
            self.assertEqual(sse.status, 200)
            first_line = await asyncio.wait_for(sse.content.readline(), timeout=3)
            self.assertIn(b'event: ready', first_line)

        # Reject non-loopback local Ollama URL
        bad_local = await self.client.post(
            '/api/compute/local',
            json={'ollama_url': 'http://evil.example.com:11434'},
            headers=self.headers,
        )
        self.assertEqual(bad_local.status, 409)

    async def test_custom_context_and_dynamic_ports_work_for_any_valid_length(self):
        import model_catalog

        # Published ports remain untouched for existing presets
        p8k = model_catalog.deployment({'provider': 'modelscope-nvidia', 'model': 'qwen4-heresy-q4', 'context': 8192})
        self.assertEqual((p8k['remote_port'], p8k['local_port']), (18201, 18301))

        # Arbitrary custom contexts allocate deterministic collision-free ports
        p24k_a = model_catalog.deployment({'provider': 'modelscope-nvidia', 'model': 'qwen4-heresy-q4', 'context': 24576})
        p24k_b = model_catalog.deployment({'provider': 'modelscope-nvidia', 'model': 'qwen4-heresy-q4', 'context': 24576})
        p64k = model_catalog.deployment({'provider': 'modelscope-amd', 'model': 'qwen4-heresy-q4', 'context': 65536})
        self.assertEqual(p24k_a, p24k_b)
        self.assertEqual(p24k_a['relative'], 'ai-workbench-qwen4-heresy-q4-24576')
        self.assertNotEqual(p24k_a['local_port'], p64k['local_port'])
        self.assertGreaterEqual(p24k_a['remote_port'], 22000)

        # Release spec accepts custom context up to 1M (1048576) & rejects out-of-range
        row = self.manager.release.spec({'model': 'qwen4-heresy-q4', 'machine': 'kaggle', 'context': 24576})
        self.assertEqual(row['context'], 24576)
        row_1m = self.manager.release.spec({'model': 'muse-glimmer-15-heretic-q6', 'machine': 'colab-a100', 'context': 1048576})
        self.assertEqual(row_1m['context'], 1048576)
        with self.assertRaises(Attention):
            self.manager.release.spec({'model': 'qwen4-heresy-q4', 'machine': 'kaggle', 'context': 512})
        with self.assertRaises(Attention):
            self.manager.release.spec({'model': 'qwen4-heresy-q4', 'machine': 'kaggle', 'context': 2000000})

    async def test_legacy_history_without_resources_is_normalized(self):
        legacy_id = '9' * 32
        (self.root / 'logs/jobs' / f'{legacy_id}.json').write_text(
            json.dumps({'id': legacy_id, 'action': 'recover_all', 'state': 'success', 'started_at': '2026-11-17T10:00:00+00:00'}),
            encoding='utf8',
        )
        res = await (await self.client.get('/api/history')).json()
        entry = next(j for j in res['jobs'] if j['id'] == legacy_id)
        self.assertEqual(entry['resources'], [])
        self.assertEqual(entry['stages'], [])
        self.assertEqual(entry['logs'], [])


class DesktopShellUnitTests(unittest.TestCase):
    def test_tray_icon_ico_and_bridge_url_validation(self):
        icon = desktop._make_tray_icon(64)
        self.assertEqual(icon.size, (64, 64))
        with tempfile.TemporaryDirectory() as tmp:
            ico = desktop.ensure_app_icon(Path(tmp))
            self.assertTrue(ico.is_file())
            self.assertGreater(ico.stat().st_size, 1000)
        quit_called = []
        bridge = desktop.DesktopBridge('http://127.0.0.1:18090', lambda: quit_called.append(True))
        self.assertTrue(bridge.is_desktop())
        self.assertFalse(bridge.open_external('javascript:alert(1)'))
        self.assertFalse(bridge.open_external('file:///C:/Windows/win.ini'))
        with patch('webbrowser.open') as opened:
            self.assertTrue(bridge.open_external('https://huggingface.co/'))
            opened.assert_called_once_with('https://huggingface.co/')
        bridge.quit_app()
        self.assertEqual(quit_called, [True])

    def test_backend_server_starts_serves_state_and_stops_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            port = _free_port()
            cfg = {'host': '127.0.0.1', 'port': port, 'workbench_root': tmp}
            with patch('providers.probe', return_value={}), patch('compute.local.detect_gpus', return_value=[]):
                srv = desktop.BackendServer(cfg)
                srv.start()
                try:
                    self.assertTrue(desktop._is_existing_aetherhub(cfg))
                finally:
                    srv.stop()

    def test_single_instance_mutex_and_show_event_ipc(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mutex_name, event_name = desktop._instance_ipc_names(root)
            self.assertTrue(mutex_name.startswith('Local\\AetherHubDesktop_'))
            self.assertTrue(event_name.startswith('Local\\AetherHubShow_'))
            if os.name != 'nt':
                return
            k32 = desktop._win32_kernel32()
            WAIT_OBJECT_0 = 0
            WAIT_TIMEOUT = 0x102
            mutex_handle, primary = desktop._acquire_single_instance_mutex(root)
            self.assertTrue(primary)
            self.assertIsNotNone(mutex_handle)
            show_event = None
            try:
                second_handle, second_primary = desktop._acquire_single_instance_mutex(root)
                self.assertFalse(second_primary)
                self.assertIsNone(second_handle)

                show_event = desktop._create_show_event(root)
                self.assertIsNotNone(show_event)
                self.assertEqual(k32.WaitForSingleObject(show_event, 0), WAIT_TIMEOUT)

                self.assertTrue(desktop._signal_existing_show(root))
                self.assertEqual(k32.WaitForSingleObject(show_event, 1000), WAIT_OBJECT_0)
                # Auto-reset event returns to non-signaled immediately after wakeup
                self.assertEqual(k32.WaitForSingleObject(show_event, 0), WAIT_TIMEOUT)

                self.assertTrue(desktop._focus_existing_window(root))
                self.assertEqual(k32.WaitForSingleObject(show_event, 1000), WAIT_OBJECT_0)
            finally:
                if show_event:
                    k32.CloseHandle(show_event)
                if mutex_handle:
                    k32.CloseHandle(mutex_handle)

            reacquired, is_primary_again = desktop._acquire_single_instance_mutex(root)
            try:
                self.assertTrue(is_primary_again)
                self.assertIsNotNone(reacquired)
            finally:
                if reacquired:
                    k32.CloseHandle(reacquired)

    def test_cross_desktop_detection_and_instance_meta(self):
        self.assertTrue(desktop._is_different_desktop('exebox-ABC', 'Default'))
        self.assertFalse(desktop._is_different_desktop('Default', 'default'))
        self.assertFalse(desktop._is_different_desktop('', 'Default'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            desktop._write_instance_meta(root)
            meta = desktop._read_instance_meta(root)
            self.assertEqual(meta['pid'], __import__('os').getpid())
            desktop._clear_instance_meta(root)
            self.assertEqual(desktop._read_instance_meta(root), {})


if __name__ == '__main__':
    unittest.main()
