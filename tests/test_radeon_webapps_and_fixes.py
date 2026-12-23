"""Regression tests covering Radeon env probing, Space import, generic WebApp bridge, and decoupled auth."""
import asyncio
import base64
import json
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from app import create_app
from compute import radeon as compute_radeon
from compute import radeon_apps
from compute import radeon_env
from compute import radeon_webapp_bridge as bridge_mod
import compute_status
from gateway import Attention
import hf_hub
from jobs import JobManager
import managed_services
import providers


def _free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class _FakeResp:
    def __init__(self, status_code=200, json_data=None, text='', content=b'', url=''):
        self.status_code = status_code
        self._json = json_data
        self.text = text or (json.dumps(json_data) if json_data is not None else '')
        self.content = content if content else self.text.encode('utf8')
        self.url = url

    def json(self):
        if self._json is None:
            return json.loads(self.text)
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests
            raise requests.HTTPError(f'HTTP {self.status_code}')


class RadeonEnvTests(unittest.TestCase):
    def test_cgroup_v2_and_v1_memory_limit_overrides_host_ram(self):
        gib = 1024 ** 3
        env = radeon_env.assess_environment({
            'gpu_arch': 'gfx1100',
            'vram_bytes': 48 * gib,
            'host_ram_bytes': 503 * gib,
            'cgroup_v2_max': str(55 * gib),
            'workspace_free_bytes': 20 * gib,
            'vartmp_free_bytes': 1500 * gib,
        })
        self.assertTrue(env['is_gfx1100'])
        self.assertTrue(env['cgroup_limited'])
        self.assertEqual(env['effective_ram_gib'], 55.0)
        self.assertEqual(env['host_ram_gib'], 503.0)
        self.assertTrue(env['stream_loading_recommended'])
        self.assertEqual(env['recommended_quant'], 'int8_convrot')
        self.assertFalse(env['fp8_scaled_mm_supported'])
        self.assertEqual(radeon_env.choose_weight_storage_dir(env, 'Lakonik/pi-H3'), '/var/tmp/aetherhub-models/lakonik-pi-h3')

        # cgroup v1 sentinel (>= 1 EiB) falls back to host RAM
        unlimited = radeon_env.parse_cgroup_memory_limit_bytes('max', str((1 << 63) - 4096), 128 * gib)
        self.assertEqual(unlimited, 128 * gib)

        # Workspace chosen if /var/tmp has less free space
        ws_env = radeon_env.assess_environment({
            'gpu_arch': 'gfx942',
            'host_ram_bytes': 256 * gib,
            'cgroup_v2_max': 'max',
            'workspace_free_bytes': 200 * gib,
            'vartmp_free_bytes': 10 * gib,
        })
        self.assertFalse(ws_env['cgroup_limited'])
        self.assertFalse(ws_env['stream_loading_recommended'])
        self.assertEqual(radeon_env.choose_weight_storage_dir(ws_env, 'demo'), '/workspace/aetherhub-models/demo')

    def test_download_sources_and_space_tar_fallback_on_clone_failure(self):
        sources = radeon_env.build_download_sources(
            'Lakonik/pi-H3', 'model/weights.safetensors', modelscope_repo='Lakonik/pi-H3-ms'
        )
        self.assertEqual([s[0] for s in sources], ['modelscope', 'hf-mirror', 'huggingface'])

        gateway = MagicMock()
        gateway.remote = '/workspace/radeon-space-demo'
        gateway.run.side_effect = [
            {'staged': False, 'errors': ['hf-mirror: rc=128']},
            {'staged': True, 'method': 'local_tar_upload'},
        ]

        class FakeHttp:
            def get(self, url, **kwargs):
                if '/api/spaces/owner/demo' in url:
                    return _FakeResp(200, {'siblings': [{'rfilename': 'app.py', 'size': 32}]})
                if '/resolve/main/app.py' in url:
                    return _FakeResp(200, content=b'print("hello")\n')
                return _FakeResp(404)

            def close(self):
                pass

        logs = []
        res = radeon_env.stage_space_repo(
            gateway, 'owner/demo', 'space', logs.append, http_client=FakeHttp()
        )
        self.assertTrue(res['staged'])
        self.assertEqual(res['method'], 'local_tar_upload')
        self.assertEqual(res['files'], 1)
        gateway.put.assert_called_once()
        self.assertEqual(gateway.put.call_args[0][0], 'space-bundle.tar.gz')
        self.assertTrue(gateway.put.call_args[1].get('binary'))


class RadeonAuthAndStatusTests(unittest.TestCase):
    def test_radeon_status_works_without_image_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dpapi = root / 'private/radeon-login.dpapi.json'
            dpapi.parent.mkdir(parents=True, exist_ok=True)
            dpapi.write_text('{}', encoding='utf8')

            fake_store = MagicMock()
            fake_store.path = dpapi
            fake_store.load.return_value = [{'name': 'sid', 'value': 'v', 'domain': 'developer.amd.com.cn', 'path': '/'}]

            fake_client = MagicMock()
            fake_client.__enter__.return_value = fake_client
            fake_client.headers = {}
            fake_client.cookies = MagicMock()
            fake_client.get.return_value = _FakeResp(200, {'status': 'running', 'ready': True, 'instance_id': 'inst-1'})

            # Note: config intentionally omits image_root!
            with patch('providers.secret_store', return_value=fake_store), \
                 patch.object(compute_status, 'session', return_value=fake_client):
                snap = compute_status.radeon({'workbench_root': str(root)})
            self.assertEqual(snap['login'], 'ready')
            self.assertEqual(snap['runtime'], 'running')

    def test_radeon_notebook_invalidates_stale_instance_id_and_supports_custom_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            auth_path = root / 'private/radeon/connection.json'
            auth_path.parent.mkdir(parents=True, exist_ok=True)
            auth_path.write_text(json.dumps({
                'origin': 'https://jupyter.anruicloud.com',
                'base': '/jupyter/old-inst/',
                'instance_id': 'old-inst',
                'cookies': [{'name': '_xsrf', 'value': 'tok'}],
            }), encoding='utf8')

            fake_store = MagicMock()
            fake_store.load.return_value = [{'name': 'sid', 'value': 'v', 'domain': 'developer.amd.com.cn', 'path': '/'}]

            class FakeCookie:
                def __init__(self, name, value, domain):
                    self.name, self.value, self.domain = name, value, domain
                    self.path, self.secure, self.expires = '/', True, None

            class FakeJar(list):
                def set(self, name, value, domain='', path='/'):
                    self.append(FakeCookie(name, value, domain))

            class FakeSession:
                def __init__(self):
                    self.headers = {}
                    self.cookies = FakeJar([FakeCookie('_xsrf', 'fresh', 'jupyter.anruicloud.com')])

                def get(self, url, **kwargs):
                    if url.endswith('/api/notebook/status'):
                        return _FakeResp(200, {'status': 'running', 'ready': True, 'instance_id': 'new-inst'})
                    if url.endswith('/api/notebook/open'):
                        html = '<script id="jupyter-config-data">{"baseUrl": "/jupyter/new-inst/"}</script>'
                        return _FakeResp(200, text=html, url='https://jupyter.anruicloud.com/jupyter/new-inst/lab')
                    raise AssertionError('Unexpected GET ' + url)

            emitted = []
            cfg = {'radeon_auth': str(auth_path), 'workbench_root': str(root)}
            with patch.object(compute_radeon.Notebook, 'request', return_value={}):
                gw = compute_radeon.radeon_notebook(
                    cfg,
                    emitted.append,
                    remote_name='radeon-pih3',
                    secret_store_fn=lambda c, p: fake_store,
                    session_fn=FakeSession,
                )
            self.assertEqual(gw.remote, '/workspace/radeon-pih3')
            self.assertEqual(gw.relative, 'radeon-pih3')
            saved = json.loads(auth_path.read_text(encoding='utf8'))
            self.assertEqual(saved['instance_id'], 'new-inst')
            self.assertIn('new-inst', saved['base'])
            self.assertTrue(any('已切换' in msg for msg in emitted))


class _MockRelay:
    def __init__(self, remote_port=18190):
        self.remote_port = remote_port
        self.ws = MagicMock(closed=False)
        self.sent = []
        self.released = []
        self.fail_next = False

    async def open(self, kind, **fields):
        q = asyncio.Queue()
        ident = 'req-1'
        if self.fail_next:
            self.fail_next = False
            await q.put({'event': 'error'})
            return ident, q
        if kind == 'http':
            await q.put({
                'event': 'headers',
                'status': 200,
                'headers': [['Content-Type', 'application/json'], ['X-Test', 'ok']],
            })
            payload = json.dumps({'path': fields['path'], 'method': fields['method']}).encode('utf8')
            await q.put({'event': 'data', 'data': base64.b64encode(payload).decode()})
            await q.put({'event': 'end'})
        elif kind == 'ws_open':
            await q.put({'event': 'ws_ready'})
            await q.put({'event': 'ws_text', 'data': 'hello-from-remote'})
            await q.put({'event': 'ws_binary', 'data': base64.b64encode(b'\x01\x02\x03').decode()})
            await q.put({'event': 'ws_end'})
        return ident, q

    async def send(self, packet):
        self.sent.append(packet)

    async def release(self, identity, kind):
        self.released.append((identity, kind))

    async def close(self):
        pass


class RadeonWebAppBridgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_bridge_health_http_ws_host_guard_and_pidfile(self):
        port = _free_port()
        relay = _MockRelay(remote_port=18190)
        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / 'bridge.pid'
            bridge_mod._write_pid_file(pid_file)
            self.assertEqual(pid_file.read_text(encoding='utf8').strip(), str(os.getpid()))
            bridge_mod._clear_pid_file(pid_file)
            self.assertFalse(pid_file.exists())

            app = bridge_mod.create_bridge_app(
                Path(tmp) / 'auth.json',
                Path(tmp) / 'config.json',
                '/workspace/radeon-pih3/terminal-relay.py',
                18190,
                port,
                relay_factory=lambda: relay,
            )
            client = TestClient(TestServer(app, host='127.0.0.1', port=port))
            await client.start_server()
            self.addAsyncCleanup(client.close)

            # /_bridge_health reports pid & connected
            r = await client.get('/_bridge_health')
            self.assertEqual(r.status, 200)
            health = await r.json()
            self.assertEqual(health['status'], 'ok')
            self.assertEqual(health['pid'], os.getpid())
            self.assertTrue(health['connected'])

            # Host header guard rejects foreign Host
            bad = await client.get('/_bridge_health', headers={'Host': 'evil.example.com'})
            self.assertEqual(bad.status, 403)

            # HTTP proxy round-trip
            r_http = await client.post('/demo/api?x=1', data=b'abc')
            self.assertEqual(r_http.status, 200)
            self.assertEqual(r_http.headers.get('X-Test'), 'ok')
            body = await r_http.json()
            self.assertEqual(body, {'path': '/demo/api?x=1', 'method': 'POST'})

            # Error event returns 502
            relay.fail_next = True
            r_err = await client.get('/fail')
            self.assertEqual(r_err.status, 502)

            # WebSocket text & binary relay
            async with client.ws_connect('/ws/demo') as ws:
                m1 = await ws.receive()
                self.assertEqual(m1.data, 'hello-from-remote')
                m2 = await ws.receive()
                self.assertEqual(m2.data, b'\x01\x02\x03')


class HfSpaceAndWebAppEndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.port = _free_port()
        self.origin = f'http://127.0.0.1:{self.port}'
        self.config = {
            'host': '127.0.0.1',
            'port': self.port,
            'workbench_root': str(self.root),
            'radeon_auth': str(self.root / 'private/radeon/connection.json'),
            'local_runtime': {'ollama_url': 'http://127.0.0.1:1', 'llama_url': '', 'llama_server_path': '', 'engine': 'auto'},
        }
        self.manager = JobManager(self.root, self.config)
        self.probe_patch = patch('providers.probe', return_value={})
        self.probe_patch.start()
        self.addCleanup(self.probe_patch.stop)
        self.gpu_patch = patch('compute.local.detect_gpus', return_value=[])
        self.gpu_patch.start()
        self.addCleanup(self.gpu_patch.stop)

        self.client = TestClient(TestServer(create_app(self.config, self.manager), host='127.0.0.1', port=self.port))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

        state = await (await self.client.get('/api/state')).json()
        self.csrf = state['csrf']
        self.headers = {'Origin': self.origin, 'X-Workbench-Token': self.csrf}

    async def test_parse_and_inspect_hf_space_with_mirror_failover(self):
        self.assertTrue(hf_hub.is_hf_space_input('https://huggingface.co/spaces/Lakonik/pi-H3'))
        self.assertTrue(hf_hub.is_hf_space_input('space:Lakonik/pi-H3'))
        self.assertFalse(hf_hub.is_hf_space_input('Qwen/Qwen2.5-7B-Instruct-GGUF'))
        self.assertEqual(
            hf_hub.parse_hf_space_input('https://hf-mirror.com/spaces/Lakonik/pi-H3')['space_id'],
            'Lakonik/pi-H3',
        )

        class FakeClient:
            def __init__(self):
                self.calls = []

            def get(self, url, **kwargs):
                self.calls.append(url)
                if 'huggingface.co' in url:
                    return _FakeResp(503)
                return _FakeResp(200, {
                    'id': 'Lakonik/pi-H3',
                    'sdk': 'gradio',
                    'sha': 'a' * 40,
                    'cardData': {'title': 'pi-H3', 'license': 'apache-2.0'},
                })

        fake = FakeClient()
        info = hf_hub.inspect_hf_space('https://huggingface.co/spaces/Lakonik/pi-H3', http_client=fake)
        self.assertEqual(info['kind'], 'space')
        self.assertEqual(info['space_id'], 'Lakonik/pi-H3')
        self.assertEqual(info['preset_id'], 'radeon-pih3')
        self.assertEqual(info['metadata_source'], 'hf-mirror.com')
        self.assertEqual(len(fake.calls), 2)

        # /api/hf/inspect routes Space URLs automatically
        with patch('hf_hub.inspect_hf_space', return_value=info) as spy:
            resp = await self.client.post(
                '/api/hf/inspect',
                json={'repo': 'https://huggingface.co/spaces/Lakonik/pi-H3'},
                headers=self.headers,
            )
            self.assertEqual(resp.status, 200)
            data = await resp.json()
            self.assertEqual(data['kind'], 'space')
            self.assertEqual(data['preset_id'], 'radeon-pih3')
            spy.assert_called_once()

    async def test_webapp_adopt_api_state_probe_and_scoped_stop(self):
        # Start a fake local bridge server mimicking 127.0.0.1:18190
        fake_app = web.Application()
        fake_app.router.add_get('/_bridge_health', lambda req: web.json_response({'status': 'ok', 'local_port': 18190, 'remote_port': 18190, 'pid': 99999}))
        fake_app.router.add_get('/health', lambda req: web.json_response({'status': 'ok', 'model': 'Lakonik/pi-H3'}))
        fake_srv = TestServer(fake_app)
        await fake_srv.start_server()
        self.addAsyncCleanup(fake_srv.close)
        fake_base = str(fake_srv.make_url('')).rstrip('/')

        patched_preset = dict(radeon_apps.PRESETS['radeon-pih3'], bridge_base=fake_base, ui_url=fake_base + '/demo/')
        with patch.dict(radeon_apps.PRESETS, {'radeon-pih3': patched_preset}):
            adopt_resp = await self.client.post('/api/webapps/adopt', json={'model': 'radeon-pih3'}, headers=self.headers)
            self.assertEqual(adopt_resp.status, 200)
            adopted = await adopt_resp.json()
            svc_id = adopted['id']
            self.assertEqual(adopted['bridge_pid'], 99999)

            # /api/state exposes the adopted webapp and catalog.webapps
            state = await (await self.client.get('/api/state')).json()
            self.assertTrue(any(w['id'] == 'radeon-pih3' for w in state['catalog']['webapps']))
            svc = next(s for s in state['release']['services'] if s['id'] == svc_id)
            self.assertEqual(svc['kind'], 'webapp')
            self.assertEqual(svc['space_id'], 'Lakonik/pi-H3')
            self.assertEqual(len(svc['entry_links']), 3)

            # Managed services registry also recorded it
            managed = managed_services.records(self.config)
            self.assertTrue(any(r['id'] == 'webapp:radeon:radeon-pih3' and r['kind'] == 'webapp' for r in managed))

            # providers.probe detects the webapp live
            self.probe_patch.stop()
            try:
                probed = await asyncio.to_thread(providers.probe, self.config)
                self.assertIn(svc_id, probed)
                self.assertTrue(probed[svc_id]['ready'])
            finally:
                self.probe_patch.start()

            # Stopping the adopted webapp succeeds cleanly even without a batch row
            with patch('compute.radeon_apps.stop_radeon_webapp', return_value={'state': 'stopped'}) as stop_mock:
                stop_resp = await self.client.post('/api/services/stop', json={'id': svc_id}, headers=self.headers)
                self.assertEqual(stop_resp.status, 200)
                await asyncio.to_thread(self.manager.thread.join, 5)
                stop_mock.assert_called_once()
            self.assertEqual(self.manager.release.data['services'][svc_id]['status'], 'stopped')

    async def test_dynamic_space_spec_and_port_allocation(self):
        row = self.manager.release.spec({'model': 'space:acme/demo-app', 'machine': 'radeon'})
        self.assertEqual(row['kind'], 'webapp')
        self.assertEqual(row['space_id'], 'acme/demo-app')
        spec_a = radeon_apps.webapp_spec('space:acme/demo-app')
        spec_b = radeon_apps.webapp_spec('space:acme/demo-app')
        self.assertEqual(spec_a['local_port'], spec_b['local_port'])
        self.assertGreaterEqual(spec_a['local_port'], 18600)
        with self.assertRaises(Attention):
            self.manager.release.spec({'model': 'space:acme/demo-app', 'machine': 'kaggle'})

    async def test_inspect_hf_url_handles_image_model_with_official_space_and_diffusers(self):
        gib = 1024 ** 3
        ming_payload = {
            'id': 'inclusionAI/Ming-Image-0.2-Design',
            'sha': 'b' * 40,
            'pipeline_tag': 'text-to-image',
            'library_name': 'custom',
            'tags': ['custom', 'diffusers', 'safetensors', 'text-to-image'],
            'cardData': {'license': 'mit'},
            'spaces': ['RioShiina/ImageGen', 'inclusionAI/ming-image-0-2-design', 'hugging-apps/ming-image-0-2-design'],
            'siblings': [
                {'rfilename': 'mllm/model-00001.safetensors', 'lfs': {'size': 30 * gib}},
                {'rfilename': 'dit/model.safetensors', 'lfs': {'size': 19 * gib}},
            ],
        }

        class FakeClient:
            def __init__(self, data):
                self._data = data

            def get(self, url, **kwargs):
                return _FakeResp(200, self._data)

        ming = hf_hub.inspect_hf_url(
            'https://huggingface.co/inclusionAI/Ming-Image-0.2-Design',
            http_client=FakeClient(ming_payload),
        )
        self.assertEqual(ming['kind'], 'image_model')
        self.assertEqual(ming['download_gib'], 49.0)
        self.assertEqual(ming['recommended_space'], 'inclusionAI/ming-image-0-2-design')
        self.assertTrue(ming['linked_spaces'][0]['official'])
        self.assertEqual(ming['recommended_model'], 'space:inclusionAI/ming-image-0-2-design')
        self.assertEqual(ming['recommended_provider'], 'radeon')

        # Pure Diffusers image repo without linked Space maps to hf-image:<repo>
        diffusers_payload = {
            'id': 'stabilityai/sdxl-turbo',
            'sha': 'c' * 40,
            'pipeline_tag': 'text-to-image',
            'library_name': 'diffusers',
            'tags': ['diffusers', 'text-to-image'],
            'spaces': [],
            'siblings': [
                {'rfilename': 'model_index.json', 'size': 512},
                {'rfilename': 'unet/diffusion_pytorch_model.safetensors', 'lfs': {'size': 6 * gib}},
            ],
        }
        sdxl = hf_hub.inspect_hf_url('stabilityai/sdxl-turbo', http_client=FakeClient(diffusers_payload))
        self.assertEqual(sdxl['kind'], 'image_model')
        self.assertEqual(sdxl['deploy_mode'], 'diffusers')
        self.assertEqual(sdxl['recommended_model'], 'hf-image:stabilityai/sdxl-turbo')

        # Release.spec & radeon_apps support hf-image:<repo> + ZeroGPU shim in Space runner
        row = self.manager.release.spec({'model': 'hf-image:stabilityai/sdxl-turbo', 'machine': 'radeon'})
        self.assertEqual(row['kind'], 'webapp')
        self.assertEqual(row['space_id'], 'stabilityai/sdxl-turbo')
        runner = radeon_apps._generic_space_runner_code(radeon_apps.webapp_spec('space:inclusionAI/ming-image-0-2-design'), '/var/tmp/aetherhub-models/ming')
        self.assertIn("shims / 'spaces.py'", runner)
        self.assertIn('def GPU(', runner)

        # /api/hf/inspect returns the image_model response cleanly (no 409 rejection)
        with patch('hf_hub.inspect_hf_url', return_value=ming):
            resp = await self.client.post(
                '/api/hf/inspect',
                json={'repo': 'https://huggingface.co/inclusionAI/Ming-Image-0.2-Design'},
                headers=self.headers,
            )
            self.assertEqual(resp.status, 200)
            body = await resp.json()
            self.assertEqual(body['kind'], 'image_model')
            self.assertEqual(body['recommended_space'], 'inclusionAI/ming-image-0-2-design')

    async def test_radeon_custom_gguf_catalog_ports_and_prepare_flow(self):
        import threading
        import model_catalog

        added = hf_hub.add_custom_model(self.config, {
            'repository': 'nokeepai/Inkling-2-Mini-Unbound-GGUF',
            'revision': 'a' * 40,
            'filename': 'Inkling-2-Mini-Unbound-v3-Q8_0.gguf',
            'bytes': int(25.91 * (1024 ** 3)),
            'sha256': 'b' * 64,
            'params': 26,
            'min_vram_gib': 33,
        })
        sel = {'provider': 'radeon', 'model': added['id'], 'context': 32768}
        validated = model_catalog.validate(sel, config=self.config, for_deployment=True)
        self.assertEqual(validated, sel)

        rad_spec = model_catalog.deployment(sel, config=self.config)
        ms_spec = model_catalog.deployment({'provider': 'modelscope-amd', 'model': added['id'], 'context': 32768}, config=self.config)
        self.assertEqual(rad_spec['local_port'], ms_spec['local_port'] + 3000)

        fake_gw = MagicMock()
        fake_gw.run.side_effect = [
            {
                'gpu_arch': 'gfx1100',
                'vram_bytes': 48 * 1024**3,
                'host_ram_bytes': 503 * 1024**3,
                'cgroup_v2_max': str(55 * 1024**3),
                'workspace_free_bytes': 20 * 1024**3,
                'vartmp_free_bytes': 1500 * 1024**3,
            },
            {'has_engine': True},
            {'submitted': True, 'reused_worker': False},
        ]
        fake_gw.read.side_effect = [{'stage': 'ready'}, 'sk-radeon-test-key']
        cfg = dict(self.config, language_selection=sel)
        logs = []
        conn = compute_radeon.prepare_radeon_language(
            cfg,
            logs.append,
            threading.Event(),
            radeon_notebook_fn=lambda c, e: fake_gw,
            ensure_bridge_fn=lambda c, s, e, cancel=None: {
                'bridge_pid': 12345,
                'bridge_pid_file': str(self.root / 'bridge.pid'),
                'bridge_log': str(self.root / 'bridge.log'),
                'adopted': False,
            },
        )
        self.assertEqual(conn['base_url'], f"http://127.0.0.1:{rad_spec['local_port']}/v1")
        self.assertEqual(conn['api_key'], 'sk-radeon-test-key')
        self.assertEqual(conn['remote_port'], rad_spec['remote_port'])
        self.assertEqual(conn['local_process']['pid_file'], str(self.root / 'bridge.pid'))
        rec = managed_services.language_record(cfg, sel)
        self.assertEqual(rec['remote_root'], '/workspace/' + rad_spec['relative'])
        self.assertEqual(rec['local_process']['pid_file'], str(self.root / 'bridge.pid'))

    async def test_h3_ncnn_preset_spec_and_cli_builder(self):
        import importlib.util

        row = self.manager.release.spec({'model': 'radeon-h3-ncnn', 'machine': 'radeon'})
        self.assertEqual(row['kind'], 'webapp')
        self.assertEqual(row['space_id'], 'nihui/h3-ncnn-vulkan')
        spec = radeon_apps.webapp_spec('radeon-h3-ncnn')
        self.assertEqual(spec['local_port'], 18195)
        self.assertEqual(spec['remote_port'], 18195)

        mod_spec = importlib.util.spec_from_file_location(
            'h3_ncnn_server_test',
            Path(__file__).resolve().parent.parent / 'recipes/h3-ncnn/h3_ncnn_server.py',
        )
        srv_mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(srv_mod)
        cmd = srv_mod.build_h3_command(
            {'binary': '/opt/h3', 'models_dir': '/var/tmp/h3', 'loras_dir': '/var/tmp/loras'},
            prompt='a red ceramic teapot',
            mode='fl2va',
            preset='pi-h3-2step',
            size='640,352',
            frames=124,
            rough_mode=1,
            seed=42,
            output_path='/var/tmp/out.webm',
            first_frame='/var/tmp/f0.png',
            last_frame='/var/tmp/f1.png',
        )
        self.assertIn('--lora', cmd)
        self.assertTrue(any('pi_h3_2step_adapter' in arg for arg in cmd))
        self.assertIn('fl2va', cmd)
        self.assertIn('--last-image', cmd)
        self.assertIn('-r', cmd)
        self.assertIn('--rough-mode', cmd)
        self.assertEqual(cmd[cmd.index('--ram-budget') + 1], '24576')
        self.assertEqual(cmd[cmd.index('--vram-budget') + 1], '32768')

        cmd_auto = srv_mod.build_h3_command(
            {'binary': '/opt/h3', 'models_dir': '/var/tmp/h3', 'loras_dir': '/var/tmp/loras'},
            prompt='a red ceramic teapot',
            vram_budget_mib=0,
            ram_budget_mib=0,
            output_path='/var/tmp/out.webm',
        )
        self.assertNotIn('--ram-budget', cmd_auto)
        self.assertNotIn('--vram-budget', cmd_auto)


if __name__ == '__main__':
    unittest.main()
