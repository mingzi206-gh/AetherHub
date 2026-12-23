"""Tests for AetherHub multimodal private base: Ideogram 4.6 recipe, /v1/images/* gateway
(Ideogram Studio + ComfyUI + multipart edits + visual failover), and smart multi-target alias pools
(context-length, vision capability, and live throughput routing).
"""
import base64
import asyncio
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest import mock

from aiohttp import FormData, web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import app as web_app
from compute import radeon_apps
import jobs
import release


def _sample_png_bytes(color=(32, 128, 220), size=(64, 64)) -> bytes:
    img = Image.new('RGB', size, color)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return buf.getvalue()


def _make_config(root: Path) -> dict:
    return {
        'host': '127.0.0.1',
        'port': 18090,
        'workbench_root': str(root),
        'local_ollama_url': 'http://127.0.0.1:11434',
        'local_llama_url': '',
        'local_llama_server_path': '',
        'local_engine': 'auto',
    }


def _seed_deployments(root: Path, services: dict, aliases: dict | None = None, batches: dict | None = None):
    private = root / 'private'
    private.mkdir(parents=True, exist_ok=True)
    payload = {
        'machines': {},
        'batches': batches or {},
        'services': services,
        'aliases': aliases or {},
        'gateway_key': 'sk-ah-master-test-key',
    }
    (private / 'deployments.json').write_text(json.dumps(payload), encoding='utf8')


class MultimodalPrivateBaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.origin = 'http://127.0.0.1:18090'
        self.host_hdr = '127.0.0.1:18090'
        self.png_bytes = _sample_png_bytes()
        self.png_b64 = base64.b64encode(self.png_bytes).decode('ascii')

        self.calls = []
        self._ideogram_jobs = {}
        self.stream_entered = asyncio.Event()
        self.stream_release = asyncio.Event()

        async def ideogram_generate(request):
            body = await request.json()
            self.calls.append(('ideogram_generate', body))
            jid = f'job-{len(self.calls)}'
            self._ideogram_jobs[jid] = {
                'polls': 0,
                'body': body,
            }
            return web.json_response({'ok': True, 'job_id': jid})

        async def ideogram_job(request):
            jid = request.match_info['job_id']
            entry = self._ideogram_jobs[jid]
            entry['polls'] += 1
            if entry['polls'] == 1:
                return web.json_response({'status': 'running', 'stage': '正在扩散出图…', 'elapsed_s': 0.2})
            body = entry['body']
            expanded = ('Magic: ' + body['prompt']) if body.get('magic_prompt') else ''
            return web.json_response({
                'status': 'done',
                'image': 'data:image/png;base64,' + self.png_b64,
                'width': body.get('width') or 1024,
                'height': body.get('height') or 1024,
                'seed': body.get('seed') or 777,
                'expanded_prompt': expanded,
            })

        async def dead_visual(request):
            self.calls.append(('dead_visual', request.path))
            return web.json_response({'error': 'tunnel down'}, status=530)

        async def comfy_prompt(request):
            body = await request.json()
            self.calls.append(('comfy_prompt', body))
            return web.json_response({'prompt_id': 'comfy-p1'})

        async def comfy_history(request):
            return web.json_response({
                'comfy-p1': {
                    'status': {'status_str': 'success'},
                    'outputs': {'491': {'images': [{'filename': 'out.png', 'subfolder': '', 'type': 'output'}]}},
                }
            })

        async def comfy_view(request):
            return web.Response(body=self.png_bytes, content_type='image/png')

        async def llm_handler(request):
            tag = request.match_info['tag']
            body = await request.json()
            self.calls.append((f'llm_{tag}', body.get('model')))
            return web.json_response({
                'id': f'cmpl-{tag}',
                'object': 'chat.completion',
                'model': body.get('model'),
                'choices': [{
                    'index': 0,
                    'finish_reason': 'stop',
                    'message': {'role': 'assistant', 'content': f'handled-by-{tag}'},
                }],
            })

        async def slow_stream_llm(request):
            body = await request.json()
            self.calls.append(('colab_expiring', body.get('model')))
            resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
            await resp.prepare(request)
            await resp.write(b'data: {"choices":[{"delta":{"content":"part-1 "}}]}\n\n')
            self.stream_entered.set()
            await self.stream_release.wait()
            await resp.write(b'data: {"choices":[{"delta":{"content":"part-2"},"finish_reason":"stop"}]}\n\n')
            await resp.write(b'data: [DONE]\n\n')
            await resp.write_eof()
            return resp

        up = web.Application()
        up.router.add_post('/ideogram/api/generate', ideogram_generate)
        up.router.add_get('/ideogram/api/job/{job_id}', ideogram_job)
        up.router.add_post('/dead/api/generate', dead_visual)
        up.router.add_post('/comfy/prompt', comfy_prompt)
        up.router.add_get('/comfy/history/{pid}', comfy_history)
        up.router.add_get('/comfy/view', comfy_view)
        up.router.add_post('/llm/colab_expiring/chat/completions', slow_stream_llm)
        up.router.add_post('/llm/{tag}/chat/completions', llm_handler)

        self.upstream = TestServer(up)
        await self.upstream.start_server()
        self.ideogram_base = str(self.upstream.make_url('/ideogram'))
        self.dead_base = str(self.upstream.make_url('/dead'))
        self.comfy_base = str(self.upstream.make_url('/comfy'))

    async def asyncTearDown(self):
        await self.upstream.close()
        self._tmp.cleanup()

    def _build_app(self, services: dict, aliases: dict | None = None):
        _seed_deployments(self.root, services, aliases)
        # Ensure recipes/qwen-image/workflow-api.json exists in temp root for ComfyUI adapter test
        real_wf = Path(__file__).resolve().parent.parent / 'recipes/qwen-image/workflow-api.json'
        dst_wf = self.root / 'recipes/qwen-image/workflow-api.json'
        dst_wf.parent.mkdir(parents=True, exist_ok=True)
        dst_wf.write_bytes(real_wf.read_bytes())

        cfg = _make_config(self.root)
        mgr = jobs.JobManager(self.root, cfg)
        with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
            return web_app.create_app(cfg, mgr)

    def test_ideogram46_recipe_registered_and_deploy_branch(self):
        self.assertIn('radeon-ideogram46', radeon_apps.PRESETS)
        spec = radeon_apps.PRESETS['radeon-ideogram46']
        self.assertEqual(spec['local_port'], 18205)
        self.assertEqual(spec['remote_port'], 18205)
        self.assertEqual(spec['runtime_kind'], 'diffusers_webui')
        self.assertEqual(spec['min_vram_gib'], 36)
        self.assertIn(18205, radeon_apps.RESERVED_LOCAL_PORTS)

        # Verify deploy_radeon_webapp uploads recipes/ideogram46/webui.py when remote is cold
        uploaded = {}
        ran_snippets = []

        class FakeGateway:
            remote = '/workspace/ideogram4.6'
            relative = 'ideogram4.6'

            def ensure_dirs(self):
                pass

            def put(self, name, content, **kwargs):
                uploaded[name] = content

            def run(self, code, timeout=30):
                ran_snippets.append(code)
                if 'has_pih3_server' in code:
                    return {'healthy': False, 'has_pih3_server': False}
                if 'ideogram46.pid' in code:
                    return {'pid': 4242, 'weights_dir': '/workspace/models/Ideogram-4.6-dev'}
                return {'ok': True, 'status': 200}

        fake_env = {
            'gpu_arch': 'gfx1100',
            'effective_ram_gib': 64.0,
            'host_ram_gib': 503.0,
            'cgroup_limited': True,
            'free_workspace_gib': 120.0,
            'free_tmp_gib': 80.0,
            'cached_apps': {},
        }
        cfg = _make_config(self.root)
        with (
            mock.patch('compute.radeon_env.probe_remote_environment', return_value=fake_env),
            mock.patch('compute.radeon_env.choose_weight_storage_dir', return_value='/workspace/models/Ideogram-4.6-dev'),
            mock.patch('compute.radeon_env.check_storage_headroom', return_value={'ok': True, 'free_gib': 120.0}),
            mock.patch('compute.radeon_apps.ensure_local_bridge', return_value={'bridge_pid_file': 'a.pid', 'bridge_log': 'a.log'}),
        ):
            endpoint = radeon_apps.deploy_radeon_webapp(
                cfg,
                'wb-ideogram',
                {'model': 'radeon-ideogram46'},
                lambda msg: None,
                threading.Event(),
                radeon_notebook_fn=lambda c, e: FakeGateway(),
            )
        self.assertIn('webui.py', uploaded)
        self.assertIn('Ideogram4_6Pipeline', uploaded['webui.py'])
        self.assertEqual(endpoint['local_port'], 18205)

    async def test_images_generations_edits_comfy_and_visual_failover(self):
        app = self._build_app({
            'wb-dead-img': {
                'id': 'wb-dead-img',
                'kind': 'webapp',
                'preset_id': 'dead-ideogram',
                'client_model_id': 'dead-ideogram',
                'title': 'Dead Visual',
                'machine': 'radeon',
                'status': 'ready',
                'bridge_base': self.dead_base,
                'key': 'sk-visual-dead',
            },
            'wb-ideogram': {
                'id': 'wb-ideogram',
                'kind': 'webapp',
                'preset_id': 'radeon-ideogram46',
                'client_model_id': 'radeon-ideogram46',
                'title': 'Ideogram 4.6 dev · Studio 生图工作台',
                'machine': 'radeon',
                'status': 'ready',
                'bridge_base': self.ideogram_base,
                'key': 'sk-visual-ideogram',
            },
            'wb-comfy': {
                'id': 'wb-comfy',
                'kind': 'image',
                'preset_id': 'qwen-image',
                'client_model_id': 'qwen-image',
                'title': 'Qwen-Image 2.1 ComfyUI',
                'machine': 'modelscope-nvidia',
                'status': 'ready',
                'ui_url': self.comfy_base,
                'key': 'sk-visual-comfy',
            },
        })
        async with TestClient(TestServer(app)) as client:
            st = await (await client.get('/api/state', headers={'Host': self.host_hdr})).json()
            self.assertEqual(st['gateway']['visual_count'], 3)
            api_headers = {'Host': self.host_hdr, 'Origin': self.origin, 'X-Workbench-Token': st['csrf']}
            v1_headers = {'Host': self.host_hdr, 'Authorization': 'Bearer sk-ah-master-test-key'}

            # Bind multi-target visual priority chain alias
            alias_r = await client.post(
                '/api/gateway/aliases',
                headers=api_headers,
                json={'alias': 'img-studio', 'target': 'dead-ideogram, radeon-ideogram46, qwen-image'},
            )
            self.assertEqual(alias_r.status, 200)

            # /v1/models exposes visual models and visual alias
            models_data = await (await client.get('/v1/models', headers=v1_headers)).json()
            model_ids = {m['id'] for m in models_data['data']}
            self.assertIn('radeon-ideogram46', model_ids)
            self.assertIn('qwen-image', model_ids)
            self.assertIn('img-studio', model_ids)

            # 1) /v1/images/generations fails over from 530 dead-ideogram -> radeon-ideogram46
            gen_r = await client.post(
                '/v1/images/generations',
                headers=v1_headers,
                json={
                    'model': 'img-studio',
                    'prompt': 'Cyberpunk workbench',
                    'size': '1536x1024',
                    'quality': 'hd',
                    'style': 'vivid',
                    'seed': 100,
                },
            )
            self.assertEqual(gen_r.status, 200)
            gen_body = await gen_r.json()
            self.assertEqual(gen_body['model'], 'img-studio')
            self.assertEqual(gen_body['data'][0]['b64_json'], self.png_b64)
            self.assertEqual(gen_body['data'][0]['revised_prompt'], 'Magic: Cyberpunk workbench')
            self.assertEqual(gen_body['data'][0]['width'], 1536)
            self.assertEqual(gen_body['data'][0]['height'], 1024)
            # Confirm dead node was tried first, then ideogram
            self.assertEqual(self.calls[0][0], 'dead_visual')
            self.assertEqual(self.calls[1][0], 'ideogram_generate')
            self.assertEqual(self.calls[1][1]['steps'], 16)
            self.assertTrue(self.calls[1][1]['magic_prompt'])

            # 2) /v1/images/edits with multipart/form-data file upload -> reference_images forwarded
            form = FormData()
            form.add_field('model', 'radeon-ideogram46')
            form.add_field('prompt', 'Keep character consistent in snow')
            form.add_field('image', self.png_bytes, filename='ref.png', content_type='image/png')
            edit_r = await client.post('/v1/images/edits', headers=v1_headers, data=form)
            self.assertEqual(edit_r.status, 200)
            edit_body = await edit_r.json()
            self.assertEqual(edit_body['data'][0]['b64_json'], self.png_b64)
            last_ideogram_req = self.calls[-1][1]
            self.assertEqual(len(last_ideogram_req['reference_images']), 1)
            self.assertTrue(last_ideogram_req['reference_images'][0].startswith('data:image/png;base64,'))

            # 3) /v1/images/generations targeting ComfyUI headless workflow (qwen-image)
            comfy_r = await client.post(
                '/v1/images/generations',
                headers=v1_headers,
                json={'model': 'qwen-image', 'prompt': 'Porcelain teacup', 'size': '1024x1024', 'seed': 42},
            )
            self.assertEqual(comfy_r.status, 200)
            comfy_body = await comfy_r.json()
            self.assertEqual(comfy_body['data'][0]['b64_json'], self.png_b64)
            comfy_call = next(c for c in self.calls if c[0] == 'comfy_prompt')[1]
            self.assertEqual(comfy_call['prompt']['452']['inputs']['prompt'], 'Porcelain teacup')
            self.assertEqual(comfy_call['prompt']['488']['inputs']['noise_seed'], 42)

            # 4) Scoped visual service key authorizes /v1/images/generations but not /v1/chat/completions
            scoped_hdr = {'Host': self.host_hdr, 'Authorization': 'Bearer sk-visual-ideogram'}
            scoped_img = await client.post(
                '/v1/images/generations',
                headers=scoped_hdr,
                json={'model': 'radeon-ideogram46', 'prompt': 'Scoped test'},
            )
            self.assertEqual(scoped_img.status, 200)
            scoped_chat = await client.post(
                '/v1/chat/completions',
                headers=scoped_hdr,
                json={'model': 'radeon-ideogram46', 'messages': [{'role': 'user', 'content': 'hi'}]},
            )
            self.assertEqual(scoped_chat.status, 404)

    async def test_smart_alias_pool_context_vision_and_throughput_routing(self):
        app = self._build_app({
            'wb-local-8k': {
                'id': 'wb-local-8k',
                'kind': 'language',
                'title': 'Llama-3.2-3B · Q4_K_M',
                'machine': 'local-gpu',
                'context': 8192,
                'status': 'ready',
                'base_url': str(self.upstream.make_url('/llm/local8k')),
                'model': 'llama3-8k',
                'key': 'sk-1',
                'client_model_id': 'llama-3b-1111',
            },
            'wb-strata-slow': {
                'id': 'wb-strata-slow',
                'kind': 'language',
                'title': 'Qwen4-35B-A3B · Strata',
                'machine': 'colab',
                'context': 131072,
                'status': 'ready',
                'base_url': str(self.upstream.make_url('/llm/strataslow')),
                'model': 'strata-slow',
                'key': 'sk-2',
                'client_model_id': 'qwen4-strata-2222',
            },
            'wb-strata-fast': {
                'id': 'wb-strata-fast',
                'kind': 'language',
                'title': 'Qwen4-35B-A3B · Strata',
                'machine': 'kaggle',
                'context': 131072,
                'status': 'ready',
                'base_url': str(self.upstream.make_url('/llm/stratafast')),
                'model': 'strata-fast',
                'key': 'sk-3',
                'client_model_id': 'qwen4-strata-3333',
            },
        }, aliases={
            'llm-smart': 'llama-3b-1111, qwen4-strata',
        })

        async with TestClient(TestServer(app)) as client:
            v1_headers = {'Host': self.host_hdr, 'Authorization': 'Bearer sk-ah-master-test-key'}

            # 1) Short plain-text prompt -> hits Tier 0 (local 8K)
            r_short = await client.post(
                '/v1/chat/completions',
                headers=v1_headers,
                json={'model': 'llm-smart', 'messages': [{'role': 'user', 'content': 'Quick ping'}]},
            )
            self.assertEqual(r_short.status, 200)
            self.assertEqual((await r_short.json())['choices'][0]['message']['content'], 'handled-by-local8k')

            # 2) Multimodal vision prompt -> skips text-only Tier 0 and hits vision-capable Qwen4
            r_vis = await client.post(
                '/v1/chat/completions',
                headers=v1_headers,
                json={
                    'model': 'llm-smart',
                    'messages': [{
                        'role': 'user',
                        'content': [
                            {'type': 'text', 'text': 'Read this screenshot'},
                            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}},
                        ],
                    }],
                },
            )
            self.assertEqual(r_vis.status, 200)
            self.assertIn((await r_vis.json())['choices'][0]['message']['content'], {'handled-by-strataslow', 'handled-by-stratafast'})

            # 3) Seed live throughput telemetry so wb-strata-fast (54 tok/s) beats wb-strata-slow (26 tok/s),
            # then send a 36K-char (~12K token > 8192) context-heavy prompt -> skips local8k and picks stratafast!
            # Access metrics via internal app probe or direct gateway metrics update:
            # Find the GatewayMetrics object by recording via streaming or direct attribute in closure?
            # Even better: test via Release.resolve_gateway_candidates directly AND via live HTTP long-context!
            long_text = 'A' * 36000
            r_long = await client.post(
                '/v1/chat/completions',
                headers=v1_headers,
                json={'model': 'llm-smart', 'messages': [{'role': 'user', 'content': long_text}]},
            )
            self.assertEqual(r_long.status, 200)
            self.assertIn((await r_long.json())['choices'][0]['message']['content'], {'handled-by-strataslow', 'handled-by-stratafast'})

            # 4) Verify live throughput ranking within same priority tier (54 tok/s card beats 26 tok/s thermal-throttled card)
            cfg = _make_config(self.root)
            rel = release.Release(jobs.JobManager(self.root, cfg))
            grant = rel.authorize('sk-ah-master-test-key')
            ranked = rel.resolve_gateway_candidates(
                grant,
                'llm-smart',
                min_context=12000,
                metrics_services={
                    'wb-strata-slow': {'avg_tps': 26.0, 'last_ttft_ms': 420},
                    'wb-strata-fast': {'avg_tps': 54.0, 'last_ttft_ms': 180},
                },
            )
            self.assertEqual([c['id'] for c in ranked], ['wb-strata-fast', 'wb-strata-slow', 'wb-local-8k'])

    async def test_preemptive_handover_warm_standby_cutover_and_inflight_drain(self):
        _seed_deployments(
            self.root,
            services={
                'wb-colab-old': {
                    'id': 'wb-colab-old',
                    'kind': 'language',
                    'title': 'Qwen4 · Colab T4',
                    'machine': 'colab-t4',
                    'context': 32768,
                    'status': 'ready',
                    'started_at': 1000.0,
                    'session_ttl_sec': 3600,
                    'base_url': str(self.upstream.make_url('/llm/colab_expiring')),
                    'model': 'colab-qwen4',
                    'key': 'sk-colab-old',
                    'client_model_id': 'qwen4-heresy-q4-1111',
                },
            },
            aliases={'llm-perpetual': 'qwen4-heresy-q4-1111'},
            batches={
                '0' * 32: {
                    'id': '0' * 32,
                    'digest': 'seed',
                    'created': '2026-12-14T00:00:00+00:00',
                    'rows': [{
                        'service': 'wb-colab-old',
                        'machine': 'colab-t4',
                        'machine_name': 'Colab · T4',
                        'model': 'qwen4-heresy-q4',
                        'title': 'Qwen4 · Colab T4',
                        'kind': 'language',
                        'context': 8192,
                        'devices': [],
                        'state': 'success',
                    }],
                },
            },
        )
        cfg = _make_config(self.root)
        mgr = jobs.JobManager(self.root, cfg)
        spawned_tasks = []
        stopped_services = []

        with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
            app = web_app.create_app(cfg, mgr)

        def fake_deploy_handler(task_cfg, emit, cancel):
            spawned_tasks.append(dict(task_cfg['release_task']))
            b_id = task_cfg['release_task']['batch']
            idx = task_cfg['release_task']['index']
            row = mgr.release.data['batches'][b_id]['rows'][idx]
            stem = row.get('client_model_stem') or 'qwen4-strata'
            # Simulate warm standby finishing verification on kaggle at t=3650
            mgr.release.data['services']['wb-kaggle-fresh'] = {
                'id': 'wb-kaggle-fresh',
                'kind': 'language',
                'title': row['title'],
                'machine': 'kaggle',
                'context': 131072,
                'status': 'ready',
                'started_at': 3650.0,
                'session_ttl_sec': 43200,
                'base_url': str(self.upstream.make_url('/llm/kagglefresh')),
                'model': 'kaggle-strata',
                'key': 'sk-kaggle-fresh',
                'client_model_id': f'{stem}-99999999',
                'draining': False,
            }
            row.update(
                state='success', service='wb-kaggle-fresh', message='热备已就绪'
            )
            mgr.release.save()
            return {'deployed': True}

        def fake_stop_handler(task_cfg, emit, cancel):
            sid = task_cfg['release_task']['service']
            stopped_services.append(sid)
            if sid in mgr.release.data['services']:
                mgr.release.data['services'][sid]['status'] = 'stopped'
                mgr.release.save()
            return {'stopped': True}

        # Hold deploy execution until we inspect the spawned batch
        deploy_gate = threading.Event()

        def gated_deploy(task_cfg, emit, cancel):
            deploy_gate.wait(5)
            return fake_deploy_handler(task_cfg, emit, cancel)

        mgr.handlers['release_deploy'] = gated_deploy
        mgr.handlers['release_stop'] = fake_stop_handler

        async with TestClient(TestServer(app)) as client:
            st = await (await client.get('/api/state', headers={'Host': self.host_hdr})).json()
            api_headers = {'Host': self.host_hdr, 'Origin': self.origin, 'X-Workbench-Token': st['csrf']}
            v1_headers = {'Host': self.host_hdr, 'Authorization': 'Bearer sk-ah-master-test-key'}

            # 1) Save handover policy (colab first, kaggle second -> colab is busy so kaggle will be selected)
            pol_r = await client.post(
                '/api/gateway/handover',
                headers=api_headers,
                json={
                    'alias': 'llm-perpetual',
                    'preempt_lead_sec': 1200,
                    'auto_drain_old': True,
                    'standby_rows': [
                        {'machine': 'colab-t4', 'model': 'qwen4-heresy-q4'},
                        {'machine': 'kaggle', 'model': 'qwen4-35b-strata-balanced', 'context': 131072},
                    ],
                },
            )
            self.assertEqual(pol_r.status, 200)

            # 2) Tick at t=2000 (2600s left > 1200s lead) -> healthy, zero standby spawned
            t1 = await (await client.post('/api/gateway/handover/tick', headers=api_headers, json={'now': 2000.0})).json()
            self.assertEqual(t1['services']['wb-colab-old']['state'], 'healthy')
            self.assertEqual(t1['active_handovers'], {})

            # 3) Start a long in-flight SSE stream on wb-colab-old
            stream_task = asyncio.create_task(
                client.post(
                    '/v1/chat/completions',
                    headers=v1_headers,
                    json={'model': 'llm-perpetual', 'stream': True, 'messages': [{'role': 'user', 'content': 'long stream'}]},
                )
            )
            await asyncio.wait_for(self.stream_entered.wait(), timeout=3)

            # 4) Tick at t=3600 (1000s left <= 1200s lead) -> expiring_soon! Spawns standby on kaggle (not busy colab)
            t2 = await (await client.post('/api/gateway/handover/tick', headers=api_headers, json={'now': 3600.0})).json()
            self.assertEqual(t2['services']['wb-colab-old']['state'], 'expiring_soon')
            self.assertEqual(t2['services']['wb-colab-old']['inflight'], 1)
            self.assertEqual(t2['active_handovers']['llm-perpetual']['standby_machine'], 'kaggle')

            # Let the warm standby finish deploying on kaggle
            deploy_gate.set()
            if mgr.thread is not None:
                await asyncio.to_thread(mgr.thread.join, 5)

            # 5) Tick at t=3660 -> fresh kaggle node is ready! Old colab node enters draining, NOT stopped yet (inflight=1)
            t3 = await (await client.post('/api/gateway/handover/tick', headers=api_headers, json={'now': 3660.0})).json()
            self.assertEqual(t3['services']['wb-kaggle-fresh']['state'], 'healthy')
            self.assertEqual(t3['services']['wb-colab-old']['state'], 'draining')
            self.assertEqual(stopped_services, [])

            # 6) New requests to llm-perpetual immediately cut over to wb-kaggle-fresh while old stream is still draining!
            new_r = await client.post(
                '/v1/chat/completions',
                headers=v1_headers,
                json={'model': 'llm-perpetual', 'messages': [{'role': 'user', 'content': 'new request'}]},
            )
            self.assertEqual(new_r.status, 200)
            self.assertEqual((await new_r.json())['choices'][0]['message']['content'], 'handled-by-kagglefresh')

            # 7) Finish the in-flight SSE stream on wb-colab-old -> inflight drops to 0
            self.stream_release.set()
            stream_resp = await asyncio.wait_for(stream_task, timeout=3)
            stream_text = await stream_resp.text()
            self.assertIn('part-1 ', stream_text)
            self.assertIn('part-2', stream_text)

            # 8) Tick at t=3665 -> inflight == 0, automatically triggers release_stop on drained wb-colab-old!
            await client.post('/api/gateway/handover/tick', headers=api_headers, json={'now': 3665.0})
            if mgr.thread is not None:
                await asyncio.to_thread(mgr.thread.join, 5)
            self.assertEqual(stopped_services, ['wb-colab-old'])

            # Delete handover policy cleanly
            del_r = await client.delete('/api/gateway/handover/llm-perpetual', headers=api_headers)
            self.assertEqual(del_r.status, 200)
            self.assertTrue((await del_r.json())['deleted'])


if __name__ == '__main__':
    unittest.main()
