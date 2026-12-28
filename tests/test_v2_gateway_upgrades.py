"""Unit tests for AetherHub v2.1 gateway upgrades: stale-502 dismiss, aliases, failover,
Anthropic /v1/messages, /v1/embeddings, telemetry, multimodal chat, and chat session persistence.
"""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import app as web_app
import jobs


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


def _seed_service(root: Path, services: dict, batches: dict | None = None):
    private = root / 'private'
    private.mkdir(parents=True, exist_ok=True)
    payload = {
        'machines': {},
        'batches': batches or {},
        'services': services,
        'aliases': {},
        'gateway_key': 'sk-ah-test-master-key-000000',
    }
    (private / 'deployments.json').write_text(json.dumps(payload), encoding='utf8')


class GatewayUpgradesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.origin = 'http://127.0.0.1:18090'
        self.host_hdr = '127.0.0.1:18090'

        # Upstream mock server: supports /ok/chat/completions, /fail502/chat/completions, /ok/embeddings
        self.upstream_calls = []

        async def ok_chat(request):
            body = await request.json()
            self.upstream_calls.append(('ok_chat', body))
            if body.get('stream'):
                resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
                await resp.prepare(request)
                chunks = [
                    {'choices': [{'delta': {'reasoning': 'step-1'}}]},
                    {'choices': [{'delta': {'content': 'Hello '}}]},
                    {'choices': [{'delta': {'content': 'World'}, 'finish_reason': 'stop'}]},
                ]
                for c in chunks:
                    await resp.write(f'data: {json.dumps(c)}\n\n'.encode('utf8'))
                await resp.write(b'data: [DONE]\n\n')
                await resp.write_eof()
                return resp
            return web.json_response({
                'id': 'chatcmpl-123',
                'object': 'chat.completion',
                'model': body.get('model'),
                'choices': [{
                    'index': 0,
                    'finish_reason': 'stop',
                    'message': {
                        'role': 'assistant',
                        'reasoning_content': 'internal-thought',
                        'content': 'Final answer',
                    },
                }],
                'usage': {'prompt_tokens': 12, 'completion_tokens': 7},
            })

        async def fail_502(request):
            self.upstream_calls.append(('fail_502', await request.json()))
            return web.json_response({'error': {'message': 'bad gateway'}}, status=502)

        async def ok_embeddings(request):
            body = await request.json()
            self.upstream_calls.append(('ok_embeddings', body))
            return web.json_response({
                'object': 'list',
                'model': body.get('model'),
                'data': [{'object': 'embedding', 'index': 0, 'embedding': [0.1, 0.2, 0.3]}],
            })

        upstream_app = web.Application()
        upstream_app.router.add_post('/ok/chat/completions', ok_chat)
        upstream_app.router.add_post('/fail502/chat/completions', fail_502)
        upstream_app.router.add_post('/ok/embeddings', ok_embeddings)
        self.upstream_server = TestServer(upstream_app)
        await self.upstream_server.start_server()
        self.ok_base = str(self.upstream_server.make_url('/ok'))
        self.fail_base = str(self.upstream_server.make_url('/fail502'))

    async def asyncTearDown(self):
        await self.upstream_server.close()
        self._tmp.cleanup()

    def _build_app(self, services: dict):
        _seed_service(self.root, services)
        cfg = _make_config(self.root)
        mgr = jobs.JobManager(self.root, cfg)
        with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
            return web_app.create_app(cfg, mgr)

    async def test_aliases_failover_embeddings_and_telemetry(self):
        app = self._build_app({
            'wb-dead': {
                'id': 'wb-dead',
                'kind': 'language',
                'title': 'Qwen4-35B · Q4',
                'machine': 'radeon',
                'status': 'ready',
                'base_url': self.fail_base,
                'model': 'qwen4-dead',
                'key': 'sk-single-dead',
                'client_model_id': 'qwen4-35b-aaaa1111',
            },
            'wb-live': {
                'id': 'wb-live',
                'kind': 'language',
                'title': 'Qwen4-35B · Q4',
                'machine': 'kaggle',
                'status': 'ready',
                'base_url': self.ok_base,
                'model': 'qwen4-live',
                'key': 'sk-single-live',
                'client_model_id': 'qwen4-35b-bbbb2222',
            },
        })
        async with TestClient(TestServer(app)) as client:
            st = await (await client.get('/api/state', headers={'Host': self.host_hdr})).json()
            csrf = st['csrf']
            api_headers = {'Host': self.host_hdr, 'Origin': self.origin, 'X-Workbench-Token': csrf}
            v1_headers = {'Host': self.host_hdr, 'Authorization': 'Bearer sk-ah-test-master-key-000000'}

            # Bind stable alias to stem so both dead & live match and failover works
            r = await client.post('/api/gateway/aliases', headers=api_headers, json={'alias': 'chat-main', 'target': 'qwen4-35b'})
            self.assertEqual(r.status, 200)
            self.assertEqual((await r.json())['aliases']['chat-main'], 'qwen4-35b')

            # GET /v1/models includes the alias
            models_resp = await (await client.get('/v1/models', headers=v1_headers)).json()
            ids = [m['id'] for m in models_resp['data']]
            self.assertIn('chat-main', ids)

            # POST /v1/chat/completions with alias fails over from 502 wb-dead -> wb-live
            chat_r = await client.post(
                '/v1/chat/completions',
                headers=v1_headers,
                json={'model': 'chat-main', 'messages': [{'role': 'user', 'content': 'hi'}]},
            )
            self.assertEqual(chat_r.status, 200)
            chat_data = await chat_r.json()
            self.assertEqual(chat_data['model'], 'chat-main')
            self.assertEqual(chat_data['choices'][0]['message']['content'], 'Final answer')

            # POST /v1/embeddings passthrough
            emb_r = await client.post(
                '/v1/embeddings',
                headers=v1_headers,
                json={'model': 'qwen4-35b-bbbb2222', 'input': 'hello'},
            )
            self.assertEqual(emb_r.status, 200)
            emb_data = await emb_r.json()
            self.assertEqual(emb_data['model'], 'qwen4-35b-bbbb2222')
            self.assertEqual(len(emb_data['data'][0]['embedding']), 3)

            # Telemetry recorded in /api/state
            st2 = await (await client.get('/api/state', headers={'Host': self.host_hdr})).json()
            metrics = st2['gateway']['metrics']
            self.assertGreaterEqual(metrics['total_requests'], 2)
            self.assertIn('wb-live', metrics['services'])

            # Delete alias
            del_r = await client.delete('/api/gateway/aliases/chat-main', headers=api_headers)
            self.assertEqual(del_r.status, 200)
            self.assertTrue((await del_r.json())['deleted'])

    async def test_anthropic_messages_non_streaming_and_streaming(self):
        app = self._build_app({
            'wb-live': {
                'id': 'wb-live',
                'kind': 'language',
                'title': 'Qwen4-35B',
                'machine': 'radeon',
                'status': 'ready',
                'base_url': self.ok_base,
                'model': 'qwen4-live',
                'key': 'sk-single-live',
                'client_model_id': 'qwen4-35b-live',
            },
        })
        async with TestClient(TestServer(app)) as client:
            anth_headers = {'Host': self.host_hdr, 'x-api-key': 'sk-ah-test-master-key-000000'}

            # Non-streaming with system + base64 image + thinking disabled
            r = await client.post(
                '/v1/messages',
                headers=anth_headers,
                json={
                    'model': 'qwen4-35b-live',
                    'system': 'You are helpful.',
                    'max_tokens': 256,
                    'thinking': {'type': 'disabled'},
                    'messages': [{
                        'role': 'user',
                        'content': [
                            {'type': 'text', 'text': 'Describe'},
                            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'AAAA'}},
                        ],
                    }],
                },
            )
            self.assertEqual(r.status, 200)
            body = await r.json()
            self.assertEqual(body['type'], 'message')
            self.assertEqual(body['model'], 'qwen4-35b-live')
            self.assertEqual(body['stop_reason'], 'end_turn')
            block_types = [b['type'] for b in body['content']]
            self.assertEqual(block_types, ['thinking', 'text'])
            # Verify upstream got reasoning_effort='none'
            self.assertEqual(self.upstream_calls[-1][1].get('reasoning_effort'), 'none')

            # Streaming SSE translation
            sr = await client.post(
                '/v1/messages',
                headers=anth_headers,
                json={
                    'model': 'qwen4-35b-live',
                    'max_tokens': 128,
                    'stream': True,
                    'messages': [{'role': 'user', 'content': 'Hi'}],
                },
            )
            self.assertEqual(sr.status, 200)
            raw_sse = await sr.text()
            self.assertIn('event: message_start', raw_sse)
            self.assertIn('thinking_delta', raw_sse)
            self.assertIn('text_delta', raw_sse)
            self.assertIn('event: message_stop', raw_sse)

    async def test_stale_dismiss_multimodal_chat_and_session_persistence(self):
        app = self._build_app({
            'wb-stale': {
                'id': 'wb-stale',
                'kind': 'language',
                'title': 'Stale Model',
                'machine': 'radeon',
                'status': 'ready',
                'base_url': self.ok_base,
                'model': 'qwen4-live',
                'key': 'sk-single-live',
                'client_model_id': 'stale-model-1111',
            },
        })
        async with TestClient(TestServer(app)) as client:
            st = await (await client.get('/api/state', headers={'Host': self.host_hdr})).json()
            csrf = st['csrf']
            api_headers = {'Host': self.host_hdr, 'Origin': self.origin, 'X-Workbench-Token': csrf}

            # Multimodal chat proxy forwards image_url content parts
            chat_r = await client.post(
                '/api/services/chat',
                headers=api_headers,
                json={
                    'service_id': 'wb-stale',
                    'messages': [{
                        'role': 'user',
                        'content': [
                            {'type': 'text', 'text': 'What is this?'},
                            {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='}},
                        ],
                    }],
                },
            )
            self.assertEqual(chat_r.status, 200)
            sse_text = await chat_r.text()
            self.assertIn('event: metrics', sse_text)
            self.assertIsInstance(self.upstream_calls[-1][1]['messages'][0]['content'], list)

            # Server-side chat session CRUD
            save_r = await client.post(
                '/api/chat/sessions',
                headers=api_headers,
                json={
                    'id': 'chat-test-1',
                    'title': 'Vision Test',
                    'serviceId': 'wb-stale',
                    'messages': [{'role': 'user', 'content': 'Hi', 'images': ['data:image/png;base64,AAAA']}],
                },
            )
            self.assertEqual(save_r.status, 200)
            list_r = await client.get('/api/chat/sessions', headers={'Host': self.host_hdr})
            sessions = (await list_r.json())['sessions']
            self.assertEqual(len(sessions), 1)
            self.assertEqual(sessions[0]['title'], 'Vision Test')

            del_r = await client.delete('/api/chat/sessions/chat-test-1', headers=api_headers)
            self.assertEqual(del_r.status, 200)
            self.assertTrue((await del_r.json())['deleted'])

            # Force-dismiss stale service locally
            dis_r = await client.post('/api/services/dismiss', headers=api_headers, json={'id': 'wb-stale'})
            self.assertEqual(dis_r.status, 200)
            self.assertTrue((await dis_r.json())['dismissed'])
            st_after = await (await client.get('/api/state', headers={'Host': self.host_hdr})).json()
            self.assertEqual(st_after['gateway']['active_count'], 0)

    async def test_service_chat_retries_stale_socket_and_clamps_32k_max_tokens(self):
        from aiohttp import ServerDisconnectedError
        import app as backend_app
        from routes import gateway_v1

        self.assertTrue(gateway_v1._is_ephemeral_tunnel_url('https://abc.run.pinggy-free.link/v1/chat/completions'))
        self.assertTrue(gateway_v1._is_ephemeral_tunnel_url('https://demo.trycloudflare.com/v1'))
        self.assertFalse(gateway_v1._is_ephemeral_tunnel_url('http://127.0.0.1:18192/v1'))

        app = self._build_app({
            'wb-pinggy-sim': {
                'id': 'wb-pinggy-sim',
                'kind': 'language',
                'title': 'NemoChonk 95B',
                'machine': 'colab-a100',
                'status': 'ready',
                'base_url': self.ok_base,
                'model': 'nemochonk-live',
                'context': 16384,
                'key': 'sk-pinggy-sim',
                'client_model_id': 'nemochonk-95b-test',
            },
        })
        async with TestClient(TestServer(app)) as client:
            st = await (await client.get('/api/state', headers={'Host': self.host_hdr})).json()
            csrf = st['csrf']
            api_headers = {'Host': self.host_hdr, 'Origin': self.origin, 'X-Workbench-Token': csrf}

            real_http = app[backend_app.HTTP_LOCAL_CLIENT_KEY]
            orig_post = real_http.post
            post_attempts = []

            class _FlakyPostCM:
                def __init__(self, idx, args, kwargs):
                    self._idx = idx
                    self._args = args
                    self._kwargs = kwargs
                    self._inner = None

                async def __aenter__(self):
                    if self._idx == 0:
                        raise ServerDisconnectedError('Simulated closed Pinggy keep-alive socket')
                    self._inner = orig_post(*self._args, **self._kwargs)
                    return await self._inner.__aenter__()

                async def __aexit__(self, *exc):
                    if self._inner is not None:
                        return await self._inner.__aexit__(*exc)
                    return False

            def flaky_post(*args, **kwargs):
                idx = len(post_attempts)
                post_attempts.append((idx, dict(kwargs.get('headers') or {})))
                return _FlakyPostCM(idx, args, kwargs)

            real_http.post = flaky_post
            try:
                chat_r = await client.post(
                    '/api/services/chat',
                    headers=api_headers,
                    json={
                        'service_id': 'wb-pinggy-sim',
                        'max_tokens': 32768,
                        'messages': [{'role': 'user', 'content': 'Second turn after idle tunnel'}],
                    },
                )
            finally:
                real_http.post = orig_post

            self.assertEqual(chat_r.status, 200)
            sse_text = await chat_r.text()
            self.assertIn('event: metrics', sse_text)
            # First attempt failed with stale socket; second attempt retried automatically with Connection: close
            self.assertEqual(len(post_attempts), 2)
            self.assertEqual(post_attempts[1][1].get('Connection'), 'close')
            # Requested 32768 clamped safely against context=16384 -> 16384 - 512 = 15872
            self.assertEqual(self.upstream_calls[-1][1]['max_tokens'], 15872)


class KaggleLlamaDualT4Tests(unittest.TestCase):
    def test_kaggle_llama_dual_t4_and_qwen4_35b_128k_admission(self):
        import ast
        from compute import kaggle as compute_kaggle
        import model_catalog

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            private = root / 'private'
            private.mkdir(parents=True, exist_ok=True)
            entry = {
                'model': {
                    'id': 'hf-qwen4-35b-a3b-q4-k-m-test',
                    'name': 'Qwen4-35B-A3B · Q4_K_M',
                    'alias': 'hf/hf-qwen4-35b-a3b-q4-k-m-test:q4_k_m',
                    'family': 'Qwen',
                    'params': 35,
                    'uses': ['通用', '自定义HF'],
                    'contexts': [4096, 8192, 16384, 32768, 65536, 131072],
                    'default_context': 8192,
                    'max_context': 131072,
                    'min_vram_gib': 41,
                    'download_gib': 32.77,
                    'kind': 'language',
                    'status': 'candidate',
                    'custom': True,
                    'quant': 'Q4_K_M',
                    'hybrid_offload': True,
                    'source': 'unsloth/Qwen4-35B-A3B-GGUF',
                    'source_url': 'https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF',
                    'description': 'Qwen4-35B-A3B Q4_K_M test entry',
                    'evidence': 'test',
                },
                'manifest': {
                    'repository': 'unsloth/Qwen4-35B-A3B-GGUF',
                    'revision': 'a' * 40,
                    'filename': 'UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',
                    'bytes': int(32.77 * (1024 ** 3)),
                    'sha256': 'b' * 64,
                },
                'ports': [],
            }
            (private / 'custom-models.json').write_text(json.dumps([entry]), encoding='utf8')
            cfg = _make_config(root)

            pub = model_catalog.public(cfg)
            kaggle_prov = next(p for p in pub['providers'] if p['id'] == 'kaggle')
            self.assertIn('hf-qwen4-35b-a3b-q4-k-m-test', kaggle_prov['models'])

            src = compute_kaggle.kaggle_llama_service_source(
                'sk-kaggle-test',
                {'provider': 'kaggle', 'model': 'hf-qwen4-35b-a3b-q4-k-m-test', 'context': 131072},
                config=cfg,
            )
            tree = ast.parse(src)
            compile(tree, 'kaggle-llama-worker', 'exec')
            self.assertIn('/tmp/aetherhub-models', src)
            self.assertIn('--tensor-split', src)
            self.assertIn('CONTEXT = 131072', src)
            self.assertIn('q4_0', src)
            self.assertIn('/v1/workbench/shutdown', src)

    def test_kaggle_strata_preset_catalog_and_worker_generation(self):
        import ast
        from compute import kaggle as compute_kaggle
        import model_catalog

        model_catalog.validate_catalog()
        pub = model_catalog.public()
        kaggle_prov = next(p for p in pub['providers'] if p['id'] == 'kaggle')
        self.assertIn('qwen4-35b-strata-balanced', kaggle_prov['models'])
        self.assertIn('qwen4-35b-strata-compact', kaggle_prov['models'])

        src = compute_kaggle.kaggle_strata_service_source(
            'sk-strata-test',
            {'provider': 'kaggle', 'model': 'qwen4-35b-strata-balanced', 'context': 131072},
        )
        tree = ast.parse(src)
        compile(tree, 'kaggle-strata-worker', 'exec')
        self.assertIn('Qwen4-35B-A3B-Balanced.strata', src)
        self.assertIn("input_root.rglob('*.strata')", src)
        self.assertIn('STRATA_PF_FUSED_SM75', src)
        self.assertIn('--ple-io', src)
        self.assertIn('CONTEXT = 131072', src)
        self.assertIn('/v1/workbench/shutdown', src)


class GatewayStreamAndStatusParsingTests(unittest.IsolatedAsyncioTestCase):
    async def test_iter_sse_lines_handles_lines_over_64kb(self):
        from routes.gateway_v1 import iter_sse_lines

        big_payload = b'data: ' + (b'x' * 90000) + b'\n' + b'data: [DONE]\n'

        class FakeStream:
            async def iter_any(self):
                for i in range(0, len(big_payload), 4096):
                    yield big_payload[i:i + 4096]

        lines = [line async for line in iter_sse_lines(FakeStream())]
        self.assertEqual(len(lines), 2)
        self.assertGreater(len(lines[0]), 90000)
        self.assertEqual(lines[1], b'data: [DONE]\n')

    def test_providers_parses_workbench_status_into_download_stage_update(self):
        import providers

        line = (
            'WORKBENCH_STATUS={"stage": "downloading_model", "completed": 1073741824, '
            '"total": 2147483648, "bytes_per_second": 52428800, "source": "aria2c:huggingface.co"}'
        )
        upd = providers._parse_workbench_status_line(line)
        self.assertIsNotNone(upd)
        self.assertIn('50.0%', upd.message)
        self.assertIsInstance(upd.download, dict)
        self.assertEqual(upd.download['completed_bytes'], 1073741824)
        self.assertEqual(upd.download['total_bytes'], 2147483648)


if __name__ == '__main__':
    unittest.main()
