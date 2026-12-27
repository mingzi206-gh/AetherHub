"""Unit and integration tests for Route 1 Agent Gateway capabilities:
- Context Guard (dynamic max_tokens clamp, high-watermark batch GC, tool-pair safety, hard overflow error)
- StreamLoopGuard repetition circuit breaker
- OpenAI Responses API (/v1/responses, non-stream + streaming SSE + function_call)
- Anthropic upgrades (/v1/messages/count_tokens, adaptive thinking, tool_choice=none, image tool_result, usage)
- Unknown-model smart fallback routing (main/fast) via /api/gateway/settings
- Tool-calling smoke probe (/api/services/test-tools)
- vLLM automatic --tool-call-parser flags
"""
import json
from pathlib import Path
import tempfile
import unittest

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import app as web_app
from engines import vllm as vllm_engine
import jobs
from routes import anthropic_compat, context_guard, responses_compat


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


def _seed_services(root: Path, services: dict):
    private = root / 'private'
    private.mkdir(parents=True, exist_ok=True)
    payload = {
        'machines': {},
        'batches': {},
        'services': services,
        'aliases': {},
        'gateway_key': 'sk-ah-' + 'agent-route1-test-key',
    }
    (private / 'deployments.json').write_text(json.dumps(payload), encoding='utf8')


class ContextGuardUnitTests(unittest.TestCase):
    def test_below_watermark_preserves_messages_and_clamps_max_tokens(self):
        payload = {
            'model': 'demo',
            'messages': [
                {'role': 'system', 'content': 'You are a helpful coding assistant.'},
                {'role': 'user', 'content': 'Explain Python generators.'},
            ],
            'max_tokens': 32768,
        }
        guarded, report = context_guard.apply_context_guard(payload, context_limit=8192)
        self.assertIsNone(report['overflow_error'])
        self.assertEqual(guarded['messages'], payload['messages'])
        self.assertIsNotNone(report['clamped_max_tokens'])
        self.assertLess(guarded['max_tokens'], 8192)
        self.assertEqual(report['dropped_turns'], 0)

    def test_high_watermark_reclaims_thinking_old_tools_and_keeps_active_tool(self):
        old_tool_blob = 'LOG_LINE_0123456789\n' * 600  # ~12,000 chars
        latest_tool_blob = 'LATEST_OUTPUT_KEEP_ME_' + ('x' * 500)
        payload = {
            'model': 'demo',
            'messages': [
                {'role': 'system', 'content': 'System instructions for coding agent.'},
                {'role': 'user', 'content': 'Fix the build error in module A.'},
                {
                    'role': 'assistant',
                    'reasoning_content': 'long thought ' * 400,
                    'content': '<think>hidden thought</think>Running check.',
                    'tool_calls': [{'id': 'call_1', 'type': 'function', 'function': {'name': 'run', 'arguments': '{}'}}],
                },
                {'role': 'tool', 'tool_call_id': 'call_1', 'content': old_tool_blob},
                {
                    'role': 'assistant',
                    'content': 'Reading target file.',
                    'tool_calls': [{'id': 'call_2', 'type': 'function', 'function': {'name': 'read', 'arguments': '{}'}}],
                },
                {'role': 'tool', 'tool_call_id': 'call_2', 'content': latest_tool_blob},
            ],
            'max_tokens': 4096,
        }
        guarded, report = context_guard.apply_context_guard(
            payload,
            context_limit=4096,
            settings={'context_guard_mode': 'safe'},
        )
        self.assertIsNone(report['overflow_error'])
        self.assertGreaterEqual(report['trimmed_thinking'], 1)
        self.assertGreaterEqual(report['folded_tool_results'], 1)
        # Active latest tool result MUST remain intact.
        self.assertEqual(guarded['messages'][-1]['content'], latest_tool_blob)
        # No orphaned tool messages without preceding assistant tool_calls.
        for idx, msg in enumerate(guarded['messages']):
            if msg.get('role') == 'tool':
                self.assertGreater(idx, 0)
                prev = guarded['messages'][idx - 1]
                self.assertTrue(
                    prev.get('role') == 'tool'
                    or (prev.get('role') == 'assistant' and bool(prev.get('tool_calls')))
                )

    def test_irreducible_system_prompt_returns_explicit_overflow_error(self):
        huge_system = 'RULE: ' + ('Never break invariants. ' * 2500)
        payload = {
            'model': 'demo',
            'messages': [
                {'role': 'system', 'content': huge_system},
                {'role': 'user', 'content': 'Hi'},
            ],
        }
        guarded, report = context_guard.apply_context_guard(payload, context_limit=4096)
        self.assertIsNotNone(report['overflow_error'])
        self.assertIn('4,096', report['overflow_error'])
        # System prompt must NOT be silently truncated.
        self.assertEqual(guarded['messages'][0]['content'], huge_system)

    def test_tool_schema_compaction_under_pressure_preserves_parameters(self):
        verbose_tools = [
            {
                'type': 'function',
                'function': {
                    'name': f'tool_{i}',
                    'description': f'Tool {i} description. ' + ('Extra verbose documentation example text. ' * 25),
                    'parameters': {
                        'type': 'object',
                        'properties': {
                            'path': {'type': 'string', 'description': 'File path ' + ('detail ' * 30)},
                        },
                        'required': ['path'],
                    },
                },
            }
            for i in range(12)
        ]
        payload = {
            'model': 'demo',
            'messages': [
                {'role': 'system', 'content': 'Agent system.'},
                {'role': 'user', 'content': 'Inspect repo.'},
            ],
            'tools': verbose_tools,
        }
        guarded, report = context_guard.apply_context_guard(
            payload,
            context_limit=4096,
            settings={'context_guard_mode': 'safe', 'compact_tools_on_pressure': True},
        )
        # Safe mode must never mutate tools mid-conversation (preserves KV cache from token 0).
        self.assertFalse(report['compacted_tools'])
        self.assertEqual(guarded['tools'], verbose_tools)
        compacted, did_compact = context_guard._compact_tools_schema(verbose_tools)
        self.assertTrue(did_compact)
        self.assertEqual(len(compacted), 12)
        for idx, item in enumerate(compacted):
            self.assertEqual(item['function']['name'], f'tool_{idx}')
            self.assertEqual(item['function']['parameters']['required'], ['path'])
            self.assertEqual(item['function']['parameters']['properties']['path']['type'], 'string')

    def test_stream_loop_guard_catches_repetition_without_false_positive(self):
        guard = context_guard.StreamLoopGuard(enabled=True)
        self.assertFalse(guard.feed('def hello(name: str) -> str:\n    return f"Hello {name}"\n'))
        self.assertFalse(guard.feed('for i in range(10):\n    print(i * i)\n'))
        chunk = 'const brokenLoopLine = repeatForever(1234567890);\n'  # 50 chars
        tripped = False
        for _ in range(7):
            if guard.feed(chunk):
                tripped = True
                break
        self.assertTrue(tripped)
        self.assertTrue(guard.triggered)

    def test_vllm_tool_call_parser_injection(self):
        qwen_args = vllm_engine.build_vllm_cli_args(
            python_exe='python',
            repository='Qwen/Qwen3-32B-FP8',
            revision=None,
            alias='qwen3-32b',
            port=18100,
            api_key='sk-test',
            context=65536,
        )
        self.assertIn('--enable-auto-tool-choice', qwen_args)
        self.assertIn('hermes', qwen_args)

        llama_args = vllm_engine.build_vllm_cli_args(
            python_exe='python',
            repository='meta-llama/Llama-3.3-70B-Instruct',
            revision=None,
            alias='llama3',
            port=18101,
            api_key='sk-test',
            context=32768,
        )
        self.assertIn('llama3_json', llama_args)

        embed_args = vllm_engine.build_vllm_cli_args(
            python_exe='python',
            repository='Qwen/Qwen3-Embedding-8B',
            revision=None,
            alias='qwen-embed',
            port=18102,
            api_key='sk-test',
            context=8192,
            task='embedding',
        )
        self.assertNotIn('--enable-auto-tool-choice', embed_args)


class AgentGatewayIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.origin = 'http://127.0.0.1:18090'
        self.host_hdr = '127.0.0.1:18090'
        self.upstream_calls = []

        async def mock_chat(request):
            route_tag = request.match_info['tag']
            body = await request.json()
            self.upstream_calls.append((route_tag, body))

            if route_tag == 'plain_no_tools':
                return web.json_response({
                    'id': 'chatcmpl-plain',
                    'object': 'chat.completion',
                    'model': body.get('model'),
                    'choices': [{
                        'index': 0,
                        'finish_reason': 'stop',
                        'message': {'role': 'assistant', 'content': 'Beijing is sunny.'},
                    }],
                    'usage': {'prompt_tokens': 25, 'completion_tokens': 5},
                })

            if body.get('stream'):
                resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
                await resp.prepare(request)
                if route_tag == 'loop_stream':
                    rep = 'REPEATED_BLOCK_LINE_ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789\n'
                    for _ in range(12):
                        await resp.write(f'data: {json.dumps({"choices": [{"delta": {"content": rep}}]})}\n\n'.encode('utf8'))
                    await resp.write(b'data: [DONE]\n\n')
                    await resp.write_eof()
                    return resp

                chunks = [
                    {'choices': [{'delta': {'reasoning_content': 'checking weather'}}]},
                    {'choices': [{'delta': {'content': 'Sure, '}}]},
                    {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'call_w1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city":'}}]}}]},
                    {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '"Beijing"}'}}]}, 'finish_reason': 'tool_calls'}]},
                    {'choices': [], 'usage': {'prompt_tokens': 42, 'completion_tokens': 19}},
                ]
                for c in chunks:
                    await resp.write(f'data: {json.dumps(c)}\n\n'.encode('utf8'))
                await resp.write(b'data: [DONE]\n\n')
                await resp.write_eof()
                return resp

            has_tools = bool(body.get('tools'))
            if has_tools:
                msg = {
                    'role': 'assistant',
                    'reasoning_content': 'need tool',
                    'content': '',
                    'tool_calls': [{
                        'id': 'call_weather_1',
                        'type': 'function',
                        'function': {'name': 'get_weather', 'arguments': '{"city":"Beijing"}'},
                    }],
                }
                fin = 'tool_calls'
            else:
                msg = {'role': 'assistant', 'content': f'reply from {route_tag}'}
                fin = 'stop'

            return web.json_response({
                'id': 'chatcmpl-ok',
                'object': 'chat.completion',
                'model': body.get('model'),
                'choices': [{'index': 0, 'finish_reason': fin, 'message': msg}],
                'usage': {'prompt_tokens': 30, 'completion_tokens': 11},
            })

        upstream_app = web.Application()
        upstream_app.router.add_post('/{tag}/chat/completions', mock_chat)
        self.upstream_server = TestServer(upstream_app)
        await self.upstream_server.start_server()
        base = str(self.upstream_server.make_url('')).rstrip('/')

        _seed_services(self.root, {
            'svc-main': {
                'id': 'svc-main',
                'kind': 'language',
                'status': 'ready',
                'title': 'Muse 30B Main',
                'machine': 'radeon',
                'context': 65536,
                'client_model_id': 'muse-30b-main',
                'model': 'muse-30b',
                'base_url': f'{base}/main',
                'api_key': 'up-main',
            },
            'svc-fast': {
                'id': 'svc-fast',
                'kind': 'language',
                'status': 'ready',
                'title': 'Qwen 4B Fast',
                'machine': 'local-gpu',
                'context': 8192,
                'client_model_id': 'qwen-4b-fast',
                'model': 'qwen-4b',
                'base_url': f'{base}/fast',
                'api_key': 'up-fast',
            },
            'svc-plain': {
                'id': 'svc-plain',
                'kind': 'language',
                'status': 'ready',
                'title': 'Plain Chat Model',
                'machine': 'local-gpu',
                'context': 8192,
                'client_model_id': 'plain-chat',
                'model': 'plain-chat',
                'base_url': f'{base}/plain_no_tools',
                'api_key': 'up-plain',
            },
            'svc-loop': {
                'id': 'svc-loop',
                'kind': 'language',
                'status': 'ready',
                'title': 'Looping Model',
                'machine': 'local-gpu',
                'context': 8192,
                'client_model_id': 'loop-model',
                'model': 'loop-model',
                'base_url': f'{base}/loop_stream',
                'api_key': 'up-loop',
            },
        })

        cfg = _make_config(self.root)
        mgr = jobs.JobManager(self.root, cfg)
        self.app = web_app.create_app(cfg, mgr)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()

        st = await self.client.get('/api/state', headers={'Host': self.host_hdr})
        self.state_json = await st.json()
        self.csrf = self.state_json['csrf']
        self.api_headers = {
            'Host': self.host_hdr,
            'Origin': self.origin,
            'X-Workbench-Token': self.csrf,
        }
        self.master_key = 'sk-ah-' + 'agent-route1-test-key'
        self.gw_headers = {
            'Host': self.host_hdr,
            'Authorization': 'Bearer ' + self.master_key,
        }

    async def asyncTearDown(self):
        await self.client.close()
        await self.upstream_server.close()
        self._tmp.cleanup()

    async def test_openai_responses_non_stream_and_stream(self):
        # Non-stream with flat Responses tool schema and function_call_output history
        r = await self.client.post(
            '/v1/responses',
            headers=self.gw_headers,
            json={
                'model': 'muse-30b-main',
                'instructions': 'You are Codex.',
                'input': [
                    {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Check Beijing weather'}]},
                    {'type': 'function_call', 'call_id': 'call_prev', 'name': 'ls', 'arguments': '{}'},
                    {'type': 'function_call_output', 'call_id': 'call_prev', 'output': 'README.md'},
                ],
                'tools': [{
                    'type': 'function',
                    'name': 'get_weather',
                    'description': 'Weather lookup',
                    'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}},
                }],
                'max_output_tokens': 1024,
            },
        )
        self.assertEqual(r.status, 200)
        body = await r.json()
        self.assertEqual(body['object'], 'response')
        self.assertEqual(body['status'], 'completed')
        self.assertEqual(body['model'], 'muse-30b-main')
        types = [item['type'] for item in body['output']]
        self.assertIn('reasoning', types)
        self.assertIn('function_call', types)
        fc = next(item for item in body['output'] if item['type'] == 'function_call')
        self.assertEqual(fc['name'], 'get_weather')
        self.assertEqual(fc['call_id'], 'call_weather_1')

        # Streaming Responses SSE lifecycle
        rs = await self.client.post(
            '/v1/responses',
            headers=self.gw_headers,
            json={
                'model': 'muse-30b-main',
                'input': 'Check Beijing weather',
                'stream': True,
            },
        )
        self.assertEqual(rs.status, 200)
        sse_text = await rs.text()
        self.assertIn('event: response.created', sse_text)
        self.assertIn('event: response.output_text.delta', sse_text)
        self.assertIn('event: response.function_call_arguments.delta', sse_text)
        self.assertIn('event: response.completed', sse_text)
        self.assertIn('"input_tokens": 42', sse_text)

    async def test_anthropic_count_tokens_and_streaming_usage_and_image_tool_result(self):
        # /v1/messages/count_tokens
        rc = await self.client.post(
            '/v1/messages/count_tokens',
            headers={'Host': self.host_hdr, 'x-api-key': self.master_key},
            json={
                'model': 'muse-30b-main',
                'system': 'You are Claude Code.',
                'messages': [{'role': 'user', 'content': '你好，请帮我分析仓库结构'}],
            },
        )
        self.assertEqual(rc.status, 200)
        ct = await rc.json()
        self.assertGreater(ct['input_tokens'], 10)

        # Verify request translation for adaptive thinking, tool_choice=none, and image inside tool_result
        oai_req = anthropic_compat.anthropic_to_openai_request(
            {
                'model': 'muse-30b-main',
                'stream': True,
                'thinking': {'type': 'adaptive'},
                'tool_choice': {'type': 'none'},
                'messages': [
                    {
                        'role': 'user',
                        'content': [
                            {
                                'type': 'tool_result',
                                'tool_use_id': 'toolu_1',
                                'content': [
                                    {'type': 'text', 'text': 'screenshot captured'},
                                    {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'AAAA'}},
                                ],
                            }
                        ],
                    }
                ],
            },
            'muse-30b',
        )
        self.assertEqual(oai_req['tool_choice'], 'none')
        self.assertEqual(oai_req['stream_options'], {'include_usage': True})
        self.assertEqual(oai_req['messages'][0]['role'], 'tool')
        self.assertEqual(oai_req['messages'][1]['role'], 'user')
        self.assertEqual(oai_req['messages'][1]['content'][0]['type'], 'image_url')

        # Live streaming /v1/messages returns real usage tokens
        rm = await self.client.post(
            '/v1/messages',
            headers={'Host': self.host_hdr, 'x-api-key': self.master_key},
            json={
                'model': 'muse-30b-main',
                'stream': True,
                'max_tokens': 512,
                'messages': [{'role': 'user', 'content': 'Check weather'}],
            },
        )
        self.assertEqual(rm.status, 200)
        sse = await rm.text()
        self.assertIn('event: message_start', sse)
        self.assertIn('event: message_delta', sse)
        self.assertIn('"input_tokens": 42', sse)
        self.assertIn('"output_tokens": 19', sse)

    async def test_unknown_model_fallback_routing_main_and_fast(self):
        # Default fallback_enabled=False -> unknown model returns 404
        r404 = await self.client.post(
            '/v1/messages',
            headers={'Host': self.host_hdr, 'x-api-key': self.master_key},
            json={'model': 'claude-haiku-4-5-20251001', 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        self.assertEqual(r404.status, 404)

        # Enable fallback_enabled with main & fast targets
        upd = await self.client.post(
            '/api/gateway/settings',
            headers=self.api_headers,
            json={
                'fallback_enabled': True,
                'fallback_main': 'muse-30b-main',
                'fallback_fast': 'qwen-4b-fast',
            },
        )
        self.assertEqual(upd.status, 200)
        self.assertTrue((await upd.json())['settings']['fallback_enabled'])

        # Haiku -> routed to fast service
        r_fast = await self.client.post(
            '/v1/messages',
            headers={'Host': self.host_hdr, 'x-api-key': self.master_key},
            json={'model': 'claude-haiku-4-5-20251001', 'messages': [{'role': 'user', 'content': 'title'}]},
        )
        self.assertEqual(r_fast.status, 200)
        self.assertIn('reply from fast', (await r_fast.json())['content'][0]['text'])

        # Sonnet -> routed to main service
        r_main = await self.client.post(
            '/v1/messages',
            headers={'Host': self.host_hdr, 'x-api-key': self.master_key},
            json={'model': 'claude-sonnet-4-5-20250929', 'messages': [{'role': 'user', 'content': 'code'}]},
        )
        self.assertEqual(r_main.status, 200)
        self.assertIn('reply from main', (await r_main.json())['content'][0]['text'])

    async def test_service_tool_calling_probe_and_stream_loop_breaker(self):
        p_ok = await self.client.post(
            '/api/services/test-tools',
            headers=self.api_headers,
            json={'service_id': 'svc-main'},
        )
        self.assertEqual(p_ok.status, 200)
        j_ok = await p_ok.json()
        self.assertTrue(j_ok['supported'])
        self.assertEqual(j_ok['tool_name'], 'get_weather')

        p_no = await self.client.post(
            '/api/services/test-tools',
            headers=self.api_headers,
            json={'service_id': 'svc-plain'},
        )
        self.assertEqual(p_no.status, 200)
        j_no = await p_no.json()
        self.assertTrue(j_no['ok'])
        self.assertFalse(j_no['supported'])

        # Streaming repetition loop should trip early with finish_reason=length
        rl = await self.client.post(
            '/v1/chat/completions',
            headers=self.gw_headers,
            json={'model': 'loop-model', 'stream': True, 'messages': [{'role': 'user', 'content': 'go'}]},
        )
        self.assertEqual(rl.status, 200)
        loop_sse = await rl.text()
        self.assertIn('"finish_reason": "length"', loop_sse)
        self.assertIn('data: [DONE]', loop_sse)


if __name__ == '__main__':
    unittest.main()
