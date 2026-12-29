"""Wave 2 runtime health, ContextGuard/StreamLoopGuard, traffic-as-heartbeat, Radeon bridge guard,
sliding-window LifecycleGuardian, app.py C16 auth hardening, and Radeon queue timeout/heartbeat tests.
"""
from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import app as web_app
from compute import radeon_reconciler
from compute import radeon_webapp_bridge as bridge_mod
import jobs
import lifecycle_guardian
import providers
from routes import context_guard, gateway_v1


def _make_config(root: Path, *, host: str = '127.0.0.1', port: int = 18090, admin_token: str = '') -> dict:
    cfg = {
        'host': host,
        'port': port,
        'workbench_root': str(root),
        'local_ollama_url': 'http://127.0.0.1:11434',
        'local_llama_url': '',
        'local_llama_server_path': '',
        'local_engine': 'auto',
    }
    if admin_token:
        cfg['admin_token'] = admin_token
    return cfg


def _seed_services(root: Path, services: dict, *, gateway_settings: dict | None = None):
    private = root / 'private'
    private.mkdir(parents=True, exist_ok=True)
    payload = {
        'machines': {},
        'batches': {},
        'services': services,
        'aliases': {},
        'gateway_settings': gateway_settings or {},
        'gateway_key': 'sk-ah-' + 'wave2-runtime-health-key',
    }
    (private / 'deployments.json').write_text(json.dumps(payload), encoding='utf8')


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += float(delta)
        return self.now


class C11ContextGuardAndLoopGuardUnitTests(unittest.TestCase):
    def setUp(self):
        context_guard.reset_session_anchors()

    def tearDown(self):
        context_guard.reset_session_anchors()

    def test_default_mode_is_clamp_only_preserves_history_and_clamps_max_tokens(self):
        self.assertEqual(context_guard.DEFAULT_GATEWAY_SETTINGS['context_guard_mode'], 'clamp_only')
        self.assertEqual(context_guard.normalize_gateway_settings({})['context_guard_mode'], 'clamp_only')

        # Build ~88% context occupancy (well over 85% safe watermark, still < 100% overflow)
        msgs = [{'role': 'system', 'content': 'Coding assistant system prompt.'}]
        for i in range(10):
            msgs.append({'role': 'user', 'content': f'Turn {i}: ' + ('analysis detail ' * 35)})
            msgs.append({'role': 'assistant', 'reasoning_content': 'think ' * 40, 'content': f'Reply {i}: ' + ('code ' * 35)})
        msgs.append({'role': 'user', 'content': 'Final question.'})

        est = context_guard.estimate_openai_request_tokens({'model': 'demo', 'messages': msgs})
        ctx_limit = int(est / 0.88)
        payload = {'model': 'demo', 'messages': msgs, 'max_tokens': 4096}

        guarded, report = context_guard.apply_context_guard(payload, context_limit=ctx_limit)
        self.assertEqual(report['mode'], 'clamp_only')
        self.assertIsNone(report['overflow_error'])
        # Default clamp_only MUST NOT rewrite history, strip thinking, fold tools, or drop turns!
        self.assertEqual(guarded['messages'], payload['messages'])
        self.assertEqual(report['trimmed_thinking'], 0)
        self.assertEqual(report['folded_tool_results'], 0)
        self.assertEqual(report['dropped_turns'], 0)
        self.assertIsNotNone(report['clamped_max_tokens'])
        self.assertEqual(report['initial_estimated_input'], est)
        self.assertEqual(report['untrimmed_estimated_input'], est)

    def test_safe_mode_omission_in_system_strict_alternation_and_atomic_tool_pairs(self):
        msgs = [{'role': 'system', 'content': 'Strict Jinja system instructions.'}]
        for i in range(12):
            msgs.append({'role': 'user', 'content': f'User step {i}: ' + ('requirement text ' * 65)})
            msgs.append({
                'role': 'assistant',
                'content': f'Calling tool {i}.',
                'tool_calls': [{'id': f'call_{i}', 'type': 'function', 'function': {'name': 'inspect', 'arguments': '{}'}}],
            })
            msgs.append({'role': 'tool', 'tool_call_id': f'call_{i}', 'content': f'Tool output {i}: ' + ('result ' * 65)})
        msgs.append({'role': 'user', 'content': 'Summarize what we found.'})

        payload = {'model': 'gemma-strict', 'messages': msgs, 'max_tokens': 2048}
        guarded, report = context_guard.apply_context_guard(
            payload,
            context_limit=4096,
            settings={'context_guard_mode': 'safe'},
        )
        self.assertIsNone(report['overflow_error'])
        self.assertGreater(report['dropped_turns'], 0)
        self.assertGreater(report['initial_estimated_input'], report['estimated_input'])

        out_msgs = guarded['messages']
        # 1) Omission notice MUST be merged into system (index 0), never injected as role='user'
        self.assertEqual(out_msgs[0]['role'], 'system')
        self.assertIn('已安全省略早期', out_msgs[0]['content'])
        self.assertNotIn('已安全省略早期', json.dumps(out_msgs[1:], ensure_ascii=False))

        # 2) First non-system message must be 'user', zero consecutive 'user', zero orphaned 'tool'
        non_sys = [m for m in out_msgs if m.get('role') != 'system']
        self.assertEqual(non_sys[0]['role'], 'user')
        for idx, m in enumerate(non_sys):
            if idx > 0:
                prev = non_sys[idx - 1]
                self.assertFalse(
                    prev['role'] == 'user' and m['role'] == 'user',
                    f'Found consecutive user messages at {idx - 1}/{idx}: {[x["role"] for x in non_sys]}',
                )
            if m['role'] == 'tool':
                self.assertGreater(idx, 0)
                prev = non_sys[idx - 1]
                self.assertTrue(
                    prev['role'] == 'tool' or (prev['role'] == 'assistant' and bool(prev.get('tool_calls'))),
                    f'Orphaned tool message at {idx}',
                )

        # 3) Also verify no-system-prompt input creates a leading system message for the notice
        no_sys_payload = {'model': 'gemma-strict', 'messages': msgs[1:], 'max_tokens': 2048}
        guarded_no_sys, report_no_sys = context_guard.apply_context_guard(
            no_sys_payload,
            context_limit=4096,
            settings={'context_guard_mode': 'safe'},
        )
        self.assertGreater(report_no_sys['dropped_turns'], 0)
        self.assertEqual(guarded_no_sys['messages'][0]['role'], 'system')
        self.assertIn('已安全省略早期', guarded_no_sys['messages'][0]['content'])
        self.assertEqual(guarded_no_sys['messages'][1]['role'], 'user')

        # 4) Verify single-user multi-step agent loop preserves U0 and drops assistant+tool atomically
        agent_msgs = [
            {'role': 'system', 'content': 'Agent system.'},
            {'role': 'user', 'content': 'Fix all failing tests across the codebase.'},
        ]
        for i in range(18):
            agent_msgs.append({
                'role': 'assistant',
                'content': f'Step {i}',
                'tool_calls': [{'id': f'tc_{i}', 'type': 'function', 'function': {'name': 'run', 'arguments': '{}'}}],
            })
            agent_msgs.append({'role': 'tool', 'tool_call_id': f'tc_{i}', 'content': f'Log {i}: ' + ('output ' * 120)})
        guarded_agent, report_agent = context_guard.apply_context_guard(
            {'model': 'qwen-agent', 'messages': agent_msgs},
            context_limit=4096,
            settings={'context_guard_mode': 'safe'},
        )
        self.assertGreater(report_agent['dropped_turns'], 0)
        self.assertEqual(guarded_agent['messages'][0]['role'], 'system')
        self.assertEqual(guarded_agent['messages'][1]['role'], 'user')
        self.assertIn('Fix all failing tests', guarded_agent['messages'][1]['content'])
        self.assertEqual(guarded_agent['messages'][2]['role'], 'assistant')

    def test_safe_mode_locks_session_anchor_for_kv_cache_prefix_stability(self):
        tools = [{
            'type': 'function',
            'function': {
                'name': 'read_file',
                'description': 'Read a file from repository. ' + ('Extra doc detail. ' * 20),
                'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']},
            },
        }]
        base_msgs = [{'role': 'system', 'content': 'KV cache test system.'}]
        for i in range(10):
            base_msgs.append({'role': 'user', 'content': f'Question {i}: ' + ('context payload ' * 35)})
            base_msgs.append({'role': 'assistant', 'content': f'Answer {i}: ' + ('explanation payload ' * 35)})
        base_msgs.append({'role': 'user', 'content': 'Current turn question.'})

        payload_turn_n = {'model': 'kv-model', 'messages': copy.deepcopy(base_msgs), 'tools': copy.deepcopy(tools)}
        g1, r1 = context_guard.apply_context_guard(
            payload_turn_n,
            context_limit=4096,
            settings={'context_guard_mode': 'safe', 'compact_tools_on_pressure': True},
        )
        self.assertGreater(r1['dropped_turns'], 0)
        self.assertFalse(r1['anchor_reused'])
        # Tools MUST NOT be rewritten mid-conversation.
        self.assertFalse(r1['compacted_tools'])
        self.assertEqual(g1['tools'], tools)

        # Next turn appends one small assistant + user exchange (anchored prompt still < 85% high watermark)
        next_msgs = copy.deepcopy(base_msgs) + [
            {'role': 'assistant', 'content': 'Short answer to current turn.'},
            {'role': 'user', 'content': 'Follow-up question.'},
        ]
        payload_turn_n1 = {'model': 'kv-model', 'messages': next_msgs, 'tools': copy.deepcopy(tools)}
        g2, r2 = context_guard.apply_context_guard(
            payload_turn_n1,
            context_limit=4096,
            settings={'context_guard_mode': 'safe', 'compact_tools_on_pressure': True},
        )
        self.assertTrue(r2['anchor_reused'])
        self.assertEqual(r2['dropped_turns'], r1['dropped_turns'])
        # Exact bit-for-bit prefix match across turns -> KV Cache HIT!
        self.assertEqual(g2['messages'][:len(g1['messages'])], g1['messages'])
        self.assertEqual(g2['messages'][-2:], next_msgs[-2:])
        self.assertEqual(g2['tools'], tools)

    def test_stream_loop_guard_catches_tool_arguments_and_ignores_markdown_borders(self):
        # 1) Markdown table borders should not false-trip prose feed
        prose_guard = context_guard.StreamLoopGuard(enabled=True)
        border = '| --- | --- | --- | --- | --- | --- | --- |\n'
        for _ in range(10):
            self.assertFalse(prose_guard.feed(border))
        self.assertFalse(prose_guard.triggered)

        # 2) Long repeating tool_calls.arguments JSON loop MUST trip
        tool_guard = context_guard.StreamLoopGuard(enabled=True)
        arg_rep = '{"path":"src/components/App.tsx","line":42,"mode":"read"},'
        tripped = False
        for _ in range(8):
            delta = {'tool_calls': [{'index': 0, 'function': {'arguments': arg_rep}}]}
            if tool_guard.feed_delta(delta):
                tripped = True
                break
        self.assertTrue(tripped)
        self.assertTrue(tool_guard.triggered)

        # 3) Short repeating JSON token loop (e.g. `null,` or `{"a":1},`) MUST trip
        short_guard = context_guard.StreamLoopGuard(enabled=True)
        tripped_short = False
        for _ in range(40):
            if short_guard.feed_tool_arguments('null,', slot=0):
                tripped_short = True
                break
        self.assertTrue(tripped_short)


class C11AndC12GatewayIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        context_guard.reset_session_anchors()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.host_hdr = '127.0.0.1:18090'
        self.master_key = 'sk-ah-' + 'wave2-runtime-health-key'
        self.gw_headers = {'Host': self.host_hdr, 'Authorization': 'Bearer ' + self.master_key}
        self.anth_headers = {'Host': self.host_hdr, 'x-api-key': self.master_key}
        self.seen_requests = []
        self.model_probe_hits = {'svc-safe': 0, 'svc-loop': 0}

        async def mock_models(request):
            tag = request.match_info['tag']
            if tag in self.model_probe_hits:
                self.model_probe_hits[tag] += 1
            return web.json_response({'object': 'list', 'data': [{'id': tag}]})

        async def mock_chat(request):
            tag = request.match_info['tag']
            body = await request.json()
            self.seen_requests.append((tag, body))

            if body.get('stream') and tag == 'svc-loop':
                resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
                await resp.prepare(request)
                await resp.write(
                    f'data: {json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_loop_1", "type": "function", "function": {"name": "edit_file", "arguments": "{"}}]}}]})}\n\n'.encode('utf8')
                )
                rep = '"repeat_key":"loop_value_0123456789_abcdef",'
                for _ in range(12):
                    await resp.write(
                        f'data: {json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": rep}}]}}]})}\n\n'.encode('utf8')
                    )
                await resp.write(b'data: [DONE]\n\n')
                await resp.write_eof()
                return resp

            if body.get('stream'):
                resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
                await resp.prepare(request)
                await resp.write(
                    f'data: {json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 1200, "completion_tokens": 5}})}\n\n'.encode('utf8')
                )
                await resp.write(b'data: [DONE]\n\n')
                await resp.write_eof()
                return resp

            return web.json_response({
                'id': 'chatcmpl-wave2',
                'object': 'chat.completion',
                'model': body.get('model'),
                'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'done'}}],
                'usage': {'prompt_tokens': 1200, 'completion_tokens': 7, 'total_tokens': 1207},
            })

        upstream_app = web.Application()
        upstream_app.router.add_get('/{tag}/models', mock_models)
        upstream_app.router.add_post('/{tag}/chat/completions', mock_chat)
        self.upstream = TestServer(upstream_app)
        await self.upstream.start_server()
        base = str(self.upstream.make_url('')).rstrip('/')

        _seed_services(
            self.root,
            {
                'svc-safe': {
                    'id': 'svc-safe',
                    'kind': 'language',
                    'status': 'ready',
                    'title': 'Safe Guard Node',
                    'machine': 'local-gpu',
                    'context': 4096,
                    'client_model_id': 'safe-node',
                    'model': 'safe-node',
                    'base_url': f'{base}/svc-safe',
                    'api_key': 'up-safe',
                },
                'svc-loop': {
                    'id': 'svc-loop',
                    'kind': 'language',
                    'status': 'ready',
                    'title': 'Tool Loop Node',
                    'machine': 'local-gpu',
                    'context': 8192,
                    'client_model_id': 'tool-loop-node',
                    'model': 'tool-loop-node',
                    'base_url': f'{base}/svc-loop',
                    'api_key': 'up-loop',
                },
            },
            gateway_settings={'context_guard_mode': 'safe', 'loop_guard_enabled': True},
        )

        cfg = _make_config(self.root)
        mgr = jobs.JobManager(self.root, cfg)
        with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
            self.app = web_app.create_app(cfg, mgr)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        await self.upstream.close()
        self._tmp.cleanup()
        context_guard.reset_session_anchors()

    async def test_untrimmed_tokens_exposed_in_headers_and_usage_across_endpoints(self):
        long_msgs = [{'role': 'system', 'content': 'System instructions.'}]
        for i in range(11):
            long_msgs.append({'role': 'user', 'content': f'Step {i}: ' + ('context detail ' * 55)})
            long_msgs.append({'role': 'assistant', 'content': f'Reply {i}: ' + ('reply detail ' * 55)})
        long_msgs.append({'role': 'user', 'content': 'Latest request.'})

        tools = [{
            'type': 'function',
            'function': {
                'name': 'search_code',
                'description': 'Search code. ' + ('Verbose docs. ' * 30),
                'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}, 'required': ['q']},
            },
        }]
        expected_untrimmed = context_guard.estimate_openai_request_tokens({
            'model': 'safe-node',
            'messages': long_msgs,
            'tools': tools,
        })
        self.assertGreater(expected_untrimmed, 3500)

        # 1) /v1/chat/completions non-stream
        r_oai = await self.client.post(
            '/v1/chat/completions',
            headers=self.gw_headers,
            json={'model': 'safe-node', 'messages': long_msgs, 'tools': tools, 'stream': False},
        )
        self.assertEqual(r_oai.status, 200)
        self.assertEqual(int(r_oai.headers['X-AetherHub-Estimated-Input-Tokens']), expected_untrimmed)
        self.assertIn('X-AetherHub-Trimmed-Input-Tokens', r_oai.headers)
        self.assertLess(int(r_oai.headers['X-AetherHub-Trimmed-Input-Tokens']), expected_untrimmed)
        body_oai = await r_oai.json()
        self.assertGreaterEqual(body_oai['usage']['prompt_tokens'], expected_untrimmed)
        # Upstream MUST have received unmodified tools
        self.assertEqual(self.seen_requests[-1][1]['tools'], tools)

        # 2) /v1/messages stream
        anth_msgs = [m for m in long_msgs if m['role'] != 'system']
        r_anth = await self.client.post(
            '/v1/messages',
            headers=self.anth_headers,
            json={'model': 'safe-node', 'system': 'System instructions.', 'messages': anth_msgs, 'max_tokens': 256, 'stream': True},
        )
        self.assertEqual(r_anth.status, 200)
        est_hdr = int(r_anth.headers['X-AetherHub-Estimated-Input-Tokens'])
        self.assertGreater(est_hdr, 3000)
        anth_sse = await r_anth.text()
        self.assertIn(f'"input_tokens": {est_hdr}', anth_sse)

        # 3) /v1/responses non-stream
        r_resp = await self.client.post(
            '/v1/responses',
            headers=self.gw_headers,
            json={'model': 'safe-node', 'instructions': 'System instructions.', 'input': anth_msgs},
        )
        self.assertEqual(r_resp.status, 200)
        resp_est = int(r_resp.headers['X-AetherHub-Estimated-Input-Tokens'])
        resp_body = await r_resp.json()
        self.assertGreaterEqual(resp_body['usage']['input_tokens'], resp_est)

    async def test_stream_loop_guard_trips_tool_arguments_loop_on_all_three_v1_streams(self):
        # 1) /v1/chat/completions
        r1 = await self.client.post(
            '/v1/chat/completions',
            headers=self.gw_headers,
            json={'model': 'tool-loop-node', 'stream': True, 'messages': [{'role': 'user', 'content': 'edit'}]},
        )
        self.assertEqual(r1.status, 200)
        t1 = await r1.text()
        self.assertIn('"finish_reason": "length"', t1)
        self.assertIn('data: [DONE]', t1)

        # 2) /v1/messages
        r2 = await self.client.post(
            '/v1/messages',
            headers=self.anth_headers,
            json={'model': 'tool-loop-node', 'stream': True, 'max_tokens': 512, 'messages': [{'role': 'user', 'content': 'edit'}]},
        )
        self.assertEqual(r2.status, 200)
        t2 = await r2.text()
        self.assertIn('"stop_reason": "max_tokens"', t2)
        self.assertIn('event: message_stop', t2)

        # 3) /v1/responses
        r3 = await self.client.post(
            '/v1/responses',
            headers=self.gw_headers,
            json={'model': 'tool-loop-node', 'stream': True, 'input': 'edit'},
        )
        self.assertEqual(r3.status, 200)
        t3 = await r3.text()
        self.assertIn('event: response.incomplete', t3)

    async def test_traffic_as_heartbeat_skips_probe_for_inflight_and_recent_200(self):
        # Create a dedicated app instance without background 8s refresh_loop timer for deterministic counts
        cfg = _make_config(self.root)
        mgr = jobs.JobManager(self.root, cfg)
        with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '0'}):
            probe_app = web_app.create_app(cfg, mgr)
        hb = probe_app[gateway_v1.TRAFFIC_HEARTBEAT_KEY]
        self.model_probe_hits['svc-safe'] = 0
        self.model_probe_hits['svc-loop'] = 0

        # Mark svc-safe as inflight and svc-loop as having returned 200 at t=500.0
        hb.begin('svc-safe')
        hb.record_ok('svc-loop', now_mono=500.0)
        try:
            with mock.patch('compute.local.inspect_local', return_value={}), \
                    mock.patch('compute.colab.ping_paid_colab_keepalive', return_value=[]):
                # At t=510.0 (10s <= 15s): BOTH svc-safe (inflight) and svc-loop (recent_200) MUST skip /v1/models!
                await probe_app[web_app.REFRESH_ONCE_KEY](now_mono=510.0)
                self.assertEqual(self.model_probe_hits['svc-safe'], 0)
                self.assertEqual(self.model_probe_hits['svc-loop'], 0)

                # End inflight on svc-safe and advance past 15s (t=520.0): BOTH MUST be probed again!
                hb.end('svc-safe')
                await probe_app[web_app.REFRESH_ONCE_KEY](now_mono=520.0)
                self.assertEqual(self.model_probe_hits['svc-safe'], 1)
                self.assertEqual(self.model_probe_hits['svc-loop'], 1)
        finally:
            if hb.inflight_count('svc-safe') > 0:
                hb.end('svc-safe')
            probe_app[web_app.RECONCILER_KEY].shutdown(wait=False)


class C12ProvidersBridgeAndGuardianTests(unittest.IsolatedAsyncioTestCase):
    def test_providers_probe_closes_every_session_and_honors_skip_service_ids(self):
        created_sessions = []

        class _TrackedResp:
            def __init__(self, status_code=200, payload=None):
                self.status_code = status_code
                self._payload = payload or {}
                self.closed = False

            def json(self):
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                self.closed = True
                return False

        class _TrackedSession:
            def __init__(self):
                self.entered = False
                self.exited = False
                self.urls = []

            def get(self, url, **kwargs):
                self.urls.append(url)
                if 'system_stats' in url:
                    return _TrackedResp(200, {'devices': [{'name': 'gpu0'}]})
                return _TrackedResp(200, {'data': []})

            def __enter__(self):
                self.entered = True
                return self

            def __exit__(self, exc_type, exc, tb):
                self.exited = True
                return False

        def _factory():
            s = _TrackedSession()
            created_sessions.append(s)
            return s

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _seed_services(root, {
                'svc-probe-me': {
                    'id': 'svc-probe-me',
                    'kind': 'language',
                    'status': 'ready',
                    'base_url': 'http://127.0.0.1:19991/v1',
                },
                'svc-skip-me': {
                    'id': 'svc-skip-me',
                    'kind': 'language',
                    'status': 'ready',
                    'base_url': 'http://127.0.0.1:19992/v1',
                },
            })
            with mock.patch.object(providers, 'session', side_effect=_factory):
                res = providers.probe({'workbench_root': str(root)}, skip_service_ids={'svc-skip-me'})

        self.assertIn('svc-probe-me', res)
        self.assertTrue(res['svc-probe-me']['ready'])
        self.assertNotIn('svc-skip-me', res)
        self.assertEqual(len(created_sessions), 2)  # ComfyUI + svc-probe-me only
        for sess in created_sessions:
            self.assertTrue(sess.entered)
            self.assertTrue(sess.exited)
        all_urls = [u for s in created_sessions for u in s.urls]
        self.assertFalse(any('19992' in u for u in all_urls))

    async def test_radeon_bridge_protects_active_inference_stream_from_probe_disconnect_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / 'config.json'
            cfg_path.write_text('{}', encoding='utf8')
            auth_path = root / 'connection.json'
            auth_path.write_text('{}', encoding='utf8')

            relay = bridge_mod.Relay(auth_path, cfg_path, '/workspace/relay.py', 18081)

            class _MockWS:
                def __init__(self):
                    self.closed = False

                async def send_json(self, _payload):
                    return None

                async def close(self):
                    self.closed = True

            fake_ws = _MockWS()
            relay.ws = fake_ws

            async def _noop_connect():
                return None

            relay.connect = _noop_connect
            close_calls = 0
            orig_close = relay.close

            async def _counted_close():
                nonlocal close_calls
                close_calls += 1
                await orig_close()

            relay.close = _counted_close

            # Open an active non-probe inference stream
            stream_id, _ = await relay.open('http', is_probe=False, method='POST', path='/v1/chat/completions')
            self.assertTrue(relay.has_active_streams())

            # Multiple probe_disconnect and probe timeouts MUST NOT close the relay while stream is active!
            for _ in range(4):
                closed = await relay.record_timeout('probe_disconnect /v1/models', is_probe=True)
                self.assertFalse(closed)
                closed2 = await relay.record_timeout('GET /v1/models', is_probe=True)
                self.assertFalse(closed2)
            self.assertEqual(close_calls, 0)
            self.assertFalse(fake_ws.closed)

            # Once active stream finishes and no recent response activity exists, 2 genuine probe timeouts DO close zombie WS
            await relay.release(stream_id, 'cancel')
            self.assertFalse(relay.has_active_streams())
            relay.last_response_activity = 0.0
            self.assertFalse(await relay.record_timeout('GET /v1/models', is_probe=True))
            self.assertTrue(await relay.record_timeout('GET /v1/models', is_probe=True))
            self.assertEqual(close_calls, 1)
            self.assertTrue(fake_ws.closed)

    def test_lifecycle_guardian_5m_sliding_window_excludes_4xx_and_non_stream_ttft(self):
        svc = {'id': 'svc-rad', 'machine': 'radeon', 'started_at': 1000.0, 'session_ttl_sec': 43200}
        win = lifecycle_guardian.SlidingWindowTelemetry(window_sec=300)

        # 1) 4xx client errors must NOT degrade the upstream service
        for i in range(6):
            win.record('svc-rad', status=400, is_stream=False, ts=1010.0 + i)
        info_4xx = lifecycle_guardian.service_lifecycle_info(svc, now=1020.0, window_stats=win.summary('svc-rad', now=1020.0))
        self.assertEqual(info_4xx['state'], 'healthy')
        self.assertFalse(info_4xx['degraded'])
        self.assertEqual(info_4xx['window_server_errors'], 0)

        # 2) Non-streaming slow total latency (25s) must NOT impersonate streaming TTFT
        for i in range(5):
            win.record('svc-rad', status=200, ttft_ms=25000.0, is_stream=False, ts=1030.0 + i)
        info_non_stream = lifecycle_guardian.service_lifecycle_info(svc, now=1040.0, window_stats=win.summary('svc-rad', now=1040.0))
        self.assertEqual(info_non_stream['state'], 'healthy')
        self.assertEqual(info_non_stream['slow_ttft_streak'], 0)

        # 3) Single or double sporadic slow streaming TTFT must NOT trigger sticky degradation
        win.record('svc-rad', status=200, ttft_ms=22000.0, is_stream=True, ts=1050.0)
        win.record('svc-rad', status=200, ttft_ms=19000.0, is_stream=True, ts=1060.0)
        info_2slow = lifecycle_guardian.service_lifecycle_info(svc, now=1065.0, window_stats=win.summary('svc-rad', now=1065.0))
        self.assertFalse(info_2slow['degraded'])
        self.assertEqual(info_2slow['slow_ttft_streak'], 2)

        # 4) 3rd consecutive slow streaming TTFT within 5 minutes -> degraded!
        win.record('svc-rad', status=200, ttft_ms=18000.0, is_stream=True, ts=1070.0)
        info_3slow = lifecycle_guardian.service_lifecycle_info(svc, now=1075.0, window_stats=win.summary('svc-rad', now=1075.0))
        self.assertTrue(info_3slow['degraded'])
        self.assertEqual(info_3slow['state'], 'degraded')

        # 5) One fast streaming response immediately breaks streak -> healthy!
        win.record('svc-rad', status=200, ttft_ms=450.0, is_stream=True, ts=1080.0)
        info_recovered = lifecycle_guardian.service_lifecycle_info(svc, now=1085.0, window_stats=win.summary('svc-rad', now=1085.0))
        self.assertFalse(info_recovered['degraded'])
        self.assertEqual(info_recovered['state'], 'healthy')

        # 6) 5xx / network errors >= 50% (min 4 requests) degrade within 5m, then decay automatically after 5m!
        win2 = lifecycle_guardian.SlidingWindowTelemetry(window_sec=300)
        win2.record('svc-rad', status=200, is_stream=True, ttft_ms=300.0, ts=2000.0)
        win2.record('svc-rad', status=200, is_stream=True, ttft_ms=300.0, ts=2005.0)
        win2.record('svc-rad', status=502, is_stream=True, ts=2010.0)
        win2.record('svc-rad', status=502, network_error=True, is_stream=True, ts=2015.0)
        info_err = lifecycle_guardian.service_lifecycle_info(svc, now=2020.0, window_stats=win2.summary('svc-rad', now=2020.0))
        self.assertTrue(info_err['degraded'])
        self.assertEqual(info_err['window_server_errors'], 2)

        # After 5-minute window expires (t=2350 > 2015 + 300), node recovers automatically (no sticky degradation!)
        info_decayed = lifecycle_guardian.service_lifecycle_info(svc, now=2350.0, window_stats=win2.summary('svc-rad', now=2350.0))
        self.assertFalse(info_decayed['degraded'])
        self.assertEqual(info_decayed['state'], 'healthy')
        self.assertEqual(info_decayed['window_requests'], 0)


class C16AppControlPlaneHardeningTests(unittest.IsolatedAsyncioTestCase):
    async def test_origin_null_is_rejected_on_control_plane_and_vault(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root, host='127.0.0.1', port=18090)
            mgr = jobs.JobManager(root, cfg)
            with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
                app = web_app.create_app(cfg, mgr)
            async with TestClient(TestServer(app)) as client:
                st = await (await client.get('/api/state', headers={'Host': '127.0.0.1:18090'})).json()
                csrf = st['csrf']

                # Origin: null MUST be rejected (403) even with valid CSRF token
                r_null = await client.post(
                    '/api/gateway/settings',
                    headers={'Host': '127.0.0.1:18090', 'Origin': 'null', 'X-Workbench-Token': csrf},
                    json={'context_guard_mode': 'clamp_only'},
                )
                self.assertEqual(r_null.status, 403)

                # Origin: null MUST be rejected on /auth/vault/submit too
                r_vault_null = await client.post(
                    '/auth/vault/submit',
                    headers={'Host': '127.0.0.1:18090', 'Origin': 'null'},
                    json={},
                )
                self.assertEqual(r_vault_null.status, 403)

                # Legitimate loopback Origin continues to succeed
                r_ok = await client.post(
                    '/api/gateway/settings',
                    headers={'Host': '127.0.0.1:18090', 'Origin': 'http://127.0.0.1:18090', 'X-Workbench-Token': csrf},
                    json={'context_guard_mode': 'clamp_only'},
                )
                self.assertEqual(r_ok.status, 200)

    async def test_internal_shutdown_endpoint_enforces_loopback_csrf_and_triggers_hook(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root, host='127.0.0.1', port=18090)
            mgr = jobs.JobManager(root, cfg)
            with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
                app = web_app.create_app(cfg, mgr)
            hook_called = asyncio.Event()
            app[web_app.SHUTDOWN_HOOK_KEY] = hook_called.set

            async with TestClient(TestServer(app)) as client:
                st = await (await client.get('/api/state', headers={'Host': '127.0.0.1:18090'})).json()
                csrf = st['csrf']

                # Proxied request rejected with 403
                r_proxy = await client.post(
                    '/api/internal/shutdown',
                    headers={
                        'Host': '127.0.0.1:18090',
                        'Origin': 'http://127.0.0.1:18090',
                        'X-Workbench-Token': csrf,
                        'X-Forwarded-For': '203.0.113.9',
                    },
                    json={},
                )
                self.assertEqual(r_proxy.status, 403)
                self.assertFalse(hook_called.is_set())

                # Direct loopback request with Origin + CSRF succeeds and fires shutdown hook
                r_ok = await client.post(
                    '/api/internal/shutdown',
                    headers={
                        'Host': '127.0.0.1:18090',
                        'Origin': 'http://127.0.0.1:18090',
                        'X-Workbench-Token': csrf,
                    },
                    json={},
                )
                self.assertEqual(r_ok.status, 200)
                body = await r_ok.json()
                self.assertTrue(body['ok'])
                self.assertTrue(body['shutting_down'])
                await asyncio.wait_for(hook_called.wait(), timeout=2.0)

    async def test_auth_login_backoff_rate_limit_and_https_secure_cookie(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            admin_secret = 'ah-wave2-' + 'admin-secret-42'
            cfg = _make_config(root, host='0.0.0.0', port=18099, admin_token=admin_secret)
            mgr = jobs.JobManager(root, cfg)
            with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
                app = web_app.create_app(cfg, mgr)

            clock = _FakeClock(100.0)
            limiter = app[web_app.LOGIN_RATE_LIMITER_KEY]
            limiter.set_clock(clock)

            async with TestClient(TestServer(app)) as client:
                hdr_a = {'X-Forwarded-For': '203.0.113.10'}
                hdr_b = {'X-Forwarded-For': '203.0.113.20'}

                # 5 failed logins from client A -> 401 each, triggering 10s cooldown
                for _ in range(5):
                    r = await client.post('/api/auth/login', headers=hdr_a, json={'token': 'bad-token'})
                    self.assertEqual(r.status, 401)

                # 6th attempt during cooldown -> 429 with Retry-After (even if valid token supplied!)
                r_429 = await client.post('/api/auth/login', headers=hdr_a, json={'token': admin_secret})
                self.assertEqual(r_429.status, 429)
                self.assertIn('Retry-After', r_429.headers)
                self.assertGreaterEqual(int(r_429.headers['Retry-After']), 1)

                # Different client source B is NOT rate-limited by client A's failures
                r_b = await client.post('/api/auth/login', headers=hdr_b, json={'token': admin_secret})
                self.assertEqual(r_b.status, 200)
                set_cookie_http = r_b.headers.get('Set-Cookie', '')
                self.assertIn('aetherhub_admin=', set_cookie_http)
                self.assertIn('HttpOnly', set_cookie_http)
                self.assertNotIn('Secure', set_cookie_http)

                # Advance past 10s backoff -> 6th failure doubles backoff to 20s
                clock.advance(11.0)
                r_fail6 = await client.post('/api/auth/login', headers=hdr_a, json={'token': 'still-bad'})
                self.assertEqual(r_fail6.status, 401)
                r_429_2 = await client.post('/api/auth/login', headers=hdr_a, json={'token': admin_secret})
                self.assertEqual(r_429_2.status, 429)
                self.assertGreaterEqual(int(r_429_2.headers['Retry-After']), 20)

                # Reset clears cooldown immediately; login under X-Forwarded-Proto: https sets Secure cookie
                limiter.reset()
                r_https = await client.post(
                    '/api/auth/login',
                    headers={**hdr_a, 'X-Forwarded-Proto': 'https'},
                    json={'token': admin_secret},
                )
                self.assertEqual(r_https.status, 200)
                set_cookie_https = r_https.headers.get('Set-Cookie', '')
                self.assertIn('aetherhub_admin=', set_cookie_https)
                self.assertIn('HttpOnly', set_cookie_https)
                self.assertIn('Secure', set_cookie_https)


class RadeonQueueTimeoutAndHeartbeatTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = _make_config(self.root)
        self.mono = _FakeClock(1000.0)
        self.wall = _FakeClock(1_700_000_000.0)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_fake_delivery_and_manager(self, *, job_id: str = 'job-rad-q1'):
        class _Delivery:
            def __init__(self):
                self.lock = threading.RLock()
                self.saved = 0
                self.data = {
                    'services': {},
                    'gateway_settings': {},
                    'batches': {
                        'batch-q1': {
                            'id': 'batch-q1',
                            'rows': [
                                {
                                    'machine': 'radeon',
                                    'model': 'qwen3-32b',
                                    'title': 'Qwen3 32B',
                                    'state': 'running',
                                    'job': job_id,
                                    'message': 'Radeon Cloud 资源池暂满，等待空位…',
                                }
                            ],
                        }
                    },
                }

            def save(self):
                self.saved += 1

        class _FakeRun:
            def __init__(self, jid: str):
                self.cancel = threading.Event()
                self.value = {'id': jid, 'action': 'release_deploy', 'state': 'running', 'logs': []}

        class _Manager:
            def __init__(self, jid: str):
                self.lock = threading.RLock()
                self.stopped_jobs = []
                self.runs = {jid: _FakeRun(jid)}

            def stop(self, jid: str):
                self.stopped_jobs.append(jid)
                if jid in self.runs:
                    self.runs[jid].cancel.set()
                    self.runs[jid].value['state'] = 'cancelling'

            def recent(self):
                return [r.value for r in self.runs.values()]

            def blocks(self, _res):
                return False

        return _Delivery(), _Manager(job_id)

    def test_periodic_heartbeat_tracks_duration_polls_pool_capacity_and_clean_timeout(self):
        delivery, manager = self._make_fake_delivery_and_manager()
        broadcasts = []
        cancel_calls = []

        probe_fn = lambda _cfg: {
            'authenticated': True,
            'credits': 18.5,
            'unlimited_credits': False,
            'instance': {'status': 'not_found', 'ready': False, 'available_slots': 0},
            'queue': {'status': 'pool_full', 'queue_position': 48, 'queue_size': 50},
        }

        rec = radeon_reconciler.RadeonReconciler(
            self.cfg,
            delivery,
            manager,
            None,
            broadcast=lambda kind, payload=None: broadcasts.append((kind, payload)),
            rcc_probe_fn=probe_fn,
            rcc_cancel_fn=lambda cfg: cancel_calls.append(cfg) or {'destroyed': True},
            clock_mono=self.mono,
            clock_wall=self.wall,
            queue_timeout_sec=180.0,
            queue_heartbeat_interval_sec=60.0,
            queue_probe_interval_sec=30.0,
        )
        self.addCleanup(rec.shutdown)

        # Tick 1 (t=1000s): initial heartbeat emitted
        out1 = rec.tick({}, {})
        q1 = out1['queue_deployments']['batch-q1:0']
        self.assertEqual(q1['status'], 'waiting')
        self.assertEqual(q1['poll_count'], 1)
        self.assertEqual(q1['heartbeat_count'], 1)
        self.assertEqual(q1['elapsed_sec'], 0.0)
        self.assertEqual(q1['pool_status'], 'pool_full')
        self.assertEqual(q1['pool_available_slots'], 0)
        self.assertEqual(q1['queue_position'], 48)
        self.assertEqual(q1['queue_size'], 50)
        self.assertTrue(any(k == 'radeon_queue_heartbeat' for k, _ in broadcasts))

        # Tick 2 (t=1025s, < 60s): poll count increments, heartbeat NOT spammed
        self.mono.advance(25.0)
        self.wall.advance(25.0)
        hb_before = sum(1 for k, _ in broadcasts if k == 'radeon_queue_heartbeat')
        out2 = rec.tick({}, {})
        self.assertEqual(out2['queue_deployments']['batch-q1:0']['poll_count'], 2)
        self.assertEqual(out2['queue_deployments']['batch-q1:0']['heartbeat_count'], 1)
        self.assertEqual(sum(1 for k, _ in broadcasts if k == 'radeon_queue_heartbeat'), hb_before)

        # Tick 3 (t=1065s, >= 60s): 2nd periodic heartbeat emitted & logged to job/row
        self.mono.advance(40.0)
        self.wall.advance(40.0)
        out3 = rec.tick({}, {})
        q3 = out3['queue_deployments']['batch-q1:0']
        self.assertEqual(q3['poll_count'], 3)
        self.assertEqual(q3['heartbeat_count'], 2)
        self.assertEqual(q3['elapsed_sec'], 65.0)
        self.assertEqual(q3['remaining_sec'], 115.0)
        self.assertGreaterEqual(len(manager.runs['job-rad-q1'].value['logs']), 2)
        self.assertEqual(delivery.data['batches']['batch-q1']['rows'][0]['queue_progress']['heartbeat_count'], 2)

        # Tick 4 (t=1185s, elapsed=185s >= 180s timeout): clean teardown with explicit reason!
        self.mono.advance(120.0)
        self.wall.advance(120.0)
        out4 = rec.tick({}, {})
        q4 = out4['queue_deployments']['batch-q1:0']
        self.assertEqual(q4['status'], 'timed_out')
        self.assertIn('排队等待超时', q4['reason'])
        self.assertTrue(q4['local_cancelled'])
        self.assertEqual(manager.stopped_jobs, ['job-rad-q1'])
        self.assertTrue(manager.runs['job-rad-q1'].cancel.is_set())
        # Remote was not_found -> no needless remote delete call
        self.assertEqual(cancel_calls, [])

        row = delivery.data['batches']['batch-q1']['rows'][0]
        self.assertEqual(row['state'], 'attention')
        self.assertTrue(row['queue_timeout'])
        self.assertIn('排队等待超时', row['message'])
        self.assertTrue(any(a['kind'] == 'radeon_queue_timeout' for a in rec.alerts_snapshot()))
        self.assertTrue(any(k == 'radeon_queue_timeout' for k, _ in broadcasts))

        # Tick 5: timed-out row is already in 'attention', MUST NOT re-trigger
        self.mono.advance(10.0)
        out5 = rec.tick({}, {})
        self.assertEqual(out5['queue_deployments'], {})
        self.assertEqual(manager.stopped_jobs, ['job-rad-q1'])

    def test_timeout_cancels_remote_queued_reservation_and_gpu_allocation_clears_tracker(self):
        # Case A: remote instance stuck in 'allocating' at timeout -> withdraws remote queue reservation cleanly
        delivery_a, manager_a = self._make_fake_delivery_and_manager(job_id='job-rad-alloc')
        cancel_calls = []
        rec_a = radeon_reconciler.RadeonReconciler(
            self.cfg,
            delivery_a,
            manager_a,
            None,
            rcc_probe_fn=lambda _cfg: {
                'authenticated': True,
                'credits': 25.0,
                'unlimited_credits': False,
                'instance': {'status': 'allocating', 'ready': False},
                'queue': {'status': 'allocating', 'phase': 'waiting_for_gpu', 'queue_position': 12, 'queue_size': 50, 'gpu_allocated': False},
            },
            rcc_cancel_fn=lambda cfg: cancel_calls.append(cfg) or {'destroyed': True},
            clock_mono=self.mono,
            clock_wall=self.wall,
            queue_timeout_sec=120.0,
            queue_heartbeat_interval_sec=60.0,
        )
        self.addCleanup(rec_a.shutdown)

        rec_a.tick({}, {})
        self.mono.advance(125.0)
        self.wall.advance(125.0)
        res_a = rec_a.tick({}, {})['queue_deployments']['batch-q1:0']
        self.assertEqual(res_a['status'], 'timed_out')
        self.assertTrue(res_a['remote_cancelled'])
        self.assertEqual(len(cancel_calls), 1)

        # Case B: GPU becomes ready before timeout -> clears cleanly without cancelling
        delivery_b, manager_b = self._make_fake_delivery_and_manager(job_id='job-rad-ok')
        probes = [
            {'authenticated': True, 'credits': 25.0, 'instance': {'status': 'allocating', 'ready': False}, 'queue': {'status': 'allocating', 'queue_position': 2, 'queue_size': 50}},
            {'authenticated': True, 'credits': 25.0, 'instance': {'status': 'running', 'ready': True}, 'queue': {'status': 'running', 'gpu_allocated': True}},
        ]
        cancel_b = []
        mono_b = _FakeClock(2000.0)
        rec_b = radeon_reconciler.RadeonReconciler(
            self.cfg,
            delivery_b,
            manager_b,
            None,
            rcc_probe_fn=lambda _cfg: probes.pop(0) if len(probes) > 1 else probes[0],
            rcc_cancel_fn=lambda cfg: cancel_b.append(cfg) or {'destroyed': True},
            clock_mono=mono_b,
            clock_wall=self.wall,
            queue_timeout_sec=120.0,
            queue_probe_interval_sec=10.0,
        )
        self.addCleanup(rec_b.shutdown)

        r_wait = rec_b.tick({}, {})['queue_deployments']['batch-q1:0']
        self.assertEqual(r_wait['status'], 'waiting')
        mono_b.advance(15.0)
        r_alloc = rec_b.tick({}, {})['queue_deployments']['batch-q1:0']
        self.assertEqual(r_alloc['status'], 'allocated')
        self.assertEqual(manager_b.stopped_jobs, [])
        self.assertEqual(cancel_b, [])

        # Verify optional radeon_queue_timeout_sec flows through normalize_gateway_settings (clamped to 60..86400)
        self.assertNotIn('radeon_queue_timeout_sec', context_guard.normalize_gateway_settings({}))
        self.assertEqual(
            context_guard.normalize_gateway_settings({'radeon_queue_timeout_sec': 900})['radeon_queue_timeout_sec'],
            900,
        )
        self.assertEqual(
            context_guard.normalize_gateway_settings({'radeon_queue_timeout_sec': 15})['radeon_queue_timeout_sec'],
            60,
        )
        self.assertEqual(
            context_guard.normalize_gateway_settings({'radeon_queue_timeout_sec': 200000})['radeon_queue_timeout_sec'],
            86400,
        )
        self.assertNotIn(
            'radeon_queue_timeout_sec',
            context_guard.normalize_gateway_settings({'radeon_queue_timeout_sec': True}),
        )
        self.assertEqual(
            context_guard.normalize_gateway_settings({'radeon_queue_timeout_sec': 0})['radeon_queue_timeout_sec'],
            0,
        )
        delivery_gw, manager_gw = self._make_fake_delivery_and_manager(job_id='job-rad-gw')
        delivery_gw.data['gateway_settings'] = context_guard.normalize_gateway_settings({'radeon_queue_timeout_sec': 720})
        rec_gw = radeon_reconciler.RadeonReconciler(self.cfg, delivery_gw, manager_gw, None)
        self.addCleanup(rec_gw.shutdown)
        self.assertEqual(rec_gw._resolve_queue_timeout_sec(), 720.0)


if __name__ == '__main__':
    unittest.main()
