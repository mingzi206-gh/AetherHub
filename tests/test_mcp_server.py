"""Unit and integration tests for AetherHub's zero-dependency local stdio MCP server."""
import asyncio
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

import app as web_app
import jobs
import mcp_server


def _make_config(root: Path, port: int) -> dict:
    return {
        'host': '127.0.0.1',
        'port': port,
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
        'aliases': {'agent-main': 'muse-30b-main'},
        'gateway_key': 'sk-ah-' + 'mcp-secret-must-never-leak',
    }
    (private / 'deployments.json').write_text(json.dumps(payload), encoding='utf8')


class McpUnitGuardrailTests(unittest.TestCase):
    def test_loopback_validation_rejects_remote_hosts(self):
        self.assertEqual(mcp_server.validate_loopback_url('http://127.0.0.1:18090/'), 'http://127.0.0.1:18090')
        self.assertEqual(mcp_server.validate_loopback_url('http://localhost:18099'), 'http://localhost:18099')
        with self.assertRaises(ValueError):
            mcp_server.validate_loopback_url('https://example.com/api')
        with self.assertRaises(ValueError):
            mcp_server.validate_loopback_url('http://192.168.1.50:18090')

    def test_secret_redaction_strips_sensitive_keys_and_token_patterns(self):
        fake_key = 'sk-ah-' + '1234567890abcdef'
        fake_hf = 'hf_' + 'AbCdEfGhIjKlMnOpQrSt'
        raw = {
            'gateway_base_url': 'http://127.0.0.1:18090/v1',
            'api_key': fake_key,
            'gateway_key': fake_key,
            'csrf': 'secret-csrf',
            'nested': {
                'cookie': 'session=abc',
                'note': f'Accidentally echoed {fake_key} and {fake_hf}',
            },
        }
        cleaned = mcp_server.redact_secrets(raw)
        serialized = json.dumps(cleaned)
        self.assertNotIn('api_key', cleaned)
        self.assertNotIn('gateway_key', cleaned)
        self.assertNotIn('csrf', cleaned)
        self.assertNotIn('cookie', cleaned['nested'])
        self.assertNotIn(fake_key, serialized)
        self.assertNotIn(fake_hf, serialized)
        self.assertIn('[REDACTED]', cleaned['nested']['note'])


class McpIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

        async def mock_chat(request):
            body = await request.json()
            if body.get('tools'):
                return web.json_response({
                    'id': 'chatcmpl-mcp',
                    'object': 'chat.completion',
                    'model': body.get('model'),
                    'choices': [{
                        'index': 0,
                        'finish_reason': 'tool_calls',
                        'message': {
                            'role': 'assistant',
                            'content': '',
                            'tool_calls': [{
                                'id': 'call_1',
                                'type': 'function',
                                'function': {'name': 'get_weather', 'arguments': '{"city":"Beijing"}'},
                            }],
                        },
                    }],
                    'usage': {'prompt_tokens': 20, 'completion_tokens': 8},
                })
            return web.json_response({
                'id': 'chatcmpl-infer',
                'object': 'chat.completion',
                'model': body.get('model'),
                'choices': [{
                    'index': 0,
                    'finish_reason': 'stop',
                    'message': {
                        'role': 'assistant',
                        'content': 'Offloaded summary ok.',
                        'reasoning_content': 'checked quickly',
                    },
                }],
                'usage': {'prompt_tokens': 14, 'completion_tokens': 6},
            })

        up_app = web.Application()
        up_app.router.add_post('/v1/chat/completions', mock_chat)
        self.up_server = TestServer(up_app)
        await self.up_server.start_server()
        up_base = str(self.up_server.make_url('')).rstrip('/') + '/v1'

        _seed_services(self.root, {
            'svc-main': {
                'id': 'svc-main',
                'kind': 'language',
                'status': 'ready',
                'title': 'Muse 30B',
                'machine': 'radeon',
                'context': 65536,
                'client_model_id': 'muse-30b-main',
                'model': 'muse-30b',
                'base_url': up_base,
                'api_key': 'up-secret-key',
            },
        })

        # Reserve a free port and start real AetherHub app in a background event-loop thread
        # so stdlib urllib inside mcp_server exercises real loopback HTTP + CSRF protection.
        import socket
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]

        self._prev_pause_env = os.environ.get('AETHERHUB_PAUSE_STATUS_PROBES')
        os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = '1'
        self._loop_ready = threading.Event()
        self._stop_event = None
        self._bg_loop = None

        def _run_server():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._bg_loop = loop
            self._stop_event = asyncio.Event()

            async def _serve():
                cfg = _make_config(self.root, self.port)
                mgr = jobs.JobManager(self.root, cfg)
                app = web_app.create_app(cfg, mgr)
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, '127.0.0.1', self.port)
                await site.start()
                self._loop_ready.set()
                await self._stop_event.wait()
                await runner.cleanup()

            loop.run_until_complete(_serve())
            loop.close()

        self._thread = threading.Thread(target=_run_server, daemon=True)
        self._thread.start()
        self.assertTrue(self._loop_ready.wait(timeout=10))
        self.client = mcp_server.AetherHubClient(f'http://127.0.0.1:{self.port}', timeout=15.0)
        self.server = mcp_server.AetherHubMcpServer(self.client)

    async def asyncTearDown(self):
        if self._bg_loop and self._stop_event:
            self._bg_loop.call_soon_threadsafe(self._stop_event.set)
        self._thread.join(timeout=5)
        if self._prev_pause_env is None:
            os.environ.pop('AETHERHUB_PAUSE_STATUS_PROBES', None)
        else:
            os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = self._prev_pause_env
        await self.up_server.close()
        self._tmp.cleanup()

    async def _call_tool(self, name: str, arguments: dict | None = None) -> tuple[dict, bool]:
        resp = await asyncio.to_thread(
            self.server.handle_message,
            {
                'jsonrpc': '2.0',
                'id': 1,
                'method': 'tools/call',
                'params': {'name': name, 'arguments': arguments or {}},
            },
        )
        res = resp['result']
        return json.loads(res['content'][0]['text']), bool(res['isError'])

    async def test_stdio_handshake_tools_list_and_zero_secret_leakage(self):
        requests_text = '\n'.join([
            json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2024-11-05'}}),
            json.dumps({'jsonrpc': '2.0', 'method': 'notifications/initialized'}),
            json.dumps({'jsonrpc': '2.0', 'id': 2, 'method': 'ping'}),
            json.dumps({'jsonrpc': '2.0', 'id': 3, 'method': 'tools/list'}),
            json.dumps({'jsonrpc': '2.0', 'id': 4, 'method': 'tools/call', 'params': {'name': 'aetherhub_status', 'arguments': {}}}),
        ]) + '\n'
        out = io.BytesIO()
        await asyncio.to_thread(
            mcp_server.serve_stdio,
            self.server,
            io.BytesIO(requests_text.encode('utf8')),
            out,
        )
        lines = [json.loads(line) for line in out.getvalue().decode('utf8').splitlines() if line.strip()]

        # 4 responses (notification produces no reply)
        self.assertEqual([m['id'] for m in lines], [1, 2, 3, 4])
        self.assertEqual(lines[0]['result']['serverInfo']['name'], 'aetherhub')
        tool_names = [t['name'] for t in lines[2]['result']['tools']]
        self.assertEqual(len(tool_names), 13)
        self.assertIn('aetherhub_deploy', tool_names)
        self.assertIn('aetherhub_inspect_and_plan', tool_names)
        self.assertIn('aetherhub_infer', tool_names)
        self.assertIn('aetherhub_auth_flow', tool_names)
        self.assertIn('aetherhub_colab_runtimes', tool_names)
        self.assertIn('aetherhub_cloud_task', tool_names)
        self.assertIn('aetherhub_compute_acquire', tool_names)

        status_text = lines[3]['result']['content'][0]['text']
        self.assertNotIn('mcp-secret-must-never-leak', status_text)
        self.assertNotIn('up-secret-key', status_text)
        status_obj = json.loads(status_text)
        self.assertEqual(status_obj['active_count'], 1)
        self.assertEqual(status_obj['aliases']['agent-main'], 'muse-30b-main')

    async def test_paid_gpu_guardrail_list_models_plan_and_tool_probe(self):
        # Paid GPU deployment blocked by default without allow_paid=True
        blocked, is_err = await self._call_tool('aetherhub_deploy', {
            'model': 'muse-glimmer-15-heretic-q6',
            'machine': 'colab-a100',
            'context': 65536,
        })
        self.assertFalse(is_err)
        self.assertFalse(blocked['submitted'])
        self.assertTrue(blocked['blocked_by_guardrail'])
        self.assertIn('allow_paid=true', blocked['reason'])

        # List models
        models_out, is_err = await self._call_tool('aetherhub_list_models', {'query': 'muse'})
        self.assertFalse(is_err)
        self.assertTrue(any('muse' in (m['id'] or '') for m in models_out['models']))

        # Inspect & plan for catalog model
        plan_out, is_err = await self._call_tool('aetherhub_inspect_and_plan', {
            'repo_or_model': 'qwen4-heresy-q4',
            'context': 16384,
        })
        self.assertFalse(is_err)
        self.assertIn('best', plan_out)

        # Tool calling smoke probe via MCP -> POST /api/services/test-tools (exercises CSRF!)
        probe_out, is_err = await self._call_tool('aetherhub_test_tools', {'service_id': 'svc-main'})
        self.assertFalse(is_err, msg=f'probe failed: {probe_out}')
        self.assertTrue(probe_out['supported'])
        self.assertEqual(probe_out['tool_name'], 'get_weather')

        # Job history list
        jobs_out, is_err = await self._call_tool('aetherhub_job_status', {'limit': 3})
        self.assertFalse(is_err)
        self.assertIn('jobs', jobs_out)

    async def test_infer_tool_and_auth_flow_with_zero_secret_leakage(self):
        # Offload inference to live model through local /v1 gateway without exposing gateway key
        infer_out, is_err = await self._call_tool('aetherhub_infer', {
            'prompt': 'Summarize the test log.',
            'system': 'Be concise.',
            'max_tokens': 256,
        })
        self.assertFalse(is_err, msg=f'infer failed: {infer_out}')
        self.assertEqual(infer_out['content'], 'Offloaded summary ok.')
        self.assertEqual(infer_out['reasoning'], 'checked quickly')
        serialized = json.dumps(infer_out)
        self.assertNotIn('mcp-secret-must-never-leak', serialized)
        self.assertNotIn('up-secret-key', serialized)

        # Auth Concierge discovery + guided zero-chat-secret flows across providers
        disc_out, is_err = await self._call_tool('aetherhub_auth_flow', {'action': 'discover'})
        self.assertFalse(is_err)
        self.assertEqual(disc_out['action'], 'discover')
        self.assertIn('providers', disc_out)
        self.assertEqual(set(disc_out['providers'].keys()), {'radeon', 'colab', 'kaggle', 'modelscope'})

        ms_auth, is_err = await self._call_tool('aetherhub_auth_flow', {
            'provider': 'modelscope',
            'open_browser': False,
            'force': True,
        })
        self.assertFalse(is_err)
        self.assertIn(ms_auth['action'], {'start', 'cli_required'})
        self.assertIn('--token-stdin', ms_auth['command'])
        if ms_auth['mode'] == 'local_vault':
            self.assertIn('/auth/vault?session=', ms_auth['vault_url'])

        kg_auth, is_err = await self._call_tool('aetherhub_auth_flow', {
            'provider': 'kaggle',
            'mode': 'remote_code',
            'open_browser': False,
            'force': True,
        })
        self.assertFalse(is_err)
        self.assertIn(kg_auth['action'], {'start', 'cli_required'})
        self.assertIn('aetherhub auth kaggle', kg_auth['command'])

    async def test_client_auto_start_retries_once_on_connection_refused(self):
        import socket
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            unused_port = s.getsockname()[1]

        spawn_calls = []

        def fake_spawn():
            spawn_calls.append(True)
            # Re-point client to our already-running test server after "spawning"
            auto_client.base_url = f'http://127.0.0.1:{self.port}'
            return True

        auto_client = mcp_server.AetherHubClient(
            f'http://127.0.0.1:{unused_port}',
            timeout=10.0,
            auto_start=True,
            spawn_daemon_fn=fake_spawn,
        )
        state = await asyncio.to_thread(auto_client.get, '/api/state')
        self.assertEqual(len(spawn_calls), 1)
        self.assertEqual(state['app'], 'aetherhub')


if __name__ == '__main__':
    unittest.main()
