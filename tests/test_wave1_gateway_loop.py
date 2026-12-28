"""Wave 1 tests covering C1 (refresh_loop isolation, paused safety valve, background cloud task poll,
no 'global' blocks deadlock), C4 (/v1/messages & /v1/responses multi-turn tool calling and premature EOF
error semantics), and C5 (dual loopback/remote HTTP clients with proxy/CA/SO_KEEPALIVE + 15s circuit breaker).
"""
import asyncio
import json
from pathlib import Path
import socket
import ssl
import tempfile
import time
import unittest
from unittest import mock

from aiohttp import ClientPayloadError, web
from aiohttp.test_utils import TestClient, TestServer

import app as web_app
from compute import radeon_reconciler
from gateway import Attention
import jobs
import lifecycle_guardian
from routes import anthropic_compat, gateway_v1, responses_compat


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


def _seed_services(root: Path, services: dict, aliases: dict | None = None):
    private = root / 'private'
    private.mkdir(parents=True, exist_ok=True)
    payload = {
        'machines': {},
        'batches': {},
        'services': services,
        'aliases': aliases or {},
        'gateway_key': 'sk-ah-wave1-test-master-key',
    }
    (private / 'deployments.json').write_text(json.dumps(payload), encoding='utf8')


def _parse_sse(raw: str) -> list[tuple[str | None, str]]:
    """Parse SSE text into list of (event_name, data_str)."""
    events = []
    cur_event = None
    cur_data = []
    for line in raw.splitlines():
        if not line.strip():
            if cur_data or cur_event is not None:
                events.append((cur_event, '\n'.join(cur_data)))
                cur_event = None
                cur_data = []
            continue
        if line.startswith('event:'):
            cur_event = line[6:].strip()
        elif line.startswith('data:'):
            cur_data.append(line[5:].strip())
    if cur_data or cur_event is not None:
        events.append((cur_event, '\n'.join(cur_data)))
    return events


class _FakeStreamContent:
    def __init__(self, chunks: list[bytes], *, fail_after: int | None = None, exc: Exception | None = None):
        self._chunks = list(chunks)
        self._fail_after = fail_after
        self._exc = exc

    async def iter_any(self):
        for idx, chunk in enumerate(self._chunks):
            yield chunk
            if self._fail_after is not None and idx + 1 >= self._fail_after:
                raise (self._exc or ClientPayloadError('simulated mid-stream disconnect'))


class _FakeUpstream:
    def __init__(self, chunks: list[bytes], *, fail_after: int | None = None, exc: Exception | None = None):
        self.content = _FakeStreamContent(chunks, fail_after=fail_after, exc=exc)


class _FakeResponse:
    def __init__(self):
        self.buf = bytearray()

    async def write(self, data: bytes):
        self.buf.extend(data)

    def text(self) -> str:
        return self.buf.decode('utf8')


class _RealisticBlocksManager:
    """Mimics jobs.JobManager.blocks() exact semantics ('global' in resources or 'global' in run.resources or overlap)."""

    def __init__(self, active_resource_sets: list[set[str]] | None = None):
        self.lock = __import__('threading').Lock()
        self.active_resource_sets = [set(s) for s in (active_resource_sets or [])]
        self.blocks_calls: list[set[str]] = []
        self.started: list[tuple] = []

    def recent(self):
        return []

    def blocks(self, resources):
        res_set = set(resources)
        self.blocks_calls.append(res_set)
        return any(
            'global' in res_set or 'global' in run_res or bool(res_set & run_res)
            for run_res in self.active_resource_sets
        )

    def start(self, action, payload, target=None):
        self.started.append((action, payload, target))
        return {'id': 'job-1'}


class C1LifecycleAndRefreshLoopTests(unittest.IsolatedAsyncioTestCase):
    async def test_refresh_loop_isolates_exceptions_and_never_starves_paid_colab_and_leases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            _seed_services(root, {})
            mgr = jobs.JobManager(root, cfg)
            with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '0'}):
                app = web_app.create_app(cfg, mgr)

            keepalive_calls = []
            lease_calls = []
            local_calls = []

            async def fake_refresh_local(force=False):
                local_calls.append(force)
                return {'ok': True}

            with (
                mock.patch('providers.probe', side_effect=RuntimeError('probe exploded')),
                mock.patch.object(lifecycle_guardian.LifecycleGuardian, 'tick', side_effect=Attention('standby expired')),
                mock.patch(
                    'compute.colab.ping_paid_colab_keepalive',
                    side_effect=lambda *a, **kw: keepalive_calls.append((a, kw)) or [],
                ),
                mock.patch.object(
                    app[web_app.COLAB_REGISTRY_KEY],
                    'tick_leases',
                    side_effect=lambda **kw: lease_calls.append(kw) or [],
                ),
                mock.patch('compute.local.inspect_local', side_effect=lambda _c: local_calls.append(True) or {}),
            ):
                await app[web_app.REFRESH_ONCE_KEY](now_mono=100.0)

            self.assertEqual(len(keepalive_calls), 1)
            self.assertEqual(len(lease_calls), 1)
            self.assertEqual(len(local_calls), 1)

            # Even when probe succeeds but reconciler & guardian both crash, keepalive and tick_leases STILL run.
            keepalive_calls.clear()
            lease_calls.clear()
            with (
                mock.patch('providers.probe', return_value={'svc-1': {'ready': True}}),
                mock.patch.object(app[web_app.RECONCILER_KEY], 'tick', side_effect=RuntimeError('reconciler boom')),
                mock.patch.object(lifecycle_guardian.LifecycleGuardian, 'tick', side_effect=Attention('guardian boom')),
                mock.patch(
                    'compute.colab.ping_paid_colab_keepalive',
                    side_effect=lambda *a, **kw: keepalive_calls.append((a, kw)) or [],
                ),
                mock.patch.object(
                    app[web_app.COLAB_REGISTRY_KEY],
                    'tick_leases',
                    side_effect=lambda **kw: lease_calls.append(kw) or [],
                ),
                mock.patch('compute.local.inspect_local', return_value={}),
            ):
                await app[web_app.REFRESH_ONCE_KEY](now_mono=110.0)

            self.assertEqual(len(keepalive_calls), 1)
            self.assertEqual(len(lease_calls), 1)

    async def test_paused_probes_still_run_colab_keepalive_lease_tick_and_throttled_cloud_task_poll(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            _seed_services(root, {})
            mgr = jobs.JobManager(root, cfg)
            with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
                app = web_app.create_app(cfg, mgr)

            ct = app[web_app.CLOUD_TASKS_KEY]
            # Seed two active Colab tasks directly into CloudTaskManager store
            now_wall = time.time()
            with ct._lock:
                ct._tasks['ct_done_1'] = {
                    'task_id': 'ct_done_1',
                    'label': 'train-a100',
                    'target': 'colab',
                    'target_kind': 'colab',
                    'account': 'acc1',
                    'endpoint': 'm-paid-a100',
                    'rel_dir': 'tasks/ct_done_1',
                    'stage': 'running',
                    'created_at': now_wall - 60,
                    'updated_at': now_wall - 10,
                    'heartbeat_at': now_wall - 10,
                    'finished_at': None,
                }
                ct._tasks['ct_fail_2'] = {
                    'task_id': 'ct_fail_2',
                    'label': 'train-broken',
                    'target': 'colab',
                    'target_kind': 'colab',
                    'account': 'acc1',
                    'endpoint': 'm-paid-broken',
                    'rel_dir': 'tasks/ct_fail_2',
                    'stage': 'running',
                    'created_at': now_wall - 50,
                    'updated_at': now_wall - 10,
                    'heartbeat_at': now_wall - 10,
                    'finished_at': None,
                }

            polled_calls = []

            def fake_colab_io(op, account, endpoint, req):
                polled_calls.append((op, endpoint, req.get('tail_lines')))
                if endpoint == 'm-paid-broken':
                    raise Attention('transient network blip')
                return {
                    'ok': True,
                    'status': {'stage': 'completed', 'exit_code': 0, 'finished_at': time.time()},
                    'log_tail': 'finished',
                    'total_log_lines': 10,
                    'alive': False,
                }

            ct._colab_io_fn = fake_colab_io

            probe_calls = []
            keepalive_calls = []
            lease_endpoints_seen = []

            with (
                mock.patch('providers.probe', side_effect=lambda *a, **kw: probe_calls.append(1) or {}),
                mock.patch(
                    'compute.colab.ping_paid_colab_keepalive',
                    side_effect=lambda *a, **kw: keepalive_calls.append(1) or [],
                ),
                mock.patch.object(
                    app[web_app.COLAB_REGISTRY_KEY],
                    'tick_leases',
                    side_effect=lambda *, active_task_endpoints=frozenset(), **_kw: lease_endpoints_seen.append(set(active_task_endpoints)) or [],
                ),
            ):
                # Tick 1 at t=200s: paused probes skipped, BUT cloud task poll + keepalive + lease tick ALL run!
                await app[web_app.REFRESH_ONCE_KEY](now_mono=200.0)
                self.assertEqual(probe_calls, [])
                self.assertEqual(len(keepalive_calls), 1)
                self.assertEqual(len(polled_calls), 2)
                self.assertTrue(all(tail == 1 for _, _, tail in polled_calls))
                # ct_done_1 transitioned to completed BEFORE tick_leases ran -> m-paid-a100 is released from active_task_endpoints!
                self.assertEqual(lease_endpoints_seen[-1], {'m-paid-broken'})

                # Tick 2 at t=210s (< 45s throttle): poll_task NOT re-called, but keepalive & tick_leases still run.
                polled_calls.clear()
                await app[web_app.REFRESH_ONCE_KEY](now_mono=210.0)
                self.assertEqual(polled_calls, [])
                self.assertEqual(len(keepalive_calls), 2)
                self.assertEqual(len(lease_endpoints_seen), 2)

                # Tick 3 at t=246s (>= 45s throttle): remaining active task ct_fail_2 IS polled again.
                await app[web_app.REFRESH_ONCE_KEY](now_mono=246.0)
                self.assertEqual(len(polled_calls), 1)
                self.assertEqual(polled_calls[0][1], 'm-paid-broken')

    def test_lifecycle_guardian_catches_submit_attention_and_avoids_global_blocks_deadlock(self):
        import threading

        class _FakeDelivery:
            def __init__(self):
                self.lock = threading.Lock()
                self.submit_calls = []
                self.data = {
                    'services': {
                        'svc-old-colab': {
                            'id': 'svc-old-colab',
                            'machine': 'colab-a100',
                            'status': 'ready',
                            'draining': True,
                            'draining_since': 1000.0,
                            'max_drain_sec': 60,
                            'drain_stop_triggered': False,
                            'devices': [],
                            'title': 'Colab A100',
                        },
                    },
                    'batches': {},
                    'aliases': {},
                }
                self._policies = {
                    'alias-broken': {
                        'alias': 'alias-broken',
                        'enabled': True,
                        'modality': 'language',
                        'preempt_lead_sec': 1200,
                        'cooldown_sec': 300,
                        'standby_rows': [{'machine': 'kaggle', 'model': 'm1'}],
                    },
                    'alias-good': {
                        'alias': 'alias-good',
                        'enabled': True,
                        'modality': 'language',
                        'preempt_lead_sec': 1200,
                        'cooldown_sec': 300,
                        'standby_rows': [{'machine': 'radeon', 'model': 'm2'}],
                    },
                }

            def _merge_from_disk_locked(self):
                return None

            def get_handover_policies(self):
                return dict(self._policies)

            def _master_grant_snapshot(self):
                return {'services': list(self.data['services'].values()), 'visual_services': []}

            def resolve_gateway_candidates(self, grant, alias, health_services, **kwargs):
                return []

            def find_service_row(self, sid):
                return {'devices': [], 'title': 'Colab A100', 'machine_name': 'Colab A100'}

            def save(self):
                return None

            def submit(self, payload):
                self.submit_calls.append(payload)
                row = payload['rows'][0]
                if row['machine'] == 'kaggle':
                    raise Attention('Kaggle credentials expired')
                return {'id': 'batch-good-1'}

        class _FakeMetrics:
            def snapshot(self):
                return {'services': {}}

            def inflight_count(self, sid):
                return 0

        delivery = _FakeDelivery()
        # An unrelated machine ('kaggle') has an active job; colab-a100 draining MUST NOT be deadlocked!
        manager = _RealisticBlocksManager(active_resource_sets=[{'kaggle'}])
        guardian = lifecycle_guardian.LifecycleGuardian(delivery, manager, _FakeMetrics())

        snap = guardian.tick(health_services={}, now=1100.0)
        # 1) submit() Attention on alias-broken was caught, recorded, and did NOT block alias-good or drain stop!
        self.assertEqual(len(delivery.submit_calls), 2)
        self.assertEqual(guardian.active_handovers['alias-broken']['batch_id'], '')
        self.assertIn('Kaggle credentials expired', guardian.active_handovers['alias-broken']['error'])
        self.assertEqual(guardian.active_handovers['alias-good']['batch_id'], 'batch-good-1')
        self.assertTrue(any(e['action'] == 'spawn_standby_failed' for e in snap['events']))

        # 2) Cooldown prevents retrying failed alias-broken immediately on the next tick.
        guardian.tick(health_services={}, now=1110.0)
        self.assertEqual(len(delivery.submit_calls), 2)

        # 3) _trigger_drain_stop passed {'colab-a100'} WITHOUT 'global' and successfully stopped the draining card!
        self.assertEqual(manager.blocks_calls, [{'colab-a100'}])
        self.assertEqual(len(manager.started), 1)
        self.assertEqual(manager.started[0][0], 'release_stop')
        self.assertEqual(manager.started[0][2], 'colab-a100')

        # 4) Verify a real global job STILL blocks draining stop safely.
        delivery.data['services']['svc-old-colab']['drain_stop_triggered'] = False
        global_mgr = _RealisticBlocksManager(active_resource_sets=[{'global'}])
        guardian_global = lifecycle_guardian.LifecycleGuardian(delivery, global_mgr, _FakeMetrics())
        stopped = guardian_global._trigger_drain_stop(delivery.data['services']['svc-old-colab'], now=1200.0)
        self.assertFalse(stopped)
        self.assertEqual(global_mgr.blocks_calls, [{'colab-a100'}])

    def test_radeon_reconciler_does_not_pass_global_to_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_config(Path(tmp))
            # Another machine ('colab-a100') is busy -> must NOT suppress Radeon auto-requeue!
            mgr_other = _RealisticBlocksManager(active_resource_sets=[{'colab-a100'}])
            rec = radeon_reconciler.RadeonReconciler(cfg, None, mgr_other, None)
            self.addCleanup(rec.shutdown)
            self.assertFalse(rec._has_active_stop_job())
            self.assertEqual(mgr_other.blocks_calls, [{'radeon'}])

            # Active 'radeon' or 'global' job MUST still suppress Radeon auto-requeue.
            mgr_radeon = _RealisticBlocksManager(active_resource_sets=[{'radeon'}])
            rec_r = radeon_reconciler.RadeonReconciler(cfg, None, mgr_radeon, None)
            self.addCleanup(rec_r.shutdown)
            self.assertTrue(rec_r._has_active_stop_job())

            mgr_global = _RealisticBlocksManager(active_resource_sets=[{'global'}])
            rec_g = radeon_reconciler.RadeonReconciler(cfg, None, mgr_global, None)
            self.addCleanup(rec_g.shutdown)
            self.assertTrue(rec_g._has_active_stop_job())

    def test_auth_concierge_receives_live_compute_status_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_config(root)
            _seed_services(root, {})
            mgr = jobs.JobManager(root, cfg)
            captured_compute = []
            orig_cls = web_app.compute_status.ComputeStatus

            def _capture_compute(*args, **kwargs):
                inst = orig_cls(*args, **kwargs)
                captured_compute.append(inst)
                return inst

            with (
                mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}),
                mock.patch.object(web_app.compute_status, 'ComputeStatus', side_effect=_capture_compute),
            ):
                app = web_app.create_app(cfg, mgr)

            self.assertEqual(len(captured_compute), 1)
            compute_inst = captured_compute[0]
            concierge = app[web_app.AUTH_CONCIERGE_KEY]
            self.assertTrue(callable(concierge._status_provider))

            compute_inst.platforms['radeon'] = {'login': 'expired'}
            self.assertTrue(concierge._is_provider_marked_expired('radeon'))

            compute_inst.platforms['radeon'] = {'login': 'ready'}
            self.assertFalse(concierge._is_provider_marked_expired('radeon'))


class C4ProtocolCompatUnitTests(unittest.IsolatedAsyncioTestCase):
    def test_anthropic_two_phase_user_blocks_order_and_is_error_prefix(self):
        payload = {
            'model': 'claude-test',
            'messages': [
                {
                    'role': 'assistant',
                    'content': [
                        {'type': 'tool_use', 'id': 'tu_1', 'name': 'read_file', 'input': {'path': 'a.py'}},
                        {'type': 'tool_use', 'id': 'tu_2', 'name': 'screenshot', 'input': {}},
                        {'type': 'tool_use', 'id': 'tu_3', 'name': 'run_cmd', 'input': {'cmd': 'false'}},
                    ],
                },
                {
                    'role': 'user',
                    'content': [
                        {'type': 'text', 'text': 'Leading text'},
                        {'type': 'tool_result', 'tool_use_id': 'tu_1', 'is_error': True, 'content': 'File not found'},
                        {'type': 'text', 'text': 'Interleaved text'},
                        {
                            'type': 'tool_result',
                            'tool_use_id': 'tu_2',
                            'content': [
                                {'type': 'text', 'text': 'Captured screen'},
                                {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': 'AAAA'}},
                            ],
                        },
                        {'type': 'tool_result', 'tool_use_id': 'tu_3', 'is_error': True, 'content': ''},
                        {'type': 'image', 'source': {'type': 'url', 'url': 'https://example.test/img.png'}},
                    ],
                },
            ],
        }
        req = anthropic_compat.anthropic_to_openai_request(payload, 'upstream-model')
        roles = [m['role'] for m in req['messages']]
        # Strictly: assistant -> tool -> tool -> tool -> single aggregated user (no role-order 400!)
        self.assertEqual(roles, ['assistant', 'tool', 'tool', 'tool', 'user'])
        self.assertEqual(req['messages'][1]['tool_call_id'], 'tu_1')
        self.assertEqual(req['messages'][1]['content'], '[TOOL_ERROR] File not found')
        self.assertEqual(req['messages'][2]['tool_call_id'], 'tu_2')
        self.assertEqual(req['messages'][2]['content'], 'Captured screen')
        self.assertEqual(req['messages'][3]['tool_call_id'], 'tu_3')
        self.assertEqual(req['messages'][3]['content'], '[TOOL_ERROR]')
        user_content = req['messages'][4]['content']
        self.assertIsInstance(user_content, list)
        text_joined = ''.join(p['text'] for p in user_content if p['type'] == 'text')
        self.assertIn('Leading text', text_joined)
        self.assertIn('Interleaved text', text_joined)
        img_urls = [p['image_url']['url'] for p in user_content if p['type'] == 'image_url']
        self.assertEqual(img_urls, ['data:image/png;base64,AAAA', 'https://example.test/img.png'])

    async def test_anthropic_stream_delayed_name_parallel_interleaving_and_stop_reason_fix(self):
        sse_chunks = [
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'call_0', 'type': 'function', 'function': {'name': '', 'arguments': ''}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'read_file', 'arguments': '{"path":'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 1, 'id': 'call_1', 'type': 'function', 'function': {'name': 'grep_files', 'arguments': '{"query":'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '"app.py"}'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 1, 'function': {'arguments': '"http"}'}}]}, 'finish_reason': 'stop'}]},
        ]
        raw_lines = [f'data: {json.dumps(c)}\n\n'.encode('utf8') for c in sse_chunks] + [b'data: [DONE]\n\n']
        upstream = _FakeUpstream(raw_lines)
        resp = _FakeResponse()

        await anthropic_compat.stream_openai_to_anthropic(
            upstream,
            resp,
            'claude-test',
            time.perf_counter(),
        )
        parsed = [(ev, json.loads(data)) for ev, data in _parse_sse(resp.text())]

        # Validate strict Anthropic block lifecycle: no 'tool' placeholder, no delta on closed index!
        closed_indices = set()
        open_index = None
        tool_blocks = {}
        final_stop_reason = None

        for ev, obj in parsed:
            if ev == 'content_block_start':
                idx = obj['index']
                self.assertIsNone(open_index, 'Previous block must be closed before starting a new block')
                self.assertNotIn(idx, closed_indices)
                open_index = idx
                blk = obj['content_block']
                if blk['type'] == 'tool_use':
                    self.assertNotEqual(blk['name'], 'tool')
                    tool_blocks[idx] = {'id': blk['id'], 'name': blk['name'], 'args': ''}
            elif ev == 'content_block_delta':
                idx = obj['index']
                self.assertNotIn(idx, closed_indices, f'Delta emitted for already-closed block index {idx}')
                self.assertEqual(idx, open_index)
                if obj['delta'].get('type') == 'input_json_delta':
                    tool_blocks[idx]['args'] += obj['delta']['partial_json']
            elif ev == 'content_block_stop':
                idx = obj['index']
                self.assertEqual(idx, open_index)
                closed_indices.add(idx)
                open_index = None
            elif ev == 'message_delta':
                final_stop_reason = obj['delta']['stop_reason']

        self.assertEqual(len(tool_blocks), 2)
        self.assertEqual(tool_blocks[0], {'id': 'call_0', 'name': 'read_file', 'args': '{"path":"app.py"}'})
        self.assertEqual(tool_blocks[1], {'id': 'call_1', 'name': 'grep_files', 'args': '{"query":"http"}'})
        # Upstream gave finish_reason="stop" even though tool calls were emitted -> must correct to "tool_use"!
        self.assertEqual(final_stop_reason, 'tool_use')

        # Non-streaming response with tool_calls + finish_reason='stop' must also correct stop_reason -> 'tool_use'.
        non_stream = anthropic_compat.openai_to_anthropic_response(
            {
                'id': 'chatcmpl-1',
                'choices': [{
                    'finish_reason': 'stop',
                    'message': {
                        'role': 'assistant',
                        'content': '',
                        'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'ls', 'arguments': '{}'}}],
                    },
                }],
            },
            'claude-test',
        )
        self.assertEqual(non_stream['stop_reason'], 'tool_use')

    def test_responses_request_merges_adjacent_assistants_and_strips_tool_images(self):
        big_b64_png = 'A' * 4096
        big_b64_jpg = 'B' * 4096
        payload = {
            'model': 'codex-model',
            'input': [
                {'role': 'user', 'content': [{'type': 'input_text', 'text': 'Inspect repo'}]},
                {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Running tools.'}]},
                {'type': 'function_call', 'call_id': 'c1', 'name': 'capture', 'arguments': '{}'},
                {'type': 'function_call', 'call_id': 'c2', 'name': 'inspect', 'arguments': '{}'},
                {
                    'type': 'function_call_output',
                    'call_id': 'c1',
                    'output': [
                        {'type': 'input_text', 'text': 'Screenshot captured'},
                        {'type': 'input_image', 'image_url': f'data:image/png;base64,{big_b64_png}'},
                    ],
                },
                {
                    'type': 'function_call_output',
                    'call_id': 'c2',
                    'output': {'ok': True, 'preview': f'data:image/jpeg;base64,{big_b64_jpg}'},
                },
                {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'First part'}]},
                {'type': 'reasoning', 'summary': [{'type': 'summary_text', 'text': 'internal'}]},
                {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Second part'}]},
            ],
        }
        req = responses_compat.responses_to_openai_request(payload, 'upstream-codex')
        msgs = req['messages']
        roles = [m['role'] for m in msgs]
        self.assertEqual(roles, ['user', 'assistant', 'tool', 'tool', 'assistant'])
        # Assistant text + both function_calls merged into one assistant turn
        self.assertEqual(msgs[1]['content'], 'Running tools.')
        self.assertEqual([tc['id'] for tc in msgs[1]['tool_calls']], ['c1', 'c2'])
        # Tool outputs stripped of giant base64 image payloads
        self.assertNotIn(big_b64_png[:32], msgs[2]['content'])
        self.assertIn('[image omitted: image/png', msgs[2]['content'])
        self.assertIn('Screenshot captured', msgs[2]['content'])
        self.assertNotIn(big_b64_jpg[:32], msgs[3]['content'])
        self.assertIn('[image omitted: image/jpeg', msgs[3]['content'])
        # Adjacent assistant text messages (across skipped reasoning) merged cleanly
        self.assertEqual(msgs[4]['content'], 'First part\nSecond part')

    async def test_responses_stream_delayed_real_tool_name_never_hardcodes_tool(self):
        sse_chunks = [
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'call_codex_1', 'type': 'function', 'function': {'name': '', 'arguments': ''}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '{"cmd":'}}]}}]},
            {'choices': [{'delta': {'tool_calls': [{'index': 0, 'function': {'name': 'exec_command', 'arguments': '"pytest"}'}}]}, 'finish_reason': 'tool_calls'}]},
        ]
        raw_lines = [f'data: {json.dumps(c)}\n\n'.encode('utf8') for c in sse_chunks] + [b'data: [DONE]\n\n']
        upstream = _FakeUpstream(raw_lines)
        resp = _FakeResponse()

        await responses_compat.stream_openai_to_responses(
            upstream,
            resp,
            'codex-model',
            time.perf_counter(),
        )
        parsed = [(ev, json.loads(data)) for ev, data in _parse_sse(resp.text())]

        added_fc = [obj['item'] for ev, obj in parsed if ev == 'response.output_item.added' and obj['item']['type'] == 'function_call']
        self.assertEqual(len(added_fc), 1)
        self.assertEqual(added_fc[0]['name'], 'exec_command')
        self.assertEqual(added_fc[0]['call_id'], 'call_codex_1')

        arg_deltas = ''.join(obj['delta'] for ev, obj in parsed if ev == 'response.function_call_arguments.delta')
        self.assertEqual(arg_deltas, '{"cmd":"pytest"}')

        completed = [obj['response'] for ev, obj in parsed if ev == 'response.completed']
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]['output'][0]['name'], 'exec_command')
        self.assertEqual(completed[0]['output'][0]['arguments'], '{"cmd":"pytest"}')

    async def test_midstream_read_error_emits_protocol_error_events(self):
        chunk = f'data: {json.dumps({"choices": [{"delta": {"content": "hello"}}]})}\n\n'.encode('utf8')

        # Anthropic mid-stream exception -> emits event: error, no message_stop
        resp_a = _FakeResponse()
        with self.assertRaises(anthropic_compat.UpstreamStreamError) as ctx_a:
            await anthropic_compat.stream_openai_to_anthropic(
                _FakeUpstream([chunk], fail_after=1),
                resp_a,
                'claude-test',
                time.perf_counter(),
            )
        self.assertTrue(ctx_a.exception.emitted)
        self.assertIn('event: error', resp_a.text())
        self.assertNotIn('event: message_stop', resp_a.text())

        # Responses mid-stream exception -> emits event: response.failed, no response.completed
        resp_r = _FakeResponse()
        with self.assertRaises(responses_compat.UpstreamStreamError) as ctx_r:
            await responses_compat.stream_openai_to_responses(
                _FakeUpstream([chunk], fail_after=1),
                resp_r,
                'codex-test',
                time.perf_counter(),
            )
        self.assertTrue(ctx_r.exception.emitted)
        self.assertIn('event: response.failed', resp_r.text())
        self.assertNotIn('event: response.completed', resp_r.text())


class C4AndC5GatewayIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.host_hdr = '127.0.0.1:18090'
        self.master_key = 'sk-ah-wave1-test-master-key'
        self.gw_headers = {'Host': self.host_hdr, 'Authorization': 'Bearer ' + self.master_key}
        self.anth_headers = {'Host': self.host_hdr, 'x-api-key': self.master_key}
        self.call_counts = {'dead': 0, 'live': 0, 'eof': 0}

        async def dead_chat(request):
            self.call_counts['dead'] += 1
            return web.json_response({'error': {'message': 'upstream 502'}}, status=502)

        async def live_chat(request):
            self.call_counts['live'] += 1
            body = await request.json()
            return web.json_response({
                'id': 'chatcmpl-live',
                'object': 'chat.completion',
                'model': body.get('model'),
                'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'ok-live'}}],
                'usage': {'prompt_tokens': 5, 'completion_tokens': 2},
            })

        async def eof_stream(request):
            self.call_counts['eof'] += 1
            resp = web.StreamResponse(headers={'Content-Type': 'text/event-stream'})
            await resp.prepare(request)
            await resp.write(f'data: {json.dumps({"choices": [{"delta": {"content": "halfway"}}]})}\n\n'.encode('utf8'))
            # Abrupt EOF: no finish_reason, no [DONE]
            await resp.write_eof()
            return resp

        upstream_app = web.Application()
        upstream_app.router.add_post('/dead/chat/completions', dead_chat)
        upstream_app.router.add_post('/live/chat/completions', live_chat)
        upstream_app.router.add_post('/eof/chat/completions', eof_stream)
        self.upstream_server = TestServer(upstream_app)
        await self.upstream_server.start_server()
        base = str(self.upstream_server.make_url('')).rstrip('/')

        _seed_services(
            self.root,
            {
                'svc-dead': {
                    'id': 'svc-dead',
                    'kind': 'language',
                    'status': 'ready',
                    'title': 'Dead Node',
                    'machine': 'radeon',
                    'context': 16384,
                    'client_model_id': 'pool-dead',
                    'model': 'pool-model',
                    'base_url': f'{base}/dead',
                    'api_key': 'k1',
                },
                'svc-live': {
                    'id': 'svc-live',
                    'kind': 'language',
                    'status': 'ready',
                    'title': 'Live Node',
                    'machine': 'kaggle',
                    'context': 16384,
                    'client_model_id': 'pool-live',
                    'model': 'pool-model',
                    'base_url': f'{base}/live',
                    'api_key': 'k2',
                },
                'svc-eof': {
                    'id': 'svc-eof',
                    'kind': 'language',
                    'status': 'ready',
                    'title': 'Premature EOF Node',
                    'machine': 'local-gpu',
                    'context': 16384,
                    'client_model_id': 'eof-model',
                    'model': 'eof-model',
                    'base_url': f'{base}/eof',
                    'api_key': 'k3',
                },
                'svc-remote': {
                    'id': 'svc-remote',
                    'kind': 'language',
                    'status': 'ready',
                    'title': 'Remote Tunnel Node',
                    'machine': 'colab-a100',
                    'context': 16384,
                    'client_model_id': 'remote-model',
                    'model': 'remote-model',
                    'base_url': 'https://demo.trycloudflare.com/v1',
                    'api_key': 'k4',
                },
            },
            aliases={'pool-alias': 'pool-dead,pool-live'},
        )

        cfg = _make_config(self.root)
        mgr = jobs.JobManager(self.root, cfg)
        with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}):
            self.app = web_app.create_app(cfg, mgr)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()
        await self.upstream_server.close()
        self._tmp.cleanup()

    async def test_premature_eof_emits_protocol_error_and_records_502_across_all_stream_apis(self):
        # 1) /v1/messages (Anthropic)
        r_anth = await self.client.post(
            '/v1/messages',
            headers=self.anth_headers,
            json={'model': 'eof-model', 'stream': True, 'max_tokens': 128, 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        anth_text = await r_anth.text()
        self.assertIn('event: error', anth_text)
        self.assertNotIn('event: message_stop', anth_text)
        self.assertNotIn('"stop_reason": "end_turn"', anth_text)

        # 2) /v1/responses (OpenAI Responses)
        r_resp = await self.client.post(
            '/v1/responses',
            headers=self.gw_headers,
            json={'model': 'eof-model', 'stream': True, 'input': 'hi'},
        )
        resp_text = await r_resp.text()
        self.assertIn('event: response.failed', resp_text)
        self.assertNotIn('event: response.completed', resp_text)

        # 3) /v1/chat/completions (OpenAI Chat)
        r_chat = await self.client.post(
            '/v1/chat/completions',
            headers=self.gw_headers,
            json={'model': 'eof-model', 'stream': True, 'messages': [{'role': 'user', 'content': 'hi'}]},
        )
        chat_text = await r_chat.text()
        self.assertIn('event: error', chat_text)
        self.assertIn('upstream_stream_eof', chat_text)
        self.assertNotIn('data: [DONE]', chat_text)

        # All 3 premature EOF requests MUST be recorded as 502 errors in gateway metrics!
        st = await (await self.client.get('/api/state', headers={'Host': self.host_hdr})).json()
        eof_metrics = st['gateway']['metrics']['services']['svc-eof']
        self.assertEqual(eof_metrics['errors'], 3)
        recent_statuses = [item['status'] for item in st['gateway']['metrics']['recent'][-3:]]
        self.assertEqual(recent_statuses, [502, 502, 502])

    async def test_15s_circuit_breaker_skips_failed_node_and_recovers_after_ttl(self):
        # Request 1: hits svc-dead (502), trips 15s breaker, fails over to svc-live (200)
        r1 = await self.client.post(
            '/v1/chat/completions',
            headers=self.gw_headers,
            json={'model': 'pool-alias', 'messages': [{'role': 'user', 'content': 'req 1'}]},
        )
        self.assertEqual(r1.status, 200)
        self.assertEqual(self.call_counts['dead'], 1)
        self.assertEqual(self.call_counts['live'], 1)
        self.assertIn('svc-dead', self.app[gateway_v1.CIRCUIT_BREAKER_KEY])

        # Request 2 (within 15s cooldown): MUST bypass svc-dead completely and go straight to svc-live!
        r2 = await self.client.post(
            '/v1/chat/completions',
            headers=self.gw_headers,
            json={'model': 'pool-alias', 'messages': [{'role': 'user', 'content': 'req 2'}]},
        )
        self.assertEqual(r2.status, 200)
        self.assertEqual(self.call_counts['dead'], 1)
        self.assertEqual(self.call_counts['live'], 2)

        # Simulate >15s cooldown expiry -> svc-dead is retried again
        self.app[gateway_v1.CIRCUIT_BREAKER_KEY]['svc-dead'] = time.monotonic() - 1.0
        r3 = await self.client.post(
            '/v1/chat/completions',
            headers=self.gw_headers,
            json={'model': 'pool-alias', 'messages': [{'role': 'user', 'content': 'req 3'}]},
        )
        self.assertEqual(r3.status, 200)
        self.assertEqual(self.call_counts['dead'], 2)
        self.assertEqual(self.call_counts['live'], 3)

    async def test_dual_http_clients_routing_proxy_ca_keepalive_and_shutdown_cleanup(self):
        local_client = self.app[web_app.HTTP_LOCAL_CLIENT_KEY]
        remote_client = self.app[web_app.HTTP_REMOTE_CLIENT_KEY]

        self.assertIsNot(local_client, remote_client)
        self.assertIs(self.app[web_app.HTTP_CLIENT_KEY], local_client)
        self.assertFalse(local_client.trust_env)
        self.assertTrue(remote_client.trust_env)
        # Verify enable_cleanup_closed=True is requested on TCPConnector construction
        connector_init_kwargs = []
        orig_init = web_app._KeepaliveTCPConnector.__init__

        def _capture_init(self_c, *a, **kw):
            connector_init_kwargs.append(dict(kw))
            return orig_init(self_c, *a, **kw)

        with mock.patch.object(web_app._KeepaliveTCPConnector, '__init__', _capture_init):
            tmp_local = web_app._build_http_client(remote=False)
            tmp_remote = web_app._build_http_client(remote=True)
            await tmp_local.close()
            await tmp_remote.close()
        self.assertEqual(len(connector_init_kwargs), 2)
        self.assertTrue(all(kw.get('enable_cleanup_closed') is True for kw in connector_init_kwargs))

        # Loopback vs remote URL routing
        for url in (
            'http://127.0.0.1:11434/v1/chat/completions',
            'http://localhost:18081/v1/messages',
            'http://[::1]:18081/v1/responses',
            'http://127.0.0.2:8000/v1',
        ):
            self.assertIs(web_app.http_client_for_url(self.app, url), local_client, url)
        for url in (
            'https://demo.trycloudflare.com/v1/chat/completions',
            'https://api.example.com/v1/models',
            'http://10.0.0.5:8080/v1',
        ):
            self.assertIs(web_app.http_client_for_url(self.app, url), remote_client, url)

        # Verify remote service URL actually invokes HTTP_REMOTE_CLIENT_KEY in gateway_v1
        remote_posts = []

        class _FakePostCtx:
            async def __aenter__(self_ctx):
                class _Resp:
                    status = 200
                    async def json(self_r, content_type=None):
                        return {
                            'id': 'chatcmpl-remote',
                            'object': 'chat.completion',
                            'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': 'via-remote'}}],
                        }
                return _Resp()

            async def __aexit__(self_ctx, *args):
                return False

        def fake_remote_post(url, **kwargs):
            remote_posts.append(url)
            return _FakePostCtx()

        with mock.patch.object(remote_client, 'post', side_effect=fake_remote_post):
            rr = await self.client.post(
                '/v1/chat/completions',
                headers=self.gw_headers,
                json={'model': 'remote-model', 'messages': [{'role': 'user', 'content': 'ping remote'}]},
            )
            self.assertEqual(rr.status, 200)
            body = await rr.json()
            self.assertEqual(body['choices'][0]['message']['content'], 'via-remote')
            self.assertEqual(remote_posts, ['https://demo.trycloudflare.com/v1/chat/completions'])

        # Verify custom CA env vars (SSL_CERT_FILE & REQUESTS_CA_BUNDLE) are honored by _build_http_client(remote=True)
        fake_ca = self.root / 'custom-ca.pem'
        fake_ca.write_text('dummy', encoding='utf8')
        sentinel_ctx = ssl.create_default_context()
        for env_key in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE'):
            env_map = {'SSL_CERT_FILE': '', 'REQUESTS_CA_BUNDLE': '', 'CURL_CA_BUNDLE': '', env_key: str(fake_ca)}
            with (
                mock.patch.dict('os.environ', env_map),
                mock.patch('ssl.create_default_context', return_value=sentinel_ctx) as mock_ssl,
            ):
                sess = web_app._build_http_client(remote=True)
                try:
                    mock_ssl.assert_called_once_with(cafile=str(fake_ca))
                    self.assertIs(sess.connector._ssl, sentinel_ctx)
                    self.assertTrue(sess.trust_env)
                finally:
                    await sess.close()

        # Verify SO_KEEPALIVE socket factory sets SO_KEEPALIVE=1 on created TCP sockets
        # and safely handles asyncio TransportSocket-like wrappers without .ioctl
        sock = web_app._keepalive_socket_factory((socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP))
        try:
            self.assertNotEqual(sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE), 0)
        finally:
            sock.close()

        class _TransportSocketStub:
            def __init__(self):
                self.opts = []

            def setsockopt(self, level, optname, value):
                self.opts.append((level, optname, value))

        stub = _TransportSocketStub()
        web_app._configure_keepalive_socket(stub)
        self.assertIn((socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1), stub.opts)

        # Verify shutdown cleanly closes BOTH local and remote sessions
        await self.client.close()
        self.assertTrue(local_client.closed)
        self.assertTrue(remote_client.closed)


if __name__ == '__main__':
    unittest.main()
