"""Regression tests for v0.5.3 Radeon queue velocity/ETA, deep-queue planner penalty, 1h idle credit guard & pre-warm scheduler."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import types
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase

import app as backend_app
import compute_status
from compute import radeon_reconciler
import deployment_planner
from routes import context_guard


class _FakeClock:
    def __init__(self, start: float = 1_760_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class _FakeDelivery:
    def __init__(self, *, batches=None, gw_settings=None):
        self.lock = threading.RLock()
        self.data = {
            'gateway_settings': dict(gw_settings or {}),
            'batches': dict(batches or {}),
        }
        self.dismissed = []
        self.submitted = []

    def save(self):
        return None

    def get_gateway_settings(self):
        return context_guard.normalize_gateway_settings(self.data.get('gateway_settings'))

    def dismiss_service(self, sid, manual=False):
        self.dismissed.append((sid, manual))

    def submit(self, payload):
        self.submitted.append(payload)
        return {'id': 'batch-sched-1'}


class RadeonSmartQueueAndIdleGuardTests(unittest.TestCase):
    def test_queue_velocity_and_eta_estimation_switches_from_baseline_to_observed(self):
        delivery = _FakeDelivery(batches={
            'b-eta': {
                'rows': [{
                    'machine': 'radeon',
                    'state': 'running',
                    'job': 'job-eta',
                    'model': 'qwen4-35b-a3b',
                    'title': 'Qwen4-35B-A3B',
                    'message': 'Radeon 官方排队中',
                }]
            }
        })
        manager = types.SimpleNamespace(
            lock=threading.RLock(),
            runs={'job-eta': types.SimpleNamespace(cancel=threading.Event(), value={'logs': []})},
        )
        mono = _FakeClock(1000.0)
        wall = _FakeClock(1_760_000_000.0)
        pos = [40]
        rec = radeon_reconciler.RadeonReconciler(
            {'workbench_root': '.'},
            delivery,
            manager,
            None,
            rcc_probe_fn=lambda _cfg: {
                'authenticated': True,
                'credits': 24.5,
                'instance': {'status': 'allocating', 'ready': False},
                'queue': {'status': 'allocating', 'phase': 'waiting_for_gpu', 'queue_position': pos[0], 'queue_size': 50},
            },
            clock_mono=mono,
            clock_wall=wall,
            queue_probe_interval_sec=30.0,
            queue_heartbeat_interval_sec=60.0,
        )
        self.addCleanup(rec.shutdown)

        # Tick 1: #40/50 -> baseline ETA (3.5 min/slot * 39 = 136.5 min)
        q1 = rec.tick({}, {})['queue_deployments']['b-eta:0']
        self.assertEqual(q1['eta_source'], 'baseline')
        self.assertAlmostEqual(q1['minutes_per_slot'], 3.5, places=1)
        self.assertAlmostEqual(q1['eta_minutes'], 136.5, delta=1.0)
        self.assertIn('预计还需', q1['message'])

        # Advance 55 minutes (3300s) and drop from #40 -> #26 (14 slots -> ~3.93 min/slot)
        mono.advance(3300.0)
        wall.advance(3300.0)
        pos[0] = 26
        q2 = rec.tick({}, {})['queue_deployments']['b-eta:0']
        self.assertEqual(q2['eta_source'], 'observed')
        self.assertAlmostEqual(q2['minutes_per_slot'], 3.9, delta=0.1)
        # 25 slots ahead * 3.93 min/slot ~= 98.2 min
        self.assertAlmostEqual(q2['eta_minutes'], 98.2, delta=2.0)
        self.assertIn('实测 3.9 分/位', q2['eta_label'])

    def test_rcc_status_normalizes_pool_full_eta_and_planner_demotes_deep_queue_recommending_race(self):
        fake_rcc_probe = {
            'authenticated': True,
            'credits': 24.5,
            'unlimited_credits': False,
            'instance': {'status': 'allocating', 'ready': False},
            'queue': {'status': 'allocating', 'phase': 'waiting_for_gpu', 'queue_position': 40, 'queue_size': 50, 'gpu_allocated': False},
        }
        with (
            mock.patch('compute.radeon_rcc.has_rcc_credential', return_value=True),
            mock.patch('compute.radeon.radeon_status_with_refresh', return_value=('unconfigured', None, None)),
            mock.patch('compute.radeon_rcc.rcc_probe_account_and_instance', return_value=fake_rcc_probe),
        ):
            snap = compute_status.radeon({})

        self.assertEqual(snap['login'], 'ready')
        self.assertEqual(snap['pool_status']['state'], 'full')
        self.assertEqual(snap['pool_status']['queue_position'], 40)
        self.assertEqual(snap['pool_status']['queue_size'], 50)
        self.assertEqual(snap['pool_status']['estimated_wait_minutes'], 136)

        # Now feed into deployment_planner alongside an idle signed-in ModelScope 24GB node
        files = [
            {'filename': 'model-Q4_K_M.gguf', 'quant': 'Q4_K_M', 'download_gib': 14.0, 'params': 35.0, 'min_vram_gib': 18.0},
        ]
        providers_catalog = [
            {'id': 'radeon', 'name': 'Radeon Cloud 48GB', 'vram_gib': 48},
            {'id': 'modelscope-nvidia', 'name': 'ModelScope NVIDIA 24GB', 'vram_gib': 24},
        ]
        platforms = {
            'radeon': snap,
            'modelscope-nvidia': {'login': 'ready', 'runtime': 'stopped'},
        }
        plan = deployment_planner.plan_deployment(
            files=files,
            providers_catalog=providers_catalog,
            platform_snapshots=platforms,
        )
        self.assertIsNotNone(plan['best'])
        self.assertEqual(plan['best']['machine'], 'modelscope-nvidia')
        self.assertTrue(plan['race_recommended'])
        self.assertIn('radeon', plan['race_candidates'])
        self.assertIn('modelscope-nvidia', plan['race_candidates'])
        rad_alt = next(p for p in plan['alternatives'] if p['machine'] == 'radeon')
        self.assertTrue(rad_alt['queue_congested'])
        self.assertEqual(rad_alt['estimated_wait_minutes'], 136)

    def test_radeon_1h_idle_auto_stop_respects_busy_workload_and_lock_then_stops_when_idle(self):
        self.assertEqual(context_guard.normalize_gateway_settings({})['radeon_idle_stop_sec'], 3600)
        self.assertEqual(context_guard.normalize_gateway_settings({'radeon_idle_stop_sec': 0})['radeon_idle_stop_sec'], 0)
        self.assertEqual(context_guard.normalize_gateway_settings({'radeon_idle_stop_sec': 60})['radeon_idle_stop_sec'], 300)

        with tempfile.TemporaryDirectory() as tmp:
            guard_path = Path(tmp) / 'radeon-guard.json'
            delivery = _FakeDelivery()
            mono = _FakeClock(1000.0)
            wall = _FakeClock(1_760_000_000.0)
            destroyed = []
            busy_state = [True, 'comfyui_queue_busy']
            stopped_bridges = []

            class _FakeBridgeMgr:
                def reconcile_bridges(self, _svcs):
                    return {}

                def ping_active_radeon_keepalive(self, interval_sec=240):
                    return {}

                def get_bridge_status(self, _port):
                    return {'alive': True, 'connected': True}

                def stop_bridge(self, service_id=None, local_port=None):
                    stopped_bridges.append((service_id, local_port))

            class _FakeMetrics:
                def __init__(self):
                    self.inflight = 0
                    self.last_used = None

                def snapshot(self):
                    return {
                        'services': {
                            'svc-rad-1': {'inflight': self.inflight, 'last_used_at': self.last_used},
                        }
                    }

            metrics = _FakeMetrics()
            rec = radeon_reconciler.RadeonReconciler(
                {'workbench_root': tmp},
                delivery,
                None,
                metrics,
                bridge_manager=_FakeBridgeMgr(),
                radeon_destroy_fn=lambda _cfg: destroyed.append(wall.now) or {'state': 'released'},
                radeon_workload_probe_fn=lambda _cfg, _svcs: (busy_state[0], busy_state[1]),
                clock_mono=mono,
                clock_wall=wall,
                guard_store_path=guard_path,
            )
            self.addCleanup(rec.shutdown)

            svcs = {
                'svc-rad-1': {
                    'id': 'svc-rad-1',
                    'machine': 'radeon',
                    'status': 'ready',
                    'kind': 'webapp',
                    'title': 'ComfyUI',
                    'local_port': 18188,
                }
            }
            health = {'svc-rad-1': {'ready': True, 'consecutive_failures': 0, 'unreachable': False}}

            # Tick 1 (t=0): anchors idle clock
            r0 = rec.tick(svcs, health)
            self.assertEqual(r0['idle_guard_result']['action'], 'watching')

            # Tick 2 (+59m): still under 60m default
            mono.advance(59 * 60)
            wall.advance(59 * 60)
            r1 = rec.tick(svcs, health)
            self.assertEqual(r1['idle_guard_result']['action'], 'watching')
            self.assertEqual(destroyed, [])

            # Tick 3 (+2m -> 61m): ComfyUI queue is busy -> DEFERRED, NOT destroyed!
            mono.advance(120)
            wall.advance(120)
            r2 = rec.tick(svcs, health)
            self.assertEqual(r2['idle_guard_result']['action'], 'deferred_busy')
            self.assertEqual(r2['idle_guard_result']['reason'], 'comfyui_queue_busy')
            self.assertEqual(destroyed, [])

            # Lock instance -> even 3 hours idle with empty GPU MUST NOT stop
            busy_state[0], busy_state[1] = False, ''
            rec.set_instance_lock(True)
            mono.advance(3 * 3600)
            wall.advance(3 * 3600)
            r3 = rec.tick(svcs, health)
            self.assertEqual(r3['idle_guard_result']['action'], 'locked')
            self.assertEqual(destroyed, [])

            # Unlock -> resets idle grace; advance 61m truly idle -> cleanly stops & saves credits!
            rec.set_instance_lock(False)
            mono.advance(61 * 60)
            wall.advance(61 * 60)
            r4 = rec.tick(svcs, health)
            self.assertEqual(r4['idle_guard_result']['action'], 'auto_stopped_idle')
            self.assertEqual(len(destroyed), 1)
            self.assertEqual(stopped_bridges, [('svc-rad-1', 18188)])
            self.assertEqual(delivery.dismissed, [('svc-rad-1', False)])
            self.assertTrue(any(a['kind'] == 'radeon_idle_stopped' for a in rec.alerts_snapshot()))

    def test_scheduled_prewarm_persists_triggers_tracks_eta_and_auto_stops_if_unclaimed_for_1h(self):
        with tempfile.TemporaryDirectory() as tmp:
            guard_path = Path(tmp) / 'radeon-guard.json'
            delivery = _FakeDelivery()
            mono = _FakeClock(5000.0)
            wall = _FakeClock(1_760_000_000.0)
            launches = []
            destroyed = []
            probe_seq = [
                {'authenticated': True, 'credits': 24.5, 'instance': {'status': 'allocating', 'ready': False}, 'queue': {'status': 'allocating', 'phase': 'waiting_for_gpu', 'queue_position': 20, 'queue_size': 50}},
                {'authenticated': True, 'credits': 24.5, 'instance': {'status': 'allocating', 'ready': False}, 'queue': {'status': 'allocating', 'phase': 'waiting_for_gpu', 'queue_position': 10, 'queue_size': 50}},
                {'authenticated': True, 'credits': 24.5, 'instance': {'status': 'running', 'ready': True}, 'queue': {'status': 'running', 'gpu_allocated': True}},
            ]

            def probe_fn(_cfg):
                return probe_seq.pop(0) if len(probe_seq) > 1 else probe_seq[0]

            rec1 = radeon_reconciler.RadeonReconciler(
                {'workbench_root': tmp},
                delivery,
                None,
                None,
                rcc_probe_fn=probe_fn,
                radeon_launch_fn=lambda _cfg: launches.append(wall.now) or {'status': 'queued'},
                radeon_destroy_fn=lambda _cfg: destroyed.append(wall.now) or {'state': 'released'},
                radeon_workload_probe_fn=lambda _cfg, _svcs: (False, ''),
                clock_mono=mono,
                clock_wall=wall,
                queue_probe_interval_sec=30.0,
                guard_store_path=guard_path,
            )
            self.addCleanup(rec1.shutdown)

            # Schedule for 4h from now with 150m lead -> starts in 90m
            res = rec1.set_schedule({'target_ready_at': wall.now + 4 * 3600, 'lead_minutes': 150})
            self.assertEqual(res['schedule']['state'], 'scheduled')
            self.assertAlmostEqual(res['schedule']['start_at'] - wall.now, 90 * 60, delta=2.0)

            # Reload into fresh reconciler to prove disk persistence
            rec2 = radeon_reconciler.RadeonReconciler(
                {'workbench_root': tmp},
                delivery,
                None,
                None,
                rcc_probe_fn=probe_fn,
                radeon_launch_fn=lambda _cfg: launches.append(wall.now) or {'status': 'queued'},
                radeon_destroy_fn=lambda _cfg: destroyed.append(wall.now) or {'state': 'released'},
                radeon_workload_probe_fn=lambda _cfg, _svcs: (False, ''),
                clock_mono=mono,
                clock_wall=wall,
                queue_probe_interval_sec=30.0,
                guard_store_path=guard_path,
            )
            self.addCleanup(rec2.shutdown)
            self.assertIsNotNone(rec2.schedule_snapshot())

            # Before start_at (+60m): must NOT launch early
            mono.advance(60 * 60)
            wall.advance(60 * 60)
            rec2.tick({}, {})
            self.assertEqual(launches, [])

            # Past start_at (+35m -> +95m total): triggers 0-credit pre-warm!
            mono.advance(35 * 60)
            wall.advance(35 * 60)
            r_trig = rec2.tick({}, {})
            self.assertEqual(r_trig['schedule_event']['action'], 'triggered_prewarm')
            self.assertEqual(len(launches), 1)

            # Poll #1 (#20/50) -> baseline ETA tracked in queue_deployments['schedule:prewarm']
            mono.advance(35.0)
            wall.advance(35.0)
            r_q1 = rec2.tick({}, {})
            self.assertIn('schedule:prewarm', r_q1['queue_deployments'])
            self.assertEqual(r_q1['queue_deployments']['schedule:prewarm']['queue_position'], 20)

            # Poll #2 (+40m -> #10/50) -> observed velocity (4.0 min/slot)
            mono.advance(40 * 60)
            wall.advance(40 * 60)
            r_q2 = rec2.tick({}, {})
            q_pre = r_q2['queue_deployments']['schedule:prewarm']
            self.assertEqual(q_pre['eta_source'], 'observed')
            self.assertAlmostEqual(q_pre['minutes_per_slot'], 4.0, delta=0.1)

            # Poll #3 -> GPU allocated! Schedule transitions to 'ready' & alert emitted
            mono.advance(40 * 60)
            wall.advance(40 * 60)
            r_ready = rec2.tick({}, {})
            self.assertEqual(r_ready['schedule_event']['action'], 'prewarm_ready')
            self.assertTrue(any(a['kind'] == 'radeon_schedule_ready' for a in rec2.alerts_snapshot()))

            # User never shows up for 61 minutes -> 1h idle guard auto-stops bare GPU to save credits!
            mono.advance(61 * 60)
            wall.advance(61 * 60)
            r_stop = rec2.tick({}, {})
            self.assertEqual(r_stop['idle_guard_result']['action'], 'auto_stopped_idle')
            self.assertEqual(len(destroyed), 1)


class RadeonGuardApiTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        (root / 'private').mkdir(parents=True, exist_ok=True)
        cfg = {
            'host': '127.0.0.1',
            'port': 18090,
            'workbench_root': str(root),
            'portable': True,
            'pause_status_probes': True,
        }
        self._app = backend_app.create_app(cfg)
        return self._app

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_guard_lock_and_schedule_http_endpoints(self):
        base_hdr = {'Host': '127.0.0.1:18090', 'Origin': 'http://127.0.0.1:18090'}
        st_resp = await self.client.get('/api/state', headers={'Host': '127.0.0.1:18090'})
        self.assertEqual(st_resp.status, 200)
        st_data = await st_resp.json()
        csrf = st_data['csrf']
        self.assertIn('radeon_guard', st_data)
        self.assertEqual(st_data['radeon_guard']['idle_stop_sec'], 3600.0)
        self.assertFalse(st_data['radeon_guard']['locked'])

        hdrs = {**base_hdr, 'X-Workbench-Token': csrf}
        lk = await self.client.post('/api/compute/radeon/lock', json={'locked': True}, headers=hdrs)
        self.assertEqual(lk.status, 200)
        lk_data = await lk.json()
        self.assertTrue(lk_data['guard']['locked'])

        sc = await self.client.post(
            '/api/compute/radeon/schedule',
            json={'delay_minutes': 30, 'lead_minutes': 150, 'idle_stop_sec': 3600},
            headers=hdrs,
        )
        self.assertEqual(sc.status, 200)
        sc_data = await sc.json()
        self.assertEqual(sc_data['schedule']['state'], 'scheduled')

        g = await self.client.get('/api/compute/radeon/guard', headers={'Host': '127.0.0.1:18090'})
        self.assertEqual(g.status, 200)
        g_data = await g.json()
        self.assertIsNotNone(g_data['guard']['schedule'])
        self.assertTrue(g_data['guard']['locked'])

        dl = await self.client.delete('/api/compute/radeon/schedule', headers=hdrs)
        self.assertEqual(dl.status, 200)
        dl_data = await dl.json()
        self.assertTrue(dl_data['cancelled'])
        self.assertIsNone(dl_data['guard']['schedule'])


if __name__ == '__main__':
    unittest.main()
