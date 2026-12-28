"""Offline unit tests for ColabAcquireQueue and cross-platform desktop_shortcut."""
from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase

import app as backend_app
from compute.colab_queue import ColabAcquireQueue, MIN_INTERVAL_SEC, normalize_gpu_order
from compute.colab_runtimes import CHURN_COOLDOWN_COUNT, ColabRuntimeRegistry
import desktop_shortcut
from gateway import Attention


class _FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def _default_fake_probe(account: str, endpoint: str, accel: str, **kwargs) -> dict:
    specs = {
        'G4': ('NVIDIA RTX PRO 6000 Blackwell', 96),
        'H100': ('NVIDIA H100 80GB HBM3', 80),
        'A100': ('NVIDIA A100-SXM4-80GB', 80),
        'L4': ('NVIDIA L4', 24),
        'T4': ('Tesla T4', 15),
    }
    name, vram = specs.get(str(accel).upper(), ('NVIDIA GPU', 16))
    return {
        'ok': True,
        'accelerator': str(accel).upper(),
        'gpu_name': name,
        'vram_gb': vram,
        'vram_verified': True,
    }


class ColabAcquireQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.clock = _FakeClock()
        self.config = {
            'workbench_root': str(self.root),
            'colab_settings': {
                'gpu_order': ['G4', 'A100', 'L4'],
                'min_ccu_floor': 2.0,
                'disabled_accounts': [],
            },
        }
        self._live_runtimes: list[dict] = []
        self._accounts = ['token.account1.json']
        self._unassign_calls: list[tuple[str, str]] = []

        def fake_runner(mode: str, payload: dict) -> dict:
            if mode == 'unassign':
                self._unassign_calls.append((str(payload.get('account') or ''), str(payload.get('endpoint') or '')))
                return {'ok': True, 'released': True}
            if mode == 'keepalive':
                return {'ok': True}
            return {
                'ok': True,
                'accounts_scanned': list(self._accounts),
                'runtimes': [dict(x) for x in self._live_runtimes],
                'errors': [],
            }

        self.registry = ColabRuntimeRegistry(
            self.config,
            root=self.root,
            runner_fn=fake_runner,
            clock_fn=self.clock,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_queue(
        self,
        *,
        assign_fn=None,
        probe_fn=_default_fake_probe,
        pacing_sec: float = 0.0,
        jitter_ratio: float = 0.0,
        max_attempts_per_account: int = 30,
    ) -> ColabAcquireQueue:
        return ColabAcquireQueue(
            self.config,
            root=self.root,
            registry=self.registry,
            assign_fn=assign_fn,
            probe_fn=probe_fn,
            clock_fn=self.clock,
            adopt_retry_delay_sec=0.0,
            pacing_sec=pacing_sec,
            jitter_ratio=jitter_ratio,
            max_attempts_per_account=max_attempts_per_account,
        )

    def test_normalize_gpu_order_deduplicates_and_filters(self) -> None:
        self.assertEqual(normalize_gpu_order(['g4', 'INVALID', 'a100', 'G4', 't4']), ['G4', 'A100', 'T4'])
        self.assertEqual(normalize_gpu_order('h100, l4'), ['H100', 'L4'])

    def test_paid_gpu_requires_explicit_literal_bool_allow_paid(self) -> None:
        q = self._make_queue()
        with self.assertRaises(Attention):
            q.start(gpu_order=['G4', 'A100'], allow_paid=False)
        with self.assertRaises(Attention):
            q.start(gpu_order=['G4'], allow_paid='false')
        with self.assertRaises(Attention):
            q.start(gpu_order=['G4'], allow_paid='0')

    def test_interval_is_clamped_to_safe_minimum(self) -> None:
        done = threading.Event()

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            self._live_runtimes = [{
                'account': account,
                'endpoint': 'm-s-t4-clamp',
                'runtime_id': 'rid-t4',
                'accelerator': accel,
                'ccu_balance': 0.0,
            }]
            done.set()
            return {'ok': True, 'account': account, 'endpoint': 'm-s-t4-clamp', 'accelerator': accel}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            st = q.start(gpu_order=['T4'], interval_sec=1, allow_paid=False)
            self.assertEqual(st['interval_sec'], MIN_INTERVAL_SEC)
            self.assertTrue(done.wait(timeout=3.0))
        finally:
            q.shutdown(wait=True)

    def test_warm_reuse_preferred_and_skips_occupied_runtimes(self) -> None:
        self._live_runtimes = [{
            'account': 'token.account1.json',
            'endpoint': 'm-s-occupied-a100',
            'runtime_id': 'rid-busy',
            'accelerator': 'A100',
            'ccu_balance': 500.0,
        }]
        self.registry.adopt_runtime(
            account='token.account1.json',
            endpoint='m-s-occupied-a100',
            owner_project='other-service',
            sliding_idle_minutes=60.0,
            hard_ttl_minutes=180.0,
        )
        self._live_runtimes.append({
            'account': 'token.account1.json',
            'endpoint': 'm-s-free-a100',
            'runtime_id': 'rid-free',
            'accelerator': 'A100',
            'ccu_balance': 500.0,
        })
        assign_calls: list[tuple[str, str]] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            assign_calls.append((account, accel))
            return {'ok': False, 'code': 'unavailable'}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            # Explicit adopt_external opts into adopting unoccupied external runtimes while still skipping occupied ones
            q.start(gpu_order=['G4', 'A100'], allow_paid=True, warm_policy='adopt_external')
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            st = q.status()
            self.assertEqual(st['state'], 'acquired')
            self.assertEqual(st['acquired_runtime']['mode'], 'warm_reused')
            self.assertEqual(st['acquired_runtime']['endpoint'], 'm-s-free-a100')
            self.assertEqual(st['acquired_runtime']['vram_gb'], 80)
            self.assertTrue(st['acquired_runtime']['vram_verified'])
            self.assertEqual(assign_calls, [])
            leases_by_ep = {x['endpoint']: x for x in self.registry.leases_snapshot()}
            self.assertEqual(leases_by_ep['m-s-occupied-a100']['owner_project'], 'other-service')
            self.assertEqual(leases_by_ep['m-s-free-a100']['owner_project'], 'aetherhub-colab-queue')
        finally:
            q.shutdown(wait=True)

    def test_cancelled_warm_adoption_reverts_local_lease_without_unassigning(self) -> None:
        self._live_runtimes = [{
            'account': 'token.account1.json',
            'endpoint': 'm-s-preexisting-a100',
            'runtime_id': 'rid-pre',
            'accelerator': 'A100',
            'ccu_balance': 500.0,
        }]
        adopt_entered = threading.Event()
        allow_adopt_return = threading.Event()
        orig_adopt = self.registry.adopt_runtime

        def slow_adopt(*args, **kwargs):
            res = orig_adopt(*args, **kwargs)
            adopt_entered.set()
            allow_adopt_return.wait(timeout=3.0)
            return res

        q = self._make_queue()
        try:
            with mock.patch.object(self.registry, 'adopt_runtime', side_effect=slow_adopt):
                q.start(gpu_order=['A100'], allow_paid=True, warm_policy='adopt_external')
                self.assertTrue(adopt_entered.wait(timeout=3.0))
                q.stop()
                allow_adopt_return.set()
                time.sleep(0.15)
            # Pre-existing runtime must NOT be unassigned, and local queue lease must be reverted
            self.assertEqual(self._unassign_calls, [])
            self.assertEqual(self.registry.leases_snapshot(), [])
        finally:
            allow_adopt_return.set()
            q.shutdown(wait=True)

    def test_priority_order_spans_all_accounts_before_falling_back(self) -> None:
        self._accounts = ['token.account1.json', 'token.account2.json']
        calls: list[tuple[str, str]] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            calls.append((account, accel))
            if account == 'token.account2.json' and accel == 'G4':
                self._live_runtimes = [{
                    'account': account,
                    'endpoint': 'm-s-acc2-g4',
                    'runtime_id': 'rid-g4',
                    'accelerator': 'G4',
                    'ccu_balance': 800.0,
                }]
                return {'ok': True, 'account': account, 'endpoint': 'm-s-acc2-g4', 'accelerator': 'G4'}
            return {'ok': False, 'code': 'unavailable'}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            q.start(gpu_order=['G4', 'T4'], allow_paid=True, prefer_warm=False)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            # Must try G4 on account1, then G4 on account2 — NOT T4 on account1 first!
            self.assertEqual(calls, [('token.account1.json', 'G4'), ('token.account2.json', 'G4')])
            st = q.status()
            self.assertEqual(st['state'], 'acquired')
            self.assertEqual(st['acquired_runtime']['accelerator'], 'G4')
            self.assertEqual(st['acquired_runtime']['vram_gb'], 96)
        finally:
            q.shutdown(wait=True)

    def test_mismatched_downgrade_accelerator_is_rolled_back(self) -> None:
        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            # Requested G4, Colab silently delivered T4 outside requested gpu_order
            return {'ok': True, 'account': account, 'endpoint': 'm-s-downgraded-t4', 'accelerator': 'T4'}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            q.start(gpu_order=['G4'], allow_paid=True, prefer_warm=False, interval_sec=30)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['attempt'] < 1:
                time.sleep(0.02)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['state'] == 'checking':
                time.sleep(0.02)
            st = q.stop()
            self.assertNotEqual(st['state'], 'acquired')
            self.assertIn(('token.account1.json', 'm-s-downgraded-t4'), self._unassign_calls)
            self.assertTrue(any(h['status'] == 'accelerator_mismatch' for h in st['history']))
        finally:
            q.shutdown(wait=True)

    def test_timeout_reconciles_new_runtime_instead_of_double_assigning(self) -> None:
        calls: list[str] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            calls.append(accel)
            # Simulate Colab accepting G4 right as our client timed out
            self._live_runtimes = [{
                'account': account,
                'endpoint': 'm-s-timeout-g4',
                'runtime_id': 'rid-to',
                'accelerator': 'G4',
                'ccu_balance': 900.0,
            }]
            return {'ok': False, 'code': 'timeout', 'error': 'Colab assign timed out'}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            q.start(gpu_order=['G4', 'A100'], allow_paid=True, prefer_warm=False)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            st = q.status()
            self.assertEqual(calls, ['G4'])
            self.assertEqual(st['state'], 'acquired')
            self.assertEqual(st['acquired_runtime']['endpoint'], 'm-s-timeout-g4')
            self.assertEqual(len(self.registry.leases_snapshot()), 1)
        finally:
            q.shutdown(wait=True)

    def test_adopt_failure_rolls_back_and_rechecks_churn_cooldown_before_next_gpu(self) -> None:
        # Pre-seed 1 churn event; assign (+1) + rollback unassign (+1) hits CHURN_COOLDOWN_COUNT (3)
        self.registry.record_churn_event('token.account1.json', 'unassign', 'G4')
        calls: list[str] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            calls.append(accel)
            # Endpoint never appears in list_runtimes -> adopt fails -> rollback records 3rd churn event
            return {
                'ok': True,
                'account': account,
                'endpoint': 'm-s-ghost-g4',
                'accelerator': accel,
                'ccu_balance': 500.0,
            }

        q = self._make_queue(assign_fn=fake_assign)
        try:
            q.start(gpu_order=['G4', 'A100'], allow_paid=True, prefer_warm=False, interval_sec=30)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['attempt'] < 1:
                time.sleep(0.02)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['state'] == 'checking':
                time.sleep(0.02)
            st = q.stop()
            # Must stop before trying A100 because rollback pushed account1 into cooldown!
            self.assertEqual(calls, ['G4'])
            self.assertIn(('token.account1.json', 'm-s-ghost-g4'), self._unassign_calls)
            self.assertTrue(any(h['status'] == 'adopt_failed_rolled_back' for h in st['history']))
        finally:
            q.shutdown(wait=True)

    def test_disabled_account_explicitly_selected_is_rejected(self) -> None:
        self.config['colab_settings']['disabled_accounts'] = ['token.account1.json']
        q = self._make_queue()
        with self.assertRaises(Attention):
            q.start(gpu_order=['T4'], account='account1', allow_paid=False)

    def test_stop_and_restart_isolates_stale_worker_and_releases_late_gpu(self) -> None:
        self._accounts = ['token.account1.json', 'token.account2.json']
        first_entered = threading.Event()
        release_first = threading.Event()
        second_done = threading.Event()

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            if accel == 'G4' and account == 'token.account1.json':
                first_entered.set()
                release_first.wait(timeout=3.0)
                return {'ok': True, 'account': account, 'endpoint': 'm-s-stale-g4', 'accelerator': 'G4'}
            self._live_runtimes = [{
                'account': account,
                'endpoint': 'm-s-fresh-t4',
                'runtime_id': 'rid-fresh',
                'accelerator': 'T4',
                'ccu_balance': 0.0,
            }]
            second_done.set()
            return {'ok': True, 'account': account, 'endpoint': 'm-s-fresh-t4', 'accelerator': 'T4'}

        q = self._make_queue(assign_fn=fake_assign)
        stale_thread = None
        try:
            q.start(gpu_order=['G4'], account='account1', allow_paid=True, prefer_warm=False)
            self.assertTrue(first_entered.wait(timeout=3.0))
            stale_thread = q._thread
            q.stop()
            # Restart across both accounts: account1 is still locked by stale worker so queue safely skips it
            # without concurrent double-assign, succeeds on account2, and rolls back stale account1 GPU when it finishes!
            q.start(gpu_order=['T4'], allow_paid=False, prefer_warm=False)
            self.assertTrue(second_done.wait(timeout=3.0))
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            release_first.set()
            if stale_thread is not None:
                stale_thread.join(timeout=3.0)
            unassign_deadline = time.monotonic() + 3.0
            while time.monotonic() < unassign_deadline and ('token.account1.json', 'm-s-stale-g4') not in self._unassign_calls:
                time.sleep(0.02)
            st = q.status()
            self.assertEqual(st['state'], 'acquired')
            self.assertEqual(st['acquired_runtime']['account'], 'token.account2.json')
            self.assertEqual(st['acquired_runtime']['endpoint'], 'm-s-fresh-t4')
            self.assertIn(('token.account1.json', 'm-s-stale-g4'), self._unassign_calls)
        finally:
            release_first.set()
            if stale_thread is not None:
                stale_thread.join(timeout=3.0)
            q.shutdown(wait=True)

    def test_deadline_enforced_between_fallback_assignments(self) -> None:
        tried: list[str] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            tried.append(accel)
            self.clock.now += 600.0
            return {'ok': False, 'code': 'unavailable'}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            q.start(gpu_order=['G4', 'A100', 'L4'], allow_paid=True, prefer_warm=False, max_minutes=5)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            st = q.status()
            self.assertEqual(tried, ['G4'])
            self.assertEqual(st['state'], 'timeout')
        finally:
            q.shutdown(wait=True)

    def test_churn_cooldown_blocks_assign_attempts(self) -> None:
        for _ in range(CHURN_COOLDOWN_COUNT):
            self.registry.record_churn_event('token.account1.json', 'unassign', 'A100')
        assign_calls: list[str] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            assign_calls.append(accel)
            return {'ok': True, 'account': account, 'endpoint': 'm-s-should-not-run', 'accelerator': accel}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            q.start(gpu_order=['A100'], allow_paid=True, prefer_warm=False, interval_sec=30)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['attempt'] < 1:
                time.sleep(0.02)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['state'] == 'checking':
                time.sleep(0.02)
            self.assertEqual(assign_calls, [])
            st = q.stop()
            self.assertEqual(st['state'], 'stopped')
            self.assertFalse(st['running'])
        finally:
            q.shutdown(wait=True)

    def test_ccu_floor_skips_paid_gpu(self) -> None:
        self._live_runtimes = [{
            'account': 'token.account1.json',
            'endpoint': 'm-s-cpu-only',
            'runtime_id': 'rid-cpu',
            'accelerator': 'CPU',
            'ccu_balance': 0.5,
        }]
        assign_calls: list[str] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            assign_calls.append(accel)
            self._live_runtimes.append({
                'account': account,
                'endpoint': 'm-s-t4-fallback',
                'runtime_id': 'rid-t4',
                'accelerator': accel,
                'ccu_balance': 0.5,
            })
            return {'ok': True, 'account': account, 'endpoint': 'm-s-t4-fallback', 'accelerator': accel}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            q.start(gpu_order=['A100', 'T4'], allow_paid=True, prefer_warm=False)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            self.assertEqual(assign_calls, ['T4'])
            self.assertEqual(q.status()['state'], 'acquired')
        finally:
            q.shutdown(wait=True)

    def test_managed_only_default_does_not_hijack_personal_browser_notebook(self) -> None:
        # Unmanaged external personal L4 running in user's browser
        self._live_runtimes = [{
            'account': 'token.account1.json',
            'endpoint': 'm-s-personal-l4',
            'runtime_id': 'rid-personal',
            'accelerator': 'L4',
            'ccu_balance': 400.0,
        }]
        assign_calls: list[tuple[str, str]] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            assign_calls.append((account, accel))
            return {'ok': False, 'code': 'unavailable'}

        q = self._make_queue(assign_fn=fake_assign)
        try:
            # Default warm_policy='managed_only' must NOT silently adopt personal browser L4
            q.start(gpu_order=['L4'], allow_paid=True, interval_sec=30)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['attempt'] < 1:
                time.sleep(0.02)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['state'] == 'checking':
                time.sleep(0.02)
            st = q.stop()
            self.assertEqual(assign_calls, [('token.account1.json', 'L4')])
            self.assertEqual(self.registry.leases_snapshot(), [])
            self.assertEqual(len(st['detected_external_runtimes']), 1)
            self.assertEqual(st['detected_external_runtimes'][0]['endpoint'], 'm-s-personal-l4')
        finally:
            q.shutdown(wait=True)

    def test_min_vram_gb_rejects_a100_40gb_and_rolls_back(self) -> None:
        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            return {'ok': True, 'account': account, 'endpoint': 'm-s-a100-40g', 'accelerator': 'A100'}

        def fake_probe_40g(account: str, endpoint: str, accel: str, **kwargs) -> dict:
            return {
                'ok': True,
                'accelerator': 'A100',
                'gpu_name': 'NVIDIA A100-SXM4-40GB',
                'vram_gb': 40,
                'vram_verified': True,
            }

        q = self._make_queue(assign_fn=fake_assign, probe_fn=fake_probe_40g)
        try:
            q.start(gpu_order=['A100'], allow_paid=True, warm_policy='disabled', min_vram_gb=80, interval_sec=30)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['attempt'] < 1:
                time.sleep(0.02)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['state'] == 'checking':
                time.sleep(0.02)
            st = q.stop()
            self.assertNotEqual(st['state'], 'acquired')
            self.assertIn(('token.account1.json', 'm-s-a100-40g'), self._unassign_calls)
            self.assertTrue(any('40GB<80GB' in h['detail'] for h in st['history']))
        finally:
            q.shutdown(wait=True)

    def test_rate_limit_cross_round_exponential_backoff_and_attempt_cap(self) -> None:
        calls: list[int] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            calls.append(1)
            return {'ok': False, 'code': 'rate_limited', 'error': 'HTTP 429'}

        q = self._make_queue(assign_fn=fake_assign, max_attempts_per_account=2)
        run_cfg = {
            'gpu_order': ['T4'],
            'account': '',
            'shape': 'HIGH_RAM',
            'interval_sec': 30,
            'max_minutes': 30,
            'allow_paid': False,
            'prefer_warm': False,
            'warm_policy': 'disabled',
            'auto_unassign': True,
            'min_vram_gb': 0,
            'sliding_idle_minutes': 30.0,
            'hard_ttl_minutes': 120.0,
            'label': '',
            'expires_at': self.clock.now + 1800.0,
            'rate_limit_strikes': {},
            'backoff_until': {},
            'disqualified_accounts': set(),
            'attempts_by_account': {},
            'timed_out_pre_eps': {},
        }
        ev = threading.Event()
        with q._lock:
            q._generation = 1
            q._active_cancel = ev
            q._state['running'] = True
        # Round 1: hits 429 -> enters 5-minute (300s) backoff
        done1 = q._run_one_cycle(1, ev, run_cfg)
        self.assertFalse(done1)
        self.assertEqual(len(calls), 1)
        # Round 2 at +60s: still in 300s backoff -> MUST NOT call assign again
        self.clock.now += 60.0
        done2 = q._run_one_cycle(1, ev, run_cfg)
        self.assertFalse(done2)
        self.assertEqual(len(calls), 1)
        # Round 3 at +305s: backoff expired -> calls assign #2 (hits cap=2), next round disqualifies & stops
        self.clock.now += 250.0
        q._run_one_cycle(1, ev, run_cfg)
        self.assertEqual(len(calls), 2)
        self.clock.now += 950.0
        done4 = q._run_one_cycle(1, ev, run_cfg)
        self.assertTrue(done4)
        self.assertEqual(len(calls), 2)
        self.assertEqual(q.status()['state'], 'stopped')

    def test_delayed_timeout_orphan_detected_on_next_round_stops_double_assign(self) -> None:
        calls: list[int] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            calls.append(1)
            return {'ok': False, 'code': 'timeout', 'error': 'timed out'}

        q = self._make_queue(assign_fn=fake_assign)
        run_cfg = {
            'gpu_order': ['G4'],
            'account': '',
            'shape': 'HIGH_RAM',
            'interval_sec': 30,
            'max_minutes': 30,
            'allow_paid': True,
            'prefer_warm': False,
            'warm_policy': 'disabled',
            'auto_unassign': True,
            'min_vram_gb': 0,
            'sliding_idle_minutes': 30.0,
            'hard_ttl_minutes': 120.0,
            'label': '',
            'expires_at': self.clock.now + 1800.0,
            'rate_limit_strikes': {},
            'backoff_until': {},
            'disqualified_accounts': set(),
            'attempts_by_account': {},
            'timed_out_pre_eps': {},
        }
        ev = threading.Event()
        with q._lock:
            q._generation = 1
            q._active_cancel = ev
            q._state['running'] = True
        # Round 1: times out, immediate rescan finds nothing yet
        self.assertFalse(q._run_one_cycle(1, ev, run_cfg))
        self.assertEqual(len(calls), 1)
        # Delayed paid G4 shows up before round 2
        self._live_runtimes = [{
            'account': 'token.account1.json',
            'endpoint': 'm-s-late-orphan-g4',
            'runtime_id': 'rid-orphan',
            'accelerator': 'G4',
            'ccu_balance': 800.0,
        }]
        self.clock.now += 45.0
        # Round 2: detects delayed orphan, disqualifies account, does NOT call assign again!
        done2 = q._run_one_cycle(1, ev, run_cfg)
        self.assertTrue(done2)
        self.assertEqual(len(calls), 1)
        st = q.status()
        self.assertEqual(len(st['orphan_warnings']), 1)
        self.assertEqual(st['orphan_warnings'][0]['endpoint'], 'm-s-late-orphan-g4')

    def test_tick_leases_respects_kernel_busy_and_v1_traffic_and_18m_kernel_keepalive(self) -> None:
        self._live_runtimes = [{
            'account': 'token.account1.json',
            'endpoint': 'm-s-browser-l4',
            'runtime_id': 'rid-l4',
            'accelerator': 'L4',
            'ccu_balance': 400.0,
        }]
        ka_payloads: list[dict] = []
        kernel_state = {'busy': True, 'last_activity': None}

        def kernel_runner(mode: str, payload: dict) -> dict:
            if mode == 'unassign':
                self._unassign_calls.append((str(payload.get('account') or ''), str(payload.get('endpoint') or '')))
                return {'ok': True, 'released': True}
            if mode == 'keepalive':
                ka_payloads.append(dict(payload))
                out = {'ok': True, 'kernel_busy': kernel_state['busy']}
                if kernel_state['last_activity'] is not None:
                    out['kernel_last_activity'] = kernel_state['last_activity']
                return out
            return {
                'ok': True,
                'accounts_scanned': list(self._accounts),
                'runtimes': [dict(x) for x in self._live_runtimes],
                'errors': [],
            }

        reg = ColabRuntimeRegistry(self.config, root=self.root, runner_fn=kernel_runner, clock_fn=self.clock)
        reg.adopt_runtime(account='account1', endpoint='m-s-browser-l4', idle_release_sec=600, hard_ttl_minutes=120)
        # Advance past 600s idle threshold, but remote Jupyter kernel is busy running a user cell -> MUST NOT unassign!
        self.clock.now += 650.0
        acts = reg.tick_leases(active_task_endpoints=set(), min_tick_interval_sec=0)
        self.assertEqual(self._unassign_calls, [])
        self.assertTrue(any(a['action'] == 'idle_deferred_kernel_active' for a in acts))

        # Now kernel becomes idle, advance 700s, BUT /v1 model inference happened 100s ago -> MUST NOT unassign!
        kernel_state['busy'] = False
        self.clock.now += 700.0
        acts2 = reg.tick_leases(
            active_task_endpoints=set(),
            service_last_used_by_endpoint={'m-s-browser-l4': self.clock.now - 100.0},
            min_tick_interval_sec=0,
        )
        self.assertEqual(self._unassign_calls, [])
        # Also verify 18-minute (1080s) kernel keepalive flag fired since > 1350s elapsed since adopt
        self.assertTrue(any(p.get('exec_kernel') is True for p in ka_payloads))
        self.assertTrue(any(a['action'] == 'keepalive_reserved' for a in acts2))

        # Advance another 700s with no /v1 traffic and idle kernel -> now safely unassigns on idle_timeout
        self.clock.now += 700.0
        acts3 = reg.tick_leases(active_task_endpoints=set(), min_tick_interval_sec=0)
        self.assertEqual(len(self._unassign_calls), 1)
        self.assertTrue(any(a['action'] == 'auto_unassign_idle_timeout' for a in acts3))
        # Shared per-account lock returns identical lock instance for same normalized account
        self.assertIs(reg.account_assign_lock('account1'), reg.account_assign_lock('token.account1.json'))

    def test_assign_snippet_enforces_standard_shape_for_g4_h100_l4_and_skips_ineligible_pairs(self) -> None:
        from compute.colab_queue import _ASSIGN_ONE_SNIPPET

        # Verify snippet guards Shape.HIGH_RAM to A100/T4 only and checks ccu-info ineligibleGpus
        self.assertIn("if accel_key in ('A100', 'T4')", _ASSIGN_ONE_SNIPPET)
        self.assertIn("ineligibleGpus", _ASSIGN_ONE_SNIPPET)

        # Cross-round ineligible_gpu caching: account1 rejects H100 once, skipped on round 2 without wasting budget
        self._accounts = ['token.account1.json', 'token.account2.json']
        calls: list[tuple[str, str]] = []

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            calls.append((account, accel))
            if account == 'token.account1.json' and accel == 'H100':
                return {'ok': False, 'code': 'ineligible_gpu', 'error': 'Account tier excludes H100'}
            return {'ok': False, 'code': 'unavailable', 'error': 'HTTP 503 Service Unavailable'}

        q = self._make_queue(assign_fn=fake_assign)
        ev = threading.Event()
        run_cfg = {
            'gpu_order': ['H100'],
            'account': '',
            'shape': 'STANDARD',
            'allow_paid': True,
            'warm_policy': 'disabled',
            'auto_unassign': True,
            'min_vram_gb': 80,
            'sliding_idle_minutes': 20.0,
            'hard_ttl_minutes': 120.0,
            'label': '',
            'expires_at': self.clock.now + 1800.0,
        }
        with q._lock:
            q._generation = 1
            q._active_cancel = ev
            q._state['running'] = True
        # Round 1: tries both account1 (ineligible_gpu) and account2 (unavailable)
        self.assertFalse(q._run_one_cycle(1, ev, run_cfg))
        self.assertEqual(calls, [('token.account1.json', 'H100'), ('token.account2.json', 'H100')])
        self.assertEqual(run_cfg['attempts_by_account'].get('token.account1.json', 0), 0)
        # Round 2: skips account1/H100 permanently, only probes account2/H100
        self.clock.now += 45.0
        self.assertFalse(q._run_one_cycle(1, ev, run_cfg))
        self.assertEqual(
            calls,
            [
                ('token.account1.json', 'H100'),
                ('token.account2.json', 'H100'),
                ('token.account2.json', 'H100'),
            ],
        )

    def test_queue_stops_cleanly_when_all_accounts_ineligible_for_requested_gpus(self) -> None:
        self._accounts = ['token.account1.json']

        def fake_assign(account: str, accel: str, shape: str, **kwargs) -> dict:
            return {'ok': False, 'code': 'ineligible_gpu', 'error': 'Account tier excludes H100'}

        q = self._make_queue(assign_fn=fake_assign)
        ev = threading.Event()
        run_cfg = {
            'gpu_order': ['H100'],
            'account': '',
            'shape': 'STANDARD',
            'allow_paid': True,
            'warm_policy': 'disabled',
            'auto_unassign': True,
            'min_vram_gb': 80,
            'sliding_idle_minutes': 20.0,
            'hard_ttl_minutes': 120.0,
            'label': '',
            'expires_at': self.clock.now + 1800.0,
        }
        with q._lock:
            q._generation = 1
            q._active_cancel = ev
            q._state['running'] = True
        self.assertTrue(q._run_one_cycle(1, ev, run_cfg))
        st = q.status()
        self.assertEqual(st['state'], 'stopped')
        self.assertFalse(st['running'])


class DesktopShortcutTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_windows_pyw_launcher_generation(self) -> None:
        pyw = desktop_shortcut._ensure_windows_pyw_launcher(self.root, code_root=self.root)
        self.assertTrue(pyw.is_file())
        content = pyw.read_text(encoding='utf8')
        self.assertIn('desktop.main(["up"])', content)
        self.assertIn('AETHERHUB_HOME', content)
        self.assertIn('launcher.log', content)
        self.assertIn('MessageBoxW', content)

    def test_uvx_transient_install_refuses_ephemeral_shortcut(self) -> None:
        with mock.patch('compute.update_check.detect_install_mode', return_value='uvx'):
            st = desktop_shortcut.shortcut_status(self.root, code_root=self.root)
            self.assertFalse(st['can_create'])
            self.assertIn('uvx', st['blocked_reason'])
            with self.assertRaises(Attention):
                desktop_shortcut.create_shortcuts(self.root, code_root=self.root)

    def test_windows_icon_fallback_without_pillow_and_linux_escaping(self) -> None:
        # Missing Pillow must not crash icon helper
        with mock.patch('desktop.ensure_app_icon', side_effect=ImportError('No module named PIL')):
            ico = desktop_shortcut._resolve_windows_icon_optional(self.root, code_root=self.root)
            self.assertIsNone(ico)
        # Freedesktop Exec= argument escaping handles $, ", `, \, and %
        escaped = desktop_shortcut._escape_desktop_exec_arg('/tmp/a$b"c%d\\e')
        self.assertIn('\\$', escaped)
        self.assertIn('\\"', escaped)
        self.assertIn('%%', escaped)
        self.assertIn('\\\\', escaped)

    def test_shortcut_status_and_remove_with_mocked_targets(self) -> None:
        desk = self.root / 'Desktop' / 'AetherHub.lnk'
        menu = self.root / 'Programs' / 'AetherHub.lnk'
        desk.parent.mkdir(parents=True, exist_ok=True)
        menu.parent.mkdir(parents=True, exist_ok=True)
        fake_targets = {
            'platform': 'windows',
            'supported': True,
            'desktop_path': desk,
            'start_menu_path': menu,
            'launcher_path': self.root / 'launch_aetherhub.pyw',
        }
        with mock.patch.object(desktop_shortcut, '_target_paths', return_value=fake_targets):
            st0 = desktop_shortcut.shortcut_status(self.root)
            self.assertFalse(st0['exists'])
            desk.write_bytes(b'dummy')
            menu.write_bytes(b'dummy')
            st1 = desktop_shortcut.shortcut_status(self.root)
            self.assertTrue(st1['desktop_exists'])
            self.assertTrue(st1['start_menu_exists'])
            res = desktop_shortcut.remove_shortcuts(self.root)
            self.assertTrue(res['ok'])
            self.assertFalse(res['exists'])
            self.assertEqual(len(res['removed']), 2)
            self.assertEqual(res['failed'], [])

    def test_shortcut_remove_reports_unlink_failure(self) -> None:
        desk = self.root / 'Desktop' / 'AetherHub.lnk'
        desk.parent.mkdir(parents=True, exist_ok=True)
        desk.write_bytes(b'locked')
        fake_targets = {
            'platform': 'windows',
            'supported': True,
            'desktop_path': desk,
            'start_menu_path': None,
            'launcher_path': self.root / 'launch_aetherhub.pyw',
        }
        with (
            mock.patch.object(desktop_shortcut, '_target_paths', return_value=fake_targets),
            mock.patch.object(Path, 'unlink', side_effect=PermissionError('locked')),
        ):
            res = desktop_shortcut.remove_shortcuts(self.root)
            self.assertFalse(res['ok'])
            self.assertEqual(len(res['failed']), 1)
            self.assertIn('error', res)


class ColabQueueAndShortcutRoutesTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self._env_patch = mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}, clear=False)
        self._env_patch.start()
        config = {
            'host': '127.0.0.1',
            'port': 18090,
            'workbench_root': str(self.root),
            'colab_settings': {'gpu_order': ['G4', 'A100', 'L4']},
        }
        return backend_app.create_app(config)

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._env_patch.stop()
        self._tmp.cleanup()

    async def test_queue_endpoints_and_literal_bool_paid_guard(self) -> None:
        base_hdr = {'Host': '127.0.0.1:18090', 'Origin': 'http://127.0.0.1:18090'}
        st_resp = await self.client.get('/api/state', headers={'Host': '127.0.0.1:18090'})
        self.assertEqual(st_resp.status, 200)
        st_data = await st_resp.json()
        csrf = st_data['csrf']
        self.assertIn('colab_queue', st_data)

        q_resp = await self.client.get('/api/colab/queue', headers={'Host': '127.0.0.1:18090'})
        self.assertEqual(q_resp.status, 200)
        q_data = await q_resp.json()
        self.assertFalse(q_data['queue']['running'])

        for bad_val in (False, 'false', '0', 1):
            deny_resp = await self.client.post(
                '/api/colab/queue/start',
                json={'gpu_order': ['G4'], 'allow_paid': bad_val},
                headers={**base_hdr, 'X-Workbench-Token': csrf},
            )
            self.assertEqual(deny_resp.status, 409)

        stop_resp = await self.client.post(
            '/api/colab/queue/stop',
            json={},
            headers={**base_hdr, 'X-Workbench-Token': csrf},
        )
        self.assertEqual(stop_resp.status, 200)

    async def test_desktop_shortcut_rejects_forwarded_requests(self) -> None:
        st_resp = await self.client.get('/api/state', headers={'Host': '127.0.0.1:18090'})
        self.assertEqual(st_resp.status, 200)
        csrf = (await st_resp.json())['csrf']

        resp = await self.client.post(
            '/api/desktop/shortcut',
            json={'desktop': True},
            headers={
                'Host': '127.0.0.1:18090',
                'Origin': 'http://127.0.0.1:18090',
                'X-Workbench-Token': csrf,
                'X-Forwarded-For': '203.0.113.9',
            },
        )
        self.assertEqual(resp.status, 403)


if __name__ == '__main__':
    unittest.main()
