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

        def fake_runner(snippet: str, args: list[str], timeout: int = 30) -> dict:
            # Distinguish scan vs action snippets
            if len(args) >= 3 and args[2] in {'unassign', 'keepalive'}:
                return {'ok': True, 'released': True}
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

    def test_normalize_gpu_order_deduplicates_and_filters(self) -> None:
        self.assertEqual(normalize_gpu_order(['g4', 'INVALID', 'a100', 'G4', 't4']), ['G4', 'A100', 'T4'])
        self.assertEqual(normalize_gpu_order('h100, l4'), ['H100', 'L4'])

    def test_paid_gpu_requires_explicit_allow_paid(self) -> None:
        q = ColabAcquireQueue(self.config, root=self.root, registry=self.registry, clock_fn=self.clock)
        with self.assertRaises(Attention):
            q.start(gpu_order=['G4', 'A100'], allow_paid=False)

    def test_interval_is_clamped_to_safe_minimum(self) -> None:
        done = threading.Event()

        def fake_assign(account: str, accel: str, shape: str) -> dict:
            done.set()
            return {'ok': True, 'account': account, 'endpoint': 'm-s-t4-clamp', 'accelerator': accel}

        q = ColabAcquireQueue(
            self.config, root=self.root, registry=self.registry, assign_fn=fake_assign, clock_fn=self.clock,
        )
        try:
            st = q.start(gpu_order=['T4'], interval_sec=1, allow_paid=False)
            self.assertEqual(st['interval_sec'], MIN_INTERVAL_SEC)
            self.assertTrue(done.wait(timeout=3.0))
        finally:
            q.shutdown(wait=True)

    def test_warm_reuse_preferred_before_assign(self) -> None:
        self._live_runtimes = [{
            'account': 'token.account1.json',
            'endpoint': 'm-s-warm-a100',
            'runtime_id': 'rid1',
            'accelerator': 'A100',
            'ccu_balance': 500.0,
        }]
        assign_calls: list[tuple[str, str]] = []

        def fake_assign(account: str, accel: str, shape: str) -> dict:
            assign_calls.append((account, accel))
            return {'ok': False, 'code': 'unavailable'}

        q = ColabAcquireQueue(
            self.config, root=self.root, registry=self.registry, assign_fn=fake_assign, clock_fn=self.clock,
        )
        try:
            q.start(gpu_order=['G4', 'A100'], allow_paid=True, prefer_warm=True)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            st = q.status()
            self.assertEqual(st['state'], 'acquired')
            self.assertEqual(st['acquired_runtime']['mode'], 'warm_reused')
            self.assertEqual(st['acquired_runtime']['endpoint'], 'm-s-warm-a100')
            self.assertEqual(assign_calls, [])
            # Lease should be automatically adopted
            leases = self.registry.leases_snapshot()
            self.assertEqual(len(leases), 1)
            self.assertEqual(leases[0]['endpoint'], 'm-s-warm-a100')
        finally:
            q.shutdown(wait=True)

    def test_priority_fallback_assign_and_auto_lease(self) -> None:
        tried: list[str] = []

        def fake_assign(account: str, accel: str, shape: str) -> dict:
            tried.append(accel)
            if accel == 'G4':
                return {'ok': False, 'code': 'unavailable', 'error': 'no G4 capacity'}
            if accel == 'A100':
                self._live_runtimes = [{
                    'account': account,
                    'endpoint': 'm-s-new-a100',
                    'runtime_id': 'rid2',
                    'accelerator': 'A100',
                    'ccu_balance': 990.0,
                }]
                return {
                    'ok': True,
                    'account': account,
                    'endpoint': 'm-s-new-a100',
                    'accelerator': 'A100',
                    'ccu_balance': 990.0,
                }
            return {'ok': False, 'code': 'unavailable'}

        q = ColabAcquireQueue(
            self.config, root=self.root, registry=self.registry, assign_fn=fake_assign, clock_fn=self.clock,
        )
        try:
            q.start(gpu_order=['G4', 'A100', 'L4'], allow_paid=True, prefer_warm=False)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            st = q.status()
            self.assertEqual(tried, ['G4', 'A100'])
            self.assertEqual(st['state'], 'acquired')
            self.assertEqual(st['acquired_runtime']['mode'], 'assigned')
            self.assertEqual(st['acquired_runtime']['accelerator'], 'A100')
            self.assertEqual(st['acquired_runtime']['endpoint'], 'm-s-new-a100')
            leases = self.registry.leases_snapshot()
            self.assertEqual(len(leases), 1)
            self.assertTrue(leases[0]['auto_unassign'])
        finally:
            q.shutdown(wait=True)

    def test_churn_cooldown_blocks_assign_attempts(self) -> None:
        for _ in range(CHURN_COOLDOWN_COUNT):
            self.registry.record_churn_event('token.account1.json', 'unassign', 'A100')
        assign_calls: list[str] = []

        def fake_assign(account: str, accel: str, shape: str) -> dict:
            assign_calls.append(accel)
            return {'ok': True, 'account': account, 'endpoint': 'm-s-should-not-run', 'accelerator': accel}

        q = ColabAcquireQueue(
            self.config, root=self.root, registry=self.registry, assign_fn=fake_assign, clock_fn=self.clock,
        )
        try:
            q.start(gpu_order=['A100'], allow_paid=True, prefer_warm=False, interval_sec=30)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['attempt'] < 1:
                time.sleep(0.02)
            # Wait briefly for first cycle to complete and enter queued sleep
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

        def fake_assign(account: str, accel: str, shape: str) -> dict:
            assign_calls.append(accel)
            return {'ok': True, 'account': account, 'endpoint': 'm-s-t4-fallback', 'accelerator': accel}

        q = ColabAcquireQueue(
            self.config, root=self.root, registry=self.registry, assign_fn=fake_assign, clock_fn=self.clock,
        )
        try:
            q.start(gpu_order=['A100', 'T4'], allow_paid=True, prefer_warm=False)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and q.status()['running']:
                time.sleep(0.02)
            # Paid A100 skipped due to 0.5 < 2.0 floor, free T4 assigned
            self.assertEqual(assign_calls, ['T4'])
            self.assertEqual(q.status()['state'], 'acquired')
        finally:
            q.shutdown(wait=True)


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
            self.assertFalse(res['exists'])
            self.assertEqual(len(res['removed']), 2)


class ColabQueueAndShortcutRoutesTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        config = {
            'host': '127.0.0.1',
            'port': 18090,
            'workbench_root': str(self.root),
            'colab_settings': {'gpu_order': ['G4', 'A100', 'L4']},
        }
        return backend_app.create_app(config)

    async def tearDownAsync(self) -> None:
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_queue_endpoints_and_paid_guard(self) -> None:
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

        # Starting a paid GPU queue without allow_paid=True must fail with 409 (Attention)
        deny_resp = await self.client.post(
            '/api/colab/queue/start',
            json={'gpu_order': ['G4'], 'allow_paid': False},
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

        # Forwarded header simulates non-loopback proxy -> must be blocked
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
