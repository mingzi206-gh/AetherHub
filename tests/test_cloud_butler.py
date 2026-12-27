"""Unit and end-to-end integration tests for Colab Runtime Butler and Detached Cloud Task Runner."""
import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from aiohttp import web

import app as web_app
from compute.cloud_tasks import CloudTaskManager, REMOTE_TASK_RUNNER_PY
from compute.colab_runtimes import ColabRuntimeRegistry
from gateway import Attention
import jobs
import mcp_server


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class ColabRuntimeButlerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.clock = FakeClock()
        self.live_runtimes = [
            {
                'account': 'token.account3.json',
                'endpoint': 'm-s-ext-a100',
                'runtime_id': 'rid-ext-a100',
                'accelerator': 'A100',
                'ccu_balance': 85.5,
            },
            {
                'account': 'token.account1.json',
                'endpoint': 'm-s-free-t4',
                'runtime_id': 'rid-free-t4',
                'accelerator': 'T4',
                'ccu_balance': 0.0,
            },
        ]
        self.helper_calls = []

        def fake_runner(mode, payload):
            self.helper_calls.append((mode, dict(payload)))
            if mode == 'scan':
                return {
                    'ok': True,
                    'accounts_scanned': ['token.account1.json', 'token.account3.json'],
                    'runtimes': list(self.live_runtimes),
                    'errors': [],
                }
            if mode == 'keepalive':
                ep = payload.get('endpoint')
                exists = any(r['endpoint'] == ep for r in self.live_runtimes)
                return {'ok': exists, 'status': 200 if exists else 404, 'gone': not exists, 'endpoint': ep}
            if mode == 'unassign':
                ep = payload.get('endpoint')
                before = len(self.live_runtimes)
                self.live_runtimes = [r for r in self.live_runtimes if r['endpoint'] != ep]
                return {'ok': True, 'released': len(self.live_runtimes) < before, 'endpoint': ep}
            raise AssertionError(f'Unexpected mode: {mode}')

        class FakeDelivery:
            def services_snapshot(self):
                return {
                    'svc-t4': {
                        'status': 'ready',
                        'machine': 'colab-t4',
                        'colab_account': 'token.account1.json',
                        'colab_endpoint': 'm-s-free-t4',
                        'colab_runtime_id': 'rid-free-t4',
                    }
                }

            def dismiss_service(self, _sid):
                pass

        self.cfg = {'workbench_root': str(self.root), 'colab_settings': {'idle_release_sec': 1800}}
        self.reg = ColabRuntimeRegistry(
            self.cfg,
            root=self.root,
            delivery=FakeDelivery(),
            runner_fn=fake_runner,
            clock_fn=self.clock,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_scan_flags_unmanaged_high_burn_a100_and_adopt_clears_warning_with_persistence(self):
        scan = self.reg.list_runtimes(force=True)
        self.assertEqual(scan['total_runtimes'], 2)
        self.assertEqual(scan['unmanaged_count'], 1)
        self.assertEqual(scan['burning_count'], 1)
        a100 = next(r for r in scan['runtimes'] if r['endpoint'] == 'm-s-ext-a100')
        t4 = next(r for r in scan['runtimes'] if r['endpoint'] == 'm-s-free-t4')
        self.assertTrue(a100['burning_warning'])
        self.assertFalse(a100['managed_by_aetherhub'])
        self.assertEqual(a100['estimated_ccu_per_hour'], 13.0)
        self.assertTrue(t4['managed_by_aetherhub'])
        self.assertFalse(t4['burning_warning'])

        # Adopt external browser A100 with 30m reservation for liyu-shootout
        adopted = self.reg.adopt_runtime(
            account='account3',
            endpoint='m-s-ext-a100',
            owner_project='liyu-shootout',
            reserve_minutes=30,
        )
        self.assertTrue(adopted['ok'])
        self.assertEqual(adopted['lease']['owner_project'], 'liyu-shootout')
        self.assertAlmostEqual(adopted['lease']['remaining_sec'], 1800.0, delta=1.0)

        # Reloading from private/colab-runtime-leases.json preserves lease
        reg2 = ColabRuntimeRegistry(self.cfg, root=self.root, runner_fn=self.reg._runner_fn, clock_fn=self.clock)
        self.assertEqual(len(reg2.leases_snapshot()), 1)
        self.assertEqual(reg2.leases_snapshot()[0]['endpoint'], 'm-s-ext-a100')

        scan2 = self.reg.list_runtimes(force=True)
        self.assertEqual(scan2['burning_count'], 0)

    def test_tick_leases_protects_active_tasks_then_auto_unassigns_when_reservation_expires(self):
        self.reg.adopt_runtime(
            account='account3',
            endpoint='m-s-ext-a100',
            owner_project='liyu-shootout',
            reserve_minutes=30,
            idle_release_sec=3600,
        )

        # Even if clock passes 35m while a background cloud task is actively running on this endpoint,
        # tick_leases MUST NOT unassign it!
        self.clock.advance(35 * 60)
        acts_busy = self.reg.tick_leases(active_task_endpoints={'m-s-ext-a100'}, min_tick_interval_sec=0)
        self.assertTrue(any(r['endpoint'] == 'm-s-ext-a100' for r in self.live_runtimes))
        self.assertTrue(any(a['action'] == 'keepalive_active_task' for a in acts_busy))

        # Once no active task is running and reservation is expired, tick_leases auto-unassigns & emits alert
        self.clock.advance(60)
        acts_expired = self.reg.tick_leases(active_task_endpoints=set(), min_tick_interval_sec=0)
        self.assertTrue(any(a['action'] == 'auto_unassign_reservation_expired' and a['released'] for a in acts_expired))
        self.assertFalse(any(r['endpoint'] == 'm-s-ext-a100' for r in self.live_runtimes))
        self.assertEqual(self.reg.leases_snapshot(), [])
        alerts = self.reg.alerts_snapshot()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]['kind'], 'colab_runtime_unassigned')
        self.assertEqual(alerts[0]['reason'], 'reservation_expired')

    def test_tick_leases_auto_unassigns_adopted_runtime_on_idle_timeout_and_manual_unassign(self):
        # Adopt without countdown (reserve_minutes=0), relying on 1800s idle_release_sec
        self.reg.adopt_runtime(account='account3', endpoint='m-s-ext-a100', reserve_minutes=0, idle_release_sec=1800)
        self.clock.advance(1805)
        acts = self.reg.tick_leases(active_task_endpoints=set(), min_tick_interval_sec=0)
        self.assertTrue(any(a['action'] == 'auto_unassign_idle_timeout' and a['released'] for a in acts))
        self.assertFalse(any(r['endpoint'] == 'm-s-ext-a100' for r in self.live_runtimes))

        # Direct manual unassign works on remaining runtime without prior adoption
        un = self.reg.unassign_runtime(account='account1', endpoint='m-s-free-t4')
        self.assertTrue(un['released'])
        self.assertEqual(self.live_runtimes, [])


class DetachedCloudTaskRunnerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_validation_rejects_bad_urls_traversal_and_empty_task(self):
        mgr = CloudTaskManager({'workbench_root': str(self.root)}, root=self.root)
        with self.assertRaises(Attention):
            mgr.submit_task(target='colab')
        with self.assertRaises(Attention):
            mgr.submit_task(target='colab', downloads=[{'url': 'file:///etc/passwd'}])
        with self.assertRaises(Attention):
            mgr.submit_task(target='colab', downloads=[{'url': 'https://example.com/a.bin', 'dest': '../../evil.bin'}])

    def test_real_remote_runner_downloads_file_and_executes_script_detached(self):
        # Spin up a tiny local HTTP server serving a test shard
        payload_bytes = b'WAN22_SHARD_HEADER_' + b'X' * 4096

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Length', str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)

            def log_message(self, *_args):
                pass

        httpd = HTTPServer(('127.0.0.1', 0), _Handler)
        http_port = httpd.server_address[1]
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()

        try:
            sim_content = self.root / 'sim_content'
            sim_work = sim_content / 'work'
            sim_content.mkdir(parents=True)

            live = [{'account': 'token.account3.json', 'endpoint': 'm-s-a100', 'runtime_id': 'rid1', 'accelerator': 'A100', 'ccu_balance': 50.0}]

            def fake_runner(mode, payload):
                if mode == 'scan':
                    return {'ok': True, 'accounts_scanned': ['token.account3.json'], 'runtimes': list(live), 'errors': []}
                if mode == 'keepalive':
                    return {'ok': True, 'status': 200, 'endpoint': payload.get('endpoint')}
                return {'ok': True, 'released': True}

            reg = ColabRuntimeRegistry({'workbench_root': str(self.root)}, root=self.root, runner_fn=fake_runner)

            # Simulate Colab Jupyter Contents API + short detached bootstrap using REAL REMOTE_TASK_RUNNER_PY
            def local_colab_io(op, _acc, _ep, req):
                tdir = sim_content / req['rel_dir']
                if op == 'submit':
                    tdir.mkdir(parents=True, exist_ok=True)
                    (tdir / 'payload.json').write_text(req['payload_json'], encoding='utf8')
                    (tdir / 'runner.py').write_text(req['runner_py'], encoding='utf8')
                    boot_log = (tdir / 'boot.log').open('ab')
                    proc = subprocess.Popen(
                        [sys.executable, '-u', str(tdir / 'runner.py')],
                        cwd=str(tdir),
                        stdout=boot_log,
                        stderr=boot_log,
                        stdin=subprocess.DEVNULL,
                        start_new_session=(os.name != 'nt'),
                    )
                    boot_log.close()
                    return {'ok': True, 'pid': proc.pid}
                if op == 'poll':
                    st_file = tdir / 'status.json'
                    log_file = tdir / 'task.log'
                    st = json.loads(st_file.read_text(encoding='utf8')) if st_file.is_file() else {}
                    lines = log_file.read_text(encoding='utf8', errors='replace').splitlines() if log_file.is_file() else []
                    tail = max(1, min(int(req.get('tail_lines') or 40), 120))
                    return {'ok': True, 'status': st, 'log_tail': '\n'.join(lines[-tail:]), 'total_log_lines': len(lines), 'alive': None}
                if op == 'cancel':
                    return {'ok': True, 'cancelled': True}
                raise AssertionError(op)

            mgr = CloudTaskManager(
                {'workbench_root': str(self.root)},
                root=self.root,
                colab_registry=reg,
                colab_io_fn=local_colab_io,
            )

            sub = mgr.submit_task(
                target='colab',
                account='account3',
                workdir=str(sim_work),
                downloads=[{'url': f'http://127.0.0.1:{http_port}/wan22_shard.bin', 'filename': 'wan22_shard.bin'}],
                script=(
                    'from pathlib import Path\n'
                    'p = Path("wan22_shard.bin")\n'
                    'data = p.read_bytes()\n'
                    'print("VERIFIED_SHARD_LEN", len(data))\n'
                    'Path("done.txt").write_text(str(len(data)), encoding="utf8")\n'
                ),
                label='Wan 2.2 shard download & render smoke',
                use_drive_cache=False,
                reserve_minutes_after=25,
            )
            self.assertTrue(sub['submitted'])
            task_id = sub['task']['task_id']

            # Poll until real detached runner finishes
            deadline = time.monotonic() + 20.0
            polled = None
            while time.monotonic() < deadline:
                polled = mgr.poll_task(task_id, tail_lines=30)
                if polled['task']['stage'] in {'completed', 'failed'}:
                    break
                time.sleep(0.25)

            self.assertIsNotNone(polled)
            self.assertEqual(polled['task']['stage'], 'completed', polled)
            self.assertEqual(polled['task']['exit_code'], 0)
            self.assertIn('VERIFIED_SHARD_LEN 4115', polled['log_tail'])
            self.assertEqual((sim_work / 'done.txt').read_text(encoding='utf8'), '4115')
            self.assertEqual(polled['task']['downloads'][0]['status'], 'done')

            # Cached final log tail remains available even with refresh=False
            cached = mgr.poll_task(task_id, refresh=False)
            self.assertIn('VERIFIED_SHARD_LEN 4115', cached['log_tail'])
            # Post-task reservation lease is active on m-s-a100
            self.assertEqual(len(reg.leases_snapshot()), 1)
            self.assertEqual(reg.leases_snapshot()[0]['endpoint'], 'm-s-a100')
        finally:
            httpd.shutdown()
            httpd.server_close()


class CloudButlerMcpAndHttpIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        with socket.socket() as s:
            s.bind(('127.0.0.1', 0))
            self.port = s.getsockname()[1]

        self._prev_pause = os.environ.get('AETHERHUB_PAUSE_STATUS_PROBES')
        os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = '1'
        self._loop_ready = threading.Event()
        self._stop_event = None
        self._bg_loop = None
        self._live_runtimes = [
            {'account': 'token.account3.json', 'endpoint': 'm-s-web-a100', 'runtime_id': 'rid-web', 'accelerator': 'A100', 'ccu_balance': 92.0}
        ]
        self._task_state = {'stage': 'running', 'pid': 4242, 'heartbeat_at': time.time(), 'exit_code': None}

        def fake_colab_runner(mode, payload):
            if mode == 'scan':
                return {'ok': True, 'accounts_scanned': ['token.account3.json'], 'runtimes': list(self._live_runtimes), 'errors': []}
            if mode == 'keepalive':
                return {'ok': True, 'status': 200, 'endpoint': payload.get('endpoint')}
            if mode == 'unassign':
                ep = payload.get('endpoint')
                self._live_runtimes = [r for r in self._live_runtimes if r['endpoint'] != ep]
                return {'ok': True, 'released': True, 'endpoint': ep}
            raise AssertionError(mode)

        def fake_colab_io(op, _acc, _ep, _req):
            if op == 'submit':
                return {'ok': True, 'pid': 4242}
            if op == 'poll':
                return {'ok': True, 'status': dict(self._task_state), 'log_tail': '[12:00:00] aria2c 100%', 'total_log_lines': 1, 'alive': True}
            if op == 'cancel':
                return {'ok': True, 'cancelled': True}
            raise AssertionError(op)

        def _run_server():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._bg_loop = loop
            self._stop_event = asyncio.Event()

            async def _serve():
                cfg = {
                    'host': '127.0.0.1',
                    'port': self.port,
                    'workbench_root': str(self.root),
                    'local_ollama_url': 'http://127.0.0.1:11434',
                    'local_llama_url': '',
                    'local_llama_server_path': '',
                    'local_engine': 'auto',
                }
                mgr = jobs.JobManager(self.root, cfg)
                app = web_app.create_app(cfg, mgr)
                app[web_app.COLAB_REGISTRY_KEY]._runner_fn = fake_colab_runner
                app[web_app.CLOUD_TASKS_KEY]._colab_io_fn = fake_colab_io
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
        self._thread.join(timeout=6)
        if self._prev_pause is None:
            os.environ.pop('AETHERHUB_PAUSE_STATUS_PROBES', None)
        else:
            os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = self._prev_pause
        self._tmp.cleanup()

    async def _call(self, name: str, arguments: dict) -> tuple[dict, bool]:
        resp = await asyncio.to_thread(
            self.server.handle_message,
            {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': name, 'arguments': arguments}},
        )
        res = resp['result']
        return json.loads(res['content'][0]['text']), bool(res['isError'])

    async def test_mcp_colab_runtimes_and_cloud_task_full_flow(self):
        # 1. List discovers unmanaged A100 burning ~13 CU/hr
        listed, err = await self._call('aetherhub_colab_runtimes', {'action': 'list', 'refresh': True})
        self.assertFalse(err, listed)
        self.assertEqual(listed['burning_count'], 1)
        self.assertEqual(listed['runtimes'][0]['endpoint'], 'm-s-web-a100')

        # 2. Adopt with 30m reservation countdown (explicitly enable host paid-Colab MCP guardrail for A100)
        prev_allow_paid = os.environ.get('AETHERHUB_MCP_ALLOW_PAID')
        os.environ['AETHERHUB_MCP_ALLOW_PAID'] = '1'
        try:
            adopted, err = await self._call('aetherhub_colab_runtimes', {
                'action': 'adopt',
                'account': 'account3',
                'reserve_minutes': 30,
                'owner_project': 'liyu-shootout',
            })
            self.assertFalse(err, adopted)
            self.assertEqual(adopted['lease']['owner_project'], 'liyu-shootout')

            # 3. Submit detached cloud task with aria2c download
            submitted, err = await self._call('aetherhub_cloud_task', {
                'action': 'submit',
                'target': 'colab',
                'command': 'python render_wan22.py',
                'downloads': [{'url': 'https://huggingface.co/example/wan22.safetensors'}],
                'label': 'Gate 7 Wan 2.2 I2V',
            })
            self.assertFalse(err, submitted)
            tid = submitted['task']['task_id']
        finally:
            if prev_allow_paid is None:
                os.environ.pop('AETHERHUB_MCP_ALLOW_PAID', None)
            else:
                os.environ['AETHERHUB_MCP_ALLOW_PAID'] = prev_allow_paid

        # 4. Poll status + list + cancel
        st, err = await self._call('aetherhub_cloud_task', {'action': 'status', 'task_id': tid})
        self.assertFalse(err, st)
        self.assertEqual(st['task']['stage'], 'running')
        self.assertIn('aria2c 100%', st['log_tail'])

        tasks_list, err = await self._call('aetherhub_cloud_task', {'action': 'list'})
        self.assertFalse(err, tasks_list)
        self.assertEqual(len(tasks_list['tasks']), 1)

        cancelled, err = await self._call('aetherhub_cloud_task', {'action': 'cancel', 'task_id': tid})
        self.assertFalse(err, cancelled)
        self.assertTrue(cancelled['cancelled'])
        self.assertEqual(cancelled['task']['stage'], 'cancelled')

        # 5. Unassign runtime to stop CU billing
        un, err = await self._call('aetherhub_colab_runtimes', {'action': 'unassign', 'account': 'account3', 'endpoint': 'm-s-web-a100'})
        self.assertFalse(err, un)
        self.assertTrue(un['released'])


if __name__ == '__main__':
    unittest.main()
