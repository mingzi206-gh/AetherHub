"""Unit and HTTP integration tests for on-demand, non-polling hardware telemetry."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase

import app as web_app
from compute import telemetry
import jobs


class TelemetryUnitTests(unittest.TestCase):
    def test_sanitize_processes_redacts_secrets(self):
        fake_ms = 'ms-' + '00000000-1111-2222-3333-444444444444'
        fake_sk = 'sk-ah-' + 'syntheticsecret123456'
        fake_hf = 'hf_' + 'AbCdEfGhIjKlMnOpQrSt'
        fake_bearer = 'bearer_' + 'synthetic_token_value'
        procs = [
            {
                'pid': 1234,
                'name': 'python3',
                'cmd': f'python3 train.py --token {fake_ms} --api-key {fake_sk} password=dummyval {fake_hf}',
            },
            {
                'pid': 5678,
                'name': 'curl',
                'cmd': f'curl -H "Authorization: Bearer {fake_bearer}" https://example.com',
            },
        ]
        cleaned = telemetry._sanitize_processes(procs)
        serialized = json.dumps(cleaned)
        self.assertNotIn(fake_ms, serialized)
        self.assertNotIn(fake_sk, serialized)
        self.assertNotIn(fake_hf, serialized)
        self.assertNotIn('dummyval', serialized)
        self.assertNotIn(fake_bearer, serialized)
        self.assertIn('[redacted]', cleaned[0]['cmd'])
        self.assertIn('[redacted]', cleaned[1]['cmd'])

    def test_summarize_snapshot_computes_totals_and_burst_samples(self):
        raw = {
            'ok': True,
            'status': 'running',
            'samples': 10,
            'gpus': [
                {
                    'index': 0,
                    'name': 'AMD Instinct MI300X (gfx942)',
                    'vendor': 'AMD',
                    'gpu_util_pct': 100.0,
                    'vram_used_mib': 30822.4,
                    'vram_total_mib': 196300.8,
                    'vram_used_gib': 30.1,
                    'vram_total_gib': 191.7,
                    'vram_pct': 15.7,
                    'temp_c': 59.0,
                    'power_w': 345.0,
                    'util_samples': [100.0] * 10,
                    'gpu_util_avg_pct': 100.0,
                    'gpu_util_min_pct': 100.0,
                    'gpu_util_max_pct': 100.0,
                }
            ],
            'cpu': {'percent': 16.6, 'cores': 23},
            'memory': {'used_gib': 5.8, 'total_gib': 200.0, 'percent': 2.9, 'source': 'host'},
            'processes': [{'pid': 42, 'name': 'python3', 'vram_gib': 30.1, 'cpu_pct': 160.0, 'cmd': 'python3 train.py'}],
        }
        snap = telemetry._summarize_snapshot('modelscope-amd', '魔搭 AMD 192GB', raw, latency_ms=261.4)
        self.assertTrue(snap['ok'])
        self.assertEqual(snap['latency_ms'], 261)
        self.assertEqual(snap['summary']['gpu_util_pct'], 100.0)
        self.assertEqual(snap['summary']['vram_used_gib'], 30.1)
        self.assertEqual(snap['summary']['vram_total_gib'], 191.7)
        self.assertEqual(snap['summary']['vram_pct'], 15.7)
        self.assertEqual(snap['summary']['cpu_pct'], 16.6)
        self.assertEqual(snap['summary']['ram_pct'], 2.9)
        self.assertEqual(len(snap['summary']['gpu_util_samples']), 10)

    def test_jupyter_session_reuses_single_terminal_and_cleans_up(self):
        fake_http = mock.MagicMock()
        post_resp = mock.MagicMock()
        post_resp.status_code = 200
        post_resp.json.return_value = {'name': 'term-7'}
        fake_http.post.return_value = post_resp
        fake_http.cookies = {}
        fake_http.headers = {'User-Agent': 'Mozilla/5.0'}

        sent_payloads: list[str] = []
        fake_ws = mock.MagicMock()

        def fake_send(msg: str):
            sent_payloads.append(msg)

        recv_queue = [json.dumps(['stdout', 'AETHERHUB_TEL_READY={"ok":true}\r\n'])]

        def fake_recv():
            if recv_queue:
                return recv_queue.pop(0)
            # Parse the most recent request id sent over stdin and respond
            last_stdin = json.loads(sent_payloads[-1])[1].strip()
            req = json.loads(last_stdin)
            res = {
                'ok': True,
                '_req_id': req['id'],
                'gpus': [{'index': 0, 'name': 'AMD Instinct MI300X (gfx942)', 'vendor': 'AMD', 'gpu_util_pct': 100.0, 'vram_used_gib': 61.2, 'vram_total_gib': 191.7, 'vram_pct': 31.9}],
                'cpu': {'percent': 30.0, 'cores': 23},
                'memory': {'used_gib': 11.8, 'total_gib': 200.0, 'percent': 5.9},
                'processes': [],
                'samples': req.get('samples', 1),
            }
            return json.dumps(['stdout', 'AETHERHUB_TEL_RES=' + json.dumps(res) + '\r\n'])

        fake_ws.send.side_effect = fake_send
        fake_ws.recv.side_effect = fake_recv

        with (
            mock.patch.object(telemetry, 'gateway_session', return_value=fake_http),
            mock.patch.object(telemetry.websocket, 'create_connection', return_value=fake_ws) as m_ws,
        ):
            sess = telemetry._JupyterProbeSession('https://dsw.aliyun.com/user/', {'_xsrf': 'tok'}, instance_id='dsw-1')
            r1 = sess.query(samples=1)
            self.assertEqual(r1['gpus'][0]['name'], 'AMD Instinct MI300X (gfx942)')
            self.assertEqual(sess.cached_gpu_names, ['AMD Instinct MI300X (gfx942)'])
            self.assertEqual(fake_http.post.call_count, 1)
            self.assertEqual(m_ws.call_count, 1)

            # Second query must reuse existing terminal + WebSocket and pass cached_names
            r2 = sess.query(samples=3)
            self.assertEqual(r2['samples'], 3)
            self.assertEqual(fake_http.post.call_count, 1)
            self.assertEqual(m_ws.call_count, 1)
            second_req = json.loads(json.loads(sent_payloads[-1])[1].strip())
            self.assertEqual(second_req['cached_names'], ['AMD Instinct MI300X (gfx942)'])

            # Explicit close sends quit and DELETE api/terminals/term-7
            sess.close()
            fake_http.delete.assert_called_once()
            self.assertIn('api/terminals/term-7', fake_http.delete.call_args[0][0])

    def test_collector_caches_history_and_never_starts_stopped_modelscope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'workbench_root': str(root)}
            tc = telemetry.TelemetryCollector(cfg, root=root)

            fake_local = telemetry._summarize_snapshot(
                'local-gpu',
                'Local GPU',
                {
                    'ok': True,
                    'status': 'running',
                    'gpus': [{'index': 0, 'name': 'RTX 4060', 'vendor': 'NVIDIA', 'gpu_util_pct': 45.0, 'vram_used_gib': 2.0, 'vram_total_gib': 8.0, 'vram_pct': 25.0}],
                    'cpu': {'percent': 12.5, 'cores': 16},
                    'memory': {'used_gib': 8.0, 'total_gib': 16.0, 'percent': 50.0},
                    'processes': [],
                    'samples': 1,
                },
                50.0,
            )
            with mock.patch.object(telemetry, 'probe_local_telemetry', return_value=fake_local) as m_local:
                r1 = tc.sample('local-gpu', samples=1, fresh=True)
                self.assertFalse(r1['cached'])
                self.assertEqual(len(r1['history']), 1)
                r2 = tc.sample('local-gpu', samples=1, fresh=False)
                self.assertTrue(r2['cached'])
                self.assertEqual(m_local.call_count, 1)
                r3 = tc.sample('local-gpu', samples=1, fresh=True)
                self.assertFalse(r3['cached'])
                self.assertEqual(len(r3['history']), 2)

            with mock.patch.object(tc, '_resolve_modelscope_gateway', return_value=(None, 'stopped', '魔搭 AMD 192GB')):
                ms_stopped = tc.sample('modelscope-amd', samples=1, fresh=True)
                self.assertFalse(ms_stopped['ok'])
                self.assertEqual(ms_stopped['status'], 'stopped')
                self.assertEqual(ms_stopped['history'], [])


class TelemetryRouteIntegrationTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        cfg = {
            'host': '127.0.0.1',
            'port': 18090,
            'workbench_root': str(self.root),
            'local_runtime': {'ollama_url': 'http://127.0.0.1:11434', 'llama_url': '', 'llama_server_path': '', 'engine': 'auto'},
        }
        mgr = jobs.JobManager(self.root, cfg)
        return web_app.create_app(cfg, mgr)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_telemetry_get_close_csrf_and_unknown_target(self):
        host_hdr = {'Host': '127.0.0.1:18090'}
        st_resp = await self.client.get('/api/state', headers=host_hdr)
        self.assertEqual(st_resp.status, 200)
        csrf = (await st_resp.json())['csrf']

        fake_local = telemetry._summarize_snapshot(
            'local-gpu',
            'Local GPU',
            {
                'ok': True,
                'status': 'running',
                'gpus': [{'index': 0, 'name': 'Test GPU', 'vendor': 'NVIDIA', 'gpu_util_pct': 77.0, 'vram_used_gib': 4.0, 'vram_total_gib': 8.0, 'vram_pct': 50.0, 'util_samples': [75.0, 77.0]}],
                'cpu': {'percent': 20.0, 'cores': 8},
                'memory': {'used_gib': 6.0, 'total_gib': 16.0, 'percent': 37.5},
                'processes': [],
                'samples': 2,
            },
            30.0,
        )
        with mock.patch.object(telemetry, 'probe_local_telemetry', return_value=fake_local):
            resp = await self.client.get('/api/compute/telemetry?target=local-gpu&samples=2&fresh=1', headers=host_hdr)
            self.assertEqual(resp.status, 200)
            body = await resp.json()
            self.assertTrue(body['ok'])
            self.assertEqual(body['summary']['gpu_util_pct'], 77.0)
            self.assertEqual(body['summary']['vram_used_gib'], 4.0)
            self.assertEqual(len(body['history']), 1)

        # DELETE without CSRF token must be rejected with 403
        no_csrf = await self.client.delete('/api/compute/telemetry?target=modelscope-amd', headers=host_hdr)
        self.assertEqual(no_csrf.status, 403)

        # DELETE with valid Origin + X-Workbench-Token succeeds
        del_ok = await self.client.delete(
            '/api/compute/telemetry?target=modelscope-amd',
            headers={
                **host_hdr,
                'Origin': 'http://127.0.0.1:18090',
                'X-Workbench-Token': csrf,
            },
        )
        self.assertEqual(del_ok.status, 200)
        self.assertEqual((await del_ok.json())['closed'], 'modelscope-amd')

        bad = await self.client.get('/api/compute/telemetry?target=unsupported-node', headers=host_hdr)
        self.assertEqual(bad.status, 409)


if __name__ == '__main__':
    unittest.main()
