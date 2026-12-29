"""Regression tests for v0.5.2 progress-aware guards, cloud_tasks WinError 206 & dest resolution."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

from compute import cloud_tasks
from compute import colab as compute_colab
from compute import colab_acquire
from compute import colab_queue
from compute import colab_runtimes
from compute import radeon_reconciler
from compute import radeon_tasks
import providers
from routes import context_guard
import ssh_compute


class _FakeClock:
    def __init__(self, start: float = 1_750_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class _TinyFileHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        payload = f'content-for:{self.path}'.encode('utf8')
        self.send_response(200)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        return


class CloudTasksWinErrorAndDestTests(unittest.TestCase):
    def test_colab_io_passes_large_payload_via_stdin_with_utf8_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = cloud_tasks.CloudTaskManager({'workbench_root': str(root)}, root=root)
            captured = {}

            def fake_run(cmd, **kwargs):
                captured['cmd'] = list(cmd)
                captured['kwargs'] = dict(kwargs)
                return types.SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({'ok': True, 'pid': 4242}, ensure_ascii=False) + '\n',
                    stderr='',
                )

            huge_req = {
                'rel_dir': 'aetherhub-tasks/t_huge',
                'payload_json': 'x' * 45_000,
                'runner_py': cloud_tasks.REMOTE_TASK_RUNNER_PY,
            }
            with (
                mock.patch.object(compute_colab, '_replica_venv_python', return_value=(sys.executable, root)),
                mock.patch.object(cloud_tasks.subprocess, 'run', side_effect=fake_run),
            ):
                res = mgr._colab_io('submit', 'token.account2.json', 'm-s-a100', huge_req)

            self.assertTrue(res['ok'])
            self.assertEqual(captured['cmd'][-1], '-')
            self.assertLess(len(' '.join(captured['cmd'])), 20_000)
            self.assertGreater(len(captured['kwargs']['input']), 60_000)
            self.assertEqual(captured['kwargs'].get('encoding'), 'utf-8')
            self.assertEqual(captured['kwargs'].get('errors'), 'replace')

    def test_remote_runner_resolves_directory_dest_and_explicit_filename_without_losing_filename(self):
        srv = HTTPServer(('127.0.0.1', 0), _TinyFileHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                task_dir = base / 'task'
                workdir = base / 'work'
                existing_dir = workdir / 'existing_models'
                task_dir.mkdir(parents=True, exist_ok=True)
                existing_dir.mkdir(parents=True, exist_ok=True)

                payload = {
                    'task_id': 't_dest_test',
                    'command': '',
                    'script': '',
                    'workdir': str(workdir),
                    'use_drive_cache': False,
                    'env': {},
                    'downloads': [
                        # Case A: non-existent directory dest + explicit filename -> dest/filename
                        {
                            'url': f'http://127.0.0.1:{port}/repo/qwen_image.safetensors',
                            'filename': 'qwen_image.safetensors',
                            'dest': str(workdir / 'ComfyUI/models/diffusion_models'),
                        },
                        # Case B: trailing slash directory dest + no filename -> dest/<url basename>
                        {
                            'url': f'http://127.0.0.1:{port}/repo/ae.safetensors?download=true',
                            'dest': str(workdir / 'ComfyUI/models/vae') + '/',
                        },
                        # Case C: already-existing directory dest + no trailing slash + no filename -> dest/<url basename>
                        {
                            'url': f'http://127.0.0.1:{port}/repo/clip.safetensors',
                            'dest': str(existing_dir),
                        },
                        # Case D: explicit full file path + no filename -> exact file path
                        {
                            'url': f'http://127.0.0.1:{port}/repo/raw.bin',
                            'dest': str(workdir / 'custom/renamed.bin'),
                        },
                        # Case E: full file path matching filename -> do NOT double-join
                        {
                            'url': f'http://127.0.0.1:{port}/repo/same.bin',
                            'filename': 'same.bin',
                            'dest': str(workdir / 'exact/same.bin'),
                        },
                    ],
                }
                (task_dir / 'payload.json').write_text(json.dumps(payload), encoding='utf8')
                # Force urllib path by hiding aria2c if absent or allowing whichever is present;
                # run real REMOTE_TASK_RUNNER_PY in task_dir
                runner = task_dir / 'runner.py'
                runner.write_text(cloud_tasks.REMOTE_TASK_RUNNER_PY, encoding='utf8')
                proc = subprocess.run(
                    [sys.executable, '-B', '-X', 'utf8', str(runner)],
                    cwd=str(task_dir),
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, msg=f'stdout={proc.stdout}\nstderr={proc.stderr}')

                self.assertTrue((workdir / 'ComfyUI/models/diffusion_models/qwen_image.safetensors').is_file())
                self.assertTrue((workdir / 'ComfyUI/models/vae/ae.safetensors').is_file())
                self.assertTrue((existing_dir / 'clip.safetensors').is_file())
                self.assertTrue((workdir / 'custom/renamed.bin').is_file())
                self.assertTrue((workdir / 'exact/same.bin').is_file())
                self.assertFalse((workdir / 'exact/same.bin/same.bin').exists())
        finally:
            srv.shutdown()
            srv.server_close()


class RadeonProgressQueueTests(unittest.TestCase):
    def _make_delivery_and_manager(self):
        class _Delivery:
            def __init__(self):
                self.lock = threading.RLock()
                self.data = {
                    'gateway_settings': {},
                    'batches': {
                        'b-rad': {
                            'rows': [{
                                'machine': 'radeon',
                                'state': 'running',
                                'job': 'job-rad-1',
                                'model': 'qwen4-35b-a3b',
                                'title': 'Qwen4-35B-A3B',
                                'message': 'Radeon 官方排队中',
                            }]
                        }
                    },
                }

            def save(self):
                return None

        class _Manager:
            def __init__(self):
                self.lock = threading.RLock()
                self.stopped_jobs = []
                self.runs = {
                    'job-rad-1': types.SimpleNamespace(
                        cancel=threading.Event(),
                        value={'logs': []},
                    )
                }

            def stop(self, job_id):
                self.stopped_jobs.append(job_id)
                self.runs[job_id].cancel.set()

        return _Delivery(), _Manager()

    def test_default_radeon_queue_has_no_blind_30m_timeout_and_zero_disables(self):
        delivery, manager = self._make_delivery_and_manager()
        mono = _FakeClock(1000.0)
        wall = _FakeClock(1_750_000_000.0)
        cancel_calls = []

        rec = radeon_reconciler.RadeonReconciler(
            {'workbench_root': '.'},
            delivery,
            manager,
            None,
            rcc_probe_fn=lambda _cfg: {
                'authenticated': True,
                'credits': 10.0,
                'instance': {'status': 'allocating', 'ready': False},
                'queue': {'status': 'allocating', 'phase': 'waiting_for_gpu', 'queue_position': 40, 'queue_size': 50},
            },
            rcc_cancel_fn=lambda cfg: cancel_calls.append(cfg) or {'destroyed': True},
            clock_mono=mono,
            clock_wall=wall,
        )
        self.addCleanup(rec.shutdown)
        self.assertIsNone(rec._resolve_queue_timeout_sec())

        rec.tick({}, {})
        mono.advance(7200.0)
        wall.advance(7200.0)
        out = rec.tick({}, {})
        q = out['queue_deployments']['b-rad:0']
        self.assertEqual(q['status'], 'waiting')
        self.assertIsNone(q['timeout_sec'])
        self.assertEqual(manager.stopped_jobs, [])
        self.assertEqual(cancel_calls, [])

        # Setting 0 in gateway settings persists as 0 and disables timeout cleanly
        norm = context_guard.normalize_gateway_settings({'radeon_queue_timeout_sec': 0})
        self.assertEqual(norm['radeon_queue_timeout_sec'], 0)
        delivery.data['gateway_settings'] = norm
        self.assertIsNone(rec._resolve_queue_timeout_sec())

    def test_explicit_timeout_resets_when_queue_position_advances_and_times_out_only_on_stall(self):
        delivery, manager = self._make_delivery_and_manager()
        mono = _FakeClock(1000.0)
        wall = _FakeClock(1_750_000_000.0)
        cancel_calls = []
        positions = iter([44, 40, 35, 35, 35])
        last_pos = [44]

        def probe_fn(_cfg):
            try:
                last_pos[0] = next(positions)
            except StopIteration:
                pass
            return {
                'authenticated': True,
                'credits': 10.0,
                'instance': {'status': 'allocating', 'ready': False},
                'queue': {
                    'status': 'allocating',
                    'phase': 'waiting_for_gpu',
                    'queue_position': last_pos[0],
                    'queue_size': 50,
                    'gpu_allocated': False,
                },
            }

        rec = radeon_reconciler.RadeonReconciler(
            {'workbench_root': '.'},
            delivery,
            manager,
            None,
            rcc_probe_fn=probe_fn,
            rcc_cancel_fn=lambda cfg: cancel_calls.append(cfg) or {'destroyed': True},
            clock_mono=mono,
            clock_wall=wall,
            queue_timeout_sec=180.0,
            queue_probe_interval_sec=30.0,
        )
        self.addCleanup(rec.shutdown)

        # t=0: #44
        rec.tick({}, {})
        # t=120s: #40 (advances! resets stall clock)
        mono.advance(120.0)
        wall.advance(120.0)
        q1 = rec.tick({}, {})['queue_deployments']['b-rad:0']
        self.assertEqual(q1['status'], 'waiting')
        self.assertEqual(q1['stall_sec'], 0.0)
        self.assertEqual(q1['progress_advances'], 1)
        # t=240s (>180s wall clock!): #35 (advances again! MUST NOT timeout)
        mono.advance(120.0)
        wall.advance(120.0)
        q2 = rec.tick({}, {})['queue_deployments']['b-rad:0']
        self.assertEqual(q2['status'], 'waiting')
        self.assertEqual(q2['stall_sec'], 0.0)
        self.assertEqual(q2['progress_advances'], 2)
        self.assertEqual(manager.stopped_jobs, [])
        self.assertEqual(cancel_calls, [])

        # Now truly stuck at #35 for 185s -> cleanly times out
        mono.advance(185.0)
        wall.advance(185.0)
        q3 = rec.tick({}, {})['queue_deployments']['b-rad:0']
        self.assertEqual(q3['status'], 'timed_out')
        self.assertEqual(manager.stopped_jobs, ['job-rad-1'])
        self.assertEqual(len(cancel_calls), 1)


class ColabKeepaliveAndHardTtlGuardTests(unittest.TestCase):
    def test_ping_paid_colab_keepalive_never_kills_locked_comfyui_or_deploying_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock(time.time())
            runtimes = [
                {'account': 'token.account2.json', 'endpoint': 'm-s-locked', 'runtime_id': 'r1', 'accelerator': 'A100', 'ccu_balance': 80.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-touched', 'runtime_id': 'r2', 'accelerator': 'A100', 'ccu_balance': 80.0},
            ]

            def fake_runner(mode, _payload):
                if mode == 'scan':
                    return {'ok': True, 'accounts_scanned': ['token.account2.json'], 'runtimes': runtimes, 'errors': []}
                return {'ok': True}

            reg = colab_runtimes.ColabRuntimeRegistry(
                {'workbench_root': str(root)},
                root=root,
                runner_fn=fake_runner,
                clock_fn=clock,
            )
            reg.adopt_runtime(account='account2', endpoint='m-s-locked', auto_unassign=False)
            reg.adopt_runtime(account='account2', endpoint='m-s-touched', auto_unassign=True)

            now = time.time()
            cfg = {
                'workbench_root': str(root),
                'colab_replica_root': str(root / 'missing'),
                'colab_settings': {
                    'keepalive_enabled': False,
                    'idle_release_sec': 1800,
                    'min_ccu_floor': 0.0,
                },
            }
            services = {
                'svc-locked': {
                    'status': 'ready',
                    'kind': 'language',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-locked',
                    'started_at': now - 7200,
                },
                'svc-comfy': {
                    'status': 'ready',
                    'kind': 'webapp',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-comfy',
                    'started_at': now - 7200,
                },
                'svc-deploying': {
                    'status': 'ready',
                    'kind': 'language',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account3.json',
                    'colab_endpoint': 'm-s-deploying',
                    'started_at': now - 7200,
                },
                'svc-touched': {
                    'status': 'ready',
                    'kind': 'language',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-touched',
                    'started_at': now - 7200,
                },
                'svc-truly-idle': {
                    'status': 'ready',
                    'kind': 'language',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account4.json',
                    'colab_endpoint': 'm-s-truly-idle',
                    'started_at': now - 7200,
                },
            }
            seen = {}

            def fake_subproc(cmd, **kwargs):
                ep = cmd[9]
                mode = cmd[11]
                seen[ep] = (mode, kwargs.get('encoding'))
                return types.SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({'ok': True, 'released': mode == 'unassign', 'endpoint': ep}),
                    stderr='',
                )

            with (
                mock.patch('importlib.util.find_spec', return_value=object()),
                mock.patch.object(compute_colab.subprocess, 'run', side_effect=fake_subproc),
            ):
                compute_colab.ping_paid_colab_keepalive(
                    cfg,
                    services,
                    colab_registry=reg,
                    active_deploy_accounts={'account3'},
                    root=root,
                )

            self.assertNotIn('m-s-locked', seen)
            self.assertNotIn('m-s-comfy', seen)
            self.assertNotIn('m-s-deploying', seen)
            self.assertNotIn('m-s-touched', seen)
            self.assertEqual(seen.get('m-s-truly-idle'), ('unassign', 'utf-8'))

    def test_hard_ttl_defers_for_live_gpu_or_deploy_but_still_reaps_idle_hung_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            runtimes = [
                {'account': 'token.account2.json', 'endpoint': 'm-s-deploy', 'runtime_id': 'r1', 'accelerator': 'A100', 'ccu_balance': 80.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-busy', 'runtime_id': 'r2', 'accelerator': 'A100', 'ccu_balance': 80.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-hung', 'runtime_id': 'r3', 'accelerator': 'A100', 'ccu_balance': 80.0},
            ]
            unassigned = []

            def fake_runner(mode, payload):
                if mode == 'scan':
                    return {'ok': True, 'accounts_scanned': ['token.account2.json'], 'runtimes': runtimes, 'errors': []}
                if mode == 'keepalive':
                    ep = payload.get('endpoint')
                    if ep == 'm-s-busy' and payload.get('probe_workload'):
                        return {'ok': True, 'gpu_busy': True, 'worker_busy': True, 'workload_busy': True}
                    return {'ok': True, 'gpu_busy': False, 'worker_busy': False, 'workload_busy': False, 'kernel_busy': False}
                if mode == 'unassign':
                    unassigned.append(payload.get('endpoint'))
                    return {'ok': True, 'released': True}
                return {'ok': True}

            reg = colab_runtimes.ColabRuntimeRegistry(
                {'workbench_root': str(root)},
                root=root,
                runner_fn=fake_runner,
                clock_fn=clock,
            )
            for ep in ('m-s-deploy', 'm-s-busy', 'm-s-hung'):
                reg.adopt_runtime(account='account2', endpoint=ep, hard_ttl_minutes=60)

            clock.advance(61 * 60)
            acts = reg.tick_leases(
                active_task_endpoints={'m-s-hung'},
                active_deploy_endpoints={'m-s-deploy'},
                min_tick_interval_sec=0,
            )
            by_ep = {a['endpoint']: a['action'] for a in acts}
            self.assertEqual(by_ep['m-s-deploy'], 'hard_ttl_deferred_deploy')
            self.assertEqual(by_ep['m-s-busy'], 'hard_ttl_deferred_active')
            self.assertEqual(by_ep['m-s-hung'], 'auto_unassign_hard_ttl_expired')
            self.assertEqual(unassigned, ['m-s-hung'])
            # Deferred leases got +30m hard TTL extension
            self.assertGreater(reg.get_lease('m-s-deploy')['hard_remaining_sec'], 1700.0)
            self.assertGreater(reg.get_lease('m-s-busy')['hard_remaining_sec'], 1700.0)

    def test_colab_queue_and_acquire_defaults_unified(self):
        self.assertEqual(colab_queue.DEFAULT_DURATION_MINUTES, 120)
        self.assertEqual(colab_queue.MAX_DURATION_MINUTES, 480)
        self.assertEqual(colab_queue.DEFAULT_HARD_TTL_MINUTES, 240.0)
        self.assertEqual(colab_queue.DEFAULT_MAX_ATTEMPTS_PER_ACCOUNT, 0)
        import inspect
        sig = inspect.signature(colab_acquire.acquire_compute)
        self.assertEqual(sig.parameters['hard_ttl_minutes'].default, 240)


class ProgressAwareWaitLoopTests(unittest.TestCase):
    def test_providers_command_extends_deadline_while_progress_streams(self):
        code = (
            "import time\n"
            "for i in range(6):\n"
            "    print(f'step {i}', flush=True)\n"
            "    time.sleep(0.35)\n"
        )
        emitted = []
        cancel = threading.Event()
        # Total runtime ~2.1s > 1.2s inactivity timeout, must succeed because stdout progresses every 0.35s
        providers.command([sys.executable, '-B', '-c', code], emitted.append, cancel, timeout=1.2)
        self.assertTrue(any('step 5' in str(x) for x in emitted))

    def test_providers_poll_extends_deadline_while_percent_advances(self):
        class _StepGW:
            def __init__(self):
                self.n = 0

            def read(self, _path, _default=None):
                self.n += 1
                if self.n >= 4:
                    return {'stage': 'ready', 'percent': 100}
                return {'stage': 'downloading', 'percent': self.n * 25}

        cancel = threading.Event()
        emitted = []
        real_wait = cancel.wait
        with mock.patch.object(cancel, 'wait', side_effect=lambda _s: real_wait(0.12)):
            # 3 waits * 0.12s = 0.36s > 0.25s initial timeout, succeeds because summary advances each poll
            res = providers.poll(_StepGW(), {'model': 'status.json'}, emitted.append, cancel, timeout=0.25)
        self.assertEqual(res['model']['stage'], 'ready')

    def test_radeon_tasks_poll_extends_outer_deadline_when_progressing(self):
        class _AdvGW:
            def __init__(self):
                self.step = 0

            def read(self, _path, _default=None):
                self.step += 1
                if self.step >= 4:
                    return {'stage': 'ready', 'completed': 100, 'total': 100}
                return {'stage': 'downloading_model', 'completed': self.step * 25, 'total': 100}

        cancel = threading.Event()
        res = radeon_tasks.poll_detached_worker(
            _AdvGW(),
            remote_root='/workspace/demo',
            cancel=cancel,
            timeout=0.35,
            poll_interval=0.15,
            stall_timeout=0.35,
            liveness_check_every=0,
        )
        self.assertEqual(res['stage'], 'ready')

    def test_ssh_stream_remote_file_stall_timer_survives_steady_stream(self):
        class _SlowStream:
            def __init__(self):
                self.chunks = [b'A' * 1024] * 5

            def read(self, _n):
                if not self.chunks:
                    return b''
                time.sleep(0.22)
                return self.chunks.pop(0)

            def close(self):
                return None

        class _FakeProc:
            def __init__(self):
                self.stdin = io.BytesIO()
                self.stdout = _SlowStream()
                self.stderr = io.BytesIO(b'')
                self.killed = False

            def poll(self):
                return 0 if not self.stdout.chunks else None

            def wait(self, timeout=None):
                return 0

            def kill(self):
                self.killed = True

        fake_proc = _FakeProc()
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / 'artifact.bin'
            with mock.patch.object(ssh_compute.subprocess, 'Popen', return_value=fake_proc):
                # 5 chunks * 0.22s = 1.1s > 0.6s stall timeout, must succeed because chunks arrive steadily!
                written = ssh_compute.stream_remote_file('gpu-box', '/tmp/artifact.bin', dest, timeout=0.6)
            self.assertEqual(written, 5 * 1024)
            self.assertFalse(fake_proc.killed)
            self.assertEqual(dest.stat().st_size, 5 * 1024)


if __name__ == '__main__':
    unittest.main()
