"""Wave 1 tests for C6 (multi-engine/SSH stop, shutdown_all, atomic_json) & ModelScope/Kaggle hardening."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import MagicMock, Mock, patch

import requests

from compute import kaggle as compute_kaggle
from compute import modelscope as compute_ms
from compute import radeon as compute_radeon
from engines import strata as strata_engine
from engines import vllm as vllm_engine
import gateway as gw
from gateway import Attention
from jobs import JobManager
import managed_services as managed
import modelscope_adapter as ms_adapter
import release as release_mod
import service_lifecycle as lifecycle

ROOT = Path(__file__).resolve().parent.parent


def _load_release_worker_module():
    """Import Linux-only release_worker.py safely on Windows using a fake fcntl stub."""
    fake_fcntl = types.ModuleType('fcntl')
    fake_fcntl.LOCK_EX = 2
    fake_fcntl.LOCK_NB = 4
    fake_fcntl.flock = Mock()
    spec = importlib.util.spec_from_file_location('test_release_worker_mod', ROOT / 'release_worker.py')
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'fcntl': fake_fcntl}):
        spec.loader.exec_module(mod)
    return mod, fake_fcntl


def _make_fake_path_ctor(proc_root: Path):
    """Factory redirecting Path('/proc') to a temporary directory on all Python versions (incl. 3.13)."""
    real_path = Path

    def _ctor(*args):
        if args:
            first = str(args[0]).replace('\\', '/')
            if first == '/proc':
                return real_path(proc_root, *args[1:])
            if first.startswith('/proc/'):
                return real_path(proc_root, first[len('/proc/'):], *args[1:])
        return real_path(*args)

    return _ctor


def _exec_remote_script(script_source: str, proc_root: Path, *, kill_cb=None, port_open: bool = False):
    """Execute remote_stop_code / remote_verify_stopped_code locally against a simulated /proc tree."""
    fake_path = _make_fake_path_ctor(proc_root)

    class _FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def settimeout(self, _t):
            pass

        def connect_ex(self, _addr):
            return 0 if port_open else 111

    ns = {}
    with patch('pathlib.Path', side_effect=fake_path), \
         patch('os.kill', side_effect=kill_cb or (lambda _pid, _sig: None)), \
         patch('socket.socket', return_value=_FakeSocket()), \
         patch('time.sleep', return_value=None):
        exec(compile(script_source, 'remote-script-test', 'exec'), ns)
    return ns['result']


def _write_fake_proc(proc_root: Path, pid: int, argv: list[str], cwd: Path, state: str = 'S', start_time: str = '12345'):
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / 'cmdline').write_bytes(b'\0'.join(a.encode('utf8') for a in argv) + b'\0')
    # /proc/<pid>/stat has fields after ') ': [0]=state, ..., [19]=starttime
    fields = [state] + ['0'] * 18 + [start_time, '0']
    (pdir / 'stat').write_text(f'{pid} (proc) ' + ' '.join(fields), encoding='utf8')
    # Simulate /proc/<pid>/cwd via a directory symlink/junction or patch resolve
    cwd_path = pdir / 'cwd'
    if not cwd_path.exists():
        cwd_path.mkdir(parents=True, exist_ok=True)
    return pdir


# ---------------------------------------------------------------------------
# 1. C6-1: SSH llama-server stop fix (release_worker.py)
# ---------------------------------------------------------------------------
class ReleaseWorkerOwnedProcessTests(unittest.TestCase):
    def test_owned_process_recognizes_llama_server_and_stop_terminates_it(self):
        rw, fake_fcntl = _load_release_worker_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'deploy'
            proc_root = Path(tmp) / 'proc'
            root.mkdir(parents=True)
            (root / 'server.pid').write_text('43210\n', encoding='utf8')
            llama_bin = str(root / 'runtime/llama-server')
            pdir = _write_fake_proc(proc_root, 43210, [llama_bin, '--port', '21000'], root)

            rw.ROOT = root
            killed = []

            def fake_kill(pid, sig):
                killed.append((pid, sig))
                (pdir / 'cmdline').unlink()

            with patch.object(rw, 'Path', side_effect=_make_fake_path_ctor(proc_root)), \
                 patch.object(rw.os, 'kill', side_effect=fake_kill), \
                 patch.object(rw.time, 'sleep', return_value=None):
                self.assertEqual(rw.owned_process(), 43210)
                rw.stop()

            self.assertEqual(len(killed), 1)
            self.assertEqual(killed[0][0], 43210)
            result = json.loads((root / 'result.json').read_text(encoding='utf8'))
            self.assertEqual(result['stage'], 'stopped')
            fake_fcntl.flock.assert_called_once()

    def test_owned_process_rejects_unrelated_process(self):
        rw, _ = _load_release_worker_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'deploy'
            proc_root = Path(tmp) / 'proc'
            root.mkdir(parents=True)
            (root / 'server.pid').write_text('55555', encoding='utf8')
            _write_fake_proc(proc_root, 55555, ['/usr/bin/python3', '/tmp/unrelated.py'], root)

            rw.ROOT = root
            with patch.object(rw, 'Path', side_effect=_make_fake_path_ctor(proc_root)):
                self.assertIsNone(rw.owned_process())


# ---------------------------------------------------------------------------
# 2. C6-2: ModelScope & Radeon Strata/vLLM stop validation
# ---------------------------------------------------------------------------
class MultiEngineStopValidationTests(unittest.TestCase):
    def test_engine_remote_process_registrations_match_actual_servers(self):
        self.assertEqual(
            ms_adapter.remote_processes_for_engine('strata', 'modelscope-amd'),
            [['server.pid', 'runtime/terminal/serve/server.py'], ['worker.pid', 'engine-worker.py']],
        )
        self.assertEqual(
            ms_adapter.remote_processes_for_engine('vllm', 'modelscope-nvidia'),
            [['server.pid', 'module:vllm.entrypoints.openai.api_server'], ['worker.pid', 'engine-worker.py']],
        )
        self.assertEqual(
            ms_adapter.remote_processes_for_engine('llama.cpp', 'modelscope-nvidia'),
            [['server.pid', 'runtime/llama-server'], ['worker.pid', 'worker.py']],
        )
        self.assertEqual(
            compute_radeon._radeon_remote_processes_for_engine('strata'),
            [['server.pid', 'runtime/terminal/serve/server.py'], ['worker.pid', 'radeon-amd-worker.py']],
        )
        self.assertEqual(
            compute_radeon._radeon_remote_processes_for_engine('vllm'),
            [['server.pid', 'module:vllm.entrypoints.openai.api_server'], ['worker.pid', 'radeon-amd-worker.py']],
        )

    def test_strata_and_vllm_worker_templates_compile_and_write_safe_server_meta(self):
        strata_src = strata_engine.build_strata_worker_source(release='v0.2.29', backend='rocm', arch='auto')
        vllm_src = vllm_engine.build_vllm_worker_source()
        compile(strata_src, 'strata-worker', 'exec')
        compile(vllm_src, 'vllm-worker', 'exec')
        self.assertIn("server.meta.json", strata_src)
        self.assertIn("runtime/terminal/serve/server.py", strata_src)
        self.assertIn("server.meta.json", vllm_src)
        self.assertIn("vllm.entrypoints.openai.api_server", vllm_src)

    def test_remote_stop_code_stops_strata_vllm_and_meta_fallback_while_rejecting_foreign(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'ws'
            proc_root = Path(tmp) / 'proc'
            serve_py = root / 'runtime/terminal/serve/server.py'
            serve_py.parent.mkdir(parents=True, exist_ok=True)
            serve_py.write_text('# strata server', encoding='utf8')

            # 1) Strata exact path matching
            (root / 'server.pid').write_text('1001', encoding='utf8')
            pdir = _write_fake_proc(
                proc_root, 1001,
                ['/usr/bin/python3', str(serve_py), '--engine', 'strata', '--port', '18081'],
                root,
            )
            killed = []

            def kill_and_exit(pid, sig):
                killed.append(pid)
                (proc_root / str(pid) / 'stat').unlink(missing_ok=True)
                (proc_root / str(pid) / 'cmdline').unlink(missing_ok=True)

            code = compute_ms.remote_stop_code(
                str(root), 'language',
                [('server.pid', 'runtime/terminal/serve/server.py')],
                port=18081,
            )
            self.assertNotIn('unlink(', code)
            self.assertNotIn('rmtree(', code)
            res = _exec_remote_script(code, proc_root, kill_cb=kill_and_exit)
            self.assertEqual(res['stopped'], ['server.pid'])
            self.assertEqual(killed, [1001])

            # 2) vLLM module argument + port matching
            killed.clear()
            (root / 'server.pid').write_text('2002', encoding='utf8')
            _write_fake_proc(
                proc_root, 2002,
                ['/opt/vllm/bin/python', '-m', 'vllm.entrypoints.openai.api_server', '--model', 'org/m', '--port', '18082'],
                root,
            )
            code_vllm = compute_ms.remote_stop_code(
                str(root), 'language',
                [('server.pid', 'module:vllm.entrypoints.openai.api_server')],
                port=18082,
            )
            res_vllm = _exec_remote_script(code_vllm, proc_root, kill_cb=kill_and_exit)
            self.assertEqual(res_vllm['stopped'], ['server.pid'])
            self.assertEqual(killed, [2002])

            # 3) vLLM on a DIFFERENT port must be rejected (PID reuse protection)
            (root / 'server.pid').write_text('2003', encoding='utf8')
            _write_fake_proc(
                proc_root, 2003,
                ['/opt/vllm/bin/python', '-m', 'vllm.entrypoints.openai.api_server', '--port', '19999'],
                root,
            )
            with self.assertRaisesRegex(RuntimeError, 'another program'):
                _exec_remote_script(code_vllm, proc_root, kill_cb=kill_and_exit)

            # 4) Legacy deployment with old expected='engine-worker.py' succeeds via server.meta.json
            killed.clear()
            (root / 'server.pid').write_text('3003', encoding='utf8')
            (root / 'server.meta.json').write_text(json.dumps({
                'pid': 3003,
                'engine': 'vllm',
                'module': 'vllm.entrypoints.openai.api_server',
                'port': 18082,
            }), encoding='utf8')
            _write_fake_proc(
                proc_root, 3003,
                ['/usr/bin/python3', '-m', 'vllm.entrypoints.openai.api_server', '--port', '18082'],
                root,
            )
            code_legacy = compute_ms.remote_stop_code(
                str(root), 'language', [('server.pid', 'engine-worker.py')], port=18082,
            )
            res_legacy = _exec_remote_script(code_legacy, proc_root, kill_cb=kill_and_exit)
            self.assertEqual(res_legacy['stopped'], ['server.pid'])
            self.assertEqual(killed, [3003])

            # 5) Foreign process even with server.meta.json (PID mismatch) is rejected
            (root / 'server.pid').write_text('4004', encoding='utf8')
            _write_fake_proc(proc_root, 4004, ['/usr/bin/python3', '/tmp/other_app.py'], root)
            with self.assertRaisesRegex(RuntimeError, 'another program'):
                _exec_remote_script(code_legacy, proc_root, kill_cb=kill_and_exit)

            # 6) Shared server.pid == worker.pid (audio/media) kills once without false error on 2nd entry
            killed.clear()
            (root / 'server.meta.json').unlink(missing_ok=True)
            worker_py = root / 'engine-worker.py'
            worker_py.write_text('# audio', encoding='utf8')
            (root / 'server.pid').write_text('5005', encoding='utf8')
            (root / 'worker.pid').write_text('5005', encoding='utf8')
            _write_fake_proc(proc_root, 5005, ['/usr/bin/python3', str(worker_py)], root)
            code_audio = compute_ms.remote_stop_code(
                str(root), 'language',
                [('server.pid', 'engine-worker.py'), ('worker.pid', 'engine-worker.py')],
                port=18082,
            )
            res_audio = _exec_remote_script(code_audio, proc_root, kill_cb=kill_and_exit)
            self.assertEqual(res_audio['stopped'], ['server.pid'])
            self.assertEqual(res_audio['already_stopped'], ['worker.pid'])
            self.assertEqual(killed, [5005])

    def test_remote_verify_stopped_code_detects_clean_and_lingering_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'ws'
            proc_root = Path(tmp) / 'proc'
            root.mkdir(parents=True)
            (root / 'server.pid').write_text('6006', encoding='utf8')
            _write_fake_proc(
                proc_root, 6006,
                ['/usr/bin/python3', '-m', 'vllm.entrypoints.openai.api_server', '--port', '18082'],
                root,
            )
            vcode = compute_ms.remote_verify_stopped_code(
                str(root), [('server.pid', 'module:vllm.entrypoints.openai.api_server')], port=18082,
            )
            self.assertNotIn('unlink(', vcode)
            self.assertNotIn('rmtree(', vcode)

            # Still alive -> verified=False
            r_alive = _exec_remote_script(vcode, proc_root, port_open=False)
            self.assertFalse(r_alive['verified'])
            self.assertEqual(r_alive['alive'], ['server.pid'])

            # Process gone but port open -> verified=False
            (proc_root / '6006' / 'stat').unlink()
            (proc_root / '6006' / 'cmdline').unlink()
            r_port = _exec_remote_script(vcode, proc_root, port_open=True)
            self.assertFalse(r_port['verified'])
            self.assertTrue(r_port['port_open'])

            # Both gone -> verified=True
            r_clean = _exec_remote_script(vcode, proc_root, port_open=False)
            self.assertTrue(r_clean['verified'])
            self.assertEqual(r_clean['alive'], [])
            self.assertFalse(r_clean['port_open'])

    def test_stop_radeon_service_infers_strata_and_vllm_processes_from_connection_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn_file = Path(tmp) / 'radeon-conn.json'
            conn_file.write_text(json.dumps({'remote_port': 18081, 'engine': 'strata'}), encoding='utf8')
            captured = []

            def fake_stop_code(remote, kind, processes, port):
                captured.append((remote, kind, processes, port))
                return 'result={"stopped":["server.pid"],"already_stopped":[]}'

            fake_gw = Mock(remote='/workspace/radeon-strata', relative='radeon-strata')
            fake_gw.run.return_value = {'stopped': ['server.pid'], 'already_stopped': []}
            res = compute_radeon.stop_radeon_service(
                {},
                {'kind': 'language', 'remote_root': '/workspace/radeon-strata', 'connection_file': str(conn_file)},
                lambda _m: None,
                threading.Event(),
                radeon_notebook_fn=lambda _c, _e: fake_gw,
                remote_stop_code_fn=fake_stop_code,
            )
            self.assertEqual(res['state'], 'stopped')
            self.assertEqual(
                captured[0][2],
                [['server.pid', 'runtime/terminal/serve/server.py'], ['worker.pid', 'radeon-amd-worker.py']],
            )


# ---------------------------------------------------------------------------
# 3. C6-3: atomic_json Windows race & shutdown_all SSH + stopped skip
# ---------------------------------------------------------------------------
class AtomicJsonAndShutdownAllTests(unittest.TestCase):
    def test_atomic_json_uses_unique_temp_retries_permission_error_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'deployments.json'
            seen_temps = []
            orig_replace = Path.replace
            calls = {'n': 0}

            def flaky_replace(self_path, dst):
                seen_temps.append(self_path.name)
                calls['n'] += 1
                if calls['n'] <= 2:
                    raise PermissionError('WinError 5 simulated lock')
                return orig_replace(self_path, dst)

            with patch.object(Path, 'replace', flaky_replace), patch.object(gw.time, 'sleep', return_value=None):
                gw.atomic_json(target, {'ok': True, 'count': 3})

            self.assertEqual(json.loads(target.read_text(encoding='utf8')), {'ok': True, 'count': 3})
            self.assertEqual(calls['n'], 3)
            self.assertTrue(seen_temps[0].startswith('deployments.json.tmp.' + str(os.getpid()) + '.'))
            self.assertNotEqual(seen_temps[0], 'deployments.json.tmp')
            # No leftover temp files
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['deployments.json'])

            # Persistent PermissionError cleans up temp file in finally
            with patch.object(Path, 'replace', side_effect=PermissionError('locked forever')), \
                 patch.object(gw.time, 'sleep', return_value=None):
                with self.assertRaises(PermissionError):
                    gw.atomic_json(target, {'fail': True})
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ['deployments.json'])

    def test_shutdown_all_stops_ssh_via_release_and_skips_historical_stopped_managed_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'workbench_root': str(root), 'port': 18090, 'portable': True}
            # Historical stopped managed record that MUST NOT be stopped or poison _close_blocked_instances
            managed.register(cfg, {
                'id': 'language:radeon:old-expired:8192',
                'kind': 'language',
                'title': 'Old Stopped Radeon',
                'provider': 'radeon',
                'platform': 'Radeon Cloud',
                'connection_file': str(root / 'missing.json'),
                'state': 'stopped',
            })
            # Seed deployments.json with an active SSH service + already stopped local service
            dep_path = root / 'private' / 'deployments.json'
            dep_path.parent.mkdir(parents=True, exist_ok=True)
            dep_payload = {
                'gateway_key': 'sk-ah-test-key',
                'machines': {
                    'ssh-deadbeef': {'id': 'ssh-deadbeef', 'alias': 'gpu-box', 'devices': []},
                },
                'batches': {
                    'b1': {
                        'id': 'b1',
                        'created': '2026-01-01T00:00:00Z',
                        'rows': [
                            {'service': 'wb-ssh-1', 'state': 'success', 'message': 'ready'},
                        ],
                    }
                },
                'services': {
                    'wb-ssh-1': {
                        'id': 'wb-ssh-1',
                        'kind': 'language',
                        'title': 'SSH Llama Service',
                        'machine': 'ssh-deadbeef',
                        'status': 'ready',
                        'port': 22345,
                    },
                },
            }
            dep_path.write_text(json.dumps(dep_payload), encoding='utf8')

            manager = JobManager(root, cfg)
            delivery = release_mod.Release(manager)

            ssh_remote_calls = []
            ssh_close_calls = []
            with patch('ssh_compute.remote', side_effect=lambda alias, code, **kw: ssh_remote_calls.append((alias, code)) or True), \
                 patch('ssh_compute.close_tunnel', side_effect=lambda receipt: ssh_close_calls.append(Path(receipt))), \
                 patch.object(lifecycle, 'stop_model', side_effect=AssertionError('historical stopped record must be skipped')), \
                 patch('compute.radeon.destroy_radeon_notebook', side_effect=AssertionError('stopped radeon history must not trigger destroy')):
                manager.start('shutdown_all')
                manager.thread.join(5)

            self.assertEqual(manager.snapshot()['state'], 'success')
            self.assertEqual(len(ssh_remote_calls), 1)
            self.assertEqual(ssh_remote_calls[0][0], 'gpu-box')
            self.assertIn('release_worker.py', ssh_remote_calls[0][1])
            self.assertIn("'stop'", ssh_remote_calls[0][1])
            self.assertEqual(len(ssh_close_calls), 1)
            self.assertTrue(str(ssh_close_calls[0]).endswith('wb-ssh-1.json'))
            self.assertEqual(delivery.data['services']['wb-ssh-1']['status'], 'stopped')
            disk_dep = json.loads(dep_path.read_text(encoding='utf8'))
            self.assertEqual(disk_dep['services']['wb-ssh-1']['status'], 'stopped')

    def test_shutdown_all_fallback_without_release_object_still_stops_ssh(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'workbench_root': str(root), 'port': 18090, 'portable': True}
            dep_path = root / 'private' / 'deployments.json'
            dep_path.parent.mkdir(parents=True, exist_ok=True)
            dep_path.write_text(json.dumps({
                'machines': {'ssh-abc': {'id': 'ssh-abc', 'alias': 'lab-node'}},
                'batches': {},
                'services': {
                    'wb-ssh-fallback': {
                        'id': 'wb-ssh-fallback',
                        'kind': 'language',
                        'title': 'Fallback SSH Service',
                        'machine': 'ssh-abc',
                        'status': 'ready',
                    },
                },
            }), encoding='utf8')

            ssh_remote_calls = []
            ssh_close_calls = []
            with patch('ssh_compute.remote', side_effect=lambda alias, code, **kw: ssh_remote_calls.append((alias, code)) or True), \
                 patch('ssh_compute.close_tunnel', side_effect=lambda receipt: ssh_close_calls.append(Path(receipt))):
                report = lifecycle.shutdown_all(cfg, lambda _m: None, threading.Event())

            self.assertEqual(report['remaining'], [])
            self.assertEqual(len(ssh_remote_calls), 1)
            self.assertEqual(ssh_remote_calls[0][0], 'lab-node')
            self.assertEqual(len(ssh_close_calls), 1)
            updated = json.loads(dep_path.read_text(encoding='utf8'))
            self.assertEqual(updated['services']['wb-ssh-fallback']['status'], 'stopped')


# ---------------------------------------------------------------------------
# 4. @yuntianming10 ModelScope heartbeat, early fail-fast, auto-stop & double verify
# ---------------------------------------------------------------------------
class ModelScopeHardeningTests(unittest.TestCase):
    def test_wait_state_emits_periodic_heartbeats_without_extending_deadline(self):
        clock = [0.0]
        cancel = threading.Event()
        emitted = []

        def advance(sec):
            clock[0] += sec
            return False

        gateway = Mock()
        gateway._modelscope_meta = None
        gateway.read.side_effect = lambda *_a: (
            {'stage': 'loading_model'} if clock[0] < 95 else {'stage': 'ready'}
        )

        with patch.object(cancel, 'wait', side_effect=advance), \
             patch.object(ms_adapter.time, 'monotonic', side_effect=lambda: clock[0]):
            res = ms_adapter.wait_state(
                gateway,
                'status.json',
                emitted.append,
                cancel,
                {'ready'},
                timeout=300,
                heartbeat_interval=30,
                instance_check_fn=lambda: 'Running',
            )
        self.assertEqual(res['stage'], 'ready')
        heartbeats = [str(m) for m in emitted if isinstance(m, str) and '进度心跳' in m]
        self.assertGreaterEqual(len(heartbeats), 2, emitted)
        self.assertTrue(any('Running' in h and 'loading_model' in h for h in heartbeats), heartbeats)

    def test_wait_state_fails_fast_and_auto_stops_on_terminal_worker_or_instance_failure(self):
        # Case A: worker status enters ERROR/EXITED
        cancel = threading.Event()
        gateway = Mock()
        gateway._modelscope_meta = None
        gateway.read.return_value = {'stage': 'EXITED', 'error': 'OOMKilled by cgroup'}
        auto_stop = Mock(return_value={'state': 'stopped'})
        emitted = []
        with self.assertRaisesRegex(Attention, 'OOMKilled'):
            ms_adapter.wait_state(
                gateway, 'status.json', emitted.append, cancel, {'ready'},
                timeout=2400, auto_stop_fn=auto_stop,
            )
        auto_stop.assert_called_once()

        # Case B: instance enters FAILED while gateway.read fails with ConnectionError
        gateway2 = Mock()
        gateway2._modelscope_meta = None
        gateway2.read.side_effect = requests.ConnectionError('gateway gone')
        auto_stop2 = Mock(return_value={'state': 'stopped'})
        emitted2 = []
        with self.assertRaisesRegex(Attention, '异常终态.*FAILED'):
            ms_adapter.wait_state(
                gateway2, 'status.json', emitted2.append, threading.Event(), {'ready'},
                timeout=2400,
                instance_check_fn=lambda: 'FAILED',
                auto_stop_fn=auto_stop2,
            )
        auto_stop2.assert_called_once()

        # Case C: instance already STOPPED -> fails fast immediately without redundant stop call
        gateway3 = Mock()
        gateway3._modelscope_meta = None
        gateway3.read.return_value = {'stage': 'starting'}
        auto_stop3 = Mock()
        with self.assertRaisesRegex(Attention, '异常终态.*STOPPED'):
            ms_adapter.wait_state(
                gateway3, 'status.json', lambda _m: None, threading.Event(), {'ready'},
                timeout=2400,
                instance_check_fn=lambda: 'STOPPED',
                auto_stop_fn=auto_stop3,
            )
        auto_stop3.assert_not_called()

    def test_stop_modelscope_service_performs_secondary_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn_file = Path(tmp) / 'conn.json'
            conn_file.write_text(json.dumps({'remote_port': 18082, 'engine': 'strata'}), encoding='utf8')
            record = {
                'id': 'ms-1',
                'kind': 'language',
                'provider': 'modelscope-amd',
                'connection_file': str(conn_file),
            }
            client = Mock()
            row = {'InstanceId': 'inst-1', 'Status': 'Running', 'AcceleratorType': 'AMD'}

            # Secondary verify passes
            gw_ok = Mock(remote='/mnt/workspace/demo')
            gw_ok.run.side_effect = [
                {'stopped': ['server.pid'], 'already_stopped': ['worker.pid']},
                {'alive': [], 'port_open': False, 'verified': True},
            ]
            out = compute_ms.stop_modelscope_service(
                {}, record, lambda _m: None, threading.Event(),
                modelscope_target_fn=lambda _c, _r: (client, row, 'inst-1'),
                modelscope_gateway_fn=lambda *_a: gw_ok,
            )
            self.assertEqual(out['state'], 'stopped')
            self.assertTrue(out['verified'])
            self.assertEqual(gw_ok.run.call_count, 2)

            # Secondary verify detects lingering port -> raises Attention
            gw_bad = Mock(remote='/mnt/workspace/demo')
            gw_bad.run.side_effect = [
                {'stopped': ['server.pid'], 'already_stopped': []},
                {'alive': [], 'port_open': True, 'verified': False},
            ]
            with self.assertRaisesRegex(Attention, '二次核验未通过'):
                compute_ms.stop_modelscope_service(
                    {}, record, lambda _m: None, threading.Event(),
                    modelscope_target_fn=lambda _c, _r: (client, row, 'inst-1'),
                    modelscope_gateway_fn=lambda *_a: gw_bad,
                )

    def test_stop_modelscope_instance_requires_consecutive_double_verification(self):
        client = Mock()
        client.session.put.return_value.json.return_value = {'Success': True}
        row = {'InstanceId': 'inst-double', 'Status': 'Running', 'AcceleratorType': 'GPU'}
        # Transient Stopped -> bounces back to Running -> then two consecutive Stopped!
        statuses = iter(['Stopped', 'Running', 'Stopped', 'Stopped'])
        client.notebooks.side_effect = lambda: [dict(row, Status=next(statuses))]
        cancel = Mock()
        cancel.wait.return_value = False
        emitted = []
        res = compute_ms.stop_modelscope_instance(
            client, 'inst-double', 'GPU', emit=emitted.append, cancel=cancel, verify_rounds=2, max_polls=10, poll_interval=1,
        )
        self.assertEqual(res, {'instance': 'inst-double', 'state': 'stopped'})
        self.assertEqual(client.notebooks.call_count, 4)
        self.assertTrue(any('回弹' in m for m in emitted), emitted)


# ---------------------------------------------------------------------------
# 5. @yuntianming10 Kaggle credentials.json & cancel_kernel_session
# ---------------------------------------------------------------------------
def _ensure_kagglesdk_request_types():
    """Return a context manager providing minimal kagglesdk request stubs only when kagglesdk is absent."""
    try:
        import kagglesdk.kernels.types.kernels_api_service  # noqa: F401
        from contextlib import nullcontext
        return nullcontext()
    except ImportError:
        pass

    class _StubCancelReq:
        def __init__(self):
            self.kernel_session_id = 0

    class _StubGetReq:
        def __init__(self):
            self.user_name = ''
            self.kernel_slug = ''

    class _StubSaveReq:
        def __init__(self):
            self.id = 0
            self.slug = ''
            self.new_title = ''
            self.text = ''
            self.language = ''
            self.kernel_type = ''
            self.is_private = True
            self.enable_gpu = False
            self.enable_tpu = False
            self.enable_internet = True
            self.dataset_data_sources = []
            self.competition_data_sources = []
            self.kernel_data_sources = []
            self.model_data_sources = []
            self.category_ids = []
            self.docker_image = ''
            self.kernel_execution_type = None

    class _StubExecType:
        QUICK_SAVE = 'QUICK_SAVE'
        SAVE_AND_RUN_ALL = 'SAVE_AND_RUN_ALL'

    class _StubQuotaReq:
        pass

    class _StubDeleteReq:
        def __init__(self):
            self.user_name = ''
            self.kernel_slug = ''

    ksdk = types.ModuleType('kagglesdk')
    kk = types.ModuleType('kagglesdk.kernels')
    kt = types.ModuleType('kagglesdk.kernels.types')
    kas = types.ModuleType('kagglesdk.kernels.types.kernels_api_service')
    ke = types.ModuleType('kagglesdk.kernels.types.kernels_enums')
    kas.ApiCancelKernelSessionRequest = _StubCancelReq
    kas.ApiGetKernelRequest = _StubGetReq
    kas.ApiSaveKernelRequest = _StubSaveReq
    kas.ApiGetAcceleratorQuotaStatisticsRequest = _StubQuotaReq
    kas.ApiDeleteKernelRequest = _StubDeleteReq
    ke.KernelExecutionType = _StubExecType
    return patch.dict(sys.modules, {
        'kagglesdk': ksdk,
        'kagglesdk.kernels': kk,
        'kagglesdk.kernels.types': kt,
        'kagglesdk.kernels.types.kernels_api_service': kas,
        'kagglesdk.kernels.types.kernels_enums': ke,
    })


class KaggleHardeningTests(unittest.TestCase):
    def test_discover_kaggle_credentials_supports_v225_credentials_json_and_legacy_and_private(self):
        clean_env = {k: '' for k in ('KAGGLE_API_TOKEN', 'KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_CONFIG_DIR')}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clean_env, clear=False):
            home = Path(tmp) / 'home'
            work = Path(tmp) / 'work'
            kdir = home / '.kaggle'
            kdir.mkdir(parents=True)
            work.mkdir(parents=True)

            # Empty -> unconfigured
            st0 = compute_kaggle.kaggle_auth_status({'workbench_root': str(work)}, home_dir=home, root=work)
            self.assertFalse(st0['configured'])
            self.assertEqual(st0['login'], 'unconfigured')

            # 1) kaggle>=2.2.5 ~/.kaggle/credentials.json with refresh_token
            cred_file = kdir / 'credentials.json'
            cred_file.write_text(json.dumps({
                'refresh_token': 'demo' + '_refresh_tok',
                'access_token': 'demo' + '_access_tok',
                'access_token_expiration': (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
                'username': 'chief_kaggle',
                'scopes': ['resources.admin:*'],
            }), encoding='utf8')
            st1 = compute_kaggle.kaggle_auth_status({'workbench_root': str(work)}, home_dir=home, root=work)
            self.assertTrue(st1['configured'])
            self.assertTrue(st1['authenticated'])
            self.assertEqual(st1['source'], 'credentials_json')
            self.assertEqual(st1['username'], 'chief_kaggle')
            self.assertEqual(st1['login'], 'ready')

            # 2) Expired access-token-only credentials.json (no refresh_token) -> login='expired'
            cred_file.write_text(json.dumps({
                'access_token': 'demo' + '_expired_tok',
                'access_token_expiration': (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                'username': 'chief_kaggle',
            }), encoding='utf8')
            st2 = compute_kaggle.kaggle_auth_status({'workbench_root': str(work)}, home_dir=home, root=work)
            self.assertTrue(st2['configured'])
            self.assertTrue(st2['expired'])
            self.assertEqual(st2['login'], 'expired')
            cred_file.unlink()

            # 3) Legacy ~/.kaggle/kaggle.json
            (kdir / 'kaggle.json').write_text(json.dumps({
                'username': 'legacy_user',
                'key': 'legacy' + '_api_key',
            }), encoding='utf8')
            st3 = compute_kaggle.kaggle_auth_status({'workbench_root': str(work)}, home_dir=home, root=work)
            self.assertTrue(st3['configured'])
            self.assertEqual(st3['source'], 'kaggle_json')
            self.assertEqual(st3['username'], 'legacy_user')
            (kdir / 'kaggle.json').unlink()

            # 4) AetherHub private credentials file
            priv = work / 'private' / 'kaggle-credentials.json'
            priv.parent.mkdir(parents=True, exist_ok=True)
            priv.write_text(json.dumps({
                'refresh_token': 'priv' + '_refresh',
                'username': 'priv_user',
            }), encoding='utf8')
            st4 = compute_kaggle.kaggle_auth_status({'workbench_root': str(work)}, home_dir=home, root=work)
            self.assertTrue(st4['configured'])
            self.assertEqual(st4['source'], 'private_credentials')
            self.assertEqual(st4['username'], 'priv_user')

    def test_stop_kaggle_calls_native_cancel_kernel_session_when_tunnel_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conn_file = root / 'conn.json'
            meta_file = root / 'kernel-metadata.json'
            meta_file.write_text(json.dumps({'id': 'chief/wb-demo-8192', 'kernel_session_id': 987654}), encoding='utf8')
            conn_file.write_text(json.dumps({
                'base_url': 'https://dead-tunnel.trycloudflare.com/v1',
                'api_key': 'test' + '-key',
                'kernel_ref': 'chief/wb-demo-8192',
                'kernel_metadata': str(meta_file),
            }), encoding='utf8')

            cancel_calls = []

            class _FakeKernelsApiClient:
                def cancel_kernel_session(self, req):
                    cancel_calls.append(req.kernel_session_id)
                    return types.SimpleNamespace(error_message='')

            class _FakeKaggleClient:
                def __init__(self):
                    self.kernels = types.SimpleNamespace(kernels_api_client=_FakeKernelsApiClient())

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            api = MagicMock()
            api.get_config_value.return_value = 'chief'
            api.build_kaggle_client.return_value = _FakeKaggleClient()
            statuses = iter([{'status': 'RUNNING'}, {'status': 'CANCELLED'}])
            api.kernels_status.side_effect = lambda _ref: next(statuses)

            dead_http = MagicMock()
            dead_http.get.side_effect = requests.ConnectionError('tunnel 530')

            cancel_ev = Mock()
            cancel_ev.wait.return_value = False
            emitted = []
            with _ensure_kagglesdk_request_types():
                res = compute_kaggle.stop_kaggle(
                    {'workbench_root': str(root)},
                    {'connection_file': str(conn_file)},
                    emitted.append,
                    cancel_ev,
                    kaggle_api_fn=lambda _c: api,
                    session_fn=lambda: dead_http,
                    root=root,
                )
            self.assertEqual(cancel_calls, [987654])
            self.assertEqual(res['state'], 'stopped')
            self.assertEqual(res['method'], 'cancel_kernel_session')
            self.assertEqual(res['kernel_status'], 'CANCELLED')
            self.assertEqual(res['session_id'], 987654)

    def test_cancel_kaggle_kernel_session_degrades_gracefully_on_old_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conn_file = root / 'conn.json'
            meta_file = root / 'kernel-metadata.json'
            meta_file.write_text(json.dumps({'id': 'chief/wb-old-sdk', 'kernel_session_id': 112233}), encoding='utf8')
            conn_file.write_text(json.dumps({
                'kernel_ref': 'chief/wb-old-sdk',
                'kernel_metadata': str(meta_file),
            }), encoding='utf8')

            class _OldKernelsClient:
                pass  # Lacks cancel_kernel_session

            class _OldKaggleClient:
                def __init__(self):
                    self.kernels = types.SimpleNamespace(kernels_api_client=_OldKernelsClient())

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            api = MagicMock()
            api.get_config_value.return_value = 'chief'
            api.build_kaggle_client.return_value = _OldKaggleClient()
            api.kernels_status.return_value = {'status': 'RUNNING'}

            # Direct helper returns sdk_unsupported without raising AttributeError
            cancel_res = compute_kaggle.cancel_kaggle_kernel_session(api, 'chief/wb-old-sdk', session_id=112233)
            self.assertFalse(cancel_res['cancelled'])
            self.assertEqual(cancel_res['reason'], 'sdk_unsupported')

            # stop_kaggle raises clear Attention instead of crashing with AttributeError
            with self.assertRaisesRegex(Attention, 'cancel_kernel_session'):
                compute_kaggle.stop_kaggle(
                    {'workbench_root': str(root)},
                    {'connection_file': str(conn_file)},
                    lambda _m: None,
                    threading.Event(),
                    kaggle_api_fn=lambda _c: api,
                    root=root,
                )

    def test_stop_kaggle_escalates_hung_graceful_shutdown_and_resolves_session_via_get_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conn_file = root / 'conn.json'
            meta_file = root / 'kernel-metadata.json'
            # Intentionally omit kernel_session_id so cancel helper resolves it via get_kernel
            meta_file.write_text(json.dumps({'id': 'chief/wb-escalate'}), encoding='utf8')
            conn_file.write_text(json.dumps({
                'base_url': 'https://live.trycloudflare.com/v1',
                'api_key': 'test' + '-key',
                'kernel_ref': 'chief/wb-escalate',
                'kernel_metadata': str(meta_file),
            }), encoding='utf8')

            cancel_calls = []

            class _FakeKernelsApiClient:
                def get_kernel(self, req):
                    self.last_get = (req.user_name, req.kernel_slug)
                    return types.SimpleNamespace(metadata=types.SimpleNamespace(id=155709850, kernel_session_id=556677))

                def cancel_kernel_session(self, req):
                    cancel_calls.append(req.kernel_session_id)
                    return types.SimpleNamespace(error_message='')

            class _FakeKaggleClient:
                def __init__(self):
                    self.kernels = types.SimpleNamespace(kernels_api_client=_FakeKernelsApiClient())

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            api = MagicMock()
            api.get_config_value.return_value = 'chief'
            api.build_kaggle_client.return_value = _FakeKaggleClient()
            # Initial + 10 polls RUNNING (triggers escalation at attempt==9), then CANCELLED
            status_seq = [{'status': 'RUNNING'}] * 11 + [{'status': 'CANCELLED'}]
            it = iter(status_seq)
            api.kernels_status.side_effect = lambda _ref: next(it)

            http_resp_ok = MagicMock(status_code=200)
            http_resp_ok.json.return_value = {'project': 'ai-workbench'}
            http_sess = MagicMock()
            http_sess.get.return_value = http_resp_ok
            http_sess.post.return_value = MagicMock(status_code=202)

            cancel_ev = Mock()
            cancel_ev.wait.return_value = False
            with _ensure_kagglesdk_request_types():
                res = compute_kaggle.stop_kaggle(
                    {'workbench_root': str(root)},
                    {'connection_file': str(conn_file)},
                    lambda _m: None,
                    cancel_ev,
                    kaggle_api_fn=lambda _c: api,
                    session_fn=lambda: http_sess,
                    root=root,
                )
            self.assertEqual(cancel_calls, [556677])
            self.assertEqual(res['state'], 'stopped')
            self.assertEqual(res['method'], 'cancel_kernel_session')
            self.assertEqual(res['kernel_status'], 'CANCELLED')

    def test_cancel_kaggle_never_passes_kernel_id_and_deletes_only_managed_wb_workers(self):
        cancel_calls = []
        delete_calls = []

        class _FakeKernelsApiClient:
            def get_kernel(self, req):
                return types.SimpleNamespace(
                    metadata=types.SimpleNamespace(
                        id=155709850,
                        ref=f'{req.user_name}/{req.kernel_slug}',
                        title='Demo Kernel',
                        language='python',
                        kernel_type='notebook',
                        is_private=True,
                    ),
                    blob=types.SimpleNamespace(source='print("hi")\n', language='python', kernel_type='notebook'),
                )

            def cancel_kernel_session(self, req):
                cancel_calls.append(req.kernel_session_id)
                raise RuntimeError('403 Forbidden: session belongs to another user')

            def delete_kernel(self, req):
                delete_calls.append((req.user_name, req.kernel_slug))
                return types.SimpleNamespace(error_message='')

        class _FakeKaggleClient:
            def __init__(self):
                self.kernels = types.SimpleNamespace(kernels_api_client=_FakeKernelsApiClient())

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        api = MagicMock()
        api.build_kaggle_client.return_value = _FakeKaggleClient()
        api.kernels_list.return_value = [
            types.SimpleNamespace(ref='chief/wb-qwen4-35b-32768-nb', id=155709850),
            types.SimpleNamespace(ref='chief/tts-shootout-20261228', id=155709851),
        ]

        with _ensure_kagglesdk_request_types():
            # Case 1: AetherHub-managed wb-* worker without session_id -> NEVER sends kernel_id to cancel_kernel_session,
            # deletes disposable wb-* kernel cleanly to genuinely free the 2-slot batch GPU quota!
            res = compute_kaggle.cancel_kaggle_kernel_session(
                api,
                'chief/wb-qwen4-35b-32768-nb',
                kernel_id=155709850,
                raw_status={'id': 155709850, 'status': 'QUEUED'},
            )
            self.assertEqual(cancel_calls, [])
            self.assertTrue(res['cancelled'])
            self.assertEqual(res['method'], 'delete_managed_kernel')
            self.assertEqual(delete_calls, [('chief', 'wb-qwen4-35b-32768-nb')])

            # Case 2: Personal user notebook (tts-shootout-20261228) without session_id -> NEVER deletes AND NEVER fake-cancels!
            res_personal = compute_kaggle.cancel_kaggle_kernel_session(
                api,
                'chief/tts-shootout-20261228',
                kernel_id=155709851,
                raw_status={'id': 155709851, 'status': 'QUEUED'},
            )
            self.assertEqual(cancel_calls, [])
            self.assertFalse(res_personal['cancelled'])
            self.assertEqual(res_personal['reason'], 'personal_notebook_requires_manual_cancel')
            self.assertEqual(delete_calls, [('chief', 'wb-qwen4-35b-32768-nb')])

            # Case 3: Stale explicit session_id hits 403 on managed wb-* -> falls back cleanly to delete_managed_kernel
            res_403 = compute_kaggle.cancel_kaggle_kernel_session(
                api,
                'chief/wb-qwen4-35b-32768-nb',
                session_id=99999999,
                kernel_id=155709850,
            )
            self.assertEqual(cancel_calls, [99999999])
            self.assertTrue(res_403['cancelled'])
            self.assertEqual(res_403['method'], 'delete_managed_kernel')
            self.assertIn('403 Forbidden', res_403.get('fallback_from', ''))

    def test_stop_kaggle_handles_deleted_kernel_and_pushed_ref_surfaces_session_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn_file = Path(tmp) / 'conn.json'
            conn_file.write_text(json.dumps({
                'kernel_ref': 'chief/wb-qwen4-35b-32768-nb',
                'kernel_id': 155709850,
            }), encoding='utf8')
            api = MagicMock()
            api.get_config_value.return_value = 'chief'
            api.kernels_status.return_value = {'status': 'QUEUED'}

            cancel_fn = MagicMock(return_value={
                'attempted': True,
                'cancelled': True,
                'method': 'delete_managed_kernel',
                'reason': 'ok',
                'session_id': None,
            })
            res = compute_kaggle.stop_kaggle(
                {'workbench_root': tmp},
                {'connection_file': str(conn_file)},
                lambda _m: None,
                threading.Event(),
                kaggle_api_fn=lambda _c: api,
                cancel_session_fn=cancel_fn,
            )
            self.assertEqual(res['state'], 'stopped')
            self.assertEqual(res['kernel_status'], 'DELETED')
            self.assertEqual(res['method'], 'delete_managed_kernel')
            # Should NOT poll kernels_status again after deleting the managed kernel.
            self.assertEqual(api.kernels_status.call_count, 1)

            # Second stop after deletion hits 404 -> cleanly reports already_stopped/DELETED.
            err_404 = RuntimeError('404 Not Found')
            err_404.status = 404
            api.kernels_status.side_effect = err_404
            res_again = compute_kaggle.stop_kaggle(
                {'workbench_root': tmp},
                {'connection_file': str(conn_file)},
                lambda _m: None,
                threading.Event(),
                kaggle_api_fn=lambda _c: api,
                cancel_session_fn=cancel_fn,
            )
            self.assertEqual(res_again, {'state': 'already_stopped', 'kernel_status': 'DELETED'})

        # pushed_kernel_ref surfaces Kaggle's 2-slot batch GPU quota message from response.error.
        with self.assertRaises(Attention) as ctx:
            compute_kaggle.pushed_kernel_ref(
                types.SimpleNamespace(error='Maximum batch GPU session count of 2 reached.'),
                'chief/wb-qwen4-35b-32768-nb',
            )
        self.assertIn('2 个批处理 GPU 会话', str(ctx.exception))
        self.assertIn('Active Events', str(ctx.exception))

    def test_kaggle_api_falls_back_to_credentials_json_and_backfills_username(self):
        clean_env = {k: '' for k in ('KAGGLE_API_TOKEN', 'KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_CONFIG_DIR')}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clean_env, clear=False):
            work = Path(tmp) / 'work'
            priv = work / 'private' / 'kaggle-credentials.json'
            priv.parent.mkdir(parents=True)
            priv.write_text(json.dumps({
                'access_token': 'fallback' + '_tok_val',
                'username': 'oauth_chief',
            }), encoding='utf8')

            class _FakeApi:
                CONFIG_NAME_TOKEN = 'token'
                CONFIG_NAME_USER = 'username'
                CONFIG_NAME_KEY = 'key'

                def __init__(self):
                    self.config_values = {}
                    self._authenticated = False

                def authenticate(self):
                    raise SystemExit(1)

                def get_config_value(self, key):
                    return self.config_values.get(key)

            fake_mod = types.ModuleType('kaggle.api.kaggle_api_extended')
            fake_mod.KaggleApi = _FakeApi
            with patch.dict(sys.modules, {'kaggle': types.ModuleType('kaggle'), 'kaggle.api': types.ModuleType('kaggle.api'), 'kaggle.api.kaggle_api_extended': fake_mod}), \
                 patch.object(compute_kaggle.Path, 'home', return_value=Path(tmp) / 'empty_home'):
                api = compute_kaggle.kaggle_api({'workbench_root': str(work)})
            self.assertTrue(api._authenticated)
            self.assertEqual(api.get_config_value('username'), 'oauth_chief')
            self.assertEqual(api.get_config_value('token'), 'fallback_tok_val')

    def test_cli_doctor_recognizes_credentials_json_expired_and_unconfigured(self):
        import contextlib
        import io
        import desktop

        clean_env = {k: '' for k in ('KAGGLE_API_TOKEN', 'KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_CONFIG_DIR')}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clean_env, clear=False):
            home = Path(tmp) / 'home'
            data_dir = Path(tmp) / 'data'
            kdir = home / '.kaggle'
            kdir.mkdir(parents=True)
            data_dir.mkdir(parents=True)

            def run_doctor():
                buf = io.StringIO()
                cfg = {'workbench_root': str(data_dir), 'port': 18090, 'host': '127.0.0.1'}
                with patch.object(Path, 'home', return_value=home), \
                     patch('desktop.requests.Session') as mock_sess_cls, \
                     contextlib.redirect_stdout(buf):
                    mock_sess_cls.return_value.get.side_effect = requests.ConnectionError('offline')
                    desktop._cli_doctor(cfg, data_dir, as_json=True)
                return json.loads(buf.getvalue())

            # 1) No credentials -> unconfigured
            r0 = run_doctor()
            self.assertEqual(r0['auth']['kaggle'], 'unconfigured')

            # 2) Valid ~/.kaggle/credentials.json (kaggle>=2.2.5) -> configured
            cred_file = kdir / 'credentials.json'
            cred_file.write_text(json.dumps({
                'refresh_token': 'doc' + '_refresh_tok',
                'access_token': 'doc' + '_access_tok',
                'username': 'doctor_user',
            }), encoding='utf8')
            r1 = run_doctor()
            self.assertEqual(r1['auth']['kaggle'], 'configured')

            # 3) Expired access-token-only credentials.json -> expired
            cred_file.write_text(json.dumps({
                'access_token': 'doc' + '_expired_tok',
                'access_token_expiration': (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat(),
                'username': 'doctor_user',
            }), encoding='utf8')
            r2 = run_doctor()
            self.assertEqual(r2['auth']['kaggle'], 'expired')

    def test_compute_status_kaggle_reports_unconfigured_expired_and_ready_without_quota_view(self):
        import compute_status
        import language_options

        clean_env = {k: '' for k in ('KAGGLE_API_TOKEN', 'KAGGLE_USERNAME', 'KAGGLE_KEY', 'KAGGLE_CONFIG_DIR')}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, clean_env, clear=False):
            home = Path(tmp) / 'home'
            work = Path(tmp) / 'work'
            kdir = home / '.kaggle'
            kdir.mkdir(parents=True)
            work.mkdir(parents=True)
            cfg = {'workbench_root': str(work)}

            # 1) Unconfigured: kaggle_api raises Attention + no creds -> login='unconfigured'
            with patch.object(Path, 'home', return_value=home), \
                 patch.object(language_options, 'kaggle_api', side_effect=Attention('Kaggle 尚未登录。')):
                snap_unconf = compute_status.kaggle(cfg)
            self.assertEqual(snap_unconf['login'], 'unconfigured')

            # 2) Expired credentials.json: kaggle_api raises Attention -> login='expired'
            cred_file = kdir / 'credentials.json'
            cred_file.write_text(json.dumps({
                'access_token': 'st' + '_expired_tok',
                'access_token_expiration': (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat(),
                'username': 'status_user',
            }), encoding='utf8')
            with patch.object(Path, 'home', return_value=home), \
                 patch.object(language_options, 'kaggle_api', side_effect=Attention('Kaggle 尚未登录。')):
                snap_exp = compute_status.kaggle(cfg)
            self.assertEqual(snap_exp['login'], 'expired')

            # 3) Authenticated API without quota_view -> login='ready', quota_state='unavailable'
            class _ApiNoQuota:
                def get_config_value(self, key):
                    return 'status_user' if key == 'username' else None

            with patch.object(Path, 'home', return_value=home), \
                 patch.object(language_options, 'kaggle_api', return_value=_ApiNoQuota()):
                snap_ready = compute_status.kaggle(cfg)
            self.assertEqual(snap_ready['login'], 'ready')
            self.assertEqual(snap_ready['quota_state'], 'unavailable')

    def test_refresh_group_preserves_configured_flag_when_probe_child_times_out(self):
        import asyncio
        import compute_status

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'workbench_root': str(root)}
            cs = compute_status.ComputeStatus(cfg)

            # 1) Unconfigured radeon timeout -> login='unknown', configured not set
            with patch.object(compute_status, 'probe_child', side_effect=asyncio.TimeoutError()):
                asyncio.run(cs.refresh_group('radeon'))
            self.assertEqual(cs.platforms['radeon']['login'], 'unknown')
            self.assertFalse(cs.platforms['radeon'].get('configured'))

            # 2) Configured radeon (DPAPI store exists) hits 22s PROBE_TIMEOUT -> stays configured=True
            (root / 'private').mkdir(parents=True, exist_ok=True)
            (root / 'private/radeon-login.dpapi.json').write_text('{}', encoding='utf8')
            cs2 = compute_status.ComputeStatus(cfg)
            with patch.object(compute_status, 'probe_child', side_effect=asyncio.TimeoutError()):
                asyncio.run(cs2.refresh_group('radeon'))
            self.assertEqual(cs2.platforms['radeon']['login'], 'unknown')
            self.assertTrue(cs2.platforms['radeon'].get('configured'))


if __name__ == '__main__':
    unittest.main()
