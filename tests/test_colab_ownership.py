"""Colab ownership and shutdown evidence tests use isolated fake modules only."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch

import colab_shutdown


class ColabShutdownOwnershipTests(unittest.TestCase):
    def run_shutdown(self, marker_status=404, marker=None, stop_output='WORKBENCH_MODEL_STOPPED'):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = '/content/ai-workbench-qwen4-4096'
            identity = {'project': 'ai-workbench', 'deployment_id': 'colab-t4:qwen4:4096',
                        'runtime_id': '9efcc28818a85618742eaa44c9dea3052caea548a896e9a29ce049ee6da7c4e6', 'remote_root': remote}
            control = root / 'shutdown.json'
            control.write_text(json.dumps({'replica_root': str(root), 'account': 'fixture',
                'remote_root': remote, 'deployment_id': identity['deployment_id'],
                'runtime_id': identity['runtime_id'], 'remote_port': 11434}))
            session = Mock()
            session.get.return_value.status_code = marker_status
            if marker is not None:
                session.get.return_value.json.return_value = {'content': json.dumps(marker)}
            client = Mock()
            client.list_assignments.return_value = [types.SimpleNamespace(accelerator='T4',
                runtime_proxy_info=types.SimpleNamespace(url='https://runtime.invalid', token='fixture-token'))]
            settings = types.ModuleType('settings'); settings.ACCOUNTS = ['fixture']
            persist = types.ModuleType('_colab_persist_drive')
            persist.credentials = lambda account: (None, session)
            persist.execute_script = Mock(return_value=stop_output)
            package = types.ModuleType('colab_cli'); package.__path__ = []
            cli = types.ModuleType('colab_cli.client')
            cli.Client = lambda *args: client
            cli.Prod = lambda: None
            cli.Accelerator = types.SimpleNamespace(T4='T4')
            modules = {'settings': settings, '_colab_persist_drive': persist,
                       'colab_cli': package, 'colab_cli.client': cli}
            with patch.dict('sys.modules', modules):
                colab_shutdown.main(control)
            result = json.loads(control.with_suffix('.result.json').read_text())
            return result, persist.execute_script

    def test_missing_or_mismatched_ownership_stays_unknown_and_never_stops(self):
        result, execute = self.run_shutdown()
        self.assertEqual(result['state'], 'unknown')
        self.assertIsNone(result['gpu_running'])
        execute.assert_not_called()
        result, execute = self.run_shutdown(marker_status=200,
            marker={'project': 'ai-workbench', 'deployment_id': 'other',
                    'runtime_id': '9efcc28818a85618742eaa44c9dea3052caea548a896e9a29ce049ee6da7c4e6', 'remote_root': '/content/ai-workbench-qwen4-4096'})
        self.assertEqual(result['state'], 'unknown')
        execute.assert_not_called()

    def test_matching_deployment_stops_model_only_and_confirms_repeat_idempotently(self):
        marker = {'project': 'ai-workbench', 'deployment_id': 'colab-t4:qwen4:4096',
                  'runtime_id': '9efcc28818a85618742eaa44c9dea3052caea548a896e9a29ce049ee6da7c4e6', 'remote_root': '/content/ai-workbench-qwen4-4096'}
        result, execute = self.run_shutdown(marker_status=200, marker=marker)
        self.assertEqual(result['state'], 'stopped')
        self.assertIs(result['gpu_running'], True)
        self.assertIn('PORT=11434', execute.call_args.args[3])
        result, execute = self.run_shutdown(marker_status=200, marker=marker,
                                             stop_output='WORKBENCH_MODEL_ALREADY_STOPPED')
        self.assertEqual(result['state'], 'already_stopped')
        self.assertIs(result['gpu_running'], True)

    def test_failed_stop_confirmation_does_not_write_success_result(self):
        marker = {'project': 'ai-workbench', 'deployment_id': 'colab-t4:qwen4:4096',
                  'runtime_id': '9efcc28818a85618742eaa44c9dea3052caea548a896e9a29ce049ee6da7c4e6', 'remote_root': '/content/ai-workbench-qwen4-4096'}
        with self.assertRaisesRegex(RuntimeError, 'did not confirm'):
            self.run_shutdown(marker_status=200, marker=marker, stop_output='')

    def execute_stop_script(self, remote, port, deployment, proc_root=None):
        source=colab_shutdown.stop_script(str(remote),port,deployment)
        if proc_root is not None:
            source=source.replace("Path('/proc')",'Path('+repr(str(proc_root))+')')
        return subprocess.run([sys.executable,'-B','-X','utf8','-c',source],capture_output=True,text=True,timeout=8)

    def test_generated_script_executes_receipt_unknown_and_foreign_listener_branches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);remote=root/'remote';remote.mkdir()
            with socket.socket() as reserve:
                reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            missing=self.execute_stop_script(remote,port,'deployment-a')
            self.assertNotEqual(missing.returncode,0)
            self.assertIn('without matching stop evidence',missing.stderr)
            (remote/'workbench-stop-receipt.json').write_text(json.dumps({'deployment_id':'deployment-a','model_stopped':True}))
            repeated=self.execute_stop_script(remote,port,'deployment-a')
            self.assertEqual(repeated.returncode,0,repeated.stderr)
            self.assertIn('WORKBENCH_MODEL_ALREADY_STOPPED',repeated.stdout)
            other=self.execute_stop_script(remote,port,'deployment-b')
            self.assertNotEqual(other.returncode,0)
            (remote/'workbench-stop-receipt.json').write_text(json.dumps({'deployment_id':'deployment-a','model_stopped':False}))
            unconfirmed=self.execute_stop_script(remote,port,'deployment-a')
            self.assertNotEqual(unconfirmed.returncode,0)
            (remote/'workbench-stop-receipt.json').write_text(json.dumps({'deployment_id':'deployment-a','model_stopped':True}))
            with socket.socket() as listener:
                listener.bind(('127.0.0.1',port));listener.listen()
                foreign=self.execute_stop_script(remote,port,'deployment-a')
            self.assertNotEqual(foreign.returncode,0)
            self.assertIn('without matching owned process',foreign.stderr)

    def test_generated_script_stops_only_pid_with_matching_setup_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);remote=root/'remote';remote.mkdir()
            with socket.socket() as reserve:
                reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            setup=remote/'setup.py'
            setup.write_text('def stop_runtime(): pass\n')
            code='import socket,sys,time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",int(sys.argv[1]))); s.listen(); time.sleep(60)'
            proc=subprocess.Popen([sys.executable,'-u','-c',code,str(port),str(setup)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            try:
                (remote/'setup.pid').write_text(str(proc.pid))
                fake_proc=root/'proc'/str(proc.pid);fake_proc.mkdir(parents=True)
                (fake_proc/'cmdline').write_bytes(str(setup).encode()+b'\x00')
                deadline=time.monotonic()+3
                while time.monotonic()<deadline:
                    with socket.socket() as probe:
                        if probe.connect_ex(('127.0.0.1',port))==0:break
                    time.sleep(.02)
                result=self.execute_stop_script(remote,port,'deployment-owned',root/'proc')
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn('WORKBENCH_MODEL_STOPPED',result.stdout)
                self.assertTrue((remote/'workbench-stop-receipt.json').exists())
                proc.wait(timeout=3)
            finally:
                if proc.poll() is None:proc.terminate();proc.wait(timeout=3)

    def test_shutdown_requires_runtime_url_hash_to_match_owner_marker(self):
        import hashlib
        runtime_url='https://runtime.invalid/'
        identity={'project':'ai-workbench','deployment_id':'colab-t4:qwen4:4096',
                  'runtime_id':hashlib.sha256(runtime_url.rstrip('/').encode()).hexdigest(),
                  'remote_root':'/content/ai-workbench-qwen4-4096'}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);control=root/'shutdown.json'
            control.write_text(json.dumps({'replica_root':str(root),'account':'fixture',**{
                'remote_root':identity['remote_root'],'deployment_id':identity['deployment_id'],
                'runtime_id':identity['runtime_id'],'remote_port':11434}}))
            session=Mock();session.get.return_value.status_code=200
            session.get.return_value.json.return_value={'content':json.dumps(identity)}
            client=Mock();client.list_assignments.return_value=[types.SimpleNamespace(accelerator='T4',
                runtime_proxy_info=types.SimpleNamespace(url=runtime_url,token='fixture-token'))]
            settings=types.ModuleType('settings');settings.ACCOUNTS=['fixture']
            persist=types.ModuleType('_colab_persist_drive');persist.credentials=lambda account:(None,session)
            persist.execute_script=Mock(return_value='WORKBENCH_MODEL_STOPPED')
            package=types.ModuleType('colab_cli');package.__path__=[]
            cli=types.ModuleType('colab_cli.client');cli.Client=lambda *args:client;cli.Prod=lambda:None
            cli.Accelerator=types.SimpleNamespace(T4='T4')
            with patch.dict('sys.modules',{'settings':settings,'_colab_persist_drive':persist,
                                           'colab_cli':package,'colab_cli.client':cli}):
                colab_shutdown.main(control)
            self.assertEqual(json.loads(control.with_suffix('.result.json').read_text())['state'],'stopped')
            client.list_assignments.return_value[0].runtime_proxy_info.url='https://another-runtime.invalid/'
            session.get.return_value.json.return_value={'content':json.dumps(identity)}
            with patch.dict('sys.modules',{'settings':settings,'_colab_persist_drive':persist,
                                           'colab_cli':package,'colab_cli.client':cli}):
                colab_shutdown.main(control)
            self.assertEqual(json.loads(control.with_suffix('.result.json').read_text())['state'],'unknown')
            persist.execute_script.assert_called_once()

    def test_high_vram_a100_shutdown_and_fallback_without_stop_runtime(self):
        import hashlib
        runtime_url = 'https://a100-runtime.invalid/'
        identity = {
            'project': 'ai-workbench',
            'deployment_id': 'colab-a100:muse-glimmer-15-heretic-q6:1048576',
            'runtime_id': hashlib.sha256(runtime_url.rstrip('/').encode()).hexdigest(),
            'remote_root': '/content/ai-workbench-muse-glimmer',
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root / 'shutdown-a100.json'
            control.write_text(json.dumps({
                'replica_root': str(root),
                'provider': 'colab-a100',
                'account': 'fixture',
                'remote_root': identity['remote_root'],
                'deployment_id': identity['deployment_id'],
                'runtime_id': identity['runtime_id'],
                'remote_port': 18500,
            }))
            session = Mock()
            session.get.return_value.status_code = 200
            session.get.return_value.json.return_value = {'content': json.dumps(identity)}
            client = Mock()
            client.list_assignments.return_value = [
                types.SimpleNamespace(
                    accelerator='A100',
                    runtime_proxy_info=types.SimpleNamespace(url=runtime_url, token='fixture-token'),
                )
            ]
            settings = types.ModuleType('settings')
            settings.ACCOUNTS = ['fixture']
            persist = types.ModuleType('_colab_persist_drive')
            persist.credentials = lambda account: (None, session)
            persist.execute_script = Mock(return_value='WORKBENCH_MODEL_STOPPED')
            package = types.ModuleType('colab_cli')
            package.__path__ = []
            cli = types.ModuleType('colab_cli.client')
            cli.Client = lambda *args: client
            cli.Prod = lambda: None
            cli.Accelerator = types.SimpleNamespace(T4='T4', A100='A100', G4='G4', H100='H100', L4='L4')
            with patch.dict('sys.modules', {
                'settings': settings,
                '_colab_persist_drive': persist,
                'colab_cli': package,
                'colab_cli.client': cli,
            }):
                colab_shutdown.main(control)
            res = json.loads(control.with_suffix('.result.json').read_text())
            self.assertEqual(res['state'], 'stopped')
            persist.execute_script.assert_called_once()

            # Verify stop_script works even when setup.py lacks stop_runtime()
            remote = root / 'remote_no_fn'
            remote.mkdir()
            with socket.socket() as reserve:
                reserve.bind(('127.0.0.1', 0))
                port = reserve.getsockname()[1]
            setup = remote / 'setup.py'
            setup.write_text('# legacy worker without stop_runtime\n')
            code = 'import socket,sys,time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",int(sys.argv[1]))); s.listen(); time.sleep(60)'
            proc = subprocess.Popen([sys.executable, '-u', '-c', code, str(port), str(setup)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                (remote / 'setup.pid').write_text(str(proc.pid))
                fake_proc = root / 'proc' / str(proc.pid)
                fake_proc.mkdir(parents=True)
                (fake_proc / 'cmdline').write_bytes(str(setup).encode() + b'\x00')
                deadline = time.monotonic() + 3
                while time.monotonic() < deadline:
                    with socket.socket() as probe:
                        if probe.connect_ex(('127.0.0.1', port)) == 0:
                            break
                    time.sleep(0.02)
                out = self.execute_stop_script(remote, port, 'dep-no-fn', root / 'proc')
                self.assertEqual(out.returncode, 0, out.stderr)
                self.assertIn('WORKBENCH_MODEL_STOPPED', out.stdout)
                proc.wait(timeout=3)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=3)

    def test_release_gpu_calls_unassign_and_stops_ccu_billing(self):
        import hashlib
        runtime_url = 'https://g4-runtime.invalid/'
        identity = {
            'project': 'ai-workbench',
            'deployment_id': 'colab-a100:muse-glimmer-15-heretic-q8:1048576',
            'runtime_id': hashlib.sha256(runtime_url.rstrip('/').encode()).hexdigest(),
            'remote_root': '/content/ai-workbench-muse-glimmer-q8',
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root / 'shutdown-g4.json'
            control.write_text(json.dumps({
                'replica_root': str(root),
                'provider': 'colab-a100',
                'account': 'fixture',
                'remote_root': identity['remote_root'],
                'deployment_id': identity['deployment_id'],
                'runtime_id': identity['runtime_id'],
                'remote_port': 18500,
                'release_gpu': True,
            }))
            session = Mock()
            session.get.return_value.status_code = 200
            session.get.return_value.json.return_value = {'content': json.dumps(identity)}
            client = Mock()
            client.list_assignments.return_value = [
                types.SimpleNamespace(
                    accelerator='G4',
                    endpoint='m-s-g4-test-ep',
                    runtime_proxy_info=types.SimpleNamespace(url=runtime_url, token='fixture-token'),
                )
            ]
            settings = types.ModuleType('settings')
            settings.ACCOUNTS = ['fixture']
            persist = types.ModuleType('_colab_persist_drive')
            persist.credentials = lambda account: (None, session)
            persist.execute_script = Mock(return_value='WORKBENCH_MODEL_STOPPED')
            package = types.ModuleType('colab_cli')
            package.__path__ = []
            cli = types.ModuleType('colab_cli.client')
            cli.Client = lambda *args: client
            cli.Prod = lambda: None
            cli.Accelerator = types.SimpleNamespace(T4='T4', A100='A100', G4='G4', H100='H100', L4='L4')
            with patch.dict('sys.modules', {
                'settings': settings,
                '_colab_persist_drive': persist,
                'colab_cli': package,
                'colab_cli.client': cli,
            }):
                colab_shutdown.main(control)
            res = json.loads(control.with_suffix('.result.json').read_text())
            self.assertEqual(res['state'], 'stopped')
            self.assertIs(res['gpu_running'], False)
            self.assertIs(res['gpu_released'], True)
            client.unassign.assert_called_once_with('m-s-g4-test-ep')

    def test_colab_settings_gpu_filter_worker_and_capabilities(self):
        import ast
        import colab_adapter
        from compute import colab as compute_colab
        import model_capabilities

        opts = compute_colab.colab_settings({})
        self.assertEqual(opts['gpu_order'], ['G4', 'A100', 'H100', 'L4'])
        self.assertEqual(opts['idle_release_sec'], 3600)
        self.assertTrue(opts['release_on_stop'])
        self.assertTrue(opts['drive_cache'])

        filtered = colab_adapter._filter_gpu_order(['L4', 'A100', 'G4'], 36)
        self.assertEqual(filtered, ['A100', 'G4'])

        worker_tpl = (Path(__file__).resolve().parent.parent / 'colab_llama_worker.py').read_text(encoding='utf8')
        src = colab_adapter.modern_worker_source(
            worker_tpl, '/content/ai-workbench-test', 'sk-test', 32768,
            {'repository': 'org/repo', 'revision': 'a' * 40, 'filename': 'm.gguf', 'bytes': 1024, 'sha256': 'b' * 64},
            'test-alias', 18500, drive_cache=True,
        )
        ast.parse(src)
        self.assertIn('DRIVE_CACHE = True', src)
        self.assertIn('tunnel_watchdog.py', src)
        self.assertIn('def stop_runtime():', src)

        glim_cap = model_capabilities.resolve_capabilities({'alias': 'muse-glimmer-1.5-30b-heretic-q6'})
        self.assertEqual(glim_cap['thinking'], 'effort_low_high')
        self.assertTrue(glim_cap['vision'])
        payload = {}
        model_capabilities.apply_thinking(payload, glim_cap, enable=False)
        self.assertEqual(payload['reasoning_effort'], 'low')

    def test_compute_proxy_imports_without_psutil_and_cleans_dead_proxy(self):
        root = str(Path(__file__).resolve().parent.parent)
        probe = (
            "import sys, types\n"
            f"sys.path.insert(0, {root!r})\n"
            "sys.modules['psutil'] = None\n"
            "from compute.proxy import fix_replica_proxy\n"
            "import colab_shutdown, compute_status\n"
            "fake_settings = types.SimpleNamespace(PROXIES={'http': 'http://127.0.0.1:1', 'https': 'http://127.0.0.1:1'})\n"
            "fix_replica_proxy(fake_settings)\n"
            "assert fake_settings.PROXIES == {} or not fake_settings.PROXIES.get('http', '').endswith(':1')\n"
            "fake2 = types.SimpleNamespace(PROXIES={'http': 'http://127.0.0.1:1'})\n"
            "colab_shutdown._fix_replica_proxy(fake2)\n"
            "assert not fake2.PROXIES.get('http', '').endswith(':1')\n"
            "print('ISOLATED_OK')\n"
        )
        proc = subprocess.run([sys.executable, '-B', '-X', 'utf8', '-c', probe], capture_output=True, text=True, timeout=10)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('ISOLATED_OK', proc.stdout)

        import compute
        self.assertIn('detect_gpus', dir(compute))
        self.assertTrue(callable(compute.stop_colab_service))

    def test_compute_status_colab_multi_account_aggregation(self):
        import compute_status

        with tempfile.TemporaryDirectory() as tmp:
            replica = Path(tmp)
            (replica / '_colab_persist_drive.py').write_text('# stub\n', encoding='utf8')
            for fname in ('token.account1.json', 'token.account2.json', 'token.account3.json'):
                (replica / fname).write_text('{}', encoding='utf8')

            class _FakeTransport:
                def __init__(self, acc):
                    self.acc = acc
                def __enter__(self):
                    return self
                def __exit__(self, *a):
                    return False

            class _FakeClient:
                def __init__(self, _prod, transport):
                    self.acc = transport.acc
                def list_assignments(self):
                    if self.acc == 'token.account3.json':
                        err = RuntimeError('invalid_grant')
                        err.status = 401
                        raise err
                    if self.acc == 'token.account2.json':
                        return [types.SimpleNamespace(accelerator='A100')]
                    return []
                def get_consumption_user_info(self):
                    if self.acc == 'token.account2.json':
                        return types.SimpleNamespace(paid_compute_units_balance=2707.42, consumption_rate_hourly=9.59)
                    return types.SimpleNamespace(paid_compute_units_balance=191.55, consumption_rate_hourly=0.0)

            settings = types.ModuleType('settings')
            settings.CONFIG_DIR = str(replica)
            settings.ACCOUNTS = ['token.account1.json', 'token.account2.json']
            settings.PROXIES = {}
            persist = types.ModuleType('_colab_persist_drive')
            persist.credentials = lambda acc: (None, _FakeTransport(acc))
            package = types.ModuleType('colab_cli')
            package.__path__ = []
            cli = types.ModuleType('colab_cli.client')
            cli.Client = _FakeClient
            cli.Prod = lambda: None
            cli.Accelerator = types.SimpleNamespace(T4='T4', A100='A100', G4='G4', H100='H100', L4='L4')

            with patch.dict('sys.modules', {
                'settings': settings,
                '_colab_persist_drive': persist,
                'colab_cli': package,
                'colab_cli.client': cli,
            }):
                snap = compute_status.colab({'colab_replica_root': str(replica)}, 'colab-a100')

            self.assertEqual(snap['login'], 'ready')
            self.assertEqual(snap['runtime'], 'running')
            self.assertAlmostEqual(snap['quota']['remaining'], 2898.97, places=2)
            self.assertAlmostEqual(snap['quota']['hourly'], 9.59, places=2)
            self.assertEqual(len(snap['accounts']), 3)
            by_label = {a['label']: a for a in snap['accounts']}
            self.assertTrue(by_label['account2']['running'])
            self.assertEqual(by_label['account2']['accelerators'], ['A100'])
            self.assertEqual(by_label['account3']['login'], 'expired')

    def test_local_detect_gpus_filters_zero_mib_virtual_adapters(self):
        from compute import local as compute_local

        fake_proc = types.SimpleNamespace(
            returncode=0,
            stdout=json.dumps([
                {'Name': 'MuMu Virtual Display Adapter', 'AdapterRAM': 0, 'AdapterCompatibility': 'MuMu'},
                {'Name': 'Intel(R) Iris(R) Xe Graphics', 'AdapterRAM': 2147483648, 'AdapterCompatibility': 'Intel Corporation'},
            ]),
        )
        with patch('compute.local.shutil.which', return_value=None), \
             patch('compute.local.os.name', 'nt'), \
             patch('compute.local.subprocess.run', return_value=fake_proc):
            gpus = compute_local.detect_gpus()
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]['name'], 'Intel(R) Iris(R) Xe Graphics')
        self.assertEqual(gpus[0]['index'], 0)

    def test_custom_gpu_order_account_routing_and_oauth_label_validation(self):
        import colab_adapter
        from compute import colab as compute_colab
        from gateway import Attention

        # Custom GPU order preserves removals and accepts custom future GPU names
        custom = compute_colab.colab_settings({
            'colab_settings': {
                'gpu_order': ['g4', 'b200', 't4', 'BAD GPU!', 'g4'],
                'disabled_accounts': ['token.account3.json', '../hack.json'],
            }
        })
        self.assertEqual(custom['gpu_order'], ['G4', 'B200', 'T4'])
        self.assertEqual(custom['disabled_accounts'], ['token.account3.json'])

        # Account label normalization & path-traversal rejection
        self.assertEqual(compute_colab.normalize_colab_account('free-t4-1'), ('token.free-t4-1.json', 'free-t4-1'))
        self.assertEqual(compute_colab.normalize_colab_account('token.account3.json'), ('token.account3.json', 'account3'))
        for bad in ('', '../evil', 'a/b', 'a\\b', '..'):
            with self.assertRaises(Attention):
                compute_colab.normalize_colab_account(bad)

        # Free T4 prioritizes 0-CU free accounts; High-VRAM prioritizes highest CCU
        idle = [
            {'account': 'token.paid_mid.json', 'ccu': 191.5},
            {'account': 'token.free1.json', 'ccu': 0.0},
            {'account': 'token.paid_high.json', 'ccu': 2705.9},
        ]
        self.assertEqual(
            [x['account'] for x in colab_adapter._select_free_accounts_order(idle, is_high_vram=True)],
            ['token.paid_high.json', 'token.paid_mid.json', 'token.free1.json'],
        )
        self.assertEqual(
            [x['account'] for x in colab_adapter._select_free_accounts_order(idle, is_high_vram=False)],
            ['token.free1.json', 'token.paid_mid.json', 'token.paid_high.json'],
        )

        # Disabled accounts excluded unless explicitly force_account pinned
        with tempfile.TemporaryDirectory() as tmp:
            cfg_dir = Path(tmp)
            for fn in ('token.account1.json', 'token.account2.json', 'token.account3.json'):
                (cfg_dir / fn).write_text('{}', encoding='utf8')
            fake_settings = types.SimpleNamespace(CONFIG_DIR=str(cfg_dir), ACCOUNTS=['token.account1.json'])
            disc = colab_adapter._discover_accounts(
                fake_settings, None, True, disabled_accounts=['token.account2.json']
            )
            self.assertNotIn('token.account2.json', disc)
            self.assertIn('token.account1.json', disc)
            pinned = colab_adapter._discover_accounts(
                fake_settings, None, True, disabled_accounts=['token.account2.json'], force_account='token.account2.json'
            )
            self.assertEqual(pinned, ['token.account2.json'])


if __name__ == '__main__':
    unittest.main()
