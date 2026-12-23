"""Unit tests for the 5 AetherHub architecture hardening fixes."""
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from aiohttp.test_utils import TestClient, TestServer

from app import create_app
from compute import radeon_apps, radeon_env, radeon_tasks, recipe_schema
from gateway import Attention, Stopped
from jobs import JobManager
import verify as verifier


def _free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


class DeploymentHotReloadAndMutexTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.port = _free_port()
        self.origin = f'http://127.0.0.1:{self.port}'
        self.config = {
            'host': '127.0.0.1',
            'port': self.port,
            'workbench_root': str(self.root),
            'radeon_auth': str(self.root / 'private/radeon/connection.json'),
            'local_runtime': {'ollama_url': 'http://127.0.0.1:1', 'llama_url': '', 'llama_server_path': '', 'engine': 'auto'},
        }
        self.manager = JobManager(self.root, self.config)
        self.probe_patch = patch('providers.probe', return_value={})
        self.probe_patch.start()
        self.addCleanup(self.probe_patch.stop)
        self.gpu_patch = patch('compute.local.detect_gpus', return_value=[])
        self.gpu_patch.start()
        self.addCleanup(self.gpu_patch.stop)

        self.app = create_app(self.config, self.manager)
        self.client = TestClient(TestServer(self.app, host='127.0.0.1', port=self.port))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

        state = await (await self.client.get('/api/state')).json()
        self.csrf = state['csrf']
        self.headers = {'Origin': self.origin, 'X-Workbench-Token': self.csrf}

    async def test_hot_reload_and_3way_overwrite_guard(self):
        dep_path = self.root / 'private/deployments.json'
        dep_path.parent.mkdir(parents=True, exist_ok=True)

        # Persist initial state from running server
        self.manager.release.save()
        raw = json.loads(dep_path.read_text('utf8'))
        raw['services']['wb-ext-h3'] = {
            'id': 'wb-ext-h3',
            'kind': 'webapp',
            'title': 'MiniMax-H3 External',
            'machine': 'radeon',
            'status': 'ready',
            'ui_url': 'http://127.0.0.1:18195/',
        }
        # Advance mtime slightly to guarantee stamp change even on coarse filesystems
        dep_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding='utf8')
        st = dep_path.stat()
        os.utime(dep_path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))

        # Live /api/state picks up external service without restarting server
        state = await (await self.client.get('/api/state')).json()
        ids = [s['id'] for s in state['release']['services']]
        self.assertIn('wb-ext-h3', ids)
        self.assertIn('frontend_dist', state)

        # Now add a second external service on disk, and trigger a local mutation (rotate_gateway_key)
        raw2 = json.loads(dep_path.read_text('utf8'))
        raw2['services']['wb-ext-second'] = {
            'id': 'wb-ext-second',
            'kind': 'webapp',
            'title': 'Second External App',
            'machine': 'radeon',
            'status': 'stopped',
            'ui_url': 'http://127.0.0.1:18196/',
        }
        dep_path.write_text(json.dumps(raw2, ensure_ascii=False, indent=2), encoding='utf8')
        st2 = dep_path.stat()
        os.utime(dep_path, ns=(st2.st_atime_ns, st2.st_mtime_ns + 10_000_000))

        rot = await self.client.post('/api/gateway/rotate', headers=self.headers)
        self.assertEqual(rot.status, 200)
        new_key = (await rot.json())['api_key']

        # Both the rotated key AND the externally added service must survive on disk
        after_disk = json.loads(dep_path.read_text('utf8'))
        self.assertEqual(after_disk['gateway_key'], new_key)
        self.assertIn('wb-ext-h3', after_disk['services'])
        self.assertIn('wb-ext-second', after_disk['services'])

        # Explicit reload endpoint succeeds cleanly
        rel = await self.client.post('/api/release/reload', headers=self.headers)
        self.assertEqual(rel.status, 200)
        rel_body = await rel.json()
        self.assertIn('wb-ext-second', [s['id'] for s in rel_body['release']['services']])

    async def test_single_gpu_radeon_mutex_stops_conflicting_service(self):
        rel = self.manager.release
        rel.data['services']['wb-old-radeon'] = {
            'id': 'wb-old-radeon',
            'kind': 'webapp',
            'title': 'Old Radeon App',
            'machine': 'radeon',
            'status': 'ready',
            'remote_root': '/workspace/radeon-pih3',
            'remote_port': 18190,
            'remote_processes': [['pih3-server.pid', 'pih3-server.py']],
        }
        rel.data['services']['wb-other-machine'] = {
            'id': 'wb-other-machine',
            'kind': 'language',
            'title': 'Local GPU LLM',
            'machine': 'local-gpu',
            'status': 'ready',
        }
        rel.save()

        stopped_calls = []
        logs = []
        with patch('compute.radeon_apps.stop_radeon_webapp', side_effect=lambda cfg, svc, emit, cancel: stopped_calls.append(svc['id'])):
            stopped = rel._stop_conflicting_radeon_services(
                self.config,
                'wb-new-radeon',
                logs.append,
                threading.Event(),
            )
        self.assertEqual(stopped, ['wb-old-radeon'])
        self.assertEqual(stopped_calls, ['wb-old-radeon'])
        self.assertEqual(rel.data['services']['wb-old-radeon']['status'], 'stopped')
        self.assertEqual(rel.data['services']['wb-other-machine']['status'], 'ready')
        self.assertTrue(any('自动停旧释放显存' in m for m in logs))


class RadeonTaskStateMachineTests(unittest.TestCase):
    def test_poll_detached_worker_streams_progress_and_finishes(self):
        states = [
            {'stage': 'downloading_model', 'completed': 1024, 'total': 4096, 'bytes_per_second': 512, 'detail': '1/35'},
            {'stage': 'ready', 'pid': 999},
        ]

        class FakeGW:
            def read(self, name, default=None):
                return states.pop(0) if states else {'stage': 'ready'}

            def run(self, code, timeout=20):
                return {'alive': True, 'pid': 999, 'tail': ''}

        emitted = []
        final = radeon_tasks.poll_detached_worker(
            FakeGW(),
            remote_root='/workspace/demo',
            emit=emitted.append,
            cancel=threading.Event(),
            prefix='Demo：',
            poll_interval=0.01,
        )
        self.assertEqual(final['stage'], 'ready')
        self.assertTrue(any('1/35' in getattr(m, 'message', str(m)) for m in emitted))
        self.assertEqual(emitted[0].download['bytes_per_second'], 512)

    def test_poll_detached_worker_detects_silent_crash(self):
        class DeadWorkerGW:
            def read(self, name, default=None):
                return {'stage': 'installing_runtime'}

            def run(self, code, timeout=20):
                return {'alive': False, 'pid': 4242, 'tail': 'line1\nRuntimeError: disk full'}

        with self.assertRaises(Attention) as ctx:
            radeon_tasks.poll_detached_worker(
                DeadWorkerGW(),
                remote_root='/workspace/demo',
                cancel=threading.Event(),
                error_prefix='部署失败',
                poll_interval=0.01,
                liveness_check_every=2,
            )
        self.assertIn('意外退出', str(ctx.exception))
        self.assertIn('RuntimeError: disk full', str(ctx.exception))

    def test_poll_detached_worker_respects_cancel(self):
        cancel = threading.Event()
        cancel.set()

        class FakeGW:
            def read(self, name, default=None):
                return {'stage': 'downloading_model'}

        with self.assertRaises(Stopped):
            radeon_tasks.poll_detached_worker(FakeGW(), remote_root='/workspace/demo', cancel=cancel)


class StoragePreflightAndSchemaTests(unittest.TestCase):
    def test_storage_headroom_accounts_for_cached_weights_and_fails_fast(self):
        env = radeon_env.assess_environment({
            'gpu_arch': 'gfx1100',
            'vram_bytes': 48 * 1024**3,
            'host_ram_bytes': 512 * 1024**3,
            'cgroup_v2_max': str(55 * 1024**3),
            'workspace_free_bytes': 10 * 1024**3,
            'vartmp_free_bytes': 50 * 1024**3,
            'cached_model_dirs': {
                'radeon-h3-ncnn': 125 * 1024**3,
                'old-unused-model': 80 * 1024**3,
            },
        })
        # Resuming already-cached 125 GiB out of 140 GiB needs only 15 + 5 = 20 GiB <= 50 GiB free
        ok = radeon_env.check_storage_headroom(env, 140, app_slug='radeon-h3-ncnn', weight_dir='/var/tmp/aetherhub-models/radeon-h3-ncnn')
        self.assertTrue(ok['ok'])
        self.assertEqual(ok['cached_gib'], 125.0)

        # Fresh 140 GiB model needs 145 GiB > 50 GiB free -> fails fast with reclaimable dir hint
        with self.assertRaises(Attention) as ctx:
            radeon_env.check_storage_headroom(env, 140, app_slug='brand-new-model', weight_dir='/var/tmp/aetherhub-models/brand-new-model')
        self.assertIn('可用空间不足', str(ctx.exception))
        self.assertIn('radeon-h3-ncnn', str(ctx.exception))

    def test_declarative_recipe_schema_and_validation(self):
        self.assertIn('radeon-pih3', radeon_apps.PRESETS)
        self.assertIn('radeon-h3-ncnn', radeon_apps.PRESETS)
        self.assertIn('radeon-h3-comfy', radeon_apps.PRESETS)
        h3 = radeon_apps.PRESETS['radeon-h3-ncnn']
        self.assertEqual(h3['runtime_kind'], 'native_binary')
        self.assertEqual(h3['min_storage_gib'], 140)
        self.assertEqual(h3['budget_defaults'], {'vram_budget_mib': 32768, 'ram_budget_mib': 24576})
        comfy = radeon_apps.PRESETS['radeon-h3-comfy']
        self.assertEqual(comfy['runtime_kind'], 'comfyui_rocm')
        self.assertEqual(comfy['local_port'], 18196)
        self.assertEqual(comfy['health_path'], '/system_stats')

        bad = recipe_schema.WebAppRecipe(
            id='bad-app',
            space_id='a/b',
            title='Bad',
            runtime_kind='unsupported_kind',
            slug='bad-app',
            local_port=18999,
            remote_port=18999,
            remote_processes=(('a.pid', 'a.py'),),
            entry_links=({'label': 'Open', 'url': 'http://127.0.0.1:18999/'},),
        )
        with self.assertRaises(ValueError):
            bad.validate()

    def test_frontend_dist_status_detects_fresh_and_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'frontend/src').mkdir(parents=True)
            (root / 'web').mkdir(parents=True)
            src = root / 'frontend/src/App.tsx'
            dist = root / 'web/index.html'
            src.write_text('export const x = 1;', encoding='utf8')
            dist.write_text('<html></html>', encoding='utf8')
            now = time.time()
            os.utime(src, (now - 10, now - 10))
            os.utime(dist, (now, now))

            fresh = verifier.frontend_dist_status(root)
            self.assertTrue(fresh['built'])
            self.assertFalse(fresh['stale'])

            os.utime(src, (now + 20, now + 20))
            stale = verifier.frontend_dist_status(root)
            self.assertTrue(stale['built'])
            self.assertTrue(stale['stale'])
            self.assertIn('frontend/src/App.tsx', stale['stale_files'])

            dist.unlink()
            missing = verifier.frontend_dist_status(root)
            self.assertFalse(missing['built'])
            self.assertTrue(missing['stale'])


if __name__ == '__main__':
    unittest.main()
