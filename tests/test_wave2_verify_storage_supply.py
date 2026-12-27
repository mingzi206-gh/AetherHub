"""Wave 2 regression tests for C10 (non-Chat verify + ModelScope M1 refresh),
C13 (model_artifacts Drive cross-device cache, aria2c sparse cleanup/0600 input-file, Stopped passthrough),
and C17 (cloudflared/Strata SHA256 supply-chain locking, trust_remote_code default False, safe tar extract).
"""
import ast
import asyncio
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import stat
import tarfile
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import requests

from app import create_app
import colab_llama_worker
from compute import ephemeral_tunnel
from compute import radeon_apps
from compute import radeon_env
from engines import audio as audio_engine
from engines import strata as strata_engine
from engines import vllm as vllm_engine
from gateway import Attention, Stopped
from jobs import JobManager
import model_artifacts
import release as release_mod

ROOT = Path(__file__).resolve().parent.parent


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _make_streaming_resp(payload: bytes, *, status_code: int = 200):
    resp = Mock()
    resp.status_code = status_code
    resp.ok = 200 <= status_code < 300
    resp.headers = {'Content-Length': str(len(payload))}
    resp.__enter__ = Mock(return_value=resp)
    resp.__exit__ = Mock(return_value=False)
    resp.iter_content.return_value = iter([payload])
    if not resp.ok:
        resp.raise_for_status.side_effect = requests.HTTPError(f'HTTP {status_code}')
    return resp


class C10VerifyAndModelScopeRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.port = _free_port()
        self.config = {'host': '127.0.0.1', 'port': self.port, 'workbench_root': str(self.root), 'modules': []}
        self.manager = JobManager(self.root, self.config)
        self.probe_patch = patch('providers.probe', return_value={})
        self.probe_patch.start()
        self.addCleanup(self.probe_patch.stop)
        self.client = TestClient(
            TestServer(create_app(self.config, self.manager), host='127.0.0.1', port=self.port)
        )
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.release = self.manager.release

    async def test_verify_embedding_uses_embeddings_endpoint_and_never_chat(self):
        hits = []

        async def reject_chat(request):
            hits.append('chat')
            return web.json_response({'error': 'chat unsupported'}, status=400)

        async def handle_embeddings(request):
            hits.append('embeddings')
            body = await request.json()
            self.assertEqual(body['model'], 'bge-m3-internal')
            return web.json_response({'object': 'list', 'data': [{'object': 'embedding', 'index': 0, 'embedding': [0.1, 0.2]}]})

        up = web.Application()
        up.router.add_post('/v1/chat/completions', reject_chat)
        up.router.add_post('/v1/embeddings', handle_embeddings)
        srv = TestServer(up)
        await srv.start_server()
        self.addAsyncCleanup(srv.close)

        row = {
            'machine': 'radeon',
            'model': 'custom-bge-m3',
            'title': 'BGE-M3 Embedding',
            'kind': 'language',
            'task': 'embedding',
            'context': 8192,
            'devices': [],
        }
        ep = {'base_url': str(srv.make_url('/v1')), 'model': 'bge-m3-internal', 'api_key': 'up-key'}
        await asyncio.to_thread(self.release.verify, 'wb-embed-1', row, ep, threading.Event())
        self.assertEqual(hits, ['embeddings'])
        self.assertEqual(self.release.data['services']['wb-embed-1']['status'], 'ready')
        self.assertEqual(self.release.data['services']['wb-embed-1']['task'], 'embedding')

    async def test_verify_embedding_rejects_empty_data(self):
        async def empty_embeddings(request):
            return web.json_response({'object': 'list', 'data': []})

        up = web.Application()
        up.router.add_post('/v1/embeddings', empty_embeddings)
        srv = TestServer(up)
        await srv.start_server()
        self.addAsyncCleanup(srv.close)

        row = {
            'machine': 'radeon',
            'model': 'custom-embed-empty',
            'title': 'Empty Embed',
            'kind': 'language',
            'task': 'embedding',
            'context': 4096,
            'devices': [],
        }
        ep = {'base_url': str(srv.make_url('/v1')), 'model': 'm-empty', 'api_key': ''}
        with self.assertRaises(Attention):
            await asyncio.to_thread(self.release.verify, 'wb-embed-empty', row, ep, threading.Event())

    async def test_verify_rerank_uses_rerank_endpoint_and_never_chat(self):
        hits = []

        async def reject_chat(request):
            hits.append('chat')
            return web.json_response({'error': 'chat unsupported'}, status=400)

        async def handle_rerank(request):
            hits.append('rerank')
            body = await request.json()
            self.assertEqual(body['model'], 'bge-reranker-internal')
            return web.json_response({'results': [{'index': 0, 'relevance_score': 0.91}]})

        up = web.Application()
        up.router.add_post('/v1/chat/completions', reject_chat)
        up.router.add_post('/v1/rerank', handle_rerank)
        srv = TestServer(up)
        await srv.start_server()
        self.addAsyncCleanup(srv.close)

        row = {
            'machine': 'radeon',
            'model': 'custom-bge-rerank',
            'title': 'BGE Reranker',
            'kind': 'language',
            'context': 4096,
            'devices': [],
        }
        ep = {'base_url': str(srv.make_url('/v1')), 'model': 'bge-reranker-internal', 'api_key': 'up-key', 'task': 'rerank'}
        await asyncio.to_thread(self.release.verify, 'wb-rerank-1', row, ep, threading.Event())
        self.assertEqual(hits, ['rerank'])
        self.assertEqual(self.release.data['services']['wb-rerank-1']['status'], 'ready')

    async def test_verify_audio_and_media_use_health_and_models_never_chat(self):
        hits = []

        async def reject_chat(request):
            hits.append('chat')
            return web.json_response({'error': 'chat unsupported'}, status=400)

        async def handle_health(request):
            hits.append('health')
            return web.json_response({'status': 'ok'})

        async def handle_models(request):
            hits.append('models')
            return web.json_response({'object': 'list', 'data': [{'id': 'worker-model'}]})

        up = web.Application()
        up.router.add_post('/v1/chat/completions', reject_chat)
        up.router.add_get('/health', handle_health)
        up.router.add_get('/v1/models', handle_models)
        srv = TestServer(up)
        await srv.start_server()
        self.addAsyncCleanup(srv.close)

        base_v1 = str(srv.make_url('/v1'))
        # Audio via engine='audio' + task='asr'
        audio_row = {
            'machine': 'radeon',
            'model': 'whisper-v3',
            'title': 'Whisper V3',
            'kind': 'language',
            'engine': 'audio',
            'task': 'asr',
            'context': 4096,
            'devices': [],
        }
        await asyncio.to_thread(
            self.release.verify,
            'wb-audio-1',
            audio_row,
            {'base_url': base_v1, 'model': 'worker-model', 'api_key': ''},
            threading.Event(),
        )
        self.assertEqual(hits, ['health', 'models'])
        self.assertEqual(self.release.data['services']['wb-audio-1']['status'], 'ready')

        # Media via kind='media' directly
        hits.clear()
        media_row = {
            'machine': 'radeon',
            'model': 'wan-video',
            'title': 'Wan Video',
            'kind': 'media',
            'context': 4096,
            'devices': [],
        }
        await asyncio.to_thread(
            self.release.verify,
            'wb-media-1',
            media_row,
            {'base_url': base_v1, 'model': 'worker-model', 'api_key': '', 'engine': 'media', 'task': 'video'},
            threading.Event(),
        )
        self.assertEqual(hits, ['health', 'models'])
        self.assertEqual(self.release.data['services']['wb-media-1']['status'], 'ready')

    def test_wait_modelscope_refreshes_session_on_login_required_and_retries_once(self):
        class UserError(Exception):
            pass

        class LoginRequired(UserError):
            pass

        running = {'AcceleratorType': 'GPU', 'ResourceType': 'free', 'InstanceId': 'inst-1', 'Status': 'Running'}
        first_client = Mock()
        first_client.notebooks.side_effect = LoginRequired('session expired')
        second_client = Mock()
        second_client.notebooks.return_value = [running]

        core = Mock()
        core.UserError = UserError
        core.LoginRequired = LoginRequired
        core.ModelScopeClient.side_effect = [first_client, second_client]

        emitted = []
        cfg = {'image_root': str(self.root / 'image'), 'workbench_root': str(self.root)}
        with patch('providers.load_image_core', return_value=core), \
             patch('compute.modelscope.refresh_modelscope_session_from_token', return_value=True) as ref_mock:
            self.release.wait_modelscope(cfg, emitted.append, threading.Event())
        ref_mock.assert_called_once()
        self.assertEqual(core.ModelScopeClient.call_count, 2)
        self.assertTrue(any('自动续登' in m for m in emitted))

        # When refresh fails or retry still raises LoginRequired, wait_modelscope fails with Attention (no loop).
        bad_client_1 = Mock()
        bad_client_1.notebooks.side_effect = LoginRequired('expired 1')
        bad_client_2 = Mock()
        bad_client_2.notebooks.side_effect = LoginRequired('expired 2')
        core2 = Mock()
        core2.UserError = UserError
        core2.LoginRequired = LoginRequired
        core2.ModelScopeClient.side_effect = [bad_client_1, bad_client_2]
        with patch('providers.load_image_core', return_value=core2), \
             patch('compute.modelscope.refresh_modelscope_session_from_token', return_value=True) as ref_mock2:
            with self.assertRaises(Attention):
                self.release.wait_modelscope(cfg, lambda _: None, threading.Event())
        ref_mock2.assert_called_once()

    def test_release_py_has_no_hardcoded_safe_context_guard_default(self):
        src = (ROOT / 'release.py').read_text(encoding='utf8')
        self.assertNotIn("'context_guard_mode': 'safe'", src)
        self.assertNotIn('"context_guard_mode": "safe"', src)


class C13ModelArtifactsStorageAndSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_aria2c_uses_0600_input_file_for_auth_token_and_cleans_up(self):
        fake_hf_tok = 'hf_' + 'wave2_secret_token_' + '998877'
        partial = self.root / 'model.gguf.part'
        captured = {}

        class FakeProc:
            def poll(self):
                return 0

            def wait(self, timeout=None):
                return 0

            def kill(self):
                pass

        def fake_popen(cmd, **kwargs):
            captured['cmd'] = list(cmd)
            if '--input-file' in cmd:
                idx = cmd.index('--input-file')
                in_path = Path(cmd[idx + 1])
                captured['input_path'] = in_path
                captured['input_exists_during_run'] = in_path.is_file()
                captured['input_text'] = in_path.read_text(encoding='utf8')
                if os.name != 'nt':
                    captured['input_mode'] = stat.S_IMODE(in_path.stat().st_mode)
            partial.write_bytes(b'0123456789')
            return FakeProc()

        with patch.object(model_artifacts.shutil, 'which', return_value='/usr/bin/aria2c'), \
             patch.object(model_artifacts.subprocess, 'Popen', side_effect=fake_popen):
            ok = model_artifacts._download_with_aria2c(
                ['https://huggingface.co/org/repo/resolve/main/model.gguf'],
                partial,
                10,
                lambda *a, **k: None,
                artifact={'_hf_token': fake_hf_tok},
            )
        self.assertTrue(ok)
        self.assertNotIn('--header', ' '.join(captured['cmd']))
        self.assertNotIn(fake_hf_tok, ' '.join(captured['cmd']))
        self.assertIn('--input-file', captured['cmd'])
        self.assertTrue(captured['input_exists_during_run'])
        self.assertIn(f'header=Authorization: Bearer {fake_hf_tok}', captured['input_text'])
        self.assertIn(f'out={partial.name}', captured['input_text'])
        if os.name != 'nt':
            self.assertEqual(captured['input_mode'], 0o600)
        # Temp input file must be deleted in finally
        self.assertFalse(captured['input_path'].exists())

        # Third-party mirror must never receive token or --input-file
        captured.clear()
        partial.unlink(missing_ok=True)
        with patch.object(model_artifacts.shutil, 'which', return_value='/usr/bin/aria2c'), \
             patch.object(model_artifacts.subprocess, 'Popen', side_effect=fake_popen):
            model_artifacts._download_with_aria2c(
                ['https://hf-mirror.com/org/repo/resolve/main/model.gguf'],
                partial,
                10,
                lambda *a, **k: None,
                artifact={'_hf_token': fake_hf_tok},
            )
        self.assertNotIn('--input-file', captured['cmd'])
        self.assertNotIn(fake_hf_tok, ' '.join(captured['cmd']))

    def test_aria2c_and_hf_hub_never_swallow_stopped_cancellation(self):
        partial = self.root / 'cancel.gguf.part'
        killed = {'n': 0}

        class HangingProc:
            def poll(self):
                return None

            def kill(self):
                killed['n'] += 1

            def wait(self, timeout=None):
                return -9

        def cancel_report(stage, **kw):
            raise Stopped('user cancelled')

        popen_calls = []

        def fake_popen(cmd, **kw):
            popen_calls.append(cmd)
            return HangingProc()

        with patch.object(model_artifacts.shutil, 'which', return_value='/usr/bin/aria2c'), \
             patch.object(model_artifacts.subprocess, 'Popen', side_effect=fake_popen):
            with self.assertRaises(Stopped):
                model_artifacts._download_with_aria2c(
                    ['https://huggingface.co/a/b/resolve/main/m.gguf', 'https://hf-mirror.com/a/b/resolve/main/m.gguf'],
                    partial,
                    1024,
                    cancel_report,
                )
        self.assertEqual(len(popen_calls), 1)
        self.assertEqual(killed['n'], 1)

        # Also verify _download_with_hf_hub re-raises Stopped and cleans stage dir
        fake_hf = MagicMock()
        fake_hf.hf_hub_download.side_effect = Stopped('cancelled in hf_hub')
        artifact = {'repository': 'org/repo', 'revision': 'a' * 40, 'filename': 'm.gguf', 'bytes': 1024, 'sha256': '0' * 64}
        with patch.dict('sys.modules', {'huggingface_hub': fake_hf}):
            with self.assertRaises(Stopped):
                model_artifacts._download_with_hf_hub(artifact, partial, 1024, lambda *a, **k: None)
        self.assertEqual(list(self.root.glob('.hf-stage-*')), [])

    def test_aria2c_failure_discards_sparse_part_and_aria2_ctrl_before_range_fallback(self):
        payload = b'VALID-GGUF-PAYLOAD-DATA'
        digest = hashlib.sha256(payload).hexdigest()
        dest = self.root / 'sparse.gguf'
        partial = dest.with_suffix('.gguf.part')
        ctrl = partial.parent / (partial.name + '.aria2')
        artifact = {
            'repository': 'owner/repo',
            'revision': 'a' * 40,
            'filename': dest.name,
            'bytes': len(payload),
            'sha256': digest,
        }

        class FailingAria2Proc:
            def poll(self):
                return 1

            def wait(self, timeout=None):
                # Leave behind sparse .part + .aria2 control file
                partial.write_bytes(b'\x00' * 12)
                ctrl.write_bytes(b'aria2-ctrl')
                return 1

        seen_ranges = []

        def fake_get(url, headers=None, **kw):
            seen_ranges.append((headers or {}).get('Range'))
            return _make_streaming_resp(payload, status_code=200)

        sess = requests.Session()
        self.addCleanup(sess.close)
        with patch.object(model_artifacts, 'PARALLEL_MIN_BYTES', 1), \
             patch.object(model_artifacts.shutil, 'which', return_value='/usr/bin/aria2c'), \
             patch.object(model_artifacts.subprocess, 'Popen', return_value=FailingAria2Proc()), \
             patch.object(model_artifacts, '_download_with_hf_hub', return_value=False), \
             patch.object(model_artifacts, '_probe_and_rank_sources', return_value=[]), \
             patch.object(sess, 'get', side_effect=fake_get):
            out = model_artifacts.ensure_artifact(sess, artifact, dest, parallel=True)
        self.assertEqual(out, dest)
        self.assertEqual(dest.read_bytes(), payload)
        self.assertFalse(ctrl.exists())
        # Must restart from bytes=0-, NOT bytes=12-!
        self.assertEqual(seen_ranges, ['bytes=0-'])

    def test_bad_partial_deleted_on_low_disk_or_oversized_file_no_bad_files_left(self):
        payload = b'0123456789'
        artifact = {
            'repository': 'owner/big',
            'revision': 'b' * 40,
            'filename': 'big.gguf',
            'bytes': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest(),
        }
        dest = self.root / 'big.gguf'
        client = Mock()
        client.get.side_effect = lambda *a, **kw: _make_streaming_resp(b'x' * len(payload), status_code=200)
        events = []

        # Case 1: low disk headroom (< 4 GiB free)
        with patch.object(model_artifacts.shutil, 'disk_usage', return_value=Mock(free=512 * 1024**2)), \
             patch.object(model_artifacts.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'deleted to protect disk space'):
                model_artifacts.ensure_artifact(
                    client, artifact, dest, lambda st, **kw: events.append((st, kw)), parallel=False
                )
        self.assertEqual(list(self.root.glob('*.bad-*')), [])
        self.assertFalse(dest.with_suffix('.gguf.part').exists())
        self.assertTrue(any(st == 'invalid_model_partial' and kw.get('deleted') is True for st, kw in events))

        # Case 2: file exceeds MAX_QUARANTINE_BYTES (> 2 GiB threshold)
        events.clear()
        with patch.object(model_artifacts, 'MAX_QUARANTINE_BYTES', 5), \
             patch.object(model_artifacts.shutil, 'disk_usage', return_value=Mock(free=500 * 1024**3)), \
             patch.object(model_artifacts.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'deleted to protect disk space'):
                model_artifacts.ensure_artifact(
                    client, artifact, dest, lambda st, **kw: events.append((st, kw)), parallel=False
                )
        self.assertEqual(list(self.root.glob('*.bad-*')), [])
        self.assertTrue(any(st == 'invalid_model_partial' and kw.get('deleted') is True for st, kw in events))

    def test_publish_to_cache_cross_device_atomic_copy_and_disk_preflight(self):
        payload = b'COLAB-DRIVE-MODEL-BYTES'
        digest = hashlib.sha256(payload).hexdigest()
        src_dir = self.root / 'local_weights'
        drive_dir = self.root / 'drive_cas'
        src_dir.mkdir()
        drive_dir.mkdir()
        src = src_dir / 'm.gguf'
        src.write_bytes(payload)

        real_stat = os.stat
        src_key = os.path.normcase(os.path.abspath(str(src)))

        def fake_stat(p, *a, **kw):
            st = real_stat(p, *a, **kw)
            cur_key = os.path.normcase(os.path.abspath(os.fspath(p)))
            fake_dev = 101 if cur_key == src_key else 202
            return os.stat_result((
                st.st_mode, st.st_ino, fake_dev, st.st_nlink,
                st.st_uid, st.st_gid, st.st_size,
                st.st_atime, st.st_mtime, st.st_ctime,
            ))

        events = []
        # 1) Sufficient free space -> atomic .tmp -> os.replace populates Drive CAS
        with patch.object(model_artifacts.os, 'stat', side_effect=fake_stat), \
             patch.object(model_artifacts.shutil, 'disk_usage', return_value=Mock(free=50 * 1024**3)):
            ok = model_artifacts._publish_to_cache(
                drive_dir, src, len(payload), digest, report=lambda st, **kw: events.append((st, kw))
            )
        self.assertTrue(ok)
        cached_blob = drive_dir / f'{digest}.gguf'
        self.assertTrue(cached_blob.is_file())
        self.assertEqual(cached_blob.read_bytes(), payload)
        self.assertEqual(list(drive_dir.glob('*.tmp')), [])
        self.assertTrue(any(st == 'caching_model' for st, _ in events))

        # 2) Insufficient free space -> cleanly skips copy without creating blob or temp files
        drive_dir_low = self.root / 'drive_cas_low'
        drive_dir_low.mkdir()
        with patch.object(model_artifacts.os, 'stat', side_effect=fake_stat), \
             patch.object(model_artifacts.shutil, 'disk_usage', return_value=Mock(free=1024)):
            ok_low = model_artifacts._publish_to_cache(drive_dir_low, src, len(payload), digest)
        self.assertFalse(ok_low)
        self.assertFalse((drive_dir_low / f'{digest}.gguf').exists())
        self.assertEqual(list(drive_dir_low.glob('*.tmp')), [])


class C17SupplyChainTrustRemoteCodeAndTarTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_no_floating_releases_latest_for_cloudflared(self):
        for rel in ('compute/ephemeral_tunnel.py', 'colab_llama_worker.py', 'recipes/kaggle/llama_service.py'):
            src = (ROOT / rel).read_text(encoding='utf8')
            self.assertNotIn('releases/latest', src, f'{rel} still references floating releases/latest')

    def test_ephemeral_tunnel_cloudflared_sha256_verification_and_env_override(self):
        good_bytes = b'fake-cloudflared-binary-payload'
        good_sha = hashlib.sha256(good_bytes).hexdigest()
        bad_bytes = b'tampered-cloudflared-binary'

        # 1) Custom version without SHA256 -> fail closed (returns None, no network)
        with patch.dict(os.environ, {'AETHERHUB_CLOUDFLARED_VERSION': '2099.1.0'}, clear=False):
            os.environ.pop('AETHERHUB_CLOUDFLARED_SHA256', None)
            self.assertIsNone(ephemeral_tunnel.resolve_cloudflared_release('linux', 'x86_64'))

        # 2) Tampered binary -> rejected, .part deleted, target not created
        fake_sess = MagicMock()
        fake_sess.get.return_value = _make_streaming_resp(bad_bytes)
        with patch.dict(os.environ, {'AETHERHUB_CLOUDFLARED_VERSION': '2026.99.0', 'AETHERHUB_CLOUDFLARED_SHA256': good_sha}), \
             patch.object(ephemeral_tunnel, 'resolve_cloudflared_release', return_value=('2026.99.0', 'cloudflared-linux-amd64', 'https://example.invalid/cf', good_sha)), \
             patch.object(ephemeral_tunnel, 'gateway_session', return_value=fake_sess):
            res = ephemeral_tunnel.download_cloudflared(self.root)
        self.assertIsNone(res)
        self.assertFalse((self.root / 'bin' / 'cloudflared').exists())
        self.assertFalse((self.root / 'bin' / 'cloudflared.part').exists())

        # 3) Valid SHA256 -> written cleanly
        fake_sess.get.return_value = _make_streaming_resp(good_bytes)
        with patch.object(ephemeral_tunnel, 'resolve_cloudflared_release', return_value=('2026.99.0', 'cloudflared-linux-amd64', 'https://example.invalid/cf', good_sha)), \
             patch.object(ephemeral_tunnel, 'gateway_session', return_value=fake_sess):
            res = ephemeral_tunnel.download_cloudflared(self.root)
        self.assertIsNotNone(res)
        self.assertTrue(res.is_file())
        self.assertEqual(res.read_bytes(), good_bytes)

    def test_colab_and_kaggle_cloudflared_sha256_pinning_and_rejection(self):
        good_bytes = b'verified-cloudflared-linux-amd64'
        good_sha = hashlib.sha256(good_bytes).hexdigest()
        bad_bytes = b'evil-binary'

        # Colab worker
        colab_root = self.root / 'colab_root'
        colab_root.mkdir()
        colab_target = self.root / 'colab-cf'
        client = Mock()
        client.get.return_value = _make_streaming_resp(bad_bytes)
        with patch.object(colab_llama_worker, 'ROOT', colab_root), \
             patch.object(colab_llama_worker.shutil, 'which', return_value=None), \
             patch.dict(os.environ, {'AETHERHUB_CLOUDFLARED_VERSION': '2026.99.0', 'AETHERHUB_CLOUDFLARED_SHA256': good_sha}):
            with self.assertRaisesRegex(RuntimeError, 'SHA256 mismatch'):
                colab_llama_worker.ensure_cloudflared(client, cache_path=colab_target)
        self.assertFalse(colab_target.exists())
        self.assertFalse(colab_target.with_suffix('.part').exists())

        # Custom version without SHA256 fails closed
        with patch.object(colab_llama_worker, 'ROOT', colab_root), \
             patch.object(colab_llama_worker.shutil, 'which', return_value=None), \
             patch.dict(os.environ, {'AETHERHUB_CLOUDFLARED_VERSION': '2099.1.0'}, clear=False):
            os.environ.pop('AETHERHUB_CLOUDFLARED_SHA256', None)
            with self.assertRaisesRegex(RuntimeError, 'AETHERHUB_CLOUDFLARED_SHA256'):
                colab_llama_worker.ensure_cloudflared(client, cache_path=colab_target)

        # Matching SHA256 succeeds
        client.get.return_value = _make_streaming_resp(good_bytes)
        with patch.object(colab_llama_worker, 'ROOT', colab_root), \
             patch.object(colab_llama_worker.shutil, 'which', return_value=None), \
             patch.dict(os.environ, {'AETHERHUB_CLOUDFLARED_VERSION': '2026.99.0', 'AETHERHUB_CLOUDFLARED_SHA256': good_sha}):
            out = colab_llama_worker.ensure_cloudflared(client, cache_path=colab_target)
        self.assertEqual(out, colab_target)
        self.assertEqual(colab_target.read_bytes(), good_bytes)

        # Kaggle llama_service.py (load dynamically via importlib)
        spec = importlib.util.spec_from_file_location('kaggle_llama_service_mod', ROOT / 'recipes/kaggle/llama_service.py')
        kaggle_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kaggle_mod)

        kaggle_target = self.root / 'kaggle-cf'
        kclient = Mock()
        kclient.get.return_value = _make_streaming_resp(bad_bytes)
        with patch.object(kaggle_mod.shutil, 'which', return_value=None), \
             patch.dict(os.environ, {'AETHERHUB_CLOUDFLARED_VERSION': '2026.99.0', 'AETHERHUB_CLOUDFLARED_SHA256': good_sha}):
            with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
                kaggle_mod.ensure_cloudflared(kclient, target_path=kaggle_target)
        # Must fail fast on hash mismatch (1 request, no blind retry loop) and clean up partial
        self.assertEqual(kclient.get.call_count, 1)
        self.assertFalse(kaggle_target.exists())
        self.assertFalse(kaggle_target.with_suffix('.part').exists())

        kclient.get.return_value = _make_streaming_resp(good_bytes)
        with patch.object(kaggle_mod.shutil, 'which', return_value=None), \
             patch.dict(os.environ, {'AETHERHUB_CLOUDFLARED_VERSION': '2026.99.0', 'AETHERHUB_CLOUDFLARED_SHA256': good_sha}):
            kout = kaggle_mod.ensure_cloudflared(kclient, target_path=kaggle_target)
        self.assertEqual(kout, kaggle_target)
        self.assertEqual(kaggle_target.read_bytes(), good_bytes)

    def test_strata_official_first_sha256_fail_closed_and_remote_worker_verification(self):
        bin_urls, src_urls = strata_engine.strata_artifact_urls('v0.2.29', 'cuda')
        self.assertTrue(bin_urls[0].startswith('https://github.com/Niko1221/Strata/releases/download/v0.2.29/'))
        self.assertTrue(src_urls[0].startswith('https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/v0.2.29'))

        # Unpinned release fails closed before any network request
        with self.assertRaisesRegex(RuntimeError, 'AETHERHUB_STRATA'):
            strata_engine.stage_strata_tarballs_locally(self.root / 'strata-cache', 'v9.9.9', 'cuda')

        # Tampered download is rejected and cleaned up
        good_bin = b'strata-bin-tarball' * 100
        good_src = b'strata-src-tarball' * 100
        bin_sha = hashlib.sha256(good_bin).hexdigest()
        src_sha = hashlib.sha256(good_src).hexdigest()

        with patch('requests.Session.get', return_value=_make_streaming_resp(b'tampered-tarball')):
            with self.assertRaisesRegex(RuntimeError, 'SHA256 mismatch'):
                strata_engine.stage_strata_tarballs_locally(
                    self.root / 'strata-bad',
                    'v0.2.29',
                    'cuda',
                    expected_bin_sha256=bin_sha,
                    expected_src_sha256=src_sha,
                )
        self.assertEqual(list((self.root / 'strata-bad').glob('*.tar.gz')), [])
        self.assertEqual(list((self.root / 'strata-bad').glob('*.part')), [])

        # Env override with matching hashes succeeds cleanly
        def fake_get(url, **kw):
            if 'refs/tags' in url or 'strata-src' in url:
                return _make_streaming_resp(good_src)
            return _make_streaming_resp(good_bin)

        with patch.dict(os.environ, {'AETHERHUB_STRATA_ROCM_SHA256': bin_sha, 'AETHERHUB_STRATA_SRC_SHA256': src_sha}), \
             patch('requests.Session.get', side_effect=fake_get):
            bpath, spath = strata_engine.stage_strata_tarballs_locally(self.root / 'strata-ok', 'v0.2.29', 'rocm')
        self.assertEqual(bpath.read_bytes(), good_bin)
        self.assertEqual(spath.read_bytes(), good_src)

        # Remote Strata worker script compiles & enforces SHA256 in _download_urls
        worker_src = strata_engine.build_strata_worker_source(release='v0.2.29', backend='cuda', arch='qwen4exp_q4_lite')
        ast.parse(worker_src)
        ns = {'__file__': str(self.root / 'worker.py')}
        with patch.dict('sys.modules', {'fcntl': MagicMock()}):
            exec(compile(worker_src, 'strata-worker.py', 'exec'), ns)
        # Pinned v0.2.29 CUDA and src SHA256 resolve cleanly; unknown release fails closed
        self.assertEqual(
            ns['_resolve_expected_sha256']('v0.2.29', strata_engine.DEFAULT_STRATA_CUDA_ASSET, ('AETHERHUB_STRATA_CUDA_SHA256',)),
            strata_engine.STRATA_RELEASE_SHA256[('v0.2.29', strata_engine.DEFAULT_STRATA_CUDA_ASSET)],
        )
        with self.assertRaisesRegex(RuntimeError, 'Missing pinned SHA256'):
            ns['_resolve_expected_sha256']('v9.9.9', strata_engine.DEFAULT_STRATA_CUDA_ASSET, ('AETHERHUB_STRATA_CUDA_SHA256',))

        remote_client = Mock()
        remote_client.get.side_effect = lambda *a, **kw: _make_streaming_resp(b'tampered-remote-bytes')
        with self.assertRaisesRegex(RuntimeError, 'SHA256 mismatch'):
            ns['_download_urls'](
                remote_client,
                ['https://github.com/Niko1221/Strata/releases/download/v0.2.29/a.tar.gz'],
                self.root / 'remote-bin.tar.gz',
                lambda *a, **k: None,
                expected_sha256=bin_sha,
            )
        self.assertFalse((self.root / 'remote-bin.tar.gz').exists())

        remote_client_ok = Mock()
        remote_client_ok.get.side_effect = lambda *a, **kw: _make_streaming_resp(good_bin)
        out_remote = ns['_download_urls'](
            remote_client_ok,
            ['https://github.com/Niko1221/Strata/releases/download/v0.2.29/a.tar.gz'],
            self.root / 'remote-bin-ok.tar.gz',
            lambda *a, **k: None,
            expected_sha256=bin_sha,
        )
        self.assertEqual(out_remote.read_bytes(), good_bin)

    def test_trust_remote_code_defaults_false_across_vllm_audio_and_radeon_apps(self):
        # 1) vLLM CLI args & worker template
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('AETHERHUB_TRUST_REMOTE_CODE', None)
            default_args = vllm_engine.build_vllm_cli_args(
                python_exe='python', repository='Org/Model', revision=None,
                alias='m', port=18500, api_key='sk', context=8192,
            )
            self.assertNotIn('--trust-remote-code', default_args)

            explicit_args = vllm_engine.build_vllm_cli_args(
                python_exe='python', repository='Org/Model', revision=None,
                alias='m', port=18500, api_key='sk', context=8192,
                trust_remote_code=True,
            )
            self.assertIn('--trust-remote-code', explicit_args)

        with patch.dict(os.environ, {'AETHERHUB_TRUST_REMOTE_CODE': '1'}):
            env_args = vllm_engine.build_vllm_cli_args(
                python_exe='python', repository='Org/Model', revision=None,
                alias='m', port=18500, api_key='sk', context=8192,
            )
            self.assertIn('--trust-remote-code', env_args)
            # Explicit False overrides env
            forced_false = vllm_engine.build_vllm_cli_args(
                python_exe='python', repository='Org/Model', revision=None,
                alias='m', port=18500, api_key='sk', context=8192,
                trust_remote_code=False,
            )
            self.assertNotIn('--trust-remote-code', forced_false)

        vllm_src = vllm_engine.build_vllm_worker_source()
        ast.parse(vllm_src)
        self.assertIn("if _resolve_trust_remote_code(cfg, artifact):", vllm_src)

        # 2) Audio engine & worker template
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('AETHERHUB_TRUST_REMOTE_CODE', None)
            self.assertFalse(audio_engine.resolve_trust_remote_code())
            self.assertTrue(audio_engine.resolve_trust_remote_code(True))
        with patch.dict(os.environ, {'AETHERHUB_TRUST_REMOTE_CODE': '1'}):
            self.assertTrue(audio_engine.resolve_trust_remote_code())
            self.assertFalse(audio_engine.resolve_trust_remote_code(False))

        audio_src = audio_engine.build_audio_worker_source()
        ast.parse(audio_src)
        self.assertNotIn('trust_remote_code=True', audio_src)
        self.assertIn('trust_remote_code=trust_remote_code', audio_src)

        # 3) Radeon Diffusers runner template
        spec = radeon_apps.webapp_spec('hf-image:org/demo-img')
        runner_default = radeon_apps._diffusers_image_runner_code(spec, '/var/tmp/w')
        ast.parse(runner_default)
        self.assertNotIn('trust_remote_code=True', runner_default)
        self.assertIn('TRUST_REMOTE_CODE_CFG = None', runner_default)
        self.assertIn('trust_remote_code=trust_remote_code', runner_default)

        runner_opt_in = radeon_apps._diffusers_image_runner_code(spec, '/var/tmp/w', trust_remote_code=True)
        ast.parse(runner_opt_in)
        self.assertIn('TRUST_REMOTE_CODE_CFG = True', runner_opt_in)

    def _build_tar_gz(self, path: Path, entries: list[tuple[tarfile.TarInfo, bytes | None]]) -> Path:
        with tarfile.open(path, 'w:gz') as tar:
            for info, data in entries:
                if data is not None:
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
                else:
                    tar.addfile(info)
        return path

    def test_radeon_env_safe_tar_extract_blocks_all_escape_vectors_and_supports_legacy_python(self):
        # 1) Valid tar extracts cleanly
        good_tar = self._build_tar_gz(
            self.root / 'good.tar.gz',
            [
                (tarfile.TarInfo('app.py'), b'print("ok")\n'),
                (tarfile.TarInfo('sub/mod.py'), b'X = 1\n'),
            ],
        )
        out_dir = self.root / 'space'
        radeon_env.safe_extract_tar_gz(good_tar, out_dir)
        self.assertEqual((out_dir / 'app.py').read_text(encoding='utf8'), 'print("ok")\n')
        self.assertEqual((out_dir / 'sub/mod.py').read_text(encoding='utf8'), 'X = 1\n')

        # 2) Symlink member rejected
        sym_info = tarfile.TarInfo('evil_link')
        sym_info.type = tarfile.SYMTYPE
        sym_info.linkname = '/etc/passwd'
        sym_tar = self._build_tar_gz(self.root / 'sym.tar.gz', [(sym_info, None)])
        with self.assertRaisesRegex(RuntimeError, 'Unsafe tar link'):
            radeon_env.safe_extract_tar_gz(sym_tar, self.root / 'out_sym')

        # 3) Hardlink member rejected
        lnk_info = tarfile.TarInfo('evil_hard')
        lnk_info.type = tarfile.LNKTYPE
        lnk_info.linkname = '/etc/passwd'
        lnk_tar = self._build_tar_gz(self.root / 'lnk.tar.gz', [(lnk_info, None)])
        with self.assertRaisesRegex(RuntimeError, 'Unsafe tar link'):
            radeon_env.safe_extract_tar_gz(lnk_tar, self.root / 'out_lnk')

        # 4) Traversal ../escape.py rejected
        trav_tar = self._build_tar_gz(self.root / 'trav.tar.gz', [(tarfile.TarInfo('../escape.py'), b'boom')])
        with self.assertRaisesRegex(RuntimeError, 'Unsafe tar path'):
            radeon_env.safe_extract_tar_gz(trav_tar, self.root / 'out_trav')

        # 5) Prefix-collision ../space-evil/pwn.py rejected (would bypass naive str.startswith!)
        prefix_tar = self._build_tar_gz(self.root / 'prefix.tar.gz', [(tarfile.TarInfo('../space-evil/pwn.py'), b'boom')])
        with self.assertRaisesRegex(RuntimeError, 'Unsafe tar path'):
            radeon_env.safe_extract_tar_gz(prefix_tar, self.root / 'space')
        self.assertFalse((self.root / 'space-evil' / 'pwn.py').exists())

        # 6) Absolute path /etc/evil.py rejected even on Windows
        abs_tar = self._build_tar_gz(self.root / 'abs.tar.gz', [(tarfile.TarInfo('/etc/evil.py'), b'boom')])
        with self.assertRaisesRegex(RuntimeError, 'Unsafe absolute tar path'):
            radeon_env.safe_extract_tar_gz(abs_tar, self.root / 'out_abs')

        # 7) Python < 3.12 TypeError fallback when filter='data' is unsupported still extracts safely
        orig_extractall = tarfile.TarFile.extractall
        seen_filter_arg = {'called': False}

        def legacy_extractall(self_tar, path='.', members=None, *, numeric_owner=False, **kw):
            if 'filter' in kw:
                seen_filter_arg['called'] = True
                raise TypeError("extractall() got an unexpected keyword argument 'filter'")
            return orig_extractall(self_tar, path=path, members=members, numeric_owner=numeric_owner)

        legacy_dir = self.root / 'legacy_out'
        with patch.object(tarfile.TarFile, 'extractall', legacy_extractall):
            radeon_env.safe_extract_tar_gz(good_tar, legacy_dir)
        self.assertTrue(seen_filter_arg['called'])
        self.assertEqual((legacy_dir / 'app.py').read_text(encoding='utf8'), 'print("ok")\n')

        # 8) Verify remote extract_code emitted by stage_space_repo uses filter='data' and is_relative_to
        captured_code = []
        gateway = MagicMock()
        gateway.remote = str(self.root)

        def fake_run(code, timeout=60):
            captured_code.append(code)
            if len(captured_code) == 1:
                return {'staged': False, 'errors': ['git failed']}
            return {'staged': True, 'method': 'local_tar_upload'}

        gateway.run.side_effect = fake_run

        class FakeHttp:
            def get(self, url, **kw):
                resp = Mock(status_code=200)
                if '/api/spaces/' in url:
                    resp.json.return_value = {'siblings': [{'rfilename': 'app.py', 'size': 12}]}
                    resp.content = b''
                else:
                    resp.content = b'print(1)\n'
                return resp

            def close(self):
                pass

        radeon_env.stage_space_repo(gateway, 'org/demo', 'space_remote', lambda _: None, http_client=FakeHttp())
        self.assertEqual(len(captured_code), 2)
        remote_extract = captured_code[1]
        self.assertIn("filter='data'", remote_extract)
        self.assertIn('is_relative_to', remote_extract)
        self.assertIn('issym()', remote_extract)
        self.assertIn('islnk()', remote_extract)
        ast.parse(remote_extract)


if __name__ == '__main__':
    unittest.main()
