"""End-to-end tests for upgraded model_artifacts: racing, windowed Range, CAS cache, disk preflight, GC."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import model_artifacts


class _RangeServer:
    def __init__(self, payload: bytes, *, delay=0.0, fail_once_offset=None, rate_limit_once=False, broken=False):
        self.payload = payload
        self.delay = delay
        self.fail_once_offset = fail_once_offset
        self.rate_limit_once = rate_limit_once
        self.broken = broken
        self.requests = 0
        self._lock = threading.Lock()
        self._failed_once = False
        self._rl_once = False
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                with parent._lock:
                    parent.requests += 1
                if parent.broken:
                    self.send_response(503)
                    self.end_headers()
                    return
                if parent.delay:
                    threading.Event().wait(parent.delay)
                rng = self.headers.get('Range', '')
                start, end = 0, len(parent.payload) - 1
                if rng.startswith('bytes='):
                    spec = rng[6:]
                    s_str, _, e_str = spec.partition('-')
                    start = int(s_str) if s_str else 0
                    end = int(e_str) if e_str else len(parent.payload) - 1
                with parent._lock:
                    if parent.rate_limit_once and not parent._rl_once and start > 0:
                        parent._rl_once = True
                        self.send_response(429)
                        self.send_header('Retry-After', '1')
                        self.end_headers()
                        return
                    if parent.fail_once_offset is not None and not parent._failed_once and start >= parent.fail_once_offset:
                        parent._failed_once = True
                        self.send_response(500)
                        self.end_headers()
                        return
                chunk = parent.payload[start:end + 1]
                self.send_response(206)
                self.send_header('Content-Range', f'bytes {start}-{end}/{len(parent.payload)}')
                self.send_header('Content-Length', str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self):
        return f'http://127.0.0.1:{self.port}/model.gguf'

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class DownloadEngineTests(unittest.TestCase):
    def test_mirror_racing_windowed_range_and_cas_hardlink_reuse(self):
        payload = os.urandom(512 * 1024)  # 512 KiB
        digest = hashlib.sha256(payload).hexdigest()
        bad = _RangeServer(payload, broken=True)
        slow = _RangeServer(payload, delay=0.18)
        fast = _RangeServer(payload, delay=0.0, rate_limit_once=True, fail_once_offset=128 * 1024)
        self.addCleanup(bad.close)
        self.addCleanup(slow.close)
        self.addCleanup(fast.close)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dst1 = root / 'dep1' / 'weights' / 'model.gguf'
            dst2 = root / 'dep2' / 'weights' / 'model.gguf'
            cas = root / '.aetherhub-cas'
            artifact = {
                'repository': 'owner/repo',
                'revision': 'a' * 40,
                'filename': 'model.gguf',
                'bytes': len(payload),
                'sha256': digest,
            }
            events = []
            sess = requests.Session()
            sess.trust_env = False
            self.addCleanup(sess.close)

            with mock.patch.object(model_artifacts, 'PARALLEL_MIN_BYTES', 64 * 1024), \
                 mock.patch.object(model_artifacts, 'RANGE_BLOCK_BYTES', 64 * 1024), \
                 mock.patch.object(model_artifacts, 'PROBE_BYTES', 16 * 1024), \
                 mock.patch.object(model_artifacts, '_download_with_aria2c', return_value=False), \
                 mock.patch.object(model_artifacts, '_download_with_hf_hub', return_value=False), \
                 mock.patch.object(model_artifacts, '_artifact_urls', return_value=(bad.url, slow.url, fast.url)), \
                 mock.patch.object(model_artifacts.time, 'sleep'):
                out1 = model_artifacts.ensure_artifact(
                    sess, artifact, dst1, lambda st, **kw: events.append((st, kw)),
                    cache_dir=cas, parallel=True, check_disk=True,
                )
                self.assertEqual(out1, dst1)
                self.assertEqual(dst1.read_bytes(), payload)
                self.assertGreater(fast.requests, slow.requests)

                # Second deployment reuses CAS blob with zero network requests!
                fast_before = fast.requests
                slow_before = slow.requests
                out2 = model_artifacts.ensure_artifact(
                    sess, artifact, dst2, lambda st, **kw: events.append((st, kw)),
                    cache_dir=cas, parallel=True, check_disk=True,
                )
                self.assertEqual(out2, dst2)
                self.assertEqual(dst2.read_bytes(), payload)
                self.assertEqual(fast.requests, fast_before)
                self.assertEqual(slow.requests, slow_before)
                self.assertTrue(any(st == 'reused_cached_model' for st, _ in events))

    def test_disk_preflight_rejects_insufficient_space_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / 'big.gguf'
            artifact = {
                'repository': 'owner/big',
                'revision': 'b' * 40,
                'filename': 'big.gguf',
                'bytes': 20 * 1024**3,
                'sha256': '0' * 64,
            }
            client = mock.Mock()
            with mock.patch('model_artifacts.shutil.disk_usage', return_value=mock.Mock(free=5 * 1024**3)):
                with self.assertRaisesRegex(RuntimeError, 'Insufficient disk space'):
                    model_artifacts.ensure_artifact(client, artifact, dst, check_disk=True)
            client.get.assert_not_called()

    def test_cleanup_stale_partials_removes_only_expired_bad_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_bad = root / 'm.gguf.part.bad-old'
            new_bad = root / 'm.gguf.part.bad-new'
            normal = root / 'm.gguf.part'
            for p in (old_bad, new_bad, normal):
                p.write_bytes(b'data')
            stale_ts = time.time() - 48 * 3600
            os.utime(old_bad, (stale_ts, stale_ts))

            removed = model_artifacts.cleanup_stale_partials(root, max_age_seconds=24 * 3600)
            self.assertEqual(removed, 1)
            self.assertFalse(old_bad.exists())
            self.assertTrue(new_bad.exists())
            self.assertTrue(normal.exists())

    def test_oom_detection_and_bounded_fallback_plans(self):
        self.assertTrue(model_artifacts.is_oom_log('CUDA error: out of memory when allocating KV cache'))
        self.assertTrue(model_artifacts.is_oom_log('hipErrorOutOfMemory: failed to allocate buffer'))
        self.assertFalse(model_artifacts.is_oom_log('error: invalid magic number in GGUF file'))

        base = ['llama-server', '-c', '32768', '-ctk', 'q8_0', '-ctv', 'q8_0']
        plans = model_artifacts.build_oom_fallback_plans(base, 32768, supports_fit=True)
        self.assertEqual(len(plans), 3)
        # Tier 0 original
        self.assertEqual(plans[0][1], 32768)
        # Tier 1 KV q4_0 + --fit on
        self.assertIn('q4_0', plans[1][0])
        self.assertIn('--fit', plans[1][0])
        self.assertEqual(plans[1][1], 32768)
        # Tier 2 halved context (16384) + KV q4_0
        self.assertEqual(plans[2][1], 16384)
        self.assertIn('16384', plans[2][0])

    def test_warmup_openai_endpoint_is_non_blocking_on_failure(self):
        ok_client = mock.Mock()
        ok_resp = mock.Mock(ok=True, status_code=200)
        ok_resp.json.return_value = {
            'timings': {'prompt_ms': 42.3, 'predicted_per_second': 78.6, 'predicted_n': 8},
            'usage': {'completion_tokens': 8},
        }
        ok_client.post.return_value = ok_resp
        w = model_artifacts.warmup_openai_endpoint(ok_client, 'http://127.0.0.1:18080', 'sk-test', 'demo')
        self.assertTrue(w['ok'])
        self.assertEqual(w['ttft_ms'], 42.3)
        self.assertEqual(w['tok_per_s'], 78.6)

        bad_client = mock.Mock()
        bad_client.post.side_effect = requests.Timeout('slow model')
        w_fail = model_artifacts.warmup_openai_endpoint(bad_client, 'http://127.0.0.1:18080', 'sk-test', 'demo')
        self.assertFalse(w_fail['ok'])
        self.assertTrue(w_fail['skipped'])


if __name__ == '__main__':
    unittest.main()
