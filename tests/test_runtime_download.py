import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import requests

import modelscope_adapter
import runtime_download as dl


class RuntimeTransferTests(unittest.TestCase):
    def setUp(self):
        self.data = bytes(range(256))*1100
        self.calls = []
        data, calls = self.data, self.calls
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *unused):
                pass

            def do_GET(self):
                start, end = re.fullmatch(r'bytes=(\d+)-(\d*)', self.headers['Range']).groups()
                start, end = int(start), int(end) if end else len(data)-1
                calls.append((self.path, start, end))
                body = data[start:end+1]
                if self.path == '/full':
                    self.send_response(200)
                    body = data
                else:
                    self.send_response(206)
                    first = start+1 if self.path == '/wrong' else start
                    self.send_header('Content-Range', f'bytes {first}-{end}/{len(data)}')
                    if self.path == '/corrupt':
                        body = bytes(len(body))
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f'http://127.0.0.1:{self.server.server_port}'
        self.folder = tempfile.TemporaryDirectory()
        self.archive = Path(self.folder.name)/'runtime.tar.zst'
        self.partial = self.archive.with_suffix('.zst.part')
        self.partial.write_bytes(data[:10001])
        self.digest = hashlib.sha256(data).hexdigest()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.folder.cleanup()

    def test_probe_requires_correct_range_and_total(self):
        routes = [(name, self.base+'/'+name) for name in ('full','wrong','range')]
        self.assertEqual(dl.ranked_ranges(routes, 10001, len(self.data)), [routes[-1]])

    def test_parallel_resume_keeps_prefix_and_checks_whole_digest(self):
        routes = [('first',self.base+'/wrong'), ('second',self.base+'/range')]
        with patch.object(dl, 'ranked_ranges', return_value=routes), patch.object(dl, 'BLOCK', 32000):
            dl.obtain_runtime(self.archive, self.base+'/range', len(self.data), self.digest, Mock())
        self.assertEqual(self.archive.read_bytes(), self.data)
        self.assertFalse(self.partial.exists())
        self.assertEqual(min(start for _, start, _ in self.calls), 10001)
        self.assertGreater(len({start for _, start, _ in self.calls}), 6)

    def test_ignoring_range_preserves_prefix_then_appends_once(self):
        with requests.Session() as client:
            dl.stream_remaining(client, self.base+'/full', 'test', self.partial, len(self.data), Mock())
        self.assertEqual(self.partial.read_bytes(), self.data)

    def test_another_model_reuses_verified_runtime(self):
        cache = self.archive.parent/'shared'/self.digest/'runtime.tar.zst'
        self.archive.write_bytes(self.data)
        with patch.object(dl, 'ranked_ranges') as probes:
            dl.obtain_runtime(self.archive, '', len(self.data), self.digest, Mock(), cache)
            used = dl.obtain_runtime(self.archive.parent/'other'/'runtime.tar.zst', '', len(self.data), self.digest, Mock(), cache)
        self.assertEqual(used, cache)
        probes.assert_not_called()

    def test_corrupt_mirror_never_produces_installable_archive(self):
        routes = [('test',self.base+'/corrupt')]
        with patch.object(dl,'ranked_ranges',return_value=routes), self.assertRaisesRegex(RuntimeError,'SHA256'):
            dl.obtain_runtime(self.archive,self.base+'/range',len(self.data),self.digest,Mock())
        self.assertFalse(self.archive.exists())
        self.assertFalse(self.partial.exists())
        self.assertEqual(len(list(self.archive.parent.glob('*.bad-*'))),1)


class WaitProgressTests(unittest.TestCase):
    def test_advancing_download_extends_idle_deadline_but_stall_times_out(self):
        clock = [0]
        cancel = threading.Event()
        def advance(_):
            clock[0] += 5
            return False
        gateway = Mock()
        def sample(*args):
            return ({'stage':'downloading_runtime','written_bytes':clock[0], 'total_bytes':100}
                    if clock[0] < 45 else {'stage':'ready'})
        gateway.read.side_effect = sample
        with patch.object(cancel,'wait',side_effect=advance), patch.object(modelscope_adapter.time,'monotonic',side_effect=lambda:clock[0]):
            self.assertEqual(modelscope_adapter.wait_state(gateway,'status.json',Mock(),cancel,{'ready'},12)['stage'],'ready')
            gateway.read.side_effect = None
            gateway.read.return_value = {'stage':'downloading_runtime','written_bytes':10,'total_bytes':100}
            with self.assertRaises(modelscope_adapter.Attention):
                modelscope_adapter.wait_state(gateway,'status.json',Mock(),cancel,{'ready'},12)
