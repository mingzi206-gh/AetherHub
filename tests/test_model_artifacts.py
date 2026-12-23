"""Pinned artifact recovery and Ollama completion, using tiny files and Mock HTTP."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import requests

from model_artifacts import ensure_artifact, import_ollama


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.target = Path(self.directory.name) / 'chosen.gguf'
        self.partial = self.target.with_suffix('.gguf.part')
        self.payload = b'GGUF-valid'
        self.artifact = dict(repository='owner/chosen', revision='a' * 40,
                             filename=self.target.name, bytes=len(self.payload),
                             sha256=hashlib.sha256(self.payload).hexdigest())
        self.client = Mock()
        self.report = Mock()
        sleep = patch('model_artifacts.time.sleep')
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def response(self, payload=None, status=200, content_range=None, chunks=None):
        response = Mock(status_code=status, headers={})
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        if content_range is not None:
            response.headers['Content-Range'] = content_range
        response.iter_content.return_value = iter(chunks if chunks is not None else [
            self.payload if payload is None else payload])
        return response

    def download(self):
        return ensure_artifact(self.client, self.artifact, self.target, self.report)

    def quarantined(self):
        return sorted(self.target.parent.glob(self.partial.name + '.bad-*'))

    def test_complete_valid_partial_is_promoted_without_network(self):
        self.partial.write_bytes(self.payload)
        self.assertEqual(self.download(), self.target)
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.client.get.assert_not_called()

    def test_complete_bad_partial_is_reported_preserved_and_recovered(self):
        bad = b'x' * len(self.payload)
        self.partial.write_bytes(bad)
        self.client.get.return_value = self.response()
        self.assertEqual(self.download(), self.target)
        self.assertEqual(self.target.read_bytes(), self.payload)
        rejected, = self.quarantined()
        self.assertEqual(rejected.read_bytes(), bad)
        self.report.assert_any_call('invalid_model_partial', reason='sha256', path=str(rejected))
        self.assertEqual(self.client.get.call_args.kwargs['headers'], {'Range': 'bytes=0-'})
        self.assertEqual(self.client.get.call_count, 1)

    def test_bad_prefix_resumed_to_equal_size_is_retried_from_zero(self):
        self.partial.write_bytes(b'bad')
        self.client.get.side_effect = [
            self.response(self.payload[3:], 206, f'bytes 3-9/10'), self.response()]
        self.download()
        self.assertEqual(self.target.read_bytes(), self.payload)
        rejected, = self.quarantined()
        self.assertEqual(rejected.read_bytes(), b'bad' + self.payload[3:])
        self.assertEqual([c.kwargs['headers']['Range'] for c in self.client.get.call_args_list],
                         ['bytes=3-', 'bytes=0-'])

    def test_oversize_partial_is_quarantined_before_fresh_download(self):
        bad = self.payload + b'extra'
        self.partial.write_bytes(bad)
        self.client.get.return_value = self.response()
        self.download()
        rejected, = self.quarantined()
        self.assertEqual(rejected.read_bytes(), bad)
        self.report.assert_any_call('invalid_model_partial', reason='size', path=str(rejected))
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_ignored_range_replaces_partial_instead_of_appending(self):
        self.partial.write_bytes(b'bad')
        self.client.get.return_value = self.response()
        self.download()
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.quarantined(), [])
        self.assertEqual(self.client.get.call_args.kwargs['headers'], {'Range': 'bytes=3-'})

    def test_invalid_content_ranges_never_append_to_partial(self):
        ranges = ['', 'bytes 30-39/40', 'bytes 3-9/11', 'bytes 3-10/10',
                  'bytes 3-2/10', 'bytes 3-9/*', 'bytes 3-9/10 trailing']
        for header in ranges:
            with self.subTest(header=header):
                self.partial.write_bytes(b'GGU')
                self.client.reset_mock()
                self.client.get.side_effect = [
                    self.response(b'bad', 206, header),
                    self.response(self.payload[3:], 206, 'bytes 3-9/10')]
                self.download()
                self.assertEqual(self.target.read_bytes(), self.payload)
                self.assertEqual([c.kwargs['headers']['Range'] for c in self.client.get.call_args_list],
                                 ['bytes=3-', 'bytes=3-'])
                self.target.unlink()
        self.assertEqual(self.quarantined(), [])

    def test_repeated_bad_ranges_fail_within_four_requests_and_preserve_prefix(self):
        self.partial.write_bytes(b'GGU')
        self.client.get.side_effect = lambda *a, **kw: self.response(b'bad', 206, 'bytes 30-39/40')
        with self.assertRaisesRegex(RuntimeError, 'Content-Range'):
            self.download()
        self.assertEqual(self.client.get.call_count, 4)
        self.assertEqual(self.partial.read_bytes(), b'GGU')
        self.assertFalse(self.target.exists())

    def test_oversized_response_is_bounded_and_never_promoted(self):
        self.client.get.side_effect = lambda *a, **kw: self.response(self.payload + b'extra')
        with self.assertRaisesRegex(RuntimeError, 'exceeds the declared'):
            self.download()
        self.assertEqual(self.client.get.call_count, 4)
        self.assertEqual(self.partial.read_bytes(), b'')
        self.assertFalse(self.target.exists())

    def test_repeated_hash_failure_preserves_all_bad_downloads_and_final_path(self):
        self.client.get.side_effect = lambda *a, **kw: self.response(b'x' * len(self.payload))
        with self.assertRaisesRegex(RuntimeError, r'SHA256 mismatch; partial file preserved at .*\.bad-'):
            self.download()
        self.assertEqual(self.client.get.call_count, 4)
        self.assertEqual(len(self.quarantined()), 4)
        self.assertTrue(all(p.read_bytes() == b'x' * len(self.payload) for p in self.quarantined()))
        self.assertFalse(self.partial.exists())
        self.assertFalse(self.target.exists())

    def test_short_body_resumes_retained_bytes(self):
        self.client.get.side_effect = [self.response(self.payload[:3]),
                                       self.response(self.payload[3:], 206, 'bytes 3-9/10')]
        self.download()
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.client.get.call_args.kwargs['headers'], {'Range': 'bytes=3-'})

    def test_server_can_send_valid_short_ranges(self):
        self.client.get.side_effect = [self.response(self.payload[:3], 206, 'bytes 0-2/10'),
                                       self.response(self.payload[3:], 206, 'bytes 3-9/10')]
        self.download()
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.client.get.call_count, 2)

    def test_transport_failure_mid_stream_resumes_retained_bytes(self):
        def interrupted():
            yield self.payload[:3]
            raise requests.ConnectionError('simulated disconnect')
        self.client.get.side_effect = [self.response(chunks=interrupted()),
                                       self.response(self.payload[3:], 206, 'bytes 3-9/10')]
        self.download()
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.client.get.call_args.kwargs['headers'], {'Range': 'bytes=3-'})

    def test_complete_bytes_retained_after_disconnect_are_verified_before_range(self):
        def interrupted():
            yield self.payload
            raise requests.ConnectionError('disconnect after complete payload')
        self.client.get.return_value = self.response(chunks=interrupted())
        self.download()
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.client.get.call_count, 1)

    def test_bad_complete_bytes_retained_after_disconnect_are_quarantined(self):
        def interrupted():
            yield b'x' * len(self.payload)
            raise requests.ConnectionError('disconnect after bad payload')
        self.client.get.side_effect = [self.response(chunks=interrupted()), self.response()]
        self.download()
        rejected, = self.quarantined()
        self.assertEqual(rejected.read_bytes(), b'x' * len(self.payload))
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.client.get.call_args.kwargs['headers'], {'Range': 'bytes=0-'})

    def test_verification_and_quarantine_report_errors_escape_immediately(self):
        for stage in ['verifying_model', 'invalid_model_partial']:
            with self.subTest(stage=stage):
                self.partial.write_bytes(b'x' * len(self.payload))
                failure = requests.ConnectionError('callback error')
                def report(current, **kwargs):
                    if current == stage:
                        raise failure
                self.report.side_effect = report
                with self.assertRaises(requests.ConnectionError) as caught:
                    self.download()
                self.assertIs(caught.exception, failure)
                self.client.get.assert_not_called()
        rejected, = self.quarantined()
        self.assertEqual(rejected.read_bytes(), b'x' * len(self.payload))
        self.sleep.assert_not_called()

    def test_promotion_disk_error_escapes_without_retry(self):
        self.client.get.return_value = self.response()
        with patch.object(Path, 'replace', side_effect=PermissionError('promotion denied')):
            with self.assertRaises(PermissionError):
                self.download()
        self.assertEqual(self.client.get.call_count, 1)
        self.assertEqual(self.partial.read_bytes(), self.payload)
        self.assertFalse(self.target.exists())
        self.sleep.assert_not_called()

    def test_transport_failures_are_bounded(self):
        self.client.get.side_effect = requests.Timeout('simulated timeout')
        with self.assertRaisesRegex(RuntimeError, 'transport failed') as caught:
            self.download()
        self.assertIsInstance(caught.exception.__cause__, requests.Timeout)
        self.assertEqual(self.client.get.call_count, 4)

    def test_http_failure_can_recover(self):
        rejected = self.response()
        rejected.raise_for_status.side_effect = requests.HTTPError('simulated HTTP failure')
        self.client.get.side_effect = [rejected, self.response()]
        self.download()
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.client.get.call_count, 2)

    def test_disk_write_error_escapes_without_network_retry(self):
        self.client.get.return_value = self.response()
        failure = OSError('simulated full disk')
        with patch.object(Path, 'open', side_effect=failure):
            with self.assertRaises(OSError) as caught:
                self.download()
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.client.get.call_count, 1)
        self.sleep.assert_not_called()

    def test_report_errors_escape_even_when_they_look_like_network_errors(self):
        for error in [RuntimeError('callback failed'), requests.ConnectionError('callback failed')]:
            with self.subTest(error=type(error).__name__):
                self.client.reset_mock()
                self.client.get.side_effect = lambda *a, **kw: self.response()
                self.report.side_effect = error
                with self.assertRaises(type(error)) as caught:
                    self.download()
                self.assertIs(caught.exception, error)
                self.assertEqual(self.client.get.call_count, 1)
                self.assertFalse(self.target.exists())
                self.partial.unlink()
        self.sleep.assert_not_called()

    def test_quarantine_disk_failure_escapes_without_retry(self):
        self.partial.write_bytes(b'x' * len(self.payload))
        with patch.object(Path, 'rename', side_effect=PermissionError('simulated permission denied')):
            with self.assertRaises(PermissionError):
                self.download()
        self.client.get.assert_not_called()
        self.assertEqual(self.partial.read_bytes(), b'x' * len(self.payload))

    def test_existing_destination_is_preserved_good_or_bad(self):
        for payload in [self.payload, b'x' * len(self.payload), self.payload + b'extra']:
            with self.subTest(payload=payload):
                self.target.write_bytes(payload)
                self.partial.write_bytes(self.payload)
                if payload == self.payload:
                    self.assertEqual(self.download(), self.target)
                else:
                    with self.assertRaisesRegex(RuntimeError, 'preserved'):
                        self.download()
                self.assertEqual(self.target.read_bytes(), payload)
                self.assertEqual(self.partial.read_bytes(), self.payload)
                self.client.get.assert_not_called()

    def test_destination_created_during_download_is_preserved(self):
        self.client.get.return_value = self.response()
        def report(stage, **kwargs):
            if stage == 'verifying_model':
                self.target.write_bytes(b'existing file from another operation')
        self.report.side_effect = report
        with self.assertRaisesRegex(RuntimeError, 'destination appeared'):
            self.download()
        self.assertEqual(self.target.read_bytes(), b'existing file from another operation')
        self.assertEqual(self.partial.read_bytes(), self.payload)


class OllamaImportTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        payload = b'GGUF'
        self.target = self.root / 'weights' / 'chosen.gguf'
        self.target.parent.mkdir()
        self.target.write_bytes(payload)
        self.artifact = dict(filename='chosen.gguf', bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        self.client = Mock()
        self.response = Mock()
        self.response.__enter__ = Mock(return_value=self.response)
        self.response.__exit__ = Mock(return_value=False)
        self.client.post.side_effect = [Mock(), self.response]
        disk = patch('model_artifacts.shutil.disk_usage', return_value=Mock(free=10 * 1024**3))
        disk.start()
        self.addCleanup(disk.stop)

    def run_import(self, events):
        self.response.iter_lines.return_value = iter(events)
        return import_ollama(self.client, 'http://mock-ollama', 'workbench/chosen:q4', self.artifact, self.root)

    def test_empty_stream_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, r'/api/create.*without final success \(0 events\)'):
            self.run_import([])

    def test_blank_stream_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, r'without final success \(0 events\)'):
            self.run_import([b'', b' ', b'\t'])

    def test_progress_without_success_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, r'without final success \(1 events\)'):
            self.run_import([b'{"status":"creating model"}'])

    def test_error_event_identifies_api_and_line(self):
        with self.assertRaisesRegex(RuntimeError, r'/api/create event at line 2: reported error'):
            self.run_import([b'{"status":"creating model"}', b'{"error":"unsupported GGUF"}'])

    def test_non_object_events_identify_api_line_and_type(self):
        for value in [None, [], 'success', 3, True]:
            with self.subTest(value=value):
                self.client.post.side_effect = [Mock(), self.response]
                with self.assertRaisesRegex(RuntimeError, r'/api/create event at line 2: expected an object'):
                    self.run_import([b'', json.dumps(value).encode()])

    def test_invalid_json_identifies_api_and_line(self):
        with self.assertRaisesRegex(RuntimeError, r'/api/create event at line 2: invalid JSON'):
            self.run_import([b'', b'{not-json'])

    def test_success_must_be_the_final_event(self):
        with self.assertRaisesRegex(RuntimeError, 'without final success'):
            self.run_import([b'{"status":"success"}', b'{"status":"creating model"}'])

    def test_error_after_success_is_not_ignored(self):
        with self.assertRaisesRegex(RuntimeError, 'line 2: reported error'):
            self.run_import([b'{"status":"success"}', b'{"error":"failed"}'])

    def test_final_success_keeps_blob_and_create_contract(self):
        self.assertIsNone(self.run_import([b'{"status":"creating model"}', b'{"status":"success"}', b'']))
        self.client.get.assert_not_called()
        create = self.client.post.call_args
        self.assertEqual(create.args, ('http://mock-ollama/api/create',))
        self.assertEqual(create.kwargs['json'], {
            'model': 'workbench/chosen:q4', 'files': {'model.gguf': 'sha256:' + self.artifact['sha256']}, 'stream': True})
        self.assertEqual(self.target.read_bytes(), b'GGUF')


if __name__ == '__main__':
    unittest.main()
