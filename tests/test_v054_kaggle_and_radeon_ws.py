"""Regression tests for v0.5.4 Kaggle .ipynb packaging, zombie QUEUED flush, status retry & Radeon WS 403 resilience."""
from __future__ import annotations

from datetime import timedelta
import json
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

import websocket

from compute import kaggle as compute_kaggle
from compute import radeon_tasks
import gateway
from gateway import Attention
from tests.test_wave1_stop_and_platforms import _ensure_kagglesdk_request_types


class _WebSocket403Error(Exception):
    pass


_WebSocket403Error.__name__ = 'WebSocketBadStatusException'


class KaggleIpynbAndZombieQueueTests(unittest.TestCase):
    def test_wrap_python_as_ipynb_produces_valid_nbformat_v4_json(self):
        raw = _wrap = compute_kaggle._wrap_python_as_ipynb('import os\nprint("hello")\n')
        parsed = json.loads(raw)
        self.assertEqual(parsed['nbformat'], 4)
        self.assertEqual(len(parsed['cells']), 1)
        self.assertEqual(parsed['cells'][0]['cell_type'], 'code')
        self.assertEqual(''.join(parsed['cells'][0]['source']), 'import os\nprint("hello")\n')

    def _run_prepare_case(
        self,
        *,
        remote_kernel_type: str = 'notebook',
        prev_pushed_age_sec: float | None = None,
        status_sequence: list | None = None,
        monotonic_values: list[float] | None = None,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {
                'workbench_root': str(root),
                'portable': True,
                'language_selection': {'provider': 'kaggle', 'model': 'qwen4-heresy-q4', 'context': 8192},
            }
            if prev_pushed_age_sec is not None:
                folder = root / ('kaggle-worker-' + compute_kaggle.catalog.key(cfg['language_selection']))
                folder.mkdir(parents=True, exist_ok=True)
                (folder / 'kernel-metadata.json').write_text(
                    json.dumps({'pushed_at': time.time() - prev_pushed_age_sec}),
                    encoding='utf8',
                )
            push_calls = []
            delete_calls = []

            class _FakeKernelsApiClient:
                def get_accelerator_quota_statistics(self, _req):
                    return types.SimpleNamespace(
                        gpu_quota=types.SimpleNamespace(time_reserved=timedelta(0)),
                    )

                def get_kernel(self, req):
                    return types.SimpleNamespace(
                        metadata=types.SimpleNamespace(
                            id=155709850,
                            ref=f'{req.user_name}/{req.kernel_slug}',
                            title='demo',
                            language='python',
                            kernel_type=remote_kernel_type,
                            is_private=True,
                        ),
                        blob=types.SimpleNamespace(source='print(1)\n', language='python', kernel_type=remote_kernel_type),
                    )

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

            api = mock.MagicMock()
            api.get_config_value.return_value = 'tester'
            api.build_kaggle_client.return_value = _FakeKaggleClient()

            def fake_push(folder, timeout=None, acc=None, no_run=False):
                push_calls.append((folder, timeout, acc, no_run))
                return types.SimpleNamespace(ref='tester/wb-qwen4-heresy-q4-8192-nb', kernel_id=155709850, version_number=3)

            api.kernels_push.side_effect = fake_push
            status_calls = list(status_sequence or [
                ConnectionError('RemoteDisconnected'),
                ConnectionError('RemoteDisconnected'),
                {'status': 'ERROR', 'failureMessage': 'done_check'},
            ])
            api.kernels_status.side_effect = lambda _ref: (
                (_ for _ in ()).throw(status_calls.pop(0))
                if isinstance(status_calls[0], Exception)
                else status_calls.pop(0)
            )

            emitted = []
            cancel = threading.Event()
            mono_iter = iter(monotonic_values) if monotonic_values is not None else None
            last_mono = [monotonic_values[-1] if monotonic_values else 1000.0]

            def fake_mono():
                if mono_iter is None:
                    return time.monotonic()
                try:
                    last_mono[0] = next(mono_iter)
                except StopIteration:
                    pass
                return last_mono[0]

            patchers = [
                _ensure_kagglesdk_request_types(),
                mock.patch.object(cancel, 'wait', return_value=False),
            ]
            if monotonic_values is not None:
                patchers.append(mock.patch.object(compute_kaggle.time, 'monotonic', side_effect=fake_mono))

            with patchers[0], patchers[1]:
                if len(patchers) == 3:
                    with patchers[2], self.assertRaises(Attention) as ctx:
                        compute_kaggle.prepare_kaggle(
                            cfg,
                            emitted.append,
                            cancel,
                            candidate_fn=lambda _c: cfg['language_selection'],
                            connection_path_fn=lambda _c, _s: root / 'conn.json',
                            private_root_fn=lambda _c: root,
                            verify_connection_fn=lambda *_a, **_kw: None,
                            kaggle_api_fn=lambda _c: api,
                            initial_kernel_state_fn=lambda _a, _r: 'QUEUED',
                            kernel_state_fn=lambda r: r['status'],
                            parse_endpoint_fn=lambda _t: None,
                            pushed_kernel_ref_fn=lambda _r, ref, *_a: ref,
                            kaggle_service_source_fn=lambda *_a, **_kw: 'print("ok")',
                            root=compute_kaggle.ROOT,
                        )
                else:
                    with self.assertRaises(Attention) as ctx:
                        compute_kaggle.prepare_kaggle(
                            cfg,
                            emitted.append,
                            cancel,
                            candidate_fn=lambda _c: cfg['language_selection'],
                            connection_path_fn=lambda _c, _s: root / 'conn.json',
                            private_root_fn=lambda _c: root,
                            verify_connection_fn=lambda *_a, **_kw: None,
                            kaggle_api_fn=lambda _c: api,
                            initial_kernel_state_fn=lambda _a, _r: 'QUEUED',
                            kernel_state_fn=lambda r: r['status'],
                            parse_endpoint_fn=lambda _t: None,
                            pushed_kernel_ref_fn=lambda _r, ref, *_a: ref,
                            kaggle_service_source_fn=lambda *_a, **_kw: 'print("ok")',
                            root=compute_kaggle.ROOT,
                        )
            meta = None
            nb = None
            if push_calls:
                pushed_folder = Path(push_calls[-1][0])
                meta = json.loads((pushed_folder / 'kernel-metadata.json').read_text(encoding='utf8'))
                nb = json.loads((pushed_folder / 'service.ipynb').read_text(encoding='utf8'))
            return str(ctx.exception), emitted, push_calls, delete_calls, meta, nb

    def test_prepare_kaggle_preserves_healthy_notebook_queue_position_during_peak_hours(self):
        # 1) Healthy .ipynb queued for 6 minutes (360s) with timeReserved=0s MUST NOT be deleted or repushed!
        err, emitted, push_calls, delete_calls, _, _ = self._run_prepare_case(
            remote_kernel_type='notebook',
            prev_pushed_age_sec=360.0,
            status_sequence=[
                {'status': 'QUEUED'},
                {'status': 'QUEUED'},
                {'status': 'ERROR', 'failureMessage': 'done_peak'},
            ],
            monotonic_values=[1000.0, 1000.0, 1008.0, 1016.0, 1300.0, 1300.0, 1308.0],
        )
        self.assertIn('done_peak', err)
        self.assertEqual(delete_calls, [])
        self.assertEqual(push_calls, [])
        self.assertTrue(any('保留当前顺位' in str(m) for m in emitted))

        # 2) Unknown queue age (pushed_at missing) on a notebook also MUST NOT immediately wipe queue position!
        err2, _, push_calls2, delete_calls2, _, _ = self._run_prepare_case(
            remote_kernel_type='notebook',
            prev_pushed_age_sec=None,
        )
        self.assertIn('done_check', err2)
        self.assertEqual(delete_calls2, [])
        self.assertEqual(push_calls2, [])

    def test_prepare_kaggle_immediately_flushes_legacy_script_and_flushes_notebook_after_25m(self):
        # 1) Legacy kernel_type='script' incompatible with nbconvert -> immediate delete + fresh .ipynb push!
        err, emitted, push_calls, delete_calls, meta, nb = self._run_prepare_case(
            remote_kernel_type='script',
            prev_pushed_age_sec=10.0,
        )
        self.assertIn('done_check', err)
        self.assertEqual(delete_calls, [('tester', 'wb-qwen4-heresy-q4-8192-nb')])
        self.assertTrue(any(acc == 'NvidiaTeslaT4' and not no_run for _, _, acc, no_run in push_calls))
        self.assertTrue(any('旧版 script 格式' in str(m) for m in emitted))
        self.assertTrue(any('状态查询连接短暂波动' in str(m) for m in emitted))
        self.assertEqual(meta['code_file'], 'service.ipynb')
        self.assertEqual(meta['kernel_type'], 'notebook')
        self.assertTrue(meta['id'].endswith('-nb'))
        self.assertEqual(nb['nbformat'], 4)
        self.assertEqual(nb['cells'][0]['cell_type'], 'code')

        # 2) Notebook stuck in QUEUED >= 25m (1600s) with timeReserved=0s -> flushes once via delete_kernel + repush!
        err_25m, emitted_25m, push_25m, del_25m, _, _ = self._run_prepare_case(
            remote_kernel_type='notebook',
            prev_pushed_age_sec=1600.0,
        )
        self.assertIn('done_check', err_25m)
        self.assertEqual(del_25m, [('tester', 'wb-qwen4-heresy-q4-8192-nb')])
        self.assertEqual(len(push_25m), 1)
        self.assertTrue(any('僵死排队' in str(m) for m in emitted_25m))

        # 3) In-loop polling crossing 25m (1500s) with timeReserved=0s -> flushes once; never before 25m!
        err_loop, emitted_loop, push_loop, del_loop, _, _ = self._run_prepare_case(
            remote_kernel_type='notebook',
            prev_pushed_age_sec=10.0,
            status_sequence=[
                {'status': 'QUEUED'},
                {'status': 'QUEUED'},
                {'status': 'ERROR', 'failureMessage': 'done_loop'},
            ],
            monotonic_values=[
                2000.0,  # now_start (queued_since = 1990.0)
                2000.0,  # while check 1
                2001.0,  # deadline refresh on status != previous
                2001.0,  # queued_since check
                3520.0,  # while check 2 (elapsed = 1530s >= 1500s)
                3520.0,  # flush elapsed check
                3520.0,  # queued_since reset
                3525.0,  # while check 3 -> ERROR
            ],
        )
        self.assertIn('done_loop', err_loop)
        self.assertEqual(del_loop, [('tester', 'wb-qwen4-heresy-q4-8192-nb')])
        self.assertEqual(len(push_loop), 1)
        self.assertTrue(any('超过 25 分钟' in str(m) for m in emitted_loop))


class RadeonWebSocket403ResilienceTests(unittest.TestCase):
    def test_poll_detached_worker_survives_websocket_403_during_installing_runtime(self):
        reads = [
            {'stage': 'installing_runtime', 'detail': 'pip install comfy-kitchen'},
            {'stage': 'installing_runtime', 'detail': 'pip install comfy-kitchen'},
            {'stage': 'installing_runtime', 'detail': 'pip install comfy-kitchen'},
            {'stage': 'installing_runtime', 'detail': 'pip install comfy-kitchen'},
            {'stage': 'ready'},
        ]
        probe_attempts = {'n': 0}

        class _FlakyWsGW:
            def read(self, _name, default=None):
                return reads.pop(0) if reads else {'stage': 'ready'}

            def run(self, _code, timeout=35):
                probe_attempts['n'] += 1
                if probe_attempts['n'] == 1:
                    raise _WebSocket403Error('Handshake status 403 Forbidden')
                return {'alive': True, 'pid': 777, 'tail': ''}

        emitted = []
        res = radeon_tasks.poll_detached_worker(
            _FlakyWsGW(),
            remote_root='/workspace/radeon-h3-comfy',
            emit=emitted.append,
            cancel=threading.Event(),
            prefix='Radeon H3-ComfyUI：',
            poll_interval=0.01,
            liveness_check_every=1,
            max_consecutive_errors=0,
        )
        self.assertEqual(res['stage'], 'ready')

    def test_notebook_run_retries_once_on_ws_403_and_sends_xsrf_header(self):
        nb = gateway.Notebook(
            'https://jupyter.anruicloud.com/user/demo/',
            [{'name': '_xsrf', 'value': 'tok123', 'domain': 'jupyter.anruicloud.com', 'path': '/'}],
            'demo',
            '/workspace/demo',
        )
        ws_calls = []

        class _FakeWS:
            def __init__(self):
                self._marker = ''
                self._sent = 0

            def settimeout(self, _t):
                return None

            def send(self, raw):
                self._sent += 1
                if '__WORKBENCH_END_' in raw:
                    import re
                    m = re.search(r'(__WORKBENCH_END_[0-9a-f]+__)', raw)
                    if m:
                        self._marker = m.group(1)

            def recv(self):
                if self._sent <= 1:
                    raise websocket.WebSocketTimeoutException()
                return json.dumps(['stdout', f'WORKBENCH_JSON={{"ok": true}}\n{self._marker}:0\n'])

            def close(self):
                return None

        def fake_ws_connect(url, **kwargs):
            ws_calls.append((url, kwargs))
            if len(ws_calls) == 1:
                raise websocket.WebSocketBadStatusException('Handshake status 403 Forbidden', 403)
            return _FakeWS()

        fake_term_resp = mock.MagicMock()
        fake_term_resp.json.return_value = {'name': '1'}
        with (
            mock.patch.object(nb, 'ensure_dirs', return_value=None),
            mock.patch.object(nb, 'put', return_value=True),
            mock.patch.object(nb, 'request', return_value=fake_term_resp),
            mock.patch.object(gateway.websocket, 'create_connection', side_effect=fake_ws_connect),
            mock.patch.object(gateway.time, 'sleep', return_value=None),
        ):
            out = nb.run('result = {"ok": True}', timeout=5)

        self.assertEqual(out, {'ok': True})
        self.assertEqual(len(ws_calls), 2)
        self.assertTrue(any('X-XSRFToken: tok123' in h for h in ws_calls[0][1]['header']))


if __name__ == '__main__':
    unittest.main()
