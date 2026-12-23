"""Unit tests for AMD Radeon Cloud pool telemetry, credits, auto-launch queue, planner avoidance, and instance release."""
import json
import unittest
from unittest import mock

import compute_status
from compute import radeon as radeon_mod
import deployment_planner
import release
import service_lifecycle


class _FakeResponse:
    def __init__(self, status_code=200, payload=None, text=''):
        self.status_code = status_code
        self._payload = payload
        self.text = text if text else (json.dumps(payload, ensure_ascii=False) if payload is not None else '')
        self.cookies = {}

    def json(self):
        if self._payload is None:
            raise ValueError('no json')
        return self._payload


class _FakeSession:
    def __init__(self, routes):
        self.routes = routes
        self.headers = {}
        self.cookies = mock.MagicMock()
        self.calls = []

    def get(self, url, **_kw):
        self.calls.append(('GET', url, None))
        val = self.routes.get(('GET', url))
        return val() if callable(val) else (val or _FakeResponse(404))

    def post(self, url, json=None, **_kw):
        self.calls.append(('POST', url, json))
        val = self.routes.get(('POST', url))
        return val(json) if callable(val) else (val or _FakeResponse(404))

    def delete(self, url, **_kw):
        self.calls.append(('DELETE', url, None))
        val = self.routes.get(('DELETE', url))
        return val() if callable(val) else (val or _FakeResponse(404))

    def close(self):
        pass


_SAMPLE_HOME_HTML = """
<script>window.__CAPTCHA__ = {
  provider: "",
  sceneId: "",
  launchEnabled: false,
  freshLaunchVerification: false,
  emailState: "allow"
};</script>
<script>window.__INSTANCE_LIFETIME__ = {
  enabled: true,
  poolChoiceHours: {"one-click": [2.0, 8.0, 24.0, 48.0]},
  poolDefaultHours: {"one-click": 48.0}
};</script>
<script>window.__PAGE__ = {
  defaultResourcePoolId: "one-click",
  pvcOptionEnabled: true,
  defaultImage: "",
  imageCatalog: [
    {"id": 238, "name": "Base", "image": "radeon-cloud-global/rc/base@sha256:abc", "enabled": true},
    {"id": 239, "name": "PyTorch", "image": "radeon-cloud-global/rc/pt@sha256:def", "enabled": true}
  ]
};</script>
"""


class RadeonAutoLaunchTests(unittest.TestCase):
    def test_probe_pool_and_credits_parses_live_schema(self):
        routes = {
            ('GET', radeon_mod.RADEON_POOLS_STATUS_URL): _FakeResponse(200, {
                'stale': False,
                'age_seconds': 17,
                'pools': [{
                    'pool_id': 'one-click',
                    'display_name': 'One-click',
                    'options': [{'gpu_count': 1, 'resource_template': 'resource-16c55g1u', 'state': 'full', 'fit_count': 0}],
                }],
            }),
            ('GET', radeon_mod.RADEON_ME_CREDITS_URL): _FakeResponse(200, {'credits': 19.0, 'unlimited_credits': False}),
        }
        sess = _FakeSession(routes)
        res = radeon_mod.probe_radeon_pool_and_credits(
            [{'name': 'tok', 'value': 'v', 'domain': 'developer.amd.com.cn'}],
            session_factory=lambda: sess,
        )
        self.assertEqual(res['credits'], 19.0)
        self.assertFalse(res['unlimited_credits'])
        self.assertEqual(res['pool_status']['state'], 'full')
        self.assertEqual(res['pool_status']['fit_count'], 0)
        self.assertEqual(res['pool_status']['resource_template'], 'resource-16c55g1u')

    def test_fetch_launch_defaults_extracts_base_image_template_and_captcha_flag(self):
        routes = {
            ('GET', radeon_mod.RADEON_HOME_URL): _FakeResponse(200, text=_SAMPLE_HOME_HTML),
            ('GET', radeon_mod.RADEON_RESOURCE_LABELS_URL): _FakeResponse(200, {
                'labels': [
                    {
                        'id': 'resource-16c55g1u',
                        'category': 'resource-template',
                        'resources': {'limits': {'amd.com/gpu': '1'}},
                    }
                ]
            }),
        }
        defs = radeon_mod.fetch_radeon_launch_defaults(
            [{'name': 'tok', 'value': 'v', 'domain': 'developer.amd.com.cn'}],
            session_factory=lambda: _FakeSession(routes),
        )
        self.assertFalse(defs['captcha_required'])
        self.assertEqual(defs['default_image'], 'radeon-cloud-global/rc/base@sha256:abc')
        self.assertEqual(defs['resource_template'], 'resource-16c55g1u')
        self.assertEqual(defs['pool_id'], 'one-click')
        self.assertEqual(defs['max_runtime_hours'], 8.0)

        # When AMD turns CAPTCHA back on, parser flags manual verification immediately.
        cap_meta = radeon_mod._parse_radeon_page_launch_meta(
            _SAMPLE_HOME_HTML.replace('launchEnabled: false', 'launchEnabled: true')
        )
        self.assertTrue(cap_meta['captcha_required'])

    def test_request_notebook_launch_handles_started_pool_full_and_captcha_gate(self):
        cookies = [{'name': 'tok', 'value': 'v', 'domain': 'developer.amd.com.cn'}]
        defaults = {
            'captcha_required': False,
            'default_image': 'radeon-cloud-global/rc/base@sha256:abc',
            'pool_id': 'one-click',
            'resource_template': 'resource-16c55g1u',
            'max_runtime_hours': 8.0,
            'use_pvc': False,
        }

        # 1) CAPTCHA gate on -> NEVER posts to backend, falls back cleanly to manual_required.
        sess_block = _FakeSession({})
        blocked = radeon_mod.request_radeon_notebook_launch(
            cookies,
            session_factory=lambda: sess_block,
            defaults=dict(defaults, captcha_required=True),
        )
        self.assertEqual(blocked['outcome'], 'manual_required')
        self.assertEqual(sess_block.calls, [])

        # 2) Pool full 409 (including real AMD phrasing containing 'already') -> classified as retryable pool_full.
        sess_full = _FakeSession({
            ('POST', radeon_mod.RADEON_NOTEBOOK_REQUEST_URL): _FakeResponse(
                409,
                {'detail': {'code': 'pool_wait_full', 'message': 'This pool already has 50 people waiting (limit 50)'}},
            ),
        })
        full_res = radeon_mod.request_radeon_notebook_launch(
            cookies,
            session_factory=lambda: sess_full,
            defaults=defaults,
        )
        self.assertEqual(full_res['outcome'], 'pool_full')
        self.assertEqual(full_res['code'], 'pool_wait_full')

        # 3) Accepted 202 -> returns status_url & exact catalog payload sent (instance_type must be 'jupyter').
        captured = {}

        def _accept(body):
            captured['body'] = body
            return _FakeResponse(202, {'job_id': 'job-42', 'status_url': '/api/launch-jobs/job-42', 'queue_position': 2, 'queue_size': 5})

        sess_ok = _FakeSession({('POST', radeon_mod.RADEON_NOTEBOOK_REQUEST_URL): _accept})
        ok_res = radeon_mod.request_radeon_notebook_launch(
            cookies,
            session_factory=lambda: sess_ok,
            defaults=defaults,
        )
        self.assertEqual(ok_res['outcome'], 'started')
        self.assertEqual(ok_res['status_url'], '/api/launch-jobs/job-42')
        self.assertEqual(ok_res['queue_position'], 2)
        self.assertEqual(captured['body']['instance_type'], 'jupyter')
        self.assertEqual(captured['body']['pod_type'], 'one-click')
        self.assertEqual(captured['body']['resource_template'], 'resource-16c55g1u')
        self.assertTrue(captured['body']['ssh_enabled'])

    def test_poll_launch_job_rejects_external_ssrf_urls(self):
        self.assertIsNone(radeon_mod._normalize_radeon_api_url('https://evil.example/api/launch-jobs/1'))
        self.assertEqual(
            radeon_mod._normalize_radeon_api_url('/api/launch-jobs/abc'),
            'https://developer.amd.com.cn/radeon/api/launch-jobs/abc',
        )

    def test_wait_radeon_joins_queue_directly_on_full_pool_and_auto_requeues_after_expiry(self):
        svc = object.__new__(release.Release)
        messages = []
        cancel = mock.MagicMock()
        cancel.wait.return_value = False
        cookies = [{'name': '__Host-oneclick-china-production', 'value': 'v', 'domain': 'developer.amd.com.cn'}]

        # Round 1: queue temporarily full (409) -> retry succeeds into official queue (pos 3/5) ->
        # round 1 expires (pool_wait_expired) -> immediately auto-requeues round 2 -> GPU allocated -> ready!
        statuses = iter([
            ('ready', {'ready': False, 'status': 'stopped'}, cookies),
            ('ready', {'ready': False, 'status': 'stopped'}, cookies),
            ('ready', {'ready': False, 'status': 'pending'}, cookies),
            ('ready', {'ready': False, 'status': 'stopped'}, cookies),
            ('ready', {'ready': False, 'status': 'stopped'}, cookies),
            ('ready', {'ready': False, 'status': 'pending'}, cookies),
            ('ready', {'ready': True, 'status': 'running'}, cookies),
        ])
        launches = iter([
            {'outcome': 'pool_full', 'code': 'launch_queue_full', 'queue_size': 10, 'queue_limit': 10},
            {'outcome': 'started', 'status_url': '/api/launch-jobs/j1', 'queue_position': 3, 'queue_size': 5},
            {'outcome': 'started', 'status_url': '/api/launch-jobs/j2', 'queue_position': 1, 'queue_size': 2},
        ])
        job_polls = iter([
            {'status': 'allocating', 'phase': 'waiting_for_gpu', 'queue_position': 2, 'queue_size': 5},
            {'status': 'failed', 'error_code': 'pool_wait_expired'},
            {'status': 'allocating', 'phase': 'waiting_for_gpu', 'gpu_allocated': True},
        ])
        with (
            mock.patch.object(radeon_mod, 'radeon_status_with_refresh', side_effect=lambda *a, **kw: next(statuses)),
            mock.patch.object(radeon_mod, 'request_radeon_notebook_launch', side_effect=lambda *a, **kw: next(launches)) as mock_launch,
            mock.patch.object(radeon_mod, 'poll_radeon_launch_job', side_effect=lambda *a, **kw: next(job_polls)),
            mock.patch.object(release.Release, '_open_boot_page') as mock_open,
            mock.patch.object(release.time, 'monotonic', side_effect=[0.0, 0.0, 20.0, 25.0, 30.0, 35.0, 50.0, 55.0, 60.0, 65.0, 70.0, 75.0]),
        ):
            svc.wait_radeon({'radeon_queue_retry_sec': 5}, messages.append, cancel)

        # Never opened a manual browser window; entered queue even when full and auto-requeued after expiry!
        mock_open.assert_not_called()
        self.assertEqual(mock_launch.call_count, 3)
        self.assertTrue(any('排队席位暂满' in m for m in messages))
        self.assertTrue(any('第 1 轮' in m and '第 3 / 5 位' in m for m in messages))
        self.assertTrue(any('pool_wait_expired' in m and '下一轮继续排队' in m for m in messages))
        self.assertTrue(any('第 2 轮' in m for m in messages))
        self.assertTrue(any('已排到 Radeon 48GB GPU' in m for m in messages))
        self.assertTrue(any('已开机就绪' in m for m in messages))

    def test_wait_radeon_fails_fast_on_insufficient_credits(self):
        svc = object.__new__(release.Release)
        cancel = mock.MagicMock()
        cancel.wait.return_value = False
        cookies = [{'name': 'tok', 'value': 'v', 'domain': 'developer.amd.com.cn'}]
        with (
            mock.patch.object(radeon_mod, 'radeon_status_with_refresh', return_value=('ready', {'ready': False, 'status': 'stopped'}, cookies)),
            mock.patch.object(radeon_mod, 'request_radeon_notebook_launch', return_value={'outcome': 'insufficient_credits', 'code': 'insufficient_credits'}),
        ):
            with self.assertRaises(release.Attention) as ctx:
                svc.wait_radeon({}, lambda *_: None, cancel)
        self.assertIn('积分不足', str(ctx.exception))

    def test_wait_radeon_falls_back_to_builtin_window_when_captcha_enabled(self):
        svc = object.__new__(release.Release)
        messages = []
        cancel = mock.MagicMock()
        cancel.wait.return_value = False
        cookies = [{'name': 'tok', 'value': 'v', 'domain': 'developer.amd.com.cn'}]

        statuses = iter([
            ('ready', {'ready': False, 'status': 'stopped'}, cookies),
            ('ready', {'ready': True, 'status': 'running'}, cookies),
        ])
        with (
            mock.patch.object(radeon_mod, 'radeon_status_with_refresh', side_effect=lambda *a, **kw: next(statuses)),
            mock.patch.object(radeon_mod, 'probe_radeon_pool_and_credits', return_value={'pool_status': {'state': 'available', 'fit_count': 1}}),
            mock.patch.object(radeon_mod, 'request_radeon_notebook_launch', return_value={'outcome': 'manual_required', 'code': 'captcha_required'}),
            mock.patch.object(release.Release, '_open_boot_page', return_value=True) as mock_open,
        ):
            svc.wait_radeon({}, messages.append, cancel)

        mock_open.assert_called_once_with({}, 'radeon')
        self.assertTrue(any('人工验证' in m for m in messages))

    def test_compute_status_and_planner_reflect_radeon_pool_and_credits(self):
        cookies = [{'name': 'tok', 'value': 'v', 'domain': 'developer.amd.com.cn'}]
        with (
            mock.patch.object(radeon_mod, 'radeon_status_with_refresh', return_value=('ready', {'ready': False, 'status': 'stopped'}, cookies)),
            mock.patch.object(
                radeon_mod,
                'probe_radeon_pool_and_credits',
                return_value={'credits': 19.0, 'unlimited_credits': False, 'pool_status': {'pool_id': 'one-click', 'state': 'full', 'fit_count': 0}},
            ),
        ):
            snap = compute_status.radeon({})
        self.assertEqual(snap['login'], 'ready')
        self.assertEqual(snap['runtime'], 'stopped')
        self.assertEqual(snap['quota'], {'remaining': 19.0, 'unit': 'credits'})
        self.assertEqual(snap['pool_status']['state'], 'full')
        self.assertTrue(snap['auto_launch'])

        # Planner should downrank full Radeon below an idle free 192G ModelScope node for a 27B Q6 model.
        plan = deployment_planner.plan_deployment(
            files=[{'filename': 'model-Q6_K.gguf', 'quant': 'Q6_K', 'download_gib': 22.0, 'params': 27.0, 'min_vram_gib': 28.0}],
            providers_catalog=[
                {'id': 'radeon', 'name': 'Radeon Cloud · 48GB', 'vram_gib': 48},
                {'id': 'modelscope-amd', 'name': '魔搭 · AMD 192GB', 'vram_gib': 192},
            ],
            platform_snapshots={
                'radeon': snap,
                'modelscope-amd': {'login': 'ready', 'runtime': 'stopped'},
            },
            local_snapshot={},
            ssh_machines=[],
        )
        self.assertIsNotNone(plan['best'])
        self.assertEqual(plan['best']['machine'], 'modelscope-amd')
        rad_alt = next(x for x in plan['alternatives'] if x['machine'] == 'radeon')
        self.assertTrue(any('资源池当前已满' in r for r in rad_alt['reasons']))

    def test_destroy_radeon_notebook_and_service_lifecycle_release(self):
        cookies = [{'name': 'tok', 'value': 'v', 'domain': 'developer.amd.com.cn'}]
        sess = _FakeSession({('DELETE', radeon_mod.RADEON_NOTEBOOK_CURRENT_URL): _FakeResponse(204)})
        with mock.patch.object(
            radeon_mod,
            'radeon_status_with_refresh',
            return_value=('ready', {'ready': True, 'status': 'running'}, cookies),
        ):
            res = radeon_mod.destroy_radeon_notebook({}, session_fn=lambda: sess)
        self.assertEqual(res['state'], 'released')
        self.assertEqual(sess.calls[0][:2], ('DELETE', radeon_mod.RADEON_NOTEBOOK_CURRENT_URL))

        # service_lifecycle.release_resources uses destroy_radeon_notebook cleanly.
        emitted = []
        cfg = {'_close_records': [{'provider': 'radeon', 'platform': 'Radeon Cloud'}], '_close_manual': []}
        with mock.patch.object(radeon_mod, 'destroy_radeon_notebook', return_value={'state': 'released'}) as mock_destroy:
            out = service_lifecycle.release_resources(cfg, emitted.append, mock.MagicMock())
        mock_destroy.assert_called_once()
        self.assertEqual(cfg['_close_manual'], [])
        self.assertEqual(out['resources'], [{'provider': 'radeon', 'state': 'released'}])


if __name__ == '__main__':
    unittest.main()
