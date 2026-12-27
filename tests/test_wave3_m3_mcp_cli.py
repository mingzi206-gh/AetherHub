"""Wave 3 M3 tests for aetherhub_compute_acquire MCP tool, aetherhub acquire CLI, guardrails, and docs."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import desktop
import mcp_server

ROOT = Path(__file__).resolve().parent.parent


class _StubAcquireClient:
    def __init__(self, response: dict | None = None, *, error: Exception | None = None):
        self.response = response if response is not None else {
            'ok': True,
            'status': 'acquired',
            'target': 'radeon',
            'provider': 'radeon',
            'endpoint': '',
            'account': '',
            'accelerator': 'MI250',
            'vram_gb': 48,
            'ram_gb': 128,
            'precision_tier': 'bf16_offload',
            'lease': None,
            'churn_risk': 'normal',
            'candidates_checked': ['radeon'],
            'colab_url': '',
            'recommended_account': '',
            'next_step': 'Submit workload on radeon.',
        }
        self.error = error
        self.posts: list[tuple[str, dict]] = []

    def post(self, path: str, body: dict | None = None) -> dict:
        self.posts.append((path, dict(body or {})))
        if self.error is not None:
            raise self.error
        return dict(self.response)


class Wave3M3McpComputeAcquireTests(unittest.TestCase):
    def test_tool_registered_with_locked_schema_and_instructions(self):
        client = _StubAcquireClient()
        srv = mcp_server.AetherHubMcpServer(client)  # type: ignore[arg-type]

        list_resp = srv.handle_message({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})
        assert list_resp is not None
        tools = list_resp['result']['tools']
        by_name = {t['name']: t for t in tools}
        self.assertIn('aetherhub_compute_acquire', by_name)

        schema = by_name['aetherhub_compute_acquire']['inputSchema']
        self.assertFalse(schema.get('additionalProperties', True))
        expected_props = {
            'min_vram_gb',
            'min_ram_gb',
            'prefer_warm',
            'allow_paid',
            'exclude_accelerators',
            'ladder',
            'sliding_idle_minutes',
            'hard_ttl_minutes',
            'owner_project',
            'account',
            'cdp_url',
            'ignore_churn_guard',
        }
        self.assertEqual(set(schema['properties'].keys()), expected_props)

        init_resp = srv.handle_message({'jsonrpc': '2.0', 'id': 2, 'method': 'initialize', 'params': {}})
        assert init_resp is not None
        self.assertIn('aetherhub_compute_acquire', init_resp['result']['instructions'])

    def test_defaults_and_free_parameter_passthrough(self):
        client = _StubAcquireClient()
        srv = mcp_server.AetherHubMcpServer(client)  # type: ignore[arg-type]

        clean_env = {k: v for k, v in os.environ.items() if k != 'AETHERHUB_MCP_ALLOW_PAID'}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            res, is_err = srv.dispatch_tool('aetherhub_compute_acquire', {})
            self.assertFalse(is_err)
            self.assertTrue(res['ok'])
            self.assertEqual(res['precision_tier'], 'bf16_offload')
            self.assertEqual(len(client.posts), 1)
            path, body = client.posts[0]
            self.assertEqual(path, '/api/compute/acquire')
            self.assertEqual(body, {
                'min_vram_gb': 16,
                'min_ram_gb': 0,
                'prefer_warm': True,
                'allow_paid': False,
                'exclude_accelerators': [],
                'ladder': [],
                'sliding_idle_minutes': 20.0,
                'hard_ttl_minutes': 120.0,
                'owner_project': '',
                'account': '',
                'cdp_url': '',
                'ignore_churn_guard': False,
            })

            # Explicit free parameters + loopback CDP URL pass through cleanly
            client.posts.clear()
            res2, is_err2 = srv.dispatch_tool('aetherhub_compute_acquire', {
                'min_vram_gb': 24,
                'min_ram_gb': 48,
                'prefer_warm': False,
                'exclude_accelerators': ['T4', 'CPU'],
                'ladder': ['radeon-48g', 'modelscope-24g'],
                'sliding_idle_minutes': 15,
                'hard_ttl_minutes': 90,
                'owner_project': 'media-batch',
                'account': 'account2',
                'cdp_url': 'http://127.0.0.1:9222',
                'ignore_churn_guard': True,
            })
            self.assertFalse(is_err2)
            self.assertTrue(res2['ok'])
            _, body2 = client.posts[0]
            self.assertEqual(body2['min_vram_gb'], 24)
            self.assertEqual(body2['min_ram_gb'], 48)
            self.assertFalse(body2['prefer_warm'])
            self.assertFalse(body2['allow_paid'])
            self.assertEqual(body2['exclude_accelerators'], ['T4', 'CPU'])
            self.assertEqual(body2['ladder'], ['radeon-48g', 'modelscope-24g'])
            self.assertEqual(body2['sliding_idle_minutes'], 15.0)
            self.assertEqual(body2['hard_ttl_minutes'], 90.0)
            self.assertEqual(body2['owner_project'], 'media-batch')
            self.assertEqual(body2['account'], 'account2')
            self.assertEqual(body2['cdp_url'], 'http://127.0.0.1:9222')
            self.assertTrue(body2['ignore_churn_guard'])

    def test_cdp_url_rejects_non_loopback_hosts(self):
        client = _StubAcquireClient()
        srv = mcp_server.AetherHubMcpServer(client)  # type: ignore[arg-type]
        for bad_url in ('http://192.168.1.10:9222', 'https://evil.example/cdp', 'ws://10.0.0.5:9222/x'):
            res, is_err = srv.dispatch_tool('aetherhub_compute_acquire', {'cdp_url': bad_url})
            self.assertTrue(is_err, bad_url)
            self.assertIn('loopback', res['error'].lower())
        self.assertEqual(client.posts, [])

    def test_host_paid_guardrail_blocks_allow_paid_and_paid_only_ladder_and_strips_mixed_ladder(self):
        client = _StubAcquireClient()
        srv = mcp_server.AetherHubMcpServer(client)  # type: ignore[arg-type]

        clean_env = {k: v for k, v in os.environ.items() if k != 'AETHERHUB_MCP_ALLOW_PAID'}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            # 1) Explicit allow_paid=True blocked before hitting gateway
            res_paid, is_err = srv.dispatch_tool('aetherhub_compute_acquire', {
                'min_vram_gb': 40,
                'allow_paid': True,
            })
            self.assertFalse(is_err)
            self.assertFalse(res_paid['ok'])
            self.assertTrue(res_paid['blocked_by_guardrail'])
            self.assertEqual(res_paid['status'], 'paid_blocked')
            self.assertEqual(res_paid['guardrail_env'], 'AETHERHUB_MCP_ALLOW_PAID')
            self.assertIn('AETHERHUB_MCP_ALLOW_PAID=1', res_paid['reason'])
            self.assertEqual(client.posts, [])

            # 2) Paid-only ladder blocked even when allow_paid is omitted/False
            for paid_ladder in (
                ['H100', 'A100-80G'],
                ['colab-a100'],
                ['colab:A100', 'colab_h100'],
                ['G4-96G', 'L4-24G', 'V100'],
                ['colab-pro'],
            ):
                res_lad, is_err = srv.dispatch_tool('aetherhub_compute_acquire', {
                    'min_vram_gb': 24,
                    'allow_paid': False,
                    'ladder': paid_ladder,
                })
                self.assertFalse(is_err, paid_ladder)
                self.assertFalse(res_lad['ok'], paid_ladder)
                self.assertTrue(res_lad['blocked_by_guardrail'], paid_ladder)
                self.assertEqual(res_lad['status'], 'paid_blocked', paid_ladder)
                self.assertIn('AETHERHUB_MCP_ALLOW_PAID=1', res_lad['reason'], paid_ladder)
            self.assertEqual(client.posts, [])

            # 3) Mixed ladder downgrades safely: paid cards stripped, allow_paid forced False, free/SSH tiers proceed
            res_mix, is_err = srv.dispatch_tool('aetherhub_compute_acquire', {
                'min_vram_gb': 24,
                'allow_paid': False,
                'ladder': ['warm', 'H100', 'A100-80G', 'radeon-48g', 'ssh:my-a100', 'L4-24G', 'colab-t4'],
            })
            self.assertFalse(is_err)
            self.assertTrue(res_mix['ok'])
            self.assertEqual(len(client.posts), 1)
            _, sent = client.posts[0]
            self.assertFalse(sent['allow_paid'])
            self.assertEqual(sent['ladder'], ['warm', 'radeon-48g', 'ssh:my-a100', 'colab-t4'])

            # 4) Defense-in-depth: paid Colab runtime returned while host env unset is blocked
            rogue_client = _StubAcquireClient(response={
                'ok': True,
                'status': 'reused_warm',
                'target': 'colab-a100',
                'provider': 'colab',
                'endpoint': 'm-s-paid1',
                'account': 'account2',
                'accelerator': 'A100',
                'vram_gb': 40,
            })
            rogue_srv = mcp_server.AetherHubMcpServer(rogue_client)  # type: ignore[arg-type]
            res_rogue, is_err = rogue_srv.dispatch_tool('aetherhub_compute_acquire', {'min_vram_gb': 16})
            self.assertFalse(is_err)
            self.assertFalse(res_rogue['ok'])
            self.assertTrue(res_rogue['blocked_by_guardrail'])
            self.assertEqual(res_rogue['status'], 'paid_blocked')

            # Free Colab T4 response remains allowed
            t4_client = _StubAcquireClient(response={
                'ok': True,
                'status': 'reused_warm',
                'target': 'colab-t4',
                'provider': 'colab',
                'endpoint': 'm-s-free1',
                'account': 'account1',
                'accelerator': 'Tesla T4',
                'vram_gb': 15,
            })
            t4_srv = mcp_server.AetherHubMcpServer(t4_client)  # type: ignore[arg-type]
            res_t4, is_err = t4_srv.dispatch_tool('aetherhub_compute_acquire', {'min_vram_gb': 12})
            self.assertFalse(is_err)
            self.assertTrue(res_t4['ok'])
            self.assertEqual(res_t4['accelerator'], 'Tesla T4')

        # 5) When host sets AETHERHUB_MCP_ALLOW_PAID=1, allow_paid=True + paid ladder pass through untouched
        client.posts.clear()
        with mock.patch.dict(os.environ, {'AETHERHUB_MCP_ALLOW_PAID': '1'}):
            res_ok, is_err = srv.dispatch_tool('aetherhub_compute_acquire', {
                'min_vram_gb': 40,
                'allow_paid': True,
                'ladder': ['warm', 'H100', 'A100-80G'],
            })
            self.assertFalse(is_err)
            self.assertTrue(res_ok['ok'])
            _, sent_paid = client.posts[0]
            self.assertTrue(sent_paid['allow_paid'])
            self.assertEqual(sent_paid['ladder'], ['warm', 'H100', 'A100-80G'])

            # Even with host env enabled, omitting allow_paid still defaults to False
            client.posts.clear()
            srv.dispatch_tool('aetherhub_compute_acquire', {'min_vram_gb': 24})
            self.assertFalse(client.posts[0][1]['allow_paid'])

    def test_redacts_secrets_in_response_and_exception(self):
        # Runtime-concatenated synthetic secrets (never literal full tokens in source)
        fake_hf = 'hf_' + 'AbCdEfGhIjKlMnOpQrStUv'
        fake_google = 'ya29.' + 'a0AfH6SM_synthetic_acquire_tok'
        fake_rcc = 'rcc_' + 'synthetic_acquire_secret_99'

        # 1) Response payload redaction
        leaky_client = _StubAcquireClient(response={
            'ok': True,
            'status': 'acquired',
            'target': 'radeon',
            'provider': 'radeon',
            'access_token': fake_google,
            'next_step': f'Use {fake_hf} or {fake_rcc} carefully',
        })
        srv = mcp_server.AetherHubMcpServer(leaky_client)  # type: ignore[arg-type]
        res, is_err = srv.dispatch_tool('aetherhub_compute_acquire', {})
        self.assertFalse(is_err)
        self.assertNotIn('access_token', res)
        text = json.dumps(res)
        for secret in (fake_hf, fake_google, fake_rcc):
            self.assertNotIn(secret, text)
        self.assertIn('[REDACTED]', res['next_step'])

        # 2) Exception path redaction
        exploding = _StubAcquireClient(
            error=RuntimeError(f'Gateway error: Authorization: Bearer {fake_rcc} token={fake_hf} {fake_google}')
        )
        srv_err = mcp_server.AetherHubMcpServer(exploding)  # type: ignore[arg-type]
        err_res, is_err = srv_err.dispatch_tool('aetherhub_compute_acquire', {})
        self.assertTrue(is_err)
        err_text = json.dumps(err_res)
        for secret in (fake_hf, fake_google, fake_rcc):
            self.assertNotIn(secret, err_text)
        self.assertIn('[REDACTED]', err_text)


class Wave3M3DesktopCliAcquireTests(unittest.TestCase):
    def test_cli_acquire_prefers_running_gateway_and_parses_all_flags(self):
        captured: dict = {}
        gateway_reply = {
            'ok': True,
            'status': 'reused_warm',
            'target': 'colab-a100',
            'provider': 'colab',
            'endpoint': 'm-s-warm99',
            'account': 'account2',
            'accelerator': 'A100-80G',
            'vram_gb': 80,
            'ram_gb': 167,
            'precision_tier': 'bf16_full',
            'lease': {'owner_project': 'video-studio', 'sliding_idle_sec': 900, 'created_at': 1000, 'hard_ttl_at': 7300},
            'churn_risk': 'normal',
            'candidates_checked': ['warm:colab:m-s-warm99'],
            'colab_url': '',
            'recommended_account': '',
            'next_step': 'Submit detached task on m-s-warm99.',
        }

        def fake_gw(config, payload, data_dir):
            captured['config'] = dict(config)
            captured['payload'] = dict(payload)
            captured['data_dir'] = Path(data_dir)
            return dict(gateway_reply)

        with tempfile.TemporaryDirectory() as tmp:
            stdout_buf = io.StringIO()
            with (
                mock.patch.object(desktop, '_call_running_gateway_acquire', side_effect=fake_gw),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = desktop.main([
                    'acquire',
                    '--home', tmp,
                    '--min-vram', '24',
                    '--min-ram', '48',
                    '--exclude', 'T4,CPU',
                    '--exclude', 'V100',
                    '--ladder', 'warm,H100,A100-80G,radeon-48g',
                    '--allow-paid',
                    '--no-prefer-warm',
                    '--sliding-idle', '15',
                    '--hard-ttl', '105',
                    '--project', 'video-studio',
                    '--account', 'account2',
                    '--cdp-url', 'http://127.0.0.1:9222',
                    '--ignore-churn-guard',
                    '--json',
                ])

            self.assertEqual(rc, 0)
            parsed = json.loads(stdout_buf.getvalue())
            self.assertEqual(parsed['status'], 'reused_warm')
            self.assertEqual(parsed['endpoint'], 'm-s-warm99')
            self.assertEqual(captured['payload'], {
                'min_vram_gb': 24,
                'min_ram_gb': 48,
                'prefer_warm': False,
                'allow_paid': True,
                'exclude_accelerators': ['T4', 'CPU', 'V100'],
                'ladder': ['warm', 'H100', 'A100-80G', 'radeon-48g'],
                'sliding_idle_minutes': 15.0,
                'hard_ttl_minutes': 105.0,
                'owner_project': 'video-studio',
                'account': 'account2',
                'cdp_url': 'http://127.0.0.1:9222',
                'ignore_churn_guard': True,
            })

    def test_cli_acquire_does_not_leak_default_account1_and_handles_equals_syntax(self):
        seen_accounts: list[str] = []

        def fake_gw(_cfg, payload, _data_dir):
            seen_accounts.append(payload['account'])
            return {'ok': True, 'status': 'acquired', 'target': 'radeon', 'provider': 'radeon', 'vram_gb': 48}

        with tempfile.TemporaryDirectory() as tmp:
            with (
                mock.patch.object(desktop, '_call_running_gateway_acquire', side_effect=fake_gw),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                rc1 = desktop.main(['acquire', '--home', tmp, '--json'])
                rc2 = desktop.main(['acquire', '--home', tmp, '--account=account3', '--json'])
        self.assertEqual(rc1, 0)
        self.assertEqual(rc2, 0)
        self.assertEqual(seen_accounts, ['', 'account3'])

    def test_cli_acquire_falls_back_in_process_when_gateway_not_running(self):
        in_proc_calls: list[dict] = []

        fake_mod = types.ModuleType('compute.colab_acquire')

        def fake_acquire_compute(config, **kwargs):
            in_proc_calls.append({'config': dict(config), **kwargs})
            return {
                'ok': True,
                'status': 'acquired',
                'target': 'modelscope-amd',
                'provider': 'modelscope',
                'endpoint': '',
                'account': '',
                'accelerator': 'MI300X',
                'vram_gb': 192,
                'ram_gb': 256,
                'precision_tier': 'bf16_full',
                'lease': None,
                'churn_risk': 'normal',
                'candidates_checked': ['modelscope-amd'],
                'colab_url': '',
                'recommended_account': '',
                'next_step': 'Deploy on modelscope-amd.',
            }

        fake_mod.acquire_compute = fake_acquire_compute  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            stdout_buf = io.StringIO()
            with (
                mock.patch.object(desktop, '_call_running_gateway_acquire', return_value=None),
                mock.patch.dict(sys.modules, {'compute.colab_acquire': fake_mod}),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = desktop.main([
                    'acquire',
                    '--home', tmp,
                    '--min-vram', '80',
                    '--exclude', 'T4',
                    '--json',
                ])

            self.assertEqual(rc, 0)
            parsed = json.loads(stdout_buf.getvalue())
            self.assertEqual(parsed['target'], 'modelscope-amd')
            self.assertEqual(parsed['precision_tier'], 'bf16_full')
            self.assertEqual(len(in_proc_calls), 1)
            call = in_proc_calls[0]
            self.assertEqual(call['min_vram_gb'], 80)
            self.assertEqual(call['min_ram_gb'], 0)
            self.assertTrue(call['prefer_warm'])
            self.assertFalse(call['allow_paid'])
            self.assertEqual(call['exclude_accelerators'], ['T4'])
            self.assertIsNone(call['ladder'])
            self.assertEqual(call['sliding_idle_minutes'], 20.0)
            self.assertEqual(call['hard_ttl_minutes'], 120.0)
            self.assertEqual(call['account'], '')
            self.assertEqual(Path(call['root']).resolve(), Path(tmp).resolve())

    def test_cli_acquire_human_output_and_nonzero_exit_for_browser_handoff(self):
        handoff = {
            'ok': False,
            'status': 'browser_acquire_required',
            'target': 'colab-a100',
            'provider': 'colab',
            'endpoint': '',
            'account': 'account2',
            'accelerator': 'A100',
            'vram_gb': 40,
            'ram_gb': 83,
            'precision_tier': 'bf16_offload',
            'lease': None,
            'churn_risk': 'elevated',
            'candidates_checked': ['colab:account2:A100'],
            'colab_url': 'https://colab.research.google.com/#create=true',
            'recommended_account': 'account2',
            'next_step': 'Open Colab in browser, connect A100, then run aetherhub colab adopt.',
        }
        with tempfile.TemporaryDirectory() as tmp:
            stdout_buf = io.StringIO()
            with (
                mock.patch.object(desktop, '_call_running_gateway_acquire', return_value=handoff),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = desktop.main(['acquire', '--home', tmp, '--min-vram', '40', '--allow-paid'])

        self.assertEqual(rc, 1)
        out = stdout_buf.getvalue()
        self.assertIn('browser_acquire_required', out)
        self.assertIn('https://colab.research.google.com/#create=true', out)
        self.assertIn('account2', out)
        self.assertIn('elevated', out)
        self.assertIn('adopt', out)

    def test_cli_acquire_json_mode_handles_fallback_exception_cleanly(self):
        fake_mod = types.ModuleType('compute.colab_acquire')

        def _boom(*_a, **_kw):
            raise RuntimeError('scheduler unavailable')

        fake_mod.acquire_compute = _boom  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as tmp:
            stdout_buf = io.StringIO()
            with (
                mock.patch.object(desktop, '_call_running_gateway_acquire', return_value=None),
                mock.patch.dict(sys.modules, {'compute.colab_acquire': fake_mod}),
                contextlib.redirect_stdout(stdout_buf),
            ):
                rc = desktop.main(['acquire', '--home', tmp, '--json'])

        self.assertEqual(rc, 1)
        parsed = json.loads(stdout_buf.getvalue())
        self.assertFalse(parsed['ok'])
        self.assertEqual(parsed['status'], 'error')
        self.assertIn('scheduler unavailable', parsed['error'])

    def test_call_running_gateway_acquire_uses_csrf_and_loopback_session(self):
        posted: dict = {}

        class _FakeResp:
            def __init__(self, status_code: int, body: dict):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._body = body
                self.text = json.dumps(body)

            def json(self):
                return self._body

        class _FakeSession:
            def __init__(self):
                self.trust_env = True

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def get(self, url, headers=None, timeout=None):
                posted['get_url'] = url
                posted['trust_env'] = self.trust_env
                return _FakeResp(200, {'app': 'aetherhub', 'csrf': 'csrf-xyz'})

            def post(self, url, json=None, headers=None, timeout=None):
                posted['post_url'] = url
                posted['post_headers'] = dict(headers or {})
                posted['post_json'] = dict(json or {})
                return _FakeResp(200, {'ok': True, 'status': 'acquired', 'target': 'radeon'})

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(desktop.requests, 'Session', _FakeSession):
                res = desktop._call_running_gateway_acquire(
                    {'host': '127.0.0.1', 'port': 18990},
                    {'min_vram_gb': 24},
                    Path(tmp),
                )

        assert res is not None
        self.assertTrue(res['ok'])
        self.assertFalse(posted['trust_env'])
        self.assertEqual(posted['get_url'], 'http://127.0.0.1:18990/api/state')
        self.assertEqual(posted['post_url'], 'http://127.0.0.1:18990/api/compute/acquire')
        self.assertEqual(posted['post_headers'].get('X-Workbench-Token'), 'csrf-xyz')
        self.assertEqual(posted['post_headers'].get('Origin'), 'http://127.0.0.1:18990')
        self.assertEqual(posted['post_json'], {'min_vram_gb': 24})


class Wave3M3DocsCoverageTests(unittest.TestCase):
    def test_skill_and_readmes_document_v04_m3_capabilities_and_guardrails(self):
        skill = (ROOT / 'aetherhub_assets' / 'skill' / 'SKILL.md').read_text(encoding='utf8')
        readme_en = (ROOT / 'README.md').read_text(encoding='utf8')
        readme_zh = (ROOT / 'README_ZH.md').read_text(encoding='utf8')

        for name, text in [('SKILL.md', skill), ('README.md', readme_en), ('README_ZH.md', readme_zh)]:
            self.assertIn('aetherhub_compute_acquire', text, name)
            self.assertIn('aetherhub acquire', text, name)
            self.assertIn('AETHERHUB_PRECISION_TIER', text, name)
            self.assertIn('AETHERHUB_MCP_ALLOW_PAID=1', text, name)
            self.assertIn('Warm Lease v2', text, name)
            # Keep existing wave2 doc transparency assertions satisfied
            self.assertIn('AccessToken', text, name)
            self.assertIn('drive.file', text, name)
            self.assertIn('resources.admin:*', text, name)

        for tier in ('bf16_full', 'bf16_offload', 'fp8_layerwise', 'low_vram'):
            self.assertIn(tier, skill)
        self.assertIn('Auth Concierge', readme_en)
        self.assertIn('Auth Concierge', readme_zh)


if __name__ == '__main__':
    unittest.main()
