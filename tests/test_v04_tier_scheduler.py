"""Tests for AetherHub v0.4 M3: Tier-Adaptive Scheduler, Control/Data Plane Acquire, and Leases/Acquire HTTP routes."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as app_mod
from bootstrap import configuration
from compute import colab_acquire, colab_runtimes, tier_scheduler
from gateway import Attention

UNIFIED_ACQUIRE_KEYS = frozenset({
    'ok',
    'status',
    'target',
    'provider',
    'endpoint',
    'account',
    'accelerator',
    'vram_gb',
    'ram_gb',
    'precision_tier',
    'lease',
    'churn_risk',
    'candidates_checked',
    'colab_url',
    'recommended_account',
    'next_step',
})


class _FakeClock:
    def __init__(self, start: float = 1_760_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


def _make_registry(
    tmp_dir: Path,
    clock: _FakeClock,
    runtimes_box: list[list[dict]],
    *,
    config_extra: dict | None = None,
):
    """Build an isolated ColabRuntimeRegistry with scripted scan frames and call recording."""
    calls: list[tuple[str, dict]] = []
    scan_idx = [0]

    def fake_runner(mode: str, payload: dict) -> dict:
        calls.append((mode, dict(payload)))
        if mode == 'scan':
            idx = min(scan_idx[0], len(runtimes_box) - 1)
            scan_idx[0] += 1
            cur_runtimes = [dict(r) for r in runtimes_box[idx]]
            accs = sorted({r['account'] for r in cur_runtimes if r.get('account')})
            return {
                'ok': True,
                'accounts_scanned': accs,
                'runtimes': cur_runtimes,
                'errors': [],
            }
        if mode == 'keepalive':
            return {'ok': True, 'status': 200, 'gone': False, 'endpoint': payload.get('endpoint')}
        if mode == 'unassign':
            return {'ok': True, 'released': True, 'endpoint': payload.get('endpoint')}
        raise AssertionError(f'Unexpected helper mode: {mode}')

    cfg = configuration(tmp_dir)
    if config_extra:
        cfg.update(config_extra)
    reg = colab_runtimes.ColabRuntimeRegistry(
        cfg,
        root=tmp_dir,
        runner_fn=fake_runner,
        clock_fn=clock,
    )
    return cfg, reg, calls


class PrecisionTierTests(unittest.TestCase):
    def test_precision_tier_boundaries(self):
        self.assertEqual(tier_scheduler.precision_tier_for_vram(192), 'bf16_full')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(96), 'bf16_full')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(80), 'bf16_full')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(75), 'bf16_full')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(74.9), 'bf16_offload')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(48), 'bf16_offload')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(40), 'bf16_offload')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(36), 'bf16_offload')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(35.9), 'fp8_layerwise')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(30), 'fp8_layerwise')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(24), 'fp8_layerwise')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(20), 'fp8_layerwise')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(19.9), 'low_vram')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(15), 'low_vram')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(0), 'low_vram')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(-5), 'low_vram')
        self.assertEqual(tier_scheduler.precision_tier_for_vram(math.nan), 'low_vram')


class TierSchedulerTests(unittest.TestCase):
    def test_free_first_priority_order_and_allow_paid_false_blocks_paid_tier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            cfg, reg, _ = _make_registry(root, clock, [[]])

            status = {
                'platforms': {
                    'local-gpu': {
                        'login': 'ready',
                        'runtime': 'running',
                        'vram_gib': 24,
                        'system_ram_gib': 64,
                        'gpus': [{'name': 'NVIDIA RTX 4090', 'total_mib': 24576}],
                    },
                    'modelscope-amd': {'login': 'ready', 'runtime': 'stopped'},
                    'radeon': {'login': 'ready', 'runtime': 'stopped'},
                    'kaggle': {'login': 'ready', 'runtime': 'stopped'},
                    'modelscope-nvidia': {'login': 'ready', 'runtime': 'stopped'},
                    'colab-t4': {'login': 'ready', 'runtime': 'not_running'},
                    'colab-a100': {
                        'login': 'ready',
                        'runtime': 'not_running',
                        'accounts': [
                            {
                                'id': 'token.pro1.json',
                                'label': 'pro1',
                                'login': 'ready',
                                'balance': 95.0,
                                'tier': 'paid',
                                'plan': 'pro_plus',
                                'enabled': True,
                                'eligible_gpus': ['G4', 'H100', 'A100', 'L4', 'T4'],
                            }
                        ],
                    },
                },
                'ssh_machines': [
                    {
                        'id': 'ssh-lab1',
                        'alias': 'lab1',
                        'ram_gb': 128,
                        'devices': [{'name': 'RTX 3090', 'total': 24576, 'free': 24000}],
                    }
                ],
            }

            # 1) allow_paid=False -> ZERO paid Colab candidates; local > ssh > modelscope-amd > radeon > kaggle > ms-nvidia
            ranked = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                allow_paid=False,
            )
            self.assertTrue(ranked['ok'])
            self.assertEqual(ranked['selected']['provider'], 'local-gpu')
            self.assertTrue(all(not c['is_paid'] for c in ranked['candidates']))
            providers_order = [c['provider'] for c in ranked['candidates']]
            self.assertEqual(
                providers_order,
                ['local-gpu', 'ssh', 'modelscope-amd', 'radeon', 'kaggle', 'modelscope-nvidia'],
            )
            self.assertTrue(any(b['code'] == 'paid_blocked' for b in ranked['blocked_reasons']))

            # 2) Even when allow_paid=True without a paid-first ladder, free pool STILL beats paid Colab!
            ranked_paid_allowed = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                allow_paid=True,
            )
            self.assertEqual(ranked_paid_allowed['selected']['provider'], 'local-gpu')
            paid_cands = [c for c in ranked_paid_allowed['candidates'] if c['is_paid']]
            free_cands = [c for c in ranked_paid_allowed['candidates'] if not c['is_paid']]
            self.assertTrue(paid_cands)
            self.assertGreater(min(c['score'] for c in free_cands), max(c['score'] for c in paid_cands))

    def test_paid_blocked_when_only_paid_colab_satisfies_vram(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            cfg, reg, _ = _make_registry(root, clock, [[]])
            status = {
                'platforms': {
                    'local-gpu': {'login': 'unconfigured', 'vram_gib': 0, 'gpus': []},
                    'radeon': {'login': 'unconfigured', 'runtime': 'stopped'},
                    'modelscope-amd': {'login': 'unconfigured', 'runtime': 'stopped'},
                    'colab-t4': {'login': 'ready', 'runtime': 'not_running'},
                    'colab-a100': {
                        'login': 'ready',
                        'runtime': 'not_running',
                        'accounts': [
                            {
                                'id': 'token.pro2.json',
                                'label': 'pro2',
                                'login': 'ready',
                                'balance': 80.0,
                                'tier': 'paid',
                                'enabled': True,
                                'eligible_gpus': ['H100', 'A100', 'L4', 'T4'],
                            }
                        ],
                    },
                },
            }

            res = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=40,
                allow_paid=False,
            )
            self.assertEqual(set(res.keys()), UNIFIED_ACQUIRE_KEYS)
            self.assertFalse(res['ok'])
            self.assertEqual(res['status'], 'paid_blocked')
            self.assertEqual(res['recommended_account'], 'pro2')
            self.assertIn('allow_paid', res['next_step'])

    def test_cooldown_account_skipped_to_healthy_account_and_all_cooldown_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            cfg, reg, _ = _make_registry(root, clock, [[]])

            # Put pro_hot into cooldown (3 cycles in 30m) even though it has the highest CCU balance (120)
            reg.record_churn_event('pro_hot', 'unassign', 'A100')
            clock.advance(60)
            reg.record_churn_event('pro_hot', 'unassign', 'A100')
            clock.advance(60)
            reg.record_churn_event('pro_hot', 'unassign', 'A100')
            self.assertEqual(reg.account_churn_status('pro_hot')['risk'], 'cooldown')

            status = {
                'platforms': {
                    'colab-a100': {
                        'login': 'ready',
                        'accounts': [
                            {
                                'id': 'token.pro_hot.json',
                                'label': 'pro_hot',
                                'login': 'ready',
                                'balance': 120.0,
                                'tier': 'paid',
                                'enabled': True,
                                'eligible_gpus': ['H100', 'A100', 'L4'],
                            },
                            {
                                'id': 'token.pro_cool.json',
                                'label': 'pro_cool',
                                'login': 'ready',
                                'balance': 45.0,
                                'tier': 'paid',
                                'enabled': True,
                                'eligible_gpus': ['H100', 'A100', 'L4'],
                            },
                        ],
                    }
                }
            }

            # 1) Automatic failover from pro_hot (cooldown) to pro_cool (normal)
            ranked = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=40,
                allow_paid=True,
            )
            self.assertTrue(ranked['ok'])
            self.assertEqual(ranked['selected']['account'], 'token.pro_cool.json')
            self.assertEqual(ranked['selected']['churn_risk'], 'normal')
            self.assertTrue(
                any(
                    b['code'] == 'cooldown_blocked' and b['account'] == 'token.pro_hot.json'
                    for b in ranked['blocked_reasons']
                )
            )
            self.assertEqual(ranked['churn_summary']['token.pro_hot.json']['churn_risk'], 'cooldown')

            # 2) Now also put pro_cool into cooldown -> all accounts blocked -> status='cooldown_blocked'
            reg.record_churn_event('pro_cool', 'unassign', 'A100')
            clock.advance(30)
            reg.record_churn_event('pro_cool', 'unassign', 'A100')
            clock.advance(30)
            reg.record_churn_event('pro_cool', 'unassign', 'A100')

            blocked_res = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=40,
                allow_paid=True,
                ignore_churn_guard=False,
            )
            self.assertEqual(set(blocked_res.keys()), UNIFIED_ACQUIRE_KEYS)
            self.assertFalse(blocked_res['ok'])
            self.assertEqual(blocked_res['status'], 'cooldown_blocked')
            self.assertEqual(blocked_res['churn_risk'], 'cooldown')

            # 3) Explicit ignore_churn_guard=True bypasses cooldown -> picks highest balance pro_hot -> browser_acquire_required
            override_res = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=40,
                allow_paid=True,
                ignore_churn_guard=True,
            )
            self.assertFalse(override_res['ok'])
            self.assertEqual(override_res['status'], 'browser_acquire_required')
            self.assertEqual(override_res['recommended_account'], 'pro_hot')
            self.assertEqual(override_res['churn_risk'], 'cooldown')
            self.assertEqual(override_res['colab_url'], colab_acquire.COLAB_CREATE_URL)

    def test_multi_account_ccu_balance_ranking_and_min_ccu_floor_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            cfg, reg, _ = _make_registry(
                root,
                clock,
                [[]],
                config_extra={'colab_settings': {'min_ccu_floor': 5.0, 'gpu_order': ['H100', 'A100', 'L4']}},
            )
            status = {
                'platforms': {
                    'colab-a100': {
                        'login': 'ready',
                        'accounts': [
                            {'id': 'token.low.json', 'label': 'low', 'login': 'ready', 'balance': 4.5, 'enabled': True, 'eligible_gpus': ['H100', 'A100']},
                            {'id': 'token.mid.json', 'label': 'mid', 'login': 'ready', 'balance': 25.0, 'enabled': True, 'eligible_gpus': ['H100', 'A100']},
                            {'id': 'token.rich.json', 'label': 'rich', 'login': 'ready', 'balance': 140.0, 'enabled': True, 'eligible_gpus': ['H100', 'A100']},
                        ],
                    }
                }
            }

            ranked = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=40,
                allow_paid=True,
                ladder=['A100-40G'],
            )
            self.assertTrue(ranked['ok'])
            self.assertEqual([c['account_label'] for c in ranked['candidates']], ['rich', 'mid'])
            self.assertTrue(
                any(b['code'] == 'ccu_floor_blocked' and b['account'] == 'token.low.json' for b in ranked['blocked_reasons'])
            )

            # Pinning the low-CCU account must be blocked by min_ccu_floor
            low_res = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=40,
                allow_paid=True,
                account='low',
            )
            self.assertFalse(low_res['ok'])
            self.assertEqual(low_res['status'], 'unavailable')
            self.assertIn('min_ccu_floor', low_res['next_step'])

    def test_custom_ladder_min_ram_and_exclude_accelerators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            cfg, reg, _ = _make_registry(root, clock, [[]])
            status = {
                'platforms': {
                    'radeon': {'login': 'ready', 'runtime': 'stopped'},
                    'kaggle': {'login': 'ready', 'runtime': 'stopped'},
                    'modelscope-nvidia': {'login': 'ready', 'runtime': 'stopped'},
                    'colab-t4': {'login': 'ready', 'runtime': 'not_running'},
                    'colab-a100': {
                        'login': 'ready',
                        'accounts': [
                            {
                                'id': 'token.pro1.json',
                                'label': 'pro1',
                                'login': 'ready',
                                'balance': 90.0,
                                'enabled': True,
                                'eligible_gpus': ['H100', 'A100', 'G4', 'L4', 'T4'],
                            }
                        ],
                    },
                }
            }

            arch_ladder = ['warm', 'H100', 'A100-80G', 'G4-96G', 'radeon-48g', 'A100-40G', 'L4-24G']

            # 1) allow_paid=False skips H100/A100-80G/G4-96G and selects radeon-48g (48G VRAM, 55G RAM >= 48G)
            r_free = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                min_ram_gb=48,
                allow_paid=False,
                exclude_accelerators=['T4'],
                ladder=arch_ladder,
            )
            self.assertTrue(r_free['ok'])
            self.assertEqual(r_free['selected']['provider'], 'radeon')
            self.assertEqual(r_free['selected']['vram_gb'], 48)
            self.assertEqual(r_free['selected']['precision_tier'], 'bf16_offload')

            # 2) allow_paid=True honors exact ladder order -> H100 beats radeon-48g
            r_paid = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                min_ram_gb=48,
                allow_paid=True,
                exclude_accelerators=['T4'],
                ladder=arch_ladder,
            )
            self.assertTrue(r_paid['ok'])
            self.assertEqual(r_paid['selected']['accelerator'], 'H100')
            self.assertEqual(r_paid['selected']['precision_tier'], 'bf16_full')

            # 3) exclude_accelerators=['T4'] blocks BOTH colab-t4 and kaggle (dual T4), leaving modelscope-nvidia & radeon
            r_no_t4 = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=15,
                allow_paid=False,
                exclude_accelerators=['T4'],
            )
            kept_providers = {c['provider'] for c in r_no_t4['candidates']}
            self.assertNotIn('colab-t4', kept_providers)
            self.assertNotIn('kaggle', kept_providers)
            self.assertIn('radeon', kept_providers)
            self.assertIn('modelscope-nvidia', kept_providers)

            # 4) exclude_accelerators=['A100-40G'] excludes A100-40G while keeping A100-80G
            r_a100_split = tier_scheduler.rank_compute_candidates(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=40,
                allow_paid=True,
                exclude_accelerators=['A100-40G'],
                ladder=['A100-40G', 'A100-80G'],
            )
            self.assertTrue(r_a100_split['ok'])
            self.assertEqual(r_a100_split['selected']['accelerator'], 'A100-80G')


class AcquireControlPlaneAndDataPlaneTests(unittest.TestCase):
    def test_tier0_warm_reuse_and_owner_project_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            warm_rt = {
                'account': 'token.pro2.json',
                'endpoint': 'm-s-warm-a100',
                'runtime_id': 'rid-warm-1',
                'accelerator': 'A100',
                'ccu_balance': 70.0,
            }
            cfg, reg, _ = _make_registry(root, clock, [[warm_rt]])
            status = {'platforms': {}}

            # First acquire with owner_project='proj-alpha' adopts the warm A100 (status='reused_warm')
            res1 = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                allow_paid=True,
                sliding_idle_minutes=25,
                hard_ttl_minutes=95,
                owner_project='proj-alpha',
            )
            self.assertEqual(set(res1.keys()), UNIFIED_ACQUIRE_KEYS)
            self.assertTrue(res1['ok'])
            self.assertEqual(res1['status'], 'reused_warm')
            self.assertEqual(res1['endpoint'], 'm-s-warm-a100')
            self.assertEqual(res1['precision_tier'], 'bf16_offload')
            self.assertEqual(res1['lease']['owner_project'], 'proj-alpha')
            self.assertEqual(res1['lease']['idle_release_sec'], 1500)
            self.assertEqual(res1['lease']['sliding_idle_sec'], 1500)

            # Same project ('proj-alpha') reuses the same warm A100 seamlessly even if account enters cooldown!
            reg.record_churn_event('pro2', 'unassign', 'A100')
            reg.record_churn_event('pro2', 'unassign', 'A100')
            reg.record_churn_event('pro2', 'unassign', 'A100')
            res_same = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                allow_paid=True,
                owner_project='proj-alpha',
            )
            self.assertTrue(res_same['ok'])
            self.assertEqual(res_same['status'], 'reused_warm')
            self.assertEqual(res_same['endpoint'], 'm-s-warm-a100')

            # Different project ('proj-beta') MUST NOT hijack proj-alpha's warm A100!
            res_other = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                allow_paid=True,
                owner_project='proj-beta',
            )
            self.assertFalse(res_other['ok'])
            self.assertNotEqual(res_other['endpoint'], 'm-s-warm-a100')
            self.assertTrue(
                any(
                    c.get('code') == 'owner_project_conflict'
                    for c in res_other['candidates_checked']
                )
            )

            # Anonymous caller (owner_project='') also MUST NOT steal proj-alpha's exclusive warm runtime!
            res_anon = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                allow_paid=True,
                owner_project='',
            )
            self.assertFalse(res_anon['ok'])
            self.assertNotEqual(res_anon['endpoint'], 'm-s-warm-a100')

    def test_cdp_url_loopback_ssrf_guard(self):
        # Valid loopback URLs normalize cleanly
        self.assertEqual(colab_acquire.validate_cdp_url('http://127.0.0.1:9222'), 'http://127.0.0.1:9222')
        self.assertEqual(colab_acquire.validate_cdp_url('http://localhost:9222/json/version'), 'http://localhost:9222')
        self.assertEqual(colab_acquire.validate_cdp_url(''), '')

        # Non-loopback / SSRF / credential / non-HTTP URLs MUST raise Attention
        for bad_url in (
            'http://169.254.169.254/latest/meta-data',
            'http://evil.example.com:9222',
            'http://10.0.0.1:9222',
            'http://192.168.1.5:9222',
            'http://127.0.0.1.evil.com:9222',
            'http://0.0.0.0:9222',
            'file:///etc/passwd',
            'ws://127.0.0.1:9222/devtools/browser',
            'http://user:pass@127.0.0.1:9222',
        ):
            with self.subTest(bad_url=bad_url), self.assertRaises(Attention):
                colab_acquire.validate_cdp_url(bad_url)

    def test_tier1_cdp_capture_adopts_new_runtime_and_graceful_browser_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            # Scan 1 (initial Tier 0): empty; Scan 2 (CDP poll 1): empty; Scan 3 (CDP poll 2): new H100 appears!
            new_h100 = {
                'account': 'token.pro2.json',
                'endpoint': 'm-s-cdp-h100',
                'runtime_id': 'rid-cdp-99',
                'accelerator': 'H100',
                'ccu_balance': 88.0,
            }
            cfg, reg, calls = _make_registry(root, clock, [[], [], [new_h100]])
            status = {
                'platforms': {
                    'colab-a100': {
                        'login': 'ready',
                        'accounts': [
                            {
                                'id': 'token.pro2.json',
                                'label': 'pro2',
                                'login': 'ready',
                                'balance': 88.0,
                                'enabled': True,
                                'eligible_gpus': ['H100', 'A100'],
                            }
                        ],
                    }
                }
            }

            probed_urls: list[str] = []

            def fake_cdp_probe(url: str) -> dict:
                probed_urls.append(url)
                return {'ok': True, 'browser': 'Chrome/132.0', 'colab_tabs': []}

            res = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=80,
                allow_paid=True,
                cdp_url='http://127.0.0.1:9222',
                sliding_idle_minutes=15,
                hard_ttl_minutes=90,
                owner_project='batch-v1',
                cdp_probe_fn=fake_cdp_probe,
                sleep_fn=lambda _s: None,
                cdp_poll_timeout_sec=5.0,
                cdp_poll_interval_sec=0.05,
            )
            self.assertEqual(set(res.keys()), UNIFIED_ACQUIRE_KEYS)
            self.assertEqual(probed_urls, ['http://127.0.0.1:9222'])
            self.assertTrue(res['ok'])
            self.assertEqual(res['status'], 'acquired')
            self.assertEqual(res['endpoint'], 'm-s-cdp-h100')
            self.assertEqual(res['accelerator'], 'H100')
            self.assertEqual(res['vram_gb'], 80)
            self.assertEqual(res['precision_tier'], 'bf16_full')
            self.assertEqual(res['lease']['owner_project'], 'batch-v1')
            # Verify no CLI assign() was ever attempted (only scan + keepalive on adopt)
            self.assertTrue(all(mode in {'scan', 'keepalive'} for mode, _ in calls))

        # Unreachable CDP degrades gracefully to browser_acquire_required without raising
        with tempfile.TemporaryDirectory() as tmp2:
            root2 = Path(tmp2)
            clock2 = _FakeClock()
            cfg2, reg2, _ = _make_registry(root2, clock2, [[]])
            res_fb = colab_acquire.acquire_compute(
                cfg2,
                registry=reg2,
                compute_status=status,
                min_vram_gb=80,
                allow_paid=True,
                cdp_url='http://localhost:9333',
                cdp_probe_fn=lambda _u: {'ok': False, 'reason': 'ConnectionError'},
            )
            self.assertEqual(set(res_fb.keys()), UNIFIED_ACQUIRE_KEYS)
            self.assertFalse(res_fb['ok'])
            self.assertEqual(res_fb['status'], 'browser_acquire_required')
            self.assertEqual(res_fb['colab_url'], colab_acquire.COLAB_CREATE_URL)
            self.assertEqual(res_fb['recommended_account'], 'pro2')
            self.assertIn('ConnectionError', res_fb['next_step'])

    def test_probe_cdp_http_succeeds_on_loopback_and_blocks_redirects(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import json as _json
        import threading

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/json/version':
                    body = _json.dumps({'Browser': 'Chrome/132.0', 'webSocketDebuggerUrl': 'ws://127.0.0.1/dev'}).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == '/json/list':
                    body = _json.dumps([{'id': 'tab1', 'title': 'Colab', 'url': 'https://colab.research.google.com/drive/1'}]).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        class _RedirectHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(302)
                self.send_header('Location', 'http://169.254.169.254/latest/meta-data')
                self.end_headers()

            def log_message(self, format, *args):
                pass

        srv_ok = ThreadingHTTPServer(('127.0.0.1', 0), _Handler)
        t_ok = threading.Thread(target=srv_ok.serve_forever, daemon=True)
        t_ok.start()
        srv_redir = ThreadingHTTPServer(('127.0.0.1', 0), _RedirectHandler)
        t_redir = threading.Thread(target=srv_redir.serve_forever, daemon=True)
        t_redir.start()
        try:
            ok_res = colab_acquire._probe_cdp_http(f'http://127.0.0.1:{srv_ok.server_port}')
            self.assertTrue(ok_res['ok'])
            self.assertEqual(ok_res['browser'], 'Chrome/132.0')
            self.assertEqual(len(ok_res['colab_tabs']), 1)

            redir_res = colab_acquire._probe_cdp_http(f'http://127.0.0.1:{srv_redir.server_port}')
            self.assertFalse(redir_res['ok'])
            self.assertEqual(redir_res['reason'], 'http_302')
        finally:
            srv_ok.shutdown()
            srv_ok.server_close()
            srv_redir.shutdown()
            srv_redir.server_close()

    def test_free_warm_t4_reusable_with_allow_paid_false_and_prefer_warm_false_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            warm_t4 = {
                'account': 'token.free1.json',
                'endpoint': 'm-s-warm-t4',
                'runtime_id': 'rid-t4-1',
                'accelerator': 'T4',
                'ccu_balance': 0.0,
            }
            cfg, reg, _ = _make_registry(root, clock, [[warm_t4]])
            status = {
                'platforms': {
                    'radeon': {'login': 'ready', 'runtime': 'stopped'},
                }
            }

            # 1) prefer_warm=True + allow_paid=False reuses free warm T4 (15G)
            r_warm = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=15,
                prefer_warm=True,
                allow_paid=False,
            )
            self.assertTrue(r_warm['ok'])
            self.assertEqual(r_warm['status'], 'reused_warm')
            self.assertEqual(r_warm['endpoint'], 'm-s-warm-t4')
            self.assertEqual(r_warm['provider'], 'colab-t4')
            self.assertEqual(r_warm['precision_tier'], 'low_vram')

            # 2) prefer_warm=False skips warm T4 and acquires radeon 48G instead
            r_cold = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=15,
                prefer_warm=False,
                allow_paid=False,
            )
            self.assertTrue(r_cold['ok'])
            self.assertEqual(r_cold['status'], 'acquired')
            self.assertEqual(r_cold['provider'], 'radeon')

    def test_tier2_free_pool_direct_acquisition(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            cfg, reg, _ = _make_registry(root, clock, [[]])
            status = {
                'platforms': {
                    'radeon': {'login': 'ready', 'runtime': 'stopped'},
                    'modelscope-nvidia': {'login': 'ready', 'runtime': 'stopped'},
                }
            }
            res = colab_acquire.acquire_compute(
                cfg,
                registry=reg,
                compute_status=status,
                min_vram_gb=24,
                allow_paid=False,
            )
            self.assertEqual(set(res.keys()), UNIFIED_ACQUIRE_KEYS)
            self.assertTrue(res['ok'])
            self.assertEqual(res['status'], 'acquired')
            self.assertEqual(res['target'], 'radeon')
            self.assertEqual(res['provider'], 'radeon')
            self.assertEqual(res['vram_gb'], 48)
            self.assertEqual(res['precision_tier'], 'bf16_offload')


class AcquireAndLeasesHttpRouteTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._clock = _FakeClock()
        self._cfg = configuration(self._root)
        self._cfg['port'] = 18090
        self._app = app_mod.create_app(self._cfg)

        self._helper_calls: list[tuple[str, dict]] = []
        self._runtimes_list: list[dict] = [
            {
                'account': 'token.pro2.json',
                'endpoint': 'm-s-http-a100',
                'runtime_id': 'rid-http-1',
                'accelerator': 'A100',
                'ccu_balance': 75.0,
            }
        ]

        def fake_runner(mode: str, payload: dict) -> dict:
            self._helper_calls.append((mode, dict(payload)))
            if mode == 'scan':
                return {
                    'ok': True,
                    'accounts_scanned': ['token.pro2.json'],
                    'runtimes': [dict(r) for r in self._runtimes_list],
                    'errors': [],
                }
            if mode == 'keepalive':
                return {'ok': True, 'status': 200, 'gone': False, 'endpoint': payload.get('endpoint')}
            if mode == 'unassign':
                return {'ok': True, 'released': True, 'endpoint': payload.get('endpoint')}
            return {'ok': True}

        reg = self._app[app_mod.COLAB_REGISTRY_KEY]
        reg._runner_fn = fake_runner
        reg._clock = self._clock
        return self._app

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def _api_headers(self) -> dict[str, str]:
        base = {'Host': '127.0.0.1:18090'}
        st = await (await self.client.get('/api/state', headers=base)).json()
        return {
            'Host': '127.0.0.1:18090',
            'Origin': 'http://127.0.0.1:18090',
            'X-Workbench-Token': st['csrf'],
        }

    async def test_post_compute_acquire_and_get_colab_leases_zero_blocking(self):
        hdr = await self._api_headers()
        reg = self._app[app_mod.COLAB_REGISTRY_KEY]

        # 1) POST /api/compute/acquire with allow_paid=False rejects paid warm A100 -> paid_blocked
        with mock.patch('compute.local.inspect_local', return_value={'login': 'unconfigured', 'vram_gib': 0, 'gpus': []}):
            r_blocked = await self.client.post(
                '/api/compute/acquire',
                headers=hdr,
                json={'min_vram_gb': 24, 'allow_paid': False},
            )
            self.assertEqual(r_blocked.status, 200)
            d_blocked = await r_blocked.json()
            self.assertEqual(set(d_blocked.keys()), UNIFIED_ACQUIRE_KEYS)
            self.assertFalse(d_blocked['ok'])
            self.assertEqual(d_blocked['status'], 'paid_blocked')

            # 2) POST /api/compute/acquire with allow_paid=True reuses warm A100 and sets dual countdown lease
            r_warm = await self.client.post(
                '/api/compute/acquire',
                headers=hdr,
                json={
                    'min_vram_gb': 24,
                    'allow_paid': True,
                    'sliding_idle_minutes': 20,
                    'hard_ttl_minutes': 100,
                    'owner_project': 'studio-http',
                },
            )
            self.assertEqual(r_warm.status, 200)
            d_warm = await r_warm.json()
            self.assertTrue(d_warm['ok'])
            self.assertEqual(d_warm['status'], 'reused_warm')
            self.assertEqual(d_warm['endpoint'], 'm-s-http-a100')
            self.assertEqual(d_warm['lease']['owner_project'], 'studio-http')

            # 3) SSRF cdp_url rejected cleanly with Attention (HTTP 409)
            r_ssrf = await self.client.post(
                '/api/compute/acquire',
                headers=hdr,
                json={'min_vram_gb': 24, 'allow_paid': True, 'cdp_url': 'http://169.254.169.254/latest/meta-data'},
            )
            self.assertEqual(r_ssrf.status, 409)
            d_ssrf = await r_ssrf.json()
            self.assertIn('回环', d_ssrf.get('error', ''))

        # Record churn events on two accounts to verify elevated & cooldown reporting on GET /api/colab/leases
        reg.record_churn_event('pro2', 'unassign', 'A100')
        self._clock.advance(60)
        reg.record_churn_event('pro2', 'unassign', 'A100')

        reg.record_churn_event('pro3', 'unassign', 'H100')
        self._clock.advance(60)
        reg.record_churn_event('pro3', 'unassign', 'H100')
        self._clock.advance(60)
        reg.record_churn_event('pro3', 'unassign', 'H100')

        # 4) GET /api/colab/leases MUST be zero-blocking (ZERO calls to helper/subprocess!)
        calls_before = len(self._helper_calls)
        r_leases = await self.client.get('/api/colab/leases', headers={'Host': '127.0.0.1:18090'})
        self.assertEqual(r_leases.status, 200)
        self.assertEqual(len(self._helper_calls), calls_before, 'GET /api/colab/leases must not invoke Colab helper')

        data = await r_leases.json()
        self.assertTrue(data['ok'])
        self.assertEqual(len(data['leases']), 1)
        lease = data['leases'][0]
        for req_key in (
            'endpoint',
            'account',
            'accelerator',
            'owner_project',
            'sliding_idle_remaining_sec',
            'hard_ttl_remaining_sec',
            'expires_in_sec',
            'auto_unassign',
        ):
            self.assertIn(req_key, lease)
        self.assertEqual(lease['endpoint'], 'm-s-http-a100')
        self.assertEqual(lease['owner_project'], 'studio-http')
        self.assertGreater(lease['sliding_idle_remaining_sec'], 900)
        self.assertGreater(lease['hard_ttl_remaining_sec'], 5500)
        self.assertEqual(lease['expires_in_sec'], lease['sliding_idle_remaining_sec'])
        self.assertTrue(lease['auto_unassign'])

        churn_map = data['churn_by_account']
        self.assertIn('token.pro2.json', churn_map)
        self.assertEqual(churn_map['token.pro2.json']['churn_risk'], 'elevated')
        self.assertEqual(churn_map['token.pro2.json']['recent_cycles'], 2)
        self.assertEqual(churn_map['token.pro2.json']['cooldown_remaining_sec'], 0)

        self.assertIn('token.pro3.json', churn_map)
        self.assertEqual(churn_map['token.pro3.json']['churn_risk'], 'cooldown')
        self.assertEqual(churn_map['token.pro3.json']['recent_cycles'], 3)
        self.assertGreater(churn_map['token.pro3.json']['cooldown_remaining_sec'], 1200)


if __name__ == '__main__':
    unittest.main()
