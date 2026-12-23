"""Unit tests for GGUF binary header parser, exact KV estimator, deployment planner, and /api/deploy/plan."""
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import deployment_planner
import hf_hub


def _gguf_str(text: str) -> bytes:
    raw = text.encode('utf8')
    return struct.pack('<Q', len(raw)) + raw


def _build_synthetic_gguf_header() -> bytes:
    # Build a valid GGUF v3 header with a large skipped tokenizer array in the middle.
    kvs = []
    # general.architecture = "qwen3moe"
    kvs.append(_gguf_str('general.architecture') + struct.pack('<I', 8) + _gguf_str('qwen3moe'))
    # tokenizer.ggml.tokens = string array of 32 items (must be skipped cleanly)
    arr = struct.pack('<IQ', 8, 32) + b''.join(_gguf_str(f'tok_{i}') for i in range(32))
    kvs.append(_gguf_str('tokenizer.ggml.tokens') + struct.pack('<I', 9) + arr)
    # qwen3moe.block_count = 48
    kvs.append(_gguf_str('qwen3moe.block_count') + struct.pack('<II', 4, 48))
    # qwen3moe.attention.head_count = 32
    kvs.append(_gguf_str('qwen3moe.attention.head_count') + struct.pack('<II', 4, 32))
    # qwen3moe.attention.head_count_kv = 4
    kvs.append(_gguf_str('qwen3moe.attention.head_count_kv') + struct.pack('<II', 4, 4))
    # qwen3moe.attention.key_length = 128
    kvs.append(_gguf_str('qwen3moe.attention.key_length') + struct.pack('<II', 4, 128))
    # qwen3moe.expert_count = 128
    kvs.append(_gguf_str('qwen3moe.expert_count') + struct.pack('<II', 4, 128))
    # qwen3moe.expert_used_count = 8
    kvs.append(_gguf_str('qwen3moe.expert_used_count') + struct.pack('<II', 4, 8))
    # qwen3moe.context_length = 131072
    kvs.append(_gguf_str('qwen3moe.context_length') + struct.pack('<II', 4, 131072))

    header = b'GGUF' + struct.pack('<IQQ', 3, 0, len(kvs)) + b''.join(kvs)
    return header


class DeploymentPlannerTests(unittest.TestCase):
    def test_parse_gguf_header_skips_tokenizer_array_and_extracts_exact_kv(self):
        raw = _build_synthetic_gguf_header()
        meta = deployment_planner.parse_gguf_header(raw)
        self.assertEqual(meta['general.architecture'], 'qwen3moe')
        self.assertEqual(meta['qwen3moe.block_count'], 48)
        self.assertEqual(meta['qwen3moe.attention.head_count_kv'], 4)
        self.assertEqual(meta['qwen3moe.expert_count'], 128)

        spec = deployment_planner.extract_architecture_spec(gguf_header_bytes=raw, params_b=30.0)
        self.assertTrue(spec['exact'])
        self.assertTrue(spec['is_moe'])
        self.assertEqual(spec['block_count'], 48)
        self.assertEqual(spec['head_count_kv'], 4)
        self.assertEqual(spec['head_dim'], 128)
        # 2 * 48 * 4 * 128 * 32768 * 1.0625 / 1024^3 = 1.59 GiB (much smaller than naive 5.8 GiB)
        est = deployment_planner.estimate_memory_budget(18.0, 32768, spec, kv_type='q8_0', params_b=30.0)
        self.assertTrue(est['exact_kv'])
        self.assertAlmostEqual(est['kv_gib'], 1.59, delta=0.05)

    def test_plan_deployment_prefers_running_right_sized_gpu_and_supports_moe_offload(self):
        arch_moe = deployment_planner.extract_architecture_spec(
            gguf_header_bytes=_build_synthetic_gguf_header(), params_b=30.0,
        )
        files = [
            {'filename': 'm-Q4_K_M.gguf', 'quant': 'Q4_K_M', 'download_gib': 18.5, 'params': 30.0, 'min_vram_gib': 22},
            {'filename': 'm-Q6_K.gguf', 'quant': 'Q6_K', 'download_gib': 25.0, 'params': 30.0, 'min_vram_gib': 29},
            {'filename': 'm-Q8_0.gguf', 'quant': 'Q8_0', 'download_gib': 32.0, 'params': 30.0, 'min_vram_gib': 37},
        ]
        providers = [
            {'id': 'local-gpu', 'name': '本机 GPU', 'vram_gib': 8},
            {'id': 'colab-t4', 'name': 'Colab T4', 'vram_gib': 15},
            {'id': 'modelscope-nvidia', 'name': '魔搭 NVIDIA 24G', 'vram_gib': 24},
            {'id': 'radeon', 'name': 'Radeon Cloud 48G', 'vram_gib': 48},
            {'id': 'modelscope-amd', 'name': '魔搭 AMD 192G', 'vram_gib': 192},
        ]
        snaps = {
            'radeon': {'login': 'ready', 'runtime': 'running'},
            'modelscope-nvidia': {'login': 'ready', 'runtime': 'stopped'},
            'modelscope-amd': {'login': 'unconfigured', 'runtime': 'unknown'},
        }
        plan = deployment_planner.plan_deployment(
            files=files,
            arch_spec=arch_moe,
            providers_catalog=providers,
            platform_snapshots=snaps,
            local_snapshot={'vram_gib': 8},
        )
        self.assertIsNotNone(plan['best'])
        # Running Radeon 48G should win and select Q6_K cleanly
        self.assertEqual(plan['best']['machine'], 'radeon')
        self.assertEqual(plan['best']['quant'], 'Q6_K')
        self.assertEqual(plan['best']['fit_grade'], 'ideal')

        # Now test when ONLY ModelScope 24G is available for a 29 GiB MoE model -> should select moe_cpu hybrid
        plan_hybrid = deployment_planner.plan_deployment(
            files=[{'filename': 'm-Q8_0.gguf', 'quant': 'Q8_0', 'download_gib': 29.0, 'params': 30.0, 'min_vram_gib': 34}],
            arch_spec=arch_moe,
            providers_catalog=[{'id': 'modelscope-nvidia', 'name': '魔搭 NVIDIA 24G', 'vram_gib': 24}],
            platform_snapshots={'modelscope-nvidia': {'login': 'ready', 'runtime': 'running'}},
        )
        self.assertIsNotNone(plan_hybrid['best'])
        self.assertEqual(plan_hybrid['best']['offload_mode'], 'moe_cpu')
        self.assertEqual(plan_hybrid['best']['fit_grade'], 'hybrid')

    def test_hf_parse_records_optional_mmproj_and_mtp_without_polluting_files(self):
        payload = {
            'sha': 'a' * 40,
            'gguf': {'architecture': 'qwen3', 'context_length': 65536},
            'siblings': [
                {'rfilename': 'Qwen3-VL-8B-Q4_K_M.gguf', 'lfs': {'size': 5 * 1024**3, 'sha256': '1' * 64}},
                {'rfilename': 'mmproj-F16.gguf', 'lfs': {'size': 800 * 1024**2, 'sha256': '2' * 64}},
                {'rfilename': 'MTP/mtp-Q8_0.gguf', 'lfs': {'size': 400 * 1024**2, 'sha256': '3' * 64}},
            ],
        }
        parsed = {'repository': 'owner/Qwen3-VL-8B-GGUF', 'preferred_file': None, 'source_platform': 'huggingface'}
        res = hf_hub._parse_gguf_payload(parsed, payload, 'official')
        self.assertEqual(len(res['files']), 1)
        self.assertEqual(res['skipped_aux'], 2)
        self.assertEqual(res['max_context'], 65536)
        self.assertEqual(res['arch']['architecture'], 'qwen3')
        self.assertEqual(len(res['aux_files']['mmproj']), 1)
        self.assertEqual(len(res['aux_files']['mtp']), 1)

    def test_plan_deployment_avoids_paid_colab_pro_for_small_model_when_free_fits(self):
        providers = [
            {'id': 'local-gpu', 'name': '本机 GPU', 'vram_gib': 8},
            {'id': 'colab-t4', 'name': 'Colab · 免费 T4 (15GB)', 'vram_gib': 15},
            {'id': 'modelscope-nvidia', 'name': '魔搭 · NVIDIA 24GB', 'vram_gib': 24},
            {'id': 'radeon', 'name': 'Radeon Cloud · 48GB', 'vram_gib': 48},
            {'id': 'colab-a100', 'name': 'Colab · 高显存 Pro (96GB)', 'vram_gib': 96},
        ]
        snaps = {
            'colab-a100': {'login': 'ready', 'runtime': 'running'},
            'colab-t4': {'login': 'ready', 'runtime': 'not_running'},
            'modelscope-nvidia': {'login': 'ready', 'runtime': 'stopped'},
            'radeon': {'login': 'ready', 'runtime': 'not_running'},
        }
        small_model = {
            'id': 'qwen4-heresy-q4',
            'quant': 'Q4_K_M',
            'download_gib': 2.52,
            'params': 4.0,
            'min_vram_gib': 7.0,
            'default_context': 8192,
        }
        plan = deployment_planner.plan_deployment(
            model_info=small_model,
            providers_catalog=providers,
            platform_snapshots=snaps,
            local_snapshot={'vram_gib': 8, 'ollama': {'running': False}, 'llama': {'running': False}},
        )
        self.assertIsNotNone(plan['best'])
        self.assertNotEqual(plan['best']['machine'], 'colab-a100')
        self.assertIn(plan['best']['machine'], {'colab-t4', 'modelscope-nvidia', 'radeon'})
        # Small model should cap default auto context at sweet-spot 32K rather than jumping to 128K.
        self.assertEqual(plan['best']['context'], 32768)
        self.assertIn('Q4_K_M', plan['best']['summary'])

        # A huge 65 GiB model where no free node fits should still select paid colab-a100 cleanly.
        huge_model = {
            'id': 'huge-70b-q6',
            'quant': 'Q6_K',
            'download_gib': 58.0,
            'params': 70.0,
            'min_vram_gib': 66.0,
        }
        plan_huge = deployment_planner.plan_deployment(
            model_info=huge_model,
            providers_catalog=providers,
            platform_snapshots=snaps,
            local_snapshot={'vram_gib': 8, 'ollama': {'running': False}, 'llama': {'running': False}},
        )
        self.assertIsNotNone(plan_huge['best'])
        self.assertEqual(plan_huge['best']['machine'], 'colab-a100')
        self.assertTrue(any('CU' in r for r in plan_huge['best']['reasons']))

    def test_hf_parse_filters_dflash_and_draft_aux_files(self):
        payload = {
            'sha': 'b' * 40,
            'gguf': {'architecture': 'qwen3moe', 'context_length': 131072},
            'siblings': [
                {'rfilename': 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', 'lfs': {'size': int(1.75 * 1024**3), 'sha256': '1' * 64}},
                {'rfilename': 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', 'lfs': {'size': int(15.7 * 1024**3), 'sha256': '2' * 64}},
                {'rfilename': 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf', 'lfs': {'size': int(1.9 * 1024**3), 'sha256': '3' * 64}},
            ],
        }
        parsed = {'repository': 'unsloth/Muse-Glimmer-1.5-30B-GGUF', 'preferred_file': None, 'source_platform': 'huggingface'}
        res = hf_hub._parse_gguf_payload(parsed, payload, 'official')
        self.assertEqual([f['filename'] for f in res['files']], ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'])
        self.assertEqual(len(res['aux_files']['mtp']), 1)
        self.assertEqual(res['aux_files']['mtp'][0]['filename'], 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf')
        self.assertEqual(len(res['aux_files']['mmproj']), 1)

    def test_colab_per_account_eligibility_and_strict_single_gpu(self):
        import types
        import colab_adapter
        import compute_status

        self.assertEqual(colab_adapter._filter_gpu_order(['A100'], 48, strict=True), ['A100'])
        fake_accels = [types.SimpleNamespace(name=n) for n in ('G4', 'A100', 'H100', 'L4')]
        kept, skipped = colab_adapter._filter_accels_for_account(fake_accels, ['T4', 'L4', 'A100'])
        self.assertEqual([a.name for a in kept], ['A100', 'L4'])
        self.assertEqual(skipped, ['G4', 'H100'])

        class _FakeResp:
            ok = True
            text = ")]}'\n" + '{"currentBalance": 120.5, "consumptionRateHourly": 1.9, "eligibleGpus": ["T4", "L4", "A100"], "ineligibleGpus": ["G4", "H100"]}'

        class _FakeSess:
            def get(self, *args, **kwargs):
                return _FakeResp()

        fake_client = types.SimpleNamespace(colab_domain='https://colab.research.google.com', session=_FakeSess())
        details = compute_status._fetch_colab_ccu_details(fake_client)
        self.assertEqual(details['balance'], 120.5)
        self.assertEqual(details['eligible_gpus'], ['T4', 'L4', 'A100'])
        self.assertEqual(details['ineligible_gpus'], ['G4', 'H100'])

    def test_release_wait_radeon_polls_until_ready(self):
        from unittest import mock
        import release
        from compute import radeon as radeon_mod

        svc = object.__new__(release.Release)
        messages = []
        cancel = mock.MagicMock()
        cancel.wait.return_value = False
        states = iter([
            ('ready', {'ready': False, 'status': 'stopped'}, []),
            ('ready', {'ready': False, 'status': 'starting'}, []),
            ('ready', {'ready': True, 'status': 'running'}, []),
        ])
        with (
            mock.patch.object(radeon_mod, 'radeon_status_with_refresh', side_effect=lambda *a, **kw: next(states)),
            mock.patch.object(release.Release, '_open_boot_page', return_value=True) as mock_open,
        ):
            svc.wait_radeon({}, messages.append, cancel)
        mock_open.assert_called_once_with({}, 'radeon')
        self.assertTrue(any('已自动弹出平台开机页' in m for m in messages))
        self.assertTrue(any('自动续接部署' in m for m in messages))

        # When already Starting, do NOT pop up a redundant browser window.
        messages_starting = []
        starting_states = iter([
            ('ready', {'ready': False, 'status': 'starting'}, []),
            ('ready', {'ready': True, 'status': 'running'}, []),
        ])
        with (
            mock.patch.object(radeon_mod, 'radeon_status_with_refresh', side_effect=lambda *a, **kw: next(starting_states)),
            mock.patch.object(release.Release, '_open_boot_page', return_value=True) as mock_open2,
        ):
            svc.wait_radeon({}, messages_starting.append, cancel)
        mock_open2.assert_not_called()

    def test_release_wait_modelscope_auto_opens_boot_page_once_and_resumes(self):
        from unittest import mock
        import providers
        import release

        svc = object.__new__(release.Release)
        messages = []
        cancel = mock.MagicMock()
        cancel.wait.return_value = False
        statuses = iter(['Stopped', 'Starting', 'Running'])

        class _FakeClient:
            def __init__(self, _root):
                pass

            def notebooks(self):
                return [{'AcceleratorType': 'GPU', 'ResourceType': 'free', 'InstanceId': 'ms-1', 'Status': next(statuses)}]

        class _FakeCore:
            UserError = RuntimeError
            ModelScopeClient = _FakeClient

        with (
            mock.patch.object(providers, 'load_image_core', return_value=_FakeCore),
            mock.patch.object(release.Release, '_open_boot_page', return_value=True) as mock_open,
        ):
            svc.wait_modelscope({'image_root': '.'}, messages.append, cancel, provider='modelscope-nvidia')
        mock_open.assert_called_once_with({'image_root': '.'}, 'modelscope-nvidia')
        self.assertTrue(any('已自动弹出魔搭开机页' in m for m in messages))
        self.assertTrue(any('正在启动中' in m for m in messages))
        self.assertTrue(any('自动续接部署' in m for m in messages))

    def test_compute_status_normalizes_idle_and_missing_cloud_instances_to_stopped(self):
        import compute_status

        self.assertEqual(compute_status.notebook_state('not_started'), 'stopped')
        self.assertEqual(compute_status.notebook_state('idle'), 'stopped')
        self.assertEqual(compute_status.notebook_state(''), 'stopped')
        self.assertEqual(compute_status.notebook_state('creating'), 'starting')
        self.assertEqual(compute_status.notebook_state('Running'), 'running')


if __name__ == '__main__':
    unittest.main()
