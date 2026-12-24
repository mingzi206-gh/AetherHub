"""Unit tests for macOS Apple Silicon unified memory Metal GPU detection and deployment planning."""
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from compute import local as compute_local
import deployment_planner


class MacOsUnifiedMemoryTests(unittest.TestCase):
    def _fake_vm(self, total_gib=16, avail_gib=12):
        return types.SimpleNamespace(
            total=int(total_gib * (1024 ** 3)),
            available=int(avail_gib * (1024 ** 3)),
        )

    def test_detect_gpus_macos_apple_silicon_metal_working_set(self):
        metal_devices = [{
            'name': 'Apple M4',
            'unified': True,
            'recommended_mib': 10922,
            'allocated_mib': 512,
            'low_power': False,
        }]
        with patch('compute.local.shutil.which', return_value=None), \
             patch('compute.local.os.name', 'posix'), \
             patch.object(compute_local.sys, 'platform', 'darwin'), \
             patch('compute.local.psutil.virtual_memory', return_value=self._fake_vm(16, 12)), \
             patch('compute.local._darwin_sysctl_int', return_value=0), \
             patch('compute.local._probe_macos_metal_devices', return_value=metal_devices):
            gpus = compute_local.detect_gpus()

        self.assertEqual(len(gpus), 1)
        gpu = gpus[0]
        self.assertEqual(gpu['name'], 'Apple M4')
        self.assertEqual(gpu['vendor'], 'Apple')
        self.assertTrue(gpu['unified_memory'])
        self.assertEqual(gpu['unified_total_mib'], 16384)
        self.assertEqual(gpu['total_mib'], 10922)
        self.assertEqual(gpu['free_mib'], 10922 - 512)

    def test_detect_gpus_macos_honors_iogpu_wired_limit_override(self):
        metal_devices = [{
            'name': 'Apple M4',
            'unified': True,
            'recommended_mib': 10922,
            'allocated_mib': 0,
            'low_power': False,
        }]
        with patch('compute.local.shutil.which', return_value=None), \
             patch('compute.local.os.name', 'posix'), \
             patch.object(compute_local.sys, 'platform', 'darwin'), \
             patch('compute.local.psutil.virtual_memory', return_value=self._fake_vm(16, 15)), \
             patch('compute.local._darwin_sysctl_int', side_effect=lambda k: 14336 if k == 'iogpu.wired_limit_mb' else 0), \
             patch('compute.local._probe_macos_metal_devices', return_value=metal_devices):
            snap = compute_local.inspect_local({})

        self.assertTrue(snap['unified_memory'])
        self.assertEqual(snap['system_ram_gib'], 16.0)
        self.assertEqual(snap['vram_gib'], 14.0)
        self.assertEqual(snap['gpus'][0]['total_mib'], 14336)

    def test_detect_gpus_macos_headless_sysctl_fallback_and_high_ram_ratio(self):
        def fake_sysctl_int(key):
            if key == 'hw.memsize':
                return 64 * (1024 ** 3)
            return 0

        with patch('compute.local.shutil.which', return_value=None), \
             patch('compute.local.os.name', 'posix'), \
             patch.object(compute_local.sys, 'platform', 'darwin'), \
             patch('compute.local.platform.machine', return_value='arm64'), \
             patch('compute.local.psutil.virtual_memory', return_value=self._fake_vm(64, 52)), \
             patch('compute.local._probe_macos_metal_devices', return_value=[]), \
             patch('compute.local._darwin_sysctl_str', return_value='Apple M3 Max'), \
             patch('compute.local._darwin_sysctl_int', side_effect=fake_sysctl_int):
            gpus = compute_local.detect_gpus()

        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]['name'], 'Apple M3 Max')
        self.assertEqual(gpus[0]['unified_total_mib'], 65536)
        # > 36 GiB Apple Silicon defaults to 75% Metal wired budget (48 GiB = 49152 MiB)
        self.assertEqual(gpus[0]['total_mib'], 49152)

    def test_planner_prevents_unified_memory_double_counting_on_hybrid_offload(self):
        providers = [{'id': 'local-gpu', 'name': '本机 GPU', 'vram_gib': 0}]
        local_snap = {
            'vram_gib': 10.7,
            'unified_memory': True,
            'system_ram_gib': 16.0,
            'ollama': {'running': True},
            'llama': {'running': False, 'binary': ''},
        }

        # 8B Q4_K_M (~4.68 GiB) fits comfortably inside the 10.7 GiB Metal working set.
        fit_plan = deployment_planner.plan_deployment(
            files=[{'filename': 'Qwen3-8B-Q4_K_M.gguf', 'quant': 'Q4_K_M', 'download_gib': 4.68, 'params': 8.0, 'min_vram_gib': 7.0}],
            providers_catalog=providers,
            local_snapshot=local_snap,
        )
        self.assertIsNotNone(fit_plan['best'])
        self.assertEqual(fit_plan['best']['machine'], 'local-gpu')
        self.assertEqual(fit_plan['best']['offload_mode'], 'full')

        # 30B MoE (~18.5 GiB weights) exceeds total 16 GiB unified RAM and must not over-commit via fake 32 GiB host RAM.
        oversized_moe = deployment_planner.plan_deployment(
            files=[{'filename': 'Qwen3-30B-A3B-Q4_K_M.gguf', 'quant': 'Q4_K_M', 'download_gib': 18.5, 'params': 30.0, 'min_vram_gib': 22.0}],
            arch_spec={'architecture': 'qwen3moe', 'is_moe': True, 'max_context': 32768},
            providers_catalog=providers,
            local_snapshot=local_snap,
        )
        self.assertIsNone(oversized_moe['best'])

    def test_planner_enforces_unified_total_physical_ram_invariant(self):
        providers = [{'id': 'local-gpu', 'name': '本机 GPU', 'vram_gib': 0}]
        # Even if wired_limit_mb is artificially lowered to 6 GiB on a 16 GiB Mac,
        # combined GPU+CPU offload must never exceed physical RAM minus 2 GiB OS reserve (14 GiB).
        local_snap = {
            'vram_gib': 6.0,
            'unified_memory': True,
            'system_ram_gib': 16.0,
            'ollama': {'running': True},
            'llama': {'running': False, 'binary': ''},
        }
        over_total = deployment_planner.plan_deployment(
            files=[{'filename': 'Oversized-MoE.gguf', 'quant': 'Q4_K_M', 'download_gib': 13.5, 'params': 24.0, 'min_vram_gib': 16.0}],
            arch_spec={'architecture': 'qwen3moe', 'is_moe': True, 'max_context': 32768},
            providers_catalog=providers,
            local_snapshot=local_snap,
        )
        self.assertIsNone(over_total['best'])

    def test_mcp_compute_status_exposes_unified_memory_fields(self):
        import mcp_server

        class _FakeClient:
            def get(self, path):
                if path.startswith('/api/compute/status'):
                    return {'refreshing': False, 'platforms': {}}
                return {
                    'local': {
                        'vram_gib': 10.7,
                        'unified_memory': True,
                        'system_ram_gib': 16.0,
                        'gpus': [{'name': 'Apple M4', 'total_mib': 10922, 'unified_memory': True, 'unified_total_mib': 16384}],
                        'ollama': {'running': True, 'models': []},
                        'llama': {'running': False, 'binary': ''},
                    },
                    'release': {'machines': []},
                }

        srv = mcp_server.AetherHubMcpServer(_FakeClient())
        out = srv._tool_compute_status({})
        self.assertTrue(out['local']['unified_memory'])
        self.assertEqual(out['local']['system_ram_gib'], 16.0)
        self.assertEqual(out['local']['vram_gib'], 10.7)


if __name__ == '__main__':
    unittest.main()
