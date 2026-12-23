"""Regression tests for ModelScope URL/API import, subfolder & multi-shard GGUFs, companion GGUF matching, and modern NVIDIA llama.cpp worker."""
import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import hf_hub
import model_artifacts
import model_catalog
import modelscope_adapter


SHA40 = 'c' * 40
OID_1 = '1' * 64
OID_2 = '2' * 64
OID_3 = '3' * 64
OID_4 = '4' * 64


class _FakeResp:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self._data = data if data is not None else {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f'HTTP {self.status_code}')

    def json(self):
        return self._data


class ModelScopeAndShardPipelineTests(unittest.TestCase):
    def test_parse_modelscope_urls_and_subfolder_paths(self):
        ms1 = hf_hub.parse_hf_input('https://modelscope.ai/models/Qwen/Qwen4-35B-A3B')
        self.assertEqual(ms1['repository'], 'Qwen/Qwen4-35B-A3B')
        self.assertEqual(ms1['source_platform'], 'modelscope')
        self.assertIsNone(ms1['preferred_file'])

        ms2 = hf_hub.parse_hf_input(
            f'https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/{SHA40}/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf'
        )
        self.assertEqual(ms2['repository'], 'unsloth/Qwen4-35B-A3B-GGUF')
        self.assertEqual(ms2['source_platform'], 'modelscope')
        self.assertEqual(ms2['requested_revision'], SHA40)
        self.assertEqual(ms2['preferred_file'], 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf')

        self.assertTrue(hf_hub.is_safe_gguf_relpath('UD-IQ2_M/model-00001-of-00002.gguf'))
        self.assertFalse(hf_hub.is_safe_gguf_relpath('../escape.gguf'))
        self.assertFalse(hf_hub.is_safe_gguf_relpath('a/b/c/too-deep.gguf'))
        self.assertFalse(hf_hub.is_safe_gguf_relpath('dir\\win.gguf'))

    def test_inspect_modelscope_subfolder_multishard_and_aux_filtering(self):
        ms_meta = {
            'Code': 200,
            'Data': {
                'License': 'Apache License 2.0',
                'Tags': ['qwen4', 'gguf'],
                'Tasks': [{'Name': 'text-generation'}],
            },
        }
        ms_files = {
            'Code': 200,
            'Data': {
                'Files': [
                    {
                        'Type': 'blob',
                        'Path': 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf',
                        'Revision': SHA40,
                        'Sha256': OID_1,
                        'Size': 13_000_000_000,
                    },
                    {
                        'Type': 'blob',
                        'Path': 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf',
                        'Revision': SHA40,
                        'Sha256': OID_2,
                        'Size': 13_600_000_000,
                    },
                    {
                        'Type': 'blob',
                        'Path': 'imatrix-Qwen4-35B-A3B.gguf',
                        'Revision': SHA40,
                        'Sha256': OID_3,
                        'Size': 50_000_000,
                    },
                    {
                        'Type': 'blob',
                        'Path': 'mtp-Qwen4-35B-A3B-Q8_0.gguf',
                        'Revision': SHA40,
                        'Sha256': OID_4,
                        'Size': 500_000_000,
                    },
                    {
                        'Type': 'blob',
                        'Path': 'BF16/Qwen4-35B-A3B-BF16-00001-of-00004.gguf',
                        'Revision': SHA40,
                        'Sha256': OID_4,
                        'Size': 20_000_000_000,
                    },
                ],
            },
        }

        class FakeMsClient:
            def get(self, url, timeout=None, headers=None):
                if '/repo/files' in url:
                    return _FakeResp(200, ms_files)
                return _FakeResp(200, ms_meta)

        result = hf_hub.inspect_hf_url(
            'https://modelscope.ai/models/unsloth/Qwen4-35B-A3B-GGUF',
            http_client=FakeMsClient(),
        )
        self.assertEqual(result['source_platform'], 'modelscope')
        self.assertEqual(result['metadata_source'], 'modelscope.cn')
        self.assertEqual(result['revision'], SHA40)
        self.assertEqual(result['skipped_aux'], 2)
        self.assertEqual(result['skipped_shards'], 1)
        self.assertEqual(len(result['files']), 1)
        f = result['files'][0]
        self.assertEqual(f['quant'], 'IQ2_M')
        self.assertEqual(f['shard_count'], 2)
        self.assertEqual(f['bytes'], 26_600_000_000)
        self.assertEqual(len(f['shards']), 2)
        self.assertIn('modelscope-nvidia', f['compatible_providers'])
        self.assertIn('modelscope-nvidia', f['hybrid_providers'])

    def test_auto_match_companion_gguf_for_safetensors_repo(self):
        base_safetensors = {
            'id': 'Qwen/Qwen4-35B-A3B',
            'sha': SHA40,
            'pipeline_tag': 'image-text-to-text',
            'tags': ['transformers', 'safetensors', 'qwen4_moe'],
            'siblings': [
                {'rfilename': 'config.json', 'size': 1234},
                {'rfilename': 'model-00001-of-00010.safetensors', 'lfs': {'sha256': OID_1, 'size': 10_000_000_000}},
            ],
        }
        companion_gguf = {
            'id': 'unsloth/Qwen4-35B-A3B-GGUF',
            'sha': SHA40,
            'tags': ['gguf', 'qwen4'],
            'siblings': [
                {
                    'rfilename': 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf',
                    'lfs': {'sha256': OID_1, 'size': 12_000_000_000},
                },
                {
                    'rfilename': 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf',
                    'lfs': {'sha256': OID_2, 'size': 12_500_000_000},
                },
            ],
        }

        class FakeSearchClient:
            def get(self, url, timeout=None, headers=None):
                if '/api/models/Qwen/Qwen4-35B-A3B?' in url:
                    return _FakeResp(200, base_safetensors)
                if '/api/models/unsloth/Qwen4-35B-A3B-GGUF?' in url:
                    return _FakeResp(200, companion_gguf)
                if '/api/models?search=' in url:
                    return _FakeResp(200, [
                        {'id': 'unsloth/Qwen4-35B-A3B-GGUF'},
                        {'id': 'ggml-org/Qwen4-35B-A3B-GGUF'},
                    ])
                return _FakeResp(404, {})

        result = hf_hub.inspect_hf_url('https://huggingface.co/Qwen/Qwen4-35B-A3B', http_client=FakeSearchClient())
        self.assertEqual(result['resolved_from'], 'Qwen/Qwen4-35B-A3B')
        self.assertEqual(result['repository'], 'unsloth/Qwen4-35B-A3B-GGUF')
        self.assertEqual(len(result['files']), 1)
        self.assertEqual(result['files'][0]['shard_count'], 2)
        self.assertGreaterEqual(len(result['companion_repos']), 2)

    def test_custom_multishard_persistence_and_hybrid_nvidia_worker(self):
        with tempfile.TemporaryDirectory(prefix='aetherhub-shard-') as tmp:
            config = {'workbench_root': tmp}
            shards = [
                {'filename': 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf', 'bytes': 12_000_000_000, 'sha256': OID_1},
                {'filename': 'UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf', 'bytes': 12_600_000_000, 'sha256': OID_2},
            ]
            added = hf_hub.add_custom_model(config, {
                'repository': 'unsloth/Qwen4-35B-A3B-GGUF',
                'revision': SHA40,
                'filename': shards[0]['filename'],
                'bytes': sum(s['bytes'] for s in shards),
                'sha256': OID_1,
                'shards': shards,
                'metadata_source': 'modelscope.cn',
                'source_platform': 'modelscope',
            })
            self.assertEqual(added['shard_count'], 2)
            self.assertTrue(added['hybrid_offload'])
            self.assertIn('modelscope.cn', added['source_url'])

            # Must validate for BOTH modelscope-nvidia (hybrid offload), colab-a100 (80G), and modelscope-amd
            sel_nv = model_catalog.validate(
                {'provider': 'modelscope-nvidia', 'model': added['id'], 'context': 8192},
                config=config,
                for_deployment=True,
            )
            sel_colab = model_catalog.validate(
                {'provider': 'colab-a100', 'model': added['id'], 'context': 32768},
                config=config,
                for_deployment=True,
            )
            self.assertEqual(sel_colab['provider'], 'colab-a100')
            import colab_adapter
            colab_tpl = (Path(__file__).resolve().parent.parent / 'colab_llama_worker.py').read_text(encoding='utf8')
            colab_src = colab_adapter.modern_worker_source(
                colab_tpl, '/content/test-qwen4', 'sk-test', 32768,
                model_catalog.manifest(sel_colab, config=config), added['alias'], 18500,
            )
            self.assertIn('UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf', colab_src)
            compile(colab_src, 'generated-colab-worker.py', 'exec')
            manifest = model_catalog.manifest(sel_nv, config=config)
            self.assertEqual(manifest['source_platform'], 'modelscope')
            self.assertEqual(len(manifest['shards']), 2)

            # Worker source generation sets MIN_MIB=18000 for hybrid offload and compiles cleanly
            tpl = (Path(__file__).resolve().parent.parent / 'modelscope-nvidia-worker.py').read_text(encoding='utf8')
            src = modelscope_adapter.nvidia_source(tpl, sel_nv, config=config)
            self.assertIn('MIN_MIB = 18000', src)
            self.assertIn('UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00002-of-00002.gguf', src)
            compile(src, 'generated-nvidia-worker.py', 'exec')

            # Verify hybrid llama.cpp CLI flags
            spec = importlib.util.spec_from_file_location('nv_hybrid_test', Path(__file__).resolve().parent.parent / 'modelscope-nvidia-worker.py')
            worker = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(worker)
            worker.ARTIFACT = manifest
            worker.MODEL = added['alias']
            worker.CONTEXT = 8192
            worker.PORT = 18500
            cards = [{'name': 'NVIDIA A10', 'total_mib': 23028, 'free_mib': 22500}]
            fake_help = mock.Mock(stdout='usage: llama-server --fit --fit-target --fit-ctx')
            with mock.patch('subprocess.run', return_value=fake_help):
                args = worker.build_llama_cuda_args(Path('/tmp/llama-server'), Path('/tmp/m.gguf'), Path('/tmp/key'), cards)
            self.assertIn('--fit', args)
            self.assertIn('--fit-ctx', args)
            self.assertIn('8192', args)

    def test_ensure_artifact_bundle_downloads_multishard_from_modelscope(self):
        p1, p2 = b'SHARD-ONE-DATA', b'SHARD-TWO-DATA-LONGER'
        sha1, sha2 = hashlib.sha256(p1).hexdigest(), hashlib.sha256(p2).hexdigest()
        artifact = {
            'repository': 'unsloth/Qwen4-35B-A3B-GGUF',
            'revision': SHA40,
            'filename': 'UD-IQ2_M/model-00001-of-00002.gguf',
            'bytes': len(p1) + len(p2),
            'sha256': sha1,
            'source_platform': 'modelscope',
            'shards': [
                {'filename': 'UD-IQ2_M/model-00001-of-00002.gguf', 'bytes': len(p1), 'sha256': sha1},
                {'filename': 'UD-IQ2_M/model-00002-of-00002.gguf', 'bytes': len(p2), 'sha256': sha2},
            ],
        }
        seen_urls = []
        progress_events = []

        def fake_get(url, **kwargs):
            seen_urls.append(url)
            data = p1 if '00001-of-00002' in url else p2
            resp = mock.Mock(status_code=200, headers={})
            resp.__enter__ = mock.Mock(return_value=resp)
            resp.__exit__ = mock.Mock(return_value=False)
            resp.iter_content.return_value = iter([data])
            return resp

        client = mock.Mock()
        client.get.side_effect = fake_get

        with tempfile.TemporaryDirectory() as tmp:
            first_path = model_artifacts.ensure_artifact_bundle(
                client, artifact, Path(tmp) / 'weights',
                report=lambda stage, **kw: progress_events.append((stage, kw)),
            )
            self.assertEqual(first_path, Path(tmp) / 'weights/UD-IQ2_M/model-00001-of-00002.gguf')
            self.assertEqual(first_path.read_bytes(), p1)
            self.assertEqual((Path(tmp) / 'weights/UD-IQ2_M/model-00002-of-00002.gguf').read_bytes(), p2)
            self.assertTrue(all(u.startswith('https://www.modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/') for u in seen_urls))
            self.assertTrue(any('/UD-IQ2_M/model-00001-of-00002.gguf' in u for u in seen_urls))
            self.assertTrue(any(kw.get('shard_count') == 2 for _, kw in progress_events))


if __name__ == '__main__':
    unittest.main()
