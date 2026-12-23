"""Regression tests for Phase 1 universal GGUF deployment: unified llama.cpp b13509+, custom mmproj, embedding/rerank, Hub tokens, local GGUF import, and /v1/rerank."""
import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from app import create_app
import colab_adapter
from compute import kaggle as compute_kaggle
from compute import local as compute_local
from gateway import Attention
import hf_hub
from jobs import JobManager
import model_artifacts
import model_catalog
import modelscope_adapter
import runtime_versions

ROOT = Path(__file__).resolve().parent.parent
SHA40 = 'a' * 40
OID_MAIN = '1' * 64
OID_MM_Q8 = '2' * 64
OID_MM_BF16 = '3' * 64


def _synthetic_hf_token():
    return 'hf' + '_' + 'unit' + 'Test' + 'Token' + '9876543210'


def _synthetic_ms_token():
    return 'ms' + '_' + 'unit' + 'Test' + 'Token' + '0123456789'


def _minimal_gguf_bytes():
    # Minimal valid GGUF v3 header (magic + version=3 + tensors=0 + kv=0)
    return b'GGUF' + struct.pack('<IQQ', 3, 0, 0) + b'\x00' * 1024


class _FakeResp:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._data = data if data is not None else {}

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(f'HTTP {self.status_code}')

    def json(self):
        return self._data


class Phase1UniversalGgufUnitTests(unittest.TestCase):
    def test_runtime_versions_and_hub_tokens_masking(self):
        with tempfile.TemporaryDirectory(prefix='aetherhub-rt-') as tmp:
            cfg = {'workbench_root': tmp}
            self.assertEqual(runtime_versions.llama_tag(cfg), 'b13509')
            cfg['runtime_versions'] = {'llama_cpp_tag': 'b14000'}
            self.assertEqual(runtime_versions.llama_tag(cfg), 'b14000')
            with self.assertRaises(Attention):
                runtime_versions.normalize_llama_tag('bad tag with spaces')

            tok_hf = _synthetic_hf_token()
            tok_ms = _synthetic_ms_token()
            status = runtime_versions.save_hub_tokens(cfg, {'hf_token': tok_hf, 'modelscope_token': tok_ms})
            self.assertTrue(status['hf_configured'])
            self.assertTrue(status['modelscope_configured'])
            self.assertNotIn(tok_hf, json.dumps(status))
            self.assertNotIn(tok_ms, json.dumps(status))
            self.assertTrue(status['hf_preview'].endswith('3210'))

            loaded = runtime_versions.load_hub_tokens(cfg)
            self.assertEqual(loaded['hf_token'], tok_hf)
            self.assertEqual(loaded['modelscope_token'], tok_ms)

            cleared = runtime_versions.save_hub_tokens(cfg, {'hf_token': ''})
            self.assertFalse(cleared['hf_configured'])
            self.assertTrue(cleared['modelscope_configured'])

    def test_custom_mmproj_selection_persistence_and_upgrade(self):
        payload = {
            'id': 'Owner/VisionModel-30B-GGUF',
            'sha': SHA40,
            'pipeline_tag': 'image-text-to-text',
            'tags': ['gguf', 'vision'],
            'siblings': [
                {'rfilename': 'VisionModel-Q4_K_M.gguf', 'lfs': {'sha256': OID_MAIN, 'size': 15_000_000_000}},
                {'rfilename': 'mmproj-VisionModel-BF16.gguf', 'lfs': {'sha256': OID_MM_BF16, 'size': 3_800_000_000}},
                {'rfilename': 'mmproj-VisionModel-Q8_0.gguf', 'lfs': {'sha256': OID_MM_Q8, 'size': 2_000_000_000}},
            ],
        }
        client = mock.Mock()
        client.get.return_value = _FakeResp(200, payload)
        inspected = hf_hub.inspect_hf_repo('Owner/VisionModel-30B-GGUF', http_client=client)
        self.assertEqual(inspected['task'], 'chat')
        self.assertEqual(inspected['recommended_mmproj']['filename'], 'mmproj-VisionModel-Q8_0.gguf')

        with tempfile.TemporaryDirectory(prefix='aetherhub-mm-') as tmp:
            cfg = {'workbench_root': tmp}
            base_body = {
                'repository': inspected['repository'],
                'revision': inspected['revision'],
                'filename': inspected['files'][0]['filename'],
                'bytes': inspected['files'][0]['bytes'],
                'sha256': inspected['files'][0]['sha256'],
            }
            first = hf_hub.add_custom_model(cfg, base_body)
            self.assertFalse(first.get('vision', False))

            # Re-adding the same GGUF with mmproj upgrades the entry in-place
            upgraded = hf_hub.add_custom_model(cfg, {**base_body, 'mmproj': inspected['recommended_mmproj']})
            self.assertEqual(upgraded['id'], first['id'])
            self.assertTrue(upgraded['vision'])
            self.assertIn('视觉', upgraded['uses'])
            self.assertEqual(upgraded['mmproj_filename'], 'mmproj-VisionModel-Q8_0.gguf')

            sel = model_catalog.validate(
                {'provider': 'radeon', 'model': upgraded['id'], 'context': 32768},
                config=cfg,
                for_deployment=True,
            )
            manifest = model_catalog.manifest(sel, config=cfg)
            self.assertEqual(manifest['mmproj']['filename'], 'mmproj-VisionModel-Q8_0.gguf')
            self.assertEqual(manifest['mmproj']['sha256'], OID_MM_Q8)

    def test_task_detection_embedding_rerank_and_hf_token_header(self):
        self.assertEqual(hf_hub.detect_task('BAAI/bge-m3-GGUF', 'bge-m3-Q8_0.gguf'), 'embedding')
        self.assertEqual(hf_hub.detect_task('BAAI/bge-reranker-v2-m3-GGUF', 'bge-reranker-Q8_0.gguf'), 'rerank')
        self.assertEqual(hf_hub.detect_task('unsloth/Muse-Glimmer-1.5-30B-GGUF', 'model.gguf'), 'chat')

        with tempfile.TemporaryDirectory(prefix='aetherhub-tok-') as tmp:
            cfg = {'workbench_root': tmp}
            tok = _synthetic_hf_token()
            runtime_versions.save_hub_tokens(cfg, {'hf_token': tok})
            seen_headers = []

            class FakeClient:
                def get(self, url, timeout=None, headers=None):
                    seen_headers.append(dict(headers or {}))
                    return _FakeResp(200, {
                        'id': 'BAAI/bge-reranker-v2-m3-GGUF',
                        'sha': SHA40,
                        'pipeline_tag': 'text-ranking',
                        'tags': ['gguf', 'reranker'],
                        'siblings': [
                            {'rfilename': 'bge-reranker-v2-m3-Q8_0.gguf', 'lfs': {'sha256': OID_MAIN, 'size': 600_000_000}},
                        ],
                    })

            res = hf_hub.inspect_hf_url('BAAI/bge-reranker-v2-m3-GGUF', http_client=FakeClient(), config=cfg)
            self.assertEqual(res['task'], 'rerank')
            self.assertEqual(seen_headers[0].get('Authorization'), 'Bearer ' + tok)

    def test_local_gguf_import_binds_only_local_gpu_and_skips_download(self):
        with tempfile.TemporaryDirectory(prefix='aetherhub-local-') as tmp:
            cfg = {'workbench_root': tmp}
            gguf = Path(tmp) / 'demo-model-Q4_K_M.gguf'
            mmproj = Path(tmp) / 'mmproj-demo-Q8_0.gguf'
            gguf.write_bytes(_minimal_gguf_bytes())
            mmproj.write_bytes(_minimal_gguf_bytes())

            added = hf_hub.add_local_gguf_model(cfg, {'path': str(gguf), 'mmproj_path': str(mmproj)})
            self.assertTrue(added['local_file'])
            self.assertTrue(added['vision'])

            pub = model_catalog.public(cfg)
            providers_by_id = {p['id']: p['models'] for p in pub['providers']}
            self.assertIn(added['id'], providers_by_id['local-gpu'])
            self.assertNotIn(added['id'], providers_by_id['radeon'])
            self.assertNotIn(added['id'], providers_by_id['modelscope-nvidia'])

            sel = model_catalog.validate(
                {'provider': 'local-gpu', 'model': added['id'], 'context': 8192},
                config=cfg,
                for_deployment=True,
            )
            manifest = model_catalog.manifest(sel, config=cfg)
            resolved = compute_local._download_local_gguf(cfg, manifest, lambda *a, **k: None, None)
            self.assertEqual(resolved, gguf.resolve())

    def test_workers_unified_b13509_mmproj_and_task_flags(self):
        # 1. Radeon worker uses b13509+ universally without qwen4 whitelist (Linux worker imports fcntl)
        with mock.patch.dict(sys.modules, {'fcntl': mock.MagicMock()}):
            radeon_spec = importlib.util.spec_from_file_location('radeon_worker_p1', ROOT / 'radeon-amd-worker.py')
            radeon_mod = importlib.util.module_from_spec(radeon_spec)
            radeon_spec.loader.exec_module(radeon_mod)
            self.assertEqual(radeon_mod.MODERN_LLAMA_TAG, 'b13509')
            self.assertTrue(radeon_mod._needs_modern_llama({'alias': 'muse-glimmer-1.5-30b'}))
            self.assertEqual(radeon_mod._resolved_llama_tag({'llama_tag': 'b14200'}), 'b14200')

            # 2. ModelScope AMD worker uses b13509+ and drops hardcoded --reasoning off
            amd_spec = importlib.util.spec_from_file_location('amd_worker_p1', ROOT / 'catalog-amd-worker.py')
            amd_mod = importlib.util.module_from_spec(amd_spec)
            amd_spec.loader.exec_module(amd_mod)
            self.assertEqual(amd_mod.MODERN_LLAMA_TAG, 'b13509')
            self.assertTrue(amd_mod._needs_modern_llama({'alias': 'muse-glimmer-1.5-30b'}))
            self.assertEqual(amd_mod._resolved_llama_tag({'llama_tag': 'b14300'}), 'b14300')

        amd_text = (ROOT / 'catalog-amd-worker.py').read_text(encoding='utf8')
        self.assertIn("MODERN_LLAMA_TAG = 'b13509'", amd_text)
        self.assertNotIn("'--reasoning', 'off'", amd_text)
        self.assertIn("'--mmproj'", amd_text)
        self.assertIn('engine-tag.txt', amd_text)

        # 3. ModelScope NVIDIA worker supports b13509+, mmproj, embedding, rerank
        nv_spec = importlib.util.spec_from_file_location('nv_worker_p1', ROOT / 'modelscope-nvidia-worker.py')
        nv_mod = importlib.util.module_from_spec(nv_spec)
        nv_spec.loader.exec_module(nv_mod)
        self.assertEqual(nv_mod.LLAMA_TAG, 'b13509')
        nv_mod.MODEL = 'muse-glimmer-1.5-30b-ud-q4-k-xl'
        nv_mod.CONTEXT = 65536
        nv_mod.PORT = 18500
        nv_mod.TASK = 'chat'
        nv_mod.ARTIFACT = {'bytes': 15_000_000_000, 'mmproj': {'bytes': 2_000_000_000}}
        cards = [{'name': 'NVIDIA A10', 'total_mib': 23028, 'free_mib': 22500}]
        mm_path = Path('/tmp/mm.gguf')
        args = nv_mod.build_llama_cuda_args(
            Path('/tmp/llama-server'), Path('/tmp/m.gguf'), Path('/tmp/key'), cards, mmproj_path=mm_path,
        )
        self.assertIn('--mmproj', args)
        self.assertIn(str(mm_path), args)
        self.assertIn('--jinja', args)

        nv_mod.TASK = 'rerank'
        rerank_args = nv_mod.build_llama_cuda_args(Path('/tmp/llama-server'), Path('/tmp/m.gguf'), Path('/tmp/key'), cards)
        self.assertIn('--reranking', rerank_args)
        self.assertNotIn('--jinja', rerank_args)

        # 4. ModelScope adapter, Colab adapter, and Kaggle adapter inject configured LLAMA_TAG cleanly
        with tempfile.TemporaryDirectory(prefix='aetherhub-wsrc-') as tmp:
            cfg = {'workbench_root': tmp, 'runtime_versions': {'llama_cpp_tag': 'b13999'}}
            sel_nv = model_catalog.validate(
                {'provider': 'modelscope-nvidia', 'model': 'muse-glimmer-15-q4', 'context': 65536},
                config=cfg,
                for_deployment=True,
            )
            nv_src = modelscope_adapter.nvidia_source(
                (ROOT / 'modelscope-nvidia-worker.py').read_text(encoding='utf8'), sel_nv, config=cfg,
            )
            self.assertIn("LLAMA_TAG = 'b13999'", nv_src)
            compile(nv_src, 'nv-gen.py', 'exec')

            colab_tpl = (ROOT / 'colab_llama_worker.py').read_text(encoding='utf8')
            self.assertEqual(sum(1 for ln in colab_tpl.splitlines() if ln.startswith('ROOT = ')), 1)
            colab_src = colab_adapter.modern_worker_source(
                colab_tpl, '/content/test', 'sk-x', 65536,
                model_catalog.manifest(sel_nv, config=cfg), 'muse-glimmer-1.5-30b-ud-q4-k-xl', 18500,
                llama_tag='b13999', task='embedding',
            )
            self.assertIn("LLAMA_TAG = 'b13999'", colab_src)
            self.assertIn("TASK = 'embedding'", colab_src)
            compile(colab_src, 'colab-gen.py', 'exec')

            sel_kg = model_catalog.validate(
                {'provider': 'kaggle', 'model': 'muse-glimmer-15-q4', 'context': 65536},
                config=cfg,
                for_deployment=True,
            )
            kg_src = compute_kaggle.kaggle_llama_service_source('sk-kg', sel_kg, config=cfg, root=ROOT)
            self.assertIn("LLAMA_TAG = 'b13999'", kg_src)
            self.assertIn("'/v1/rerank'", kg_src)
            compile(kg_src, 'kaggle-gen.py', 'exec')

    def test_model_artifacts_auth_host_isolation_and_warmup_fallback(self):
        art = {'_hf_token': _synthetic_hf_token(), '_modelscope_token': _synthetic_ms_token()}
        self.assertIn('Authorization', model_artifacts._auth_headers('https://huggingface.co/a/b', art))
        self.assertEqual(
            model_artifacts._auth_headers('https://www.modelscope.cn/models/a/b', art)['Authorization'],
            'Bearer ' + art['_modelscope_token'],
        )
        self.assertEqual(model_artifacts._auth_headers('https://cdn.example.com/blob', art), {})

        calls = []

        class FallbackClient:
            def post(self, url, headers=None, json=None, timeout=None):
                calls.append(json)
                if 'chat_template_kwargs' in (json or {}):
                    return _FakeResp(400, {'error': 'unsupported kwarg'})
                return _FakeResp(200, {'usage': {'completion_tokens': 4}, 'timings': {'prompt_ms': 12.0, 'predicted_per_second': 45.0}})

        res = model_artifacts.warmup_openai_endpoint(FallbackClient(), 'http://127.0.0.1:9999', 'sk-k', 'any-model')
        self.assertTrue(res['ok'])
        self.assertEqual(len(calls), 2)
        self.assertNotIn('chat_template_kwargs', calls[1])


class Phase1HttpRoutesTests(unittest.IsolatedAsyncioTestCase):
    async def test_hub_tokens_runtime_versions_local_gguf_and_v1_rerank(self):
        # Mock upstream rerank server supporting only /reranking (verifying /v1/rerank -> /reranking fallback!)
        upstream_hits = []

        async def handle_reranking(request):
            body = await request.json()
            upstream_hits.append(('/reranking', body))
            return web.json_response({
                'results': [{'index': 1, 'relevance_score': 0.98}, {'index': 0, 'relevance_score': 0.12}],
            })

        up_app = web.Application()
        up_app.router.add_post('/reranking', handle_reranking)
        up_server = TestServer(up_app)
        await up_server.start_server()
        try:
            with tempfile.TemporaryDirectory(prefix='aetherhub-http-p1-') as tmp:
                tmp_path = Path(tmp)
                (tmp_path / 'config.json').write_text(json.dumps({'host': '127.0.0.1', 'port': 18090}), encoding='utf8')
                cfg = {'host': '127.0.0.1', 'port': 18090, 'workbench_root': tmp}
                manager = JobManager(tmp_path, cfg)
                app = create_app(cfg, jobs=manager)
                async with TestClient(TestServer(app)) as client:
                    base_headers = {'Host': '127.0.0.1:18090'}
                    st = await client.get('/api/state', headers=base_headers)
                    self.assertEqual(st.status, 200)
                    st_data = await st.json()
                    csrf = st_data['csrf']
                    post_headers = {
                        'Host': '127.0.0.1:18090',
                        'Origin': 'http://127.0.0.1:18090',
                        'X-Workbench-Token': csrf,
                    }

                    # 1. Save HF token and verify masked response + /api/state never exposes plaintext
                    tok = _synthetic_hf_token()
                    r_tok = await client.post('/api/compute/hub-tokens', headers=post_headers, json={'hf_token': tok})
                    self.assertEqual(r_tok.status, 200)
                    r_tok_data = await r_tok.json()
                    self.assertTrue(r_tok_data['hub_tokens']['hf_configured'])
                    self.assertNotIn(tok, json.dumps(r_tok_data))

                    st2 = await (await client.get('/api/state', headers=base_headers)).json()
                    self.assertTrue(st2['hub_tokens']['hf_configured'])
                    self.assertNotIn(tok, json.dumps(st2))

                    # 2. Save runtime llama.cpp tag
                    r_ver = await client.post(
                        '/api/compute/runtime-versions', headers=post_headers, json={'llama_cpp_tag': 'b13600'},
                    )
                    self.assertEqual(r_ver.status, 200)
                    self.assertEqual((await r_ver.json())['runtime_versions']['llama_cpp_tag'], 'b13600')

                    # 3. Import local GGUF file via API
                    gguf = tmp_path / 'local-bge-reranker-Q8_0.gguf'
                    gguf.write_bytes(_minimal_gguf_bytes())
                    r_loc = await client.post('/api/models/local-gguf', headers=post_headers, json={'path': str(gguf)})
                    self.assertEqual(r_loc.status, 200)
                    loc_model = (await r_loc.json())['model']
                    self.assertEqual(loc_model['task'], 'rerank')
                    self.assertTrue(loc_model['local_file'])

                    # 4. /v1/rerank via Master Key with automatic fallback from /v1/rerank -> /reranking
                    gw_resp = await client.post('/api/gateway/key', headers=post_headers, json={})
                    master_key = (await gw_resp.json())['api_key']
                    # Register ready rerank service pointing to our mock upstream
                    svc_id = 'svc-rerank-test'
                    app_delivery = None
                    for route in app.router.routes():
                        if getattr(route.handler, '__closure__', None):
                            for cell in route.handler.__closure__:
                                val = cell.cell_contents
                                if hasattr(val, 'delivery'):
                                    app_delivery = val.delivery
                                    break
                        if app_delivery is not None:
                            break
                    self.assertIsNotNone(app_delivery)
                    app_delivery.data['services'][svc_id] = {
                        'id': svc_id,
                        'kind': 'language',
                        'title': 'BGE Reranker',
                        'machine': 'local-gpu',
                        'status': 'ready',
                        'base_url': str(up_server.make_url('/v1')),
                        'model': 'bge-reranker-v2-m3',
                        'client_model_id': 'bge-reranker-v2-m3',
                        'api_key': '',
                    }
                    r_rr = await client.post(
                        '/v1/rerank',
                        headers={'Host': '127.0.0.1:18090', 'Authorization': 'Bearer ' + master_key},
                        json={'model': 'bge-reranker-v2-m3', 'query': 'gpu', 'documents': ['cpu', 'gpu fast']},
                    )
                    self.assertEqual(r_rr.status, 200)
                    rr_data = await r_rr.json()
                    self.assertEqual(rr_data['model'], 'bge-reranker-v2-m3')
                    self.assertEqual(rr_data['results'][0]['index'], 1)
                    self.assertEqual(upstream_hits[0][0], '/reranking')
        finally:
            await up_server.close()


if __name__ == '__main__':
    unittest.main()
