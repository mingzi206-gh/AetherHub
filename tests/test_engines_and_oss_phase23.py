"""Regression tests for Phase 2 (pluggable engines, Strata multi-platform, vLLM, Audio, Media, /v1/audio/*, /v1/videos/*) and Phase 3 (OSS portability, zero D:/Cache, self-contained Colab runtime, cross-platform credential fallback)."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest import mock

from aiohttp import FormData, web
from aiohttp.test_utils import TestClient, TestServer

from app import create_app
from compute import colab_runtime
import engines
from engines import audio as audio_engine
from engines import media as media_engine
from engines import strata as strata_engine
from engines import vllm as vllm_engine
import hf_hub
from jobs import JobManager
import model_catalog
import runtime_versions

ROOT = Path(__file__).resolve().parent.parent
SHA40 = 'b' * 40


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


class Phase2EnginesUnitTests(unittest.TestCase):
    def test_engine_registry_recommendations_and_worker_compilation(self):
        all_engines = {e['id'] for e in engines.list_engines()}
        self.assertTrue({'llama.cpp', 'strata', 'vllm', 'audio', 'media', 'hf_space'}.issubset(all_engines))

        # Recommendations across modalities
        rec_strata = engines.recommend_engine(
            inspected={'repository': 'strata-engine/Qwen4-35B-A3B-Strata', 'files': [{'filename': 'Qwen4-35B-A3B-Balanced.strata'}]},
        )
        self.assertEqual(rec_strata['engine'], 'strata')
        self.assertIn('llama.cpp', rec_strata['alternatives'])

        rec_vllm = engines.recommend_engine(inspected={'kind': 'safetensors', 'format': 'safetensors', 'files': []})
        self.assertEqual(rec_vllm['engine'], 'vllm')

        rec_audio = engines.recommend_engine(inspected={'kind': 'audio', 'task': 'asr'})
        self.assertEqual(rec_audio['engine'], 'audio')

        rec_media = engines.recommend_engine(inspected={'kind': 'video_model', 'task': 'video'})
        self.assertEqual(rec_media['engine'], 'media')

        # All generated worker scripts compile cleanly
        strata_src = strata_engine.build_strata_worker_source(release='v0.2.29', backend='rocm', arch='qwen4exp_q4_lite')
        compile(strata_src, 'strata-worker.py', 'exec')
        compile(vllm_engine.build_vllm_worker_source(), 'vllm-worker.py', 'exec')
        compile(audio_engine.build_audio_worker_source(), 'audio-worker.py', 'exec')
        compile(media_engine.build_media_worker_source(), 'media-worker.py', 'exec')

        vllm_args = vllm_engine.build_vllm_cli_args(
            python_exe='/usr/bin/python3',
            repository='Qwen/Qwen4-FP8',
            revision=SHA40,
            alias='qwen4-fp8',
            port=18500,
            api_key='sk-test',
            context=65536,
            quantization='fp8',
            task='embedding',
        )
        self.assertIn('--quantization', vllm_args)
        self.assertIn('fp8', vllm_args)
        self.assertIn('--task', vllm_args)
        self.assertIn('embed', vllm_args)

    def test_strata_promoted_beyond_kaggle_to_all_compatible_platforms(self):
        pub = model_catalog.public()
        by_provider = {p['id']: p['models'] for p in pub['providers']}
        for pid in ('kaggle', 'radeon', 'modelscope-nvidia', 'modelscope-amd', 'colab-a100', 'local-gpu'):
            self.assertIn('qwen4-35b-strata-balanced', by_provider[pid], f'missing strata balanced on {pid}')
            self.assertIn('qwen4-35b-strata-compact', by_provider[pid], f'missing strata compact on {pid}')
        self.assertIn('qwen4-35b-strata-compact', by_provider['colab-t4'])

    def test_inspect_and_persist_vllm_audio_and_video_repos(self):
        class FakeClient:
            def __init__(self, payloads):
                self._payloads = payloads

            def get(self, url, timeout=None, headers=None):
                for key, data in self._payloads.items():
                    if key in url:
                        return _FakeResp(200, data)
                return _FakeResp(404, {})

        with tempfile.TemporaryDirectory(prefix='aetherhub-p2-') as tmp:
            cfg = {'workbench_root': tmp}

            # 1. Pure Safetensors FP8 repo with no companion GGUF -> vLLM
            vllm_client = FakeClient({
                '/api/models/Org/DayZero-14B-FP8?': {
                    'id': 'Org/DayZero-14B-FP8',
                    'sha': SHA40,
                    'tags': ['transformers', 'safetensors', 'fp8'],
                    'siblings': [
                        {'rfilename': 'model-00001-of-00002.safetensors', 'lfs': {'size': 7_000_000_000}},
                        {'rfilename': 'model-00002-of-00002.safetensors', 'lfs': {'size': 7_000_000_000}},
                    ],
                },
            })
            ins_vllm = hf_hub.inspect_hf_url('Org/DayZero-14B-FP8', http_client=vllm_client)
            self.assertEqual(ins_vllm['kind'], 'safetensors')
            self.assertEqual(ins_vllm['engine'], 'vllm')
            self.assertEqual(ins_vllm['quantization'], 'fp8')
            added_vllm = hf_hub.add_custom_model(cfg, {
                'repository': ins_vllm['repository'],
                'revision': ins_vllm['revision'],
                'engine': 'vllm',
                'quantization': ins_vllm['quantization'],
                'download_gib': ins_vllm['download_gib'],
                'min_vram_gib': ins_vllm['min_vram_gib'],
            })
            self.assertEqual(added_vllm['engine'], 'vllm')
            self.assertIn('vLLM', added_vllm['uses'])

            # 2. Whisper ASR audio repo -> audio engine
            asr_client = FakeClient({
                '/api/models/openai/whisper-large-v3-turbo?': {
                    'id': 'openai/whisper-large-v3-turbo',
                    'sha': SHA40,
                    'pipeline_tag': 'automatic-speech-recognition',
                    'tags': ['whisper', 'automatic-speech-recognition'],
                    'siblings': [{'rfilename': 'model.safetensors', 'lfs': {'size': 1_600_000_000}}],
                },
            })
            ins_asr = hf_hub.inspect_hf_url('openai/whisper-large-v3-turbo', http_client=asr_client)
            self.assertEqual(ins_asr['kind'], 'audio')
            self.assertEqual(ins_asr['task'], 'asr')
            added_asr = hf_hub.add_custom_model(cfg, {
                'repository': ins_asr['repository'],
                'revision': ins_asr['revision'],
                'engine': 'audio',
                'task': 'asr',
                'download_gib': ins_asr['download_gib'],
                'min_vram_gib': ins_asr['min_vram_gib'],
            })
            self.assertEqual(added_asr['engine'], 'audio')
            self.assertEqual(added_asr['task'], 'asr')

            # 3. Wan2.1 video repo -> media engine
            vid_client = FakeClient({
                '/api/models/Wan-AI/Wan2.1-T2V-1.3B?': {
                    'id': 'Wan-AI/Wan2.1-T2V-1.3B',
                    'sha': SHA40,
                    'pipeline_tag': 'text-to-video',
                    'tags': ['diffusers', 'text-to-video'],
                    'siblings': [{'rfilename': 'diffusion_pytorch_model.safetensors', 'lfs': {'size': 5_000_000_000}}],
                },
            })
            ins_vid = hf_hub.inspect_hf_url('Wan-AI/Wan2.1-T2V-1.3B', http_client=vid_client)
            self.assertEqual(ins_vid['kind'], 'video_model')
            self.assertEqual(ins_vid['engine'], 'media')
            self.assertEqual(ins_vid['task'], 'video')
            added_vid = hf_hub.add_custom_model(cfg, {
                'repository': ins_vid['repository'],
                'revision': ins_vid['revision'],
                'engine': 'media',
                'task': 'video',
                'download_gib': ins_vid['download_gib'],
                'min_vram_gib': ins_vid['min_vram_gib'],
            })
            self.assertEqual(added_vid['engine'], 'media')
            self.assertEqual(added_vid['task'], 'video')

            # Catalog must validate cleanly with all 3 new engine types
            pub = model_catalog.public(cfg)
            ids = {m['id'] for m in pub['models']}
            self.assertTrue({added_vllm['id'], added_asr['id'], added_vid['id']}.issubset(ids))


class Phase2GatewayMediaAudioHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_engines_endpoint_and_v1_audio_and_videos_passthrough(self):
        async def handle_transcriptions(request):
            data = await request.post()
            raw = data['file'].file.read()
            return web.json_response({'text': f'transcribed:{len(raw)}:{data.get("model")}'})

        async def handle_speech(request):
            body = await request.json()
            return web.Response(body=b'RIFF_FAKE_WAV_' + str(body.get('input', '')).encode('utf8'), content_type='audio/wav')

        async def handle_videos_create(request):
            body = await request.json()
            return web.json_response({'id': 'vid_abc123', 'status': 'running', 'prompt': body.get('prompt')}, status=202)

        async def handle_videos_get(request):
            return web.json_response({'id': request.match_info['job_id'], 'status': 'completed', 'bytes': 4096})

        up_app = web.Application()
        up_app.router.add_post('/v1/audio/transcriptions', handle_transcriptions)
        up_app.router.add_post('/v1/audio/speech', handle_speech)
        up_app.router.add_post('/v1/videos/generations', handle_videos_create)
        up_app.router.add_get('/v1/videos/{job_id}', handle_videos_get)
        up_server = TestServer(up_app)
        await up_server.start_server()
        try:
            with tempfile.TemporaryDirectory(prefix='aetherhub-gw-p2-') as tmp:
                tmp_path = Path(tmp)
                (tmp_path / 'config.json').write_text(json.dumps({'host': '127.0.0.1', 'port': 18090}), encoding='utf8')
                cfg = {'host': '127.0.0.1', 'port': 18090, 'workbench_root': tmp}
                app = create_app(cfg, jobs=JobManager(tmp_path, cfg))
                async with TestClient(TestServer(app)) as client:
                    base_headers = {'Host': '127.0.0.1:18090'}
                    eng_resp = await client.get('/api/engines', headers=base_headers)
                    self.assertEqual(eng_resp.status, 200)
                    eng_ids = {e['id'] for e in (await eng_resp.json())['engines']}
                    self.assertIn('strata', eng_ids)
                    self.assertIn('vllm', eng_ids)
                    self.assertIn('audio', eng_ids)

                    st_data = await (await client.get('/api/state', headers=base_headers)).json()
                    csrf = st_data['csrf']
                    post_headers = {
                        'Host': '127.0.0.1:18090',
                        'Origin': 'http://127.0.0.1:18090',
                        'X-Workbench-Token': csrf,
                    }
                    master_key = (await (await client.post('/api/gateway/key', headers=post_headers, json={})).json())['api_key']

                    delivery = None
                    for route in app.router.routes():
                        for cell in (getattr(route.handler, '__closure__', None) or ()):
                            if hasattr(cell.cell_contents, 'delivery'):
                                delivery = cell.cell_contents.delivery
                                break
                        if delivery is not None:
                            break
                    self.assertIsNotNone(delivery)
                    delivery.data['services']['svc-omni'] = {
                        'id': 'svc-omni',
                        'kind': 'language',
                        'title': 'Omni Audio Video Test',
                        'machine': 'radeon',
                        'status': 'ready',
                        'base_url': str(up_server.make_url('/v1')),
                        'model': 'omni-model',
                        'client_model_id': 'omni-model',
                        'api_key': '',
                    }
                    auth_h = {'Host': '127.0.0.1:18090', 'Authorization': 'Bearer ' + master_key}

                    # 1. ASR /v1/audio/transcriptions
                    form = FormData()
                    form.add_field('model', 'omni-model')
                    form.add_field('file', b'12345678', filename='clip.wav', content_type='audio/wav')
                    r_asr = await client.post('/v1/audio/transcriptions', headers=auth_h, data=form)
                    self.assertEqual(r_asr.status, 200)
                    self.assertEqual((await r_asr.json())['text'], 'transcribed:8:omni-model')

                    # 2. TTS /v1/audio/speech
                    r_tts = await client.post('/v1/audio/speech', headers=auth_h, json={'model': 'omni-model', 'input': 'hello'})
                    self.assertEqual(r_tts.status, 200)
                    self.assertEqual(await r_tts.read(), b'RIFF_FAKE_WAV_hello')

                    # 3. Video /v1/videos/generations + /v1/videos/{job_id}
                    r_v1 = await client.post('/v1/videos/generations', headers=auth_h, json={'model': 'omni-model', 'prompt': 'cat'})
                    self.assertEqual(r_v1.status, 202)
                    v_data = await r_v1.json()
                    self.assertEqual(v_data['id'], 'vid_abc123')
                    r_v2 = await client.get('/v1/videos/vid_abc123', headers=auth_h)
                    self.assertEqual(r_v2.status, 200)
                    self.assertEqual((await r_v2.json())['status'], 'completed')
        finally:
            await up_server.close()


class Phase3OpenSourcePortabilityTests(unittest.TestCase):
    def test_zero_hardcoded_personal_paths_in_runnable_python_and_config_example(self):
        scan_files = list(ROOT.glob('*.py'))
        for pkg in ('compute', 'engines', 'routes', 'services', 'recipes'):
            folder = ROOT / pkg
            if folder.is_dir():
                scan_files.extend(folder.rglob('*.py'))
        offenders = []
        for path in scan_files:
            text = path.read_text(encoding='utf8', errors='replace')
            for forbidden in ('D:/Cache', 'D:/codex', 'D:/AI/'):
                if forbidden in text:
                    offenders.append(f'{path.relative_to(ROOT).as_posix()}: {forbidden}')
        self.assertEqual(offenders, [], f'Found hardcoded personal paths: {offenders}')

        cfg_example = (ROOT / 'config.example.json').read_text(encoding='utf8')
        for forbidden in ('D:/', 'SillyTavern', '听雨楼', 'colab-replica', 'colab-qwen38'):
            self.assertNotIn(forbidden, cfg_example)

    def test_portable_cache_dir_and_self_contained_colab_runtime(self):
        with tempfile.TemporaryDirectory(prefix='aetherhub-p3-') as tmp:
            cfg = {'workbench_root': tmp}
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop('AETHERHUB_CACHE_DIR', None)
                self.assertEqual(runtime_versions.cache_dir(cfg), Path(tmp) / 'private/cache')
            with mock.patch.dict(os.environ, {'AETHERHUB_CACHE_DIR': tmp}):
                self.assertEqual(runtime_versions.cache_dir(cfg), Path(tmp))

            # Self-contained Colab helper works even when replica_root does not exist at all!
            missing_dir = Path(tmp) / 'nonexistent-colab-replica'
            settings_mod, creds_fn, exec_fn, owned_fn = colab_runtime.resolve_colab_helpers(missing_dir)
            self.assertTrue(callable(creds_fn))
            self.assertTrue(callable(exec_fn))
            self.assertTrue(callable(owned_fn))
            self.assertTrue(hasattr(settings_mod, 'CONFIG_DIR'))
            self.assertTrue(hasattr(settings_mod, 'ACCOUNTS'))

    def test_cross_platform_login_store_posix_roundtrip_and_oss_packaging_files(self):
        spec = importlib.util.spec_from_file_location('ms_recovery_core_p3', ROOT / 'recipes/modelscope/recovery_core.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory(prefix='aetherhub-posix-') as tmp:
            store = mod.LoginStore(root=Path(tmp))
            sample_cookies = [{'name': 'csrf_token', 'value': 'test-val', 'domain': '.modelscope.cn'}]
            with mock.patch.object(mod, '_use_dpapi', return_value=False):
                store.save(sample_cookies)
                loaded = store.load()
            self.assertEqual(loaded, sample_cookies)

        # Verify Apache-2.0 LICENSE, NOTICE, and pyproject.toml metadata
        self.assertIn('Apache License', (ROOT / 'LICENSE').read_text(encoding='utf8'))
        self.assertIn('AetherHub', (ROOT / 'NOTICE').read_text(encoding='utf8'))
        pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf8'))
        self.assertEqual(pyproject['project']['name'], 'aetherhub')
        self.assertEqual(pyproject['project']['license']['text'], 'Apache-2.0')
        self.assertEqual(pyproject['project']['scripts']['aetherhub'], 'desktop:main')


if __name__ == '__main__':
    unittest.main()
