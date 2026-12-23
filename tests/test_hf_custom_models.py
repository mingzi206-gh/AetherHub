"""Tests for Hugging Face GGUF custom model hub, external app connector, and API endpoints."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import urllib.request

from aiohttp.test_utils import TestClient, TestServer
import requests

from app import create_app
import colab_adapter
from gateway import Attention
import hf_hub
from jobs import JobManager
import language_options
import model_catalog
import modelscope_adapter


SAMPLE_SHA = 'a' * 40
SAMPLE_OID_Q4 = '1' * 64
SAMPLE_OID_Q8 = '2' * 64


def _mock_hub_payload():
    return {
        'id': 'Bartowski/Qwen2.5-7B-Instruct-GGUF',
        'sha': SAMPLE_SHA,
        'tags': ['gguf', 'qwen2', 'license:apache-2.0'],
        'cardData': {'license': 'apache-2.0'},
        'siblings': [
            {
                'rfilename': 'Qwen2.5-7B-Instruct-Q8_0.gguf',
                'lfs': {'oid': SAMPLE_OID_Q8, 'size': int(8.1 * (1024 ** 3))},
            },
            {
                'rfilename': 'Qwen2.5-7B-Instruct-Q4_K_M.gguf',
                'lfs': {'sha256': SAMPLE_OID_Q4, 'size': int(4.68 * (1024 ** 3)), 'pointerSize': 135},
            },
            {
                'rfilename': 'mmproj-Qwen2.5-7B-f16.gguf',
                'lfs': {'oid': '3' * 64, 'size': 600_000_000},
            },
            {
                'rfilename': 'Qwen2.5-7B-F16-00001-of-00004.gguf',
                'lfs': {'oid': '4' * 64, 'size': 4_000_000_000},
            },
            {
                'rfilename': 'README.md',
                'size': 2048,
            },
        ],
    }


class _FakeResponse:
    def __init__(self, status_code=200, data=None):
        self.status_code = status_code
        self._data = data or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f'HTTP {self.status_code}')

    def json(self):
        return self._data


class HfHubUnitTests(unittest.TestCase):
    def test_image_pipeline_is_rejected_but_vision_language_still_inspects(self):
        client = mock.Mock()
        for pipeline in ('text-to-image', 'image-text-to-text'):
            payload = {**_mock_hub_payload(), 'pipeline_tag': pipeline}
            client.get.return_value = _FakeResponse(200, payload)
            if pipeline == 'text-to-image':
                with self.assertRaisesRegex(Attention, '生图.*ComfyUI'):
                    hf_hub.inspect_hf_repo('Owner/Generic-GGUF', http_client=client)
            else:
                self.assertTrue(hf_hub.inspect_hf_repo('Owner/Generic-GGUF', http_client=client)['files'])

    def test_old_image_entry_stays_visible_but_cannot_submit_language_job(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {'workbench_root': directory}
            payload = {'repository': 'Owner/Chat-GGUF', 'revision': SAMPLE_SHA,
                       'filename': 'Chat-Q4_K_M.gguf', 'bytes': 1_024_000, 'sha256': SAMPLE_OID_Q4}
            added = hf_hub.add_custom_model(config, payload)
            path = hf_hub.custom_store_path(config)
            record = json.loads(path.read_text(encoding='utf8'))[0]
            image = {**payload, 'repository': 'chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized',
                     'filename': 'qwen-image-2.1-step90000-Q4_K_M.gguf'}
            record['model']['source'] = image['repository']
            record['manifest'].update(image)
            path.write_text(json.dumps([record]), encoding='utf8')
            saved = path.read_bytes()

            with self.assertRaisesRegex(Attention, '生图.*ComfyUI'):
                model_catalog.validate(
                    {'provider': 'modelscope-nvidia', 'model': added['id'], 'context': 8192},
                    config=config,
                    for_deployment=True,
                )
            catalog = model_catalog.public(config)
            self.assertIn('生图', next(m for m in catalog['models'] if m['id'] == added['id'])['deployment_issue'])
            self.assertTrue(all(added['id'] not in p['models'] for p in catalog['providers']))
            with self.assertRaisesRegex(Attention, '生图.*ComfyUI'):
                hf_hub.add_custom_model(config, image)
            self.assertEqual(path.read_bytes(), saved)

    def test_parse_hf_input_variants_and_rejections(self):
        self.assertEqual(
            hf_hub.parse_hf_input('Qwen/Qwen2.5-7B-Instruct-GGUF'),
            {
                'repository': 'Qwen/Qwen2.5-7B-Instruct-GGUF',
                'preferred_file': None,
                'requested_revision': None,
            },
        )
        blob_url = (
            f'https://hf-mirror.com/Bartowski/Qwen2.5-7B-Instruct-GGUF/blob/'
            f'{SAMPLE_SHA}/Qwen2.5-7B-Instruct-Q8_0.gguf'
        )
        self.assertEqual(
            hf_hub.parse_hf_input(blob_url),
            {
                'repository': 'Bartowski/Qwen2.5-7B-Instruct-GGUF',
                'preferred_file': 'Qwen2.5-7B-Instruct-Q8_0.gguf',
                'requested_revision': SAMPLE_SHA,
            },
        )
        resolve_url = 'huggingface.co/Owner/Repo.git/resolve/main/model-Q4_K_M.gguf'
        self.assertEqual(
            hf_hub.parse_hf_input(resolve_url)['repository'],
            'Owner/Repo',
        )
        for invalid in ('', 'just-one-part', 'https://evil.example.com/a/b', '../etc/passwd', 'a/..'):
            with self.assertRaises(Attention):
                hf_hub.parse_hf_input(invalid)

    def test_inspect_hf_repo_mirror_fallback_and_filtering(self):
        calls = []

        class FallbackClient:
            def get(self, url, timeout=None, headers=None):
                calls.append(url)
                if 'huggingface.co' in url:
                    raise requests.ConnectTimeout('official timed out')
                return _FakeResponse(200, _mock_hub_payload())

        result = hf_hub.inspect_hf_repo(
            'Bartowski/Qwen2.5-7B-Instruct-GGUF',
            mirror_preference='auto',
            http_client=FallbackClient(),
        )
        self.assertEqual(len(calls), 2)
        self.assertEqual(result['metadata_source'], 'hf-mirror.com')
        self.assertEqual(result['revision'], SAMPLE_SHA)
        self.assertEqual(result['family'], 'Qwen')
        self.assertEqual(result['skipped_aux'], 1)
        self.assertEqual(result['skipped_shards'], 1)
        self.assertEqual([f['quant'] for f in result['files']], ['Q4_K_M', 'Q8_0'])
        self.assertEqual([f['sha256'] for f in result['files']], [SAMPLE_OID_Q4, SAMPLE_OID_Q8])
        q4 = result['files'][0]
        self.assertEqual(q4['params'], 7)
        self.assertIn('colab-t4', q4['compatible_providers'])
        self.assertIn('modelscope-nvidia', q4['compatible_providers'])

    def test_rate_limited_source_falls_back_and_reports_retry(self):
        repo = 'Bartowski/Qwen2.5-7B-Instruct-GGUF'
        client = mock.Mock()
        client.get.side_effect = [_FakeResponse(429), _FakeResponse(200, _mock_hub_payload())]
        self.assertEqual(hf_hub.inspect_hf_repo(repo, http_client=client)['metadata_source'], 'hf-mirror.com')

        client.get.side_effect = [_FakeResponse(429), _FakeResponse(429)]
        with self.assertRaisesRegex(Attention, 'HTTP 429.*稍后重试'):
            hf_hub.inspect_hf_repo(repo, http_client=client)

    def test_unavailable_proxy_retries_the_same_source_directly(self):
        routes = []

        def send(request, **kwargs):
            routes.append((request.url, kwargs['proxies'].get('https')))
            if kwargs['proxies']:
                raise requests.exceptions.ProxyError('proxy is unavailable')
            return _FakeResponse(200, _mock_hub_payload())

        repo = 'Bartowski/Qwen2.5-7B-Instruct-GGUF'
        target_url = f'https://huggingface.co/api/models/{repo}?blobs=true'
        proxy = 'http://127.0.0.1:12334'
        with mock.patch('hf_hub._metadata_proxy', return_value=proxy), \
                mock.patch.object(requests.Session, 'send', side_effect=send):
            result = hf_hub.inspect_hf_repo(repo, mirror_preference='official')

        self.assertEqual(result['metadata_source'], 'huggingface.co')
        self.assertEqual(routes, [(target_url, proxy), (target_url, None)])

    def test_custom_model_persistence_worker_generation_and_static_isolation(self):
        static_count = len(model_catalog.public()['models'])
        with tempfile.TemporaryDirectory(prefix='aetherhub-hf-') as tmp:
            config = {
                'workbench_root': tmp,
                'colab_root': tmp,
                'active_language': {'provider': 'kaggle', 'model': 'qwen27-q4', 'context': 32768},
            }
            added = hf_hub.add_custom_model(config, {
                'repository': 'Bartowski/Qwen2.5-7B-Instruct-GGUF',
                'revision': SAMPLE_SHA,
                'filename': 'Qwen2.5-7B-Instruct-Q4_K_M.gguf',
                'bytes': 5_025_111_040,
                'sha256': SAMPLE_OID_Q4,
                'params': 7,
                'min_vram_gib': 8,
            })
            self.assertTrue(added['custom'])
            self.assertEqual(len(model_catalog.public()['models']), static_count)
            merged = model_catalog.public(config)
            self.assertEqual(len(merged['models']), static_count + 1)
            self.assertTrue(model_catalog.validate_deployments(config=config))

            selection = {'provider': 'modelscope-nvidia', 'model': added['id'], 'context': 8192}
            validated = model_catalog.validate(selection, config=config)
            self.assertEqual(validated['model'], added['id'])

            # Verify cloud worker scripts include the custom HF manifest cleanly.
            kaggle_tpl = (
                'from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler\n'
                'MODEL="old-model"\n'
                'API_KEY="old-secret"\n'
                'OLLAMA_CONTEXT_LENGTH="32768"\n'
                "with requests.post('http://127.0.0.1:11434/api/pull', stream=True) as r:\n pass\n"
                "print('MODEL_DOWNLOADED', flush=True)\n"
                'import threading,hmac,re\n'
                'class H:\n'
                "  if self.path.split('?')[0] not in ['/v1/models']:return\n"
                'while True:\n'
                '  time.sleep(10)\n'
            )
            kaggle_src = language_options.kaggle_service_source(
                kaggle_tpl, 'old-secret', 'new-secret',
                selection={'provider': 'kaggle', 'model': added['id'], 'context': 8192},
                config=config,
            )
            self.assertIn('Qwen2.5-7B-Instruct-Q4_K_M.gguf', kaggle_src)

            nvidia_tpl = (Path(__file__).resolve().parent.parent / 'modelscope-nvidia-worker.py').read_text(encoding='utf8')
            nvidia_src = modelscope_adapter.nvidia_source(nvidia_tpl, validated, config=config)
            self.assertIn(SAMPLE_OID_Q4, nvidia_src)

            colab_tpl = (
                "ROOT = Path('/content')\n"
                "MODEL_NAME = 'old.gguf'\n"
                "MODEL_REPO = 'old/repo'\n"
                "MODEL_REVISION = '" + ('0' * 40) + "'\n"
                "MODEL_SHA256 = '" + ('0' * 64) + "'\n"
                "MODEL_SIZE = 100\n"
            )
            colab_manifest = model_catalog.manifest({'provider': 'colab-t4', 'model': added['id'], 'context': 8192}, config=config)
            colab_src = colab_adapter.deployment_source(
                colab_tpl, '/content/custom-hf', 'colab-secret', 8192,
                artifact=colab_manifest, alias=added['alias'], port=18500,
            )
            self.assertIn('Bartowski/Qwen2.5-7B-Instruct-GGUF', colab_src)

            # Active model cannot be deleted while bound.
            config['active_language'] = validated
            with self.assertRaises(Attention):
                hf_hub.remove_custom_model(config, added['id'])

            # Switching active_language allows clean removal.
            config['active_language'] = {'provider': 'kaggle', 'model': 'qwen27-q4', 'context': 32768}
            removed = hf_hub.remove_custom_model(config, added['id'])
            self.assertEqual(removed['removed'], added['id'])
            self.assertEqual(len(model_catalog.public(config)['models']), static_count)


class AetherHubApiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='aetherhub-api-')
        self.root = Path(self.tmp.name)
        self.config = {
            'host': '127.0.0.1',
            'port': 18090,
            'workbench_root': str(self.root),
            'tavern_root': str(self.root / 'missing-tavern'),
            'modules': [{
                'id': 'tingyulou',
                'title': '听雨楼',
                'application': 'SillyTavern',
                'url': 'http://127.0.0.1:8000/',
            }],
            'language_selection': {'provider': 'radeon', 'model': 'qwen27-q6', 'context': 131072},
            'active_language': {'provider': 'kaggle', 'model': 'qwen27-q4', 'context': 32768},
        }
        (self.root / 'config.json').write_text(
            json.dumps({k: v for k, v in self.config.items() if k != 'workbench_root'}),
            encoding='utf8',
        )
        self.probe_patch = mock.patch('providers.probe', return_value={
            name: {'ready': False, 'label': '未启动', 'url': ''}
            for name in ('language', 'image', 'tavern', 'magpie')
        })
        self.probe_patch.start()
        manager = JobManager(self.root, self.config)
        app = create_app(self.config, manager)
        self.server = TestServer(app)
        self.client = TestClient(self.server)
        await self.client.start_server()
        self.host_header = '127.0.0.1:18090'
        self.origin = 'http://127.0.0.1:18090'

    async def asyncTearDown(self):
        await self.client.close()
        self.probe_patch.stop()
        self.tmp.cleanup()

    def _headers(self, csrf):
        return {
            'Host': self.host_header,
            'Origin': self.origin,
            'X-Workbench-Token': csrf,
        }

    async def test_official_repo_inspection_uses_windows_proxy_with_no_proxy_env(self):
        repo = 'Bartowski/Qwen2.5-7B-Instruct-GGUF'
        target_url = f'https://huggingface.co/api/models/{repo}?blobs=true'
        proxy = 'http://127.0.0.1:12334'
        response = await self.client.get('/api/state', headers={'Host': self.host_header})
        headers = self._headers((await response.json())['csrf'])

        def send(request, **kwargs):
            self.assertEqual(request.url, target_url)
            if kwargs['proxies'].get('https') != proxy:
                raise requests.ConnectTimeout('official direct timed out')
            return _FakeResponse(200, _mock_hub_payload())

        with mock.patch.dict(os.environ, {'NO_PROXY': '127.0.0.1,localhost'}, clear=True), \
                mock.patch.object(urllib.request, 'getproxies_registry', return_value={'https': proxy}, create=True), \
                mock.patch.object(urllib.request, 'proxy_bypass_registry', return_value=False, create=True), \
                mock.patch.object(requests.Session, 'send', side_effect=send):
            response = await self.client.post('/api/hf/inspect', json={'repo': repo, 'mirror': 'official'}, headers=headers)

        result = await response.json()
        self.assertEqual(response.status, 200, result)
        self.assertEqual(result['metadata_source'], 'huggingface.co')
        self.assertEqual(result['files'][0]['sha256'], SAMPLE_OID_Q4)

    async def test_brand_csrf_hf_endpoints_and_custom_model_lifecycle(self):
        resp = await self.client.get('/api/state', headers={'Host': self.host_header})
        self.assertEqual(resp.status, 200)
        state = await resp.json()
        self.assertEqual(state['brand'], 'AetherHub')
        self.assertEqual(state['version'], 4)
        self.assertEqual(state['gateway']['base_url'], f'{self.origin}/v1')
        csrf = state['csrf']

        # Missing CSRF token is blocked with 403.
        forbidden = await self.client.post(
            '/api/hf/inspect',
            json={'repo': 'Qwen/Qwen2.5-7B-Instruct-GGUF'},
            headers={'Host': self.host_header, 'Origin': self.origin},
        )
        self.assertEqual(forbidden.status, 403)

        with mock.patch('hf_hub.inspect_hf_repo', return_value={
            'repository': 'Bartowski/Qwen2.5-7B-Instruct-GGUF',
            'revision': SAMPLE_SHA,
            'family': 'Qwen',
            'license': 'apache-2.0',
            'metadata_source': 'hf-mirror.com',
            'source_url': 'https://huggingface.co/Bartowski/Qwen2.5-7B-Instruct-GGUF',
            'preferred_file': None,
            'skipped_shards': 0,
            'skipped_aux': 0,
            'files': [{
                'filename': 'Qwen2.5-7B-Instruct-Q4_K_M.gguf',
                'quant': 'Q4_K_M',
                'bytes': 5_025_111_040,
                'sha256': SAMPLE_OID_Q4,
                'download_gib': 4.68,
                'min_vram_gib': 8,
                'params': 7,
                'compatible_providers': ['local-gpu', 'colab-t4', 'modelscope-nvidia', 'kaggle', 'modelscope-amd'],
                'recommended': True,
                'preferred': False,
            }],
        }):
            inspected = await self.client.post(
                '/api/hf/inspect',
                json={'repo': 'Bartowski/Qwen2.5-7B-Instruct-GGUF', 'mirror': 'mirror'},
                headers=self._headers(csrf),
            )
            self.assertEqual(inspected.status, 200)
            inspected_data = await inspected.json()
            self.assertEqual(inspected_data['files'][0]['quant'], 'Q4_K_M')

        add_resp = await self.client.post(
            '/api/models/custom',
            json={
                'repository': 'Bartowski/Qwen2.5-7B-Instruct-GGUF',
                'revision': SAMPLE_SHA,
                'filename': 'Qwen2.5-7B-Instruct-Q4_K_M.gguf',
                'bytes': 5_025_111_040,
                'sha256': SAMPLE_OID_Q4,
                'params': 7,
                'min_vram_gib': 8,
            },
            headers=self._headers(csrf),
        )
        self.assertEqual(add_resp.status, 200)
        added_payload = await add_resp.json()
        custom_id = added_payload['model']['id']
        self.assertTrue(any(m['id'] == custom_id for m in added_payload['catalog']['models']))

        # Delete custom model cleanly.
        del_resp = await self.client.post(
            '/api/models/custom/delete',
            json={'id': custom_id},
            headers=self._headers(csrf),
        )
        self.assertEqual(del_resp.status, 200)
        del_data = await del_resp.json()
        self.assertEqual(del_data['removed'], custom_id)


if __name__ == '__main__':
    unittest.main()
