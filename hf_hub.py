"""Hugging Face GGUF repository inspector and user custom model registry."""
from contextlib import nullcontext
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import threading
import urllib.request
from urllib.parse import unquote, urljoin, urlsplit

import requests

from gateway import Attention, atomic_json, session

ROOT = Path(__file__).resolve().parent
LOCK = threading.RLock()

HF_ENDPOINTS = (
    ('huggingface.co', 'https://huggingface.co'),
    ('hf-mirror.com', 'https://hf-mirror.com'),
)
HF_OFFICIAL_HOSTS = frozenset({'huggingface.co', 'www.huggingface.co'})
HF_HOSTS = {'huggingface.co', 'www.huggingface.co', 'hf-mirror.com'}
MODELSCOPE_HOSTS = {'modelscope.cn', 'www.modelscope.cn', 'modelscope.ai', 'www.modelscope.ai'}
SUPPORTED_MODEL_HOSTS = HF_HOSTS | MODELSCOPE_HOSTS
MODELSCOPE_API_BASE = 'https://www.modelscope.cn'


def _is_official_hf_url(url):
    parsed = urlsplit(str(url or ''))
    return parsed.scheme.lower() == 'https' and (parsed.hostname or '').lower() in HF_OFFICIAL_HOSTS


def _is_official_modelscope_url(url):
    parsed = urlsplit(str(url or ''))
    return parsed.scheme.lower() == 'https' and (parsed.hostname or '').lower() in MODELSCOPE_HOSTS

QUANT_PATTERNS = (
    ('IQ1_S', 1.6), ('IQ1_M', 1.8),
    ('IQ2_XXS', 2.1), ('IQ2_XS', 2.3), ('IQ2_S', 2.5), ('IQ2_M', 2.7), ('Q2_K_S', 2.8), ('Q2_K', 3.0),
    ('IQ3_XXS', 3.1), ('IQ3_XS', 3.3), ('IQ3_S', 3.5), ('IQ3_M', 3.7),
    ('Q3_K_S', 3.5), ('Q3_K_M', 3.9), ('Q3_K_L', 4.3),
    ('IQ4_XS', 4.3), ('IQ4_NL', 4.5),
    ('Q4_0', 4.5), ('Q4_1', 5.0), ('Q4_K_S', 4.6), ('Q4_K_M', 4.85), ('Q4_K_L', 5.1),
    ('Q5_0', 5.5), ('Q5_1', 6.0), ('Q5_K_S', 5.6), ('Q5_K_M', 5.8), ('Q5_K_L', 6.1),
    ('Q6_K_P', 6.6), ('Q6_K', 6.6),
    ('Q8_0', 8.5),
    ('BF16', 16.0), ('F16', 16.0), ('FP16', 16.0), ('F32', 32.0),
)

SHARD_RE = re.compile(r'-\d{5}-of-\d{5}\.gguf$', re.IGNORECASE)
SHARD_SPLIT_RE = re.compile(r'^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$', re.IGNORECASE)
COMPANION_GGUF_OWNERS = ('unsloth', 'ggml-org', 'mradermacher', 'bartowski')
HYBRID_NVIDIA_MAX_GIB = 36.0
QWEN_IMAGE_NAME = re.compile(r'^qwen[-_.]image(?:[-_.]|$)', re.IGNORECASE)
IMAGE_PIPELINES = {
    'text-to-image',
    'image-to-image',
    'image-editing',
    'image-text-to-image',
    'unconditional-image-generation',
}
IMAGE_IMPORT_ISSUE = '这是生图权重，请在 ComfyUI 等生图工具中使用。此入口用于部署聊天模型。'
FAMILY_HINTS = (
    ('qwen', 'Qwen'), ('deepseek', 'DeepSeek'), ('llama', 'Llama'),
    ('gemma', 'Gemma'), ('mistral', 'Mistral'), ('mixtral', 'Mixtral'),
    ('phi', 'Phi'), ('yi-', 'Yi'), ('glm', 'GLM'), ('internlm', 'InternLM'),
    ('command-r', 'Cohere'), ('nemotron', 'Nemotron'), ('smollm', 'SmolLM'),
)

CUSTOM_REMOTE_BASE = 18500
CUSTOM_NVIDIA_LOCAL_BASE = 19000
CUSTOM_AMD_LOCAL_BASE = 19500


def custom_store_path(config=None):
    base = Path((config or {}).get('workbench_root', ROOT))
    return base / 'private/custom-models.json'


def is_safe_gguf_relpath(path):
    """Validate a safe relative POSIX GGUF or Strata path (root file or up to 2 nested subfolders)."""
    if not isinstance(path, str) or not path or any(ord(c) < 32 for c in path):
        return False
    if '\\' in path or path.startswith('/') or path.endswith('/') or '//' in path:
        return False
    if not path.lower().endswith(('.gguf', '.strata')):
        return False
    parts = path.split('/')
    if not (1 <= len(parts) <= 3):
        return False
    for segment in parts:
        if (not segment or segment in {'.', '..'} or any(c in segment for c in ':<>"|?*') or
                segment.endswith((' ', '.'))):
            return False
    return True


def image_import_issue(repository, filename=None, pipeline=None):
    """Recognize declared image pipelines and older saved Qwen-Image artifacts."""
    if isinstance(pipeline, str) and pipeline.lower() in IMAGE_PIPELINES:
        return IMAGE_IMPORT_ISSUE
    basename = (filename or '').rsplit('/', 1)[-1]
    if QWEN_IMAGE_NAME.match(repository.rsplit('/', 1)[-1]) or QWEN_IMAGE_NAME.match(basename):
        return IMAGE_IMPORT_ISSUE
    return None


def parse_hf_input(raw):
    """Parse 'owner/repo' or full Hugging Face / hf-mirror / ModelScope URLs into repo + optional file."""
    if not isinstance(raw, str) or not raw.strip():
        raise Attention('请输入 Hugging Face / 魔搭仓库名称（如 owner/repo）或模型链接。')
    text = raw.strip()
    if any(ord(c) < 32 for c in text):
        raise Attention('输入包含无效控制字符。')

    preferred_file = None
    revision = None
    source_platform = None
    bare_prefixes = (
        'huggingface.co/', 'www.huggingface.co/', 'hf-mirror.com/',
        'modelscope.cn/', 'www.modelscope.cn/', 'modelscope.ai/', 'www.modelscope.ai/',
    )

    if '://' in text or text.lower().startswith(bare_prefixes):
        if '://' not in text:
            text = 'https://' + text
        parsed = urlsplit(text)
        host = (parsed.hostname or '').lower()
        if host not in SUPPORTED_MODEL_HOSTS:
            raise Attention('仅支持 huggingface.co、hf-mirror.com 或 modelscope.cn / modelscope.ai 的模型仓库链接。')
        parts = [unquote(p) for p in parsed.path.split('/') if p]
        if parts and parts[0].lower() == 'models':
            parts = parts[1:]
        if len(parts) < 2:
            raise Attention('链接未包含完整的 owner/repo 仓库路径。')
        owner, repo = parts[0], parts[1]
        if repo.endswith('.git'):
            repo = repo[:-4]
        if host in MODELSCOPE_HOSTS:
            source_platform = 'modelscope'
            if len(parts) >= 4 and parts[2] == 'resolve':
                if re.fullmatch(r'[0-9a-f]{40}', parts[3]):
                    revision = parts[3]
                if len(parts) >= 5:
                    candidate = '/'.join(parts[4:])
                    if is_safe_gguf_relpath(candidate):
                        preferred_file = candidate
            elif len(parts) >= 5 and parts[2] == 'file' and parts[3] == 'view':
                if re.fullmatch(r'[0-9a-f]{40}', parts[4]):
                    revision = parts[4]
                if len(parts) >= 6:
                    candidate = '/'.join(parts[5:])
                    if is_safe_gguf_relpath(candidate):
                        preferred_file = candidate
        elif len(parts) >= 4 and parts[2] in {'blob', 'resolve', 'tree'}:
            rev_candidate = parts[3]
            if re.fullmatch(r'[0-9a-f]{40}', rev_candidate):
                revision = rev_candidate
            if len(parts) >= 5 and parts[2] in {'blob', 'resolve'}:
                candidate = '/'.join(parts[4:])
                if is_safe_gguf_relpath(candidate):
                    preferred_file = candidate
    else:
        cleaned = text.strip('/')
        parts = cleaned.split('/')
        if len(parts) != 2:
            raise Attention('仓库格式应为 owner/repo（例如 Qwen/Qwen2.5-7B-Instruct-GGUF）。')
        owner, repo = parts[0], parts[1]
        if repo.endswith('.git'):
            repo = repo[:-4]

    repository = f'{owner}/{repo}'
    if (not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository) or
            any(part in {'.', '..'} for part in (owner, repo))):
        raise Attention('仓库名称不合法，请使用标准的 owner/repo 格式。')

    result = {
        'repository': repository,
        'preferred_file': preferred_file,
        'requested_revision': revision,
    }
    if source_platform:
        result['source_platform'] = source_platform
    return result


def is_hf_space_input(raw):
    """Return True if raw input looks like a Hugging Face Space URL or space:owner/name reference."""
    if not isinstance(raw, str):
        return False
    text = raw.strip()
    if not text:
        return False
    low = text.lower()
    if low.startswith(('space:', 'spaces/')):
        return True
    if '://' in text or low.startswith(('huggingface.co/', 'hf-mirror.com/', 'www.huggingface.co/')):
        url = text if '://' in text else 'https://' + text
        parsed = urlsplit(url)
        host = (parsed.hostname or '').lower()
        parts = [p for p in parsed.path.split('/') if p]
        return host in {'huggingface.co', 'www.huggingface.co', 'hf-mirror.com'} and len(parts) >= 3 and parts[0].lower() == 'spaces'
    return False


def parse_hf_space_input(raw):
    """Parse a Hugging Face Space URL or 'space:owner/space' into normalized space_id."""
    if not isinstance(raw, str) or not raw.strip():
        raise Attention('请输入 Hugging Face Space 链接（如 https://huggingface.co/spaces/Lakonik/pi-H3）。')
    text = raw.strip()
    if any(ord(c) < 32 for c in text):
        raise Attention('输入包含无效控制字符。')

    if text.lower().startswith('space:'):
        parts = [p for p in text.split(':', 1)[1].strip('/').split('/') if p]
    elif text.lower().startswith('spaces/'):
        parts = [p for p in text.strip('/').split('/')[1:] if p]
    else:
        url = text if '://' in text else 'https://' + text
        parsed = urlsplit(url)
        host = (parsed.hostname or '').lower()
        if host not in {'huggingface.co', 'www.huggingface.co', 'hf-mirror.com'}:
            raise Attention('仅支持 huggingface.co 或 hf-mirror.com 的 Space 链接。')
        parts = [unquote(p) for p in parsed.path.split('/') if p]
        if not parts or parts[0].lower() != 'spaces':
            raise Attention('链接不是 Hugging Face Space（路径需以 /spaces/ 开头）。')
        parts = parts[1:]

    if len(parts) < 2:
        raise Attention('Space 链接缺少完整的 owner/space 路径。')
    owner, space = parts[0], parts[1]
    if space.endswith('.git'):
        space = space[:-4]
    space_id = f'{owner}/{space}'
    if (not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', space_id) or
            any(part in {'.', '..'} for part in (owner, space))):
        raise Attention('Space 标识不合法，应为标准的 owner/space 格式。')
    return {'space_id': space_id}


def _resolve_hub_tokens(config=None, *, allow_env=True):
    if config is not None or allow_env:
        import runtime_versions
        return runtime_versions.load_hub_tokens(config)
    return {'hf_token': '', 'modelscope_token': ''}


def detect_task(repository, filename='', pipeline=None, tags=None):
    """Classify GGUF model task as 'chat', 'embedding', or 'rerank'."""
    pipe = str(pipeline or '').strip().lower()
    tag_set = {str(t).strip().lower() for t in (tags or []) if isinstance(t, str)}
    haystack = f'{repository} {filename}'.lower()
    if (
        pipe in {'text-ranking', 'reranking'}
        or bool(tag_set & {'reranker', 'rerank', 'cross-encoder'})
        or 'rerank' in haystack
    ):
        return 'rerank'
    if (
        pipe in {'feature-extraction', 'sentence-similarity'}
        or bool(tag_set & {'embedding', 'embeddings', 'sentence-transformers', 'text-embeddings-inference'})
        or any(
            tok in haystack
            for tok in (
                '-embed', '_embed', 'embedding', 'bge-m3', 'bge-large', 'bge-base', 'bge-small',
                'nomic-embed', 'mxbai-embed', 'gte-qwen', 'e5-large', 'e5-mistral', 'jina-embeddings',
            )
        )
    ):
        return 'embedding'
    return 'chat'


def _pick_default_mmproj(aux_mmproj):
    """Select the best balanced mmproj companion (prefer Q8_0 -> BF16 -> F16 -> smallest)."""
    if not aux_mmproj:
        return None

    def _rank(item):
        name = str(item.get('filename') or '').lower()
        if 'q8_0' in name or 'q8-0' in name:
            tier = 0
        elif 'bf16' in name:
            tier = 1
        elif 'f16' in name or 'fp16' in name:
            tier = 2
        elif 'f32' in name:
            tier = 4
        else:
            tier = 3
        return (tier, int(item.get('bytes') or 0))

    return min(aux_mmproj, key=_rank)


def inspect_hf_space(raw_input, mirror_preference='auto', http_client=None, config=None):
    """Inspect a Hugging Face Space via API with official/mirror failover."""
    from compute import radeon_apps

    space_id = parse_hf_space_input(raw_input)['space_id']
    api_path = f'/api/spaces/{space_id}'
    endpoints = list(HF_ENDPOINTS)
    if mirror_preference == 'mirror':
        endpoints.reverse()
    elif mirror_preference == 'official':
        endpoints = [HF_ENDPOINTS[0]]

    payload = None
    used_source = None
    errors = []
    use_system_proxy = http_client is None
    hf_token = _resolve_hub_tokens(config, allow_env=use_system_proxy).get('hf_token') or None
    with (session() if use_system_proxy else nullcontext(http_client)) as client:
        for idx, (label, base_url) in enumerate(endpoints):
            try:
                ep_token = hf_token if _is_official_hf_url(base_url) else None
                response = _metadata_response(client, base_url + api_path, use_system_proxy, auth_token=ep_token)
                if response.status_code == 404:
                    raise Attention(f'未找到 Hugging Face Space：{space_id}，请确认名称正确且为公开 Space。')
                if response.status_code in {401, 403}:
                    if not ep_token and hf_token and idx + 1 < len(endpoints):
                        errors.append(f'{label}: HTTP {response.status_code}')
                        continue
                    raise Attention(f'Space {space_id} 为私有或受限访问，请先配置 Hugging Face 访问令牌（HF Token）。')
                if response.status_code in {429, 502, 503, 504}:
                    errors.append(f'{label}: HTTP {response.status_code}')
                    continue
                response.raise_for_status()
                payload = response.json()
                used_source = label
                break
            except Attention:
                raise
            except (requests.RequestException, ValueError) as exc:
                errors.append(f'{label}: {type(exc).__name__}')
                continue

    if not isinstance(payload, dict):
        detail = '；'.join(errors) if errors else '网络请求超时'
        raise Attention(f'无法获取 Hugging Face Space 信息（{detail}）。请检查网络或切换来源后重试。')

    card_data = payload.get('cardData') if isinstance(payload.get('cardData'), dict) else {}
    sdk = str(payload.get('sdk') or card_data.get('sdk') or 'gradio').lower()
    title = str(card_data.get('title') or space_id).strip()
    runtime = payload.get('runtime') if isinstance(payload.get('runtime'), dict) else {}
    hardware = str(((runtime.get('hardware') or {}).get('current')) or card_data.get('suggested_hardware') or '').strip()
    commit_sha = str(payload.get('sha') or '')
    license_name = card_data.get('license')
    if isinstance(license_name, list):
        license_name = ', '.join(str(x) for x in license_name if x)
    if not isinstance(license_name, str) or not license_name.strip():
        license_name = '见原 Space 说明'

    curated = radeon_apps.preset_for_space(space_id)
    return {
        'kind': 'space',
        'space_id': space_id,
        'repository': space_id,
        'title': curated['title'] if curated else f'{title} ({space_id})',
        'sdk': sdk,
        'hardware': hardware,
        'revision': commit_sha,
        'family': 'Space',
        'license': license_name.strip(),
        'metadata_source': used_source,
        'source_url': f'https://huggingface.co/spaces/{space_id}',
        'preset_id': curated['id'] if curated else None,
        'recommended_provider': 'radeon',
        'min_vram_gib': curated['min_vram_gib'] if curated else 16,
        'description': curated['description'] if curated else f'Hugging Face {sdk} Space，部署至 Radeon Cloud 48GB 并通过本地回环桥接访问。',
        'files': [],
    }


def detect_quant(filename):
    upper = filename.upper()
    for label, bpw in QUANT_PATTERNS:
        if re.search(r'(?:^|[-_.])' + re.escape(label) + r'(?:[-_.]|\.GGUF$)', upper):
            return label, bpw
    for label, bpw in QUANT_PATTERNS:
        if label in upper:
            return label, bpw
    return 'GGUF', 5.0


def infer_family(repository, tags=()):
    haystack = (repository + ' ' + ' '.join(str(t) for t in tags)).lower()
    for token, family in FAMILY_HINTS:
        if token in haystack:
            return family
    return repository.split('/')[-1].split('-')[0][:24] or 'Custom'


def estimate_params_b(repository, filename, size_bytes, bpw):
    for text in (repository, filename):
        moe = re.search(r'(\d+)\s*[xX]\s*(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])', text)
        if moe:
            return round(int(moe.group(1)) * float(moe.group(2)), 1)
        match = re.search(r'(?:^|[-_./\s])(\d+(?:\.\d+)?)\s*[bB](?:[-_.\s]|$)', text)
        if match:
            val = float(match.group(1))
            if 0.1 <= val <= 1000:
                return int(val) if val.is_integer() else round(val, 1)
    estimated = (size_bytes * 8.0) / max(bpw, 1.5) / 1e9
    return max(1, round(estimated, 1) if estimated < 10 else round(estimated))


def estimate_min_vram_gib(size_bytes):
    gib = size_bytes / (1024 ** 3)
    raw = math.ceil(gib * 1.2 + 1.5)
    return max(4, int(raw))


def _metadata_proxy(url):
    if requests.utils.should_bypass_proxies(url, no_proxy=None):
        return None
    proxy = requests.utils.select_proxy(url, urllib.request.getproxies_environment())
    if proxy:
        return proxy
    # On Windows, even a standalone NO_PROXY can hide the registry from getproxies().
    registry_bypass = getattr(urllib.request, 'proxy_bypass_registry', None)
    if registry_bypass and registry_bypass(urlsplit(url).hostname):
        return None
    system_proxies = getattr(urllib.request, 'getproxies_registry', urllib.request.getproxies)
    return requests.utils.select_proxy(url, system_proxies())


def _get_with_auth_redirect_guard(client, url, options, proxy=None):
    call_opts = dict(options)
    if proxy:
        call_opts['proxies'] = {'https': proxy}
    headers = call_opts.get('headers') or {}
    if not isinstance(client, requests.Session) or 'Authorization' not in headers:
        return client.get(url, **call_opts)

    cur_url = url
    cur_headers = dict(headers)
    is_hf_origin = _is_official_hf_url(url)
    is_ms_origin = _is_official_modelscope_url(url)
    base_opts = {k: v for k, v in call_opts.items() if k != 'headers'}
    base_opts['allow_redirects'] = False
    resp = None
    for _ in range(5):
        resp = client.get(cur_url, headers=cur_headers, **base_opts)
        status = getattr(resp, 'status_code', None)
        resp_headers = getattr(resp, 'headers', None) or {}
        location = resp_headers.get('Location') or resp_headers.get('location')
        if status in {301, 302, 303, 307, 308} and location:
            next_url = urljoin(cur_url, str(location))
            close_fn = getattr(resp, 'close', None)
            if callable(close_fn):
                close_fn()
            next_headers = dict(cur_headers)
            keep_auth = (
                (is_hf_origin and _is_official_hf_url(next_url))
                or (is_ms_origin and _is_official_modelscope_url(next_url))
            )
            if not keep_auth:
                next_headers.pop('Authorization', None)
            cur_url = next_url
            cur_headers = next_headers
            continue
        return resp
    return resp


def _metadata_response(client, url, use_system_proxy, auth_token=None):
    headers = {'Accept': 'application/json'}
    if auth_token and (_is_official_hf_url(url) or _is_official_modelscope_url(url)):
        headers['Authorization'] = 'Bearer ' + str(auth_token)
    options = {'timeout': (6, 15), 'headers': headers}
    proxy = _metadata_proxy(url) if use_system_proxy else None
    if proxy:
        try:
            return _get_with_auth_redirect_guard(client, url, options, proxy=proxy)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.InvalidProxyURL):
            pass
    return _get_with_auth_redirect_guard(client, url, options, proxy=None)


def _fetch_modelscope_payload(parsed, http_client=None, config=None):
    """Fetch repository metadata and recursive file list from ModelScope API."""
    repository = parsed['repository']
    meta_url = f'{MODELSCOPE_API_BASE}/api/v1/models/{repository}'
    rev_q = f"&Revision={parsed['requested_revision']}" if parsed.get('requested_revision') else ''
    files_url = f'{MODELSCOPE_API_BASE}/api/v1/models/{repository}/repo/files?Recursive=True{rev_q}'

    use_system_proxy = http_client is None
    ms_token = _resolve_hub_tokens(config, allow_env=use_system_proxy).get('modelscope_token') or None
    with (session() if use_system_proxy else nullcontext(http_client)) as client:
        try:
            meta_resp = _metadata_response(client, meta_url, use_system_proxy, auth_token=ms_token)
            if meta_resp.status_code == 404:
                raise Attention(f'未找到魔搭仓库 {repository}，请确认仓库名称正确且为公开仓库。')
            if meta_resp.status_code in {401, 403}:
                raise Attention(f'魔搭仓库 {repository} 需要访问权限，请先在模型库配置魔搭 Token。')
            meta_resp.raise_for_status()
            meta_json = meta_resp.json()
            if not isinstance(meta_json, dict) or (meta_json.get('Code') not in (None, 200) and not meta_json.get('Data')):
                raise Attention(f'未找到魔搭仓库 {repository}，请确认仓库名称正确且为公开仓库。')
            meta_data = meta_json.get('Data') if isinstance(meta_json.get('Data'), dict) else {}

            files_resp = _metadata_response(client, files_url, use_system_proxy, auth_token=ms_token)
            if files_resp.status_code == 404:
                raise Attention(f'未找到魔搭仓库 {repository} 的文件列表。')
            if files_resp.status_code in {401, 403}:
                raise Attention(f'魔搭仓库 {repository} 文件列表需要访问权限，请先配置魔搭 Token。')
            files_resp.raise_for_status()
            files_json = files_resp.json()
        except Attention:
            raise
        except (requests.RequestException, ValueError) as exc:
            raise Attention(f'无法获取魔搭仓库信息（{type(exc).__name__}）。请检查网络或稍后重试。') from None

    files_data = files_json.get('Data') if isinstance(files_json, dict) and isinstance(files_json.get('Data'), dict) else {}
    raw_files = files_data.get('Files') if isinstance(files_data.get('Files'), list) else []

    siblings = []
    commit_sha = parsed.get('requested_revision') or ''
    if not re.fullmatch(r'[0-9a-f]{40}', str(commit_sha)):
        meta_rev = str(meta_data.get('Revision') or '')
        commit_sha = meta_rev if re.fullmatch(r'[0-9a-f]{40}', meta_rev) else ''

    for item in raw_files:
        if not isinstance(item, dict) or item.get('Type') != 'blob':
            continue
        rpath = item.get('Path') or item.get('Name') or ''
        if not isinstance(rpath, str) or not rpath:
            continue
        size = item.get('Size')
        sha256 = str(item.get('Sha256') or '').lower()
        rev = str(item.get('Revision') or '').lower()
        if not commit_sha and re.fullmatch(r'[0-9a-f]{40}', rev):
            commit_sha = rev
        entry = {'rfilename': rpath}
        if type(size) is int and size > 0:
            entry['size'] = size
        if re.fullmatch(r'[0-9a-f]{64}', sha256) and type(size) is int and size > 0:
            entry['lfs'] = {'sha256': sha256, 'size': size}
        siblings.append(entry)

    tags = []
    for raw_tag in (meta_data.get('Tags') or []):
        if isinstance(raw_tag, str) and raw_tag.strip():
            tags.append(raw_tag.strip())
    pipeline_tag = None
    for task in (meta_data.get('Tasks') or []):
        if isinstance(task, dict):
            tname = str(task.get('Name') or '').strip().lower()
            if tname:
                tags.append(tname)
                if not pipeline_tag and tname in IMAGE_PIPELINES:
                    pipeline_tag = tname

    license_name = meta_data.get('License') or '见原仓库说明'
    payload = {
        'id': repository,
        'sha': commit_sha,
        'tags': tags,
        'pipeline_tag': pipeline_tag,
        'cardData': {'license': license_name},
        'siblings': siblings,
        'source_platform': 'modelscope',
    }
    return payload, 'modelscope.cn'


def _fetch_model_payload(parsed, mirror_preference='auto', http_client=None, config=None):
    if parsed.get('source_platform') == 'modelscope':
        return _fetch_modelscope_payload(parsed, http_client=http_client, config=config)
    repository = parsed['repository']
    revision_segment = f"/revision/{parsed['requested_revision']}" if parsed['requested_revision'] else ''
    api_path = f'/api/models/{repository}{revision_segment}?blobs=true'

    endpoints = list(HF_ENDPOINTS)
    if mirror_preference == 'mirror':
        endpoints.reverse()
    elif mirror_preference == 'official':
        endpoints = [HF_ENDPOINTS[0]]

    payload = None
    used_source = None
    errors = []

    use_system_proxy = http_client is None
    hf_token = _resolve_hub_tokens(config, allow_env=use_system_proxy).get('hf_token') or None
    with (session() if use_system_proxy else nullcontext(http_client)) as client:
        for idx, (label, base_url) in enumerate(endpoints):
            try:
                ep_token = hf_token if _is_official_hf_url(base_url) else None
                response = _metadata_response(client, base_url + api_path, use_system_proxy, auth_token=ep_token)
                if response.status_code == 404:
                    raise Attention(f'未找到仓库 {repository}，请确认仓库名称正确且为公开仓库。')
                if response.status_code in {401, 403}:
                    if not ep_token and hf_token and idx + 1 < len(endpoints):
                        errors.append(f'{label}: HTTP {response.status_code}')
                        continue
                    raise Attention(f'仓库 {repository} 需要受限访问权限（Gated/Private），请在模型库配置 Hugging Face Token 后重试。')
                if response.status_code in {429, 502, 503, 504}:
                    errors.append(f'{label}: HTTP {response.status_code}' + ('（请求过于频繁）' if response.status_code == 429 else ''))
                    continue
                response.raise_for_status()
                payload = response.json()
                used_source = label
                break
            except Attention:
                raise
            except (requests.RequestException, ValueError) as exc:
                errors.append(f'{label}: {type(exc).__name__}')
                continue

    if not isinstance(payload, dict):
        detail = '；'.join(errors) if errors else '网络请求超时'
        raise Attention(f'无法获取 Hugging Face 仓库信息（{detail}）。请检查网络、切换元数据来源或稍后重试。')
    return payload, used_source


def _rank_linked_spaces(repository, raw_spaces):
    owner, _, repo_name = repository.partition('/')
    owner_low = owner.lower()
    repo_slug = re.sub(r'[^a-z0-9]+', '', repo_name.lower())
    cleaned = []
    seen = set()
    for item in (raw_spaces or []):
        if not isinstance(item, str) or '/' not in item:
            continue
        sid = item.strip().strip('/')
        low = sid.lower()
        if low in seen or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', sid):
            continue
        seen.add(low)
        s_owner, _, s_name = sid.partition('/')
        s_slug = re.sub(r'[^a-z0-9]+', '', s_name.lower())
        same_author = s_owner.lower() == owner_low
        slug_match = bool(repo_slug and (repo_slug in s_slug or s_slug in repo_slug))
        score = (100 if same_author else 0) + (40 if slug_match else 0)
        cleaned.append({
            'space_id': sid,
            'official': same_author,
            'slug_match': slug_match,
            'score': score,
            'url': f'https://huggingface.co/spaces/{sid}',
        })
    cleaned.sort(key=lambda x: (-x['score'], x['space_id'].lower()))
    return cleaned[:8]


def _build_image_model_inspection(repository, payload, used_source):
    from compute import radeon_apps

    commit_sha = str(payload.get('sha') or '')
    tags = payload.get('tags') if isinstance(payload.get('tags'), list) else []
    card_data = payload.get('cardData') if isinstance(payload.get('cardData'), dict) else {}
    pipeline = payload.get('pipeline_tag') or card_data.get('pipeline_tag')
    if not pipeline:
        pipeline = next((tag for tag in tags if isinstance(tag, str) and tag.lower() in IMAGE_PIPELINES), 'text-to-image')
    library_name = str(payload.get('library_name') or card_data.get('library_name') or '').strip()
    siblings = payload.get('siblings') if isinstance(payload.get('siblings'), list) else []

    has_model_index = any(
        isinstance(item, dict) and item.get('rfilename') == 'model_index.json' for item in siblings
    )
    weight_bytes = 0
    for item in siblings:
        if not isinstance(item, dict):
            continue
        rname = str(item.get('rfilename') or '').lower()
        if rname.endswith(('.safetensors', '.bin', '.pt', '.pth', '.gguf', '.ckpt')):
            lfs = item.get('lfs') if isinstance(item.get('lfs'), dict) else {}
            sz = lfs.get('size') if isinstance(lfs.get('size'), int) else item.get('size')
            if isinstance(sz, int) and sz > 0:
                weight_bytes += sz
    download_gib = round(weight_bytes / (1024 ** 3), 2) if weight_bytes > 0 else 0.0
    if download_gib <= 0:
        min_vram_gib = 16
    elif download_gib > 32:
        min_vram_gib = min(48, max(24, math.ceil(download_gib * 0.65)))
    else:
        min_vram_gib = max(8, math.ceil(download_gib * 1.15))

    license_name = card_data.get('license')
    if isinstance(license_name, list):
        license_name = ', '.join(str(x) for x in license_name if x)
    if not isinstance(license_name, str) or not license_name.strip():
        tag_lic = next((t.split(':', 1)[1] for t in tags if isinstance(t, str) and t.startswith('license:')), '')
        license_name = tag_lic or '见原仓库说明'

    linked_spaces = _rank_linked_spaces(repository, payload.get('spaces'))
    recommended_space = linked_spaces[0]['space_id'] if linked_spaces else None
    curated_preset = None
    for sp in linked_spaces:
        found = radeon_apps.preset_for_space(sp['space_id'])
        if found:
            curated_preset = found
            recommended_space = sp['space_id']
            break

    is_qwen_image = bool(QWEN_IMAGE_NAME.match(repository.rsplit('/', 1)[-1]))
    if curated_preset:
        deploy_mode = 'space'
        recommended_model = curated_preset['id']
        recommended_provider = 'radeon'
        description = curated_preset['description']
    elif recommended_space:
        deploy_mode = 'space'
        recommended_model = f'space:{recommended_space}'
        recommended_provider = 'radeon'
        author_tag = '官方关联 Space' if linked_spaces[0]['official'] else '社区关联 Space'
        description = f'检测到生图模型（{pipeline}，约 {download_gib} GB），已匹配{author_tag} {recommended_space}，可直接部署到 Radeon 48GB 启动生图 WebUI。'
    elif has_model_index:
        deploy_mode = 'diffusers'
        recommended_model = f'hf-image:{repository}'
        recommended_provider = 'radeon'
        description = f'标准 Diffusers 生图仓库（{pipeline}，约 {download_gib} GB），将自动生成 Gradio 生图界面并部署到 Radeon 48GB。'
    elif is_qwen_image:
        deploy_mode = 'comfyui'
        recommended_model = 'qwen-image-21-turbo'
        recommended_provider = 'modelscope-nvidia'
        description = '检测到 Qwen-Image 权重，将使用内置 ComfyUI 生图工作流部署。'
    else:
        deploy_mode = 'diffusers'
        recommended_model = f'hf-image:{repository}'
        recommended_provider = 'radeon'
        description = f'检测到自定义架构生图仓库（{library_name or pipeline}，约 {download_gib} GB）；若缺少官方 Space，将尝试以 Diffusers/Gradio 方式部署到 Radeon 48GB。'

    return {
        'kind': 'image_model',
        'repository': repository,
        'title': repository.split('/')[-1],
        'pipeline_tag': pipeline,
        'library_name': library_name or ('diffusers' if has_model_index else 'custom'),
        'revision': commit_sha,
        'family': infer_family(repository, tags),
        'license': license_name.strip(),
        'metadata_source': used_source,
        'source_url': f'https://huggingface.co/{repository}',
        'download_gib': download_gib,
        'min_vram_gib': min_vram_gib,
        'has_model_index': has_model_index,
        'linked_spaces': linked_spaces,
        'recommended_space': recommended_space,
        'deploy_mode': deploy_mode,
        'recommended_model': recommended_model,
        'recommended_provider': recommended_provider,
        'preset_id': curated_preset['id'] if curated_preset else None,
        'description': description,
        'files': [],
    }


def _search_hf_companion_repos(base_name, mirror_preference='auto', http_client=None, config=None):
    """Best-effort HF Hub search for companion GGUF repos (never fails the caller)."""
    endpoints = list(HF_ENDPOINTS)
    if mirror_preference == 'mirror':
        endpoints.reverse()
    elif mirror_preference == 'official':
        endpoints = [HF_ENDPOINTS[0]]
    use_system_proxy = http_client is None
    hf_token = _resolve_hub_tokens(config, allow_env=use_system_proxy).get('hf_token') or None
    query = urllib.request.quote(f'{base_name}-GGUF', safe='')
    api_path = f'/api/models?search={query}&sort=likes&direction=-1&limit=6'
    found = []
    with (session() if use_system_proxy else nullcontext(http_client)) as client:
        for _, base_url in endpoints:
            try:
                ep_token = hf_token if _is_official_hf_url(base_url) else None
                resp = _metadata_response(client, base_url + api_path, use_system_proxy, auth_token=ep_token)
                if resp.status_code != 200:
                    continue
                items = resp.json()
                if isinstance(items, list):
                    norm_base = re.sub(r'[^a-z0-9]+', '', base_name.lower())
                    for item in items:
                        rid = str((item or {}).get('id') or '').strip()
                        if '/' not in rid or 'gguf' not in rid.lower():
                            continue
                        rslug = re.sub(r'[^a-z0-9]+', '', rid.split('/', 1)[1].lower())
                        if norm_base and norm_base in rslug:
                            found.append(rid)
                    break
            except Exception:
                continue
    return found


def _find_companion_gguf(parsed, mirror_preference='auto', http_client=None, config=None):
    """When a base safetensors LLM repo has no GGUF files, auto-discover & inspect a companion GGUF repo."""
    repository = parsed['repository']
    owner, _, repo_name = repository.partition('/')
    if re.search(r'[-_.]gguf$', repo_name, re.IGNORECASE):
        return None
    base_name = re.sub(r'[-_.](?:fp8|bf16|fp16|awq|gptq|int4|int8)$', '', repo_name, flags=re.IGNORECASE) or repo_name

    # Build prioritized candidate list: if user pasted a ModelScope link, check ModelScope mirrors first!
    candidate_specs = []
    seen_keys = set()

    def add_candidate(repo_id, platform):
        key = (repo_id.lower(), platform)
        if key in seen_keys or repo_id.lower() == repository.lower():
            return
        seen_keys.add(key)
        candidate_specs.append((repo_id, platform))

    ordered_repos = [f'{own}/{base_name}-GGUF' for own in COMPANION_GGUF_OWNERS if own.lower() != owner.lower()]
    ordered_repos.append(f'{owner}/{base_name}-GGUF')

    if parsed.get('source_platform') == 'modelscope':
        for rid in ordered_repos:
            add_candidate(rid, 'modelscope')
        for rid in ordered_repos:
            add_candidate(rid, 'huggingface')
    else:
        for rid in ordered_repos:
            add_candidate(rid, 'huggingface')

    matched_result = None
    companion_repos = []

    def try_inspect(rid, platform):
        cand_parsed = {'repository': rid, 'preferred_file': None, 'requested_revision': None}
        if platform == 'modelscope':
            cand_parsed['source_platform'] = 'modelscope'
        try:
            payload, used_source = _fetch_model_payload(
                cand_parsed, mirror_preference=mirror_preference, http_client=http_client, config=config,
            )
            return _parse_gguf_payload(cand_parsed, payload, used_source)
        except Attention:
            return None

    for rid, platform in candidate_specs:
        res = try_inspect(rid, platform)
        if res and res.get('files'):
            matched_result = res
            break

    # If deterministic top owners didn't match, fall back to HF Hub search
    search_hits = _search_hf_companion_repos(
        base_name, mirror_preference=mirror_preference, http_client=http_client, config=config,
    )
    if matched_result is None:
        for rid in search_hits:
            res = try_inspect(rid, 'huggingface')
            if res and res.get('files'):
                matched_result = res
                break

    if matched_result is None:
        return None

    # Populate quick-switch companion list (matched repo first, plus other discovered GGUF repos)
    seen_comp = set()
    for rid, plat in [(matched_result['repository'], matched_result.get('source_platform', 'huggingface'))] + [
        (r, 'huggingface') for r in search_hits
    ]:
        k = (rid.lower(), plat)
        if k in seen_comp:
            continue
        seen_comp.add(k)
        companion_repos.append({
            'repository': rid,
            'source_platform': plat,
            'url': f'https://www.modelscope.cn/models/{rid}' if plat == 'modelscope' else f'https://huggingface.co/{rid}',
        })
        if len(companion_repos) >= 5:
            break

    matched_result['resolved_from'] = repository
    matched_result['companion_repos'] = companion_repos
    return matched_result


def inspect_hf_url(raw_input, mirror_preference='auto', http_client=None, config=None):
    """Unified Hugging Face / ModelScope link inspector supporting Spaces, image/diffusion repos, and GGUF repos."""
    if is_hf_space_input(raw_input):
        return inspect_hf_space(raw_input, mirror_preference=mirror_preference, http_client=http_client, config=config)

    parsed = parse_hf_input(raw_input)
    repository = parsed['repository']
    payload, used_source = _fetch_model_payload(
        parsed, mirror_preference=mirror_preference, http_client=http_client, config=config,
    )

    tags = payload.get('tags') if isinstance(payload.get('tags'), list) else []
    card_data = payload.get('cardData') if isinstance(payload.get('cardData'), dict) else {}
    pipeline = payload.get('pipeline_tag') or card_data.get('pipeline_tag')
    if not pipeline:
        pipeline = next((tag for tag in tags if isinstance(tag, str) and tag.lower() in IMAGE_PIPELINES), None)
    siblings = payload.get('siblings') if isinstance(payload.get('siblings'), list) else []
    has_gguf = any(
        isinstance(item, dict) and str(item.get('rfilename') or '').lower().endswith(('.gguf', '.strata'))
        for item in siblings
    )
    has_safetensors = any(
        isinstance(item, dict) and str(item.get('rfilename') or '').lower().endswith('.safetensors')
        for item in siblings
    )
    has_model_index = any(
        isinstance(item, dict) and item.get('rfilename') == 'model_index.json'
        for item in siblings
    )
    low_tags = {str(t).lower() for t in tags}

    import engines
    from engines import audio as audio_engine
    from engines import media as media_engine
    from engines import vllm as vllm_engine

    audio_task = audio_engine.detect_audio_task(repository, pipeline=pipeline, tags=tags)
    if audio_task and not has_gguf:
        commit_sha = str(payload.get('sha') or ('0' * 40))
        st_bytes = sum(
            int((item.get('lfs') or {}).get('size') or item.get('size') or 0)
            for item in siblings
            if isinstance(item, dict) and str(item.get('rfilename') or '').lower().endswith(('.safetensors', '.bin', '.onnx'))
        )
        dl_gib = max(0.5, round(st_bytes / (1024 ** 3), 2)) if st_bytes > 0 else 3.0
        min_vram = max(4, int(math.ceil(dl_gib * 1.3 + 1.5)))
        source_platform = payload.get('source_platform') or parsed.get('source_platform') or 'huggingface'
        res = {
            'kind': 'audio',
            'engine': 'audio',
            'task': audio_task,
            'repository': repository,
            'revision': commit_sha if re.fullmatch(r'[0-9a-f]{40}', commit_sha) else ('0' * 40),
            'family': infer_family(repository, tags),
            'license': str(card_data.get('license') or '见原仓库说明'),
            'metadata_source': used_source,
            'source_platform': source_platform,
            'source_url': f'https://www.modelscope.cn/models/{repository}' if source_platform == 'modelscope' else f'https://huggingface.co/{repository}',
            'download_gib': dl_gib,
            'min_vram_gib': min_vram,
            'max_context': 4096,
            'title': repository,
            'description': f'语音{"识别 (ASR /v1/audio/transcriptions)" if audio_task == "asr" else "合成 (TTS /v1/audio/speech)"}模型，可直接通过 Audio 引擎部署。',
            'files': [],
        }
        res['recommended_engine'] = engines.recommend_engine(inspected=res)
        return res

    media_task = media_engine.detect_media_task(repository, pipeline=pipeline, tags=tags)
    if media_task == 'video' and not has_gguf:
        commit_sha = str(payload.get('sha') or ('0' * 40))
        st_bytes = sum(
            int((item.get('lfs') or {}).get('size') or item.get('size') or 0)
            for item in siblings
            if isinstance(item, dict) and str(item.get('rfilename') or '').lower().endswith('.safetensors')
        )
        dl_gib = max(4.0, round(st_bytes / (1024 ** 3), 2)) if st_bytes > 0 else 14.0
        min_vram = max(16, int(math.ceil(min(48.0, dl_gib * 1.15 + 3.0))))
        source_platform = payload.get('source_platform') or parsed.get('source_platform') or 'huggingface'
        res = {
            'kind': 'video_model',
            'engine': 'media',
            'task': 'video',
            'repository': repository,
            'revision': commit_sha if re.fullmatch(r'[0-9a-f]{40}', commit_sha) else ('0' * 40),
            'family': infer_family(repository, tags),
            'license': str(card_data.get('license') or '见原仓库说明'),
            'metadata_source': used_source,
            'source_platform': source_platform,
            'source_url': f'https://www.modelscope.cn/models/{repository}' if source_platform == 'modelscope' else f'https://huggingface.co/{repository}',
            'download_gib': dl_gib,
            'min_vram_gib': min_vram,
            'max_context': 4096,
            'title': repository,
            'description': '视频生成模型（Diffusers 异步队列 /v1/videos/generations），支持 Radeon 48GB / Colab Pro / 魔搭部署。',
            'files': [],
        }
        res['recommended_engine'] = engines.recommend_engine(inspected=res)
        return res

    is_image_repo = bool(
        (isinstance(pipeline, str) and pipeline.lower() in IMAGE_PIPELINES)
        or QWEN_IMAGE_NAME.match(repository.rsplit('/', 1)[-1])
        or (has_model_index and not has_gguf)
        or (not has_gguf and bool(low_tags & {'diffusers', 'image-generation', 'text-to-image'}))
    )
    if is_image_repo:
        return _build_image_model_inspection(repository, payload, used_source)

    try:
        res = _parse_gguf_payload(parsed, payload, used_source)
        res['recommended_engine'] = engines.recommend_engine(inspected=res)
        return res
    except Attention as original_err:
        if not has_gguf:
            companion = _find_companion_gguf(
                parsed, mirror_preference=mirror_preference, http_client=http_client, config=config,
            )
            if companion:
                companion['recommended_engine'] = engines.recommend_engine(inspected=companion)
                return companion
            if has_safetensors:
                commit_sha = str(payload.get('sha') or '')
                if re.fullmatch(r'[0-9a-f]{40}', commit_sha):
                    st_bytes = sum(
                        int((item.get('lfs') or {}).get('size') or item.get('size') or 0)
                        for item in siblings
                        if isinstance(item, dict) and str(item.get('rfilename') or '').lower().endswith('.safetensors')
                    )
                    dl_gib = max(1.0, round(st_bytes / (1024 ** 3), 2)) if st_bytes > 0 else 16.0
                    min_vram = max(8, int(math.ceil(dl_gib * 1.15 + 2.0)))
                    quant = vllm_engine.infer_vllm_quantization(repository, tags)
                    task_mode = detect_task(repository, '', pipeline=pipeline, tags=tags)
                    source_platform = payload.get('source_platform') or parsed.get('source_platform') or 'huggingface'
                    vllm_res = {
                        'kind': 'safetensors',
                        'format': 'safetensors',
                        'engine': 'vllm',
                        'task': task_mode,
                        'quantization': quant,
                        'repository': repository,
                        'revision': commit_sha,
                        'family': infer_family(repository, tags),
                        'license': str(card_data.get('license') or '见原仓库说明'),
                        'metadata_source': used_source,
                        'source_platform': source_platform,
                        'source_url': f'https://www.modelscope.cn/models/{repository}' if source_platform == 'modelscope' else f'https://huggingface.co/{repository}',
                        'download_gib': dl_gib,
                        'min_vram_gib': min_vram,
                        'max_context': 131072,
                        'title': repository,
                        'description': f'原生 Safetensors 仓库（约 {dl_gib} GB），尚无社区 GGUF，可直接通过 vLLM 引擎部署。',
                        'files': [],
                    }
                    vllm_res['recommended_engine'] = engines.recommend_engine(inspected=vllm_res)
                    return vllm_res
        raise original_err


def inspect_hf_repo(raw_input, mirror_preference='auto', http_client=None, config=None):
    """Fetch repository metadata and GGUF artifacts with SHA256 & size (chat/embedding/rerank models)."""
    parsed = parse_hf_input(raw_input)
    repository = parsed['repository']
    issue = image_import_issue(repository, parsed['preferred_file'])
    if issue:
        raise Attention(issue)
    payload, used_source = _fetch_model_payload(
        parsed, mirror_preference=mirror_preference, http_client=http_client, config=config,
    )
    return _parse_gguf_payload(parsed, payload, used_source)


def _parse_gguf_payload(parsed, payload, used_source):
    repository = parsed['repository']

    commit_sha = payload.get('sha')
    if not isinstance(commit_sha, str) or not re.fullmatch(r'[0-9a-f]{40}', commit_sha):
        raise Attention('仓库元数据未返回有效的 40 位提交哈希（revision），无法安全锁定版本。')

    tags = payload.get('tags') if isinstance(payload.get('tags'), list) else []
    card_data = payload.get('cardData') if isinstance(payload.get('cardData'), dict) else {}
    pipeline = payload.get('pipeline_tag') or card_data.get('pipeline_tag')
    if not pipeline:
        pipeline = next((tag for tag in tags if isinstance(tag, str) and tag in IMAGE_PIPELINES), None)
    issue = image_import_issue(repository, pipeline=pipeline)
    if issue:
        raise Attention(issue)
    license_name = card_data.get('license')
    if isinstance(license_name, list):
        license_name = ', '.join(str(x) for x in license_name if x)
    if not isinstance(license_name, str) or not license_name.strip():
        tag_lic = next((t.split(':', 1)[1] for t in tags if isinstance(t, str) and t.startswith('license:')), '')
        license_name = tag_lic or '见原仓库说明'

    family = infer_family(repository, tags)
    siblings = payload.get('siblings') if isinstance(payload.get('siblings'), list) else []

    files = []
    aux_mmproj = []
    aux_mtp = []
    skipped_shards = 0
    skipped_aux = 0
    skipped_images = False
    shard_groups = {}

    def _build_file_entry(filename, size_bytes, sha256, shards=None):
        quant, bpw = detect_quant(filename)
        params = estimate_params_b(repository, filename, size_bytes, bpw)
        download_gib = max(0.01, round(size_bytes / (1024 ** 3), 2))
        min_vram_gib = estimate_min_vram_gib(size_bytes)
        compatible = [
            p_id for p_id, cap in (
                ('colab-t4', 15),
                ('modelscope-nvidia', 24),
                ('kaggle', 30),
                ('radeon', 48),
                ('colab-a100', 80),
                ('modelscope-amd', 192),
            ) if min_vram_gib <= cap
        ]
        hybrid_providers = []
        if min_vram_gib > 24 and download_gib <= HYBRID_NVIDIA_MAX_GIB:
            hybrid_providers.append('modelscope-nvidia')
            if 'modelscope-nvidia' not in compatible:
                compatible.insert(0, 'modelscope-nvidia')
        if min_vram_gib > 30 and download_gib <= HYBRID_NVIDIA_MAX_GIB:
            hybrid_providers.append('kaggle')
            if 'kaggle' not in compatible:
                compatible.append('kaggle')
        entry = {
            'filename': filename,
            'quant': quant,
            'bytes': size_bytes,
            'sha256': sha256,
            'download_gib': download_gib,
            'min_vram_gib': min_vram_gib,
            'params': params,
            'compatible_providers': compatible,
            'recommended': quant in {'Q4_K_M', 'Q4_K_S', 'IQ4_XS', 'Q5_K_M', 'IQ2_M', 'IQ2_S'},
            'preferred': (
                any(s['filename'] == parsed['preferred_file'] for s in shards)
                if shards else filename == parsed['preferred_file']
            ),
        }
        if shards:
            entry['shards'] = shards
            entry['shard_count'] = len(shards)
        if hybrid_providers:
            entry['hybrid_providers'] = hybrid_providers
        return entry

    for item in siblings:
        if not isinstance(item, dict):
            continue
        rfilename = item.get('rfilename', '')
        if not isinstance(rfilename, str) or not rfilename.lower().endswith(('.gguf', '.strata')):
            continue
        if not is_safe_gguf_relpath(rfilename):
            continue
        if image_import_issue(repository, rfilename):
            skipped_images = True
            continue
        lower_path = rfilename.lower()
        lower_name = lower_path.rsplit('/', 1)[-1]
        lfs = item.get('lfs') if isinstance(item.get('lfs'), dict) else {}
        sha256 = str(lfs.get('sha256') or lfs.get('oid') or '').lower()
        size_bytes = lfs.get('size') if isinstance(lfs.get('size'), int) else item.get('size')
        is_aux_draft = (
            lower_name.startswith(('mtp-', 'mtp_', 'dflash-', 'dflash_', 'draft-', 'draft_'))
            or '/mtp/' in lower_path
            or '/draft/' in lower_path
            or '-dflash-' in lower_name
            or '_dflash_' in lower_name
        )
        if 'mmproj' in lower_name or 'imatrix' in lower_name or is_aux_draft:
            skipped_aux += 1
            if re.fullmatch(r'[0-9a-f]{64}', sha256) and type(size_bytes) is int and size_bytes > 0:
                aux_entry = {
                    'filename': rfilename,
                    'bytes': size_bytes,
                    'sha256': sha256,
                    'download_gib': max(0.01, round(size_bytes / (1024 ** 3), 2)),
                }
                if 'mmproj' in lower_name:
                    aux_mmproj.append(aux_entry)
                elif is_aux_draft:
                    aux_mtp.append(aux_entry)
            continue
        if not re.fullmatch(r'[0-9a-f]{64}', sha256) or type(size_bytes) is not int or size_bytes <= 0:
            continue
        shard_match = SHARD_SPLIT_RE.match(rfilename)
        if shard_match:
            prefix = shard_match.group('prefix')
            index = int(shard_match.group('index'))
            total = int(shard_match.group('total'))
            if total >= 2 and 1 <= index <= total:
                shard_groups.setdefault((prefix, total), {})[index] = {
                    'filename': rfilename,
                    'bytes': size_bytes,
                    'sha256': sha256,
                }
            else:
                skipped_shards += 1
            continue
        files.append(_build_file_entry(rfilename, size_bytes, sha256))

    for (_, total), parts_map in shard_groups.items():
        if len(parts_map) == total and all(i in parts_map for i in range(1, total + 1)):
            ordered_shards = [parts_map[i] for i in range(1, total + 1)]
            total_bytes = sum(s['bytes'] for s in ordered_shards)
            first = ordered_shards[0]
            files.append(_build_file_entry(first['filename'], total_bytes, first['sha256'], shards=ordered_shards))
        else:
            skipped_shards += len(parts_map)

    if not files:
        if skipped_shards:
            raise Attention(f'仓库 {repository} 中仅检测到不完整的分卷 GGUF 文件（共 {skipped_shards} 个分片），请选择完整 GGUF 仓库。')
        if skipped_images:
            raise Attention(IMAGE_IMPORT_ISSUE)
        raise Attention(f'仓库 {repository} 中未找到可直接部署的 .gguf 权重（需包含 LFS SHA256 校验信息）。')

    files.sort(key=lambda f: (
        0 if f['preferred'] else 1,
        0 if f['quant'] == 'Q4_K_M' else (1 if f['recommended'] else 2),
        f['bytes'],
    ))

    import deployment_planner

    gguf_meta = payload.get('gguf') if isinstance(payload.get('gguf'), dict) else {}
    raw_ctx = gguf_meta.get('context_length')
    max_context = raw_ctx if type(raw_ctx) is int and 2048 <= raw_ctx <= 1048576 else 131072
    arch_spec = deployment_planner.extract_architecture_spec(
        payload,
        config_json=payload.get('_config_json') if isinstance(payload.get('_config_json'), dict) else None,
        params_b=files[0]['params'] if files else 7.0,
        name_hint=f'{repository} {family}',
    )
    if arch_spec.get('max_context') and max_context == 131072:
        max_context = arch_spec['max_context']
    source_platform = (
        payload.get('source_platform')
        or parsed.get('source_platform')
        or ('modelscope' if str(used_source).startswith('modelscope') else 'huggingface')
    )
    source_url = (
        f'https://www.modelscope.cn/models/{repository}'
        if source_platform == 'modelscope'
        else f'https://huggingface.co/{repository}'
    )

    task_mode = detect_task(repository, files[0]['filename'] if files else '', pipeline=pipeline, tags=tags)
    recommended_mmproj = _pick_default_mmproj(aux_mmproj)

    result = {
        'repository': repository,
        'revision': commit_sha,
        'family': family,
        'task': task_mode,
        'license': license_name.strip(),
        'metadata_source': used_source,
        'source_platform': source_platform,
        'source_url': source_url,
        'preferred_file': parsed['preferred_file'],
        'max_context': max_context,
        'arch': arch_spec,
        'skipped_shards': skipped_shards,
        'skipped_aux': skipped_aux,
        'files': files,
    }
    if aux_mmproj or aux_mtp:
        result['aux_files'] = {'mmproj': aux_mmproj, 'mtp': aux_mtp}
    if recommended_mmproj:
        result['recommended_mmproj'] = recommended_mmproj
    return result


def _slugify_model_id(repository, quant, sha256):
    repo_part = repository.split('/')[-1].lower()
    repo_part = re.sub(r'[-_.]?gguf$', '', repo_part)
    repo_part = re.sub(r'[^a-z0-9]+', '-', repo_part).strip('-')[:22].rstrip('-') or 'model'
    quant_part = re.sub(r'[^a-z0-9]+', '-', quant.lower()).strip('-')[:8].rstrip('-') or 'gguf'
    short_hash = sha256[:6]
    return f'hf-{repo_part}-{quant_part}-{short_hash}'


def load_custom_entries(config=None):
    path = custom_store_path(config)
    if not path.is_file():
        return []
    with LOCK:
        try:
            data = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            return []
    return data if isinstance(data, list) else []


def _allocate_ports(existing_ports, model_id, contexts):
    used_remote = {row[2] for row in existing_ports} | {18081, 18082}
    used_local = {row[3] for row in existing_ports} | {row[4] for row in existing_ports} | {18191, 18192}
    allocations = []
    offset = 0
    for ctx in contexts:
        while True:
            remote_port = CUSTOM_REMOTE_BASE + offset
            nvidia_local = CUSTOM_NVIDIA_LOCAL_BASE + offset
            amd_local = CUSTOM_AMD_LOCAL_BASE + offset
            offset += 1
            if offset > 4000:
                raise Attention('自定义模型端口池已满，请先清理不使用的自定义模型。')
            if (remote_port not in used_remote and
                    nvidia_local not in used_local and
                    amd_local not in used_local and
                    nvidia_local != amd_local):
                used_remote.add(remote_port)
                used_local.add(nvidia_local)
                used_local.add(amd_local)
                allocations.append([model_id, ctx, remote_port, nvidia_local, amd_local])
                break
    return allocations


def add_custom_model(config, payload):
    """Validate and persist a Hugging Face GGUF artifact into private/custom-models.json."""
    import model_catalog as catalog

    if not isinstance(payload, dict):
        raise Attention('提交的模型数据格式无效。')

    repository = str(payload.get('repository') or '').strip()
    if (not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository) or
            any(part in {'.', '..'} for part in repository.split('/'))):
        raise Attention('仓库格式必须为 owner/repo。')

    revision = str(payload.get('revision') or '').strip().lower()
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise Attention('缺少有效的 40 位版本哈希（revision）。')

    requested_engine = str(payload.get('engine') or '').strip().lower()
    if requested_engine == 'llama':
        requested_engine = 'llama.cpp'
    if requested_engine and requested_engine not in {'llama.cpp', 'strata', 'vllm', 'audio', 'media'}:
        raise Attention('不支持的推理引擎类型。')
    is_repo_engine = requested_engine in {'vllm', 'audio', 'media'}

    if is_repo_engine:
        filename = str(payload.get('filename') or f'{requested_engine}-repo.safetensors').strip()
        sha256 = hashlib.sha256(f'{requested_engine}:{repository}:{revision}'.encode('utf8')).hexdigest()
        raw_bytes = payload.get('bytes')
        if type(raw_bytes) is int and raw_bytes > 0:
            size_bytes = raw_bytes
        else:
            dl_hint = payload.get('download_gib')
            size_bytes = int(float(dl_hint) * (1024 ** 3)) if isinstance(dl_hint, (int, float)) and dl_hint > 0 else 8 * (1024 ** 3)
        normalized_shards = None
    else:
        sha256 = str(payload.get('sha256') or '').strip().lower()
        if not re.fullmatch(r'[0-9a-f]{64}', sha256):
            raise Attention('缺少有效的 64 位 SHA256 文件校验值。')

        filename = str(payload.get('filename') or '').strip()
        if not is_safe_gguf_relpath(filename):
            raise Attention('权重文件名必须为安全的 .gguf 路径。')
        issue = image_import_issue(repository, filename, payload.get('pipeline_tag'))
        if issue:
            raise Attention(issue)

        size_bytes = payload.get('bytes')
        if type(size_bytes) is not int or size_bytes <= 0:
            raise Attention('文件字节大小必须为正整数。')

        raw_shards = payload.get('shards')
        normalized_shards = None
        if raw_shards is not None:
            if not isinstance(raw_shards, list) or len(raw_shards) < 2:
                raise Attention('分卷权重 shards 必须包含至少 2 个分片。')
            normalized_shards = []
            seen_shard_files = set()
            for shard in raw_shards:
                if not isinstance(shard, dict):
                    raise Attention('分卷权重条目格式无效。')
                sname = str(shard.get('filename') or '').strip()
                ssha = str(shard.get('sha256') or '').strip().lower()
                sbytes = shard.get('bytes')
                if not is_safe_gguf_relpath(sname) or sname in seen_shard_files:
                    raise Attention('分卷权重文件名无效或重复。')
                if not re.fullmatch(r'[0-9a-f]{64}', ssha) or type(sbytes) is not int or sbytes <= 0:
                    raise Attention('分卷权重缺少有效的字节大小或 64 位 SHA256 校验值。')
                seen_shard_files.add(sname)
                normalized_shards.append({'filename': sname, 'bytes': sbytes, 'sha256': ssha})
            if normalized_shards[0]['filename'] != filename or normalized_shards[0]['sha256'] != sha256:
                raise Attention('分卷权重首页文件名或 SHA256 与主条目不一致。')
            if sum(s['bytes'] for s in normalized_shards) != size_bytes:
                raise Attention('分卷权重总字节数与分片之和不一致。')
        if not requested_engine and filename.lower().endswith('.strata'):
            requested_engine = 'strata'

    raw_mmproj = payload.get('mmproj')
    normalized_mmproj = None
    if raw_mmproj is not None:
        if not isinstance(raw_mmproj, dict):
            raise Attention('视觉编码器 mmproj 格式无效。')
        mname = str(raw_mmproj.get('filename') or '').strip()
        msha = str(raw_mmproj.get('sha256') or '').strip().lower()
        mbytes = raw_mmproj.get('bytes')
        mrepo = str(raw_mmproj.get('repository') or repository).strip()
        mrev = str(raw_mmproj.get('revision') or revision).strip().lower()
        if not is_safe_gguf_relpath(mname):
            raise Attention('视觉编码器 mmproj 文件名必须为安全的 .gguf 路径。')
        if not re.fullmatch(r'[0-9a-f]{64}', msha) or type(mbytes) is not int or mbytes <= 0:
            raise Attention('视觉编码器 mmproj 缺少有效的字节大小或 64 位 SHA256 校验值。')
        if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', mrepo) or not re.fullmatch(r'[0-9a-f]{40}', mrev):
            raise Attention('视觉编码器 mmproj 仓库或版本哈希格式无效。')
        normalized_mmproj = {
            'repository': mrepo,
            'revision': mrev,
            'filename': mname,
            'bytes': mbytes,
            'sha256': msha,
        }
        mplat = str(raw_mmproj.get('source_platform') or '').strip().lower()
        if mplat in {'huggingface', 'modelscope'}:
            normalized_mmproj['source_platform'] = mplat

    raw_task = str(payload.get('task') or '').strip().lower()
    if raw_task in {'chat', 'embedding', 'rerank', 'asr', 'tts', 'image', 'video'}:
        task_mode = raw_task
    else:
        task_mode = detect_task(repository, filename, pipeline=payload.get('pipeline_tag'))

    quant, bpw = detect_quant(filename)
    params = payload.get('params')
    if type(params) not in (int, float) or not math.isfinite(params) or params <= 0:
        params = estimate_params_b(repository, filename, size_bytes, bpw)

    mmproj_bytes = int(normalized_mmproj['bytes']) if normalized_mmproj else 0
    total_size_bytes = size_bytes + mmproj_bytes
    min_vram_gib = payload.get('min_vram_gib')
    if type(min_vram_gib) not in (int, float) or not math.isfinite(min_vram_gib) or min_vram_gib <= 0:
        min_vram_gib = estimate_min_vram_gib(total_size_bytes)
    elif normalized_mmproj:
        min_vram_gib = max(min_vram_gib, estimate_min_vram_gib(total_size_bytes))
    min_vram_gib = int(math.ceil(min_vram_gib))

    if min_vram_gib > 192:
        raise Attention(f'该模型估算至少需要 {min_vram_gib} GiB 显存，超出当前最大算力平台（192 GiB）容量。')

    raw_max_ctx = payload.get('max_context')
    max_context = raw_max_ctx if type(raw_max_ctx) is int and 2048 <= raw_max_ctx <= 1048576 else 131072
    raw_contexts = payload.get('contexts') or [c for c in (4096, 8192, 16384, 32768, 65536, 131072) if c <= max_context] or [4096, 8192]
    if not isinstance(raw_contexts, list) or not raw_contexts:
        raise Attention('上下文配置列表不能为空。')
    contexts = []
    for c in raw_contexts:
        if type(c) is not int or c <= 0 or c > 1048576:
            raise Attention('上下文窗口必须为有效的正整数。')
        if c not in contexts:
            contexts.append(c)
    contexts.sort()

    default_context = payload.get('default_context')
    if type(default_context) is not int or default_context not in contexts:
        default_context = 8192 if 8192 in contexts else contexts[0]

    family = str(payload.get('family') or infer_family(repository)).strip()[:32] or 'Custom'
    license_name = str(payload.get('license') or '见原仓库说明').strip()[:64] or '见原仓库说明'
    metadata_source = str(payload.get('metadata_source') or 'huggingface.co').strip()[:40]
    source_platform = str(payload.get('source_platform') or '').strip().lower()
    if not source_platform:
        source_platform = 'modelscope' if metadata_source.startswith('modelscope') else 'huggingface'
    if source_platform not in {'huggingface', 'modelscope'}:
        source_platform = 'huggingface'

    if source_platform == 'modelscope' and normalized_mmproj and 'source_platform' not in normalized_mmproj:
        normalized_mmproj['source_platform'] = 'modelscope'

    repo_title = repository.split('/')[-1]
    repo_title = re.sub(r'[-_.]?GGUF$', '', repo_title, flags=re.IGNORECASE)
    custom_name = str(payload.get('name') or f'{repo_title} · {quant}').strip()[:80]

    raw_uses = payload.get('uses')
    if isinstance(raw_uses, list) and raw_uses and all(isinstance(u, str) and u.strip() for u in raw_uses):
        uses = list(dict.fromkeys(u.strip() for u in raw_uses))
    else:
        uses = ['通用', '自定义HF']
        if min_vram_gib <= 15:
            uses.append('轻量')
    if normalized_mmproj and '视觉' not in uses:
        uses.append('视觉')
    if task_mode == 'embedding' and '向量' not in uses:
        uses.append('向量')
    elif task_mode == 'rerank' and '重排' not in uses:
        uses.append('重排')
    elif task_mode == 'asr' and '语音识别' not in uses:
        uses.append('语音识别')
    elif task_mode == 'tts' and '语音合成' not in uses:
        uses.append('语音合成')
    elif task_mode == 'video' and '视频生成' not in uses:
        uses.append('视频生成')
    if requested_engine == 'vllm' and 'vLLM' not in uses:
        uses.append('vLLM')
    elif requested_engine == 'strata' and 'Strata' not in uses:
        uses.append('Strata')

    model_id = _slugify_model_id(repository, quant, sha256)
    quant_tag = re.sub(r'[^a-z0-9_.-]+', '_', quant.lower()).strip('_') or 'gguf'
    alias = f'hf/{model_id}:{quant_tag}'
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
    download_gib = max(0.01, round(total_size_bytes / (1024 ** 3), 2))

    with LOCK:
        entries = load_custom_entries(config)
        existing_same = next((e for e in entries if e.get('manifest', {}).get('sha256') == sha256 and
                              e.get('manifest', {}).get('repository') == repository), None)
        if existing_same:
            existing_mmproj_sha = ((existing_same.get('manifest') or {}).get('mmproj') or {}).get('sha256')
            new_mmproj_sha = normalized_mmproj['sha256'] if normalized_mmproj else None
            if existing_mmproj_sha == new_mmproj_sha and (existing_same.get('model') or {}).get('task', 'chat') == task_mode:
                return copy.deepcopy(existing_same['model'])
            # Upgrade existing entry in-place when user adds/changes mmproj or task metadata.
            upgraded = copy.deepcopy(existing_same)
            if normalized_mmproj:
                upgraded['manifest']['mmproj'] = normalized_mmproj
                upgraded['model']['vision'] = True
                upgraded['model']['mmproj_filename'] = normalized_mmproj['filename']
                upgraded['model']['download_gib'] = download_gib
                upgraded['model']['min_vram_gib'] = min_vram_gib
                if '视觉' not in upgraded['model'].get('uses', []):
                    upgraded['model'].setdefault('uses', []).append('视觉')
            else:
                upgraded['manifest'].pop('mmproj', None)
                upgraded['model'].pop('vision', None)
                upgraded['model'].pop('mmproj_filename', None)
            if task_mode != 'chat':
                upgraded['model']['task'] = task_mode
                upgraded['manifest']['task'] = task_mode
            else:
                upgraded['model'].pop('task', None)
                upgraded['manifest'].pop('task', None)
            next_entries = [upgraded if e is existing_same else e for e in entries]
            test_config = dict(config or {})
            catalog.validate_with_entries(next_entries)
            path = custom_store_path(test_config)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json(path, next_entries)
            return copy.deepcopy(upgraded['model'])

        builtin_ids = {m['id'] for m in catalog.MODELS}
        builtin_aliases = {m['alias'] for m in catalog.MODELS}
        custom_ids = {e['model']['id'] for e in entries}
        custom_aliases = {e['model']['alias'] for e in entries}

        if model_id in builtin_ids or model_id in custom_ids:
            suffix = 2
            while f'{model_id}-{suffix}' in (builtin_ids | custom_ids):
                suffix += 1
            model_id = f'{model_id}-{suffix}'
            alias = f'hf/{model_id}:{quant_tag}'
        if alias in (builtin_aliases | custom_aliases):
            alias = f'hf/{model_id}-{sha256[:4]}:{quant_tag}'

        all_ports = list(catalog.DEPLOYMENT_PORTS)
        for item in entries:
            for row in item.get('ports', []):
                all_ports.append(tuple(row))

        allocations = _allocate_ports(all_ports, model_id, contexts)

        source_url = (
            f'https://www.modelscope.cn/models/{repository}'
            if source_platform == 'modelscope'
            else f'https://huggingface.co/{repository}'
        )
        platform_label = '魔搭 ModelScope' if source_platform == 'modelscope' else 'Hugging Face'
        shard_note = f'，共 {len(normalized_shards)} 分片' if normalized_shards else ''
        hybrid_offload = bool(min_vram_gib > 24 and download_gib <= HYBRID_NVIDIA_MAX_GIB)
        model_entry = {
            'id': model_id,
            'name': custom_name,
            'alias': alias,
            'family': family,
            'params': params,
            'uses': uses,
            'contexts': contexts,
            'default_context': default_context,
            'max_context': max_context,
            'min_vram_gib': min_vram_gib,
            'download_gib': download_gib,
            'kind': 'language',
            'status': 'candidate',
            'custom': True,
            'quant': quant,
            'license': license_name,
            'verified_at': today,
            'source': repository,
            'source_url': source_url,
            'description': f'来自 {platform_label} 仓库 {repository}（{filename}{shard_note}），固定提交与 SHA256 校验。',
            'evidence': f'已从 {metadata_source} 锁定文件大小（{download_gib} GiB{shard_note}）与 SHA256，部署时自动校验并导入引擎。',
        }
        if normalized_shards:
            model_entry['shard_count'] = len(normalized_shards)
        if hybrid_offload:
            model_entry['hybrid_offload'] = True
        if normalized_mmproj:
            model_entry['vision'] = True
            model_entry['mmproj_filename'] = normalized_mmproj['filename']
        if task_mode != 'chat':
            model_entry['task'] = task_mode
        if requested_engine and requested_engine != 'llama.cpp':
            model_entry['engine'] = requested_engine
        manifest_entry = {
            'repository': repository,
            'revision': revision,
            'filename': filename,
            'bytes': size_bytes,
            'sha256': sha256,
            'license': license_name,
            'verified_metadata_on': today,
            'metadata_source': (
                f'https://www.modelscope.cn/api/v1/models/{repository}'
                if source_platform == 'modelscope'
                else f'https://{metadata_source}/api/models/{repository}'
            ),
        }
        if source_platform == 'modelscope':
            manifest_entry['source_platform'] = 'modelscope'
        if normalized_shards:
            manifest_entry['shards'] = normalized_shards
        if normalized_mmproj:
            manifest_entry['mmproj'] = normalized_mmproj
        if task_mode != 'chat':
            manifest_entry['task'] = task_mode
        if requested_engine and requested_engine != 'llama.cpp':
            manifest_entry['engine'] = requested_engine
        if payload.get('quantization'):
            manifest_entry['quantization'] = str(payload['quantization'])

        record = {
            'model': model_entry,
            'manifest': manifest_entry,
            'ports': allocations,
            'added_at': datetime.now(timezone.utc).isoformat(),
        }
        next_entries = entries + [record]

        # Dry-run full catalog & port collision validation before writing to disk.
        test_config = dict(config or {})
        catalog.validate_with_entries(next_entries)

        path = custom_store_path(test_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, next_entries)
        return copy.deepcopy(model_entry)


def _fast_file_fingerprint(file_path: Path):
    """Compute a deterministic 64-hex fingerprint over file size + leading/trailing 4 MiB."""
    size = file_path.stat().st_size
    h = hashlib.sha256()
    h.update(f'local-gguf:{size}:'.encode('utf8'))
    span = 4 * 1024 * 1024
    with file_path.open('rb') as stream:
        h.update(stream.read(span))
        if size > span:
            stream.seek(max(0, size - span))
            h.update(stream.read(span))
    return h.hexdigest(), size


def add_local_gguf_model(config, payload):
    """Register an existing local .gguf file (and optional local mmproj.gguf) for local llama-server hosting."""
    import deployment_planner
    import model_catalog as catalog

    if not isinstance(payload, dict):
        raise Attention('提交的本地模型参数格式无效。')
    raw_path = str(payload.get('path') or '').strip().strip('"').strip("'")
    if not raw_path or any(ord(c) < 32 for c in raw_path):
        raise Attention('请输入有效的本机 .gguf 文件路径。')
    gguf_path = Path(raw_path).expanduser().resolve()
    if not gguf_path.is_file() or gguf_path.suffix.lower() != '.gguf':
        raise Attention(f'未找到有效的 .gguf 文件：{raw_path}')

    digest, size_bytes = _fast_file_fingerprint(gguf_path)
    if size_bytes <= 0:
        raise Attention('本机 GGUF 文件为空，无法导入。')

    header_bytes = b''
    try:
        with gguf_path.open('rb') as stream:
            header_bytes = stream.read(1024 * 1024)
    except OSError:
        pass
    arch_spec = deployment_planner.extract_architecture_spec(
        gguf_header_bytes=header_bytes,
        name_hint=gguf_path.stem,
    )
    quant, bpw = detect_quant(gguf_path.name)
    params = estimate_params_b('local/' + gguf_path.stem, gguf_path.name, size_bytes, bpw)

    normalized_mmproj = None
    mmproj_bytes = 0
    raw_mmproj_path = str(payload.get('mmproj_path') or '').strip().strip('"').strip("'")
    if raw_mmproj_path:
        mpath = Path(raw_mmproj_path).expanduser().resolve()
        if not mpath.is_file() or mpath.suffix.lower() != '.gguf':
            raise Attention(f'未找到有效的本机 mmproj .gguf 文件：{raw_mmproj_path}')
        mdigest, mmproj_bytes = _fast_file_fingerprint(mpath)
        normalized_mmproj = {
            'repository': 'local/file',
            'revision': '0' * 40,
            'filename': mpath.name,
            'bytes': mmproj_bytes,
            'sha256': mdigest,
            'source_platform': 'local',
            'local_path': str(mpath),
        }

    raw_task = str(payload.get('task') or '').strip().lower()
    task_mode = raw_task if raw_task in {'chat', 'embedding', 'rerank'} else detect_task('local/' + gguf_path.stem, gguf_path.name)
    total_bytes = size_bytes + mmproj_bytes
    download_gib = max(0.01, round(total_bytes / (1024 ** 3), 2))
    min_vram_gib = int(math.ceil(estimate_min_vram_gib(total_bytes)))
    max_context = arch_spec.get('max_context') or 131072
    if not (2048 <= max_context <= 1048576):
        max_context = 131072
    contexts = [c for c in (4096, 8192, 16384, 32768, 65536, 131072) if c <= max_context] or [4096, 8192]
    default_context = 8192 if 8192 in contexts else contexts[0]
    custom_name = str(payload.get('name') or f'{gguf_path.stem} · 本地').strip()[:80]
    family = infer_family('local/' + gguf_path.stem)
    uses = ['本地GGUF']
    if normalized_mmproj:
        uses.append('视觉')
    if task_mode == 'embedding':
        uses.append('向量')
    elif task_mode == 'rerank':
        uses.append('重排')
    else:
        uses.append('通用')

    model_id = _slugify_model_id('local/' + gguf_path.stem, quant, digest)
    quant_tag = re.sub(r'[^a-z0-9_.-]+', '_', quant.lower()).strip('_') or 'gguf'
    alias = f'local/{model_id}:{quant_tag}'
    today = datetime.now(timezone.utc).strftime('%Y-%m-%d')

    with LOCK:
        entries = load_custom_entries(config)
        existing = next((e for e in entries if (e.get('manifest') or {}).get('local_path') == str(gguf_path)), None)
        if existing:
            return copy.deepcopy(existing['model'])

        builtin_ids = {m['id'] for m in catalog.MODELS}
        builtin_aliases = {m['alias'] for m in catalog.MODELS}
        custom_ids = {e['model']['id'] for e in entries}
        custom_aliases = {e['model']['alias'] for e in entries}
        if model_id in builtin_ids or model_id in custom_ids:
            suffix = 2
            while f'{model_id}-{suffix}' in (builtin_ids | custom_ids):
                suffix += 1
            model_id = f'{model_id}-{suffix}'
            alias = f'local/{model_id}:{quant_tag}'
        if alias in (builtin_aliases | custom_aliases):
            alias = f'local/{model_id}-{digest[:4]}:{quant_tag}'

        all_ports = list(catalog.DEPLOYMENT_PORTS)
        for item in entries:
            for row in item.get('ports', []):
                all_ports.append(tuple(row))
        allocations = _allocate_ports(all_ports, model_id, contexts)

        model_entry = {
            'id': model_id,
            'name': custom_name,
            'alias': alias,
            'family': family,
            'params': params,
            'uses': uses,
            'contexts': contexts,
            'default_context': default_context,
            'max_context': max_context,
            'min_vram_gib': min_vram_gib,
            'download_gib': download_gib,
            'kind': 'language',
            'status': 'candidate',
            'custom': True,
            'local_file': True,
            'quant': quant,
            'license': '本地文件',
            'verified_at': today,
            'source': 'local/file',
            'source_url': gguf_path.as_uri(),
            'description': f'本机 GGUF 文件：{gguf_path.name}（{download_gib} GiB），免下载直接由本机 llama-server 托管。',
            'evidence': f'已读取本机文件头与大小校验（{download_gib} GiB）。',
        }
        if normalized_mmproj:
            model_entry['vision'] = True
            model_entry['mmproj_filename'] = normalized_mmproj['filename']
        if task_mode != 'chat':
            model_entry['task'] = task_mode

        manifest_entry = {
            'repository': 'local/file',
            'revision': '0' * 40,
            'filename': gguf_path.name,
            'bytes': size_bytes,
            'sha256': digest,
            'source_platform': 'local',
            'local_path': str(gguf_path),
            'verified_metadata_on': today,
        }
        if normalized_mmproj:
            manifest_entry['mmproj'] = normalized_mmproj
        if task_mode != 'chat':
            manifest_entry['task'] = task_mode

        record = {
            'model': model_entry,
            'manifest': manifest_entry,
            'ports': allocations,
            'added_at': datetime.now(timezone.utc).isoformat(),
        }
        next_entries = entries + [record]
        test_config = dict(config or {})
        catalog.validate_with_entries(next_entries)
        path = custom_store_path(test_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, next_entries)
        return copy.deepcopy(model_entry)


def remove_custom_model(config, model_id):
    """Remove a user-added Hugging Face model if it is not the active bound model."""
    import model_catalog as catalog

    if not isinstance(model_id, str) or not model_id.strip():
        raise Attention('请指定要移除的自定义模型 ID。')
    model_id = model_id.strip()

    active_sel = (config or {}).get('active_language') or catalog.DEFAULT
    if active_sel.get('model') == model_id:
        raise Attention('该自定义模型当前正作为主路由使用，请先切换其他主模型后再移除。')

    with LOCK:
        entries = load_custom_entries(config)
        kept = [e for e in entries if e.get('model', {}).get('id') != model_id]
        if len(kept) == len(entries):
            raise Attention('未找到该自定义模型，可能已被移除；预置精选模型不支持删除。')
        path = custom_store_path(config)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, kept)

    if isinstance(config, dict) and config.get('language_selection', {}).get('model') == model_id:
        config['language_selection'] = copy.deepcopy(catalog.active(config))
        if config.get('workbench_root'):
            cfg_file = Path(config['workbench_root']) / 'config.json'
            if cfg_file.exists():
                atomic_json(cfg_file, {k: v for k, v in config.items() if k != 'workbench_root'})

    return {'removed': model_id}
