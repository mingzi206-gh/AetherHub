"""Curated model presets, dynamic Hugging Face imports, and unified compute compatibility."""
import copy
import json
import math
from pathlib import Path
import re

from gateway import Attention

ROOT = Path(__file__).resolve().parent

DEFAULT = {'provider': 'modelscope-nvidia', 'model': 'qwen4-heresy-q4', 'context': 8192}

PROVIDERS = [
    {
        'id': 'local-gpu',
        'name': '本机 GPU · Ollama / llama.cpp',
        'group': 'local',
        'cost': '本机硬件',
        'url': '',
        'vram_gib': 256,
        'models': [],
        'note': '直连本机 Ollama 或托管 llama-server，零云端延迟。',
    },
    {
        'id': 'modelscope-nvidia',
        'name': '魔搭 · NVIDIA 24GB',
        'group': 'cloud',
        'cost': '魔搭免费额度',
        'url': 'https://www.modelscope.cn/my/mynotebook',
        'vram_gib': 24,
        'models': ['qwen27-q4'],
        'note': '24GB NVIDIA GPU，支持文字推理与 ComfyUI 文生图。',
    },
    {
        'id': 'modelscope-amd',
        'name': '魔搭 · AMD 192GB',
        'group': 'cloud',
        'cost': '魔搭 AMD 额度',
        'url': 'https://www.modelscope.cn/my/mynotebook',
        'vram_gib': 192,
        'models': ['qwen27-q6'],
        'note': '192GB MI300X 超大显存，适合 27B–70B+ 大模型。',
    },
    {
        'id': 'kaggle',
        'name': 'Kaggle · 双 T4 (30GB)',
        'group': 'cloud',
        'cost': '免费每周 GPU 配额',
        'url': 'https://www.kaggle.com/code',
        'vram_gib': 30,
        'models': ['qwen27-q4'],
        'note': '双 T4 30GB 免费每周 GPU 配额，自动拉取权重并接入本机统一网关。',
    },
    {
        'id': 'colab-t4',
        'name': 'Colab · 免费 T4 (15GB)',
        'group': 'cloud',
        'cost': '优先免费账号',
        'url': 'https://colab.research.google.com/',
        'vram_gib': 15,
        'models': ['deepseek9-q4'],
        'note': '优先调度 0 CU 免费 Google 账号跑 T4 15GB，带归属标记保护停机。',
    },
    {
        'id': 'radeon',
        'name': 'Radeon Cloud · 48GB',
        'group': 'cloud',
        'cost': '平台配额',
        'url': 'https://developer.amd.com.cn/radeon/',
        'vram_gib': 48,
        'models': ['qwen27-q6'],
        'note': '48GB AMD 实例，支持 27B Q6 与 128K 长上下文。',
    },
    {
        'id': 'colab-a100',
        'name': 'Colab · 高显存 Pro (96GB)',
        'group': 'cloud',
        'cost': '按 CU 计费',
        'url': 'https://colab.research.google.com/',
        'vram_gib': 96,
        'models': ['qwen27-q6'],
        'note': '高显存 Colab Pro/Ultra 池（按自定义卡序调度 G4 / A100 / H100 / L4），支持大模型、原生 1M 上下文与多账号并行。',
    },
]

# Curated verified baseline models; additional models come from Hugging Face or local Ollama.
MODELS = [
    {
        'id': 'qwen4-heresy-q4',
        'name': 'Qwen3.5 4B · Q4_K_M',
        'quant': 'Q4_K_M',
        'family': 'Qwen',
        'params': 4,
        'kind': 'language',
        'alias': 'workbench/qwen4-heresy-q4:q4_k_m',
        'contexts': [4096, 8192, 16384, 32768],
        'default_context': 8192,
        'max_context': 131072,
        'source': 'mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF',
        'source_url': 'https://huggingface.co/mradermacher/Qwen3.5-4B-SOMPOA-heresy-v2-GGUF',
        'download_gib': 2.52,
        'min_vram_gib': 7,
        'license': 'apache-2.0',
        'status': 'curated',
        'uses': ['轻量入门', '日常对话'],
        'description': '轻量快速启动，8GB 显卡或免费云卡即可流畅运行，适合日常对话与连通测试。',
        'evidence': '固定 revision 与 SHA256 清单。',
    },
    {
        'id': 'deepseek9-q4',
        'name': 'DeepSeek / Qwen3.5 9B · Q4_K_M',
        'quant': 'Q4_K_M',
        'family': 'Qwen',
        'params': 9,
        'kind': 'language',
        'alias': 'deepseek-heretic-9b',
        'contexts': [8192, 16384, 32768, 65536],
        'default_context': 32768,
        'max_context': 131072,
        'source': 'mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF',
        'source_url': 'https://huggingface.co/mradermacher/DeepSeek-V4-Pro-Qwen3.5-9B-UNCENSORED-heretic-i1-GGUF',
        'download_gib': 5.38,
        'min_vram_gib': 12,
        'license': 'apache-2.0',
        'status': 'verified',
        'uses': ['均衡通用', '文本创作'],
        'description': '12GB 显存级均衡主力，兼顾推理与中文写作，免费 T4 即可稳定跑 32K 上下文。',
        'evidence': 'Colab T4 实测通过，固定 GGUF SHA256。',
    },
    {
        'id': 'qwen27-q4',
        'name': 'Qwen3.8 27B · Q4_K_M',
        'quant': 'Q4_K_M',
        'family': 'Qwen',
        'params': 27,
        'kind': 'language',
        'alias': 'huihui_ai/Qwen3.8-abliterated:27b',
        'contexts': [8192, 16384, 32768],
        'default_context': 32768,
        'max_context': 131072,
        'download_gib': 16.5,
        'source': 'huihui_ai/Qwen3.8-abliterated:27b',
        'source_url': 'https://ollama.com/huihui_ai/Qwen3.8-abliterated:27b',
        'min_vram_gib': 24,
        'status': 'verified',
        'uses': ['均衡通用', '文本创作'],
        'description': '24GB 级主力大参数模型，中文理解与长文创作表现均衡，适配 24G 云卡。',
        'evidence': 'Kaggle 双 T4 实测通过。',
    },
    {
        'id': 'qwen27-q6',
        'name': 'Qwen3.8 27B · Q6_K_P',
        'quant': 'Q6_K_P',
        'family': 'Qwen',
        'params': 27,
        'kind': 'language',
        'alias': 'qwen38-27b-uncensored-q6',
        'contexts': [32768, 65536, 131072],
        'default_context': 131072,
        'max_context': 131072,
        'download_gib': 24.1,
        'source': 'HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF',
        'source_url': 'https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF',
        'min_vram_gib': 40,
        'status': 'verified',
        'uses': ['高精度', '长上下文'],
        'description': '高保真 Q6 量化并支持 128K 长上下文，适合 40G/48G 大显存显卡。',
        'evidence': 'Radeon 48G 与 Colab A100 实测通过。',
    },
    {
        'id': 'qwen4-35b-strata-balanced',
        'name': 'Qwen4-35B-A3B · Strata Balanced (MTP)',
        'quant': 'Strata Balanced',
        'family': 'Qwen',
        'params': 35,
        'kind': 'language',
        'engine': 'strata',
        'alias': 'strata/qwen4-35b-a3b-balanced',
        'contexts': [8192, 16384, 32768, 65536, 131072],
        'default_context': 32768,
        'max_context': 131072,
        'download_gib': 21.08,
        'min_vram_gib': 24,
        'license': 'apache-2.0',
        'status': 'curated',
        'uses': ['高速 MoE', '长上下文'],
        'description': '35B MoE 高速推理（Strata 引擎 + 投机解码），24G 显存即可稳定运行长上下文。',
        'evidence': '固定 revision 与 SHA256 清单，支持 Kaggle 双 T4 128K。',
        'source': 'strata-engine/Qwen4-35B-A3B-Strata',
        'source_url': 'https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata',
    },
    {
        'id': 'qwen4-35b-strata-compact',
        'name': 'Qwen4-35B-A3B · Strata Compact (MTP)',
        'quant': 'Strata Compact',
        'family': 'Qwen',
        'params': 35,
        'kind': 'language',
        'engine': 'strata',
        'alias': 'strata/qwen4-35b-a3b-compact',
        'contexts': [8192, 16384, 32768, 65536, 131072],
        'default_context': 65536,
        'max_context': 131072,
        'download_gib': 10.7,
        'min_vram_gib': 12,
        'license': 'apache-2.0',
        'status': 'curated',
        'uses': ['高速 MoE', '长上下文'],
        'description': '10.7 GB 轻量混合精度 MoE，仅需 12G 起步显存，为 128K 超长对话留足空间。',
        'evidence': '固定 revision 与 SHA256 清单，支持 Kaggle 双 T4 128K。',
        'source': 'strata-engine/Qwen4-35B-A3B-Strata',
        'source_url': 'https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata',
    },
    {
        'id': 'muse-glimmer-15-heretic-q8',
        'name': 'Muse Glimmer 1.5 30B · Q8_0 (全精度视觉)',
        'quant': 'Q8_0',
        'family': 'Muse',
        'params': 30,
        'kind': 'language',
        'alias': 'muse-glimmer-1.5-30b-heretic-q8',
        'contexts': [32768, 65536, 131072, 262144, 524288, 1048576],
        'default_context': 1048576,
        'max_context': 1048576,
        'download_gib': 27.58,
        'min_vram_gib': 48,
        'license': 'apache-2.0',
        'status': 'curated',
        'uses': ['编程 Agent', '多模态看图', '1M 上下文'],
        'description': '满血 Q8 精度搭配 BF16 视觉编码器，支持看图理解与最高 1M 上下文，适配 48G/96G 显卡。',
        'evidence': '固定 revision、SHA256 与 mmproj-BF16 清单。',
        'source': 'synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF',
        'source_url': 'https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF',
    },
    {
        'id': 'muse-glimmer-15-heretic-q6',
        'name': 'Muse Glimmer 1.5 30B · Q6_K_L (高精度视觉)',
        'quant': 'Q6_K_L',
        'family': 'Muse',
        'params': 30,
        'kind': 'language',
        'alias': 'muse-glimmer-1.5-30b-heretic-q6',
        'contexts': [32768, 65536, 131072, 262144, 524288, 1048576],
        'default_context': 1048576,
        'max_context': 1048576,
        'download_gib': 21.90,
        'min_vram_gib': 36,
        'license': 'apache-2.0',
        'status': 'curated',
        'uses': ['编程 Agent', '多模态看图', '1M 上下文'],
        'description': '高保真 Q6 精度搭配 BF16 视觉编码器，支持看图与超长上下文，适配 A100 40G / Radeon 48G。',
        'evidence': '固定 revision、SHA256 与 mmproj-BF16 清单。',
        'source': 'synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF',
        'source_url': 'https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF',
    },
    {
        'id': 'muse-glimmer-15-q4',
        'name': 'Muse Glimmer 1.5 30B · UD-Q4_K_XL (省显存)',
        'quant': 'UD-Q4_K_XL',
        'family': 'Muse',
        'params': 30,
        'kind': 'language',
        'alias': 'muse-glimmer-1.5-30b-ud-q4-k-xl',
        'contexts': [16384, 32768, 65536, 131072],
        'default_context': 65536,
        'max_context': 1048576,
        'download_gib': 14.61,
        'min_vram_gib': 22,
        'license': 'apache-2.0',
        'status': 'curated',
        'uses': ['编程 Agent', '多模态看图'],
        'description': '动态 4-bit 量化搭配视觉编码器，22G 显存即可在免费 24G 云卡运行 64K-128K 上下文。',
        'evidence': '固定 revision、SHA256 与 mmproj-Q8_0 清单。',
        'source': 'unsloth/Muse-Glimmer-1.5-30B-GGUF',
        'source_url': 'https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF',
    },
    {
        'id': 'muse-glimmer-15-heretic-q4',
        'name': 'Muse Glimmer 1.5 30B · Q4_K_M (均衡视觉)',
        'quant': 'Q4_K_M',
        'family': 'Muse',
        'params': 30,
        'kind': 'language',
        'alias': 'muse-glimmer-1.5-30b-heretic-q4',
        'contexts': [16384, 32768, 65536, 131072],
        'default_context': 65536,
        'max_context': 1048576,
        'download_gib': 15.77,
        'min_vram_gib': 24,
        'license': 'apache-2.0',
        'status': 'curated',
        'uses': ['编程 Agent', '多模态看图'],
        'description': '均衡 4-bit 量化搭配完整 BF16 视觉编码器，24G 免费云卡即可流畅看图与对话。',
        'evidence': '固定 revision、SHA256 与 mmproj-BF16 清单。',
        'source': 'synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF',
        'source_url': 'https://huggingface.co/synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF',
    },
]

LEGACY_MODELS = {'qwen27-q6', 'qwen27-q4', 'deepseek9-q4'}
LEGACY_PROVIDER_MODELS = {
    ('colab-t4', 'deepseek9-q4'),
    ('modelscope-nvidia', 'qwen27-q4'),
    ('kaggle', 'qwen27-q4'),
    ('modelscope-amd', 'qwen27-q6'),
    ('radeon', 'qwen27-q6'),
    ('colab-a100', 'qwen27-q6'),
}
CAPACITY = {p['id']: p['vram_gib'] for p in PROVIDERS}

# Stable published port allocations for curated GGUF models.
DEPLOYMENT_PORTS = (
    ('qwen4-heresy-q4', 4096, 18200, 18300, 18400),
    ('qwen4-heresy-q4', 8192, 18201, 18301, 18401),
    ('deepseek9-q4', 8192, 18216, 18316, 18416),
    ('deepseek9-q4', 32768, 18217, 18317, 18417),
)
_LOCAL_PORT_COLUMNS = {
    'modelscope-nvidia': 3,
    'modelscope-amd': 4,
    'radeon': 4,
    'kaggle': 3,
    'colab-t4': 3,
    'colab-a100': 3,
    'local-gpu': 3,
}
_LEGACY_LOCAL_PORTS = {18191, 18192}
_LEGACY_REMOTE_PORTS = {'modelscope-nvidia': {18082}, 'modelscope-amd': {18081}}

# Bind curated GGUF/Strata models into compatible cloud/local providers
for _p in PROVIDERS:
    if _p['id'] == 'local-gpu':
        _p['models'] = [m['id'] for m in MODELS]
    elif _p['id'] in {'kaggle', 'modelscope-nvidia', 'colab-t4', 'colab-a100', 'modelscope-amd', 'radeon'}:
        for _m in MODELS:
            if _m['id'] in LEGACY_MODELS:
                continue
            fits = _m['min_vram_gib'] <= _p['vram_gib']
            if not fits and _m.get('engine') == 'strata' and _p['id'] in {'modelscope-nvidia', 'kaggle'}:
                fits = True
            if fits and _m['id'] not in _p['models']:
                _p['models'].append(_m['id'])
        if _p['id'] in {'kaggle', 'modelscope-nvidia', 'modelscope-amd', 'radeon'} and 'deepseek9-q4' not in _p['models']:
            _p['models'].append('deepseek9-q4')

_JSON_CACHE = {}


def _invalid(location, reason):
    raise Attention(f'目录结构错误：{location}：{reason}')


def _read_catalog_json(filename):
    def unique_object(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                _invalid(f'{filename}[{name}]', 'JSON键重复')
            result[name] = value
        return result
    try:
        import aetherhub_paths
        path = aetherhub_paths.asset_path(filename, code_root=ROOT)
        stat = path.stat()
        stamp = (stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        cached = _JSON_CACHE.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        value = json.loads(path.read_text(encoding='utf8'), object_pairs_hook=unique_object)
        _JSON_CACHE[path] = (stamp, value)
        return value
    except (OSError, ValueError) as error:
        _invalid(filename, f'无法读取JSON（{type(error).__name__}）')


def _text(value, location):
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        _invalid(location, '必须为非空字符串且不含控制字符')


def _safe_gguf_relpath(path):
    if not isinstance(path, str) or not path or any(ord(c) < 32 for c in path):
        return False
    if '\\' in path or path.startswith('/') or path.endswith('/') or '//' in path:
        return False
    if not path.lower().endswith(('.gguf', '.strata')):
        return False
    parts = path.split('/')
    if not (1 <= len(parts) <= 3):
        return False
    return all(
        seg and seg not in {'.', '..'} and not any(c in seg for c in ':<>"|?*') and not seg.endswith((' ', '.'))
        for seg in parts
    )


def _positive(value, location, integer=False):
    if (type(value) not in ((int,) if integer else (int, float)) or
            (type(value) is float and not math.isfinite(value)) or value <= 0):
        _invalid(location, '必须为正整数' if integer else '必须为有限正数')


def _strings(value, location):
    if not isinstance(value, list) or not value:
        _invalid(location, '必须为非空字符串列表')
    for index, item in enumerate(value):
        _text(item, f'{location}[{index}]')
    if len(value) != len(set(value)):
        _invalid(location, '列表项重复')


def validate_catalog(models=None, providers=None, manifests=None):
    models = MODELS if models is None else models
    providers = PROVIDERS if providers is None else providers
    manifests = _read_catalog_json('model-manifests.json') if manifests is None else manifests
    if not isinstance(models, list) or not models:
        _invalid('models', '必须为非空列表')
    ids, aliases = set(), set()
    by_id = {}
    for index, model in enumerate(models):
        loc = f'models[{index}]'
        if not isinstance(model, dict):
            _invalid(loc, '必须为对象')
        _text(model.get('id'), loc + '.id')
        loc = f"models[{model['id']}]"
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', model['id']):
            _invalid(loc + '.id', '必须为安全的小写ID')
        if model['id'] in ids:
            _invalid(loc + '.id', 'ID重复')
        ids.add(model['id'])
        by_id[model['id']] = model
        for field in ('name', 'alias', 'family', 'description', 'kind', 'status', 'source', 'source_url', 'evidence'):
            _text(model.get(field), loc + '.' + field)
        if model['alias'] in aliases:
            _invalid(loc + '.alias', 'alias重复')
        aliases.add(model['alias'])
        _strings(model.get('uses'), loc + '.uses')
        for field in ('params', 'min_vram_gib'):
            _positive(model.get(field), loc + '.' + field)
        if 'download_gib' in model:
            _positive(model['download_gib'], loc + '.download_gib')
        contexts = model.get('contexts')
        if not isinstance(contexts, list) or not contexts:
            _invalid(loc + '.contexts', '必须为非空整数列表')
        for idx, ctx in enumerate(contexts):
            _positive(ctx, f'{loc}.contexts[{idx}]', integer=True)
        if len(contexts) != len(set(contexts)):
            _invalid(loc + '.contexts', '上下文重复')
        _positive(model.get('default_context'), loc + '.default_context', integer=True)
        if model['default_context'] not in contexts:
            _invalid(loc + '.default_context', '必须在contexts列表中')
    if not isinstance(manifests, dict):
        _invalid('model-manifests.json', '必须为对象')
    for identity in ids - {'qwen27-q4', 'qwen27-q6'}:
        if identity not in manifests:
            _invalid(f'model-manifests.json[{identity}]', '缺少固定权重清单')
    for identity, artifact in manifests.items():
        loc = f'model-manifests.json[{identity}]'
        if identity not in by_id:
            _invalid(loc, '引用未知模型ID')
        if not isinstance(artifact, dict):
            _invalid(loc, '必须为对象')
        eng = artifact.get('engine')
        if eng is not None and eng not in {'llama.cpp', 'strata', 'vllm', 'audio', 'media', 'ollama'}:
            _invalid(loc + '.engine', '不支持的推理引擎')
        is_repo_engine = eng in {'vllm', 'audio', 'media'}
        rev_val = artifact.get('revision')
        if not isinstance(rev_val, str) or not re.fullmatch(r'[0-9a-f]{40}', rev_val):
            _invalid(loc + '.revision', '必须为40位小写十六进制固定值')
        repository = artifact.get('repository')
        _text(repository, loc + '.repository')
        if repository != by_id[identity]['source']:
            _invalid(loc + '.repository', '与目录source不一致')
        if not is_repo_engine:
            sha_val = artifact.get('sha256')
            if not isinstance(sha_val, str) or not re.fullmatch(r'[0-9a-f]{64}', sha_val):
                _invalid(loc + '.sha256', '必须为64位小写十六进制固定值')
            _positive(artifact.get('bytes'), loc + '.bytes', integer=True)
            name = artifact.get('filename')
            _text(name, loc + '.filename')
            if not _safe_gguf_relpath(name):
                _invalid(loc + '.filename', '必须为安全的GGUF文件名')
        if 'shards' in artifact:
            shards = artifact['shards']
            if not isinstance(shards, list) or len(shards) < 2:
                _invalid(loc + '.shards', '分卷清单必须包含至少 2 个分片')
            for s_idx, shard in enumerate(shards):
                sloc = f'{loc}.shards[{s_idx}]'
                if not isinstance(shard, dict):
                    _invalid(sloc, '必须为对象')
                sname = shard.get('filename')
                _text(sname, sloc + '.filename')
                if not _safe_gguf_relpath(sname):
                    _invalid(sloc + '.filename', '必须为安全的GGUF文件名')
                _positive(shard.get('bytes'), sloc + '.bytes', integer=True)
                ssha = shard.get('sha256')
                if not isinstance(ssha, str) or not re.fullmatch(r'[0-9a-f]{64}', ssha):
                    _invalid(sloc + '.sha256', '必须为64位小写十六进制固定值')
        if 'source_platform' in artifact and artifact['source_platform'] not in {'huggingface', 'modelscope', 'local'}:
            _invalid(loc + '.source_platform', '不支持的模型来源平台')
        if 'task' in artifact and artifact['task'] not in {'chat', 'embedding', 'rerank', 'asr', 'tts', 'image', 'video'}:
            _invalid(loc + '.task', '不支持的模型任务类型')
        if 'mmproj' in artifact:
            mm = artifact['mmproj']
            mloc = f'{loc}.mmproj'
            if not isinstance(mm, dict):
                _invalid(mloc, '必须为对象')
            mname = mm.get('filename')
            _text(mname, mloc + '.filename')
            if not _safe_gguf_relpath(mname):
                _invalid(mloc + '.filename', '必须为安全的GGUF文件名')
            _positive(mm.get('bytes'), mloc + '.bytes', integer=True)
            msha = mm.get('sha256')
            if not isinstance(msha, str) or not re.fullmatch(r'[0-9a-f]{64}', msha):
                _invalid(mloc + '.sha256', '必须为64位小写十六进制固定值')
    if not isinstance(providers, list):
        _invalid('providers', '必须为列表')
    provider_ids = set()
    for index, provider in enumerate(providers):
        loc = f'providers[{index}]'
        if not isinstance(provider, dict):
            _invalid(loc, '必须为对象')
        _text(provider.get('id'), loc + '.id')
        if provider['id'] in provider_ids:
            _invalid(loc + '.id', 'ID重复')
        provider_ids.add(provider['id'])
        for field in ('name', 'cost', 'note'):
            _text(provider.get(field), loc + '.' + field)
        _positive(provider.get('vram_gib'), loc + '.vram_gib')
        _strings(provider.get('models'), loc + '.models')
        for identity in provider['models']:
            if identity not in ids:
                _invalid(loc + '.models', f'引用未知模型ID {identity}')
    return manifests


def _merge_custom_entries(entries, base_models=None, base_providers=None, base_manifests=None, base_ports=None):
    from hf_hub import image_import_issue

    models = copy.deepcopy(MODELS if base_models is None else base_models)
    providers = copy.deepcopy(PROVIDERS if base_providers is None else base_providers)
    manifests = copy.deepcopy(_read_catalog_json('model-manifests.json') if base_manifests is None else base_manifests)
    ports = list(DEPLOYMENT_PORTS if base_ports is None else base_ports)
    for item in entries:
        if not isinstance(item, dict) or not isinstance(item.get('model'), dict):
            _invalid('custom-models.json', '自定义模型条目结构无效')
        model = copy.deepcopy(item['model'])
        models.append(model)
        artifact = copy.deepcopy(item.get('manifest'))
        manifests[model['id']] = artifact
        if isinstance(artifact, dict):
            repository = artifact.get('repository')
            filename = artifact.get('filename')
            if isinstance(repository, str) and isinstance(filename, str):
                issue = image_import_issue(repository, filename, artifact.get('pipeline_tag'))
                if issue:
                    model['deployment_issue'] = issue
        for row in item.get('ports', []):
            ports.append(tuple(row) if isinstance(row, list) else row)
        is_local_only = bool(
            isinstance(artifact, dict)
            and (artifact.get('source_platform') == 'local' or artifact.get('local_path'))
        )
        for p in providers:
            if is_local_only:
                if p['id'] == 'local-gpu' and model['id'] not in p['models']:
                    p['models'].append(model['id'])
                continue
            if p['id'] in {'local-gpu', 'kaggle', 'modelscope-nvidia', 'colab-t4', 'colab-a100', 'modelscope-amd', 'radeon'}:
                fits = model['min_vram_gib'] <= p['vram_gib']
                if not fits and p['id'] in {'modelscope-nvidia', 'kaggle'}:
                    dl_gib = model.get('download_gib') or 0
                    if model.get('hybrid_offload') or (0 < dl_gib <= 36.0):
                        fits = True
                if fits and model['id'] not in p['models']:
                    p['models'].append(model['id'])
    return models, providers, manifests, tuple(ports)


def _runtime_catalog(config=None):
    if isinstance(config, dict) and ('workbench_root' in config or 'custom_models_path' in config):
        import hf_hub
        entries = hf_hub.load_custom_entries(config)
        if entries:
            return _merge_custom_entries(entries)
    return MODELS, PROVIDERS, None, DEPLOYMENT_PORTS


def validate_with_entries(entries):
    models, providers, manifests, ports = _merge_custom_entries(entries)
    validate_catalog(models=models, providers=providers, manifests=manifests)
    validate_deployments(providers=providers, models=models, ports=ports)
    return models, providers, manifests, ports


def is_new(selection):
    provider = selection.get('provider')
    model = selection.get('model')
    if provider:
        return (provider, model) not in LEGACY_PROVIDER_MODELS
    return model not in LEGACY_MODELS


def key(selection):
    suffix = selection['model'] + '-' if is_new(selection) else ''
    return selection['provider'] + '-' + suffix + str(selection['context'])


def manifest(selection, config=None):
    models, providers, manifests, _ = _runtime_catalog(config)
    manifests = validate_catalog(models=models, providers=providers, manifests=manifests)
    selection = validate(selection, config=config)
    if selection['model'] not in manifests:
        raise Attention(f"模型 {selection['model']} 使用原 Ollama / 外部权重入口，无目录 GGUF 清单。")
    return copy.deepcopy(manifests[selection['model']])


def validate_deployments(providers=None, models=None, ports=None, config=None):
    rt_models, rt_providers, _, rt_ports = _runtime_catalog(config) if config is not None else (MODELS, PROVIDERS, None, DEPLOYMENT_PORTS)
    providers = rt_providers if providers is None else providers
    models = rt_models if models is None else models
    ports = rt_ports if ports is None else ports
    allocated = {}
    local = {port: 'legacy bridge' for port in _LEGACY_LOCAL_PORTS}
    remote = {provider: {port: 'legacy service' for port in _LEGACY_REMOTE_PORTS.get(provider, ())} for provider in _LOCAL_PORT_COLUMNS}
    for row in ports:
        if (not isinstance(row, tuple) or len(row) != 5 or
                not isinstance(row[0], str) or not row[0] or
                type(row[1]) is not int or row[1] <= 0):
            raise Attention('部署端口分配行格式错误：' + repr(row))
        identity = row[:2]
        if identity in allocated:
            raise Attention('部署端口重复分配：' + repr(identity))
        if any(type(port) is not int or not 1 <= port <= 65535 for port in row[2:]):
            raise Attention('部署端口超出有效范围：' + repr(identity))
        allocated[identity] = row
        for provider, column in _LOCAL_PORT_COLUMNS.items():
            if row[2] in remote[provider]:
                raise Attention(f'远端端口冲突：{provider} {identity!r} port={row[2]}')
            remote[provider][row[2]] = identity
            if provider in _LEGACY_REMOTE_PORTS:
                if row[column] in local:
                    raise Attention(f'本机桥接端口冲突：{provider} {identity!r} port={row[column]}')
                local[row[column]] = identity
    for provider in providers:
        for model in models:
            if (provider['id'], model['id']) in LEGACY_PROVIDER_MODELS or model['id'] not in provider['models']:
                continue
            if provider['id'] not in _LOCAL_PORT_COLUMNS:
                raise Attention(f"尚未分配部署端口：{provider['id']} {model['id']}")
    return allocated


def _dynamic_port_row(model_id, context, reserved_remote, reserved_local):
    """Deterministically allocate a collision-free port tuple for any custom context length."""
    import hashlib

    seed = f'{model_id}:{context}'.encode('utf8')
    for attempt in range(500):
        digest = hashlib.sha256(seed + (b'' if attempt == 0 else f':{attempt}'.encode())).digest()
        slot = int.from_bytes(digest[:4], 'big') % 2500
        remote_p = 22000 + slot
        nv_local = 25000 + slot
        amd_local = 28000 + slot
        if remote_p not in reserved_remote and nv_local not in reserved_local and amd_local not in reserved_local:
            return (model_id, context, remote_p, nv_local, amd_local)
    raise Attention('动态端口分配空间已满，请清理历史模型或更换上下文长度。')


def deployment(selection, config=None):
    models, providers, _, ports = _runtime_catalog(config)
    selection = validate(selection, config=config)
    if not is_new(selection):
        raise Attention('旧模型使用原平台部署入口，不使用目录端口分配。')
    allocated = validate_deployments(providers=providers, models=models, ports=ports)
    row = allocated.get((selection['model'], selection['context']))
    if row is None:
        reserved_remote = set().union(*_LEGACY_REMOTE_PORTS.values()) | {r[2] for r in allocated.values()}
        reserved_local = set(_LEGACY_LOCAL_PORTS) | {r[3] for r in allocated.values()} | {r[4] for r in allocated.values()}
        row = _dynamic_port_row(selection['model'], selection['context'], reserved_remote, reserved_local)
    base_local = row[_LOCAL_PORT_COLUMNS[selection['provider']]]
    return {
        'relative': 'ai-workbench-' + selection['model'] + '-' + str(selection['context']),
        'remote_port': row[2],
        'local_port': base_local + 3000 if selection['provider'] == 'radeon' else base_local,
    }


def validate(value=None, config=None, *, for_deployment=False):
    models, providers, manifests, ports = _runtime_catalog(config)
    validate_catalog(models=models, providers=providers, manifests=manifests)
    value = DEFAULT if value is None else value
    if not isinstance(value, dict):
        raise Attention('请选择算力节点与模型。')
    provider = next((p for p in providers if p['id'] == value.get('provider')), None)
    model = next((m for m in models if m['id'] == value.get('model')), None)
    if for_deployment and model and model.get('deployment_issue'):
        raise Attention(model['deployment_issue'])
    if not provider or not model or model['id'] not in provider['models']:
        raise Attention('该算力节点与模型暂不兼容，请调整选择。')
    context = value.get('context', model['default_context'])
    if isinstance(context, bool) or not isinstance(context, int) or not (1024 <= context <= 1048576):
        raise Attention('上下文长度需为 1024 至 1048576 之间的整数。')
    if model['id'] not in LEGACY_MODELS:
        validate_deployments(providers=providers, models=models, ports=ports)
    return {'provider': provider['id'], 'model': model['id'], 'context': context}


def details(value=None, config=None):
    models, providers, _, _ = _runtime_catalog(config)
    selection = validate(value, config=config)
    provider = next(p for p in providers if p['id'] == selection['provider'])
    model = next(m for m in models if m['id'] == selection['model'])
    return selection, provider, model


def active(config=None):
    cfg = config or {}
    try:
        return validate(cfg.get('active_language', DEFAULT), config=config)
    except Attention:
        return dict(DEFAULT)


def public(config=None):
    models, providers, manifests, ports = _runtime_catalog(config)
    validate_catalog(models=models, providers=providers, manifests=manifests)
    validate_deployments(providers=providers, models=models, ports=ports)
    blocked = {model['id'] for model in models if model.get('deployment_issue')}
    choices = copy.deepcopy(providers)
    for provider in choices:
        provider['models'] = [identity for identity in provider['models'] if identity not in blocked]
    return {
        'providers': choices,
        'models': copy.deepcopy(models),
    }


validate_catalog()
validate_deployments()
