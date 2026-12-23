"""Centralized runtime engine version config and isolated Hub token store (private/hub-tokens.json)."""
import json
import os
from pathlib import Path
import re

from gateway import Attention, atomic_json

ROOT = Path(__file__).resolve().parent
DEFAULT_LLAMA_TAG = 'b13509'
_TAG_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{1,47}$')


def normalize_llama_tag(raw, default=DEFAULT_LLAMA_TAG):
    text = str(raw or '').strip()
    if not text:
        return default
    if not _TAG_RE.fullmatch(text):
        raise Attention('llama.cpp 版本标签格式无效（示例：b13509）。')
    return text


def runtime_versions_settings(config=None):
    cfg = config if isinstance(config, dict) else {}
    raw = cfg.get('runtime_versions') if isinstance(cfg.get('runtime_versions'), dict) else {}
    env_tag = os.environ.get('AETHERHUB_LLAMA_TAG', '').strip()
    candidate = raw.get('llama_cpp_tag') or env_tag or DEFAULT_LLAMA_TAG
    try:
        tag = normalize_llama_tag(candidate, DEFAULT_LLAMA_TAG)
    except Attention:
        tag = DEFAULT_LLAMA_TAG
    return {
        'llama_cpp_tag': tag,
        'default_llama_cpp_tag': DEFAULT_LLAMA_TAG,
    }


def llama_tag(config=None):
    return runtime_versions_settings(config)['llama_cpp_tag']


def cache_dir(config=None) -> Path:
    """Return OS-portable local cache directory (no personal drive-letter hardcoding)."""
    env_dir = os.environ.get('AETHERHUB_CACHE_DIR', '').strip()
    if env_dir:
        return Path(env_dir).expanduser()
    cfg = config if isinstance(config, dict) else {}
    cfg_dir = str(cfg.get('cache_dir') or '').strip()
    if cfg_dir:
        return Path(cfg_dir).expanduser()
    base = Path(cfg.get('workbench_root', ROOT))
    return base / 'private/cache'


def cache_path(relpath: str, config=None) -> Path:
    return cache_dir(config) / relpath


def hub_tokens_path(config=None):
    cfg = config if isinstance(config, dict) else {}
    base = Path(cfg.get('workbench_root', ROOT))
    return base / 'private/hub-tokens.json'


def _mask_token(value):
    text = str(value or '').strip()
    if not text:
        return ''
    if len(text) <= 8:
        return text[:2] + '…'
    return text[:4] + '…' + text[-4:]


def load_hub_tokens(config=None):
    """Read HF / ModelScope access tokens from private/hub-tokens.json with env fallback."""
    stored = {}
    path = hub_tokens_path(config)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding='utf8'))
            if isinstance(raw, dict):
                stored = raw
        except (OSError, ValueError):
            stored = {}
    hf = str(
        stored.get('hf_token')
        or os.environ.get('HF_TOKEN')
        or os.environ.get('HUGGING_FACE_HUB_TOKEN')
        or ''
    ).strip()
    ms = str(
        stored.get('modelscope_token')
        or os.environ.get('MODELSCOPE_API_TOKEN')
        or os.environ.get('MODELSCOPE_TOKEN')
        or ''
    ).strip()
    return {'hf_token': hf, 'modelscope_token': ms}


def hub_tokens_status(config=None):
    """Return safe, non-secret status summary for UI and /api/state."""
    stored = {}
    path = hub_tokens_path(config)
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding='utf8'))
            if isinstance(raw, dict):
                stored = raw
        except (OSError, ValueError):
            stored = {}
    effective = load_hub_tokens(config)
    return {
        'hf_configured': bool(effective['hf_token']),
        'hf_source': 'saved' if stored.get('hf_token') else ('env' if effective['hf_token'] else 'none'),
        'hf_preview': _mask_token(effective['hf_token']),
        'modelscope_configured': bool(effective['modelscope_token']),
        'modelscope_source': (
            'saved' if stored.get('modelscope_token')
            else ('env' if effective['modelscope_token'] else 'none')
        ),
        'modelscope_preview': _mask_token(effective['modelscope_token']),
    }


def save_hub_tokens(config, payload):
    """Persist or clear HF / ModelScope tokens in private/hub-tokens.json; never returns plaintext."""
    if not isinstance(payload, dict):
        raise Attention('令牌配置格式无效。')
    path = hub_tokens_path(config)
    current = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding='utf8'))
            if isinstance(raw, dict):
                current = dict(raw)
        except (OSError, ValueError):
            current = {}

    for key in ('hf_token', 'modelscope_token'):
        if key not in payload:
            continue
        val = payload.get(key)
        if val is None:
            continue
        if not isinstance(val, str):
            raise Attention(f'{key} 必须为字符串。')
        cleaned = val.strip()
        if any(ord(c) < 32 for c in cleaned) or len(cleaned) > 512:
            raise Attention('令牌格式无效。')
        if cleaned:
            current[key] = cleaned
        else:
            current.pop(key, None)

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, current)
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return hub_tokens_status(config)
