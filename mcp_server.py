"""Lightweight, zero-dependency local stdio MCP Server for AetherHub control plane.

Lets external AI Agents (Claude Code, Codex CLI, Cursor, Antigravity, OpenClaw) inspect
compute quotas, plan deployments, start/stop models, and probe Tool Calling safety through
AetherHub's loopback-only HTTP API with strict secret redaction and paid-GPU guardrails.
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SERVER_NAME = 'aetherhub'
SERVER_VERSION = '2.3.0'
DEFAULT_PROTOCOL_VERSION = '2024-11-05'
FREE_COLAB_MACHINES = frozenset({'colab-t4', 'colab-free', 'colab-cpu'})
FREE_COLAB_ACCELS = frozenset({'T4', 'CPU', 'NONE'})
PAID_MACHINES = frozenset({'colab-a100', 'colab-g4', 'colab-h100', 'colab-l4', 'colab-v100', 'colab-pro'})
PAID_COLAB_ACCELS = frozenset({'A100', 'G4', 'H100', 'L4', 'V100', 'TPU'})
_PAID_LADDER_PREFIXES = ('h100', 'a100', 'g4', 'l4', 'v100', 'tpu', 'colab-pro', 'colab-paid')
MANUAL_BOOT_URLS = {
    'modelscope-nvidia': 'https://www.modelscope.cn/my/mynotebook',
    'modelscope-amd': 'https://www.modelscope.cn/my/mynotebook',
}

_SENSITIVE_KEY_RE = re.compile(
    r'(api[_-]?key|gateway[_-]?key|secret|password|passwd|cookie|set[_-]?cookie|csrf|'
    r'access[_-]?token|refresh[_-]?token|hf[_-]?token|modelscope[_-]?token|'
    r'rcc[_-]?token|kaggle[_-]?key|kaggle[_-]?token|auth[_-]?token|id[_-]?token|'
    r'admin[_-]?token|sdk[_-]?token|authorization|x-aetherhub-admin-token|'
    r'x-workbench-token|passcode|private[_-]?key|m_session_id)',
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(
    r'(?:'
    r'\bsk-ah-[A-Za-z0-9_-]{8,}\b'
    r'|\bah-admin-[A-Za-z0-9_-]{8,}\b'
    r'|\bhf_[A-Za-z0-9]{12,}\b'
    r'|\brcc_[A-Za-z0-9._-]{8,}\b'
    r'|\bms-[A-Za-z0-9_-]{12,}\b'
    r'|\bKGAT_[A-Za-z0-9._-]{12,}\b'
    r'|\bya29\.[A-Za-z0-9._-]{16,}'
    r'|(?<![A-Za-z0-9_-])1//[A-Za-z0-9._-]{16,}'
    r'|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{6,}\b'
    r')'
)
_CONTEXTUAL_SECRET_PATTERNS = (
    (re.compile(r'(?i)\b(Authorization\s*:\s*Bearer\s+)[^\s\'",;}{]+'), r'\1[REDACTED]'),
    (re.compile(r'(?i)\b(Bearer\s+)[A-Za-z0-9._~+/=-]{12,}'), r'\1[REDACTED]'),
    (re.compile(r'(?i)\b((?:Set-)?Cookie\s*:\s*)[^\r\n]+'), r'\1[REDACTED]'),
    (re.compile(r'(?i)\b(m_session_id|__Host-oneclick[^=\s;]*|aetherhub_admin|sessionid|csrftoken|csrf_token)\s*=\s*[^;\s,\'"}]+'), r'\1=[REDACTED]'),
    (
        re.compile(
            r'(?i)(["\']?(?:AccessToken|MODELSCOPE_API_TOKEN|MODELSCOPE_SDK_TOKEN|modelscope_token|'
            r'HF_TOKEN|HUGGING_FACE_HUB_TOKEN|KAGGLE_KEY|KAGGLE_API_TOKEN|kaggle_key|'
            r'AETHERHUB_ADMIN_TOKEN|ANTHROPIC_API_KEY|ANTHROPIC_AUTH_TOKEN|OPENAI_API_KEY|'
            r'access_token|refresh_token|api_key|client_secret)["\']?\s*[:=]\s*["\']?)'
            r'([^\s"\',;}{]{8,})(["\']?)'
        ),
        r'\1[REDACTED]\3',
    ),
    (re.compile(r'(?i)("username"\s*:\s*"[^"]+"\s*,\s*"key"\s*:\s*")([^"]{8,})(")'), r'\1[REDACTED]\3'),
    (re.compile(r'(?i)("key"\s*:\s*")([^"]{8,})("\s*,\s*"username"\s*:\s*"[^"]+")'), r'\1[REDACTED]\3'),
)
_DYNAMIC_SECRET_ENV_KEYS = (
    'MODELSCOPE_API_TOKEN',
    'MODELSCOPE_SDK_TOKEN',
    'HF_TOKEN',
    'HUGGING_FACE_HUB_TOKEN',
    'KAGGLE_KEY',
    'KAGGLE_API_TOKEN',
    'AETHERHUB_ADMIN_TOKEN',
    'ANTHROPIC_API_KEY',
    'ANTHROPIC_AUTH_TOKEN',
    'RCC_ACCESS_TOKEN',
)


def _redact_text(text: str) -> str:
    cleaned = _SECRET_VALUE_RE.sub('[REDACTED]', text)
    for pattern, repl in _CONTEXTUAL_SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    for env_key in _DYNAMIC_SECRET_ENV_KEYS:
        val = str(os.environ.get(env_key) or '').strip()
        if len(val) >= 10 and val in cleaned:
            cleaned = cleaned.replace(val, '[REDACTED]')
    return cleaned


def redact_secrets(value):
    """Recursively strip secret fields and redact accidental credential patterns."""
    if isinstance(value, dict):
        cleaned = {}
        for k, v in value.items():
            if _SENSITIVE_KEY_RE.search(str(k)):
                continue
            cleaned[k] = redact_secrets(v)
        return cleaned
    if isinstance(value, list):
        return [redact_secrets(item) for item in value]
    if isinstance(value, tuple):
        return [redact_secrets(item) for item in value]
    if isinstance(value, str):
        return _redact_text(value)
    return value


def _is_paid_env_enabled() -> bool:
    return os.environ.get('AETHERHUB_MCP_ALLOW_PAID', '').strip().lower() in {'1', 'true', 'yes'}


def _is_paid_deploy_request(machine: str, colab_gpu_order: list | None = None) -> tuple[bool, str]:
    mach_low = str(machine or '').strip().lower()
    if mach_low in PAID_MACHINES:
        return True, mach_low
    if mach_low.startswith('colab-') and mach_low not in FREE_COLAB_MACHINES:
        return True, mach_low
    if isinstance(colab_gpu_order, list):
        for raw_gpu in colab_gpu_order:
            gpu = str(raw_gpu or '').strip().upper()
            if gpu and gpu not in FREE_COLAB_ACCELS:
                return True, f'{mach_low or "colab"} (gpu={gpu})'
    return False, ''


def _is_free_colab_accel(accel: str) -> bool:
    up = str(accel or '').strip().upper()
    if not up:
        return False
    if up in FREE_COLAB_ACCELS:
        return True
    return bool(re.search(r'(?<![A-Z0-9])(T4|CPU)(?![A-Z0-9])', up))


def _is_paid_ladder_entry(entry: str) -> bool:
    """Return True if a compute acquire ladder token targets a paid Colab GPU tier."""
    tok = str(entry or '').strip().lower()
    if not tok:
        return False
    if tok.startswith(('ssh:', 'local')):
        return False
    if tok in PAID_MACHINES:
        return True
    norm_colab = re.sub(r'[_:/]+', '-', tok)
    if norm_colab.startswith('colab-') and norm_colab not in FREE_COLAB_MACHINES:
        return True
    parts = [p for p in re.split(r'[-_:/\s]+', tok) if p]
    if any(part.upper() in PAID_COLAB_ACCELS for part in parts):
        return True
    return any(
        tok == prefix or tok.startswith((f'{prefix}-', f'{prefix}_', f'{prefix}:'))
        for prefix in _PAID_LADDER_PREFIXES
    )


def _validate_loopback_cdp_url(raw_url: str) -> str:
    """Ensure optional browser CDP URL only targets loopback 127.0.0.1 / localhost."""
    text = str(raw_url or '').strip()
    if not text:
        return ''
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme not in {'http', 'https', 'ws', 'wss'} or parsed.hostname not in {'127.0.0.1', 'localhost'}:
        raise ValueError(f'cdp_url must target loopback 127.0.0.1 or localhost, got: {raw_url!r}')
    if parsed.port is not None and not (1 <= parsed.port <= 65535):
        raise ValueError(f'Invalid loopback CDP port: {parsed.port}')
    return text


def _paid_guardrail_response(action: str, target: str, *, machine: str = '', include_allow_paid_hint: bool = True) -> dict:
    hint = (
        'Set host environment variable AETHERHUB_MCP_ALLOW_PAID=1 in your MCP server config '
        '(and obtain explicit user confirmation with allow_paid=true before retrying), '
        'or choose a free node (radeon, modelscope-amd, modelscope-nvidia, kaggle, colab-t4, local-gpu).'
        if include_allow_paid_hint
        else 'Set host environment variable AETHERHUB_MCP_ALLOW_PAID=1 in your MCP server config to permit paid Colab actions, '
        'or use a free Colab T4 / free cloud / SSH node instead.'
    )
    out = {
        'submitted': False,
        'ok': False,
        'blocked_by_guardrail': True,
        'guardrail_env': 'AETHERHUB_MCP_ALLOW_PAID',
        'action': action,
        'target': target,
        'reason': (
            f'Blocked by paid-GPU guardrail: {action} on {target} bills Colab Compute Units (CU). {hint}'
        ),
    }
    if machine:
        out['machine'] = machine
    return out


def _normalize_colab_account_key(raw: str) -> str:
    val = str(raw or '').strip().lower()
    if not val:
        return ''
    if val.startswith('token.'):
        val = val[len('token.'):]
    if val.endswith('.json'):
        val = val[:-len('.json')]
    return val


def _match_colab_runtimes(runtimes: list, account: str = '', endpoint: str = '') -> list[dict]:
    acc_key = _normalize_colab_account_key(account)
    ep_clean = str(endpoint or '').strip()
    matches: list[dict] = []
    for item in runtimes or []:
        if not isinstance(item, dict):
            continue
        if ep_clean and str(item.get('endpoint') or '').strip() != ep_clean:
            continue
        if acc_key:
            item_keys = {
                _normalize_colab_account_key(item.get('account') or ''),
                _normalize_colab_account_key(item.get('account_label') or ''),
            }
            if acc_key not in item_keys:
                continue
        matches.append(item)
    return matches


def _is_paid_colab_runtime_entry(rt: dict) -> bool:
    accel = str((rt or {}).get('accelerator') or '').strip().upper()
    if not accel:
        return True
    if accel in FREE_COLAB_ACCELS:
        return False
    return True


def _extract_radeon_credits_summary(platforms: dict, state: dict) -> tuple[dict, dict]:
    """Build a normalized Radeon Cloud credit & quota summary and non-mutating enriched platforms dict."""
    enriched_platforms = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (platforms or {}).items()}
    rad = enriched_platforms.get('radeon') if isinstance(enriched_platforms.get('radeon'), dict) else {}
    login = str(rad.get('login') or 'unknown')
    runtime = str(rad.get('runtime') or 'unknown')
    unlimited = bool(rad.get('unlimited_credits'))

    remaining = None
    quota = rad.get('quota') if isinstance(rad.get('quota'), dict) else None
    if quota is not None and isinstance(quota.get('remaining'), (int, float)) and not isinstance(quota.get('remaining'), bool):
        remaining = quota['remaining']
    elif isinstance(rad.get('credits_remaining'), (int, float)) and not isinstance(rad.get('credits_remaining'), bool):
        remaining = rad['credits_remaining']
    elif isinstance(rad.get('credits'), (int, float)) and not isinstance(rad.get('credits'), bool):
        remaining = rad['credits']
    else:
        health_svcs = (state.get('health') or {}).get('services') or {}
        if isinstance(health_svcs, dict):
            for info in health_svcs.values():
                if not isinstance(info, dict):
                    continue
                val = info.get('credits_remaining')
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    remaining = val
                    break

    if unlimited:
        quota_state = 'unlimited'
    elif remaining is not None:
        quota_state = 'reported'
    else:
        raw_qs = str(rad.get('quota_state') or '').strip()
        if raw_qs:
            quota_state = raw_qs
        elif login in {'unconfigured', 'expired'}:
            quota_state = login
        else:
            quota_state = 'unavailable'

    if rad:
        if remaining is not None:
            rad['credits_remaining'] = remaining
            if not isinstance(rad.get('quota'), dict):
                rad['quota'] = {'remaining': remaining, 'unit': 'credits'}
            rad['quota_state'] = 'unlimited' if unlimited else 'reported'
        elif unlimited:
            rad['quota_state'] = 'unlimited'
        enriched_platforms['radeon'] = rad

    if unlimited:
        summary_text = 'unlimited credits'
    elif remaining is not None:
        summary_text = f'{remaining} credits remaining'
    elif login == 'unconfigured':
        summary_text = 'unconfigured (sign in to Radeon Cloud to inspect credits)'
    elif login == 'expired':
        summary_text = 'session expired (re-authenticate to inspect credits)'
    else:
        summary_text = f'credits {quota_state}'

    credits_obj: dict = {
        'login': login,
        'runtime': runtime,
        'remaining': remaining,
        'unit': 'credits',
        'unlimited': unlimited,
        'quota_state': quota_state,
        'summary': summary_text,
    }
    if isinstance(rad.get('pool_status'), dict):
        credits_obj['pool_status'] = dict(rad['pool_status'])
    return enriched_platforms, credits_obj


def validate_loopback_url(raw_url: str) -> str:
    """Enforce loopback-only target so the MCP adapter can never act as an SSRF proxy."""
    text = str(raw_url or 'http://127.0.0.1:18090').strip().rstrip('/')
    parsed = urllib.parse.urlparse(text)
    if parsed.scheme != 'http' or parsed.hostname not in {'127.0.0.1', 'localhost'}:
        raise ValueError(f'AetherHub MCP only connects to loopback http://127.0.0.1:<port>, got: {raw_url!r}')
    port = parsed.port or 18090
    if not (1 <= port <= 65535):
        raise ValueError(f'Invalid loopback port: {port}')
    return f'http://{parsed.hostname}:{port}'


def _is_windows_platform() -> bool:
    return os.name == 'nt'


class AetherHubClient:
    """Thin stdlib HTTP client for AetherHub's loopback control-plane API."""

    def __init__(
        self,
        base_url: str = 'http://127.0.0.1:18090',
        *,
        timeout: float = 45.0,
        admin_token: str | None = None,
        auto_start: bool = False,
        spawn_daemon_fn=None,
    ):
        self.base_url = validate_loopback_url(base_url)
        self.timeout = float(timeout)
        self.auto_start = bool(auto_start)
        self._spawn_daemon_fn = spawn_daemon_fn
        self._spawn_attempted = False
        self._admin_token: str = (
            admin_token if admin_token is not None else os.environ.get('AETHERHUB_ADMIN_TOKEN', '')
        ).strip()
        self._csrf: str = ''
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _default_spawn_daemon(self) -> bool:
        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or '127.0.0.1'
        port = parsed.port or 18090
        desktop_py = Path(__file__).resolve().parent / 'desktop.py'
        if not desktop_py.is_file():
            return False
        cmd = [
            sys.executable, '-B', '-X', 'utf8', str(desktop_py),
            'serve', '--daemon', '--host', host, '--port', str(port),
        ]
        try:
            run_kwargs: dict = {
                'stdin': subprocess.DEVNULL,
                'stdout': subprocess.DEVNULL,
                'stderr': subprocess.DEVNULL,
                'timeout': 15.0,
                'check': False,
            }
            if _is_windows_platform():
                run_kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            subprocess.run(cmd, **run_kwargs)
        except Exception:
            return False
        deadline = time.monotonic() + 12.0
        probe_url = f'{self.base_url}/api/auth/status'
        while time.monotonic() < deadline:
            try:
                with self._opener.open(probe_url, timeout=1.5) as resp:
                    if 200 <= resp.status < 500:
                        return True
            except Exception:
                time.sleep(0.3)
        return False

    def _try_auto_start(self) -> bool:
        if not self.auto_start or self._spawn_attempted:
            return False
        self._spawn_attempted = True
        fn = self._spawn_daemon_fn or self._default_spawn_daemon
        try:
            return bool(fn())
        except Exception:
            return False

    def _request_json(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        retry_csrf: bool = True,
        retry_boot: bool = True,
        bearer_token: str = '',
        timeout: float | None = None,
    ) -> dict:
        url = self.base_url + path
        headers = {'Accept': 'application/json'}
        if bearer_token:
            headers['Authorization'] = f'Bearer {bearer_token}'
        elif self._admin_token:
            headers['X-AetherHub-Admin-Token'] = self._admin_token
        data = None
        if method != 'GET':
            if not bearer_token:
                if not self._csrf:
                    self._refresh_csrf()
                headers['Origin'] = self.base_url
                headers['X-Workbench-Token'] = self._csrf
            headers['Content-Type'] = 'application/json'
            data = json.dumps(body if body is not None else {}, ensure_ascii=False).encode('utf8')

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        req_timeout = self.timeout if timeout is None else float(timeout)
        try:
            with self._opener.open(req, timeout=req_timeout) as resp:
                raw = resp.read().decode('utf8', errors='replace')
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = ''
            try:
                err_body = exc.read().decode('utf8', errors='replace')
            except Exception:
                pass
            if exc.code == 403 and method != 'GET' and not bearer_token and retry_csrf:
                self._csrf = ''
                return self._request_json(
                    method,
                    path,
                    body,
                    retry_csrf=False,
                    retry_boot=retry_boot,
                    bearer_token=bearer_token,
                    timeout=timeout,
                )
            detail = err_body
            try:
                parsed = json.loads(err_body)
                if isinstance(parsed, dict) and parsed.get('error'):
                    err_val = parsed['error']
                    detail = str(err_val.get('message') if isinstance(err_val, dict) else err_val)
            except ValueError:
                pass
            raise RuntimeError(f'AetherHub API HTTP {exc.code}: {_redact_text(detail[:300])}') from exc
        except urllib.error.URLError as exc:
            if retry_boot and self._try_auto_start():
                return self._request_json(
                    method,
                    path,
                    body,
                    retry_csrf=retry_csrf,
                    retry_boot=False,
                    bearer_token=bearer_token,
                    timeout=timeout,
                )
            raise RuntimeError(
                f'Cannot reach local AetherHub at {self.base_url}. '
                f'Start it with `aetherhub serve --daemon` or launch the AetherHub app. ({exc.reason})'
            ) from exc

    def _refresh_csrf(self):
        st = self._request_json('GET', '/api/state')
        token = st.get('csrf')
        if not isinstance(token, str) or not token:
            raise RuntimeError('Failed to obtain CSRF token from AetherHub /api/state.')
        self._csrf = token

    def get(self, path: str) -> dict:
        return self._request_json('GET', path)

    def post(self, path: str, body: dict | None = None) -> dict:
        return self._request_json('POST', path, body)

    def post_v1(self, path: str, body: dict, bearer_token: str, *, timeout: float = 120.0) -> dict:
        return self._request_json('POST', path, body, bearer_token=bearer_token, timeout=timeout)


TOOL_DEFINITIONS = [
    {
        'name': 'aetherhub_status',
        'description': (
            'Inspect local AetherHub unified gateway URL, live text/vision models, routing aliases, '
            'context-guard settings, active deployment jobs, and reconciled cloud/bridge health '
            '(never exposes plaintext keys or cookies).'
        ),
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_compute_status',
        'description': (
            'Inspect local GPU (CUDA / ROCm / Apple Silicon Metal unified memory), Ollama, llama.cpp, '
            'self-hosted SSH hosts, and cloud GPU platforms (ModelScope 24G/192G, Radeon Cloud 48G '
            'including remaining credits and quota state, Kaggle Dual T4, Google Colab pool) including '
            'auth, runtime, and remaining quotas.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'refresh': {'type': 'boolean', 'description': 'Force a live refresh of cloud platform telemetry (default false).'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_list_models',
        'description': (
            'List curated catalog models, imported Hugging Face/ModelScope models, local Ollama models, '
            'and image/video WebApp presets available in AetherHub.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string', 'description': 'Optional case-insensitive keyword filter (ID, name, family).'},
                'include_visual': {'type': 'boolean', 'description': 'Include image/video WebApp presets (default true).'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_inspect_and_plan',
        'description': (
            'Inspect a catalog model ID or any Hugging Face / ModelScope repo URL, parse quantizations '
            'and mmproj vision projectors, and compute optimal free/local GPU & VRAM deployment plans.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'repo_or_model': {'type': 'string', 'description': 'Catalog model ID (e.g. muse-glimmer-15-q4) or HF/ModelScope repo URL.'},
                'context': {'type': 'integer', 'description': 'Optional target context length (e.g. 32768, 65536, 131072).'},
                'mirror': {
                    'type': 'string',
                    'enum': ['auto', 'mirror', 'official'],
                    'description': 'Metadata route for remote inspection (default auto).',
                },
            },
            'required': ['repo_or_model'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': True},
    },
    {
        'name': 'aetherhub_job_status',
        'description': 'Poll stage progress and recent logs for a deployment/stop job_id, or list recent jobs.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'job_id': {'type': 'string', 'description': 'Optional 32-char hex job ID.'},
                'limit': {'type': 'integer', 'description': 'Max recent jobs to return when job_id is omitted (1-20, default 5).'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_deploy',
        'description': (
            'Submit an asynchronous model deployment to a compute node (returns batch_id & job_id). '
            'Radeon Cloud 48GB automatically queues and retries until a GPU lands. '
            'Paid Colab Pro nodes (colab-a100, colab-g4, colab-h100, colab-l4, etc.) are blocked by default '
            'unless the host sets AETHERHUB_MCP_ALLOW_PAID=1 (and the user explicitly confirms allow_paid=true).'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'model': {'type': 'string', 'description': 'Model ID (e.g. qwen4-heresy-q4, muse-glimmer-15-q4, ollama:qwen2.5:7b).'},
                'machine': {
                    'type': 'string',
                    'description': 'Target node ID (local-gpu, radeon, modelscope-nvidia, modelscope-amd, kaggle, colab-t4, colab-a100, or SSH host ID).',
                },
                'context': {'type': 'integer', 'description': 'Optional context length (1024-1048576); >=65536 recommended for coding agents.'},
                'allow_paid': {'type': 'boolean', 'description': 'Must be true only after explicit user consent when targeting paid CU nodes (colab-a100).'},
                'colab_gpu_order': {
                    'type': 'array',
                    'items': {'type': 'string'},
                    'description': 'Optional per-deploy Colab GPU priority override (e.g. ["A100"] or ["G4", "A100"]).',
                },
                'colab_account': {'type': 'string', 'description': 'Optional Colab account slot/filename override (e.g. account1).'},
            },
            'required': ['model', 'machine'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True},
    },
    {
        'name': 'aetherhub_stop_service',
        'description': 'Stop a running model service by service_id and auto-release its cloud GPU to prevent idle credit/CU usage.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'service_id': {'type': 'string', 'description': 'Service ID returned by aetherhub_status.'},
            },
            'required': ['service_id'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': True, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_test_tools',
        'description': 'Run a 2-second standard Tool Calling probe against a live text model to verify agent readiness.',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'service_id': {'type': 'string', 'description': 'Optional service ID; defaults to the first online text model.'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_infer',
        'description': (
            'Offload a text/coding/extraction/summarization subtask directly to a live model deployed on '
            'AetherHub (free cloud GPU or local GPU) through the local /v1 gateway with context-guard protection. '
            'Gateway credentials are handled internally and never exposed.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'prompt': {'type': 'string', 'description': 'Single user prompt text (use either prompt or messages).'},
                'messages': {
                    'type': 'array',
                    'description': 'Optional multi-turn OpenAI-style messages array [{role, content}].',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'role': {'type': 'string'},
                            'content': {'type': 'string'},
                        },
                        'required': ['role', 'content'],
                    },
                },
                'system': {'type': 'string', 'description': 'Optional system instruction prepended to the request.'},
                'model': {'type': 'string', 'description': 'Optional model ID, service_id, or gateway alias; defaults to first ready online model.'},
                'max_tokens': {'type': 'integer', 'description': 'Maximum output tokens (64-16384, default 2048).'},
                'temperature': {'type': 'number', 'description': 'Sampling temperature (0.0-2.0, default 0.3).'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_auth_flow',
        'description': (
            'Zero-friction Agent-assisted cloud GPU sign-in concierge across all 4 free cloud platforms '
            '(AMD Radeon Cloud 48G, Google Colab 15G/Pro+, Kaggle 30G, ModelScope 192G/24G) with zero secrets in chat. '
            'Use action="discover" to auto-detect existing local credentials and see which free GPUs are missing; '
            'use action="start" (with open_browser=true on desktop) to launch zero-copy-paste RFC 8252 loopback OAuth '
            '(Colab & Kaggle), official RCC device link (Radeon), or the 127.0.0.1 dual-lane local secret vault '
            '(ModelScope auto-submit token / 1-click desktop QR window), then action="poll" until authenticated. '
            'Gracefully degrades to remote_code/CLI in headless SSH or Meta Muse sandboxes.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'provider': {
                    'type': 'string',
                    'enum': ['all', 'radeon', 'colab', 'modelscope', 'kaggle'],
                    'description': 'Cloud GPU provider to authenticate, or "all" for onboarding discovery (default "all" when action="discover").',
                },
                'action': {
                    'type': 'string',
                    'enum': ['discover', 'start', 'poll', 'complete'],
                    'description': 'discover: inspect ready/missing providers; start: launch guided login; poll: check completion; complete: headless remote OAuth code exchange.',
                },
                'open_browser': {
                    'type': 'boolean',
                    'description': 'Automatically open the approval or localhost vault URL in the user browser when a local display is available (default true).',
                },
                'mode': {
                    'type': 'string',
                    'enum': ['auto', 'loopback', 'remote_code', 'local_vault'],
                    'description': 'Auth transport mode (default "auto": loopback/local_vault on desktop, remote_code/CLI when headless).',
                },
                'force': {
                    'type': 'boolean',
                    'description': 'Re-authenticate even if credentials already exist (default false).',
                },
                'flow_id': {'type': 'string', 'description': 'Flow ID returned by start (used for poll or complete).'},
                'transaction_id': {'type': 'string', 'description': 'Legacy alias for flow_id when polling radeon auth.'},
                'code': {'type': 'string', 'description': 'One-time OAuth authorization code (only needed for headless action="complete").'},
                'label': {'type': 'string', 'description': 'Optional local account alias for colab start (e.g. account1).'},
                'site': {'type': 'string', 'enum': ['china', 'global'], 'description': 'Radeon Cloud site (default china).'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True},
    },
    {
        'name': 'aetherhub_colab_runtimes',
        'description': (
            'Discover ALL live Google Colab runtimes across bound accounts (including browser-opened A100/G4/H100/T4 '
            'not launched by AetherHub), flag idle high-burn GPUs, adopt an external runtime with automatic idle/countdown '
            'protection (reservation lease), or unassign & destroy a runtime immediately to stop CU billing.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': ['list', 'adopt', 'lease', 'unassign'],
                    'description': 'list: scan all accounts; adopt/lease: claim a runtime & set countdown/idle reaper; unassign: destroy runtime to stop CU billing.',
                },
                'refresh': {'type': 'boolean', 'description': 'Force live rescan when action="list".'},
                'account': {'type': 'string', 'description': 'Optional Colab account alias or filename (e.g. account3 or token.account3.json).'},
                'endpoint': {'type': 'string', 'description': 'Optional Colab runtime endpoint ID (auto-selected if only one matches).'},
                'label': {'type': 'string', 'description': 'Optional display label when adopting/leasing.'},
                'owner_project': {'type': 'string', 'description': 'Optional project name holding the reservation (e.g. liyu-shootout).'},
                'reserve_minutes': {'type': 'number', 'description': 'Countdown lease minutes before automatic unassign if idle/unclaimed (e.g. 30).'},
                'idle_release_sec': {'type': 'integer', 'description': 'Idle seconds before automatic unassign (defaults to colab_settings.idle_release_sec; 0 disables idle reaper).'},
                'sliding_idle_minutes': {'type': 'number', 'description': 'Warm Lease v2 sliding idle window in minutes (resets on every active task/pull, e.g. 20 for QA & fast re-roll).'},
                'hard_ttl_minutes': {'type': 'number', 'description': 'Absolute dead-man switch ceiling in minutes (forces unassign even if a job hangs, e.g. 105).'},
                'auto_unassign': {'type': 'boolean', 'description': 'Auto-destroy runtime when reservation expires or idle timeout hits (default true).'},
                'reason': {'type': 'string', 'description': 'Optional reason note when unassigning.'},
            },
            'required': ['action'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': True, 'openWorldHint': True},
    },
    {
        'name': 'aetherhub_cloud_task',
        'description': (
            'Run long-running commands, Python scripts, or multi-connection aria2c (-x16 -s16) model/shard downloads '
            'detached in the background on a live Colab runtime or SSH GPU host. Eliminates the 30-second silent '
            'disconnect limit of synchronous colab exec: returns task_id immediately, caches downloads on Google Drive '
            'when mounted, writes a 10s heartbeat status.json, and polls compact log tails via short HTTP reads.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'action': {
                    'type': 'string',
                    'enum': ['submit', 'status', 'pull', 'list', 'cancel'],
                    'description': 'submit: start detached task; status: poll progress/artifacts/log tail; pull: incrementally download completed artifacts; list: recent tasks; cancel: stop running task.',
                },
                'task_id': {'type': 'string', 'description': 'Task ID returned by submit (required for status/pull/cancel).'},
                'target': {'type': 'string', 'description': 'Execution target for submit: "colab" (default) or "ssh:<alias>".'},
                'command': {'type': 'string', 'description': 'Shell command to run detached (bash -lc).'},
                'script': {'type': 'string', 'description': 'Python script source to run detached.'},
                'downloads': {
                    'type': 'array',
                    'description': 'Optional preflight downloads fetched via aria2c -x16 -s16 with resume & optional Drive cache.',
                    'items': {
                        'type': 'object',
                        'properties': {
                            'url': {'type': 'string', 'description': 'Direct http/https download URL.'},
                            'filename': {
                                'type': 'string',
                                'description': 'Target filename. Combined with dest when dest is a directory (or used under workdir if dest is omitted).',
                            },
                            'dest': {
                                'type': 'string',
                                'description': 'Target directory OR full file path. If dest ends with "/", is an existing directory, or a distinct filename is provided, saves to <dest>/<filename>.',
                            },
                        },
                        'required': ['url'],
                    },
                },
                'workdir': {'type': 'string', 'description': 'Remote working directory (default /content on Colab).'},
                'account': {'type': 'string', 'description': 'Optional Colab account alias when multiple accounts have live runtimes.'},
                'endpoint': {'type': 'string', 'description': 'Optional Colab runtime endpoint ID.'},
                'label': {'type': 'string', 'description': 'Short human-readable task label.'},
                'use_drive_cache': {'type': 'boolean', 'description': 'Reuse/save downloads in Google Drive cache if mounted (default true).'},
                'inject_tokens': {
                    'type': 'array',
                    'items': {'type': 'string', 'enum': ['hf', 'modelscope']},
                    'description': 'Server-side secret injection from AetherHub Hub Token vault (e.g. ["hf"]); never passes tokens through chat.',
                },
                'artifact_dir': {'type': 'string', 'description': 'Remote directory to monitor for completed output artifacts (e.g. /content/out).'},
                'artifact_glob': {'type': 'string', 'description': 'Optional glob pattern for artifacts (e.g. "*.mp4", default "*").'},
                'local_pull_dir': {'type': 'string', 'description': 'Optional local destination folder for incremental artifact pull.'},
                'dest_dir': {'type': 'string', 'description': 'Local destination folder override when action="pull".'},
                'reserve_minutes_after': {'type': 'number', 'description': 'Hold Colab runtime for N minutes after task finishes before auto-unassign (e.g. 30 for handoff).'},
                'sliding_idle_minutes': {'type': 'number', 'description': 'Optional Warm Lease v2 sliding idle window in minutes (e.g. 20).'},
                'hard_ttl_minutes': {'type': 'number', 'description': 'Optional Warm Lease v2 absolute dead-man switch ceiling in minutes (e.g. 105).'},
                'tail_lines': {'type': 'integer', 'description': 'Log tail lines for status (default 40, max 120).'},
                'limit': {'type': 'integer', 'description': 'Max tasks returned by list (default 20).'},
            },
            'required': ['action'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True},
    },
    {
        'name': 'aetherhub_compute_acquire',
        'description': (
            'Acquire or reuse a GPU compute target by hardware capability (min_vram_gb, min_ram_gb, '
            'exclude_accelerators, custom ladder) instead of hardcoding a single GPU model. '
            'Prioritizes compatible warm runtimes (0s cold start, zero churn) and free pools '
            '(local GPU, SSH, ModelScope 192G/24G, Radeon 48G, Kaggle 30G, Colab T4) before paid Colab Pro+. '
            'Paid Colab tiers require host environment variable AETHERHUB_MCP_ALLOW_PAID=1 AND explicit '
            'allow_paid=true after user confirmation; applies Warm Lease v2 (sliding_idle_minutes + '
            'hard_ttl_minutes) and anti-churn cooldown protection.'
        ),
        'inputSchema': {
            'type': 'object',
            'properties': {
                'min_vram_gb': {'type': 'integer', 'description': 'Minimum GPU VRAM required in GB (default 16).'},
                'min_ram_gb': {'type': 'integer', 'description': 'Minimum host RAM required in GB (default 0).'},
                'prefer_warm': {'type': 'boolean', 'description': 'Reuse an already-online compatible warm GPU first (default true).'},
                'allow_paid': {
                    'type': 'boolean',
                    'description': 'Allow paid Colab Pro/Pro+ tiers (default false; requires host env AETHERHUB_MCP_ALLOW_PAID=1 and explicit user confirmation).',
                },
                'exclude_accelerators': {
                    'type': 'array',
                    'items': {'type': 'string'},
                    'description': 'Accelerator names to exclude (e.g. ["T4"]).',
                },
                'ladder': {
                    'type': 'array',
                    'items': {'type': 'string'},
                    'description': 'Optional preferred hardware ladder order (e.g. ["warm", "radeon-48g", "A100-80G", "L4-24G"]).',
                },
                'sliding_idle_minutes': {'type': 'number', 'description': 'Warm Lease v2 sliding idle window in minutes (default 20).'},
                'hard_ttl_minutes': {'type': 'number', 'description': 'Warm Lease v2 absolute dead-man switch ceiling in minutes (default 120).'},
                'owner_project': {'type': 'string', 'description': 'Optional project identifier holding the lease.'},
                'account': {'type': 'string', 'description': 'Optional Colab account alias/filename constraint (e.g. account2).'},
                'cdp_url': {'type': 'string', 'description': 'Optional loopback-only Chrome/Edge CDP URL (127.0.0.1/localhost) for browser control-plane assist.'},
                'ignore_churn_guard': {'type': 'boolean', 'description': 'Override 25-minute anti-churn cooldown protection (default false).'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True},
    },
]


class AetherHubMcpServer:
    """Protocol handler for MCP JSON-RPC 2.0 requests."""

    def __init__(self, client: AetherHubClient):
        self.client = client

    def _tool_status(self, _args: dict) -> dict:
        state = self.client.get('/api/state')
        gw = state.get('gateway') or {}
        batches = (state.get('release') or {}).get('batches') or []
        active_deployments = []
        for batch in batches[:6]:
            for row in batch.get('rows') or []:
                if row.get('state') in {'queued', 'running', 'withdrawing'}:
                    active_deployments.append({
                        'batch_id': batch.get('id'),
                        'job_id': row.get('job'),
                        'title': row.get('title'),
                        'machine': row.get('machine'),
                        'state': row.get('state'),
                        'message': row.get('message'),
                    })
        health_svcs = (state.get('health') or {}).get('services') or {}
        unhealthy_services = {}
        if isinstance(health_svcs, dict):
            for sid, info in health_svcs.items():
                if not isinstance(info, dict) or sid == 'image':
                    continue
                rstatus = info.get('remote_status')
                if info.get('ready') is False or rstatus in {'reclaimed', 'auth_expired', 'bridge_dead', 'server_down'}:
                    item = {'label': info.get('label', '')}
                    for field in ('remote_status', 'bridge_alive', 'credits_remaining', 'reconciled_at', 'reclaim_reason'):
                        if field in info:
                            item[field] = info[field]
                    unhealthy_services[sid] = item
        update_raw = state.get('update') if isinstance(state.get('update'), dict) else {}
        update_compact = {
            'current_version': update_raw.get('current_version') or state.get('app_version') or '',
            'latest_version': update_raw.get('latest_version') or '',
            'update_available': bool(update_raw.get('update_available')),
            'install_mode': update_raw.get('install_mode') or '',
            'upgrade_command': update_raw.get('upgrade_command') or '',
            'release_url': update_raw.get('release_url') or '',
        }
        return {
            'app_version': state.get('app_version') or update_compact['current_version'],
            'update': update_compact,
            'gateway_base_url': gw.get('base_url'),
            'active_count': gw.get('active_count', 0),
            'healthy_count': gw.get('healthy_count', 0),
            'models': gw.get('models') or [],
            'visual_models': gw.get('visual_models') or [],
            'aliases': gw.get('aliases') or {},
            'gateway_settings': gw.get('settings') or {},
            'active_deployments': active_deployments,
            'status_probes_paused': bool(state.get('status_probes_paused')),
            'alerts': state.get('alerts') or [],
            'unhealthy_services': unhealthy_services,
        }

    def _tool_compute_status(self, args: dict) -> dict:
        refresh = bool(args.get('refresh'))
        path = '/api/compute/status?refresh=1' if refresh else '/api/compute/status'
        comp = self.client.get(path)
        state = self.client.get('/api/state')
        local = state.get('local') or {}
        ssh = (state.get('release') or {}).get('machines') or []
        platforms, radeon_credits = _extract_radeon_credits_summary(comp.get('platforms') or {}, state)
        return {
            'refreshing': bool(comp.get('refreshing')),
            'local': {
                'vram_gib': local.get('vram_gib', 0),
                'unified_memory': bool(local.get('unified_memory')),
                'system_ram_gib': local.get('system_ram_gib'),
                'gpus': local.get('gpus') or [],
                'ollama_running': bool((local.get('ollama') or {}).get('running')),
                'ollama_model_count': len((local.get('ollama') or {}).get('models') or []),
                'llama_ready': bool((local.get('llama') or {}).get('running') or (local.get('llama') or {}).get('binary')),
            },
            'ssh_machines': ssh,
            'cloud_platforms': platforms,
            'radeon_credits': radeon_credits,
        }

    def _tool_list_models(self, args: dict) -> dict:
        query = str(args.get('query') or '').strip().lower()
        include_visual = args.get('include_visual', True) is not False
        state = self.client.get('/api/state')
        catalog = state.get('catalog') or {}
        models = []
        for m in catalog.get('models') or []:
            if m.get('deployment_issue'):
                continue
            hay = f"{m.get('id', '')} {m.get('name', '')} {m.get('family', '')} {m.get('source', '')}".lower()
            if query and query not in hay:
                continue
            models.append({
                'id': m.get('id'),
                'name': m.get('name'),
                'quant': m.get('quant'),
                'min_vram_gib': m.get('min_vram_gib'),
                'max_context': m.get('max_context') or m.get('default_context'),
                'vision': bool(m.get('vision') or m.get('mmproj_filename')),
                'custom': bool(m.get('custom')),
                'description': m.get('description'),
            })
        ollama = []
        for om in ((state.get('local') or {}).get('ollama') or {}).get('models') or []:
            if query and query not in str(om.get('name', '')).lower():
                continue
            ollama.append({
                'id': f"ollama:{om.get('name')}",
                'name': om.get('name'),
                'size_gib': om.get('size_gib'),
                'quantization': om.get('quantization'),
            })
        out = {'models': models, 'ollama_models': ollama}
        if include_visual:
            webapps = []
            for w in catalog.get('webapps') or []:
                hay = f"{w.get('id', '')} {w.get('title', '')} {w.get('space_id', '')}".lower()
                if query and query not in hay:
                    continue
                webapps.append({
                    'id': w.get('id'),
                    'title': w.get('title'),
                    'provider': w.get('provider'),
                    'min_vram_gib': w.get('min_vram_gib'),
                    'description': w.get('description'),
                })
            out['visual_presets'] = webapps
        return out

    def _tool_inspect_and_plan(self, args: dict) -> dict:
        target = str(args.get('repo_or_model') or '').strip()
        if not target:
            raise ValueError('repo_or_model is required')
        req_ctx = args.get('context')
        mirror = str(args.get('mirror') or 'auto')
        is_remote = '/' in target or target.startswith(('http://', 'https://'))
        plan_body: dict = {}
        inspected = None
        if is_remote:
            inspected = self.client.post('/api/hf/inspect', {'repo': target, 'mirror': mirror})
            plan_body['inspected'] = inspected
        else:
            plan_body['model'] = target
        if isinstance(req_ctx, int) and req_ctx >= 1024:
            plan_body['context'] = req_ctx
        plan = self.client.post('/api/deploy/plan', plan_body)
        result: dict = {
            'target': target,
            'best': plan.get('best'),
            'alternatives': (plan.get('alternatives') or [])[:4],
        }
        if inspected:
            kind = inspected.get('kind', 'model')
            summary: dict = {
                'kind': kind,
                'repository': inspected.get('repository'),
                'resolved_from': inspected.get('resolved_from'),
                'file_count': len(inspected.get('files') or []),
                'recommended_mmproj': (inspected.get('recommended_mmproj') or {}).get('filename'),
                'top_files': [
                    {
                        'filename': f.get('filename'),
                        'quant': f.get('quant'),
                        'download_gib': f.get('download_gib'),
                        'min_vram_gib': f.get('min_vram_gib'),
                    }
                    for f in (inspected.get('files') or [])[:6]
                ],
            }
            if kind in {'space', 'image_model', 'safetensors', 'audio', 'video_model'}:
                summary['preset_id'] = inspected.get('preset_id')
                summary['space_id'] = inspected.get('space_id')
                summary['recommended_provider'] = inspected.get('recommended_provider') or ('radeon' if kind == 'space' else None)
                summary['min_vram_gib'] = inspected.get('min_vram_gib')
                if kind == 'space' and (inspected.get('preset_id') or inspected.get('space_id')):
                    summary['deploy_hint'] = {
                        'model': inspected.get('preset_id') or f"space:{inspected.get('space_id')}",
                        'machine': inspected.get('recommended_provider') or 'radeon',
                    }
            result['inspected_summary'] = summary
        return result

    def _tool_job_status(self, args: dict) -> dict:
        job_id = str(args.get('job_id') or '').strip()
        if job_id:
            if not re.fullmatch(r'[0-9a-f]{32}', job_id):
                raise ValueError('job_id 必须为 32 位十六进制字符串。')
            res = self.client.get(f'/api/history?job={job_id}')
            jobs_list = res.get('jobs') or []
            if not jobs_list:
                return {'found': False, 'job_id': job_id}
            j = jobs_list[0]
            return {
                'found': True,
                'id': j.get('id'),
                'action': j.get('action'),
                'state': j.get('state'),
                'started_at': j.get('started_at'),
                'finished_at': j.get('finished_at'),
                'deployment': j.get('deployment'),
                'stages': j.get('stages') or [],
                'recent_logs': (j.get('logs') or [])[-25:],
            }
        limit = max(1, min(int(args.get('limit') or 5), 20))
        res = self.client.get('/api/history')
        items = []
        for j in (res.get('jobs') or [])[:limit]:
            items.append({
                'id': j.get('id'),
                'action': j.get('action'),
                'state': j.get('state'),
                'started_at': j.get('started_at'),
                'finished_at': j.get('finished_at'),
                'deployment': j.get('deployment'),
            })
        return {'jobs': items}

    def _tool_deploy(self, args: dict) -> dict:
        model = str(args.get('model') or '').strip()
        machine = str(args.get('machine') or '').strip()
        if not model or not machine:
            raise ValueError('model 与 machine 均为必填参数。')

        is_paid, paid_target = _is_paid_deploy_request(machine, args.get('colab_gpu_order'))
        paid_allowed = _is_paid_env_enabled() and (args.get('allow_paid') is not False)
        if is_paid and not paid_allowed:
            return _paid_guardrail_response(
                'aetherhub_deploy',
                paid_target or machine,
                machine=machine,
                include_allow_paid_hint=True,
            )

        row: dict = {'model': model, 'machine': machine}
        if isinstance(args.get('context'), int) and args['context'] >= 1024:
            row['context'] = args['context']
        if isinstance(args.get('colab_gpu_order'), list) and args['colab_gpu_order']:
            row['colab_gpu_order'] = [str(g).strip() for g in args['colab_gpu_order'] if str(g).strip()]
        if isinstance(args.get('colab_account'), str) and args['colab_account'].strip():
            row['colab_account'] = args['colab_account'].strip()

        provider_map = {
            'radeon': 'radeon',
            'modelscope-amd': 'modelscope',
            'modelscope-nvidia': 'modelscope',
            'kaggle': 'kaggle',
            'colab-t4': 'colab',
            'colab-a100': 'colab',
        }
        manual_boot_hint = None
        if machine in provider_map:
            try:
                comp = self.client.get('/api/compute/status')
                snap = (comp.get('platforms') or {}).get(machine) or {}
                login_state = str(snap.get('login') or '').strip().lower()
                if login_state in {'unconfigured', 'expired', 'invalid', 'revoked'}:
                    auth_prov = provider_map[machine]
                    needs_force = login_state in {'expired', 'invalid', 'revoked'}
                    next_action_args: dict = {
                        'provider': auth_prov,
                        'action': 'start',
                        'open_browser': True,
                    }
                    if needs_force:
                        next_action_args['force'] = True
                    return {
                        'submitted': False,
                        'auth_required': True,
                        'provider': auth_prov,
                        'machine': machine,
                        'login_state': login_state,
                        'force': needs_force,
                        'next_action': {
                            'tool': 'aetherhub_auth_flow',
                            'arguments': next_action_args,
                        },
                        'reason': (
                            f'Target cloud provider "{auth_prov}" ({machine}) credentials are {login_state} '
                            'and require forced re-authentication (force=true).'
                            if needs_force
                            else f'Target cloud provider "{auth_prov}" ({machine}) is currently {login_state}.'
                        ),
                        'next_step': (
                            f'Credentials for "{auth_prov}" are {login_state} and must be forcibly re-authenticated. '
                            f'Call aetherhub_auth_flow(provider="{auth_prov}", action="start", open_browser=true, force=true) '
                            'to guide the user through 1-click re-sign-in, poll until authenticated, then retry aetherhub_deploy.'
                            if needs_force
                            else f'Call aetherhub_auth_flow(provider="{auth_prov}", action="start", open_browser=true) '
                            'to guide the user through 1-click sign-in, poll until authenticated, then retry aetherhub_deploy.'
                        ),
                    }
                if machine in MANUAL_BOOT_URLS and snap.get('runtime') not in {'running', 'starting'}:
                    manual_boot_hint = {
                        'platform': machine,
                        'current_runtime': snap.get('runtime') or 'stopped',
                        'boot_url': MANUAL_BOOT_URLS[machine],
                        'note': 'Open the platform console to click Start and pass any verification once; AetherHub will auto-detect readiness and finish deploying.',
                    }
            except Exception:
                pass

        res = self.client.post('/api/deployments', {'rows': [row]})
        batch_id = res.get('id')
        job_id = None
        row_state = 'queued'
        row_message = ''
        try:
            st = self.client.get('/api/state')
            for b in (st.get('release') or {}).get('batches') or []:
                if b.get('id') == batch_id and b.get('rows'):
                    r0 = b['rows'][0]
                    job_id = r0.get('job')
                    row_state = r0.get('state', row_state)
                    row_message = r0.get('message', '')
                    break
        except Exception:
            pass

        out = {
            'submitted': row_state != 'invalid',
            'batch_id': batch_id,
            'job_id': job_id,
            'state': row_state,
            'message': row_message,
            'next_step': f'Poll progress with aetherhub_job_status(job_id="{job_id}").' if job_id else 'Inspect readiness with aetherhub_status.',
        }
        if manual_boot_hint:
            out['manual_boot_hint'] = manual_boot_hint
        return out

    def _tool_stop_service(self, args: dict) -> dict:
        service_id = str(args.get('service_id') or '').strip()
        if not service_id:
            raise ValueError('service_id is required')
        res = self.client.post('/api/services/stop', {'id': service_id})
        return {
            'requested': True,
            'service_id': service_id,
            'job_id': res.get('id'),
            'state': res.get('state'),
        }

    def _tool_test_tools(self, args: dict) -> dict:
        service_id = str(args.get('service_id') or '').strip()
        body = {'service_id': service_id} if service_id else {}
        return self.client.post('/api/services/test-tools', body)

    def _tool_infer(self, args: dict) -> dict:
        raw_prompt = args.get('prompt')
        raw_messages = args.get('messages')
        messages: list[dict] = []
        system = str(args.get('system') or '').strip()
        if system:
            messages.append({'role': 'system', 'content': system})
        if isinstance(raw_messages, list) and raw_messages:
            for item in raw_messages:
                if not isinstance(item, dict):
                    continue
                role = str(item.get('role') or 'user').strip().lower()
                if role not in {'system', 'user', 'assistant'}:
                    role = 'user'
                content = str(item.get('content') or '')
                if content:
                    messages.append({'role': role, 'content': content})
        elif isinstance(raw_prompt, str) and raw_prompt.strip():
            messages.append({'role': 'user', 'content': raw_prompt})
        if not any(m['role'] != 'system' for m in messages):
            raise ValueError('Either prompt or a non-empty messages array is required.')

        state = self.client.get('/api/state')
        gw = state.get('gateway') or {}
        creds = self.client.post('/api/gateway/key', {})
        gw_key = str(creds.get('api_key') or creds.get('gateway_key') or gw.get('api_key') or '').strip()
        if not gw_key:
            raise RuntimeError('AetherHub gateway key is unavailable from /api/gateway/key.')

        live_models = gw.get('models') or []
        aliases = gw.get('aliases') or {}
        requested = str(args.get('model') or '').strip()
        target_model = ''
        if requested:
            if requested in aliases:
                target_model = requested
            else:
                for m in live_models:
                    mid = str(m.get('model') or m.get('id') or '')
                    sid = str(m.get('service_id') or m.get('id') or '')
                    if requested in {mid, sid}:
                        target_model = mid or requested
                        break
                if not target_model:
                    target_model = requested
        else:
            ready_first = next((m for m in live_models if m.get('healthy') is not False and m.get('ready') is not False), None)
            chosen = ready_first or (live_models[0] if live_models else None)
            chosen_mid = str((chosen or {}).get('model') or (chosen or {}).get('id') or '')
            if not chosen_mid:
                raise RuntimeError('No online text model is deployed yet. Use aetherhub_deploy first.')
            target_model = chosen_mid

        max_tokens = max(64, min(int(args.get('max_tokens') or 2048), 16384))
        temperature = max(0.0, min(float(args.get('temperature') if args.get('temperature') is not None else 0.3), 2.0))
        resp = self.client.post_v1(
            '/v1/chat/completions',
            {
                'model': target_model,
                'messages': messages,
                'stream': False,
                'max_tokens': max_tokens,
                'temperature': temperature,
            },
            bearer_token=gw_key,
            timeout=120.0,
        )
        choices = resp.get('choices') or []
        first = choices[0] if choices and isinstance(choices[0], dict) else {}
        msg = first.get('message') if isinstance(first.get('message'), dict) else {}
        out: dict = {
            'model': resp.get('model') or target_model,
            'content': str(msg.get('content') or ''),
            'finish_reason': first.get('finish_reason'),
            'usage': resp.get('usage') or {},
        }
        reasoning = msg.get('reasoning_content') or msg.get('reasoning')
        if isinstance(reasoning, str) and reasoning.strip():
            out['reasoning'] = reasoning
        return out

    def _tool_auth_flow(self, args: dict) -> dict:
        provider = str(args.get('provider') or '').strip().lower()
        raw_action = str(args.get('action') or '').strip().lower()
        if not raw_action:
            action = 'discover' if provider in {'', 'all'} else 'start'
        else:
            action = raw_action

        if action == 'discover' or (action == 'start' and provider in {'', 'all'}):
            return self.client.get('/api/compute/auth/discover?auto_refresh=1')

        if provider not in {'radeon', 'colab', 'modelscope', 'kaggle'}:
            raise ValueError(f'Unsupported auth_flow provider: {provider!r}')

        if action == 'start':
            payload: dict = {
                'provider': provider,
                'mode': str(args.get('mode') or 'auto').strip().lower(),
                'site': str(args.get('site') or 'china').strip().lower(),
                'force': bool(args.get('force', False)),
            }
            raw_label = args.get('label')
            if isinstance(raw_label, str) and raw_label.strip():
                payload['label'] = raw_label.strip()
            if 'open_browser' in args and args.get('open_browser') is not None:
                payload['open_browser'] = bool(args.get('open_browser'))
            return self.client.post('/api/compute/auth/concierge/start', payload)

        if action == 'poll':
            fid = str(args.get('flow_id') or args.get('transaction_id') or '').strip()
            if not fid:
                raise ValueError('flow_id (or transaction_id for radeon) is required when polling auth.')
            return self.client.post(
                '/api/compute/auth/concierge/poll',
                {'provider': provider, 'flow_id': fid, 'transaction_id': fid},
            )

        if action == 'complete':
            fid = str(args.get('flow_id') or '').strip()
            code = str(args.get('code') or '').strip()
            if not fid or not code:
                raise ValueError('flow_id and code are required when completing remote OAuth.')
            return self.client.post(
                '/api/compute/auth/concierge/complete',
                {'provider': provider, 'flow_id': fid, 'code': code},
            )

        raise ValueError(f'Unsupported auth_flow action: {action!r}')

    def _guard_paid_colab_target(self, action_name: str, *, account: str = '', endpoint: str = '', target: str = '') -> dict | None:
        """Enforce host-side AETHERHUB_MCP_ALLOW_PAID=1 before adopting, leasing, allocating, or submitting paid Colab work."""
        if _is_paid_env_enabled():
            return None
        tgt_low = str(target or '').strip().lower()
        if tgt_low in PAID_MACHINES or (tgt_low.startswith('colab-') and tgt_low not in FREE_COLAB_MACHINES):
            return _paid_guardrail_response(action_name, tgt_low, include_allow_paid_hint=False)
        try:
            listing = self.client.get('/api/colab/runtimes')
        except Exception:
            return _paid_guardrail_response(
                action_name,
                endpoint or account or target or 'colab',
                include_allow_paid_hint=False,
            )
        runtimes = listing.get('runtimes') if isinstance(listing, dict) else []
        matches = _match_colab_runtimes(runtimes, account=account, endpoint=endpoint)
        if not matches:
            return _paid_guardrail_response(
                action_name,
                endpoint or account or target or 'colab (unverified/new runtime)',
                include_allow_paid_hint=False,
            )
        paid_matches = [rt for rt in matches if _is_paid_colab_runtime_entry(rt)]
        if paid_matches:
            accels = sorted({str(rt.get('accelerator') or 'GPU').upper() for rt in paid_matches})
            resp = _paid_guardrail_response(
                action_name,
                f"colab ({'/'.join(accels)})",
                include_allow_paid_hint=False,
            )
            resp['accelerators'] = accels
            return resp
        return None

    def _tool_colab_runtimes(self, args: dict) -> dict:
        action = str(args.get('action') or 'list').strip().lower()
        if action == 'list':
            path = '/api/colab/runtimes?refresh=1' if bool(args.get('refresh')) else '/api/colab/runtimes'
            return self.client.get(path)
        if action == 'allocate':
            if not _is_paid_env_enabled():
                return _paid_guardrail_response('colab_runtimes:allocate', 'colab', include_allow_paid_hint=False)
            raise ValueError('Unsupported colab_runtimes action: "allocate". Use aetherhub_deploy or list/adopt/lease/unassign.')
        if action in {'adopt', 'lease'}:
            blocked = self._guard_paid_colab_target(
                f'colab_runtimes:{action}',
                account=str(args.get('account') or ''),
                endpoint=str(args.get('endpoint') or ''),
            )
            if blocked is not None:
                return blocked
            body: dict = {
                'account': str(args.get('account') or ''),
                'endpoint': str(args.get('endpoint') or ''),
                'label': str(args.get('label') or ''),
                'owner_project': str(args.get('owner_project') or ''),
                'reserve_minutes': float(args.get('reserve_minutes') or 0),
                'auto_unassign': args.get('auto_unassign', True) is not False,
            }
            if args.get('idle_release_sec') is not None:
                body['idle_release_sec'] = int(args['idle_release_sec'])
            if args.get('sliding_idle_minutes') is not None:
                body['sliding_idle_minutes'] = float(args['sliding_idle_minutes'])
            if args.get('hard_ttl_minutes') is not None:
                body['hard_ttl_minutes'] = float(args['hard_ttl_minutes'])
            return self.client.post('/api/colab/runtimes/adopt', body)
        if action == 'unassign':
            return self.client.post('/api/colab/runtimes/unassign', {
                'account': str(args.get('account') or ''),
                'endpoint': str(args.get('endpoint') or ''),
                'reason': str(args.get('reason') or 'manual'),
            })
        raise ValueError(f'Unsupported colab_runtimes action: {action!r}. Use list, adopt, lease, or unassign.')

    def _tool_cloud_task(self, args: dict) -> dict:
        action = str(args.get('action') or 'list').strip().lower()
        if action == 'list':
            limit = max(1, min(int(args.get('limit') or 20), 50))
            return self.client.get(f'/api/cloud/tasks?limit={limit}')
        if action == 'submit':
            target = str(args.get('target') or 'colab').strip()
            target_low = target.lower()
            if target_low == 'colab' or target_low.startswith('colab'):
                blocked = self._guard_paid_colab_target(
                    'cloud_task:submit',
                    account=str(args.get('account') or ''),
                    endpoint=str(args.get('endpoint') or ''),
                    target=target,
                )
                if blocked is not None:
                    return blocked
            body: dict = {
                'target': target or 'colab',
                'command': str(args.get('command') or ''),
                'script': str(args.get('script') or ''),
                'workdir': str(args.get('workdir') or ''),
                'account': str(args.get('account') or ''),
                'endpoint': str(args.get('endpoint') or ''),
                'label': str(args.get('label') or ''),
                'use_drive_cache': args.get('use_drive_cache', True) is not False,
                'reserve_minutes_after': float(args.get('reserve_minutes_after') or 0),
            }
            if isinstance(args.get('downloads'), list):
                body['downloads'] = args['downloads']
            if isinstance(args.get('inject_tokens'), list):
                body['inject_tokens'] = args['inject_tokens']
            if args.get('artifact_dir'):
                body['artifact_dir'] = str(args['artifact_dir'])
            if args.get('artifact_glob'):
                body['artifact_glob'] = str(args['artifact_glob'])
            if args.get('local_pull_dir'):
                body['local_pull_dir'] = str(args['local_pull_dir'])
            if args.get('sliding_idle_minutes') is not None:
                body['sliding_idle_minutes'] = float(args['sliding_idle_minutes'])
            if args.get('hard_ttl_minutes') is not None:
                body['hard_ttl_minutes'] = float(args['hard_ttl_minutes'])
            return self.client.post('/api/cloud/tasks', body)
        if action == 'status':
            task_id = str(args.get('task_id') or '').strip()
            if not task_id:
                raise ValueError('task_id is required when action="status".')
            tail = max(1, min(int(args.get('tail_lines') or 40), 120))
            return self.client.get(f'/api/cloud/tasks/{urllib.parse.quote(task_id, safe="")}?tail={tail}')
        if action == 'pull':
            task_id = str(args.get('task_id') or '').strip()
            if not task_id:
                raise ValueError('task_id is required when action="pull".')
            body_pull = {}
            if args.get('dest_dir'):
                body_pull['dest_dir'] = str(args['dest_dir'])
            elif args.get('local_pull_dir'):
                body_pull['dest_dir'] = str(args['local_pull_dir'])
            return self.client.post(f'/api/cloud/tasks/{urllib.parse.quote(task_id, safe="")}/pull', body_pull)
        if action == 'cancel':
            task_id = str(args.get('task_id') or '').strip()
            if not task_id:
                raise ValueError('task_id is required when action="cancel".')
            return self.client.post(f'/api/cloud/tasks/{urllib.parse.quote(task_id, safe="")}/cancel', {})
        raise ValueError(f'Unsupported cloud_task action: {action!r}. Use submit, status, pull, list, or cancel.')

    def _tool_compute_acquire(self, args: dict) -> dict:
        paid_env = _is_paid_env_enabled()
        req_allow_paid = bool(args.get('allow_paid', False))

        raw_excludes = args.get('exclude_accelerators')
        excludes: list[str] = []
        if isinstance(raw_excludes, str):
            raw_excludes = [part.strip() for part in raw_excludes.split(',')]
        if isinstance(raw_excludes, list):
            for item in raw_excludes:
                val = str(item or '').strip()
                if val and val not in excludes:
                    excludes.append(val)

        raw_ladder = args.get('ladder')
        ladder: list[str] = []
        if isinstance(raw_ladder, str):
            raw_ladder = [part.strip() for part in raw_ladder.split(',')]
        if isinstance(raw_ladder, list):
            for item in raw_ladder:
                val = str(item or '').strip()
                if val:
                    ladder.append(val)

        paid_entries = [entry for entry in ladder if _is_paid_ladder_entry(entry)]
        free_entries = [entry for entry in ladder if not _is_paid_ladder_entry(entry)]

        if not paid_env:
            if req_allow_paid:
                target_label = f"ladder ({', '.join(paid_entries)})" if paid_entries else 'paid Colab tier (allow_paid=true)'
                resp = _paid_guardrail_response('aetherhub_compute_acquire', target_label, include_allow_paid_hint=True)
                resp['status'] = 'paid_blocked'
                return resp
            if ladder and not free_entries:
                resp = _paid_guardrail_response(
                    'aetherhub_compute_acquire',
                    f"paid-only ladder ({', '.join(paid_entries)})",
                    include_allow_paid_hint=True,
                )
                resp['status'] = 'paid_blocked'
                return resp
            effective_allow_paid = False
            effective_ladder = free_entries if ladder else []
        else:
            effective_allow_paid = req_allow_paid
            effective_ladder = ladder

        min_vram_raw = args.get('min_vram_gb')
        min_ram_raw = args.get('min_ram_gb')
        sliding_raw = args.get('sliding_idle_minutes')
        hard_ttl_raw = args.get('hard_ttl_minutes')
        cdp_url = _validate_loopback_cdp_url(str(args.get('cdp_url') or ''))

        payload: dict = {
            'min_vram_gb': max(0, int(16 if min_vram_raw is None else min_vram_raw)),
            'min_ram_gb': max(0, int(0 if min_ram_raw is None else min_ram_raw)),
            'prefer_warm': args.get('prefer_warm', True) is not False,
            'allow_paid': effective_allow_paid,
            'exclude_accelerators': excludes,
            'ladder': effective_ladder,
            'sliding_idle_minutes': float(20 if sliding_raw is None else sliding_raw),
            'hard_ttl_minutes': float(120 if hard_ttl_raw is None else hard_ttl_raw),
            'owner_project': str(args.get('owner_project') or '').strip(),
            'account': str(args.get('account') or '').strip(),
            'cdp_url': cdp_url,
            'ignore_churn_guard': bool(args.get('ignore_churn_guard', False)),
        }
        result = self.client.post('/api/compute/acquire', payload)
        if not paid_env and isinstance(result, dict) and result.get('ok'):
            res_prov = str(result.get('provider') or '').strip().lower()
            res_accel = str(result.get('accelerator') or '').strip()
            if res_prov.startswith('colab') and res_accel and not _is_free_colab_accel(res_accel):
                blocked = _paid_guardrail_response(
                    'aetherhub_compute_acquire',
                    f'colab ({res_accel})',
                    include_allow_paid_hint=True,
                )
                blocked['status'] = 'paid_blocked'
                return blocked
        return result

    def dispatch_tool(self, name: str, arguments: dict | None) -> tuple[dict, bool]:
        args = arguments if isinstance(arguments, dict) else {}
        handlers = {
            'aetherhub_status': self._tool_status,
            'aetherhub_compute_status': self._tool_compute_status,
            'aetherhub_list_models': self._tool_list_models,
            'aetherhub_inspect_and_plan': self._tool_inspect_and_plan,
            'aetherhub_job_status': self._tool_job_status,
            'aetherhub_deploy': self._tool_deploy,
            'aetherhub_stop_service': self._tool_stop_service,
            'aetherhub_test_tools': self._tool_test_tools,
            'aetherhub_infer': self._tool_infer,
            'aetherhub_auth_flow': self._tool_auth_flow,
            'aetherhub_colab_runtimes': self._tool_colab_runtimes,
            'aetherhub_cloud_task': self._tool_cloud_task,
            'aetherhub_compute_acquire': self._tool_compute_acquire,
        }
        fn = handlers.get(name)
        if fn is None:
            return redact_secrets({'error': f'Unknown tool: {name}'}), True
        try:
            payload = redact_secrets(fn(args))
            return payload, False
        except Exception as exc:
            return redact_secrets({'error': str(exc)}), True

    def handle_message(self, msg: dict) -> dict | None:
        """Process one JSON-RPC 2.0 message and return a response dict (or None for notifications)."""
        if not isinstance(msg, dict):
            return {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32600, 'message': 'Invalid Request'}}

        req_id = msg.get('id')
        method = msg.get('method')
        params = msg.get('params') or {}

        # Notifications have no id and expect no reply.
        if req_id is None and isinstance(method, str) and method.startswith('notifications/'):
            return None

        if method == 'initialize':
            client_proto = params.get('protocolVersion') if isinstance(params, dict) else None
            proto = client_proto if isinstance(client_proto, str) and client_proto else DEFAULT_PROTOCOL_VERSION
            return {
                'jsonrpc': '2.0',
                'id': req_id,
                'result': {
                    'protocolVersion': proto,
                    'capabilities': {'tools': {'listChanged': False}},
                    'serverInfo': {'name': SERVER_NAME, 'version': SERVER_VERSION},
                    'instructions': (
                        'AetherHub local & cloud GPU compute orchestrator MCP. '
                        'Always check aetherhub_status and aetherhub_compute_status (including Radeon Cloud remaining credits) '
                        'before deploying; prefer local or free cloud GPUs (ModelScope 192G/24G, Radeon 48G auto-queueing, '
                        'Kaggle Dual T4, Colab free T4); paid Colab nodes/adopt/tasks/acquire require host env AETHERHUB_MCP_ALLOW_PAID=1 '
                        'and explicit user consent; use aetherhub_compute_acquire for capability-driven GPU selection, '
                        'aetherhub_infer to offload subtasks to live deployed models, '
                        'aetherhub_cloud_task for detached downloads/scripts immune to 30s timeouts, '
                        'aetherhub_colab_runtimes to inspect/adopt/lease/unassign Colab GPUs, and aetherhub_stop_service when done.'
                    ),
                },
            }

        if method == 'ping':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {}}

        if method == 'tools/list':
            return {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': TOOL_DEFINITIONS}}

        if method == 'tools/call':
            name = params.get('name') if isinstance(params, dict) else ''
            arguments = params.get('arguments') if isinstance(params, dict) else {}
            result_obj, is_error = self.dispatch_tool(str(name or ''), arguments)
            return {
                'jsonrpc': '2.0',
                'id': req_id,
                'result': {
                    'content': [{'type': 'text', 'text': json.dumps(result_obj, ensure_ascii=False, indent=2)}],
                    'isError': is_error,
                },
            }

        if req_id is None:
            return None
        return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32601, 'message': _redact_text(f'Method not found: {method}')}}


def serve_stdio(server: AetherHubMcpServer, stdin=None, stdout=None):
    """Run line-delimited JSON-RPC 2.0 MCP loop on stdio streams."""
    in_stream = stdin if stdin is not None else sys.stdin.buffer
    out_stream = stdout if stdout is not None else sys.stdout.buffer
    for raw_line in in_stream:
        if isinstance(raw_line, bytes):
            line = raw_line.decode('utf8', errors='replace').strip()
        else:
            line = str(raw_line).strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            resp = {'jsonrpc': '2.0', 'id': None, 'error': {'code': -32700, 'message': 'Parse error'}}
        else:
            resp = server.handle_message(msg)
        if resp is not None:
            wire_text = json.dumps(resp, ensure_ascii=False) + '\n'
            if isinstance(out_stream, io.TextIOBase):
                out_stream.write(wire_text)
            else:
                out_stream.write(wire_text.encode('utf8'))
            out_stream.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='AetherHub local stdio MCP server')
    parser.add_argument(
        '--url',
        default=os.environ.get('AETHERHUB_URL', 'http://127.0.0.1:18090'),
        help='Loopback AetherHub URL (default: http://127.0.0.1:18090)',
    )
    parser.add_argument(
        '--no-auto-start',
        action='store_true',
        help='Do not automatically launch `aetherhub serve --daemon` when local AetherHub is stopped.',
    )
    args = parser.parse_args(argv)
    auto_start = (not args.no_auto_start) and (os.environ.get('AETHERHUB_MCP_AUTO_START', '1') != '0')
    client = AetherHubClient(args.url, auto_start=auto_start)
    server = AetherHubMcpServer(client)
    serve_stdio(server)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
