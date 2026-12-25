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
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

SERVER_NAME = 'aetherhub'
SERVER_VERSION = '2.1.0'
DEFAULT_PROTOCOL_VERSION = '2024-11-05'
PAID_MACHINES = frozenset({'colab-a100'})
MANUAL_BOOT_URLS = {
    'modelscope-nvidia': 'https://www.modelscope.cn/my/mynotebook',
    'modelscope-amd': 'https://www.modelscope.cn/my/mynotebook',
    'radeon': 'https://developer.amd.com.cn/radeon/',
}

_SENSITIVE_KEY_RE = re.compile(
    r'(api[_-]?key|gateway[_-]?key|secret|password|passwd|cookie|csrf|access[_-]?token|refresh[_-]?token|hf[_-]?token|modelscope[_-]?token)',
    re.IGNORECASE,
)
_SECRET_VALUE_RE = re.compile(r'\b(sk-ah-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{12,})\b')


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
    if isinstance(value, str):
        return _SECRET_VALUE_RE.sub('[REDACTED]', value)
    return value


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


class AetherHubClient:
    """Thin stdlib HTTP client for AetherHub's loopback control-plane API."""

    def __init__(self, base_url: str = 'http://127.0.0.1:18090', *, timeout: float = 45.0, admin_token: str | None = None):
        self.base_url = validate_loopback_url(base_url)
        self.timeout = float(timeout)
        self._admin_token: str = (
            admin_token if admin_token is not None else os.environ.get('AETHERHUB_ADMIN_TOKEN', '')
        ).strip()
        self._csrf: str = ''
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _request_json(self, method: str, path: str, body: dict | None = None, *, retry_csrf: bool = True) -> dict:
        url = self.base_url + path
        headers = {'Accept': 'application/json'}
        if self._admin_token:
            headers['X-AetherHub-Admin-Token'] = self._admin_token
        data = None
        if method != 'GET':
            if not self._csrf:
                self._refresh_csrf()
            headers['Origin'] = self.base_url
            headers['X-Workbench-Token'] = self._csrf
            headers['Content-Type'] = 'application/json'
            data = json.dumps(body if body is not None else {}, ensure_ascii=False).encode('utf8')

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode('utf8', errors='replace')
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = ''
            try:
                err_body = exc.read().decode('utf8', errors='replace')
            except Exception:
                pass
            if exc.code == 403 and method != 'GET' and retry_csrf:
                self._csrf = ''
                return self._request_json(method, path, body, retry_csrf=False)
            detail = err_body
            try:
                parsed = json.loads(err_body)
                if isinstance(parsed, dict) and parsed.get('error'):
                    detail = str(parsed['error'])
            except ValueError:
                pass
            raise RuntimeError(f'AetherHub API HTTP {exc.code}: {detail[:300]}') from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f'无法连接本机 AetherHub（{self.base_url}）。请先启动 AetherHub 桌面端或后台服务。({exc.reason})'
            ) from exc

    def _refresh_csrf(self):
        st = self._request_json('GET', '/api/state')
        token = st.get('csrf')
        if not isinstance(token, str) or not token:
            raise RuntimeError('未能从 AetherHub /api/state 获取 CSRF 令牌。')
        self._csrf = token

    def get(self, path: str) -> dict:
        return self._request_json('GET', path)

    def post(self, path: str, body: dict | None = None) -> dict:
        return self._request_json('POST', path, body)


TOOL_DEFINITIONS = [
    {
        'name': 'aetherhub_status',
        'description': '查询本机 AetherHub 统一网关地址、在线文字/视觉模型列表、路由别名、防爆配置以及正在部署中的任务（绝不回显明文密钥）。',
        'inputSchema': {'type': 'object', 'properties': {}, 'additionalProperties': False},
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_compute_status',
        'description': '查询本机 GPU、Ollama、llama.cpp、自有 SSH 机器以及各云平台（魔搭、Radeon Cloud、Kaggle、Colab）的登录态、开机态与剩余配额。',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'refresh': {'type': 'boolean', 'description': '是否强制触发一次云平台状态刷新，默认 false'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_list_models',
        'description': '列出 AetherHub 模型库中的精选模型、用户收藏导入模型、本机 Ollama 模型以及图像/视频创作预设。',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string', 'description': '可选关键词过滤（模型名、家族或 ID）'},
                'include_visual': {'type': 'boolean', 'description': '是否包含图像/视频应用预设，默认 true'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_inspect_and_plan',
        'description': '传入目录模型 ID 或任意 Hugging Face / 魔搭仓库链接，解析量化版本并结合当前可用显卡返回最优部署方案与显存估算。',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'repo_or_model': {'type': 'string', 'description': '模型目录 ID（如 muse-glimmer-15-q4）或 HF/魔搭链接'},
                'context': {'type': 'integer', 'description': '可选目标上下文长度（如 32768 / 65536 / 131072）'},
                'mirror': {
                    'type': 'string',
                    'enum': ['auto', 'mirror', 'official'],
                    'description': '解析远程仓库时的镜像源策略，默认 auto',
                },
            },
            'required': ['repo_or_model'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': True},
    },
    {
        'name': 'aetherhub_job_status',
        'description': '查询指定部署/停机任务（job_id）的实时阶段进度与最近日志，或列出最近任务摘要。',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'job_id': {'type': 'string', 'description': '可选 32 位十六进制任务 ID'},
                'limit': {'type': 'integer', 'description': '未指定 job_id 时返回的任务条数（1-20），默认 5'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_deploy',
        'description': '提交一次模型部署任务（异步启动，返回 batch_id 与 job_id）。注意：付费 Colab Pro 节点默认受安全护栏拦截，必须先经用户明确确认并传 allow_paid=true。',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'model': {'type': 'string', 'description': '模型 ID（如 qwen4-heresy-q4、muse-glimmer-15-q4、ollama:qwen2.5:7b）'},
                'machine': {
                    'type': 'string',
                    'description': '目标算力节点 ID（如 local-gpu、radeon、modelscope-nvidia、modelscope-amd、kaggle、colab-t4、colab-a100）',
                },
                'context': {'type': 'integer', 'description': '可选上下文长度（1024-1048576），接 Agent 建议 >=65536'},
                'allow_paid': {'type': 'boolean', 'description': '部署到付费节点（如 colab-a100）时须用户确认后设为 true'},
                'colab_gpu_order': {
                    'type': 'array',
                    'items': {'type': 'string'},
                    'description': '可选：单次覆盖 Colab 卡型顺序（如 ["A100"] 或 ["T4"]）',
                },
                'colab_account': {'type': 'string', 'description': '可选：单次指定 Colab 账号槽位或文件名（如 account1 或 token.account1.json）'},
            },
            'required': ['model', 'machine'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': False, 'openWorldHint': True},
    },
    {
        'name': 'aetherhub_stop_service',
        'description': '停止指定运行中的模型服务（按 service_id），并按配置自动释放对应云卡停扣费。',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'service_id': {'type': 'string', 'description': 'aetherhub_status 返回的服务 id'},
            },
            'required': ['service_id'],
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': False, 'destructiveHint': True, 'openWorldHint': False},
    },
    {
        'name': 'aetherhub_test_tools',
        'description': '对在线文字模型执行一次 2 秒标准 Tool Calling 探针，验证是否适合接入 Claude Code / Codex / OpenClaw。',
        'inputSchema': {
            'type': 'object',
            'properties': {
                'service_id': {'type': 'string', 'description': '可选服务 ID；留空时自动测试首个在线文字模型'},
            },
            'additionalProperties': False,
        },
        'annotations': {'readOnlyHint': True, 'destructiveHint': False, 'openWorldHint': False},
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
        return {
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
            'cloud_platforms': comp.get('platforms') or {},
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

        allow_paid = bool(args.get('allow_paid')) or os.environ.get('AETHERHUB_MCP_ALLOW_PAID') == '1'
        if machine in PAID_MACHINES and not allow_paid:
            return {
                'submitted': False,
                'blocked_by_guardrail': True,
                'machine': machine,
                'reason': (
                    f'安全护栏已拦截：{machine} 属于按 CCU 计费的付费 GPU 池。'
                    '请先征得用户明确同意后再传 allow_paid=true 重试，或改用免费节点（如 radeon / modelscope-nvidia / colab-t4 / local-gpu）。'
                ),
            }

        row: dict = {'model': model, 'machine': machine}
        if isinstance(args.get('context'), int) and args['context'] >= 1024:
            row['context'] = args['context']
        if isinstance(args.get('colab_gpu_order'), list) and args['colab_gpu_order']:
            row['colab_gpu_order'] = [str(g).strip() for g in args['colab_gpu_order'] if str(g).strip()]
        if isinstance(args.get('colab_account'), str) and args['colab_account'].strip():
            row['colab_account'] = args['colab_account'].strip()

        manual_boot_hint = None
        if machine in MANUAL_BOOT_URLS:
            try:
                comp = self.client.get('/api/compute/status')
                snap = (comp.get('platforms') or {}).get(machine) or {}
                if snap.get('runtime') not in {'running', 'starting'}:
                    manual_boot_hint = {
                        'platform': machine,
                        'current_runtime': snap.get('runtime') or 'stopped',
                        'boot_url': MANUAL_BOOT_URLS[machine],
                        'note': '该平台需要用户在浏览器页面手动点击启动并完成人机验证；AetherHub 后台会自动接管后续部署。',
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
            'next_step': f'可用 aetherhub_job_status(job_id="{job_id}") 追踪实时进度。' if job_id else '可用 aetherhub_status 查询在线状态。',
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
        }
        fn = handlers.get(name)
        if fn is None:
            return {'error': f'Unknown tool: {name}'}, True
        try:
            payload = redact_secrets(fn(args))
            return payload, False
        except Exception as exc:
            return {'error': str(exc)}, True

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
                        'AetherHub local GPU/cloud compute orchestrator MCP. '
                        'Check aetherhub_status and aetherhub_compute_status before deploying; '
                        'never pass allow_paid=true without explicit user consent.'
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
        return {'jsonrpc': '2.0', 'id': req_id, 'error': {'code': -32601, 'message': f'Method not found: {method}'}}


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
    args = parser.parse_args(argv)
    client = AetherHubClient(args.url)
    server = AetherHubMcpServer(client)
    serve_stdio(server)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
