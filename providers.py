"""Core process/cache/probe helpers plus thin delegates to compute and image packages."""
import hashlib
from pathlib import Path
import re
import subprocess
import time

import requests

from compute import modelscope as _modelscope
from compute import radeon as _radeon
from gateway import Attention, Stopped, browser_cookies, session
from services.image import recovery as _image_recovery

ROOT = Path(__file__).resolve().parent


def load_image_core(config):
    return _modelscope.load_image_core(config)


def secret_store(config, provider):
    return _modelscope.secret_store(config, provider, load_image_core_fn=load_image_core, root=ROOT)


def import_login(config, provider):
    if provider == 'image':
        return _modelscope.import_modelscope_login(
            config,
            load_image_core_fn=load_image_core,
            browser_cookies_fn=browser_cookies,
        )
    return _radeon.import_radeon_login(
        config,
        secret_store_fn=secret_store,
        browser_cookies_fn=browser_cookies,
        session_fn=session,
    )


def radeon_notebook(config, emit):
    return _radeon.radeon_notebook(config, emit, secret_store_fn=secret_store, session_fn=session)


def ensure_cache(path, url, expected, emit, *, proxy=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() == expected:
                return path
        raise Attention('本机源码缓存校验不符，已保留原文件：' + path.name)
    emit('下载固定版本源码缓存：' + path.name)
    temp = path.with_suffix(path.suffix + '.part')
    with session() as client:
        with client.get(url, stream=True, timeout=(15, 90), **({'proxies': {'https': proxy}} if proxy else {})) as response:
            response.raise_for_status()
            with temp.open('wb') as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
    with temp.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
            raise Attention('源码下载的 SHA256 不符，保留下载文件供检查。')
    temp.replace(path)
    return path


_SECRET_LINE_RE = re.compile(
    r'(Bearer\s+[A-Za-z0-9._~+/=-]+|sk-[A-Za-z0-9._~+/=-]{8,}|'
    r'(?:token|api[_-]?key|password|secret|cookie)[=:]\s*[^\s,;]+|'
    r'https?://[^\s"\'<>]*(?:trycloudflare\.com|pinggy(?:-free)?\.link|lhr\.life)[^\s"\'<>]*)',
    re.IGNORECASE,
)


_NOISY_STDERR_PREFIXES = (
    'ERROR:jupyter_kernel_client:',
    'WARNING:jupyter_kernel_client:',
    "ERROR:websocket:'NoneType' object has no attribute 'sock'",
)

_STAGE_LABELS = {
    'checking': '检查云端 GPU 环境',
    'downloading_runtime': '下载推理引擎',
    'downloading_engine_source': '下载引擎源码',
    'compiling_cuda_engine': '编译 CUDA 引擎',
    'downloading_model': '下载模型权重',
    'downloading_mmproj': '下载视觉编码器',
    'verifying_model': '校验权重 SHA256',
    'loading_model': '加载模型进显存',
    'ready': '云端服务已启动',
}


def _parse_workbench_status_line(raw_line):
    """Convert raw WORKBENCH_STATUS={...} JSON line into structured StageUpdate or None."""
    if not raw_line.startswith('WORKBENCH_STATUS='):
        return None
    import json
    from deployment_progress import StageUpdate

    try:
        state = json.loads(raw_line[len('WORKBENCH_STATUS='):])
    except ValueError:
        return None
    if not isinstance(state, dict):
        return None
    stage = str(state.get('stage') or '').strip()
    if not stage:
        return StageUpdate('')
    label = _STAGE_LABELS.get(stage, stage)
    completed = state.get('completed')
    total = state.get('total')
    bps = state.get('bytes_per_second')
    src = str(state.get('source') or '').strip()
    note = str(state.get('fallback_note') or '').strip()
    if isinstance(completed, int) and isinstance(total, int) and total > 0:
        pct = round(min(100.0, completed * 100.0 / total), 1)
        spd = f' · {bps / (1024 * 1024):.1f} MB/s' if isinstance(bps, int) and bps > 0 else ''
        via = f' · {src}' if src else ''
        msg = f'{label}：{completed / 1024**3:.2f}/{total / 1024**3:.2f} GiB ({pct}%){spd}{via}'
        dl = {
            'kind': 'runtime' if 'runtime' in stage else 'model',
            'label': label + (f' · {src}' if src else ''),
            'completed_bytes': completed,
            'total_bytes': total,
        }
        if isinstance(bps, int) and bps > 0:
            dl['bytes_per_second'] = bps
        return StageUpdate(msg, dl)
    msg = f'{label}（{note}）' if note else label
    return StageUpdate(msg)


def _sanitize_command_line(line):
    text = str(line or '').strip()
    if not text:
        return ''
    text = _SECRET_LINE_RE.sub('[redacted]', text)
    return text[:240]


def command(arguments, emit, cancel, timeout=300, *, reset_on_progress=True):
    path = ROOT / 'logs' / ('command-' + str(time.time_ns()) + '.log')
    path.parent.mkdir(exist_ok=True)
    with path.open('w', encoding='utf8') as log:
        process = subprocess.Popen(
            [str(a) for a in arguments],
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    now_start = time.monotonic()
    inactivity_timeout = max(1.0, float(timeout))
    deadline = now_start + inactivity_timeout
    hard_deadline = now_start + (max(inactivity_timeout * 4.0, 14400.0) if inactivity_timeout >= 300.0 else inactivity_timeout * 4.0)
    read_offset = 0
    tail_lines = []
    last_emitted = None
    skip_noisy_tb = False

    def _flush_log():
        nonlocal read_offset, last_emitted, skip_noisy_tb, deadline
        try:
            with path.open('rb') as reader:
                reader.seek(read_offset)
                chunk = reader.read(65536)
                if not chunk:
                    return
                last_nl = chunk.rfind(b'\n')
                if last_nl == -1 and process.poll() is None:
                    return
                if last_nl != -1:
                    chunk = chunk[:last_nl + 1]
                read_offset += len(chunk)
        except OSError:
            return
        saw_progress = False
        for raw in chunk.decode('utf8', errors='replace').splitlines():
            stripped = raw.strip()
            if not stripped:
                continue
            if stripped.startswith(_NOISY_STDERR_PREFIXES):
                skip_noisy_tb = stripped.startswith('ERROR:jupyter_kernel_client:')
                continue
            if skip_noisy_tb:
                if (
                    stripped.startswith('Traceback (most recent call last):')
                    or stripped.startswith('File "')
                    or stripped.startswith('AttributeError:')
                    or 'jupyter_kernel_client' in stripped
                    or 'self._manager' in stripped
                    or 'self.stop()' in stripped
                    or set(stripped) <= {'~', '^', ' '}
                ):
                    if stripped.startswith('AttributeError:'):
                        skip_noisy_tb = False
                    continue
                skip_noisy_tb = False
            if stripped.startswith('WORKBENCH_STATUS='):
                update = _parse_workbench_status_line(stripped)
                if update is not None and update.message and update.message != last_emitted:
                    emit(update)
                    last_emitted = update.message
                    saw_progress = True
                continue
            if stripped == 'WORKBENCH_SETUP_SUBMITTED':
                saw_progress = True
                continue
            clean = _sanitize_command_line(stripped)
            if not clean:
                continue
            tail_lines.append(clean)
            if len(tail_lines) > 8:
                del tail_lines[:-8]
            if clean != last_emitted:
                emit(clean)
                last_emitted = clean
                saw_progress = True
        if reset_on_progress and saw_progress:
            deadline = min(hard_deadline, time.monotonic() + inactivity_timeout)

    while process.poll() is None:
        _flush_log()
        if cancel.wait(.3):
            process.terminate()
            raise Stopped('已取消本机等待；已运行的云端服务和下载任务保持原状。')
        if time.monotonic() >= deadline:
            process.terminate()
            raise Attention('本机步骤超时，请查看运行日志并重试。')
    _flush_log()
    if process.returncode:
        summary = next((ln for ln in reversed(tail_lines) if not ln.startswith('Traceback')), '')
        detail = f'（{summary}）' if summary else ''
        raise Attention('本机步骤执行失败：' + Path(str(arguments[-1])).name + detail + '；详见 logs。')
    emit('本机步骤完成：' + Path(str(arguments[-1])).name)


def poll(gateway, checks, emit, cancel, timeout=2400):
    now_start = time.monotonic()
    stall_timeout = max(0.1, float(timeout))
    deadline = now_start + stall_timeout
    hard_deadline = now_start + (max(stall_timeout * 4.0, 14400.0) if stall_timeout >= 300.0 else stall_timeout * 4.0)
    previous = None
    while time.monotonic() < deadline:
        if cancel.is_set():
            raise Stopped('已取消等待；云端任务仍可在下次连接时续接。')
        state = {name: gateway.read(path, {}) for name, path in checks.items()}
        summary = ' · '.join(
            name + ' ' + str(s.get('phase', s.get('stage', '准备中')))
            + (' ' + str(s['percent']) + '%' if 'percent' in s else '')
            for name, s in state.items()
        )
        if summary != previous:
            emit(summary)
            previous = summary
            deadline = min(hard_deadline, time.monotonic() + stall_timeout)
        if any(s.get('phase', s.get('stage')) == 'failed' for s in state.values()):
            details = '；'.join(
                name + '：' + str(s.get('error', '检查云端日志'))
                for name, s in state.items()
                if s.get('phase', s.get('stage')) == 'failed'
            )
            raise Attention('云端安装未完成。' + details + '。分块和日志已保留。')
        if all(s.get('phase', s.get('stage')) in {'complete', 'already_built', 'ready'} for s in state.values()):
            return state
        if cancel.wait(5):
            raise Stopped('已取消等待；云端任务保持原状。')
    raise Attention('部署等待超时，已保留进度；可重新连接继续检查。')


def recover_language(config, emit, cancel):
    return _radeon.recover_radeon_language(
        config,
        emit,
        cancel,
        radeon_notebook_fn=radeon_notebook,
        ensure_cache_fn=ensure_cache,
        command_fn=command,
        poll_fn=poll,
    )


def recover_image(config, emit, cancel):
    return _image_recovery.recover_image(
        config,
        emit,
        cancel,
        load_image_core_fn=load_image_core,
        ensure_cache_fn=ensure_cache,
        poll_fn=poll,
        root=ROOT,
    )


def _probe_language_service(svc):
    base_url = str(svc.get('base_url') or '').rstrip('/')
    if not base_url:
        return {'ready': False, 'label': '缺少连接地址'}
    headers = {'Authorization': 'Bearer ' + svc['api_key']} if svc.get('api_key') else {}
    try:
        with session() as client:
            with client.get(base_url + '/models', headers=headers, timeout=(2.0, 3.0), allow_redirects=False) as resp:
                if 200 <= resp.status_code < 300:
                    return {'ready': True, 'label': '在线', 'status_code': resp.status_code}
                if resp.status_code == 502:
                    return {'ready': False, 'label': '远端已失联 (HTTP 502)', 'status_code': 502}
                if resp.status_code == 530:
                    return {'ready': False, 'label': '隧道已断开 (HTTP 530)', 'status_code': 530}
                return {'ready': False, 'label': f'上游异常 (HTTP {resp.status_code})', 'status_code': resp.status_code}
    except requests.Timeout:
        return {'ready': False, 'label': '探测超时'}
    except requests.RequestException:
        return {'ready': False, 'label': '无法连接'}


def probe(config, *, skip_service_ids=None):
    """Lightweight reachability probe for ComfyUI, WebApp bridges, and ready language services."""
    from concurrent.futures import ThreadPoolExecutor

    skip_set = {str(s) for s in (skip_service_ids or ()) if s}
    results = {}
    url = 'http://127.0.0.1:18189/system_stats'
    try:
        with session() as client:
            with client.get(url, timeout=2.5) as response:
                good = response.status_code == 200 and bool(response.json().get('devices'))
                results['image'] = {'ready': good, 'label': '已就绪' if good else '未就绪', 'url': 'http://127.0.0.1:18189'}
    except (requests.RequestException, ValueError, KeyError, TypeError):
        results['image'] = {'ready': False, 'label': '未连接', 'url': 'http://127.0.0.1:18189'}

    dep_path = Path((config or {}).get('workbench_root', ROOT)) / 'private/deployments.json'
    if dep_path.is_file():
        try:
            import json
            from compute import radeon_apps

            data = json.loads(dep_path.read_text(encoding='utf8'))
            tasks = []
            for sid, svc in (data.get('services') or {}).items():
                if not isinstance(svc, dict) or svc.get('status') != 'ready':
                    continue
                if sid in skip_set:
                    continue
                kind = svc.get('kind')
                if kind == 'webapp':
                    bridge_base = svc.get('bridge_base') or svc.get('ui_url')
                    if bridge_base:
                        tasks.append((sid, lambda b=bridge_base, hp=svc.get('health_path', '/'): radeon_apps.probe_webapp(b, hp)))
                elif kind == 'language' and svc.get('base_url'):
                    tasks.append((sid, lambda s=svc: _probe_language_service(s)))
            if tasks:
                with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as pool:
                    futs = [(sid, pool.submit(fn)) for sid, fn in tasks]
                    for sid, fut in futs:
                        try:
                            results[sid] = fut.result(timeout=6)
                        except Exception:
                            results[sid] = {'ready': False, 'label': '探测异常'}
        except Exception:
            pass
    return results
