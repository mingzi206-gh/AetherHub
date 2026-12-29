"""Local GPU runtime adapter: auto-detect GPUs, Ollama, and managed llama-server."""
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import stat
import subprocess
import sys
import time
from urllib.parse import urlsplit

import psutil
import requests

from deployment_progress import StageUpdate
from gateway import Attention, Stopped, atomic_json, session
import model_artifacts

ROOT = Path(__file__).resolve().parent.parent
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
DEFAULT_OLLAMA_URL = 'http://127.0.0.1:11434'
_LLAMA_SERVER_WIN_RE = re.compile(r'^llama-server(?:-[a-z0-9]+)?\.exe$', re.IGNORECASE)
_LLAMA_SERVER_POSIX_RE = re.compile(r'^llama-server(?:-[a-z0-9]+)?$', re.IGNORECASE)


def _is_windows_platform() -> bool:
    return os.name == 'nt'


def _matches_llama_server_name(name: str) -> bool:
    if not name or '/' in name or '\\' in name:
        return False
    pattern = _LLAMA_SERVER_WIN_RE if _is_windows_platform() else _LLAMA_SERVER_POSIX_RE
    return bool(pattern.match(name))


def validate_llama_server_path(raw) -> str:
    """Validate llama_server_path against strict path, filename, regular-file, and executable checks."""
    text = str(raw or '').strip()
    if not text:
        return ''
    if any(ord(c) < 32 for c in text):
        raise Attention('llama_server_path 包含非法控制字符。')
    if text.startswith(('\\\\', '//')):
        raise Attention('llama_server_path 不允许指向远程共享或 UNC 路径。')
    segments = [seg for seg in re.split(r'[\\/]+', text) if seg]
    if '..' in segments:
        raise Attention('llama_server_path 不允许包含路径穿越片段（..）。')
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        raise Attention('llama_server_path 必须为本机绝对路径（留空则自动搜索 PATH 中的 llama-server）。')
    is_win = _is_windows_platform()
    if not _matches_llama_server_name(candidate.name):
        expected = 'llama-server.exe' if is_win else 'llama-server'
        raise Attention(f'llama_server_path 文件名不在允许白名单内（仅允许受控 {expected} 可执行文件）。')
    try:
        resolved = candidate.resolve(strict=True)
        st = resolved.stat()
    except OSError as exc:
        raise Attention('指定的 llama-server 可执行文件不存在或无法访问。') from exc
    if not stat.S_ISREG(st.st_mode):
        raise Attention('llama_server_path 必须指向常规可执行文件。')
    if not _matches_llama_server_name(resolved.name):
        expected = 'llama-server.exe' if is_win else 'llama-server'
        raise Attention(f'llama_server_path 解析后的真实文件名不在白名单内（仅允许受控 {expected}）。')
    if not is_win:
        if not os.access(resolved, os.X_OK) or (st.st_mode & 0o111) == 0:
            raise Attention('指定的 llama-server 文件缺少可执行权限（chmod +x）。')
    elif not os.access(resolved, os.R_OK):
        raise Attention('指定的 llama-server.exe 文件不可读。')
    return str(resolved)


def _clean_local_url(raw, default=''):
    text = str(raw or default).strip().rstrip('/')
    if not text:
        return ''
    parsed = urlsplit(text)
    if parsed.scheme not in {'http', 'https'} or parsed.hostname not in {'127.0.0.1', 'localhost'}:
        raise Attention('本机服务地址仅允许 http://127.0.0.1 或 http://localhost。')
    return text


def runtime_settings(config, *, strict_binary: bool = True):
    raw = (config or {}).get('local_runtime') or {}
    ollama_url = _clean_local_url(raw.get('ollama_url'), DEFAULT_OLLAMA_URL)
    llama_url = _clean_local_url(raw.get('llama_url'), '')
    raw_binary = str(raw.get('llama_server_path') or '').strip()
    if raw_binary:
        if strict_binary:
            llama_binary = validate_llama_server_path(raw_binary)
        else:
            try:
                llama_binary = validate_llama_server_path(raw_binary)
            except Attention:
                llama_binary = ''
    else:
        found = shutil.which('llama-server') or ''
        try:
            llama_binary = validate_llama_server_path(found) if found else ''
        except Attention:
            llama_binary = ''
    preferred = raw.get('engine') if raw.get('engine') in {'auto', 'ollama', 'llama.cpp'} else 'auto'
    return {
        'ollama_url': ollama_url,
        'llama_url': llama_url,
        'llama_server_path': llama_binary,
        'engine': preferred,
    }


def _darwin_sysctl_str(key):
    try:
        proc = subprocess.run(
            ['sysctl', '-n', key],
            capture_output=True, text=True, timeout=3,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return ''


def _darwin_sysctl_int(key):
    raw = _darwin_sysctl_str(key)
    try:
        val = int(raw)
        return val if val > 0 else 0
    except ValueError:
        return 0


def _default_apple_metal_budget_mib(unified_total_mib):
    if unified_total_mib <= 0:
        return 0
    ratio = 0.75 if unified_total_mib > 36864 else (2.0 / 3.0)
    return max(1, int(unified_total_mib * ratio))


def _resolve_apple_unified_budget_mib(unified_total_mib, recommended_mib=0, wired_limit_mib=0):
    if 0 < wired_limit_mib <= unified_total_mib:
        return int(wired_limit_mib)
    if 0 < recommended_mib <= unified_total_mib:
        return int(recommended_mib)
    return _default_apple_metal_budget_mib(unified_total_mib)


def _probe_macos_metal_devices():
    """Query macOS Metal.framework for GPU names, unified memory flags, and working-set budgets."""
    if sys.platform != 'darwin':
        return []
    try:
        metal = ctypes.cdll.LoadLibrary('/System/Library/Frameworks/Metal.framework/Metal')
        objc_path = ctypes.util.find_library('objc') or '/usr/lib/libobjc.A.dylib'
        objc = ctypes.cdll.LoadLibrary(objc_path)
        objc.sel_registerName.restype = ctypes.c_void_p
        objc.sel_registerName.argtypes = [ctypes.c_char_p]

        msg_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
        msg_u64 = ctypes.CFUNCTYPE(ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
        msg_bool = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
        msg_cstr = ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p)(('objc_msgSend', objc))
        msg_idx = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)(('objc_msgSend', objc))

        pool = None
        pool_push = getattr(objc, 'objc_autoreleasePoolPush', None)
        pool_pop = getattr(objc, 'objc_autoreleasePoolPop', None)
        if pool_push is not None and pool_pop is not None:
            pool_push.restype = ctypes.c_void_p
            pool_push.argtypes = []
            pool_pop.restype = None
            pool_pop.argtypes = [ctypes.c_void_p]
            pool = pool_push()

        sel_release = objc.sel_registerName(b'release')
        sel_name = objc.sel_registerName(b'name')
        sel_utf8 = objc.sel_registerName(b'UTF8String')
        sel_unified = objc.sel_registerName(b'hasUnifiedMemory')
        sel_rec = objc.sel_registerName(b'recommendedMaxWorkingSetSize')
        sel_alloc = objc.sel_registerName(b'currentAllocatedSize')
        sel_low_power = objc.sel_registerName(b'isLowPower')

        def _read_dev(dev):
            ns_name = msg_ptr(dev, sel_name)
            raw_name = msg_cstr(ns_name, sel_utf8) if ns_name else None
            name = raw_name.decode('utf8', errors='replace').strip() if raw_name else 'Apple Metal GPU'
            rec_bytes = int(msg_u64(dev, sel_rec) or 0)
            alloc_bytes = int(msg_u64(dev, sel_alloc) or 0)
            return {
                'name': name,
                'unified': bool(msg_bool(dev, sel_unified)),
                'recommended_mib': rec_bytes // (1024 * 1024),
                'allocated_mib': alloc_bytes // (1024 * 1024),
                'low_power': bool(msg_bool(dev, sel_low_power)),
            }

        devices = []
        try:
            arr = None
            if hasattr(metal, 'MTLCopyAllDevices'):
                metal.MTLCopyAllDevices.restype = ctypes.c_void_p
                metal.MTLCopyAllDevices.argtypes = []
                arr = metal.MTLCopyAllDevices()
            if arr:
                try:
                    count = int(msg_u64(arr, objc.sel_registerName(b'count')) or 0)
                    sel_at = objc.sel_registerName(b'objectAtIndex:')
                    for i in range(count):
                        dev = msg_idx(arr, sel_at, i)
                        if dev:
                            devices.append(_read_dev(dev))
                finally:
                    msg_void(arr, sel_release)
            elif hasattr(metal, 'MTLCreateSystemDefaultDevice'):
                metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
                metal.MTLCreateSystemDefaultDevice.argtypes = []
                dev = metal.MTLCreateSystemDefaultDevice()
                if dev:
                    try:
                        devices.append(_read_dev(dev))
                    finally:
                        msg_void(dev, sel_release)
        finally:
            if pool is not None:
                pool_pop(pool)
        return devices
    except Exception:
        return []


def _detect_macos_gpus():
    """Detect Apple Silicon unified memory GPUs and Intel Mac Metal GPUs on macOS."""
    vm = psutil.virtual_memory()
    sys_total_mib = int(vm.total // (1024 * 1024))
    sys_avail_mib = int(vm.available // (1024 * 1024))
    wired_limit_mib = _darwin_sysctl_int('iogpu.wired_limit_mb')

    metal_devs = _probe_macos_metal_devices()
    if metal_devs:
        has_primary = any(d.get('unified') or not d.get('low_power') for d in metal_devs)
        gpus = []
        for dev in metal_devs:
            if len(metal_devs) > 1 and has_primary and not dev.get('unified') and dev.get('low_power'):
                continue
            name = str(dev.get('name') or 'Apple Metal GPU').strip()
            idx = len(gpus)
            if dev.get('unified'):
                total_mib = sys_total_mib or int(dev.get('recommended_mib') or 0)
                budget_mib = _resolve_apple_unified_budget_mib(
                    total_mib,
                    int(dev.get('recommended_mib') or 0),
                    wired_limit_mib,
                )
                if budget_mib <= 0:
                    continue
                alloc_mib = max(0, int(dev.get('allocated_mib') or 0))
                free_mib = min(max(0, budget_mib - alloc_mib), sys_avail_mib)
                gpus.append({
                    'index': idx,
                    'uuid': f'apple-metal-{idx}',
                    'name': name,
                    'vendor': 'Apple',
                    'total_mib': budget_mib,
                    'free_mib': free_mib,
                    'unified_memory': True,
                    'unified_total_mib': total_mib,
                })
            else:
                rec_mib = int(dev.get('recommended_mib') or 0)
                if rec_mib <= 0:
                    continue
                alloc_mib = max(0, int(dev.get('allocated_mib') or 0))
                low = name.lower()
                vendor = 'AMD' if ('amd' in low or 'radeon' in low) else 'Intel' if 'intel' in low else 'Apple'
                gpus.append({
                    'index': idx,
                    'uuid': f'mac-metal-{idx}',
                    'name': name,
                    'vendor': vendor,
                    'total_mib': rec_mib,
                    'free_mib': max(0, rec_mib - alloc_mib),
                    'unified_memory': False,
                })
        if gpus:
            return gpus

    brand = _darwin_sysctl_str('machdep.cpu.brand_string')
    arch = platform.machine().lower()
    if 'apple' in brand.lower() or arch in {'arm64', 'aarch64'}:
        hw_bytes = _darwin_sysctl_int('hw.memsize')
        total_mib = int(hw_bytes // (1024 * 1024)) if hw_bytes > 0 else sys_total_mib
        if total_mib > 0:
            budget_mib = _resolve_apple_unified_budget_mib(total_mib, 0, wired_limit_mib)
            return [{
                'index': 0,
                'uuid': 'apple-metal-0',
                'name': brand or 'Apple Silicon GPU',
                'vendor': 'Apple',
                'total_mib': budget_mib,
                'free_mib': min(budget_mib, sys_avail_mib),
                'unified_memory': True,
                'unified_total_mib': total_mib,
            }]
    return []


def detect_gpus():
    """Detect local GPUs via nvidia-smi, Windows CIM, macOS Metal unified memory, or Linux DRM."""
    gpus = []
    nvidia_smi = shutil.which('nvidia-smi')
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, '--query-gpu=index,uuid,name,memory.total,memory.free', '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=6, creationflags=FLAGS,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(',')]
                    if len(parts) >= 5:
                        gpus.append({
                            'index': int(parts[0]),
                            'uuid': parts[1],
                            'name': parts[2],
                            'vendor': 'NVIDIA',
                            'total_mib': int(float(parts[3])),
                            'free_mib': int(float(parts[4])),
                        })
                if gpus:
                    return gpus
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    if os.name == 'nt':
        try:
            cmd = (
                "Get-CimInstance Win32_VideoController | "
                "Select-Object Name,AdapterRAM,AdapterCompatibility | ConvertTo-Json -Compress"
            )
            proc = subprocess.run(
                ['powershell', '-NoProfile', '-Command', cmd],
                capture_output=True, text=True, timeout=6, creationflags=FLAGS,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                rows = data if isinstance(data, list) else [data]
                _virtual_markers = ('virtual', 'mumu', 'basic display', 'parsec', 'spacedesk', 'iddsample', 'orayidd', 'citrix')
                for row in rows:
                    name = str(row.get('Name') or '').strip()
                    if not name:
                        continue
                    ram = row.get('AdapterRAM')
                    total_mib = int(ram // (1024 * 1024)) if isinstance(ram, (int, float)) and ram > 0 else 0
                    low = name.lower()
                    if total_mib == 0 and any(marker in low for marker in _virtual_markers):
                        continue
                    vendor = str(row.get('AdapterCompatibility') or '').strip()
                    if not vendor:
                        vendor = 'NVIDIA' if 'nvidia' in low else 'AMD' if ('amd' in low or 'radeon' in low) else 'Intel' if 'intel' in low else 'Local'
                    idx = len(gpus)
                    gpus.append({
                        'index': idx,
                        'uuid': f'local-gpu-{idx}',
                        'name': name,
                        'vendor': vendor,
                        'total_mib': total_mib,
                        'free_mib': None,
                    })
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    elif sys.platform == 'darwin':
        return _detect_macos_gpus()
    else:
        # Linux AMD ROCm / DRM fallback for workstations & cloud Linux hosts.
        for card_idx, vram_file in enumerate(sorted(Path('/sys/class/drm').glob('card*/device/mem_info_vram_total'))):
            try:
                total_bytes = int(vram_file.read_text(encoding='utf8').strip())
                if total_bytes <= 0:
                    continue
                used_file = vram_file.with_name('mem_info_vram_used')
                used_bytes = int(used_file.read_text(encoding='utf8').strip()) if used_file.is_file() else 0
                total_mib = total_bytes // (1024 * 1024)
                free_mib = max(0, (total_bytes - used_bytes) // (1024 * 1024)) if used_file.is_file() else None
                name = 'AMD ROCm GPU'
                product_file = vram_file.with_name('product_name')
                if product_file.is_file():
                    pname = product_file.read_text(encoding='utf8', errors='ignore').strip()
                    if pname:
                        name = pname
                gpus.append({
                    'index': card_idx,
                    'uuid': f'amd-drm-{card_idx}',
                    'name': name,
                    'vendor': 'AMD',
                    'total_mib': total_mib,
                    'free_mib': free_mib,
                })
            except (OSError, ValueError):
                continue
    return gpus


def _loopback_port_open(url):
    parsed = urlsplit(url)
    host = parsed.hostname or '127.0.0.1'
    port = parsed.port or (443 if parsed.scheme == 'https' else 80)
    try:
        with socket.socket() as sock:
            sock.settimeout(0.2)
            return sock.connect_ex((host, port)) == 0
    except OSError:
        return False


def probe_ollama(base_url):
    info = {
        'url': base_url,
        'installed': bool(shutil.which('ollama')),
        'running': False,
        'models': [],
        'loaded': [],
    }
    if not base_url or not _loopback_port_open(base_url):
        return info
    try:
        with session() as client:
            tags = client.get(base_url + '/api/tags', timeout=1.5)
            if tags.status_code == 200:
                info['running'] = True
                for item in tags.json().get('models', []):
                    name = item.get('name') or item.get('model')
                    if not name:
                        continue
                    details = item.get('details') or {}
                    size = item.get('size') or 0
                    info['models'].append({
                        'name': name,
                        'size_bytes': size,
                        'size_gib': round(size / (1024 ** 3), 2) if size else None,
                        'family': details.get('family') or '',
                        'parameter_size': details.get('parameter_size') or '',
                        'quantization': details.get('quantization_level') or '',
                    })
                try:
                    ps = client.get(base_url + '/api/ps', timeout=2.0)
                    if ps.status_code == 200:
                        info['loaded'] = [
                            {
                                'name': m.get('name') or m.get('model'),
                                'context_length': m.get('context_length'),
                                'size_vram': m.get('size_vram'),
                            }
                            for m in ps.json().get('models', [])
                        ]
                except (requests.RequestException, ValueError):
                    pass
    except (requests.RequestException, ValueError):
        pass
    return info


def probe_llama(settings):
    raw_binary = settings['llama_server_path']
    try:
        binary = validate_llama_server_path(raw_binary) if raw_binary else ''
    except Attention:
        binary = ''
    url = settings['llama_url']
    info = {
        'binary': binary,
        'url': url,
        'running': False,
        'models': [],
    }
    if url and _loopback_port_open(url):
        try:
            with session() as client:
                r = client.get(url.rstrip('/') + '/v1/models', timeout=1.5)
                if r.status_code == 200:
                    info['running'] = True
                    info['models'] = [m.get('id') for m in r.json().get('data', []) if m.get('id')]
        except (requests.RequestException, ValueError):
            pass
    return info


def inspect_local(config):
    """Return full local GPU & runtime snapshot (safe, read-only, fast)."""
    settings = runtime_settings(config, strict_binary=False)
    gpus = detect_gpus()
    ollama = probe_ollama(settings['ollama_url'])
    llama = probe_llama(settings)
    any_runtime = ollama['running'] or llama['running'] or bool(llama['binary'])
    max_vram_gib = max((round(g['total_mib'] / 1024, 1) for g in gpus if g.get('total_mib')), default=0)
    unified_memory = any(bool(g.get('unified_memory')) for g in gpus)
    system_ram_gib = round(psutil.virtual_memory().total / (1024 ** 3), 1)
    runtime_state = 'running' if (ollama['running'] or llama['running']) else ('ready' if llama['binary'] else 'not_running')
    return {
        'login': 'ready' if any_runtime or gpus else 'unconfigured',
        'runtime': runtime_state,
        'quota': None,
        'quota_state': 'unavailable',
        'gpus': gpus,
        'vram_gib': max_vram_gib,
        'unified_memory': unified_memory,
        'system_ram_gib': system_ram_gib,
        'ollama': ollama,
        'llama': llama,
        'settings': settings,
    }


def _free_local_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _local_runtime_dir(config):
    return Path((config or {}).get('workbench_root', ROOT)) / 'private/local-runtimes'


def _local_models_dir(config):
    return Path((config or {}).get('workbench_root', ROOT)) / 'private/local-models'


def _download_local_gguf(config, artifact, emit, cancel):
    import runtime_versions

    local_path = artifact.get('local_path')
    if local_path:
        path = Path(local_path)
        if not path.is_file():
            raise Attention(f'本机 GGUF 文件不存在：{local_path}')
        emit(f'使用本机 GGUF 文件：{path.name}')
        return path

    dest_dir = _local_models_dir(config)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tokens = runtime_versions.load_hub_tokens(config)
    enriched = dict(artifact)
    if tokens.get('hf_token'):
        enriched['_hf_token'] = tokens['hf_token']
    if tokens.get('modelscope_token'):
        enriched['_modelscope_token'] = tokens['modelscope_token']

    def report(stage, **kw):
        if cancel is not None and cancel.is_set():
            raise Stopped('已取消本机权重下载。')
        if stage == 'downloading_model':
            emit(StageUpdate(
                '正在下载本机模型权重',
                {
                    'kind': 'model',
                    'label': artifact['filename'],
                    'completed_bytes': kw.get('completed'),
                    'total_bytes': kw.get('total'),
                },
            ))
        elif stage == 'verifying_model':
            emit('正在校验本机模型权重 SHA256')
        elif stage in {'reusing_model', 'reused_cached_model'}:
            emit('复用已校验的本机 GGUF 权重')

    with session() as client:
        # Honor Windows / env proxy for Hugging Face downloads cleanly
        client.trust_env = True
        return model_artifacts.ensure_artifact_bundle(client, enriched, dest_dir, report)


def _pull_ollama_model(base_url, tag, emit, cancel):
    emit(f'正在通过本机 Ollama 拉取 {tag}')
    with session() as client:
        with client.post(base_url + '/api/pull', json={'name': tag, 'stream': True}, stream=True, timeout=(15, 300)) as r:
            r.raise_for_status()
            for raw in r.iter_lines(decode_unicode=True):
                if cancel is not None and cancel.is_set():
                    raise Stopped('已取消本机 Ollama 拉取。')
                if not raw or not raw.strip():
                    continue
                ev = json.loads(raw)
                if ev.get('error'):
                    raise Attention('本机 Ollama 拉取失败：' + str(ev['error']))
                if isinstance(ev.get('completed'), int) and isinstance(ev.get('total'), int) and ev['total'] > 0:
                    emit(StageUpdate(
                        f'正在拉取 {tag}',
                        {
                            'kind': 'layer',
                            'label': str(ev.get('status') or tag),
                            'completed_bytes': ev['completed'],
                            'total_bytes': ev['total'],
                        },
                    ))
                elif ev.get('status'):
                    emit(f'Ollama：{ev["status"]}')


def _artifact_shard_count(artifact, info=None) -> int:
    shards = (artifact or {}).get('shards') if isinstance(artifact, dict) else None
    if isinstance(shards, list) and len(shards) > 1:
        return len(shards)
    if isinstance(info, dict):
        try:
            sc = int(info.get('shard_count') or 1)
            if sc > 1:
                return sc
        except (TypeError, ValueError):
            pass
    return 1


def _artifact_total_bytes(artifact) -> int:
    if not isinstance(artifact, dict):
        return 0
    shards = artifact.get('shards')
    if isinstance(shards, list) and shards:
        total = sum(int(s.get('bytes') or 0) for s in shards if isinstance(s, dict))
    else:
        total = int(artifact.get('bytes') or 0)
    mmproj = artifact.get('mmproj')
    if isinstance(mmproj, dict):
        total += int(mmproj.get('bytes') or 0)
    return total


def _probe_llama_help(binary) -> str:
    try:
        proc = subprocess.run(
            [str(binary), '--help'],
            capture_output=True, text=True, timeout=10, creationflags=FLAGS,
        )
        return (proc.stdout or '') + '\n' + (proc.stderr or '')
    except (OSError, subprocess.SubprocessError):
        return ''


def _spawn_llama_server(
    config, identity, binary, gguf_path, alias, context, emit, cancel,
    *, mmproj_path=None, task='chat', artifact_bytes=0,
):
    safe_binary = validate_llama_server_path(binary)
    if not safe_binary:
        raise Attention('未提供合法的本机 llama-server 可执行文件路径。')
    binary = safe_binary
    runtime_dir = _local_runtime_dir(config)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    record_path = runtime_dir / (identity + '.json')
    # Reuse existing running managed llama-server if identical
    if record_path.is_file():
        try:
            old = json.loads(record_path.read_text(encoding='utf8'))
            proc = psutil.Process(int(old['pid']))
            if proc.is_running() and Path(old['binary']).resolve() == Path(binary).resolve():
                with session() as client:
                    if client.get(f"http://127.0.0.1:{old['port']}/health", timeout=2).status_code == 200:
                        emit('复用已运行的本机 llama-server 实例')
                        return {
                            'base_url': f"http://127.0.0.1:{old['port']}/v1",
                            'model': alias,
                            'api_key': '',
                            'engine': 'llama.cpp',
                            'local_mode': 'llama-server',
                            'runtime_record': str(record_path),
                        }
        except (OSError, ValueError, KeyError, psutil.Error, requests.RequestException):
            pass

    port = _free_local_port()
    log_path = runtime_dir / (identity + '.log')
    task_mode = str(task or 'chat').strip().lower()
    help_text = _probe_llama_help(binary).strip()
    supports_fit = ('--fit' in help_text) if help_text else True
    supports_fit_ctx = '--fit-ctx' in help_text if help_text else False

    args = [
        str(binary),
        '-m', str(gguf_path),
        '--host', '127.0.0.1',
        '--port', str(port),
        '-c', str(context),
        '--alias', alias,
        '-fa', 'on',
        '-ctk', 'q8_0',
        '-ctv', 'q8_0',
        '-ngl', '999',
    ]
    if supports_fit:
        args.extend(['--fit', 'on'])
        if supports_fit_ctx:
            args.extend(['--fit-ctx', str(context)])
    elif artifact_bytes > 0 and '-ot' in help_text:
        gpus = detect_gpus()
        max_vram_mib = max((g.get('total_mib') or 0 for g in gpus), default=0)
        if max_vram_mib > 0 and artifact_bytes > int(max_vram_mib * 1024 * 1024 * 0.82):
            args.extend(['-ot', '.ffn_.*_exps.=CPU,.per_layer.*=CPU'])

    if task_mode == 'embedding':
        args.append('--embedding')
    elif task_mode == 'rerank':
        args.extend(['--reranking', '--pooling', 'rank'])
    else:
        args.append('--jinja')
        if mmproj_path is not None:
            args.extend(['--mmproj', str(mmproj_path), '--image-max-tokens', '4096'])

    plans = model_artifacts.build_oom_fallback_plans(args, context, supports_fit=supports_fit)
    for plan_idx, (plan_args, plan_ctx, plan_note) in enumerate(plans):
        if plan_note:
            emit(plan_note)
        else:
            emit(f'正在启动本机 llama-server（端口 {port}，上下文 {plan_ctx}）')
        log_offset = log_path.stat().st_size if log_path.exists() else 0
        with log_path.open('ab' if plan_idx > 0 else 'wb') as log:
            child = subprocess.Popen(
                plan_args,
                stdout=log, stderr=log, stdin=subprocess.DEVNULL,
                creationflags=FLAGS,
            )
        atomic_json(record_path, {
            'identity': identity,
            'pid': child.pid,
            'port': port,
            'binary': str(Path(binary).resolve()),
            'model_path': str(Path(gguf_path).resolve()),
            'alias': alias,
            'context': plan_ctx,
        })
        stall_timeout = 180.0
        now_start = time.monotonic()
        deadline = now_start + stall_timeout
        hard_deadline = now_start + 900.0
        last_log_size = log_path.stat().st_size if log_path.exists() else 0
        exited_oom = False
        with session() as client:
            while time.monotonic() < deadline:
                if cancel is not None and cancel.is_set():
                    stop_local_service(config, identity, {'local_mode': 'llama-server', 'runtime_record': str(record_path)}, emit, cancel)
                    raise Stopped('已取消本机 llama-server 启动。')
                if child.poll() is not None:
                    tail = ''
                    try:
                        with log_path.open('rb') as lf:
                            lf.seek(log_offset)
                            tail = lf.read(65536).decode('utf8', errors='replace')
                    except OSError:
                        pass
                    if model_artifacts.is_oom_log(tail) and plan_idx + 1 < len(plans):
                        exited_oom = True
                        break
                    raise Attention(f'本机 llama-server 启动退出（退出码 {child.returncode}），请查看 {log_path.name}。')
                try:
                    cur_log_size = log_path.stat().st_size if log_path.exists() else last_log_size
                    if cur_log_size > last_log_size:
                        last_log_size = cur_log_size
                        deadline = min(hard_deadline, time.monotonic() + stall_timeout)
                except OSError:
                    pass
                try:
                    r = client.get(f'http://127.0.0.1:{port}/health', timeout=2)
                    if r.status_code == 200 and r.json().get('status') == 'ok':
                        result = {
                            'base_url': f'http://127.0.0.1:{port}/v1',
                            'model': alias,
                            'api_key': '',
                            'engine': 'llama.cpp',
                            'local_mode': 'llama-server',
                            'runtime_record': str(record_path),
                            'actual_context': plan_ctx,
                        }
                        if plan_note:
                            result['fallback_note'] = plan_note
                        return result
                except (requests.RequestException, ValueError):
                    pass
                time.sleep(0.6)
        if not exited_oom:
            stop_local_service(config, identity, {'local_mode': 'llama-server', 'runtime_record': str(record_path)}, emit, cancel)
            raise Attention('等待本机 llama-server 就绪超时。')
    raise Attention(f'本机 llama-server 显存不足，经 OOM 自动降级后仍无法启动，请查看 {log_path.name}。')


def deploy_local(config, identity, row, emit, cancel, *, catalog_module=None):
    """Deploy a text model onto local Ollama or local llama-server."""
    if row.get('kind') != 'language':
        raise Attention('本机 GPU 暂仅支持文字模型部署（Ollama / llama.cpp）。')
    settings = runtime_settings(config)
    ollama = probe_ollama(settings['ollama_url'])
    llama = probe_llama(settings)
    model_id = row['model']
    context = int(row.get('context') or 8192)

    # Case 1: Native local Ollama model tag ("ollama:<tag>")
    if model_id.startswith('ollama:'):
        tag = model_id.removeprefix('ollama:')
        if not ollama['running']:
            raise Attention('未检测到运行中的本机 Ollama（' + settings['ollama_url'] + '）。请先启动 Ollama。')
        installed = {m['name'] for m in ollama['models']}
        if tag not in installed and (tag + ':latest') not in installed:
            _pull_ollama_model(settings['ollama_url'], tag, emit, cancel)
        emit(f'正在预热本机 Ollama 模型 {tag}')
        with session() as client:
            r = client.post(
                settings['ollama_url'] + '/api/generate',
                json={'model': tag, 'prompt': '', 'options': {'num_ctx': context}, 'keep_alive': '30m'},
                timeout=120,
            )
            r.raise_for_status()
        return {
            'base_url': settings['ollama_url'] + '/v1',
            'model': tag,
            'api_key': '',
            'engine': 'ollama',
            'local_mode': 'ollama',
        }

    # Case 2: Catalog / HF GGUF model deployed locally
    if catalog_module is None:
        import model_catalog as catalog_module
    models, _, manifests, _ = catalog_module._runtime_catalog(config)
    info = next((m for m in models if m['id'] == model_id), None)
    if not info:
        raise Attention('未找到该模型条目。')
    all_manifests = manifests or catalog_module.validate_catalog()
    artifact = all_manifests.get(model_id)

    preferred = settings['engine']
    task_mode = str(info.get('task') or (artifact or {}).get('task') or 'chat').strip().lower()
    has_mmproj = isinstance((artifact or {}).get('mmproj'), dict) and bool(artifact['mmproj'].get('filename') or artifact['mmproj'].get('local_path'))
    shard_count = _artifact_shard_count(artifact, info)
    is_sharded = shard_count > 1
    total_art_bytes = _artifact_total_bytes(artifact)

    needs_hybrid_llama = False
    if preferred == 'auto' and llama['binary'] and total_art_bytes > 0 and ollama['running']:
        gpus = detect_gpus()
        max_vram_mib = max((g.get('total_mib') or 0 for g in gpus), default=0)
        if max_vram_mib > 0 and total_art_bytes > int(max_vram_mib * 1024 * 1024 * 0.88):
            needs_hybrid_llama = True

    if is_sharded:
        # Multi-shard GGUF must NEVER be imported as shard 1/N into Ollama (would corrupt model).
        use_ollama = False
        use_llama = bool(llama['binary'])
        if use_llama:
            emit(f'检测到多分片 GGUF（共 {shard_count} 个分片），自动切换本机 llama-server 加载。')
    else:
        needs_llama = bool((has_mmproj or task_mode == 'rerank' or needs_hybrid_llama) and llama['binary'])
        use_ollama = (preferred == 'ollama') or (preferred == 'auto' and ollama['running'] and not needs_llama)
        use_llama = (preferred == 'llama.cpp') or (preferred == 'auto' and bool(llama['binary']) and (not ollama['running'] or needs_llama))

    if use_ollama:
        if not ollama['running']:
            raise Attention('未检测到运行中的本机 Ollama（' + settings['ollama_url'] + '）。请先启动 Ollama 或配置 llama-server。')
        if artifact:
            emit('正在准备本机 GGUF 权重并导入 Ollama')
            gguf_path = _download_local_gguf(config, artifact, emit, cancel)
            # Keep loopback Ollama blob upload strictly direct (never force trust_env=True on loopback).
            with session() as client:
                model_artifacts.import_local_gguf_to_ollama(
                    client,
                    settings['ollama_url'],
                    info['alias'],
                    gguf_path,
                    artifact['sha256'],
                    lambda stage, **kw: emit(StageUpdate('本机 Ollama：' + str(stage))),
                )
            target_model = info['alias']
        else:
            # Ollama registry alias (e.g. qwen27-q4)
            target_model = info['alias']
            installed = {m['name'] for m in ollama['models']}
            if target_model not in installed:
                _pull_ollama_model(settings['ollama_url'], target_model, emit, cancel)
        emit(f'正在本机 Ollama 加载 {target_model}（上下文 {context}）')
        with session() as client:
            r = client.post(
                settings['ollama_url'] + '/api/generate',
                json={'model': target_model, 'prompt': '', 'options': {'num_ctx': context}, 'keep_alive': '30m'},
                timeout=180,
            )
            r.raise_for_status()
        return {
            'base_url': settings['ollama_url'] + '/v1',
            'model': target_model,
            'api_key': '',
            'engine': 'ollama',
            'local_mode': 'ollama',
        }

    if use_llama:
        if not llama['binary']:
            raise Attention('未找到本机 llama-server 可执行文件，请在算力设置中指定路径，或先启动本机 Ollama。')
        if not artifact:
            raise Attention('该模型没有固定 GGUF 清单，无法由 llama-server 直接启动；请改选 GGUF 模型或使用 Ollama。')
        gguf_path = _download_local_gguf(config, artifact, emit, cancel)
        mmproj_path = None
        if has_mmproj:
            mmproj_art = dict(artifact['mmproj'])
            mmproj_art.setdefault('repository', artifact.get('repository', ''))
            mmproj_art.setdefault('revision', artifact.get('revision', ''))
            if artifact.get('source_platform') and 'source_platform' not in mmproj_art:
                mmproj_art['source_platform'] = artifact['source_platform']
            emit('正在准备本机视觉编码器 mmproj')
            mmproj_path = _download_local_gguf(config, mmproj_art, emit, cancel)
        return _spawn_llama_server(
            config, identity, llama['binary'], gguf_path, info['alias'], context, emit, cancel,
            mmproj_path=mmproj_path, task=task_mode, artifact_bytes=total_art_bytes,
        )

    if llama['running']:
        if info['alias'] in llama['models']:
            return {
                'base_url': settings['llama_url'].rstrip('/') + '/v1',
                'model': info['alias'],
                'api_key': '',
                'engine': 'llama.cpp',
                'local_mode': 'external-llama',
            }
        raise Attention('当前运行的本机服务未加载所选模型。')

    if is_sharded:
        raise Attention(
            f'该模型为多分片 GGUF（共 {shard_count} 个分片），本机 Ollama 无法单文件导入多分片权重；'
            '请在算力节点页配置本机 llama-server 路径后部署。'
        )

    raise Attention('未检测到运行中的本机 Ollama 或可用的 llama-server。请先安装/启动 Ollama，或在算力节点页配置 llama-server 路径。')


def stop_local_service(config, identity, service, emit, cancel):
    mode = service.get('local_mode')
    if mode == 'llama-server':
        record_path = Path(service.get('runtime_record') or (_local_runtime_dir(config) / (identity + '.json')))
        if not record_path.is_file():
            return {'state': 'already_stopped'}
        try:
            rec = json.loads(record_path.read_text(encoding='utf8'))
            pid = int(rec['pid'])
            proc = psutil.Process(pid)
        except (OSError, ValueError, KeyError, psutil.NoSuchProcess):
            return {'state': 'already_stopped'}
        expected = str(Path(rec['binary']).resolve()).casefold()
        cmdline = [str(Path(a).resolve()).casefold() for a in proc.cmdline()[:1] if a]
        if expected not in cmdline:
            raise Attention('记录的本机 llama-server PID 已被其他进程占用，未强制停止。')
        proc.terminate()
        try:
            proc.wait(10)
        except psutil.TimeoutExpired:
            raise Attention('本机 llama-server 未及时退出，请检查进程状态。') from None
        emit('已停止本机 llama-server 实例。')
        return {'state': 'stopped', 'pid': pid}

    if mode == 'ollama':
        settings = runtime_settings(config)
        try:
            with session() as client:
                client.post(
                    settings['ollama_url'] + '/api/generate',
                    json={'model': service.get('model'), 'prompt': '', 'keep_alive': 0},
                    timeout=10,
                )
        except requests.RequestException:
            pass
        emit('已请求本机 Ollama 释放该模型显存。')
        return {'state': 'stopped'}

    return {'state': 'stopped'}
