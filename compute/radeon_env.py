"""Radeon Cloud container environment probing, storage planning, and resilient download helpers."""
import io
import json
from pathlib import Path
import re
import tarfile
import urllib.request
from urllib.parse import quote, urlsplit

import requests

from gateway import Attention, session

ROOT = Path(__file__).resolve().parent.parent

# cgroup v1 uses values near 2**63 when unlimited; treat anything >= 1 EiB as unlimited.
_UNLIMITED_BYTES = 1 << 60
_GIB = 1024 ** 3


def parse_cgroup_memory_limit_bytes(v2_text=None, v1_text=None, host_total_bytes=None):
    """Return effective RAM ceiling in bytes, preferring cgroup v2/v1 limits over host MemTotal."""
    candidates = []
    for raw in (v2_text, v1_text):
        if raw is None:
            continue
        text = str(raw).strip().lower()
        if not text or text == 'max':
            continue
        try:
            val = int(text)
        except ValueError:
            continue
        if 0 < val < _UNLIMITED_BYTES:
            candidates.append(val)
    if host_total_bytes and int(host_total_bytes) > 0:
        candidates.append(int(host_total_bytes))
    return min(candidates) if candidates else None


def assess_environment(raw_probe):
    """Normalize raw Radeon remote probe into actionable memory/storage/ROCm decisions."""
    host_bytes = raw_probe.get('host_ram_bytes')
    effective_bytes = parse_cgroup_memory_limit_bytes(
        raw_probe.get('cgroup_v2_max'),
        raw_probe.get('cgroup_v1_limit'),
        host_bytes,
    )
    host_gib = round(host_bytes / _GIB, 2) if host_bytes else None
    effective_gib = round(effective_bytes / _GIB, 2) if effective_bytes else host_gib
    cgroup_limited = bool(
        host_bytes and effective_bytes and effective_bytes < int(host_bytes * 0.95)
    )
    gpu_arch = str(raw_probe.get('gpu_arch') or '').strip()
    is_gfx1100 = 'gfx1100' in gpu_arch.lower()
    vram_gib = round(float(raw_probe.get('vram_bytes') or 0) / _GIB, 2) if raw_probe.get('vram_bytes') else None

    ws_free_gib = round(float(raw_probe.get('workspace_free_bytes') or 0) / _GIB, 2)
    vt_free_gib = round(float(raw_probe.get('vartmp_free_bytes') or 0) / _GIB, 2)
    weight_root = '/var/tmp/aetherhub-models' if (vt_free_gib >= 25.0 and vt_free_gib >= ws_free_gib) else '/workspace/aetherhub-models'
    raw_cached = raw_probe.get('cached_model_dirs') or {}
    cached_model_dirs = {
        str(k): round(float(v) / _GIB, 2)
        for k, v in raw_cached.items()
        if isinstance(v, (int, float)) and v >= 0
    }

    return {
        'gpu_arch': gpu_arch or 'unknown',
        'is_gfx1100': is_gfx1100,
        'vram_gib': vram_gib,
        'host_ram_gib': host_gib,
        'effective_ram_gib': effective_gib,
        'cgroup_limited': cgroup_limited,
        'stream_loading_recommended': bool(effective_gib is not None and effective_gib <= 64.0),
        'recommended_quant': 'int8_convrot' if is_gfx1100 else 'bf16',
        'fp8_scaled_mm_supported': not is_gfx1100,
        'workspace_free_gib': ws_free_gib,
        'vartmp_free_gib': vt_free_gib,
        'weight_dir_root': weight_root,
        'cached_model_dirs': cached_model_dirs,
    }


def check_storage_headroom(env, required_gib, *, app_slug=None, weight_dir=None, safety_margin_gib=5.0):
    """Fail fast before large downloads if target mount lacks free space, accounting for cached weights."""
    req = max(0.0, float(required_gib or 0.0))
    if req <= 0.0:
        return {'ok': True, 'free_gib': float(env.get('vartmp_free_gib') or 0), 'remaining_required_gib': 0.0, 'cached_gib': 0.0}
    target_dir = str(weight_dir or env.get('weight_dir_root') or '/var/tmp/aetherhub-models')
    use_vartmp = target_dir.startswith('/var/tmp')
    free_gib = float(env.get('vartmp_free_gib') or 0.0) if use_vartmp else float(env.get('workspace_free_gib') or 0.0)
    cached_map = env.get('cached_model_dirs') or {}
    safe_slug = re.sub(r'[^a-z0-9._-]+', '-', str(app_slug or '').lower()).strip('-')
    cached_gib = float(cached_map.get(safe_slug, 0.0)) if safe_slug else 0.0
    remaining = max(0.0, req - cached_gib)
    needed = remaining + (float(safety_margin_gib) if remaining > 0 else 0.0)
    if free_gib < needed:
        mount = '/var/tmp' if use_vartmp else '/workspace'
        top_cached = sorted(
            ((k, v) for k, v in cached_map.items() if k != safe_slug and v >= 1.0),
            key=lambda item: item[1],
            reverse=True,
        )[:4]
        reclaim_hint = ''
        if top_cached:
            reclaim_hint = '；可清理的已有缓存：' + '、'.join(f'{name} ({size:.1f} GiB)' for name, size in top_cached)
        raise Attention(
            f'Radeon {mount} 可用空间不足：当前剩余 {free_gib:.1f} GiB，本次还需约 {needed:.1f} GiB'
            f'（总需求 {req:.1f} GiB，已缓存 {cached_gib:.1f} GiB）{reclaim_hint}。'
        )
    return {
        'ok': True,
        'free_gib': round(free_gib, 2),
        'remaining_required_gib': round(remaining, 2),
        'cached_gib': round(cached_gib, 2),
    }


def choose_weight_storage_dir(env, app_slug, min_free_gib=25.0, *, prefer_persistent=False):
    """Select the remote directory for large model weights based on measured free space."""
    safe_slug = re.sub(r'[^a-z0-9._-]+', '-', str(app_slug or 'app').lower()).strip('-') or 'app'
    vt_free = float(env.get('vartmp_free_gib') or 0)
    ws_free = float(env.get('workspace_free_gib') or 0)
    if prefer_persistent and ws_free >= min_free_gib:
        return f'/workspace/aetherhub-models/{safe_slug}'
    if vt_free >= min_free_gib and vt_free >= ws_free:
        return f'/var/tmp/aetherhub-models/{safe_slug}'
    if ws_free >= min_free_gib:
        return f'/workspace/aetherhub-models/{safe_slug}'
    return f"{env.get('weight_dir_root', '/var/tmp/aetherhub-models')}/{safe_slug}"


REMOTE_ENV_PROBE_SNIPPET = r"""
import os, pathlib, re, subprocess
result = {}
try:
    p = subprocess.run(['/opt/rocm/bin/rocminfo'], capture_output=True, text=True, timeout=12)
    m = re.search(r'Name:\s*(gfx\w+)', p.stdout)
    result['gpu_arch'] = m.group(1) if m else ('gfx1100' if 'gfx1100' in p.stdout else '')
except Exception:
    result['gpu_arch'] = ''
try:
    import torch
    if torch.cuda.is_available():
        result['vram_bytes'] = int(torch.cuda.get_device_properties(0).total_memory)
except Exception:
    pass
try:
    meminfo = pathlib.Path('/proc/meminfo').read_text()
    m = re.search(r'^MemTotal:\s+(\d+)\s+kB', meminfo, re.M)
    if m:
        result['host_ram_bytes'] = int(m.group(1)) * 1024
except Exception:
    pass
for key, path in (
    ('cgroup_v2_max', '/sys/fs/cgroup/memory.max'),
    ('cgroup_v1_limit', '/sys/fs/cgroup/memory/memory.limit_in_bytes'),
):
    p = pathlib.Path(path)
    if p.exists():
        try:
            result[key] = p.read_text().strip()
        except Exception:
            pass
for key, target in (('workspace_free_bytes', '/workspace'), ('vartmp_free_bytes', '/var/tmp')):
    try:
        st = os.statvfs(target)
        result[key] = int(st.f_bavail * st.f_frsize)
    except Exception:
        result[key] = 0
cached_dirs = {}
models_root = pathlib.Path('/var/tmp/aetherhub-models')
if models_root.is_dir():
    for child in models_root.iterdir():
        if not child.is_dir():
            continue
        total_b = 0
        for root_p, _, files in os.walk(child):
            for fname in files:
                try:
                    total_b += os.path.getsize(os.path.join(root_p, fname))
                except OSError:
                    pass
        cached_dirs[child.name] = total_b
result['cached_model_dirs'] = cached_dirs
"""


def probe_remote_environment(gateway):
    """Run live container probe on Radeon Notebook and return normalized environment report."""
    raw = gateway.run(REMOTE_ENV_PROBE_SNIPPET, timeout=25)
    return assess_environment(raw if isinstance(raw, dict) else {})


def build_download_sources(repo_id, filename, *, modelscope_repo=None, mirror='auto'):
    """Build ordered failover URLs across ModelScope, hf-mirror, and official Hugging Face."""
    encoded_file = quote(str(filename).lstrip('/'), safe='/')
    ms = (
        'modelscope',
        f'https://www.modelscope.cn/models/{modelscope_repo}/resolve/master/{encoded_file}',
    ) if modelscope_repo else None
    hf_mirror = ('hf-mirror', f'https://hf-mirror.com/{repo_id}/resolve/main/{encoded_file}')
    hf_official = ('huggingface', f'https://huggingface.co/{repo_id}/resolve/main/{encoded_file}')

    if mirror == 'official':
        sources = [hf_official, hf_mirror]
        if ms:
            sources.append(ms)
        return sources
    if mirror == 'modelscope' and ms:
        return [ms, hf_mirror, hf_official]
    sources = []
    if ms:
        sources.append(ms)
    sources.extend([hf_mirror, hf_official])
    return sources


def _select_system_proxy(url):
    if requests.utils.should_bypass_proxies(url, no_proxy=None):
        return None
    proxy = requests.utils.select_proxy(url, urllib.request.getproxies_environment())
    if proxy:
        return proxy
    registry_bypass = getattr(urllib.request, 'proxy_bypass_registry', None)
    if registry_bypass and registry_bypass(urlsplit(url).hostname):
        return None
    system_proxies = getattr(urllib.request, 'getproxies_registry', urllib.request.getproxies)
    return requests.utils.select_proxy(url, system_proxies())


def _download_space_archive_locally(space_id, http_client=None, max_file_bytes=25 * 1024 * 1024):
    """Fetch a Hugging Face Space's source files locally and pack into an in-memory tar.gz."""
    use_proxy = http_client is None
    client = http_client if http_client is not None else session()
    own_client = http_client is None
    try:
        meta = None
        base_used = None
        for base in ('https://huggingface.co', 'https://hf-mirror.com'):
            url = f'{base}/api/spaces/{space_id}'
            kwargs = {'timeout': (8, 20), 'headers': {'Accept': 'application/json'}}
            if use_proxy:
                proxy = _select_system_proxy(url)
                if proxy:
                    kwargs['proxies'] = {'https': proxy}
            try:
                resp = client.get(url, **kwargs)
                if resp.status_code == 200:
                    meta = resp.json()
                    base_used = base
                    break
            except (requests.RequestException, ValueError):
                continue
        if not isinstance(meta, dict):
            raise Attention(f'无法获取 Space {space_id} 的文件清单，请检查网络连接。')

        siblings = meta.get('siblings') or []
        buf = io.BytesIO()
        written = 0
        with tarfile.open(fileobj=buf, mode='w:gz') as tar:
            for item in siblings:
                rpath = str(item.get('rfilename') or '').strip('/')
                if not rpath or '..' in rpath.split('/') or rpath.startswith('.git'):
                    continue
                size_hint = item.get('size') or (item.get('lfs') or {}).get('size') or 0
                if size_hint and size_hint > max_file_bytes:
                    continue
                file_url = f'{base_used}/spaces/{space_id}/resolve/main/{quote(rpath, safe="/")}'
                kwargs = {'timeout': (10, 45)}
                if use_proxy:
                    proxy = _select_system_proxy(file_url)
                    if proxy:
                        kwargs['proxies'] = {'https': proxy}
                resp = client.get(file_url, **kwargs)
                if resp.status_code != 200 or len(resp.content) > max_file_bytes:
                    continue
                info = tarfile.TarInfo(name=rpath)
                info.size = len(resp.content)
                tar.addfile(info, io.BytesIO(resp.content))
                written += 1
        if written == 0:
            raise Attention(f'Space {space_id} 未拉取到任何源码文件。')
        return buf.getvalue(), written
    finally:
        if own_client:
            client.close()


def safe_extract_tar_gz(archive_path, target_dir):
    """Safely extract a .tar.gz archive using filter='data' with strict member validation.

    Rejects symlinks, hardlinks, device/FIFO entries, absolute paths, and path-traversal/prefix escapes
    before extraction; falls back to validated member-list extraction on Python < 3.12 without `filter`.
    """
    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    resolved_target = target.resolve()
    with tarfile.open(archive_path, 'r:gz') as tar:
        members = tar.getmembers()
        for member in members:
            if member.issym() or member.islnk() or member.isdev():
                raise RuntimeError('Unsafe tar link/device member: ' + member.name)
            if member.name.startswith(('/', '\\')) or Path(member.name).is_absolute():
                raise RuntimeError('Unsafe absolute tar path: ' + member.name)
            dest = (resolved_target / member.name).resolve()
            try:
                inside = dest.is_relative_to(resolved_target)
            except AttributeError:
                inside = (dest == resolved_target or resolved_target in dest.parents)
            if not inside:
                raise RuntimeError('Unsafe tar path: ' + member.name)
        try:
            tar.extractall(resolved_target, filter='data')
        except TypeError:
            tar.extractall(resolved_target, members=members)


def stage_space_repo(gateway, space_id, remote_subdir, emit, *, mirror='auto', http_client=None):
    """Clone a Space directly on Radeon with mirror failover, falling back to local tar.gz upload."""
    remotes = (
        [f'https://hf-mirror.com/spaces/{space_id}', f'https://huggingface.co/spaces/{space_id}']
        if mirror != 'official'
        else [f'https://huggingface.co/spaces/{space_id}', f'https://hf-mirror.com/spaces/{space_id}']
    )
    clone_code = (
        f'TARGET={repr(gateway.remote + "/" + remote_subdir)}\n'
        f'REMOTES={repr(remotes)}\n'
        + r"""
import pathlib, shutil, subprocess
target = pathlib.Path(TARGET)
if (target / 'app.py').exists() or any(target.glob('*.py')):
    result = {'staged': True, 'method': 'reused'}
else:
    result = {'staged': False, 'errors': []}
    for url in REMOTES:
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        p = subprocess.run(
            ['git', 'clone', '--depth', '1', url, str(target)],
            env={'GIT_LFS_SKIP_SMUDGE': '1', 'PATH': '/usr/local/bin:/usr/bin:/bin'},
            capture_output=True, text=True, timeout=60,
        )
        if p.returncode == 0 and target.exists():
            result = {'staged': True, 'method': 'git_clone', 'source': url}
            break
        result['errors'].append(f'{url}: rc={p.returncode}')
"""
    )
    probe = gateway.run(clone_code, timeout=140)
    if probe.get('staged'):
        emit(f'Space 源码已就绪（{probe.get("method")}）。')
        return probe

    emit('远端克隆不可用（镜像源 503/超时），切换为本机拉取打包后上传至 Radeon。')
    archive_bytes, count = _download_space_archive_locally(space_id, http_client=http_client)
    archive_name = 'space-bundle.tar.gz'
    gateway.put(archive_name, archive_bytes, binary=True)
    extract_code = (
        f'ARCHIVE={repr(gateway.remote + "/" + archive_name)}\n'
        f'TARGET={repr(gateway.remote + "/" + remote_subdir)}\n'
        + r"""
import pathlib, shutil, tarfile
target = pathlib.Path(TARGET)
if target.exists():
    shutil.rmtree(target, ignore_errors=True)
target.mkdir(parents=True, exist_ok=True)
resolved_target = target.resolve()
with tarfile.open(ARCHIVE, 'r:gz') as tar:
    members = tar.getmembers()
    for member in members:
        if member.issym() or member.islnk() or member.isdev():
            raise RuntimeError('Unsafe tar link/device member: ' + member.name)
        if member.name.startswith(('/', '\\')) or pathlib.Path(member.name).is_absolute():
            raise RuntimeError('Unsafe absolute tar path: ' + member.name)
        dest = (resolved_target / member.name).resolve()
        try:
            inside = dest.is_relative_to(resolved_target)
        except AttributeError:
            inside = (dest == resolved_target or resolved_target in dest.parents)
        if not inside:
            raise RuntimeError('Unsafe tar path: ' + member.name)
    try:
        tar.extractall(resolved_target, filter='data')
    except TypeError:
        tar.extractall(resolved_target, members=members)
pathlib.Path(ARCHIVE).unlink(missing_ok=True)
result = {'staged': True, 'method': 'local_tar_upload'}
"""
    )
    extracted = gateway.run(extract_code, timeout=60)
    extracted['files'] = count
    emit(f'已通过本机中转上传 {count} 个 Space 源码文件。')
    return extracted


REMOTE_DOWNLOAD_HELPER_PY = r'''"""Resilient multi-mirror file downloader with atomic .part resume for Radeon Cloud."""
import hashlib
from pathlib import Path
import time
import requests


def download_with_fallback(dest_path, urls, *, expected_sha256=None, timeout=(15, 180), progress_cb=None):
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if not expected_sha256 or hashlib.file_digest(dest.open('rb'), 'sha256').hexdigest() == expected_sha256:
            return {'path': str(dest), 'source': 'cached', 'bytes': dest.stat().st_size}

    part = dest.with_name(dest.name + '.part')
    errors = []
    sess = requests.Session()
    for label, url in urls:
        for attempt in range(3):
            try:
                existing = part.stat().st_size if part.is_file() else 0
                headers = {'Range': f'bytes={existing}-'} if existing > 0 else {}
                with sess.get(url, headers=headers, stream=True, timeout=timeout) as resp:
                    if resp.status_code in (429, 502, 503, 504):
                        errors.append(f'{label}: HTTP {resp.status_code}')
                        time.sleep(min(4, attempt + 1))
                        continue
                    if resp.status_code == 416 and existing > 0:
                        part.replace(dest)
                        return {'path': str(dest), 'source': label, 'bytes': dest.stat().st_size}
                    resp.raise_for_status()
                    mode = 'ab' if (existing > 0 and resp.status_code == 206) else 'wb'
                    done = existing if mode == 'ab' else 0
                    total = int(resp.headers.get('Content-Length') or 0) + (existing if mode == 'ab' else 0)
                    with part.open(mode) as handle:
                        for chunk in resp.iter_content(1024 * 1024):
                            if not chunk:
                                continue
                            handle.write(chunk)
                            done += len(chunk)
                            if progress_cb:
                                progress_cb(done, total, label)
                if expected_sha256:
                    with part.open('rb') as handle:
                        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
                    if digest != expected_sha256:
                        part.unlink(missing_ok=True)
                        errors.append(f'{label}: sha256 mismatch')
                        break
                part.replace(dest)
                return {'path': str(dest), 'source': label, 'bytes': dest.stat().st_size}
            except Exception as exc:
                errors.append(f'{label}: {type(exc).__name__}')
                time.sleep(min(3, attempt + 1))
    raise RuntimeError('All download sources failed: ' + '; '.join(errors[-6:]))
'''
