"""Modern CUDA llama.cpp + cloudflared language worker for Colab (H100 / A100 / L4 / T4)."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tarfile
import time

import requests

from model_artifacts import (
    build_oom_fallback_plans,
    ensure_artifact_bundle,
    is_oom_log,
    warmup_openai_endpoint,
)

ROOT = Path('/content/ai-workbench-colab')
MODEL = 'custom-model'
CONTEXT = 32768
PORT = 18500
API_KEY = 'sk-placeholder'
ARTIFACT = {}
DRIVE_CACHE = True
LLAMA_TAG = 'b13509'
TASK = 'chat'
CLOUDFLARED_VERSION = '2026.12.2'
CLOUDFLARED_LINUX_AMD64_SHA256 = '758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2'


def _load_hub_tokens():
    token_file = ROOT / '.hub-tokens.json'
    if not token_file.is_file():
        return {}
    try:
        data = json.loads(token_file.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _attach_hub_tokens(artifact, tokens):
    if not isinstance(artifact, dict) or not tokens:
        return artifact
    out = dict(artifact)
    if tokens.get('hf_token'):
        out['_hf_token'] = tokens['hf_token']
    if tokens.get('modelscope_token'):
        out['_modelscope_token'] = tokens['modelscope_token']
    return out


def _drive_cache_dir():
    """Return mounted Google Drive cache directory when DRIVE_CACHE is enabled and Drive is mounted."""
    if not DRIVE_CACHE:
        return None
    base = Path('/content/drive/MyDrive')
    if base.is_dir():
        cache = base / 'AetherHubCache'
        try:
            cache.mkdir(parents=True, exist_ok=True)
            return cache
        except OSError:
            return None
    return None


def resolve_ssh_host_key_options(watch_root=None):
    """Build hardened OpenSSH host-key options for fallback tunnels (never defaults to insecure bypass)."""
    base_root = Path(watch_root) if watch_root is not None else ROOT
    custom_kh = (os.environ.get('AETHERHUB_TUNNEL_KNOWN_HOSTS') or '').strip()
    if custom_kh:
        kh_path = Path(custom_kh).expanduser()
        default_mode = 'yes'
    else:
        kh_path = base_root / 'tunnel_known_hosts'
        kh_path.parent.mkdir(parents=True, exist_ok=True)
        if not kh_path.exists():
            kh_path.touch(mode=0o600, exist_ok=True)
        if os.name != 'nt':
            try:
                os.chmod(kh_path, 0o600)
            except OSError:
                pass
        default_mode = 'accept-new'

    raw_mode = (os.environ.get('AETHERHUB_TUNNEL_HOST_KEY_CHECKING') or '').strip().lower()
    if raw_mode in ('yes', 'accept-new', 'no'):
        mode = raw_mode
    elif (os.environ.get('AETHERHUB_TUNNEL_INSECURE_SSH') or '').strip().lower() in ('1', 'true', 'yes', 'on'):
        mode = 'no'
    else:
        mode = default_mode

    if mode == 'no' and not custom_kh:
        known_opt = 'UserKnownHostsFile=' + ('NUL' if os.name == 'nt' else '/dev/null')
    else:
        kh_str = str(kh_path)
        known_opt = f'UserKnownHostsFile="{kh_str}"' if any(c.isspace() for c in kh_str) else f'UserKnownHostsFile={kh_str}'

    return ['-o', f'StrictHostKeyChecking={mode}', '-o', known_opt]


def _start_tunnel_watchdog(cf_bin, base, cf_log, cf_url_file):
    """Spawn a detached self-healing tunnel watchdog (cloudflared -> pinggy.io -> localhost.run)."""
    watchdog_script = ROOT / 'tunnel_watchdog.py'
    watchdog_script.write_text(
        f"""import os, re, shutil, signal, socket, subprocess, time, urllib.request
from pathlib import Path
from urllib.parse import urlsplit

WATCH_ROOT = Path({repr(str(ROOT))})
CF_BIN = {repr(str(cf_bin)) if cf_bin else "''"}
BASE = {repr(str(base))}
PORT_NUM = int(BASE.rsplit(':', 1)[-1])
CF_LOG = Path({repr(str(cf_log))})
CF_URL = Path({repr(str(cf_url_file))})
CF_RE = re.compile(r'https://[a-z0-9-]+\\.trycloudflare\\.com')
PINGGY_RE = re.compile(r'https://[a-z0-9-]+\\.[a-z0-9.-]*pinggy(?:-free)?\\.link')
LHR_RE = re.compile(r'https://[a-z0-9-]+\\.lhr\\.life')
_ACTIVE_PROC = None


def _publish_url(url):
    tmp = CF_URL.with_suffix('.tmp')
    tmp.write_text(url, encoding='utf8')
    tmp.replace(CF_URL)


def _tunnel_reachable(url, wait_sec=18):
    host = urlsplit(url).hostname or ''
    if not host:
        return False
    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        try:
            socket.getaddrinfo(host, 443)
            req = urllib.request.Request(url.rstrip('/') + '/health', headers={{'User-Agent': 'AetherHub/0.2.0'}})
            with urllib.request.urlopen(req, timeout=4) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(2)
    return False


def _stop_proc(p):
    if p is None or p.poll() is not None:
        return
    try:
        p.terminate()
        p.wait(timeout=4)
    except Exception:
        try:
            p.kill()
        except Exception:
            pass


def _handle_term(_signum, _frame):
    _stop_proc(_ACTIVE_PROC)
    raise SystemExit(0)


signal.signal(signal.SIGTERM, _handle_term)


def _run_provider(name, cmd, pattern, *, verify_sec=18, start_wait=35):
    global _ACTIVE_PROC
    with CF_LOG.open('wb') as log:
        log.write(f'[tunnel] starting {{name}}...\\n'.encode('utf8'))
        log.flush()
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
    _ACTIVE_PROC = p
    (WATCH_ROOT / 'cloudflared.pid').write_text(str(p.pid), encoding='utf8')
    try:
        published = ''
        for _ in range(start_wait):
            if p.poll() is not None:
                return False
            text = CF_LOG.read_text(errors='replace') if CF_LOG.exists() else ''
            m = pattern.search(text)
            if m:
                published = m.group(0)
                break
            time.sleep(1)
        if not published:
            _stop_proc(p)
            return False
        if not _tunnel_reachable(published, wait_sec=verify_sec):
            with CF_LOG.open('ab') as log:
                log.write(f'[tunnel] {{name}} URL unreachable (DNS/HTTP failed): {{published}}\\n'.encode('utf8'))
            _stop_proc(p)
            return False
        _publish_url(published)
        p.wait()
        return True
    finally:
        if _ACTIVE_PROC is p:
            _ACTIVE_PROC = None


def _ssh_host_key_options():
    custom_kh = (os.environ.get('AETHERHUB_TUNNEL_KNOWN_HOSTS') or '').strip()
    if custom_kh:
        kh_path = Path(custom_kh).expanduser()
        default_mode = 'yes'
    else:
        kh_path = WATCH_ROOT / 'tunnel_known_hosts'
        kh_path.parent.mkdir(parents=True, exist_ok=True)
        if not kh_path.exists():
            kh_path.touch(mode=0o600, exist_ok=True)
        try:
            os.chmod(kh_path, 0o600)
        except OSError:
            pass
        default_mode = 'accept-new'
    raw_mode = (os.environ.get('AETHERHUB_TUNNEL_HOST_KEY_CHECKING') or '').strip().lower()
    if raw_mode in ('yes', 'accept-new', 'no'):
        mode = raw_mode
    elif (os.environ.get('AETHERHUB_TUNNEL_INSECURE_SSH') or '').strip().lower() in ('1', 'true', 'yes', 'on'):
        mode = 'no'
    else:
        mode = default_mode
    if mode == 'no' and not custom_kh:
        known_opt = 'UserKnownHostsFile=/dev/null'
    else:
        kh_str = str(kh_path)
        known_opt = f'UserKnownHostsFile="{{kh_str}}"' if any(c.isspace() for c in kh_str) else f'UserKnownHostsFile={{kh_str}}'
    return ['-o', f'StrictHostKeyChecking={{mode}}', '-o', known_opt]


def run_once():
    if CF_BIN and Path(CF_BIN).is_file():
        ok = _run_provider(
            'cloudflared',
            [CF_BIN, 'tunnel', '--protocol', 'http2', '--no-autoupdate', '--url', BASE],
            CF_RE,
            verify_sec=18,
            start_wait=40,
        )
        if ok:
            return
    ssh_bin = shutil.which('ssh')
    if ssh_bin:
        ssh_host_opts = _ssh_host_key_options()
        ok = _run_provider(
            'pinggy',
            [
                ssh_bin, '-p', '443', '-T',
                *ssh_host_opts,
                '-o', 'ServerAliveInterval=30',
                '-o', 'ConnectTimeout=12',
                f'-R0:127.0.0.1:{{PORT_NUM}}',
                'a.pinggy.io',
            ],
            PINGGY_RE,
            verify_sec=16,
            start_wait=25,
        )
        if ok:
            return
        _run_provider(
            'localhost.run',
            [
                ssh_bin, '-T',
                *ssh_host_opts,
                '-o', 'ServerAliveInterval=30',
                '-o', 'ConnectTimeout=12',
                '-R', f'80:127.0.0.1:{{PORT_NUM}}',
                'nokey@localhost.run',
            ],
            LHR_RE,
            verify_sec=16,
            start_wait=25,
        )


while True:
    if (WATCH_ROOT / 'workbench-stop-receipt.json').exists():
        break
    run_once()
    time.sleep(3)
""",
        encoding='utf8',
    )
    with (ROOT / 'tunnel_watchdog.log').open('ab') as wlog:
        wp = subprocess.Popen(
            [sys.executable, '-u', str(watchdog_script)],
            stdin=subprocess.DEVNULL, stdout=wlog, stderr=wlog, start_new_session=True,
        )
    (ROOT / 'tunnel_watchdog.pid').write_text(str(wp.pid), encoding='utf8')
    return wp


def _save(stage, **extra):
    ROOT.mkdir(parents=True, exist_ok=True)
    payload = {'stage': stage, 'model': MODEL, 'context_length': CONTEXT, **extra}
    tmp = ROOT / 'status.tmp'
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf8')
    tmp.replace(ROOT / 'status.json')
    print(f'[colab-worker] {stage}', flush=True)


def _llama_env(runtime_dir):
    env = os.environ.copy()
    ld_parts = [str(runtime_dir), '/usr/local/cuda/lib64', '/usr/local/cuda/targets/x86_64-linux/lib']
    if env.get('LD_LIBRARY_PATH'):
        ld_parts.append(env['LD_LIBRARY_PATH'])
    env['LD_LIBRARY_PATH'] = ':'.join(ld_parts)
    return env


def _binary_works(binary):
    if not binary.is_file():
        return False
    try:
        res = subprocess.run(
            [str(binary), '--version'],
            capture_output=True, text=True, env=_llama_env(binary.parent), timeout=15,
        )
        return res.returncode == 0
    except Exception:
        return False


def _copy_llama_files(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in Path(src_dir).rglob('*'):
        if item.is_file() and (item.name == 'llama-server' or '.so' in item.name):
            target = dst_dir / item.name
            if not target.exists():
                shutil.copy2(item, target)
            if item.name == 'llama-server':
                target.chmod(0o755)


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        while True:
            block = fh.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _resolve_cloudflared_spec():
    version = (os.environ.get('AETHERHUB_CLOUDFLARED_VERSION') or CLOUDFLARED_VERSION).strip()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{1,39}', version):
        raise RuntimeError(f'Invalid AETHERHUB_CLOUDFLARED_VERSION: {version!r}')
    env_sha = (os.environ.get('AETHERHUB_CLOUDFLARED_SHA256') or '').strip()
    if env_sha:
        if not re.fullmatch(r'[0-9a-fA-F]{64}', env_sha):
            raise RuntimeError('Invalid AETHERHUB_CLOUDFLARED_SHA256: expected 64 hex chars')
        expected_sha = env_sha.lower()
    elif version == CLOUDFLARED_VERSION:
        expected_sha = CLOUDFLARED_LINUX_AMD64_SHA256
    else:
        raise RuntimeError(
            f'Custom AETHERHUB_CLOUDFLARED_VERSION={version} requires AETHERHUB_CLOUDFLARED_SHA256'
        )
    url = f'https://github.com/cloudflare/cloudflared/releases/download/{version}/cloudflared-linux-amd64'
    return version, url, expected_sha


def _download_file(client, url, dest, stage, *, expected_sha256=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    hasher = hashlib.sha256() if expected_sha256 else None
    try:
        with client.get(url, stream=True, timeout=(20, 300), allow_redirects=True) as r:
            r.raise_for_status()
            length = r.headers.get('Content-Length', '')
            total = int(length) if length.isdecimal() and not r.headers.get('Content-Encoding') else None
            received = 0
            last = 0
            with part.open('wb') as out:
                for block in r.iter_content(1024 * 1024):
                    if not block:
                        continue
                    out.write(block)
                    if hasher is not None:
                        hasher.update(block)
                    received += len(block)
                    if time.monotonic() - last >= 5:
                        _save(stage, written_bytes=received, total_bytes=total)
                        last = time.monotonic()
        if expected_sha256:
            actual = hasher.hexdigest().lower()
            if actual != str(expected_sha256).lower():
                part.unlink(missing_ok=True)
                raise RuntimeError(
                    f'SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}'
                )
        part.replace(dest)
        return dest
    except Exception:
        part.unlink(missing_ok=True)
        raise


def ensure_llama_server(client):
    runtime = ROOT / 'runtime'
    binary = runtime / 'llama-server'
    if _binary_works(binary):
        return binary

    cache_dir = Path('/content/ai-workbench-cache') / f'llama-cuda-{LLAMA_TAG}'
    if _binary_works(cache_dir / 'llama-server'):
        _copy_llama_files(cache_dir, runtime)
        if _binary_works(binary):
            return binary

    cache_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = cache_dir / '_extract'
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    prebuilt_ok = False
    try:
        _save('downloading_runtime')
        for name in (
            f'llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
            f'cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
        ):
            url = f'https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}'
            archive = _download_file(client, url, cache_dir / name, 'downloading_runtime')
            with tarfile.open(archive) as tar:
                tar.extractall(stage_dir, filter='data')
            try:
                archive.unlink()
            except OSError:
                pass
        _copy_llama_files(stage_dir, cache_dir)
        shutil.rmtree(stage_dir, ignore_errors=True)
        prebuilt_ok = _binary_works(cache_dir / 'llama-server')
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)

    if not prebuilt_ok:
        _save('downloading_engine_source')
        src_archive = _download_file(
            client,
            f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_TAG}',
            cache_dir / f'llama.cpp-{LLAMA_TAG}.tar.gz',
            'downloading_engine_source',
        )
        if not shutil.which('cmake') or not shutil.which('ninja'):
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'cmake', 'ninja'], check=True, timeout=300)
        work = Path('/tmp') / f'llama-colab-build-{LLAMA_TAG}'
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        with tarfile.open(src_archive) as tar:
            tar.extractall(work, filter='data')
        src_dir = next(p for p in work.iterdir() if (p / 'CMakeLists.txt').is_file())
        build_dir = work / 'build'
        cuda_arch = 'native'
        try:
            cap = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True, timeout=10
            ).strip().splitlines()[0].strip().replace('.', '')
            if cap.isdigit():
                cuda_arch = cap
        except Exception:
            pass
        _save('compiling_cuda_engine')
        env = os.environ.copy()
        env['PATH'] = '/usr/local/cuda/bin:' + env.get('PATH', '')
        subprocess.run([
            'cmake', '-S', str(src_dir), '-B', str(build_dir), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DGGML_CUDA=ON', f'-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}',
            '-DLLAMA_CURL=OFF', '-DLLAMA_OPENSSL=OFF',
            '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
            '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_WEBUI=OFF',
        ], check=True, env=env, timeout=300)
        jobs = str(max(2, min(12, os.cpu_count() or 4)))
        subprocess.run(['cmake', '--build', str(build_dir), '--target', 'llama-server', '-j', jobs],
                       check=True, env=env, timeout=1800)
        _copy_llama_files(build_dir / 'bin', cache_dir)
        shutil.rmtree(work, ignore_errors=True)
        try:
            src_archive.unlink()
        except OSError:
            pass

    _copy_llama_files(cache_dir, runtime)
    if not _binary_works(binary):
        raise RuntimeError('Colab CUDA llama-server failed self-check')
    return binary


def ensure_cloudflared(client, *, cache_path=None):
    existing = shutil.which('cloudflared')
    if existing:
        return Path(existing)
    _version, url, expected_sha = _resolve_cloudflared_spec()
    target = Path(cache_path) if cache_path is not None else Path('/content/ai-workbench-cache/cloudflared')
    if target.is_file():
        if _file_sha256(target).lower() == expected_sha:
            target.chmod(0o755)
            return target
        target.unlink(missing_ok=True)
    _download_file(
        client,
        url,
        target,
        'downloading_runtime',
        expected_sha256=expected_sha,
    )
    target.chmod(0o755)
    return target


def _gpu_vram_mib():
    raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader,nounits'],
        text=True, timeout=15,
    ).strip().splitlines()
    cards = []
    for line in raw:
        name, total, free = line.rsplit(',', 2)
        cards.append({'name': name.strip(), 'total_mib': int(total), 'free_mib': int(free)})
    return cards


def _clear_stale_startup_files():
    """Remove leftover stop receipt and stale tunnel URLs before starting a fresh worker session."""
    for name in ('workbench-stop-receipt.json', 'cf_url.txt', 'cf_url.tmp'):
        try:
            (ROOT / name).unlink(missing_ok=True)
        except OSError:
            pass


def main():
    client = requests.Session()
    client.trust_env = False
    server_proc = None
    tunnel_proc = None
    try:
        _clear_stale_startup_files()
        _save('checking')
        cards = _gpu_vram_mib()
        if not cards:
            raise RuntimeError('No NVIDIA GPU detected on Colab runtime')
        total_vram_mib = max(c['total_mib'] for c in cards)
        _save('checking', hardware=cards)

        binary = ensure_llama_server(client)
        try:
            cf_bin = ensure_cloudflared(client)
        except Exception:
            cf_bin = None
        if not shutil.which('aria2c') and shutil.which('apt-get'):
            try:
                subprocess.run(
                    ['apt-get', 'update', '-qq'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                )
                subprocess.run(
                    ['apt-get', 'install', '-y', '-qq', 'aria2'],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                )
            except Exception:
                pass

        weights_root = ROOT / 'weights'
        drive_cache = _drive_cache_dir()
        cas_dir = (drive_cache / 'cas') if drive_cache is not None else None
        hub_tokens = _load_hub_tokens()
        _save('downloading_model')
        model_path = ensure_artifact_bundle(client, _attach_hub_tokens(ARTIFACT, hub_tokens), weights_root, _save, cache_dir=cas_dir)
        mmproj_path = None
        mmproj_art = ARTIFACT.get('mmproj')
        if isinstance(mmproj_art, dict) and mmproj_art.get('filename') and mmproj_art.get('sha256'):
            _save('downloading_mmproj')
            mmproj_path = ensure_artifact_bundle(client, _attach_hub_tokens(mmproj_art, hub_tokens), weights_root, _save, cache_dir=cas_dir)

        keyfile = ROOT / 'api-key'
        keyfile.write_text(API_KEY, encoding='utf8')
        keyfile.chmod(0o600)

        with socket.socket() as probe:
            running = probe.connect_ex(('127.0.0.1', PORT)) == 0

        base = f'http://127.0.0.1:{PORT}'
        actual_context = CONTEXT
        fallback_note = ''
        task_mode = str(TASK or (ARTIFACT or {}).get('task') or 'chat').strip().lower()
        if not running:
            args = [
                str(binary),
                '--model', str(model_path),
                '--alias', MODEL,
                '--host', '127.0.0.1',
                '--port', str(PORT),
                '--api-key-file', str(keyfile),
                '-c', str(CONTEXT),
                '-np', '1',
                '-fa', 'on',
                '-ctk', 'q8_0',
                '-ctv', 'q8_0',
                '-ngl', '999',
            ]
            if task_mode == 'embedding':
                args.append('--embedding')
            elif task_mode == 'rerank':
                args.extend(['--reranking', '--pooling', 'rank'])
            else:
                args.append('--jinja')
                if mmproj_path is not None:
                    args.extend(['--mmproj', str(mmproj_path), '--image-max-tokens', '4096'])
            help_text = ''
            try:
                help_text = subprocess.run(
                    [str(binary), '--help'], capture_output=True, text=True,
                    env=_llama_env(binary.parent), timeout=15,
                ).stdout
            except Exception:
                pass
            artifact_bytes = int(ARTIFACT.get('bytes') or 0)
            if artifact_bytes > int(total_vram_mib * 1024 * 1024 * 0.82):
                if '--fit' in help_text:
                    args.extend(['--fit', 'on', '--fit-target', '1536'])
                    if '--fit-ctx' in help_text:
                        args.extend(['--fit-ctx', str(CONTEXT)])
                else:
                    args.extend(['-ot', '.ffn_.*_exps.=CPU,.per_layer.*=CPU'])

            plans = build_oom_fallback_plans(args, CONTEXT, supports_fit='--fit' in help_text)
            log_path = ROOT / 'llama-server.log'
            ready_ok = False
            for plan_idx, (plan_args, plan_ctx, plan_note) in enumerate(plans):
                log_offset = log_path.stat().st_size if log_path.exists() else 0
                _save('loading_model', hardware=cards, fallback_note=plan_note or None, context_length=plan_ctx)
                with log_path.open('ab') as log:
                    server_proc = subprocess.Popen(
                        plan_args, env=_llama_env(binary.parent),
                        stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                    )
                (ROOT / 'server.pid').write_text(str(server_proc.pid), encoding='utf8')
                exited_oom = False
                for _ in range(300):
                    if server_proc is not None and server_proc.poll() is not None:
                        tail = ''
                        try:
                            with log_path.open('rb') as lf:
                                lf.seek(log_offset)
                                tail = lf.read(65536).decode('utf8', errors='replace')
                        except OSError:
                            pass
                        if is_oom_log(tail) and plan_idx + 1 < len(plans):
                            exited_oom = True
                            break
                        last_line = next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), '')
                        raise RuntimeError(
                            'llama-server exited during model load'
                            + (f': {last_line[:160]}' if last_line else '; inspect llama-server.log')
                        )
                    try:
                        if client.get(base + '/health', timeout=3).ok:
                            actual_context = plan_ctx
                            fallback_note = plan_note
                            ready_ok = True
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(2)
                if ready_ok:
                    break
                if not exited_oom:
                    raise RuntimeError('llama-server startup timeout on Colab')
            if not ready_ok:
                raise RuntimeError('llama-server failed after OOM fallback on Colab')
        else:
            for _ in range(60):
                try:
                    if client.get(base + '/health', timeout=3).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(2)
            else:
                raise RuntimeError('llama-server startup timeout on Colab')

        warmup = warmup_openai_endpoint(client, base, API_KEY, MODEL, timeout=30, task=task_mode)

        # Start self-healing Cloudflare quick tunnel watchdog
        cf_log = ROOT / 'cloudflared.log'
        cf_url_file = ROOT / 'cf_url.txt'
        if cf_url_file.exists():
            try:
                cf_url_file.unlink()
            except OSError:
                pass
        tunnel_proc = _start_tunnel_watchdog(cf_bin, base, cf_log, cf_url_file)

        tunnel_url = ''
        url_re = re.compile(r'https://[a-z0-9.-]+\.(?:trycloudflare\.com|pinggy(?:-free)?\.link|lhr\.life)')
        for _ in range(95):
            if tunnel_proc.poll() is not None:
                raise RuntimeError('tunnel watchdog exited unexpectedly; inspect cloudflared.log')
            if cf_url_file.exists():
                candidate_url = cf_url_file.read_text(encoding='utf8', errors='replace').strip()
                if url_re.fullmatch(candidate_url):
                    tunnel_url = candidate_url
                    break
            time.sleep(1)
        if not tunnel_url:
            raise RuntimeError('tunnel watchdog did not publish a reachable HTTPS URL (cloudflared / pinggy / localhost.run)')
        _save(
            'ready',
            url=tunnel_url,
            actual_context=actual_context,
            fallback_note=fallback_note or None,
            warmup=warmup,
            hardware=cards,
        )
    except Exception as error:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
        _save('failed', error=str(error)[:300])
        raise
    finally:
        client.close()


def stop_runtime():
    """Safely terminate only processes owned by this worker ROOT directory."""
    import signal

    root_bytes = str(ROOT).encode('utf8')
    for pid_name in ('tunnel_watchdog.pid', 'cloudflared.pid', 'server.pid', 'setup.pid'):
        pidfile = ROOT / pid_name
        if not pidfile.is_file():
            continue
        try:
            pid = int(pidfile.read_text(encoding='utf8').strip())
            if pid <= 1 or pid == os.getpid():
                continue
            cmd = Path('/proc') / str(pid) / 'cmdline'
            if cmd.exists() and root_bytes in cmd.read_bytes():
                os.kill(pid, signal.SIGTERM)
        except (OSError, ValueError):
            pass


if __name__ == '__main__':
    main()
