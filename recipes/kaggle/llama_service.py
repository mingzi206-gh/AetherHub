"""Modern CUDA llama.cpp + cloudflared Dual-T4 worker for Kaggle (supports /tmp, MoE offload, and 128K KV)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time

import requests

MODEL = '__MODEL_ALIAS__'
CONTEXT = 32768
KEY = '__WORKBENCH_KEY__'
ARTIFACT = {}
LLAMA_TAG = 'b13509'
TASK = 'chat'
PORT = 11434
ROOT = Path('/tmp/aetherhub-kaggle')
MODELS_DIR = Path('/tmp/aetherhub-models')
RUNTIME_DIR = ROOT / 'runtime'
CLOUDFLARED_VERSION = '2026.12.2'
CLOUDFLARED_LINUX_AMD64_SHA256 = '758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2'

_workbench_stop = threading.Event()


def _emit(stage, **extra):
    print(f'[kaggle-llama] {stage} {json.dumps(extra, ensure_ascii=False)}', flush=True)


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
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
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


def _download_file(client, url, dest, *, expected_sha256=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    for attempt in range(5):
        try:
            hasher = hashlib.sha256() if expected_sha256 else None
            with client.get(url, headers={'Accept': 'application/octet-stream'}, stream=True, timeout=(30, 300), allow_redirects=True) as r:
                r.raise_for_status()
                with part.open('wb') as out:
                    for chunk in r.iter_content(1024 * 1024):
                        if chunk:
                            out.write(chunk)
                            if hasher is not None:
                                hasher.update(chunk)
            if expected_sha256:
                actual = hasher.hexdigest().lower()
                if actual != str(expected_sha256).lower():
                    part.unlink(missing_ok=True)
                    raise ValueError(
                        f'SHA256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}'
                    )
            part.replace(dest)
            return dest
        except ValueError:
            part.unlink(missing_ok=True)
            raise
        except Exception:
            part.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(3)
    return dest


def ensure_llama_server(client):
    binary = RUNTIME_DIR / 'llama-server'
    if _binary_works(binary):
        return binary

    stage_dir = ROOT / '_extract'
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    prebuilt_ok = False
    try:
        _emit('downloading_runtime', tag=LLAMA_TAG)
        for name in (
            f'llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
            f'cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
        ):
            url = f'https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{name}'
            archive = _download_file(client, url, ROOT / name)
            with tarfile.open(archive) as tar:
                tar.extractall(stage_dir, filter='data')
            try:
                archive.unlink()
            except OSError:
                pass
        _copy_llama_files(stage_dir, RUNTIME_DIR)
        shutil.rmtree(stage_dir, ignore_errors=True)
        prebuilt_ok = _binary_works(binary)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)

    if not prebuilt_ok:
        _emit('compiling_cuda_engine', tag=LLAMA_TAG)
        src_archive = _download_file(
            client,
            f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_TAG}',
            ROOT / f'llama.cpp-{LLAMA_TAG}.tar.gz',
        )
        if not shutil.which('cmake') or not shutil.which('ninja'):
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'cmake', 'ninja'], check=True, timeout=300)
        work = ROOT / 'build-src'
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        with tarfile.open(src_archive) as tar:
            tar.extractall(work, filter='data')
        src_dir = next(p for p in work.iterdir() if (p / 'CMakeLists.txt').is_file())
        build_dir = work / 'build'
        cuda_arch = '75'
        try:
            cap = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True, timeout=10
            ).strip().splitlines()[0].strip().replace('.', '')
            if cap.isdigit():
                cuda_arch = cap
        except Exception:
            pass
        env = os.environ.copy()
        env['PATH'] = '/usr/local/cuda/bin:' + env.get('PATH', '')
        subprocess.run([
            'cmake', '-S', str(src_dir), '-B', str(build_dir), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DGGML_CUDA=ON', f'-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}',
            '-DLLAMA_CURL=OFF', '-DLLAMA_OPENSSL=OFF',
            '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
            '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_WEBUI=OFF',
        ], check=True, env=env, timeout=300)
        jobs = str(max(2, min(8, os.cpu_count() or 4)))
        subprocess.run(['cmake', '--build', str(build_dir), '--target', 'llama-server', '-j', jobs], check=True, env=env, timeout=1800)
        _copy_llama_files(build_dir / 'bin', RUNTIME_DIR)
        shutil.rmtree(work, ignore_errors=True)
        try:
            src_archive.unlink()
        except OSError:
            pass

    if not _binary_works(binary):
        raise RuntimeError('Kaggle CUDA llama-server failed self-check')
    return binary


def ensure_cloudflared(client, *, target_path=None):
    existing = shutil.which('cloudflared')
    if existing:
        return Path(existing)
    _version, url, expected_sha = _resolve_cloudflared_spec()
    target = Path(target_path) if target_path is not None else Path('/tmp/cloudflared')
    if target.is_file():
        if _file_sha256(target).lower() == expected_sha:
            target.chmod(0o755)
            return target
        target.unlink(missing_ok=True)
    _download_file(client, url, target, expected_sha256=expected_sha)
    target.chmod(0o755)
    return target


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    cards_raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], text=True, timeout=15
    ).strip().splitlines()
    cards_mib = [int(x.strip()) for x in cards_raw if x.strip().isdigit()]
    if len(cards_mib) < 2 or sum(cards_mib) < 28000:
        raise RuntimeError('Expected two T4 GPUs; leaving the current client unchanged')
    total_vram_mib = sum(cards_mib)

    client = requests.Session()
    client.trust_env = False

    binary = ensure_llama_server(client)
    cf_bin = ensure_cloudflared(client)

    _emit('downloading_model', dir=str(MODELS_DIR))
    model_path = ensure_artifact_bundle(client, ARTIFACT, MODELS_DIR, _emit)
    mmproj_path = None
    mmproj_art = ARTIFACT.get('mmproj')
    mmproj_bytes = 0
    if isinstance(mmproj_art, dict) and mmproj_art.get('filename') and mmproj_art.get('sha256'):
        _emit('downloading_mmproj', filename=mmproj_art['filename'])
        mmproj_path = ensure_artifact_bundle(client, mmproj_art, MODELS_DIR, _emit)
        mmproj_bytes = int(mmproj_art.get('bytes') or 0)
    print('MODEL_DOWNLOADED', flush=True)

    artifact_bytes = int(ARTIFACT.get('bytes') or 0)
    total_weight_gib = (artifact_bytes + mmproj_bytes) / (1024 ** 3) if (artifact_bytes + mmproj_bytes) else 0.0
    # Use q4_0 KV cache for 128K+ or >=64K heavy weights (>18 GiB) to fit comfortably on Dual T4 (30 GB).
    kv_type = 'q4_0' if (CONTEXT >= 131072 or (CONTEXT >= 65536 and total_weight_gib >= 18.0)) else 'q8_0'
    # Leave extra headroom on GPU 0 when mmproj vision encoder is mounted.
    tensor_split = '13,15' if mmproj_path is not None else '15,15'

    task_mode = str(TASK or (ARTIFACT or {}).get('task') or 'chat').strip().lower()
    args = [
        str(binary),
        '--model', str(model_path),
        '--alias', MODEL,
        '--host', '127.0.0.1',
        '--port', str(PORT),
        '-c', str(CONTEXT),
        '-np', '1',
        '-fa', 'on',
        '-ctk', kv_type,
        '-ctv', kv_type,
        '--split-mode', 'layer',
        '--tensor-split', tensor_split,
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
            [str(binary), '--help'], capture_output=True, text=True, env=_llama_env(binary.parent), timeout=15
        ).stdout
    except Exception:
        pass

    # Enable MoE / hybrid CPU offload only when total weights + KV exceed ~90% of Dual T4 VRAM (30 GB).
    est_kv_gib = (3.5 if kv_type == 'q4_0' else 6.0) * (CONTEXT / 131072.0)
    needs_offload = (total_weight_gib + est_kv_gib + 2.0) > (total_vram_mib / 1024.0) * 0.90
    if needs_offload:
        if '--fit' in help_text:
            args.extend(['--fit', 'on', '--fit-target', '1536'])
            if '--fit-ctx' in help_text:
                args.extend(['--fit-ctx', str(CONTEXT)])
        else:
            args.extend(['-ot', '.ffn_.*_exps.=CPU,.per_layer.*=CPU'])

    plans = build_oom_fallback_plans(args, CONTEXT, supports_fit='--fit' in help_text)
    log_path = Path('/kaggle/working/llama-server.log')
    server_proc = None
    ready_ok = False
    base = f'http://127.0.0.1:{PORT}'

    for plan_idx, (plan_args, plan_ctx, plan_note) in enumerate(plans):
        log_offset = log_path.stat().st_size if log_path.exists() else 0
        _emit('loading_model', context=plan_ctx, kv_type=kv_type, offload=needs_offload, note=plan_note or '')
        with log_path.open('ab') as log:
            server_proc = subprocess.Popen(
                plan_args, env=_llama_env(binary.parent),
                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            )
        exited_oom = False
        for _ in range(300):
            if server_proc.poll() is not None:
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
                raise RuntimeError('llama-server exited during load' + (f': {last_line[:160]}' if last_line else ''))
            try:
                if client.get(base + '/health', timeout=3).ok:
                    ready_ok = True
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        if ready_ok:
            break
        if not exited_oom:
            raise RuntimeError('llama-server startup timeout on Kaggle')
    if not ready_ok:
        raise RuntimeError('llama-server failed after OOM fallback on Kaggle')

    warmup_openai_endpoint(client, base, '', MODEL, timeout=45, task=task_mode)
    print('LLAMA_SERVER_READY', flush=True)

    class Gateway(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.proxy()

        def do_POST(self):
            self.proxy()

        def proxy(self):
            if not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + KEY):
                self.send_response(401)
                self.end_headers()
                return
            path = self.path.split('?')[0]
            if path in ['/v1/workbench/lifecycle', '/v1/workbench/shutdown']:
                expected = 'POST' if path.endswith('/shutdown') else 'GET'
                if self.command != expected:
                    self.send_response(405)
                    self.end_headers()
                    return
                payload = json.dumps({'project': 'ai-workbench', 'graceful_shutdown': True, 'accepted': path.endswith('/shutdown')}).encode()
                self.send_response(202 if path.endswith('/shutdown') else 200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                if path.endswith('/shutdown'):
                    _workbench_stop.set()
                return
            if path not in ['/v1/models', '/v1/chat/completions', '/v1/embeddings', '/v1/rerank', '/reranking', '/health']:
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get('Content-Length', '0'))
                body = self.rfile.read(length) if length > 0 else b''
                with requests.request(
                    self.command, base + self.path, data=body,
                    headers={'Content-Type': 'application/json'}, stream=True, timeout=(10, 900),
                ) as upstream:
                    self.send_response(upstream.status_code)
                    self.send_header('Content-Type', upstream.headers.get('Content-Type', 'application/json'))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    for chunk in upstream.iter_content(chunk_size=1):
                        if chunk:
                            self.wfile.write(chunk)
                            self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self.close_connection = True

    httpd = ThreadingHTTPServer(('127.0.0.1', 8080), Gateway)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    tunnel_log = open('/kaggle/working/tunnel.log', 'w')
    tunnel = subprocess.Popen(
        [str(cf_bin), 'tunnel', '--url', 'http://127.0.0.1:8080', '--protocol', 'http2', '--no-autoupdate'],
        stdout=tunnel_log, stderr=subprocess.STDOUT,
    )
    url = None
    for _ in range(120):
        text = Path('/kaggle/working/tunnel.log').read_text(errors='replace')
        match = re.search(r'https://[a-z0-9-]+\.trycloudflare\.com', text)
        if match:
            url = match.group(0)
            break
        if tunnel.poll() is not None:
            raise RuntimeError('Tunnel process exited')
        time.sleep(1)
    if not url:
        raise RuntimeError('No tunnel URL')
    print('SERVICE_URL ' + url + '/v1', flush=True)
    Path('/kaggle/working/endpoint.json').write_text(json.dumps({'base_url': url + '/v1', 'model': MODEL}))

    try:
        for _ in range(720):
            if tunnel.poll() is not None or (server_proc is not None and server_proc.poll() is not None):
                raise RuntimeError('Service subprocess stopped')
            if _workbench_stop.wait(10):
                break
    finally:
        httpd.shutdown()
        tunnel.terminate()
        if server_proc is not None:
            server_proc.terminate()


if __name__ == '__main__':
    main()
