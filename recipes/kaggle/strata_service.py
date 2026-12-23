"""Strata CUDA (sm_75+) Dual-T4 worker for Kaggle with /kaggle/input zero-download mount & 128K MTP support."""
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
CONTEXT = 65536
KEY = '__WORKBENCH_KEY__'
ARTIFACT = {}
STRATA_RELEASE = 'v0.2.29'
STRATA_BIN_URL = 'https://github.com/Niko1221/Strata/releases/download/v0.2.29/strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz'
STRATA_SRC_URL = 'https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/v0.2.29'
HF_REPO = 'strata-engine/Qwen4-35B-A3B-Strata'
HF_REV = 'be0314cb8e869650794a139c336a62af475ec561'
PORT = 11434
ROOT = Path('/tmp/aetherhub-strata')
MODELS_DIR = ROOT / 'models'
RUNTIME_DIR = ROOT / 'runtime'

COMPANION_FILES = (
    (
        'Qwen4-35B-A3B-PLE-Q4.gguf',
        'Qwen4-35B-A3B-PLE-Q4.gguf',
        11520226288,
        '2d98fe1c307fa80497dfc5e10ac47afddee0154a210f420431fe51831cda2c60',
    ),
    (
        'Qwen4-35B-A3B-MTP.strata',
        'Qwen4-35B-A3B-MTP.strata',
        375226368,
        'a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2',
    ),
    (
        'tokenizer/tokenizer.json',
        'tokenizer/tokenizer.json',
        13305274,
        'acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e',
    ),
    (
        'tokenizer/tokenizer_config.json',
        'tokenizer/tokenizer_config.json',
        8645,
        '316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9',
    ),
    (
        'tokenizer/chat_template.jinja',
        'tokenizer/chat_template.jinja',
        11897,
        '33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0',
    ),
    (
        'tokenizer/generation_config.json',
        'tokenizer/generation_config.json',
        201,
        'fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc',
    ),
)

_workbench_stop = threading.Event()


def _emit(stage, **extra):
    print(f'[kaggle-strata] {stage} {json.dumps(extra, ensure_ascii=False)}', flush=True)


def _find_in_kaggle_input(candidates):
    input_root = Path('/kaggle/input')
    if not input_root.is_dir():
        return None
    for name in candidates:
        for hit in input_root.rglob(name):
            if hit.is_file():
                return hit
    return None


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while True:
            block = f.read(4 * 1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def _download_with_resume(client, urls, dest, expected_sha=None):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if not expected_sha or _sha256_file(dest) == expected_sha:
            return dest
        dest.unlink(missing_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    last_err = None
    for url in urls:
        for attempt in range(4):
            try:
                existing = part.stat().st_size if part.is_file() else 0
                headers = {'Accept': 'application/octet-stream'}
                if existing > 0:
                    headers['Range'] = f'bytes={existing}-'
                with client.get(url, headers=headers, stream=True, timeout=(30, 300), allow_redirects=True) as r:
                    if r.status_code == 416:
                        part.unlink(missing_ok=True)
                        continue
                    r.raise_for_status()
                    mode = 'ab' if (existing > 0 and r.status_code == 206) else 'wb'
                    with part.open(mode) as out:
                        for chunk in r.iter_content(2 * 1024 * 1024):
                            if chunk:
                                out.write(chunk)
                if expected_sha and _sha256_file(part) != expected_sha:
                    part.unlink(missing_ok=True)
                    raise RuntimeError(f'SHA256 mismatch for {dest.name}')
                part.replace(dest)
                return dest
            except Exception as exc:
                last_err = exc
                time.sleep(3)
    raise RuntimeError(f'Download failed for {dest.name}: {last_err}')


def _hf_urls(repo, rev, relpath):
    return [
        f'https://huggingface.co/{repo}/resolve/{rev}/{relpath}',
        f'https://hf-mirror.com/{repo}/resolve/{rev}/{relpath}',
    ]


def ensure_strata_runtime(client):
    binary = RUNTIME_DIR / 'strata-q4-lite'
    serve_py = RUNTIME_DIR / 'terminal/serve/server.py'
    if binary.is_file() and serve_py.is_file():
        return binary, serve_py

    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    _emit('downloading_strata_runtime', release=STRATA_RELEASE)
    bin_tar = _download_with_resume(client, [STRATA_BIN_URL], ROOT / 'strata-cuda12.tar.gz')
    stage = ROOT / '_bin_extract'
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bin_tar) as tar:
        tar.extractall(stage, filter='data')
    for item in stage.rglob('*'):
        if item.is_file() and (item.name == 'strata-q4-lite' or '.so' in item.name):
            dst = RUNTIME_DIR / item.name
            shutil.copy2(item, dst)
            if item.name == 'strata-q4-lite':
                dst.chmod(0o755)
    shutil.rmtree(stage, ignore_errors=True)
    bin_tar.unlink(missing_ok=True)

    # Extract lightweight terminal/ Python server wrapper from the matching release tarball
    src_tar = _download_with_resume(client, [STRATA_SRC_URL], ROOT / 'strata-src.tar.gz')
    with tarfile.open(src_tar) as tar:
        members = [m for m in tar.getmembers() if '/terminal/' in m.name]
        for m in members:
            rel = m.name.split('/terminal/', 1)[1]
            if not rel or '..' in rel.split('/'):
                continue
            target = RUNTIME_DIR / 'terminal' / rel
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src_f, target.open('wb') as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
    src_tar.unlink(missing_ok=True)

    if not binary.is_file() or not serve_py.is_file():
        raise RuntimeError('Strata CUDA runtime or terminal/serve/server.py missing after extract')
    return binary, serve_py


def ensure_cloudflared(client):
    existing = shutil.which('cloudflared')
    if existing:
        return Path(existing)
    target = Path('/tmp/cloudflared')
    if not target.is_file():
        _download_with_resume(
            client,
            ['https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'],
            target,
        )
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

    client = requests.Session()
    client.trust_env = False

    binary, serve_py = ensure_strata_runtime(client)
    cf_bin = ensure_cloudflared(client)

    repo = ARTIFACT.get('repository') or HF_REPO
    rev = ARTIFACT.get('revision') or HF_REV
    main_filename = ARTIFACT.get('filename') or 'Qwen4-35B-A3B-Balanced.strata'
    main_sha = ARTIFACT.get('sha256')

    # Prefer mounted private Kaggle Dataset (.strata) if present!
    mounted_main = _find_in_kaggle_input([main_filename])
    if not mounted_main:
        input_root = Path('/kaggle/input')
        if input_root.is_dir():
            mounted_main = next(
                (p for p in sorted(input_root.rglob('*.strata')) if p.is_file() and 'mtp' not in p.name.lower()),
                None,
            )
    if mounted_main:
        model_path = mounted_main
        _emit('using_mounted_dataset_model', path=str(model_path))
    else:
        _emit('downloading_strata_model', filename=main_filename)
        model_path = _download_with_resume(client, _hf_urls(repo, rev, main_filename), MODELS_DIR / main_filename, main_sha)

    resolved_companions = {}
    for remote_rel, local_rel, _size, sha in COMPANION_FILES:
        mounted = _find_in_kaggle_input([Path(remote_rel).name])
        if mounted:
            resolved_companions[local_rel] = mounted
        else:
            _emit('downloading_companion', filename=remote_rel)
            resolved_companions[local_rel] = _download_with_resume(
                client, _hf_urls(repo, rev, remote_rel), MODELS_DIR / local_rel, sha
            )

    ple_path = resolved_companions['Qwen4-35B-A3B-PLE-Q4.gguf']
    mtp_path = resolved_companions['Qwen4-35B-A3B-MTP.strata']
    tok_dir = resolved_companions['tokenizer/tokenizer.json'].parent
    print('MODEL_DOWNLOADED', flush=True)

    # Extract tokenizer pack if strata_tokenizer helper is available
    tools_dir = RUNTIME_DIR / 'terminal/tools'
    pack_dir = MODELS_DIR / 'tokenizer-pack'
    if (tools_dir / 'strata_tokenizer.py').is_file() and not (pack_dir / 'tokenizer/vocab.json').is_file():
        sys.path.insert(0, str(tools_dir))
        try:
            import strata_tokenizer
            strata_tokenizer.extract_hf(tok_dir, pack_dir, pre='qwen35')
            if (pack_dir / 'tokenizer/vocab.json').is_file():
                tok_dir = pack_dir / 'tokenizer'
        except Exception:
            pass

    engine_args = [
        '--model', str(model_path),
        '--ple-gguf', str(ple_path),
        '--mtp', str(mtp_path),
        '--spec', '2',
        '--max-ctx', str(CONTEXT),
        '--kv', 'int8',
        '--chunk', '1024',
        '--ple-io', 'ram',
    ]
    env_cfg = {
        'CUDA_VISIBLE_DEVICES': '0,1',
        'STRATA_QWEN4_PLE': 'Q4',
        'STRATA_PF_FUSED_SM75': '1',
    }
    run_cfg = {
        'arch': 'qwen4exp_q4_lite',
        'backend': 'cuda',
        'model_name': MODEL,
        'exe': str(binary),
        'tokenizer': str(tok_dir),
        'host': '127.0.0.1',
        'port': PORT,
        'api_key': '',
        'args': engine_args,
        'env': env_cfg,
    }
    cfg_path = ROOT / 'strata-kaggle.json'
    cfg_path.write_text(json.dumps(run_cfg, indent=2), encoding='utf8')

    env = os.environ.copy()
    env.update(env_cfg)
    ld_parts = [str(RUNTIME_DIR), '/usr/local/cuda/lib64', '/usr/local/cuda/targets/x86_64-linux/lib']
    if env.get('LD_LIBRARY_PATH'):
        ld_parts.append(env['LD_LIBRARY_PATH'])
    env['LD_LIBRARY_PATH'] = ':'.join(ld_parts)

    log_path = Path('/kaggle/working/strata-server.log')
    _emit('starting_strata_server', model=str(model_path.name), context=CONTEXT)
    with log_path.open('ab') as log:
        server_proc = subprocess.Popen(
            [sys.executable, str(serve_py), '--engine', 'strata', '--config', str(cfg_path), '--port', str(PORT)],
            cwd=str(serve_py.parents[1]),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        )

    base = f'http://127.0.0.1:{PORT}'
    for _ in range(240):
        if server_proc.poll() is not None:
            tail = log_path.read_text(errors='replace')[-1200:] if log_path.exists() else ''
            raise RuntimeError('Strata server exited early: ' + tail.strip()[-200:])
        try:
            r = client.get(base + '/v1/models', timeout=3)
            if r.ok:
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        raise RuntimeError('Strata server startup timeout on Kaggle')
    print('STRATA_SERVER_READY', flush=True)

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
            if path not in ['/v1/models', '/v1/chat/completions', '/v1/messages', '/v1/embeddings', '/health']:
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
            if tunnel.poll() is not None or server_proc.poll() is not None:
                raise RuntimeError('Service subprocess stopped')
            if _workbench_stop.wait(10):
                break
    finally:
        httpd.shutdown()
        tunnel.terminate()
        server_proc.terminate()


if __name__ == '__main__':
    main()
