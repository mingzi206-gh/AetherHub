"""Pinned GGUF / HIP deployment in a distinct, owned ModelScope directory."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time

import requests
from model_artifacts import ensure_artifact_bundle

ROOT = Path(__file__).resolve().parent
SOURCE_SHA = '7d644b7ad3f9138435d82ae1b2b3d7f39879999dbacc51b4cdd79b40b221231b'
MODERN_LLAMA_TAG = 'b13509'


def _resolved_llama_tag(cfg=None):
    raw = str((cfg or {}).get('llama_tag') or '').strip()
    return raw if raw and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{1,47}', raw) else MODERN_LLAMA_TAG


def _needs_modern_llama(cfg):
    return True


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


def engine(client, save, cfg=None):
    runtime = ROOT / 'runtime'
    runtime.mkdir(exist_ok=True)
    binary = runtime / 'llama-server'
    modern = _needs_modern_llama(cfg or {})
    tag = _resolved_llama_tag(cfg or {})
    receipt = runtime / 'engine-tag.txt'
    if binary.is_file() and (not modern or (receipt.is_file() and receipt.read_text(encoding='utf8').strip() == tag)):
        return binary
    if modern:
        cache_dir = ROOT.parent / 'ai-workbench-cache' / f'llama-hip-{tag}'
        if (cache_dir / 'llama-server').is_file():
            for p in cache_dir.iterdir():
                if p.is_file():
                    shutil.copy2(p, runtime / p.name)
            receipt.write_text(tag, encoding='utf8')
            return binary
    else:
        legacy = Path('/mnt/workspace/qwen38-hauhau-download')
        legacy_receipt = legacy / 'service-status.json'
        if legacy_receipt.is_file() and json.loads(legacy_receipt.read_text()).get('source_commit') == '8954f1948' and (legacy / 'runtime/llama-server').is_file():
            for p in (legacy / 'runtime').iterdir():
                if p.is_file():
                    shutil.copy2(p, runtime / p.name)
            return binary
    save('downloading_engine_source')
    ref = tag if modern else '8954f1948'
    archive = ROOT / f'llama.cpp-{ref}.tar.gz'
    if not archive.exists():
        base_url = f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{ref}'
        urls = [base_url, 'https://gh-proxy.com/' + base_url, 'https://ghfast.top/' + base_url] if modern else [base_url]
        last_err = None
        for url in urls:
            try:
                with client.get(url, stream=True, timeout=(30, 180)) as r:
                    r.raise_for_status()
                    length = r.headers.get('Content-Length', '')
                    total = int(length) if length.isdecimal() and not r.headers.get('Content-Encoding') else None
                    received = 0
                    last = 0
                    with archive.with_suffix('.part').open('wb') as output:
                        for block in r.iter_content(1024 * 1024):
                            output.write(block)
                            received += len(block)
                            if time.monotonic() - last >= 5:
                                save('downloading_engine_source', written_bytes=received, total_bytes=total)
                                last = time.monotonic()
                archive.with_suffix('.part').replace(archive)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f'Failed to download llama.cpp {ref}: {last_err}')
    if not modern:
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA:
                raise RuntimeError('HIP engine source SHA256 mismatch; preserved for inspection')
    if not shutil.which('cmake') or not shutil.which('ninja'):
        subprocess.run([sys.executable, '-m', 'pip', 'install', 'cmake', 'ninja'], check=True, timeout=300)
    work = ROOT / 'build-source'
    work.mkdir(exist_ok=True)
    with tarfile.open(archive) as source:
        source.extractall(work, filter='data')
    source = next(p for p in work.iterdir() if (p / 'CMakeLists.txt').is_file())
    build = ROOT / 'build'
    env = os.environ.copy()
    env.update(ROCM_PATH='/opt/rocm', HIP_PATH='/opt/rocm', HIPCXX='/opt/rocm/llvm/bin/clang',
               PATH='/opt/rocm/bin:/opt/rocm/llvm/bin:' + env.get('PATH', ''))
    save('compiling_hip_engine')
    cmake_flags = [
        'cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release', '-DGGML_HIP=ON', '-DGPU_TARGETS=gfx942',
        '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_OPENSSL=OFF',
    ]
    if modern:
        cmake_flags.extend(['-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_WEBUI=OFF'])
    else:
        cmake_flags.extend(['-DLLAMA_BUILD_APP=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_BUILD_UI=OFF'])
    subprocess.run(cmake_flags, check=True, env=env, timeout=300)
    subprocess.run(['cmake', '--build', str(build), '--target', 'llama-server', '-j', '16'],
                   check=True, env=env, timeout=1800)
    cache_dir = (ROOT.parent / 'ai-workbench-cache' / f'llama-hip-{tag}') if modern else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    for p in (build / 'bin').iterdir():
        if p.name == 'llama-server' or '.so' in p.name:
            shutil.copy2(p, runtime / p.name)
            if cache_dir is not None:
                shutil.copy2(p, cache_dir / p.name)
    if modern:
        receipt.write_text(tag, encoding='utf8')
    return binary


def main():
    cfg = json.loads((ROOT / 'deployment.json').read_text())
    lock = (ROOT / 'worker.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    client = requests.Session()
    client.trust_env = False
    process = None
    def save(stage, **kwargs):
        p = ROOT / 'status.tmp'
        p.write_text(json.dumps(dict(stage=stage, model=cfg['alias'], **kwargs)))
        p.replace(ROOT / 'status.json')
        print(stage, flush=True)
    try:
        save('checking')
        raw = subprocess.check_output(['/opt/rocm/bin/rocminfo'], text=True, timeout=30)
        if 'gfx942' not in set(re.findall(r'gfx[0-9a-f]+', raw)):
            raise RuntimeError('This HIP runtime requires gfx942; no model was downloaded')
        with socket.socket() as probe:
            occupied = probe.connect_ex(('127.0.0.1', cfg['remote_port'])) == 0
        if occupied:
            pidfile = ROOT / 'server.pid'
            cmd = Path('/proc') / pidfile.read_text().strip() / 'cmdline' if pidfile.exists() else None
            if not cmd or not cmd.exists() or str(ROOT / 'runtime/llama-server').encode() not in cmd.read_bytes():
                raise RuntimeError('Selected port belongs to another process; it was preserved')
            key = (ROOT / 'api-key').read_text().strip()
            base = 'http://127.0.0.1:' + str(cfg['remote_port'])
            r = client.get(base + '/v1/models', headers={'Authorization': 'Bearer ' + key}, timeout=15)
            r.raise_for_status()
            if cfg['alias'] not in [x['id'] for x in r.json().get('data', [])]:
                raise RuntimeError('Owned port serves a different model')
            save('ready')
            return
        free = []
        for p in Path('/sys/class/drm').glob('card*/device/mem_info_vram_total'):
            used = p.with_name('mem_info_vram_used')
            if used.exists():
                free.append(int(p.read_text()) - int(used.read_text()))
        if max(free, default=0) < (cfg['min_vram_gib'] + 1) * 1024**3:
            raise RuntimeError('Insufficient free GPU memory; existing services were preserved')
        hub_tokens = _load_hub_tokens()
        mmproj_art = cfg['artifact'].get('mmproj')
        has_mmproj = isinstance(mmproj_art, dict) and mmproj_art.get('filename') and mmproj_art.get('sha256')
        mmproj_bytes = int(mmproj_art.get('bytes') or 0) if has_mmproj else 0
        if shutil.disk_usage(ROOT).free < cfg['artifact']['bytes'] + mmproj_bytes + 5 * 1024**3:
            raise RuntimeError('Insufficient persistent disk space')
        model = ensure_artifact_bundle(client, _attach_hub_tokens(cfg['artifact'], hub_tokens), ROOT / 'weights', save)
        mmproj_path = None
        if has_mmproj:
            save('downloading_mmproj')
            mmproj_path = ensure_artifact_bundle(client, _attach_hub_tokens(mmproj_art, hub_tokens), ROOT / 'weights', save)
        binary = engine(client, save, cfg)
        keyfile = ROOT / 'api-key'
        if not keyfile.exists():
            keyfile.write_text('sk-' + secrets.token_urlsafe(32))
        keyfile.chmod(0o600)
        task_mode = str(cfg.get('task') or (cfg.get('artifact') or {}).get('task') or 'chat').strip().lower()
        args = [
            str(binary), '--model', str(model), '--alias', cfg['alias'], '-ngl', 'all',
            '-c', str(cfg['context']), '-ctk', 'q8_0', '-ctv', 'q8_0', '-np', '1',
            '-b', '2048', '-ub', '512', '--flash-attn', 'on',
            '--host', '127.0.0.1', '--port', str(cfg['remote_port']),
            '--api-key-file', str(keyfile),
        ]
        if task_mode == 'embedding':
            args.append('--embedding')
        elif task_mode == 'rerank':
            args.extend(['--reranking', '--pooling', 'rank'])
        else:
            args.append('--jinja')
            if mmproj_path is not None:
                args.extend(['--mmproj', str(mmproj_path), '--image-max-tokens', '4096'])
        env = os.environ.copy()
        env.update(LD_LIBRARY_PATH=str(binary.parent) + ':/opt/rocm/lib:/opt/rocm/lib64:' + env.get('LD_LIBRARY_PATH', ''), HIP_VISIBLE_DEVICES='0')
        save('loading_model')
        with (ROOT / 'server.log').open('ab') as log:
            process = subprocess.Popen(args, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        (ROOT / 'server.pid').write_text(str(process.pid))
        for _ in range(240):
            if process.poll() is not None:
                raise RuntimeError('Selected model failed to load; inspect server.log')
            try:
                if client.get('http://127.0.0.1:' + str(cfg['remote_port']) + '/health', timeout=3).ok:
                    save('ready')
                    return
            except requests.RequestException:
                pass
            time.sleep(2)
        raise RuntimeError('Selected model startup timeout')
    except Exception as e:
        if process is not None and process.poll() is None:
            process.terminate()
        save('failed', error=str(e)[:250] if isinstance(e, RuntimeError) else type(e).__name__)
        raise SystemExit(1)
    finally:
        client.close()


if __name__ == '__main__':
    main()
