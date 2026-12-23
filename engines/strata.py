"""Multi-platform Strata inference engine (CUDA & ROCm/HIP; Local / ModelScope / Radeon / Colab / Kaggle)."""
import json
from pathlib import Path
import re

DEFAULT_STRATA_RELEASE = 'v0.2.29'
DEFAULT_STRATA_CUDA_ASSET = 'strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz'
DEFAULT_STRATA_ROCM_ASSET = 'strata-q4-lite-0.1.77-linux-x86_64-rocm.tar.gz'

# Known Frontier MoE defaults when a curated or custom .strata repository is deployed.
STRATA_ARCH_RULES = (
    ('qwen4', 'qwen4exp_q4_lite'),
    ('qwen3.8-flash', 'qwen38_flash'),
    ('qwen38-flash', 'qwen38_flash'),
    ('deepseek-v4.1', 'deepseek_v41_flash'),
    ('hy4-flash', 'hy4_flash'),
)


def detect_strata_arch(repository: str = '', filename: str = '', explicit_arch: str = '') -> str:
    if explicit_arch and re.fullmatch(r'[A-Za-z0-9_.-]{2,64}', explicit_arch.strip()):
        return explicit_arch.strip()
    hay = f'{repository} {filename}'.lower()
    for token, arch in STRATA_ARCH_RULES:
        if token in hay:
            return arch
    return 'auto'


def resolve_strata_release(config=None) -> str:
    cfg = config if isinstance(config, dict) else {}
    rv = cfg.get('runtime_versions') if isinstance(cfg.get('runtime_versions'), dict) else {}
    raw = str(rv.get('strata_release') or '').strip()
    if raw and re.fullmatch(r'v?[A-Za-z0-9._-]{2,40}', raw):
        return raw
    return DEFAULT_STRATA_RELEASE


_REMOTE_STRATA_WORKER = r'''"""Self-contained multi-platform Strata inference worker (CUDA / ROCm HIP; OpenAI /v1 server)."""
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
from model_artifacts import ensure_artifact_bundle, warmup_openai_endpoint

ROOT = Path(__file__).resolve().parent
STRATA_RELEASE = '__STRATA_RELEASE__'
BACKEND = '__BACKEND__'
ARCH = '__ARCH__'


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


def _download_urls(client, urls, dest, save, stage='downloading_strata_runtime'):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    part = dest.with_suffix(dest.suffix + '.part')
    last_err = None
    for url in urls:
        try:
            save(stage, source=url.split('/')[2] if '://' in url else url)
            with client.get(url, stream=True, timeout=(30, 300), allow_redirects=True) as r:
                r.raise_for_status()
                with part.open('wb') as out:
                    for chunk in r.iter_content(2 * 1024 * 1024):
                        if chunk:
                            out.write(chunk)
            part.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f'Failed to download {dest.name}: {last_err}')


def _detect_backend():
    if BACKEND in {'cuda', 'rocm'}:
        return BACKEND
    if Path('/opt/rocm/bin/rocminfo').is_file():
        return 'rocm'
    return 'cuda'


def ensure_strata_runtime(client, save, release_tag, backend):
    cache_root = ROOT.parent / 'ai-workbench-cache' / f'strata-{backend}-{release_tag}'
    runtime = ROOT / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    binary = runtime / 'strata-q4-lite'
    serve_py = runtime / 'terminal/serve/server.py'
    if binary.is_file() and serve_py.is_file():
        return binary, serve_py
    if (cache_root / 'strata-q4-lite').is_file() and (cache_root / 'terminal/serve/server.py').is_file():
        shutil.copytree(cache_root, runtime, dirs_exist_ok=True)
        binary.chmod(0o755)
        return binary, serve_py

    asset = '__ROCM_ASSET__' if backend == 'rocm' else '__CUDA_ASSET__'
    gh_bin = f'https://github.com/Niko1221/Strata/releases/download/{release_tag}/{asset}'
    gh_src = f'https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/{release_tag}'
    bin_urls = [gh_bin, 'https://gh-proxy.com/' + gh_bin, 'https://ghfast.top/' + gh_bin]
    src_urls = [gh_src, 'https://gh-proxy.com/' + gh_src, 'https://ghfast.top/' + gh_src]

    bin_tar = _download_urls(client, bin_urls, ROOT / f'strata-{backend}.tar.gz', save)
    stage = ROOT / '_strata_stage'
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bin_tar) as tar:
        tar.extractall(stage, filter='data')
    for item in stage.rglob('*'):
        if item.is_file() and (item.name in {'strata-q4-lite', 'strata'} or '.so' in item.name):
            dst = runtime / item.name
            shutil.copy2(item, dst)
            if item.name in {'strata-q4-lite', 'strata'}:
                dst.chmod(0o755)
                if item.name == 'strata' and not binary.exists():
                    shutil.copy2(dst, binary)
                    binary.chmod(0o755)
    shutil.rmtree(stage, ignore_errors=True)
    bin_tar.unlink(missing_ok=True)

    src_tar = _download_urls(client, src_urls, ROOT / 'strata-src.tar.gz', save)
    with tarfile.open(src_tar) as tar:
        for m in tar.getmembers():
            if '/terminal/' not in m.name:
                continue
            rel = m.name.split('/terminal/', 1)[1]
            if not rel or '..' in rel.split('/'):
                continue
            target = runtime / 'terminal' / rel
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src_f, target.open('wb') as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
    src_tar.unlink(missing_ok=True)

    if not binary.is_file() or not serve_py.is_file():
        raise RuntimeError(f'Strata {backend} runtime or terminal/serve/server.py missing after extract')
    try:
        cache_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(runtime, cache_root, dirs_exist_ok=True)
    except OSError:
        pass
    return binary, serve_py


def _ensure_companions(client, cfg, weight_dir, hub_tokens, save):
    """Download declared companion files (PLE, MTP, tokenizer) from the model repository."""
    companions = cfg.get('companions') or (cfg.get('artifact') or {}).get('companions') or []
    resolved = {}
    repo = cfg['artifact']['repository']
    rev = cfg['artifact']['revision']
    plat = cfg['artifact'].get('source_platform')
    for item in companions:
        if not isinstance(item, dict) or not item.get('filename'):
            continue
        art = {
            'repository': item.get('repository') or repo,
            'revision': item.get('revision') or rev,
            'filename': item['filename'],
            'bytes': int(item['bytes']),
            'sha256': item['sha256'],
        }
        if plat:
            art['source_platform'] = plat
        resolved[item['filename']] = ensure_artifact_bundle(
            client, _attach_hub_tokens(art, hub_tokens), weight_dir, save,
        )
    return resolved


def main():
    cfg = json.loads((ROOT / 'deployment.json').read_text(encoding='utf8'))
    lock = (ROOT / 'worker.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return

    client = requests.Session()
    client.trust_env = False
    ext_client = requests.Session()
    process = None

    def save(stage, **kwargs):
        p = ROOT / 'status.tmp'
        p.write_text(json.dumps(dict(stage=stage, model=cfg['alias'], engine='strata', **kwargs), ensure_ascii=False), encoding='utf8')
        p.replace(ROOT / 'status.json')
        print(stage, flush=True)

    try:
        save('checking')
        backend = _detect_backend()
        release_tag = str(cfg.get('strata_release') or STRATA_RELEASE)
        port = int(cfg['remote_port'])
        with socket.socket() as probe:
            occupied = probe.connect_ex(('127.0.0.1', port)) == 0
        if occupied:
            key = (ROOT / 'api-key').read_text(encoding='utf8').strip() if (ROOT / 'api-key').is_file() else ''
            r = client.get(f'http://127.0.0.1:{port}/v1/models', headers={'Authorization': 'Bearer ' + key} if key else {}, timeout=10)
            if r.ok and cfg['alias'] in [x.get('id') for x in r.json().get('data', [])]:
                save('ready', backend=backend)
                return
            raise RuntimeError('Selected port belongs to another process; it was preserved')

        weight_dir = Path(cfg.get('weight_dir') or (ROOT / 'weights'))
        weight_dir.mkdir(parents=True, exist_ok=True)
        hub_tokens = _load_hub_tokens()
        binary, serve_py = ensure_strata_runtime(ext_client, save, release_tag, backend)
        save('downloading_model')
        model_path = ensure_artifact_bundle(ext_client, _attach_hub_tokens(cfg['artifact'], hub_tokens), weight_dir, save)
        companions = _ensure_companions(ext_client, cfg, weight_dir, hub_tokens, save)

        ple_path = next((p for name, p in companions.items() if 'ple' in name.lower()), None)
        mtp_path = next((p for name, p in companions.items() if 'mtp' in name.lower()), None)
        tok_file = next((p for name, p in companions.items() if name.endswith('tokenizer.json')), None)
        tok_dir = tok_file.parent if tok_file else weight_dir

        keyfile = ROOT / 'api-key'
        if not keyfile.exists():
            keyfile.write_text('sk-' + secrets.token_urlsafe(32), encoding='utf8')
        keyfile.chmod(0o600)
        api_key = keyfile.read_text(encoding='utf8').strip()

        engine_args = ['--model', str(model_path), '--max-ctx', str(cfg['context']), '--kv', 'int8', '--chunk', '1024']
        if ple_path:
            engine_args.extend(['--ple-gguf', str(ple_path), '--ple-io', 'ram'])
        if mtp_path:
            engine_args.extend(['--mtp', str(mtp_path), '--spec', '2'])

        run_cfg = {
            'arch': str(cfg.get('strata_arch') or ARCH),
            'backend': backend,
            'model_name': cfg['alias'],
            'exe': str(binary),
            'tokenizer': str(tok_dir),
            'host': '127.0.0.1',
            'port': port,
            'api_key': api_key,
            'args': engine_args,
            'env': {'HIP_VISIBLE_DEVICES': '0'} if backend == 'rocm' else {},
        }
        cfg_path = ROOT / 'strata-runtime.json'
        cfg_path.write_text(json.dumps(run_cfg, indent=2), encoding='utf8')

        env = os.environ.copy()
        ld_parts = [str(binary.parent)]
        if backend == 'rocm':
            ld_parts.extend(['/opt/rocm/lib', '/opt/rocm/lib64'])
            env['HIP_VISIBLE_DEVICES'] = '0'
        else:
            ld_parts.extend(['/usr/local/cuda/lib64', '/usr/local/cuda/targets/x86_64-linux/lib'])
        if env.get('LD_LIBRARY_PATH'):
            ld_parts.append(env['LD_LIBRARY_PATH'])
        env['LD_LIBRARY_PATH'] = ':'.join(ld_parts)

        save('loading_model', backend=backend, context_length=cfg['context'])
        log_path = ROOT / 'server.log'
        with log_path.open('ab') as log:
            process = subprocess.Popen(
                [sys.executable, str(serve_py), '--engine', 'strata', '--config', str(cfg_path), '--port', str(port)],
                cwd=str(serve_py.parents[1]),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        (ROOT / 'server.pid').write_text(str(process.pid), encoding='utf8')

        base = f'http://127.0.0.1:{port}'
        for _ in range(240):
            if process.poll() is not None:
                tail = log_path.read_text(errors='replace')[-800:] if log_path.exists() else ''
                raise RuntimeError('Strata server exited early: ' + tail.strip()[-180:])
            try:
                r = client.get(base + '/v1/models', headers={'Authorization': 'Bearer ' + api_key}, timeout=3)
                if r.ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise RuntimeError('Strata server startup timeout')

        warmup = warmup_openai_endpoint(client, base, api_key, cfg['alias'], timeout=45)
        save('ready', backend=backend, actual_context=cfg['context'], warmup=warmup)
    except Exception as exc:
        if process is not None and process.poll() is None:
            process.terminate()
        save('failed', error=str(exc)[:250])
        raise SystemExit(1)
    finally:
        client.close()
        ext_client.close()


if __name__ == '__main__':
    main()
'''


def build_strata_worker_source(*, release: str = DEFAULT_STRATA_RELEASE, backend: str = 'auto', arch: str = 'auto') -> str:
    """Render a self-contained multi-platform Strata worker script."""
    src = _REMOTE_STRATA_WORKER
    src = src.replace('__STRATA_RELEASE__', release)
    src = src.replace('__BACKEND__', backend)
    src = src.replace('__ARCH__', arch)
    src = src.replace('__CUDA_ASSET__', DEFAULT_STRATA_CUDA_ASSET)
    src = src.replace('__ROCM_ASSET__', DEFAULT_STRATA_ROCM_ASSET)
    return src
