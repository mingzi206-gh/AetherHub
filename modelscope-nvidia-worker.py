"""ModelScope NVIDIA language worker: modern llama.cpp CUDA for GGUF manifests, pinned Ollama for legacy."""
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time

import requests

from runtime_download import obtain_runtime

ROOT = Path('/mnt/workspace/ai-workbench-language-nvidia')
MODEL = 'huihui_ai/Qwen3.8-abliterated:27b'
CONTEXT = 32768
PORT = 18082
ASSET = 'https://api.github.com/repos/ollama/ollama/releases/assets/715495290'
ASSET_BYTES = 1543547172
ASSET_SHA = '628c018404a4206493efd38e46251c154ede5141b8b8dc85c659b3b027c47379'
ARTIFACT = None
MIN_MIB = 21000
DEVICE_UUIDS = set()
LLAMA_TAG = 'b13509'
TASK = 'chat'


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


def port_open(port):
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(('127.0.0.1', port)) == 0


def validate_capacity(cards, comfy_running, already_loaded=False):
    capacity = sum if DEVICE_UUIDS else max
    if not cards or capacity(c['total_mib'] for c in cards) < (22000 if ARTIFACT is None else MIN_MIB):
        raise RuntimeError('Expected an NVIDIA GPU with at least 22GiB usable VRAM')
    if comfy_running and ARTIFACT is None:
        raise RuntimeError('ComfyUI is running on the shared 24GB GPU; stop it manually or choose another language GPU')
    if not already_loaded and capacity(c['free_mib'] for c in cards) < MIN_MIB:
        raise RuntimeError('The shared 24GB GPU has insufficient free VRAM; existing workloads were left running')


def inspect_resources():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=uuid,name,memory.total,memory.free',
                                   '--format=csv,noheader,nounits'], text=True, timeout=15)
    cards = []
    for line in raw.strip().splitlines():
        gpu, description = line.split(',', 1)
        if DEVICE_UUIDS and gpu.strip() not in DEVICE_UUIDS:
            continue
        name, total, free = description.rsplit(',', 2)
        cards.append({'name': name.strip(), 'total_mib': int(total), 'free_mib': int(free)})
    client = requests.Session()
    client.trust_env = False
    loaded = None
    server_running = port_open(PORT)
    if server_running:
        pid_file = ROOT / 'server.pid'
        command = Path('/proc') / pid_file.read_text().strip() / 'cmdline' if pid_file.exists() else None
        if ARTIFACT is not None:
            if not command or not command.exists() or b'llama-server' not in command.read_bytes():
                raise RuntimeError(f'Port {PORT} is occupied by another process; it was left running')
            keyfile = ROOT / 'api-key'
            headers = {'Authorization': 'Bearer ' + keyfile.read_text().strip()} if keyfile.exists() else {}
            r = client.get(f'http://127.0.0.1:{PORT}/v1/models', headers=headers, timeout=10)
            r.raise_for_status()
            ids = [m.get('id') for m in r.json().get('data', [])]
            if MODEL in ids:
                loaded = {'model': MODEL, 'context_length': CONTEXT, 'engine': 'llama.cpp'}
        else:
            if not command or not command.exists() or str(ROOT / 'runtime/bin/ollama').encode() not in command.read_bytes():
                raise RuntimeError('Port 18082 is occupied by another process; it was left running')
            r = client.get(f'http://127.0.0.1:{PORT}/api/ps', timeout=10)
            r.raise_for_status()
            loaded = next((m for m in r.json().get('models', []) if m.get('model') == MODEL
                           and m.get('context_length') == CONTEXT), None)
            if loaded and loaded.get('size_vram', 0) < loaded.get('size', 1) * .95:
                raise RuntimeError('The owned model is not fully GPU resident; inspect its log before retrying')
    validate_capacity(cards, port_open(8188), bool(loaded))
    return {'cards': cards, 'already_loaded': bool(loaded), 'server_running': server_running, 'model': loaded}


def _llama_env(runtime_dir):
    env = os.environ.copy()
    ld_parts = [str(runtime_dir), '/usr/local/cuda/lib64', '/usr/local/cuda/targets/x86_64-linux/lib']
    if env.get('LD_LIBRARY_PATH'):
        ld_parts.append(env['LD_LIBRARY_PATH'])
    env['LD_LIBRARY_PATH'] = ':'.join(ld_parts)
    if DEVICE_UUIDS:
        env['CUDA_VISIBLE_DEVICES'] = ','.join(sorted(DEVICE_UUIDS))
    return env


def _llama_binary_works(binary):
    if not binary.is_file():
        return False
    try:
        res = subprocess.run([str(binary), '--version'], capture_output=True, text=True,
                             env=_llama_env(binary.parent), timeout=15)
        return res.returncode == 0
    except Exception:
        return False


def _download_with_mirrors(client, urls, dest, save, stage):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')
    last_err = None
    for url in urls:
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
                        received += len(block)
                        if time.monotonic() - last >= 5:
                            save(stage, written_bytes=received, total_bytes=total)
                            last = time.monotonic()
            part.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
    raise RuntimeError(f'Failed to download {dest.name}: {last_err}')


def _copy_llama_dir(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in Path(src_dir).rglob('*'):
        if item.is_file() and (item.name == 'llama-server' or '.so' in item.name):
            target = dst_dir / item.name
            if not target.exists():
                shutil.copy2(item, target)
            if item.name == 'llama-server':
                target.chmod(0o755)


def ensure_cuda_llama_server(client, save):
    """Obtain a working modern CUDA llama-server (prebuilt CUDA 12.8 with auto source-build fallback)."""
    runtime = ROOT / 'runtime'
    binary = runtime / 'llama-server'
    if _llama_binary_works(binary):
        return binary

    cache_dir = ROOT.parent / 'ai-workbench-cache' / f'llama-cuda-{LLAMA_TAG}'
    if _llama_binary_works(cache_dir / 'llama-server'):
        _copy_llama_dir(cache_dir, runtime)
        if _llama_binary_works(binary):
            return binary

    cache_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = cache_dir / '_extract'
    if stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Tier 1: Fast prebuilt Ubuntu CUDA 12.8 x64 binaries + cudart
    prebuilt_ok = False
    try:
        save('downloading_runtime')
        for asset_name in (
            f'llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
            f'cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz',
        ):
            gh = f'https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/{asset_name}'
            archive = _download_with_mirrors(
                client,
                [gh, 'https://gh-proxy.com/' + gh, 'https://ghfast.top/' + gh],
                cache_dir / asset_name,
                save,
                'downloading_runtime',
            )
            with tarfile.open(archive) as tar:
                tar.extractall(stage_dir, filter='data')
            try:
                archive.unlink()
            except OSError:
                pass
        _copy_llama_dir(stage_dir, cache_dir)
        shutil.rmtree(stage_dir, ignore_errors=True)
        if _llama_binary_works(cache_dir / 'llama-server'):
            prebuilt_ok = True
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)

    # Tier 2: Compile from llama.cpp source with local nvcc (handles glibc 2.35 / Ubuntu 22.04 seamlessly)
    if not prebuilt_ok:
        save('downloading_engine_source')
        src_url = f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMA_TAG}'
        src_archive = _download_with_mirrors(
            client,
            [src_url, 'https://gh-proxy.com/' + src_url, 'https://ghfast.top/' + src_url],
            cache_dir / f'llama.cpp-{LLAMA_TAG}.tar.gz',
            save,
            'downloading_engine_source',
        )
        if not shutil.which('cmake') or not shutil.which('ninja'):
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'cmake', 'ninja'], check=True, timeout=300)
        work = Path('/tmp') / f'llama-cuda-build-{LLAMA_TAG}'
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True, exist_ok=True)
        with tarfile.open(src_archive) as tar:
            tar.extractall(work, filter='data')
        src_dir = next(p for p in work.iterdir() if (p / 'CMakeLists.txt').is_file())
        build_dir = work / 'build'
        # Detect local GPU compute capability (e.g. 8.6 -> 86) for fast targeted CUDA build
        cuda_arch = 'native'
        try:
            cap = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], text=True, timeout=10
            ).strip().splitlines()[0].strip().replace('.', '')
            if cap.isdigit():
                cuda_arch = cap
        except Exception:
            pass
        save('compiling_cuda_engine')
        env = os.environ.copy()
        env['PATH'] = '/usr/local/cuda/bin:' + env.get('PATH', '')
        cmake_cmd = [
            'cmake', '-S', str(src_dir), '-B', str(build_dir), '-G', 'Ninja',
            '-DCMAKE_BUILD_TYPE=Release', '-DGGML_CUDA=ON',
            f'-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}',
            '-DLLAMA_CURL=OFF', '-DLLAMA_OPENSSL=OFF',
            '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF',
            '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_WEBUI=OFF',
        ]
        subprocess.run(cmake_cmd, check=True, env=env, timeout=300)
        jobs = str(max(2, min(8, os.cpu_count() or 4)))
        subprocess.run(['cmake', '--build', str(build_dir), '--target', 'llama-server', '-j', jobs],
                       check=True, env=env, timeout=1800)
        _copy_llama_dir(build_dir / 'bin', cache_dir)
        shutil.rmtree(work, ignore_errors=True)
        try:
            src_archive.unlink()
        except OSError:
            pass

    _copy_llama_dir(cache_dir, runtime)
    if not _llama_binary_works(binary):
        raise RuntimeError('CUDA llama-server failed self-check after installation')
    return binary


def build_llama_cuda_args(binary, model_path, keyfile, cards, mmproj_path=None):
    """Build llama-server CLI args with automatic hybrid GPU+RAM offload for large/MoE models."""
    task_mode = str(TASK or (ARTIFACT or {}).get('task') or 'chat').strip().lower()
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
    total_vram_mib = (sum if DEVICE_UUIDS else max)(c['total_mib'] for c in cards) if cards else 24000
    artifact_bytes = int((ARTIFACT or {}).get('bytes') or 0)
    mmproj_art = (ARTIFACT or {}).get('mmproj')
    mmproj_bytes = int(mmproj_art.get('bytes') or 0) if (mmproj_path is not None and isinstance(mmproj_art, dict)) else 0
    needs_hybrid = (artifact_bytes + mmproj_bytes) > int(total_vram_mib * 1024 * 1024 * 0.82)
    if needs_hybrid:
        help_text = ''
        try:
            help_text = subprocess.run([str(binary), '--help'], capture_output=True, text=True,
                                       env=_llama_env(binary.parent), timeout=15).stdout
        except Exception:
            pass
        if '--fit' in help_text:
            args.extend(['--fit', 'on', '--fit-target', '1536'])
            if '--fit-ctx' in help_text:
                args.extend(['--fit-ctx', str(CONTEXT)])
        else:
            args.extend(['-ot', '.ffn_.*_exps.=CPU,.per_layer.*=CPU'])
    return args


def _run_llama_cuda(client, resources, save):
    """Download/verify single or multi-shard GGUF and launch modern CUDA llama-server."""
    from model_artifacts import (
        build_oom_fallback_plans,
        ensure_artifact_bundle,
        is_oom_log,
        warmup_openai_endpoint,
    )

    weights_root = ROOT / 'weights'
    hub_tokens = _load_hub_tokens()
    mmproj_art = ARTIFACT.get('mmproj')
    has_mmproj = isinstance(mmproj_art, dict) and mmproj_art.get('filename') and mmproj_art.get('sha256')
    mmproj_bytes = int(mmproj_art.get('bytes') or 0) if has_mmproj else 0
    have = sum(p.stat().st_size for p in weights_root.rglob('*') if p.is_file()) if weights_root.exists() else 0
    needed = max(0, ARTIFACT['bytes'] + mmproj_bytes - have) + 2 * 1024**3
    if shutil.disk_usage(ROOT).free < needed:
        raise RuntimeError('Insufficient persistent disk space for the GGUF model')

    binary = ensure_cuda_llama_server(client, save)
    save('downloading_model')
    model_path = ensure_artifact_bundle(client, _attach_hub_tokens(ARTIFACT, hub_tokens), weights_root, save)
    mmproj_path = None
    if has_mmproj:
        save('downloading_mmproj')
        mmproj_path = ensure_artifact_bundle(client, _attach_hub_tokens(mmproj_art, hub_tokens), weights_root, save)

    keyfile = ROOT / 'api-key'
    if not keyfile.exists():
        keyfile.write_text('sk-' + secrets.token_urlsafe(32))
    keyfile.chmod(0o600)
    api_key = keyfile.read_text().strip()

    process = None
    base = f'http://127.0.0.1:{PORT}'
    actual_context = CONTEXT
    fallback_note = ''
    task_mode = str(TASK or (ARTIFACT or {}).get('task') or 'chat').strip().lower()
    if not resources['server_running']:
        args = build_llama_cuda_args(binary, model_path, keyfile, resources['cards'], mmproj_path=mmproj_path)
        help_text = ''
        try:
            help_text = subprocess.run([str(binary), '--help'], capture_output=True, text=True,
                                       env=_llama_env(binary.parent), timeout=15).stdout
        except Exception:
            pass
        plans = build_oom_fallback_plans(args, CONTEXT, supports_fit='--fit' in help_text)
        log_path = ROOT / 'server.log'
        ready_ok = False
        for plan_idx, (plan_args, plan_ctx, plan_note) in enumerate(plans):
            log_offset = log_path.stat().st_size if log_path.exists() else 0
            save('loading_model', fallback_note=plan_note or None, context_length=plan_ctx)
            with log_path.open('ab') as log:
                process = subprocess.Popen(
                    plan_args, env=_llama_env(binary.parent),
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                )
            (ROOT / 'server.pid').write_text(str(process.pid))
            exited_oom = False
            for _ in range(300):
                if process is not None and process.poll() is not None:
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
                        'CUDA llama-server exited during model load'
                        + (f': {last_line[:160]}' if last_line else '; inspect server.log')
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
                if process is not None and process.poll() is None:
                    process.terminate()
                raise RuntimeError('CUDA llama-server startup timeout')
        if not ready_ok:
            raise RuntimeError('CUDA llama-server failed after OOM fallback; inspect server.log')
    else:
        for _ in range(60):
            try:
                if client.get(base + '/health', timeout=3).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise RuntimeError('CUDA llama-server startup timeout')

    headers = {'Authorization': 'Bearer ' + api_key}
    if task_mode == 'embedding':
        response = client.post(
            base + '/v1/embeddings',
            headers=headers,
            json={'model': MODEL, 'input': 'test'},
            timeout=120,
        )
        response.raise_for_status()
        if not (response.json().get('data') or []):
            raise RuntimeError('Embedding model did not return vectors')
    elif task_mode == 'rerank':
        response = client.post(
            base + '/v1/rerank',
            headers=headers,
            json={'model': MODEL, 'query': 'test', 'documents': ['hello', 'world']},
            timeout=120,
        )
        response.raise_for_status()
    else:
        is_glimmer = 'glimmer' in str(MODEL or '').lower()
        base_probe = {
            'model': MODEL,
            'stream': False,
            'max_tokens': 256 if is_glimmer else 128,
            'temperature': 0,
            'messages': [{'role': 'user', 'content': '17乘19是多少？只回答数字。'}],
        }
        first_probe = dict(
            base_probe,
            chat_template_kwargs={'reasoning_effort': 'low'} if is_glimmer else {'enable_thinking': False},
        )
        response = client.post(base + '/v1/chat/completions', headers=headers, json=first_probe, timeout=300)
        if response.status_code in {400, 422, 500}:
            response = client.post(base + '/v1/chat/completions', headers=headers, json=base_probe, timeout=300)
        response.raise_for_status()
        msg = response.json()['choices'][0]['message']
        reply = ((msg.get('content') or '') + ' ' + (msg.get('reasoning_content') or '')).strip()
        if '323' not in reply and not reply:
            raise RuntimeError('Model did not return a valid test reply')
    warmup = warmup_openai_endpoint(client, base, api_key, MODEL, timeout=30, task=task_mode)
    save(
        'ready',
        loaded={'model': MODEL, 'context_length': actual_context, 'engine': 'llama.cpp'},
        fallback_note=fallback_note or None,
        warmup=warmup,
        hardware=resources['cards'],
    )


def main():
    import fcntl
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / 'worker.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return
    state = {'stage': 'checking', 'model': MODEL, 'context_length': CONTEXT}
    started = time.monotonic()

    def save(stage, **extra):
        state.update(stage=stage, elapsed_seconds=round(time.monotonic() - started, 2), **extra)
        temp = ROOT / 'status.tmp'
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
        temp.replace(ROOT / 'status.json')
        print(stage, flush=True)

    client = requests.Session()
    client.trust_env = False
    try:
        resources = inspect_resources()
        state['hardware'] = resources['cards']
        if resources['already_loaded']:
            save('ready', loaded=resources['model'])
            return
        if ARTIFACT is not None:
            _run_llama_cuda(client, resources, save)
            return
        have = sum(p.stat().st_size for p in (ROOT / 'models').rglob('*') if p.is_file())
        needed = max(0, (ARTIFACT['bytes'] * 2 if ARTIFACT else 20 * 1024**3) - have) + 3 * 1024**3
        if shutil.disk_usage(ROOT).free < needed:
            raise RuntimeError('Insufficient persistent disk space for the model and runtime')
        runtime = ROOT / 'runtime'
        binary = runtime / 'bin/ollama'
        receipt = runtime / 'workbench-source.json'
        if not binary.exists() or not receipt.exists() or json.loads(receipt.read_text()).get('sha256') != ASSET_SHA:
            archive = ROOT / 'ollama-linux-amd64.tar.zst'
            cache = ROOT.parent / 'ai-workbench-cache' / 'ollama' / ASSET_SHA / archive.name
            archive = obtain_runtime(archive, ASSET, ASSET_BYTES, ASSET_SHA, save, cache)
            save('installing_runtime')
            if not shutil.which('zstd'):
                subprocess.run(['apt-get', 'update', '-qq'], check=True, timeout=300)
                subprocess.run(['apt-get', 'install', '-y', '-qq', 'zstd'], check=True, timeout=300)
            runtime.mkdir(exist_ok=True)
            subprocess.run(['tar', '--zstd', '-xf', str(archive), '-C', str(runtime)], check=True, timeout=180)
            receipt.write_text(json.dumps({'source': ASSET, 'sha256': ASSET_SHA}))
        if not resources['server_running']:
            env = os.environ.copy()
            env.update(OLLAMA_HOST=f'127.0.0.1:{PORT}', OLLAMA_MODELS=str(ROOT / 'models'),
                       OLLAMA_CONTEXT_LENGTH=str(CONTEXT), OLLAMA_NUM_PARALLEL='1',
                       OLLAMA_MAX_LOADED_MODELS='1', OLLAMA_FLASH_ATTENTION='1',
                       OLLAMA_KV_CACHE_TYPE='q8_0', OLLAMA_KEEP_ALIVE='-1')
            with (ROOT / 'server.log').open('ab') as log:
                process = subprocess.Popen([str(binary), 'serve'], env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=log, start_new_session=True)
            (ROOT / 'server.pid').write_text(str(process.pid))
        base = f'http://127.0.0.1:{PORT}'
        for _ in range(90):
            try:
                if client.get(base + '/api/version', timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise RuntimeError('The owned Ollama server did not start')
        save('pulling_model')
        if ARTIFACT:
            from model_artifacts import import_ollama
            import_ollama(client, base, MODEL, ARTIFACT, ROOT, save)
        else:
            pull_model(client, base, save)
        save('loading_model')
        response = client.post(base + '/v1/chat/completions', json={
            'model': MODEL, 'stream': False, 'max_tokens': 128, 'temperature': 0, 'reasoning_effort': 'none',
            'messages': [{'role': 'user', 'content': '17乘19是多少？只回答数字。'}]}, timeout=900)
        response.raise_for_status()
        if '323' not in response.json()['choices'][0]['message'].get('content', '').strip():
            raise RuntimeError('Model did not return the expected test answer')
        resources = inspect_resources()
        loaded = resources.get('model')
        if not loaded or loaded.get('size_vram', 0) < loaded.get('size', 1) * .95:
            raise RuntimeError('Model did not load with the expected context and GPU residency')
        save('ready', loaded=loaded, hardware=resources['cards'])
    except Exception as error:
        # Requests error text can contain signed download links.
        save('failed', error_type=type(error).__name__, error=str(error)[:300] if isinstance(error, RuntimeError) else type(error).__name__)
        raise SystemExit(1)
    finally:
        client.close()


def pull_model(client, base, save):
        with client.post(base + '/api/pull', json={'model': MODEL}, stream=True, timeout=(30, 1200)) as response:
            response.raise_for_status()
            last = 0
            for line in response.iter_lines():
                if not line:
                    continue
                item = json.loads(line)
                if 'error' in item:
                    raise RuntimeError('Ollama model pull failed')
                if time.monotonic() - last > 5 or item.get('status') == 'success':
                    save('pulling_model', pull_status=item.get('status'), completed=item.get('completed'), total=item.get('total'))
                    last = time.monotonic()


if __name__ == '__main__':
    main()
