"""Pinned GGUF / ROCm HIP (gfx1100) deployment worker for Radeon Cloud 48GB."""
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
from model_artifacts import (
    build_oom_fallback_plans,
    ensure_artifact_bundle,
    is_oom_log,
    warmup_openai_endpoint,
)

ROOT = Path(__file__).resolve().parent
LLAMA_COMMIT = '19bc41dbb41e858eebc269b49ccdec1f0d28880c'
LLAMA_SHORT = '19bc41dbb'
SOURCE_SHA = 'c38d7f0b21c20fb1562ebd1ccf795c671f76b9a52241dc45cb78ed7aac4b116b'
MODERN_LLAMA_TAG = 'b13509'
SHARED_RUNTIME_ROOT = Path('/workspace/aetherhub-llamacpp-' + MODERN_LLAMA_TAG)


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


def _copy_runtime_dir(src_dir: Path, dst_dir: Path):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file() and (p.name == 'llama-server' or '.so' in p.name):
            shutil.copy2(p, dst_dir / p.name)
            if p.name == 'llama-server':
                (dst_dir / p.name).chmod(0o755)


def _cgroup_cpu_cores():
    """Return container cgroup effective CPU core limit so llama-server avoids thread thrashing."""
    try:
        raw = Path('/sys/fs/cgroup/cpu.max').read_text(encoding='utf8').strip().split()
        if len(raw) == 2 and raw[0].isdigit() and raw[1].isdigit() and int(raw[1]) > 0:
            return max(2, min(32, int(raw[0]) // int(raw[1])))
    except Exception:
        pass
    return max(2, min(16, os.cpu_count() or 8))


def _cgroup_memory_limit_bytes():
    """Return container cgroup hard RAM ceiling in bytes, or None when unbounded."""
    for p in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            raw = Path(p).read_text(encoding='utf8').strip()
            if raw and raw != 'max':
                val = int(raw)
                if 0 < val < (1 << 50):
                    return val
        except (OSError, ValueError):
            continue
    return None


def _mark_child_oom_sacrificial(pid: int, score: int = 500):
    """Raise child process oom_score_adj so Linux OOM killer spares Jupyter/container PID 1."""
    try:
        Path(f'/proc/{int(pid)}/oom_score_adj').write_text(str(int(score)), encoding='utf8')
    except OSError:
        pass


def engine(client, save, cfg=None):
    runtime = ROOT / 'runtime'
    runtime.mkdir(exist_ok=True)
    binary = runtime / 'llama-server'
    modern = _needs_modern_llama(cfg)
    llama_tag = _resolved_llama_tag(cfg)
    use_rocwmma = bool(modern and Path('/opt/rocm/include/rocwmma/rocwmma.hpp').is_file())
    tag_short = (f'{llama_tag}-rocwmma' if use_rocwmma else llama_tag) if modern else LLAMA_SHORT
    ref = llama_tag if modern else LLAMA_COMMIT
    shared_root = Path('/workspace/aetherhub-llamacpp-' + tag_short)
    receipt = runtime / 'engine-tag.txt'
    if binary.is_file() and (not modern or (receipt.is_file() and receipt.read_text(encoding='utf8').strip() == tag_short)):
        return binary

    shared_runtime = shared_root / 'runtime'
    if (shared_runtime / 'llama-server').is_file():
        _copy_runtime_dir(shared_runtime, runtime)
        receipt.write_text(tag_short, encoding='utf8')
        return binary

    shared_root.mkdir(parents=True, exist_ok=True)
    archive = ROOT / f'llama.cpp-{tag_short}.tar.gz'
    if not archive.exists():
        shared_archive = shared_root / f'llama.cpp-{tag_short}.tar.gz'
        if shared_archive.is_file():
            archive = shared_archive
    if not archive.exists():
        save('downloading_engine_source')
        part = archive.with_suffix('.part')
        base_url = f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{ref}'
        urls = (
            [
                base_url,
                'https://gh-proxy.org/' + base_url,
                'https://cdn.gh-proxy.org/' + base_url,
                'https://gh-proxy.com/' + base_url,
                'https://ghfast.top/' + base_url,
            ]
            if modern
            else [base_url]
        )
        last_err = None
        for url in urls:
            try:
                host = url.split('/')[2] if '://' in url else url
                save('downloading_engine_source', detail=f'源：{host}')
                with client.get(url, stream=True, timeout=(10, 60)) as r:
                    r.raise_for_status()
                    length = r.headers.get('Content-Length', '')
                    total = int(length) if length.isdecimal() and not r.headers.get('Content-Encoding') else None
                    received = 0
                    last = 0.0
                    with part.open('wb') as output:
                        for block in r.iter_content(1024 * 1024):
                            if not block:
                                continue
                            output.write(block)
                            received += len(block)
                            if time.monotonic() - last >= 5:
                                save('downloading_engine_source', written_bytes=received, total_bytes=total, detail=f'源：{host}')
                                last = time.monotonic()
                part.replace(archive)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f'Failed to download llama.cpp {ref}: {last_err}')

    if not modern:
        with archive.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != SOURCE_SHA:
                raise RuntimeError('ROCm llama.cpp source SHA256 mismatch; preserved for inspection')

    if not shutil.which('cmake') or not shutil.which('ninja'):
        save('installing_build_tools')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', 'cmake', 'ninja'], check=True, timeout=300)

    build_base = Path('/var/tmp/aetherhub-llamacpp-build-' + tag_short)
    work = build_base / 'src'
    build = build_base / 'build'
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as source_tar:
        source_tar.extractall(work, filter='data')
    source = next(p for p in work.iterdir() if (p / 'CMakeLists.txt').is_file())

    env = os.environ.copy()
    env.update(
        ROCM_PATH='/opt/rocm',
        HIP_PATH='/opt/rocm',
        HIPCXX='/opt/rocm/llvm/bin/clang',
        PATH='/opt/rocm/bin:/opt/rocm/llvm/bin:' + env.get('PATH', ''),
    )
    save('compiling_hip_engine')
    cmake_args = [
        'cmake', '-S', str(source), '-B', str(build), '-G', 'Ninja',
        '-DCMAKE_BUILD_TYPE=Release',
        '-DGGML_HIP=ON',
        '-DGPU_TARGETS=gfx1100',
        '-DAMDGPU_TARGETS=gfx1100',
        '-DLLAMA_BUILD_TESTS=OFF',
        '-DLLAMA_BUILD_EXAMPLES=OFF',
        '-DLLAMA_BUILD_SERVER=ON',
        '-DLLAMA_OPENSSL=OFF',
    ]
    if modern:
        cmake_args.extend(['-DLLAMA_CURL=OFF', '-DLLAMA_BUILD_WEBUI=OFF'])
        if use_rocwmma:
            cmake_args.append('-DGGML_HIP_ROCWMMA_FATTN=ON')
    else:
        cmake_args.extend(['-DLLAMA_BUILD_APP=OFF', '-DLLAMA_USE_PREBUILT_UI=OFF', '-DLLAMA_BUILD_UI=OFF'])
    subprocess.run(cmake_args, check=True, env=env, timeout=300)
    build_jobs = max(2, _cgroup_cpu_cores() - 1)
    save('compiling_hip_engine', detail=f'Ninja 并行编译（-j {build_jobs}）')
    build_proc = subprocess.Popen(
        ['cmake', '--build', str(build), '--target', 'llama-server', '-j', str(build_jobs)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf8',
        errors='replace',
        bufsize=1,
        env=env,
    )
    build_deadline = time.monotonic() + 1800
    last_hb = time.monotonic()
    last_step = ''
    recent_lines = []
    assert build_proc.stdout is not None
    for line in build_proc.stdout:
        stripped = line.strip()
        if stripped:
            sys.stdout.write(line)
            recent_lines.append(stripped)
            if len(recent_lines) > 20:
                recent_lines.pop(0)
            m_step = re.search(r'\[(\d+)/(\d+)\]', stripped)
            if m_step:
                last_step = f'{m_step.group(1)}/{m_step.group(2)}'
        now = time.monotonic()
        if now > build_deadline:
            build_proc.kill()
            raise RuntimeError('ROCm llama.cpp compile timed out after 1800s')
        if now - last_hb >= 8.0:
            detail_msg = f'编译进度 {last_step}（-j {build_jobs}）' if last_step else f'Ninja 编译中（-j {build_jobs}）'
            save('compiling_hip_engine', detail=detail_msg, heartbeat=int(now))
            last_hb = now
    rc = build_proc.wait(timeout=30)
    if rc != 0:
        tail_err = ' | '.join(recent_lines[-3:]) if recent_lines else f'exit code {rc}'
        raise RuntimeError(f'ROCm llama.cpp build failed (rc={rc}): {tail_err}')
    _copy_runtime_dir(build / 'bin', shared_runtime)
    _copy_runtime_dir(shared_runtime, runtime)
    receipt.write_text(tag_short, encoding='utf8')
    shutil.rmtree(build_base, ignore_errors=True)
    return binary


def _free_vram_bytes():
    free = []
    for p in Path('/sys/class/drm').glob('card*/device/mem_info_vram_total'):
        used = p.with_name('mem_info_vram_used')
        if used.exists():
            try:
                free.append(int(p.read_text()) - int(used.read_text()))
            except Exception:
                pass
    if free:
        return max(free)
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.mem_get_info()[0])
    except Exception:
        pass
    return None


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
        p.write_text(json.dumps(dict(stage=stage, model=cfg['alias'], **kwargs), ensure_ascii=False), encoding='utf8')
        p.replace(ROOT / 'status.json')
        print(stage, flush=True)

    try:
        save('checking')
        raw = subprocess.check_output(['/opt/rocm/bin/rocminfo'], text=True, timeout=30)
        if 'gfx1100' not in set(re.findall(r'gfx[0-9a-f]+', raw)):
            raise RuntimeError('This Radeon HIP runtime requires gfx1100; no model was downloaded')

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

        free_vram = _free_vram_bytes()
        min_vram_bytes = int(cfg.get('min_vram_gib', 8)) * (1024 ** 3)
        if free_vram is not None and free_vram < min_vram_bytes:
            raise RuntimeError(
                f'Insufficient free GPU VRAM ({round(free_vram / 1024**3, 1)} GiB free, need {cfg.get("min_vram_gib")} GiB); existing services were preserved'
            )

        weight_dir = Path(cfg.get('weight_dir') or (ROOT / 'weights'))
        weight_dir.mkdir(parents=True, exist_ok=True)
        hub_tokens = _load_hub_tokens()
        main_artifact = _attach_hub_tokens(cfg['artifact'], hub_tokens)
        mmproj_art = cfg['artifact'].get('mmproj')
        has_mmproj = isinstance(mmproj_art, dict) and mmproj_art.get('filename') and mmproj_art.get('sha256')
        mmproj_bytes = int(mmproj_art.get('bytes') or 0) if has_mmproj else 0
        weight_path = weight_dir / cfg['artifact']['filename']
        if not weight_path.exists():
            needed = int(cfg['artifact']['bytes']) + mmproj_bytes + 3 * (1024 ** 3)
            if shutil.disk_usage(weight_dir).free < needed:
                raise RuntimeError(f'Insufficient disk space in {weight_dir}')

        model = ensure_artifact_bundle(ext_client, main_artifact, weight_dir, save)
        mmproj_path = None
        if has_mmproj:
            save('downloading_mmproj')
            mmproj_path = ensure_artifact_bundle(ext_client, _attach_hub_tokens(mmproj_art, hub_tokens), weight_dir, save)
        binary = engine(ext_client, save, cfg)

        keyfile = ROOT / 'api-key'
        if not keyfile.exists():
            keyfile.write_text('sk-' + secrets.token_urlsafe(32), encoding='utf8')
        keyfile.chmod(0o600)

        task_mode = str(cfg.get('task') or (cfg.get('artifact') or {}).get('task') or 'chat').strip().lower()
        cores = _cgroup_cpu_cores()
        args = [
            str(binary),
            '--model', str(model),
            '--alias', cfg['alias'],
            '-ngl', 'all',
            '-c', str(cfg['context']),
            '-ctk', 'q8_0',
            '-ctv', 'q8_0',
            '-np', '1',
            '-t', str(max(4, cores // 2)),
            '-tb', str(cores),
            '-b', '2048',
            '-ub', '512',
            '--flash-attn', 'on',
            '--host', '127.0.0.1',
            '--port', str(cfg['remote_port']),
            '--api-key-file', str(keyfile),
        ]
        if task_mode == 'embedding':
            args.append('--embedding')
        elif task_mode == 'rerank':
            args.extend(['--reranking', '--pooling', 'rank'])
        else:
            args.extend(['--jinja', '--temp', '0.6', '--top-p', '1.0'])
            if mmproj_path is not None:
                args.extend(['--mmproj', str(mmproj_path), '--image-max-tokens', '4096'])
            mtp_candidates = sorted(weight_dir.glob('MTP/mtp-*.gguf')) + sorted(weight_dir.glob('mtp-*.gguf'))
            if mtp_candidates:
                args.extend([
                    '--spec-type', 'draft-mtp',
                    '-md', str(mtp_candidates[0]),
                    '-ngld', '99',
                    '--spec-draft-n-max', '3',
                ])
            elif mmproj_path is None and 'qwen4' in f"{cfg['artifact'].get('repository', '')} {cfg.get('alias', '')}".lower():
                args.extend(['--spec-type', 'ngram-mod'])
        env = os.environ.copy()
        env.update(
            LD_LIBRARY_PATH=str(binary.parent) + ':/opt/rocm/lib:/opt/rocm/lib64:' + env.get('LD_LIBRARY_PATH', ''),
            HIP_VISIBLE_DEVICES='0',
        )
        env.setdefault('MALLOC_ARENA_MAX', '2')
        help_text = ''
        try:
            help_text = subprocess.run([str(binary), '--help'], capture_output=True, text=True, env=env, timeout=15).stdout
        except Exception:
            pass
        # On cgroup-limited containers (e.g., Radeon 55 GiB RAM), large GGUFs (>=45% of cgroup RAM)
        # fault gigabytes of file page cache into cgroup accounting when mmap'd, triggering container OOM kills.
        cgroup_limit = _cgroup_memory_limit_bytes()
        total_weight_bytes = int(cfg['artifact'].get('bytes') or 0) + mmproj_bytes
        if total_weight_bytes <= 0 and model.is_file():
            try:
                total_weight_bytes = model.stat().st_size + (mmproj_path.stat().st_size if mmproj_path and mmproj_path.is_file() else 0)
            except OSError:
                total_weight_bytes = 0
        if (
            cgroup_limit is not None
            and cgroup_limit <= 64 * (1024 ** 3)
            and total_weight_bytes >= int(cgroup_limit * 0.45)
            and '--no-mmap' in help_text
            and '--no-mmap' not in args
        ):
            args.append('--no-mmap')
        plans = build_oom_fallback_plans(args, cfg['context'], supports_fit='--fit' in help_text)
        log_path = ROOT / 'server.log'
        base = 'http://127.0.0.1:' + str(cfg['remote_port'])
        actual_context = cfg['context']
        fallback_note = ''
        ready_ok = False
        for plan_idx, (plan_args, plan_ctx, plan_note) in enumerate(plans):
            log_offset = log_path.stat().st_size if log_path.exists() else 0
            save('loading_model', fallback_note=plan_note or None, context_length=plan_ctx)
            with log_path.open('ab') as log:
                process = subprocess.Popen(
                    plan_args, env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True
                )
            _mark_child_oom_sacrificial(process.pid, 500)
            (ROOT / 'server.pid').write_text(str(process.pid), encoding='utf8')
            exited_oom = False
            for _ in range(300):
                rc = process.poll()
                if rc is not None:
                    tail = ''
                    try:
                        with log_path.open('rb') as lf:
                            lf.seek(log_offset)
                            tail = lf.read(65536).decode('utf8', errors='replace')
                    except OSError:
                        pass
                    if (is_oom_log(tail) or rc in (-9, 137)) and plan_idx + 1 < len(plans):
                        exited_oom = True
                        break
                    last_line = next((ln.strip() for ln in reversed(tail.splitlines()) if ln.strip()), '')
                    raise RuntimeError(
                        'Selected model failed to load' + (f': {last_line[:160]}' if last_line else '; inspect server.log')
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
                raise RuntimeError('Selected model startup timeout')
        if not ready_ok:
            raise RuntimeError('Selected model failed to load after OOM fallback; inspect server.log')
        try:
            import aiohttp  # noqa: F401
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'aiohttp'], check=False, timeout=180)
        api_key = keyfile.read_text(encoding='utf8').strip()
        warmup = warmup_openai_endpoint(client, base, api_key, cfg['alias'], timeout=30, task=task_mode)
        save('ready', actual_context=actual_context, fallback_note=fallback_note or None, warmup=warmup)
        return
    except Exception as e:
        if process is not None and process.poll() is None:
            process.terminate()
        save('failed', error=str(e)[:250] if isinstance(e, RuntimeError) else type(e).__name__)
        raise SystemExit(1)
    finally:
        client.close()
        ext_client.close()


if __name__ == '__main__':
    main()
