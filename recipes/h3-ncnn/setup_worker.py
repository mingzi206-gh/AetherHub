"""Radeon Cloud 48GB setup & download worker for nihui/h3-ncnn-vulkan + pi-H3 2/4-step LoRA."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import quote
import zipfile

import requests

ROOT = Path(__file__).resolve().parent
BIN_ZIP_SHA256 = '6012f9106c60652ae9e3cb642602b36faba0eb8a222d884854d9f16721a28ef3'
BIN_ZIP_URL = 'https://github.com/nihui/h3-ncnn-vulkan/releases/download/20261127/h3-ncnn-vulkan-20261127-linux.zip'

PIH3_LORA_FILES = (
    'pi_h3_2step_adapter/config.json',
    'pi_h3_2step_adapter/diffusion_pytorch_model.safetensors',
    'pi_h3_4step_adapter/config.json',
    'pi_h3_4step_adapter/diffusion_pytorch_model.safetensors',
)


def _save_status(stage, **kwargs):
    tmp = ROOT / 'status.tmp'
    tmp.write_text(json.dumps(dict(stage=stage, **kwargs), ensure_ascii=False), encoding='utf8')
    tmp.replace(ROOT / 'status.json')
    print(f'[h3-ncnn] {stage} {kwargs}', flush=True)


def _check_and_prepare_vulkan(binary: Path):
    dri = sorted(Path('/dev/dri').glob('renderD*')) if Path('/dev/dri').exists() else []
    if not dri:
        raise RuntimeError(
            '当前 Radeon 容器未挂载 /dev/dri/renderD* 渲染设备，无法启用 GPU Vulkan 加速（仅含 ROCm /dev/kfd）。'
            '请改用原生 ROCm 版 pi-H3（radeon-pih3）。'
        )
    icd_dirs = [Path('/usr/share/vulkan/icd.d'), Path('/etc/vulkan/icd.d')]
    has_radeon_icd = any(
        p.is_file() and ('radeon' in p.name.lower() or 'amd' in p.name.lower())
        for d in icd_dirs if d.is_dir()
        for p in d.iterdir()
    )
    has_libvulkan = any(Path('/usr/lib').rglob('libvulkan.so.1')) or any(Path('/usr/lib64').rglob('libvulkan.so.1'))
    if (not has_radeon_icd or not has_libvulkan) and os.getuid() == 0 and shutil.which('apt-get'):
        _save_status('installing_runtime', detail='正在安装 Mesa RADV Vulkan 驱动…')
        env = dict(os.environ, DEBIAN_FRONTEND='noninteractive')
        subprocess.run(['apt-get', 'update', '-qq'], check=True, env=env, timeout=120)
        subprocess.run(
            ['apt-get', 'install', '-y', '-qq', '--no-install-recommends',
             'libvulkan1', 'mesa-vulkan-drivers', 'vulkan-tools'],
            check=True, env=env, timeout=240,
        )

    if shutil.which('vulkaninfo'):
        p = subprocess.run(['vulkaninfo', '--summary'], capture_output=True, text=True, timeout=15)
        summary = (p.stdout + '\n' + p.stderr).lower()
        if p.returncode != 0 or ('llvmpipe' in summary and 'amd' not in summary and 'radeon' not in summary and 'radv' not in summary):
            raise RuntimeError(
                '容器内 Vulkan 未检测到硬件 AMD Radeon GPU（仅见软件渲染或初始化失败）：' + summary[:180]
            )
    # Smoke-test portable binary execution (glibc & libvulkan linkage)
    smoke = subprocess.run([str(binary), '--help'], capture_output=True, text=True, timeout=15)
    if smoke.returncode not in (0, 1, 2) and 'h3-ncnn-vulkan' not in (smoke.stdout + smoke.stderr).lower():
        raise RuntimeError('h3-ncnn-vulkan 二进制启动检查失败：' + (smoke.stderr or smoke.stdout)[:180])


def _extract_binary():
    bin_dir = ROOT / 'bin'
    existing = next((p for p in bin_dir.rglob('h3-ncnn-vulkan') if p.is_file()), None) if bin_dir.exists() else None
    if existing:
        existing.chmod(0o755)
        return existing

    zip_path = ROOT / 'h3-ncnn-vulkan-20261127-linux.zip'
    if not zip_path.is_file():
        _save_status('downloading_runtime')
        sess = requests.Session()
        part = zip_path.with_suffix('.part')
        with sess.get(BIN_ZIP_URL, stream=True, timeout=(15, 180)) as r:
            r.raise_for_status()
            with part.open('wb') as f:
                for chunk in r.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
        part.replace(zip_path)

    with zip_path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != BIN_ZIP_SHA256:
            raise RuntimeError('h3-ncnn-vulkan-20261127-linux.zip SHA256 校验失败')

    bin_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(bin_dir)
    binary = next((p for p in bin_dir.rglob('h3-ncnn-vulkan') if p.is_file()), None)
    if not binary:
        raise RuntimeError('压缩包中未找到 h3-ncnn-vulkan 可执行文件')
    binary.chmod(0o755)
    return binary


def _fetch_modelscope_file_list(repo_id, include_ref2va=False):
    sess = requests.Session()
    errors = []
    for url in (
        f'https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files?Recursive=True',
        'https://hf-mirror.com/api/models/nihui-szyl/h3-ncnn?blobs=true',
        'https://huggingface.co/api/models/nihui-szyl/h3-ncnn?blobs=true',
    ):
        try:
            r = sess.get(url, timeout=25)
            r.raise_for_status()
            data = r.json()
            files = []
            if 'modelscope.cn' in url:
                for item in data.get('Data', {}).get('Files', []):
                    if item.get('Type') != 'blob':
                        continue
                    p = str(item.get('Path') or '').lstrip('/')
                    if not p.startswith('h3/'):
                        continue
                    if not include_ref2va and ('ref2va' in p or 'encoder_temporal' in p or 'audio_vae/encoder' in p):
                        continue
                    files.append({'path': p, 'size': int(item.get('Size') or 0)})
            else:
                for item in data.get('siblings', []):
                    p = str(item.get('rfilename') or '').lstrip('/')
                    if not p.startswith('h3/'):
                        continue
                    if not include_ref2va and ('ref2va' in p or 'encoder_temporal' in p or 'audio_vae/encoder' in p):
                        continue
                    sz = (item.get('lfs') or {}).get('size') or item.get('size') or 0
                    files.append({'path': p, 'size': int(sz)})
            if files:
                return files
        except Exception as exc:
            errors.append(f'{url}: {type(exc).__name__}')
    raise RuntimeError('无法获取 h3-ncnn 文件清单：' + '; '.join(errors))


def _download_one(dest: Path, urls, expected_size, progress_add):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
        progress_add(dest.stat().st_size)
        return
    part = dest.with_name(dest.name + '.part')
    sess = requests.Session()
    errors = []
    for label, url in urls:
        for attempt in range(4):
            try:
                existing = part.stat().st_size if part.is_file() else 0
                if expected_size > 0 and existing > expected_size:
                    part.unlink(missing_ok=True)
                    existing = 0
                headers = {'Range': f'bytes={existing}-'} if existing > 0 else {}
                with sess.get(url, headers=headers, stream=True, timeout=(15, 180)) as resp:
                    if resp.status_code in (429, 502, 503, 504):
                        errors.append(f'{label}: HTTP {resp.status_code}')
                        time.sleep(min(5, attempt + 1))
                        continue
                    if resp.status_code == 416 and existing > 0 and (expected_size <= 0 or existing == expected_size):
                        part.replace(dest)
                        return
                    resp.raise_for_status()
                    mode = 'ab' if (existing > 0 and resp.status_code == 206) else 'wb'
                    if mode == 'wb' and existing > 0:
                        progress_add(-existing)
                    with part.open(mode) as out:
                        for chunk in resp.iter_content(4 * 1024 * 1024):
                            if not chunk:
                                continue
                            out.write(chunk)
                            progress_add(len(chunk))
                final_sz = part.stat().st_size
                if expected_size > 0 and final_sz != expected_size:
                    errors.append(f'{label}: size {final_sz} != {expected_size}')
                    continue
                part.replace(dest)
                return
            except Exception as exc:
                errors.append(f'{label}: {type(exc).__name__}')
                time.sleep(min(4, attempt + 1))
    raise RuntimeError(f'下载失败 {dest.name}: ' + '; '.join(errors[-4:]))


def main():
    cfg = json.loads((ROOT / 'deployment.json').read_text(encoding='utf8'))
    lock = (ROOT / 'worker.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return

    try:
        _save_status('checking')
        binary = _extract_binary()
        _check_and_prepare_vulkan(binary)

        weight_root = Path(cfg.get('weight_dir') or '/var/tmp/aetherhub-models/radeon-h3-ncnn')
        models_dir = weight_root / 'models'
        loras_dir = weight_root / 'loras'
        tmp_dir = weight_root / 'tmp'
        out_dir = weight_root / 'outputs'
        for d in (models_dir, loras_dir, tmp_dir, out_dir):
            d.mkdir(parents=True, exist_ok=True)

        include_ref2va = bool(cfg.get('include_ref2va', False))
        files = _fetch_modelscope_file_list('nihuisyzl/h3-ncnn', include_ref2va=include_ref2va)
        total_bytes = sum(f['size'] for f in files)
        free_bytes = shutil.disk_usage(weight_root).free
        already_bytes = sum(
            (models_dir / f['path']).stat().st_size
            for f in files
            if (models_dir / f['path']).is_file()
        )
        if free_bytes + already_bytes < total_bytes + 25 * (1024 ** 3):
            raise RuntimeError(
                f'磁盘空间不足：{weight_root} 剩余 {free_bytes / 1024**3:.1f} GiB，需预留至少 {(total_bytes / 1024**3) + 25:.1f} GiB'
            )

        counter = {'done': 0, 'last_ts': 0.0}
        started = time.monotonic()
        c_lock = threading.Lock()

        def on_bytes(delta):
            now = time.monotonic()
            with c_lock:
                counter['done'] = max(0, counter['done'] + delta)
                if now - counter['last_ts'] >= 2.0:
                    counter['last_ts'] = now
                    speed = int(counter['done'] / max(now - started, 0.5))
                    _save_status(
                        'downloading_model',
                        completed=counter['done'],
                        total=total_bytes,
                        bytes_per_second=speed,
                    )

        _save_status('downloading_model', completed=0, total=total_bytes)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = []
            for f in files:
                rel = f['path']
                enc = quote(rel, safe='/')
                urls = [
                    ('modelscope', f'https://www.modelscope.cn/models/nihuisyzl/h3-ncnn/resolve/master/{enc}'),
                    ('hf-mirror', f'https://hf-mirror.com/nihui-szyl/h3-ncnn/resolve/main/{enc}'),
                    ('huggingface', f'https://huggingface.co/nihui-szyl/h3-ncnn/resolve/main/{enc}'),
                ]
                futs.append(pool.submit(_download_one, models_dir / rel, urls, f['size'], on_bytes))
            for fut in as_completed(futs):
                fut.result()

        _save_status('downloading_model', completed=total_bytes, total=total_bytes)

        # Download pi-H3 2-step & 4-step VAE LoRA adapters (~480 MB each)
        _save_status('importing_model', detail='正在下载 pi-H3 2/4 步加速 LoRA…')
        for rel in PIH3_LORA_FILES:
            enc = quote(rel, safe='/')
            urls = [
                ('modelscope', f'https://www.modelscope.cn/models/Lakonik/pi-H3/resolve/master/{enc}'),
                ('hf-mirror', f'https://hf-mirror.com/Lakonik/pi-H3/resolve/main/{enc}'),
                ('huggingface', f'https://huggingface.co/Lakonik/pi-H3/resolve/main/{enc}'),
            ]
            _download_one(loras_dir / rel, urls, 0, lambda _: None)

        # Launch WebUI server on 127.0.0.1:<remote_port>
        _save_status('loading_model')
        port = int(cfg.get('remote_port', 18195))
        runtime_meta = {
            'binary': str(binary),
            'models_dir': str(models_dir / 'h3'),
            'loras_dir': str(loras_dir),
            'tmp_dir': str(tmp_dir),
            'out_dir': str(out_dir),
            'port': port,
            'include_ref2va': include_ref2va,
        }
        (ROOT / 'runtime-config.json').write_text(json.dumps(runtime_meta, ensure_ascii=False, indent=2), encoding='utf8')

        py = '/opt/venv/bin/python3' if Path('/opt/venv/bin/python3').is_file() else sys.executable
        check_aio = subprocess.run([py, '-c', 'import aiohttp'], capture_output=True)
        if check_aio.returncode != 0:
            subprocess.run([py, '-m', 'pip', 'install', '--no-cache-dir', '-q', 'aiohttp'], check=True, timeout=180)
        with (ROOT / 'h3-ncnn-server.log').open('ab') as log:
            proc = subprocess.Popen(
                [py, '-u', str(ROOT / 'h3-ncnn-server.py')],
                cwd=str(ROOT), stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
            )
        (ROOT / 'h3-ncnn-server.pid').write_text(str(proc.pid), encoding='utf8')

        sess = requests.Session()
        sess.trust_env = False
        for _ in range(45):
            if proc.poll() is not None:
                raise RuntimeError('h3-ncnn WebUI 启动失败，请查看 h3-ncnn-server.log')
            try:
                if sess.get(f'http://127.0.0.1:{port}/health', timeout=2).status_code == 200:
                    _save_status('ready')
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        raise RuntimeError('等待 h3-ncnn WebUI 就绪超时')
    except Exception as exc:
        _save_status('failed', error=str(exc)[:280] if isinstance(exc, RuntimeError) else f'{type(exc).__name__}: {exc}'[:280])
        raise SystemExit(1)


if __name__ == '__main__':
    main()
