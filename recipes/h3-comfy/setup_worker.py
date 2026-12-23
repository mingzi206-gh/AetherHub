"""Radeon Cloud 48GB setup & download worker for ComfyUI (ROCm) + MiniMax-H3 INT8 ConvRot + Ultra-Heretic CLIP."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import requests

ROOT = Path(__file__).resolve().parent
COMFY_DIR = ROOT / 'ComfyUI'
PY = '/opt/venv/bin/python3' if Path('/opt/venv/bin/python3').is_file() else sys.executable

ULTRA_HERETIC_SHA256 = 'd84547412144b7c50a6ec77437a889b869d3ace88da77ef1775d3d2a4901c192'

MODEL_MANIFEST = (
    {
        'rel': 'text_encoders/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors',
        'label': 'Qwen3-VL-32B Ultra-Heretic INT8 ConvRot CLIP',
        'expected_bytes': 26363476151,
        'sha256': ULTRA_HERETIC_SHA256,
        'multi_stream': True,
        'urls': (
            ('hf-mirror', 'https://hf-mirror.com/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot/resolve/main/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors'),
            ('huggingface', 'https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot/resolve/main/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors'),
        ),
    },
    {
        'rel': 'diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors',
        'label': 'MiniMax-H3 FL2VA INT8 ConvRot DiT',
        'expected_bytes': 34039590000,
        'sha256': None,
        'multi_stream': False,
        'urls': (
            ('modelscope', 'https://www.modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors'),
            ('hf-mirror', 'https://hf-mirror.com/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors'),
            ('huggingface', 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors'),
        ),
    },
    {
        'rel': 'vae/minimax_h3_video_vae_fp16.safetensors',
        'label': 'MiniMax-H3 Video VAE FP16',
        'expected_bytes': 5200000000,
        'sha256': None,
        'multi_stream': False,
        'urls': (
            ('modelscope', 'https://www.modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/vae/minimax_h3_video_vae_fp16.safetensors'),
            ('hf-mirror', 'https://hf-mirror.com/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors'),
            ('huggingface', 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors'),
        ),
    },
    {
        'rel': 'vae/minimax_h3_audio_vae_fp32.safetensors',
        'label': 'MiniMax-H3 Audio VAE FP32',
        'expected_bytes': 600000000,
        'sha256': None,
        'multi_stream': False,
        'urls': (
            ('modelscope', 'https://www.modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/vae/minimax_h3_audio_vae_fp32.safetensors'),
            ('hf-mirror', 'https://hf-mirror.com/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors'),
            ('huggingface', 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors'),
        ),
    },
    {
        'rel': 'loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
        'label': 'MiniMax-H3 4-Step Turbo LoRA',
        'expected_bytes': 1950000000,
        'sha256': None,
        'multi_stream': False,
        'urls': (
            ('modelscope', 'https://www.modelscope.cn/models/Comfy-Org/MiniMax-H3/resolve/master/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors'),
            ('hf-mirror', 'https://hf-mirror.com/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors'),
            ('huggingface', 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors'),
        ),
    },
)


DEFAULT_T2VA_WORKFLOW_UI = {
    'last_node_id': 14,
    'last_link_id': 17,
    'nodes': [
        {
            'id': 1, 'type': 'UNETLoader', 'pos': [40, 60], 'size': [360, 82],
            'outputs': [{'name': 'MODEL', 'type': 'MODEL', 'links': [1], 'slot_index': 0}],
            'widgets_values': ['minimax_h3_fl2va_int8_convrot.safetensors', 'default'],
        },
        {
            'id': 2, 'type': 'LoraLoaderModelOnly', 'pos': [440, 60], 'size': [360, 82],
            'inputs': [{'name': 'model', 'type': 'MODEL', 'link': 1}],
            'outputs': [{'name': 'MODEL', 'type': 'MODEL', 'links': [2, 3], 'slot_index': 0}],
            'widgets_values': ['minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors', 1.0],
        },
        {
            'id': 3, 'type': 'CLIPLoader', 'pos': [40, 190], 'size': [360, 106],
            'outputs': [{'name': 'CLIP', 'type': 'CLIP', 'links': [4], 'slot_index': 0}],
            'widgets_values': ['qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors', 'minimax', 'default'],
        },
        {
            'id': 4, 'type': 'VAELoader', 'pos': [40, 340], 'size': [360, 58],
            'outputs': [{'name': 'VAE', 'type': 'VAE', 'links': [5, 11], 'slot_index': 0}],
            'widgets_values': ['minimax_h3_video_vae_fp16.safetensors'],
        },
        {
            'id': 5, 'type': 'VAELoader', 'pos': [40, 440], 'size': [360, 58],
            'outputs': [{'name': 'VAE', 'type': 'VAE', 'links': [12], 'slot_index': 0}],
            'widgets_values': ['minimax_h3_audio_vae_fp32.safetensors'],
        },
        {
            'id': 6, 'type': 'MiniMaxH3ImageToVideo', 'pos': [440, 190], 'size': [420, 260],
            'inputs': [
                {'name': 'clip', 'type': 'CLIP', 'link': 4},
                {'name': 'vae', 'type': 'VAE', 'link': 5},
            ],
            'outputs': [
                {'name': 'positive', 'type': 'CONDITIONING', 'links': [6], 'slot_index': 0},
                {'name': 'latent', 'type': 'LATENT', 'links': [9], 'slot_index': 1},
            ],
            'widgets_values': [
                'Cinematic live-action shot of a red ceramic teapot pouring hot tea in warm morning sunlight, rising steam, crisp pouring liquid and soft ambient kitchen sound.',
                832, 480, 73,
            ],
        },
        {
            'id': 7, 'type': 'BasicGuider', 'pos': [900, 60], 'size': [240, 58],
            'inputs': [
                {'name': 'model', 'type': 'MODEL', 'link': 2},
                {'name': 'conditioning', 'type': 'CONDITIONING', 'link': 6},
            ],
            'outputs': [{'name': 'GUIDER', 'type': 'GUIDER', 'links': [7], 'slot_index': 0}],
        },
        {
            'id': 8, 'type': 'KSamplerSelect', 'pos': [900, 160], 'size': [240, 58],
            'outputs': [{'name': 'SAMPLER', 'type': 'SAMPLER', 'links': [8], 'slot_index': 0}],
            'widgets_values': ['res_multistep'],
        },
        {
            'id': 9, 'type': 'BasicScheduler', 'pos': [900, 260], 'size': [240, 106],
            'inputs': [{'name': 'model', 'type': 'MODEL', 'link': 3}],
            'outputs': [{'name': 'SIGMAS', 'type': 'SIGMAS', 'links': [10], 'slot_index': 0}],
            'widgets_values': ['simple', 4, 1.0],
        },
        {
            'id': 10, 'type': 'RandomNoise', 'pos': [900, 400], 'size': [240, 82],
            'outputs': [{'name': 'NOISE', 'type': 'NOISE', 'links': [13], 'slot_index': 0}],
            'widgets_values': [42, 'fixed'],
        },
        {
            'id': 11, 'type': 'SamplerCustomAdvanced', 'pos': [1190, 120], 'size': [280, 146],
            'inputs': [
                {'name': 'noise', 'type': 'NOISE', 'link': 13},
                {'name': 'guider', 'type': 'GUIDER', 'link': 7},
                {'name': 'sampler', 'type': 'SAMPLER', 'link': 8},
                {'name': 'sigmas', 'type': 'SIGMAS', 'link': 10},
                {'name': 'latent_image', 'type': 'LATENT', 'link': 9},
            ],
            'outputs': [
                {'name': 'output', 'type': 'LATENT', 'links': [14, 15], 'slot_index': 0},
                {'name': 'denoised_output', 'type': 'LATENT', 'links': None},
            ],
        },
        {
            'id': 12, 'type': 'VAEDecode', 'pos': [1520, 120], 'size': [210, 46],
            'inputs': [
                {'name': 'samples', 'type': 'LATENT', 'link': 14},
                {'name': 'vae', 'type': 'VAE', 'link': 11},
            ],
            'outputs': [{'name': 'IMAGE', 'type': 'IMAGE', 'links': [16], 'slot_index': 0}],
        },
        {
            'id': 13, 'type': 'VAEDecodeAudio', 'pos': [1520, 220], 'size': [210, 46],
            'inputs': [
                {'name': 'samples', 'type': 'LATENT', 'link': 15},
                {'name': 'vae', 'type': 'VAE', 'link': 12},
            ],
            'outputs': [{'name': 'AUDIO', 'type': 'AUDIO', 'links': [17], 'slot_index': 0}],
        },
        {
            'id': 14, 'type': 'CreateVideo', 'pos': [1770, 120], 'size': [260, 146],
            'inputs': [
                {'name': 'images', 'type': 'IMAGE', 'link': 16},
                {'name': 'audio', 'type': 'AUDIO', 'link': 17},
            ],
            'outputs': [{'name': 'VIDEO', 'type': 'VIDEO', 'links': [18], 'slot_index': 0}],
            'widgets_values': [24],
        },
        {
            'id': 15, 'type': 'SaveVideo', 'pos': [2070, 120], 'size': [320, 260],
            'inputs': [{'name': 'video', 'type': 'VIDEO', 'link': 18}],
            'widgets_values': ['video/MiniMax_H3_Heretic', 'auto', 'auto'],
        },
    ],
    'links': [
        [1, 1, 0, 2, 0, 'MODEL'],
        [2, 2, 0, 7, 0, 'MODEL'],
        [3, 2, 0, 9, 0, 'MODEL'],
        [4, 3, 0, 6, 0, 'CLIP'],
        [5, 4, 0, 6, 1, 'VAE'],
        [6, 6, 0, 7, 1, 'CONDITIONING'],
        [7, 7, 0, 11, 1, 'GUIDER'],
        [8, 8, 0, 11, 2, 'SAMPLER'],
        [9, 6, 1, 11, 4, 'LATENT'],
        [10, 9, 0, 11, 3, 'SIGMAS'],
        [11, 4, 0, 12, 1, 'VAE'],
        [12, 5, 0, 13, 1, 'VAE'],
        [13, 10, 0, 11, 0, 'NOISE'],
        [14, 11, 0, 12, 0, 'LATENT'],
        [15, 11, 0, 13, 0, 'LATENT'],
        [16, 12, 0, 14, 0, 'IMAGE'],
        [17, 13, 0, 14, 1, 'AUDIO'],
        [18, 14, 0, 15, 0, 'VIDEO'],
    ],
    'groups': [],
    'config': {},
    'extra': {},
    'version': 0.4,
}


def _save_status(stage, **kwargs):
    payload = dict(stage=stage, updated_at=time.time(), **kwargs)
    tmp = ROOT / 'status.tmp'
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf8')
    tmp.replace(ROOT / 'status.json')
    print(f'[h3-comfy] {stage} {kwargs}', flush=True)


def _ensure_system_tools():
    # PyAV (`av` wheel) bundles ffmpeg libraries for ComfyUI SaveVideo, and
    # Python 8-stream Range downloader replaces aria2 without touching apt-get.
    return


def _install_comfyui():
    if not (COMFY_DIR / 'main.py').is_file():
        import io
        import tarfile

        local_tar = ROOT / 'comfyui-master.tar.gz'
        if local_tar.is_file() and local_tar.stat().st_size > 100_000:
            _save_status('installing_runtime', detail='解压本机上传的最新官方 ComfyUI 源码')
            if COMFY_DIR.exists():
                shutil.rmtree(COMFY_DIR, ignore_errors=True)
            tmp_extract = ROOT / '_comfy_extract'
            shutil.rmtree(tmp_extract, ignore_errors=True)
            tmp_extract.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_tar, mode='r:gz') as tf:
                tf.extractall(tmp_extract)
            extracted = next(p for p in tmp_extract.iterdir() if p.is_dir())
            shutil.move(str(extracted), str(COMFY_DIR))
            shutil.rmtree(tmp_extract, ignore_errors=True)
        else:
            _save_status('installing_runtime', detail='拉取最新官方 ComfyUI 源码')
            if COMFY_DIR.exists():
                shutil.rmtree(COMFY_DIR, ignore_errors=True)
            sess = requests.Session()
            r = sess.get('https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz', timeout=(15, 180))
            r.raise_for_status()
            tmp_extract = ROOT / '_comfy_extract'
            shutil.rmtree(tmp_extract, ignore_errors=True)
            tmp_extract.mkdir(parents=True, exist_ok=True)
            with tarfile.open(fileobj=io.BytesIO(r.content), mode='r:gz') as tf:
                tf.extractall(tmp_extract)
            extracted = next(p for p in tmp_extract.iterdir() if p.is_dir())
            shutil.move(str(extracted), str(COMFY_DIR))
            shutil.rmtree(tmp_extract, ignore_errors=True)
    req_src = COMFY_DIR / 'requirements.txt'
    req_filtered = ROOT / 'requirements-rocm-safe.txt'
    # Never overwrite Radeon's native ROCm PyTorch / torchvision / torchaudio / triton,
    # and skip optional template media asset meta-packages that break on mirror lag.
    skip_pat = re.compile(
        r'^\s*(torch|torchvision|torchaudio|triton|torchsde|comfyui-workflow-templates|comfyui-embedded-docs)\b',
        re.I,
    )
    lines = []
    for raw in req_src.read_text(encoding='utf8').splitlines():
        s = raw.strip()
        if not s or s.startswith('#') or skip_pat.match(s):
            continue
        lines.append(raw)
    # Ensure video muxing & H3 ConvRot runtime deps are present
    extra = ['av', 'aiohttp', 'safetensors']
    joined_lower = '\n'.join(lines).lower()
    for pkg in extra:
        if not re.search(rf'^\s*{re.escape(pkg)}\b', joined_lower, re.M):
            lines.append(pkg)
    req_filtered.write_text('\n'.join(lines) + '\n', encoding='utf8')

    marker = ROOT / '.comfy_deps_installed'
    if not marker.is_file():
        _save_status('installing_runtime', detail='安装 ComfyUI 依赖与 comfy-kitchen（保留 ROCm PyTorch）')
        subprocess.run(
            [PY, '-m', 'pip', 'install', '--no-cache-dir', '-q', '-r', str(req_filtered)],
            check=True,
            timeout=600,
        )
        # Ensure torchsde + its pure-python dep trampoline without touching ROCm torch
        subprocess.run(
            [PY, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '-q', 'torchsde', 'trampoline'],
            check=False,
            timeout=120,
        )
        marker.write_text('ok', encoding='utf8')
    else:
        if subprocess.run([PY, '-c', 'import trampoline, torchsde'], capture_output=True).returncode != 0:
            subprocess.run(
                [PY, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '-q', 'torchsde', 'trampoline'],
                check=False,
                timeout=120,
            )


def _probe_remote_size(urls):
    sess = requests.Session()
    for label, url in urls:
        try:
            r = sess.head(url, allow_redirects=True, timeout=15)
            cl = int(r.headers.get('Content-Length') or 0)
            if r.status_code == 200 and cl > 0:
                return cl, label
        except Exception:
            continue
    return 0, ''


def _download_ranged_parallel(dest: Path, url: str, progress_cb, *, chunks: int = 8):
    """Pure-Python 8-stream parallel Range downloader that honors HTTPS_PROXY."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    head = sess.head(url, allow_redirects=True, timeout=20)
    total = int(head.headers.get('Content-Length') or 0)
    accepts = (head.headers.get('Accept-Ranges') or '').lower() == 'bytes'
    final_url = head.url or url
    if head.status_code != 200 or total < 64 * 1024 * 1024 or not accepts:
        raise RuntimeError(f'range probe unsupported (status={head.status_code}, size={total})')

    part = dest.with_name(dest.name + '.part')
    meta_path = dest.with_name(dest.name + '.chunks.json')
    chunk_size = (total + chunks - 1) // chunks
    ranges = [(i, i * chunk_size, min(total - 1, (i + 1) * chunk_size - 1)) for i in range(chunks)]

    done_chunks = set()
    if part.is_file() and part.stat().st_size == total and meta_path.is_file():
        try:
            saved = json.loads(meta_path.read_text(encoding='utf8'))
            if saved.get('total') == total:
                done_chunks = set(saved.get('done') or [])
        except Exception:
            done_chunks = set()
    if not done_chunks:
        with part.open('wb') as fh:
            fh.truncate(total)
    else:
        already = sum((end - start + 1) for idx, start, end in ranges if idx in done_chunks)
        if already > 0:
            progress_cb(already)

    meta_lock = threading.Lock()
    fd = os.open(str(part), os.O_RDWR)
    try:
        def fetch_chunk(idx, start, end):
            if idx in done_chunks:
                return
            csess = requests.Session()
            cur = start
            for attempt in range(5):
                try:
                    headers = {'Range': f'bytes={cur}-{end}'}
                    with csess.get(final_url, headers=headers, stream=True, timeout=(15, 120)) as resp:
                        if resp.status_code not in (200, 206):
                            raise RuntimeError(f'HTTP {resp.status_code}')
                        for block in resp.iter_content(2 * 1024 * 1024):
                            if not block:
                                continue
                            remaining = end - cur + 1
                            if len(block) > remaining:
                                block = block[:remaining]
                            os.pwrite(fd, block, cur)
                            cur += len(block)
                            progress_cb(len(block))
                            if cur > end:
                                break
                    if cur > end:
                        with meta_lock:
                            done_chunks.add(idx)
                            meta_path.write_text(json.dumps({'total': total, 'done': sorted(done_chunks)}), encoding='utf8')
                        return
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(min(6, attempt + 2))
            raise RuntimeError(f'chunk {idx} incomplete')

        with ThreadPoolExecutor(max_workers=chunks) as pool:
            futs = [pool.submit(fetch_chunk, idx, start, end) for idx, start, end in ranges]
            for fut in as_completed(futs):
                fut.result()
    finally:
        os.close(fd)

    meta_path.unlink(missing_ok=True)
    part.replace(dest)


def _download_stream(dest: Path, urls, expected_size: int, multi_stream: bool, progress_cb):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_size <= 0 or abs(dest.stat().st_size - expected_size) < max(1024 * 1024, int(expected_size * 0.05)):
            progress_cb(dest.stat().st_size)
            return 'cached'

    errors = []
    if multi_stream:
        for label, url in urls:
            try:
                _download_ranged_parallel(dest, url, progress_cb, chunks=8)
                return f'{label}+8x'
            except Exception as exc:
                errors.append(f'{label}/8x: {type(exc).__name__}: {exc}')

    part = dest.with_name(dest.name + '.part')
    sess = requests.Session()
    for label, url in urls:
        for attempt in range(4):
            try:
                existing = part.stat().st_size if part.is_file() else 0
                headers = {'Range': f'bytes={existing}-'} if existing > 0 else {}
                with sess.get(url, headers=headers, stream=True, timeout=(15, 180)) as resp:
                    if resp.status_code in (429, 502, 503, 504):
                        errors.append(f'{label}: HTTP {resp.status_code}')
                        time.sleep(min(6, attempt + 2))
                        continue
                    if resp.status_code == 416 and existing > 0:
                        part.replace(dest)
                        progress_cb(dest.stat().st_size)
                        return label
                    resp.raise_for_status()
                    mode = 'ab' if (existing > 0 and resp.status_code == 206) else 'wb'
                    if mode == 'wb' and existing > 0:
                        progress_cb(-existing)
                    elif mode == 'ab' and existing > 0 and attempt == 0:
                        progress_cb(existing)
                    with part.open(mode) as fh:
                        for chunk in resp.iter_content(4 * 1024 * 1024):
                            if not chunk:
                                continue
                            fh.write(chunk)
                            progress_cb(len(chunk))
                part.replace(dest)
                return label
            except Exception as exc:
                errors.append(f'{label}: {type(exc).__name__}')
                time.sleep(min(5, attempt + 1))
    raise RuntimeError(f'{dest.name} 下载失败: ' + '; '.join(errors[-6:]))


def _write_comfy_config_and_workflows(weight_dir: Path):
    yaml_text = (
        'aetherhub_h3:\n'
        f'    base_path: {weight_dir}\n'
        '    diffusion_models: diffusion_models\n'
        '    text_encoders: text_encoders\n'
        '    vae: vae\n'
        '    loras: loras\n'
    )
    (COMFY_DIR / 'extra_model_paths.yaml').write_text(yaml_text, encoding='utf8')
    wf_dir = COMFY_DIR / 'user/default/workflows'
    wf_dir.mkdir(parents=True, exist_ok=True)
    (wf_dir / 'MiniMax-H3-UltraHeretic-T2VA-4Step.json').write_text(
        json.dumps(DEFAULT_T2VA_WORKFLOW_UI, ensure_ascii=False, indent=2),
        encoding='utf8',
    )


def _start_comfyui(remote_port: int):
    _save_status('loading_model', detail='正在启动 ComfyUI (ROCm) 服务')
    pid_file = ROOT / 'comfyui.pid'
    s = requests.Session()
    s.trust_env = False
    try:
        if s.get(f'http://127.0.0.1:{remote_port}/system_stats', timeout=3).status_code == 200:
            return
    except Exception:
        pass

    subprocess.run(['pkill', '-f', f'{COMFY_DIR}/main.py'], capture_output=True)
    time.sleep(1.0)
    log_f = (ROOT / 'comfyui.log').open('ab')
    env = dict(os.environ)
    env.setdefault('MIOPEN_FIND_MODE', 'FAST')
    proc = subprocess.Popen(
        [
            PY, '-u', str(COMFY_DIR / 'main.py'),
            '--listen', '127.0.0.1',
            '--port', str(remote_port),
            '--cache-none',
            '--fast-disk',
            '--disable-pinned-memory',
            '--reserve-vram', '3.0',
            '--preview-method', 'auto',
            '--disable-auto-launch',
        ],
        cwd=str(COMFY_DIR),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    )
    pid_file.write_text(str(proc.pid), encoding='utf8')
    for _ in range(120):
        try:
            r = s.get(f'http://127.0.0.1:{remote_port}/system_stats', timeout=2)
            if r.status_code == 200:
                return
        except Exception:
            pass
        if proc.poll() is not None:
            tail = (ROOT / 'comfyui.log').read_text(encoding='utf8', errors='replace').splitlines()[-15:]
            raise RuntimeError('ComfyUI 启动失败：' + ' | '.join(tail[-5:]))
        time.sleep(1)
    raise RuntimeError('等待 ComfyUI 监听超时')


def main():
    lock_file = (ROOT / 'worker.lock').open('w')
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('[h3-comfy] another worker holds lock, exiting', flush=True)
        return

    cfg = json.loads((ROOT / 'deployment.json').read_text(encoding='utf8'))
    weight_dir = Path(cfg['weight_dir'])
    remote_port = int(cfg.get('remote_port', 18196))
    for sub in ('diffusion_models', 'text_encoders', 'vae', 'loras'):
        (weight_dir / sub).mkdir(parents=True, exist_ok=True)

    _ensure_system_tools()
    _install_comfyui()

    # Download all models concurrently (ModelScope files + multi-stream Ultra-Heretic CLIP)
    total_bytes = sum(int(item['expected_bytes']) for item in MODEL_MANIFEST)
    done_bytes = 0
    done_files = 0
    lock = threading.Lock()
    started = time.monotonic()
    last_emit = 0.0

    def bump(delta):
        nonlocal done_bytes, last_emit
        with lock:
            done_bytes = max(0, done_bytes + int(delta))
            now = time.monotonic()
            if now - last_emit >= 2.0:
                last_emit = now
                bps = int(done_bytes / max(now - started, 1.0))
                _save_status(
                    'downloading_model',
                    completed=done_bytes,
                    total=total_bytes,
                    bytes_per_second=bps,
                    detail=f'{done_files}/{len(MODEL_MANIFEST)} 文件 · {done_bytes / (1024**3):.1f}/{total_bytes / (1024**3):.1f} GiB',
                )

    _save_status(
        'downloading_model',
        completed=0,
        total=total_bytes,
        detail=f'0/{len(MODEL_MANIFEST)} 文件（魔搭直连 + aria2 8线程加速）',
    )

    def task(item):
        nonlocal done_files
        dest = weight_dir / item['rel']
        src = _download_stream(dest, item['urls'], item['expected_bytes'], item['multi_stream'], bump)
        with lock:
            done_files += 1
            _save_status(
                'downloading_model',
                completed=done_bytes,
                total=total_bytes,
                detail=f'已完成 {done_files}/{len(MODEL_MANIFEST)}：{item["label"]} ({src})',
            )
        return item['rel'], src

    with ThreadPoolExecutor(max_workers=3) as pool:
        futs = [pool.submit(task, item) for item in MODEL_MANIFEST]
        for fut in as_completed(futs):
            fut.result()

    _write_comfy_config_and_workflows(weight_dir)
    _start_comfyui(remote_port)
    _save_status('ready', detail='ComfyUI + MiniMax-H3 (Ultra-Heretic INT8 ConvRot) 已就绪')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        _save_status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
