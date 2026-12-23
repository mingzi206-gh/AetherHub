"""Colab A100 CUDA setup & download worker for ComfyUI + MiniMax-H3 INT8 ConvRot + Ultra-Heretic CLIP + Cloudflare Tunnel."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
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

ROOT = Path('/content/colab-h3-comfy')
COMFY_DIR = ROOT / 'ComfyUI'
MODEL_DIR = ROOT / 'models'
PY = sys.executable

MODEL_MANIFEST = (
    {
        'rel': 'text_encoders/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors',
        'label': 'Qwen3-VL-32B Ultra-Heretic INT8 ConvRot CLIP',
        'expected_bytes': 26363476151,
        'url': 'https://huggingface.co/ethanfel/Qwen3-VL-32B-Ultra-Heretic-H3-ComfyUI-INT8-ConvRot/resolve/main/qwen3vl_32b_h3_ultra_uncensored_heretic_int8_convrot.safetensors',
    },
    {
        'rel': 'diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors',
        'label': 'MiniMax-H3 FL2VA INT8 ConvRot DiT',
        'expected_bytes': 34039590000,
        'url': 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors',
    },
    {
        'rel': 'vae/minimax_h3_video_vae_fp16.safetensors',
        'label': 'MiniMax-H3 Video VAE FP16',
        'expected_bytes': 5200000000,
        'url': 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors',
    },
    {
        'rel': 'vae/minimax_h3_audio_vae_fp32.safetensors',
        'label': 'MiniMax-H3 Audio VAE FP32',
        'expected_bytes': 600000000,
        'url': 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors',
    },
    {
        'rel': 'loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
        'label': 'MiniMax-H3 4-Step Turbo LoRA',
        'expected_bytes': 1950000000,
        'url': 'https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors',
    },
    {
        'rel': 'loras/pi_h3_4step_adapter.safetensors',
        'label': 'pi-H3 4-Step LoRA',
        'expected_bytes': 503000000,
        'url': 'https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_4step_adapter/diffusion_pytorch_model.safetensors',
    },
    {
        'rel': 'loras/pi_h3_2step_adapter.safetensors',
        'label': 'pi-H3 2-Step LoRA',
        'expected_bytes': 503000000,
        'url': 'https://huggingface.co/Lakonik/pi-H3/resolve/main/pi_h3_2step_adapter/diffusion_pytorch_model.safetensors',
    },
)

DEFAULT_T2VA_WORKFLOW_UI = {
    'last_node_id': 15,
    'last_link_id': 18,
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
    ROOT.mkdir(parents=True, exist_ok=True)
    payload = dict(stage=stage, updated_at=time.time(), **kwargs)
    tmp = ROOT / 'status.tmp'
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf8')
    tmp.replace(ROOT / 'status.json')
    print(f'[colab-h3] {stage} {kwargs}', flush=True)


def _install_comfyui():
    if not (COMFY_DIR / 'main.py').is_file():
        _save_status('installing_runtime', detail='克隆最新官方 ComfyUI')
        if COMFY_DIR.exists():
            shutil.rmtree(COMFY_DIR, ignore_errors=True)
        subprocess.run(
            ['git', 'clone', '--depth', '1', 'https://github.com/comfyanonymous/ComfyUI.git', str(COMFY_DIR)],
            check=True,
            timeout=180,
        )
    marker = ROOT / '.comfy_deps_installed'
    if not marker.is_file():
        _save_status('installing_runtime', detail='安装 ComfyUI CUDA 依赖（comfy-kitchen / comfy-aimdo / av）')
        req_src = COMFY_DIR / 'requirements.txt'
        skip_pat = re.compile(
            r'^\s*(torch|torchvision|torchaudio|triton|torchsde|comfyui-workflow-templates|comfyui-embedded-docs)\b',
            re.I,
        )
        lines = [
            raw for raw in req_src.read_text(encoding='utf8').splitlines()
            if raw.strip() and not raw.strip().startswith('#') and not skip_pat.match(raw.strip())
        ]
        for extra in ('av', 'aiohttp', 'safetensors', 'hf_transfer'):
            if not any(l.lower().startswith(extra) for l in lines):
                lines.append(extra)
        req_out = ROOT / 'requirements-colab.txt'
        req_out.write_text('\n'.join(lines) + '\n', encoding='utf8')
        subprocess.run([PY, '-m', 'pip', 'install', '--no-cache-dir', '-q', '-r', str(req_out)], check=True, timeout=480)
        subprocess.run([PY, '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '-q', 'torchsde', 'trampoline'], check=False, timeout=120)
        marker.write_text('ok', encoding='utf8')


def _ensure_cloudflared():
    bin_path = ROOT / 'cloudflared'
    if bin_path.is_file() and bin_path.stat().st_size > 1_000_000:
        bin_path.chmod(0o755)
        return bin_path
    _save_status('installing_runtime', detail='下载 cloudflared 隧道客户端')
    r = requests.get(
        'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64',
        timeout=(15, 120),
    )
    r.raise_for_status()
    bin_path.write_bytes(r.content)
    bin_path.chmod(0o755)
    return bin_path


def _download_ranged_parallel(dest: Path, url: str, expected_size: int, progress_cb, *, chunks: int = 8):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_size <= 0 or abs(dest.stat().st_size - expected_size) < max(1024 * 1024, int(expected_size * 0.05)):
            progress_cb(dest.stat().st_size)
            return 'cached'

    sess = requests.Session()
    head = sess.head(url, allow_redirects=True, timeout=25)
    total = int(head.headers.get('Content-Length') or 0)
    final_url = head.url or url
    accepts = (head.headers.get('Accept-Ranges') or '').lower() == 'bytes'
    part = dest.with_name(dest.name + '.part')

    if head.status_code == 200 and total >= 128 * 1024 * 1024 and accepts:
        chunk_size = (total + chunks - 1) // chunks
        ranges = [(i, i * chunk_size, min(total - 1, (i + 1) * chunk_size - 1)) for i in range(chunks)]
        with part.open('wb') as fh:
            fh.truncate(total)
        fd = os.open(str(part), os.O_RDWR)
        try:
            def fetch(idx, start, end):
                cs = requests.Session()
                cur = start
                for attempt in range(5):
                    try:
                        with cs.get(final_url, headers={'Range': f'bytes={cur}-{end}'}, stream=True, timeout=(15, 120)) as resp:
                            if resp.status_code not in (200, 206):
                                raise RuntimeError(f'HTTP {resp.status_code}')
                            for block in resp.iter_content(4 * 1024 * 1024):
                                if not block:
                                    continue
                                rem = end - cur + 1
                                if len(block) > rem:
                                    block = block[:rem]
                                os.pwrite(fd, block, cur)
                                cur += len(block)
                                progress_cb(len(block))
                                if cur > end:
                                    break
                        if cur > end:
                            return
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(min(5, attempt + 1))
                raise RuntimeError(f'chunk {idx} failed')

            with ThreadPoolExecutor(max_workers=chunks) as pool:
                futs = [pool.submit(fetch, i, a, b) for i, a, b in ranges]
                for f in as_completed(futs):
                    f.result()
        finally:
            os.close(fd)
        part.replace(dest)
        return 'hf-8x'

    with sess.get(final_url, stream=True, timeout=(15, 180)) as resp:
        resp.raise_for_status()
        with part.open('wb') as fh:
            for block in resp.iter_content(4 * 1024 * 1024):
                if block:
                    fh.write(block)
                    progress_cb(len(block))
    part.replace(dest)
    return 'hf-1x'


def _write_comfy_config():
    yaml_text = (
        'aetherhub_h3:\n'
        f'    base_path: {MODEL_DIR}\n'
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


def _start_comfyui(port: int = 8188):
    _save_status('loading_model', detail='启动 ComfyUI (CUDA A100)')
    s = requests.Session()
    try:
        if s.get(f'http://127.0.0.1:{port}/system_stats', timeout=3).status_code == 200:
            return
    except Exception:
        pass
    subprocess.run(['pkill', '-f', f'{COMFY_DIR}/main.py'], capture_output=True)
    time.sleep(1.0)
    log_f = (ROOT / 'comfyui.log').open('ab')
    proc = subprocess.Popen(
        [
            PY, '-u', str(COMFY_DIR / 'main.py'),
            '--listen', '127.0.0.1',
            '--port', str(port),
            '--cache-none',
            '--fast-disk',
            '--preview-method', 'auto',
            '--disable-auto-launch',
        ],
        cwd=str(COMFY_DIR),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    (ROOT / 'comfyui.pid').write_text(str(proc.pid), encoding='utf8')
    for _ in range(120):
        try:
            if s.get(f'http://127.0.0.1:{port}/system_stats', timeout=2).status_code == 200:
                return
        except Exception:
            pass
        if proc.poll() is not None:
            tail = (ROOT / 'comfyui.log').read_text(encoding='utf8', errors='replace').splitlines()[-12:]
            raise RuntimeError('ComfyUI 启动失败：' + ' | '.join(tail[-5:]))
        time.sleep(1)
    raise RuntimeError('等待 ComfyUI 监听超时')


def _start_tunnel(port: int = 8188):
    cf_bin = _ensure_cloudflared()
    url_file = ROOT / 'cf_url.txt'
    if url_file.is_file():
        old_url = url_file.read_text(encoding='utf8').strip()
        if old_url.startswith('https://'):
            try:
                if requests.get(old_url + '/system_stats', timeout=5).status_code == 200:
                    return old_url
            except Exception:
                pass
    subprocess.run(['pkill', '-f', str(cf_bin)], capture_output=True)
    time.sleep(0.5)
    cf_log = ROOT / 'cloudflared.log'
    cf_log.write_text('', encoding='utf8')
    log_fh = cf_log.open('ab')
    proc = subprocess.Popen(
        [str(cf_bin), 'tunnel', '--url', f'http://127.0.0.1:{port}', '--protocol', 'http2', '--no-autoupdate'],
        cwd=str(ROOT),
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    (ROOT / 'cloudflared.pid').write_text(str(proc.pid), encoding='utf8')
    pat = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com')
    for _ in range(60):
        text = cf_log.read_text(encoding='utf8', errors='replace')
        m = pat.search(text)
        if m:
            url = m.group(0)
            url_file.write_text(url, encoding='utf8')
            # Wait for tunnel DNS/edge propagation
            for _ in range(25):
                try:
                    if requests.get(url + '/system_stats', timeout=5).status_code == 200:
                        return url
                except Exception:
                    time.sleep(1.5)
            return url
        time.sleep(1)
    raise RuntimeError('cloudflared 未能分配公网隧道 URL')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock_file = (ROOT / 'worker.lock').open('w')
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print('[colab-h3] another worker holds lock, exiting', flush=True)
        return

    for sub in ('diffusion_models', 'text_encoders', 'vae', 'loras'):
        (MODEL_DIR / sub).mkdir(parents=True, exist_ok=True)

    _install_comfyui()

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
        detail=f'0/{len(MODEL_MANIFEST)} 文件（Colab 高速专线并行拉取）',
    )

    def task(item):
        nonlocal done_files
        dest = MODEL_DIR / item['rel']
        src = _download_ranged_parallel(dest, item['url'], item['expected_bytes'], bump, chunks=8)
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
        for f in as_completed(futs):
            f.result()

    _write_comfy_config()
    _start_comfyui(8188)
    cf_url = _start_tunnel(8188)
    _save_status('ready', cf_url=cf_url, detail=f'Colab A100 ComfyUI 已就绪：{cf_url}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        _save_status('failed', error=f'{type(exc).__name__}: {exc}')
        raise
