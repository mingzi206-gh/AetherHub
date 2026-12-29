"""Universal Diffusers Media inference engine (Text/Image-to-Image & Text/Image-to-Video)."""

VIDEO_PIPELINES = {'text-to-video', 'image-to-video', 'video-to-video'}
_VIDEO_HINTS = ('wan2', 'wan-2', 'ltx-video', 'cogvideo', 'hunyuanvideo', 'mochi-1', 'svd', 'skyreels', 'animate-diff')


def detect_media_task(repository: str = '', pipeline: str | None = None, tags=None) -> str | None:
    pipe = str(pipeline or '').strip().lower()
    tag_set = {str(t).strip().lower() for t in (tags or []) if isinstance(t, str)}
    low = str(repository or '').lower()
    if pipe in VIDEO_PIPELINES or bool(tag_set & VIDEO_PIPELINES) or any(tok in low for tok in _VIDEO_HINTS):
        return 'video'
    if pipe in {'text-to-image', 'image-to-image', 'image-editing'} or bool(tag_set & {'diffusers', 'text-to-image'}):
        return 'image'
    return None


_MEDIA_WORKER_TEMPLATE = r'''"""Self-contained Diffusers Media OpenAI-compatible worker (/v1/images/* & /v1/videos/*)."""
import base64
import gc
import io
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import uuid

os.environ.setdefault('MALLOC_ARENA_MAX', '2')
os.environ.setdefault('PYTORCH_HIP_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.7')

ROOT = Path(__file__).resolve().parent


def _cgroup_ram_stats():
    limit = current = None
    for p in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
        try:
            raw = Path(p).read_text(encoding='utf8').strip()
            if raw and raw != 'max':
                v = int(raw)
                if 0 < v < (1 << 50):
                    limit = v
                    break
        except (OSError, ValueError):
            pass
    for p in ('/sys/fs/cgroup/memory.current', '/sys/fs/cgroup/memory/memory.usage_in_bytes'):
        try:
            raw = Path(p).read_text(encoding='utf8').strip()
            if raw.isdigit():
                current = int(raw)
                break
        except (OSError, ValueError):
            pass
    return limit, current


def _is_cgroup_tight():
    limit, _ = _cgroup_ram_stats()
    return limit is not None and limit <= 64 * (1024 ** 3)


def _relieve_memory():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _load_hub_tokens():
    token_file = ROOT / '.hub-tokens.json'
    if not token_file.is_file():
        return {}
    try:
        data = json.loads(token_file.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def main():
    try:
        Path(f'/proc/{os.getpid()}/oom_score_adj').write_text('500', encoding='utf8')
    except OSError:
        pass
    cfg = json.loads((ROOT / 'deployment.json').read_text(encoding='utf8'))
    tokens = _load_hub_tokens()
    if tokens.get('hf_token'):
        os.environ['HF_TOKEN'] = tokens['hf_token']
    task_mode = str(cfg.get('task') or 'image').strip().lower()
    repo = str((cfg.get('artifact') or {}).get('repository') or cfg.get('repository') or '')
    alias = str(cfg.get('alias') or repo)
    port = int(cfg['remote_port'])

    def save(stage, **kwargs):
        p = ROOT / 'status.tmp'
        p.write_text(json.dumps(dict(stage=stage, model=alias, engine='media', task=task_mode, **kwargs), ensure_ascii=False), encoding='utf8')
        p.replace(ROOT / 'status.json')

    keyfile = ROOT / 'api-key'
    if not keyfile.exists():
        keyfile.write_text('sk-' + secrets.token_urlsafe(32), encoding='utf8')
    keyfile.chmod(0o600)
    api_key = keyfile.read_text(encoding='utf8').strip()

    try:
        from aiohttp import web
    except ImportError:
        save('installing_media_deps')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'aiohttp'], check=True, timeout=300)
        from aiohttp import web

    state = {'pipe': None, 'jobs': {}}
    gpu_lock = threading.Lock()

    def _load_pipeline():
        save('loading_model')
        import torch
        from diffusers import AutoPipelineForText2Image, DiffusionPipeline
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        cls = DiffusionPipeline if task_mode == 'video' else AutoPipelineForText2Image
        pipe = cls.from_pretrained(repo, torch_dtype=dtype)
        if torch.cuda.is_available():
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to('cuda')
        state['pipe'] = pipe

    def _auth_ok(request):
        return request.headers.get('Authorization', '') == 'Bearer ' + api_key

    async def health(request):
        return web.json_response({'status': 'ok', 'engine': 'media', 'task': task_mode})

    async def models(request):
        if not _auth_ok(request):
            return web.json_response({'error': {'message': 'Unauthorized'}}, status=401)
        return web.json_response({'object': 'list', 'data': [{'id': alias, 'object': 'model', 'owned_by': 'aetherhub-media'}]})

    async def images_generations(request):
        if not _auth_ok(request):
            return web.json_response({'error': {'message': 'Unauthorized'}}, status=401)
        body = await request.json()
        prompt = str((body or {}).get('prompt') or '').strip()
        if not prompt:
            return web.json_response({'error': {'message': 'prompt is required'}}, status=400)
        size = str((body or {}).get('size') or '1024x1024')
        w, h = (int(x) for x in size.lower().split('x', 1)) if 'x' in size.lower() else (1024, 1024)
        steps = int((body or {}).get('steps') or 24)
        allow_unsafe = bool((body or {}).get('allow_unsafe_oom'))
        if _is_cgroup_tight() and not allow_unsafe and (w * h > 2048 * 2048 or max(w, h) > 2560):
            return web.json_response(
                {'error': {'message': f'AetherHub OOM Guard: image size {w}x{h} exceeds safe 55 GiB cgroup ceiling (max 2048x2048). Pass allow_unsafe_oom=true to override.'}},
                status=400,
            )
        with gpu_lock:
            _relieve_memory()
            result = state['pipe'](prompt=prompt, width=w, height=h, num_inference_steps=steps)
            _relieve_memory()
        img = result.images[0]
        buf = io.BytesIO()
        img.save(buf, format='PNG')
        return web.json_response({
            'created': int(time.time()),
            'data': [{'b64_json': base64.b64encode(buf.getvalue()).decode('ascii')}],
        })

    def _run_video_job(job_id, prompt, num_frames, steps, width=None, height=None):
        try:
            from diffusers.utils import export_to_video
            kwargs = {'prompt': prompt, 'num_frames': num_frames, 'num_inference_steps': steps}
            if width and height:
                kwargs['width'] = int(width)
                kwargs['height'] = int(height)
            with gpu_lock:
                _relieve_memory()
                out = state['pipe'](**kwargs)
                _relieve_memory()
            frames = out.frames[0]
            out_path = ROOT / 'outputs' / f'{job_id}.mp4'
            out_path.parent.mkdir(parents=True, exist_ok=True)
            export_to_video(frames, str(out_path), fps=16)
            state['jobs'][job_id].update(status='completed', output_path=str(out_path), finished_at=int(time.time()))
        except Exception as exc:
            _relieve_memory()
            state['jobs'][job_id].update(status='failed', error=str(exc)[:300], finished_at=int(time.time()))

    async def videos_generations(request):
        if not _auth_ok(request):
            return web.json_response({'error': {'message': 'Unauthorized'}}, status=401)
        body = await request.json()
        prompt = str((body or {}).get('prompt') or '').strip()
        if not prompt:
            return web.json_response({'error': {'message': 'prompt is required'}}, status=400)
        num_frames = int((body or {}).get('num_frames') or 49)
        steps = int((body or {}).get('steps') or 25)
        width = int((body or {}).get('width') or 0) or None
        height = int((body or {}).get('height') or 0) or None
        allow_unsafe = bool((body or {}).get('allow_unsafe_oom'))
        if _is_cgroup_tight() and not allow_unsafe:
            eff_w = width or 832
            eff_h = height or 480
            if (eff_w * eff_h) > (720 * 1280) or max(eff_w, eff_h) > 1280 or (eff_w * eff_h * num_frames) > (720 * 1280 * 121) or num_frames > 241:
                return web.json_response(
                    {'error': {'message': f'AetherHub OOM Guard: video request {eff_w}x{eff_h}x{num_frames}f exceeds safe 55 GiB cgroup ceiling (<=720x1280, <=121f at 720p). Pass allow_unsafe_oom=true to override.'}},
                    status=400,
                )
        job_id = 'vid_' + uuid.uuid4().hex[:16]
        state['jobs'][job_id] = {'id': job_id, 'object': 'video.job', 'model': alias, 'status': 'running', 'created': int(time.time())}
        threading.Thread(target=_run_video_job, args=(job_id, prompt, num_frames, steps, width, height), daemon=True).start()
        return web.json_response(state['jobs'][job_id], status=202)

    async def videos_status(request):
        if not _auth_ok(request):
            return web.json_response({'error': {'message': 'Unauthorized'}}, status=401)
        job_id = request.match_info['job_id']
        job = state['jobs'].get(job_id)
        if not job:
            return web.json_response({'error': {'message': 'Video job not found'}}, status=404)
        payload = dict(job)
        out_path = payload.pop('output_path', None)
        if payload.get('status') == 'completed' and out_path and Path(out_path).is_file():
            if request.query.get('include_b64') == '1':
                payload['b64_mp4'] = base64.b64encode(Path(out_path).read_bytes()).decode('ascii')
            payload['bytes'] = Path(out_path).stat().st_size
        return web.json_response(payload)

    try:
        _load_pipeline()
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.router.add_get('/health', health)
        app.router.add_get('/v1/models', models)
        app.router.add_post('/v1/images/generations', images_generations)
        app.router.add_post('/v1/videos/generations', videos_generations)
        app.router.add_get('/v1/videos/{job_id}', videos_status)
        (ROOT / 'server.pid').write_text(str(os.getpid()), encoding='utf8')
        save('ready')
        web.run_app(app, host='127.0.0.1', port=port, access_log=None)
    except Exception as exc:
        save('failed', error=str(exc)[:250])
        raise SystemExit(1)


if __name__ == '__main__':
    main()
'''


def build_media_worker_source() -> str:
    return _MEDIA_WORKER_TEMPLATE
