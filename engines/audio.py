"""Universal OpenAI-compatible Audio inference engine (ASR /v1/audio/transcriptions + TTS /v1/audio/speech)."""
import os

_AUDIO_ASR_PIPELINES = {'automatic-speech-recognition'}
_AUDIO_TTS_PIPELINES = {'text-to-speech', 'text-to-audio'}


def resolve_trust_remote_code(explicit: bool | None = None) -> bool:
    """Default False; enable trust_remote_code only via explicit confirmation or AETHERHUB_TRUST_REMOTE_CODE=1."""
    if isinstance(explicit, bool):
        return explicit
    return str(os.environ.get('AETHERHUB_TRUST_REMOTE_CODE') or '').strip().lower() in {'1', 'true', 'yes', 'on'}


def detect_audio_task(repository: str = '', pipeline: str | None = None, tags=None) -> str | None:
    pipe = str(pipeline or '').strip().lower()
    tag_set = {str(t).strip().lower() for t in (tags or []) if isinstance(t, str)}
    low = str(repository or '').lower()
    if (
        pipe in _AUDIO_ASR_PIPELINES
        or bool(tag_set & {'automatic-speech-recognition', 'whisper', 'faster-whisper', 'sensevoice'})
        or any(tok in low for tok in ('whisper', 'sensevoice', 'paraformer', 'funasr', 'canary-1b'))
    ):
        return 'asr'
    if (
        pipe in _AUDIO_TTS_PIPELINES
        or bool(tag_set & {'text-to-speech', 'tts', 'kokoro', 'f5-tts', 'cosyvoice'})
        or any(tok in low for tok in ('kokoro', 'f5-tts', 'cosyvoice', 'chattts', 'orpheus-tts', 'bark', 'melotts', 'qwen-tts', 'tts'))
    ):
        return 'tts'
    return None


_AUDIO_WORKER_TEMPLATE = r'''"""Self-contained OpenAI-compatible Audio worker (/v1/audio/transcriptions & /v1/audio/speech)."""
import io
import json
import os
from pathlib import Path
import secrets
import struct
import subprocess
import sys
import tempfile
import wave

ROOT = Path(__file__).resolve().parent


def _load_hub_tokens():
    token_file = ROOT / '.hub-tokens.json'
    if not token_file.is_file():
        return {}
    try:
        data = json.loads(token_file.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _pcm_to_wav_bytes(samples, sample_rate):
    import numpy as np
    arr = np.asarray(samples, dtype=np.float32).squeeze()
    arr = np.clip(arr, -1.0, 1.0)
    pcm = (arr * 32767.0).astype('<i2').tobytes()
    buf = io.BytesIO()
    with wave.open(buf, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)
    return buf.getvalue()


def main():
    cfg = json.loads((ROOT / 'deployment.json').read_text(encoding='utf8'))
    tokens = _load_hub_tokens()
    if tokens.get('hf_token'):
        os.environ['HF_TOKEN'] = tokens['hf_token']
    task_mode = str(cfg.get('task') or 'asr').strip().lower()
    repo = str((cfg.get('artifact') or {}).get('repository') or cfg.get('repository') or '')
    alias = str(cfg.get('alias') or repo)
    port = int(cfg['remote_port'])

    def save(stage, **kwargs):
        p = ROOT / 'status.tmp'
        p.write_text(json.dumps(dict(stage=stage, model=alias, engine='audio', task=task_mode, **kwargs), ensure_ascii=False), encoding='utf8')
        p.replace(ROOT / 'status.json')

    keyfile = ROOT / 'api-key'
    if not keyfile.exists():
        keyfile.write_text('sk-' + secrets.token_urlsafe(32), encoding='utf8')
    keyfile.chmod(0o600)
    api_key = keyfile.read_text(encoding='utf8').strip()

    try:
        from aiohttp import web
    except ImportError:
        save('installing_audio_deps')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'aiohttp'], check=True, timeout=300)
        from aiohttp import web

    engine_state = {'backend': None, 'model': None}

    def _resolve_trust_remote_code():
        art = cfg.get('artifact') if isinstance(cfg.get('artifact'), dict) else {}
        explicit = cfg.get('trust_remote_code')
        if explicit is None:
            explicit = art.get('trust_remote_code')
        if isinstance(explicit, bool):
            return explicit
        return str(os.environ.get('AETHERHUB_TRUST_REMOTE_CODE') or '').strip().lower() in {'1', 'true', 'yes', 'on'}

    def _load_model():
        save('loading_model')
        trust_remote_code = _resolve_trust_remote_code()
        if task_mode == 'asr':
            try:
                from faster_whisper import WhisperModel
                import torch
                dev = 'cuda' if torch.cuda.is_available() else 'cpu'
                ctype = 'float16' if dev == 'cuda' else 'int8'
                engine_state['model'] = WhisperModel(repo, device=dev, compute_type=ctype)
                engine_state['backend'] = 'faster-whisper'
                return
            except Exception:
                pass
            from transformers import pipeline
            import torch
            dev = 0 if torch.cuda.is_available() else -1
            engine_state['model'] = pipeline('automatic-speech-recognition', model=repo, device=dev, trust_remote_code=trust_remote_code)
            engine_state['backend'] = 'transformers-asr'
        else:
            from transformers import pipeline
            import torch
            dev = 0 if torch.cuda.is_available() else -1
            engine_state['model'] = pipeline('text-to-speech', model=repo, device=dev, trust_remote_code=trust_remote_code)
            engine_state['backend'] = 'transformers-tts'

    def _auth_ok(request):
        return request.headers.get('Authorization', '') == 'Bearer ' + api_key

    async def health(request):
        return web.json_response({'status': 'ok', 'engine': 'audio', 'task': task_mode, 'backend': engine_state['backend']})

    async def models(request):
        if not _auth_ok(request):
            return web.json_response({'error': {'message': 'Unauthorized'}}, status=401)
        return web.json_response({'object': 'list', 'data': [{'id': alias, 'object': 'model', 'owned_by': 'aetherhub-audio'}]})

    async def transcriptions(request):
        if not _auth_ok(request):
            return web.json_response({'error': {'message': 'Unauthorized'}}, status=401)
        if task_mode != 'asr':
            return web.json_response({'error': {'message': 'This audio service is not an ASR model'}}, status=400)
        reader = await request.multipart()
        audio_bytes = b''
        filename = 'audio.wav'
        language = None
        async for field in reader:
            if field.name == 'file':
                filename = field.filename or filename
                audio_bytes = await field.read()
            elif field.name == 'language':
                language = (await field.text()).strip() or None
        if not audio_bytes:
            return web.json_response({'error': {'message': 'Missing audio file'}}, status=400)
        suffix = Path(filename).suffix or '.wav'
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
            tf.write(audio_bytes)
            tmp_path = tf.name
        try:
            if engine_state['backend'] == 'faster-whisper':
                segments, _info = engine_state['model'].transcribe(tmp_path, language=language)
                text = ''.join(seg.text for seg in segments).strip()
            else:
                out = engine_state['model'](tmp_path)
                text = out.get('text', '') if isinstance(out, dict) else str(out)
            return web.json_response({'text': text})
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    async def speech(request):
        if not _auth_ok(request):
            return web.json_response({'error': {'message': 'Unauthorized'}}, status=401)
        if task_mode != 'tts':
            return web.json_response({'error': {'message': 'This audio service is not a TTS model'}}, status=400)
        body = await request.json()
        text = str((body or {}).get('input') or '').strip()
        if not text:
            return web.json_response({'error': {'message': 'Missing input text'}}, status=400)
        out = engine_state['model'](text)
        wav_bytes = _pcm_to_wav_bytes(out['audio'], out.get('sampling_rate', 24000))
        return web.Response(body=wav_bytes, content_type='audio/wav')

    try:
        _load_model()
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_get('/health', health)
        app.router.add_get('/v1/models', models)
        app.router.add_post('/v1/audio/transcriptions', transcriptions)
        app.router.add_post('/v1/audio/speech', speech)
        (ROOT / 'server.pid').write_text(str(os.getpid()), encoding='utf8')
        save('ready', backend=engine_state['backend'])
        web.run_app(app, host='127.0.0.1', port=port, access_log=None)
    except Exception as exc:
        save('failed', error=str(exc)[:250])
        raise SystemExit(1)


if __name__ == '__main__':
    main()
'''


def build_audio_worker_source() -> str:
    return _AUDIO_WORKER_TEMPLATE
