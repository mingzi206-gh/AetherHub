"""Day-0 vLLM OpenAI-compatible inference engine for native Safetensors / FP8 / AWQ / GPTQ models."""
import os
import re

DEFAULT_VLLM_VERSION = 'latest'


def resolve_trust_remote_code(explicit: bool | None = None) -> bool:
    """Default False; enable trust_remote_code only via explicit confirmation or AETHERHUB_TRUST_REMOTE_CODE=1."""
    if isinstance(explicit, bool):
        return explicit
    return str(os.environ.get('AETHERHUB_TRUST_REMOTE_CODE') or '').strip().lower() in {'1', 'true', 'yes', 'on'}


def infer_vllm_quantization(repository: str = '', tags=None) -> str | None:
    hay = f"{repository} {' '.join(str(t) for t in (tags or []))}".lower()
    if 'awq' in hay:
        return 'awq'
    if 'gptq' in hay:
        return 'gptq'
    if 'fp8' in hay:
        return 'fp8'
    return None


def infer_vllm_tool_call_parser(repository: str = '', family: str = '') -> str | None:
    """Select an appropriate vLLM --tool-call-parser for Agent function calling."""
    hay = f'{repository} {family}'.lower()
    if any(tok in hay for tok in ('qwen', 'qwq', 'hermes', 'muse', 'glm')):
        return 'hermes'
    if 'deepseek' in hay:
        return 'deepseek_v3'
    if 'llama-3' in hay or 'llama3' in hay or 'llama-4' in hay:
        return 'llama3_json'
    if 'mistral' in hay or 'devstral' in hay or 'mixtral' in hay:
        return 'mistral'
    return None


def build_vllm_cli_args(
    *,
    python_exe: str,
    repository: str,
    revision: str | None,
    alias: str,
    port: int,
    api_key: str,
    context: int,
    quantization: str | None = None,
    task: str = 'chat',
    gpu_memory_utilization: float = 0.90,
    tensor_parallel_size: int = 1,
    tool_call_parser: str | None = None,
    trust_remote_code: bool | None = None,
) -> list[str]:
    args = [
        str(python_exe),
        '-m', 'vllm.entrypoints.openai.api_server',
        '--model', str(repository),
        '--served-model-name', str(alias),
        '--host', '127.0.0.1',
        '--port', str(int(port)),
        '--max-model-len', str(int(context)),
        '--gpu-memory-utilization', f'{gpu_memory_utilization:.2f}',
    ]
    if resolve_trust_remote_code(trust_remote_code):
        args.append('--trust-remote-code')
    if revision and re.fullmatch(r'[0-9a-f]{40}', str(revision)):
        args.extend(['--revision', str(revision)])
    if api_key:
        args.extend(['--api-key', str(api_key)])
    if quantization:
        args.extend(['--quantization', str(quantization)])
    if tensor_parallel_size > 1:
        args.extend(['--tensor-parallel-size', str(int(tensor_parallel_size))])
    task_mode = str(task or 'chat').strip().lower()
    if task_mode == 'embedding':
        args.extend(['--task', 'embed'])
    elif task_mode == 'rerank':
        args.extend(['--task', 'score'])
    else:
        parser = tool_call_parser or infer_vllm_tool_call_parser(repository)
        if parser:
            args.extend(['--enable-auto-tool-choice', '--tool-call-parser', parser])
    return args


_VLLM_WORKER_TEMPLATE = r'''"""Self-contained vLLM OpenAI server worker (CUDA / ROCm; Day-0 Safetensors / FP8 / AWQ / GPTQ)."""
import fcntl
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time

import requests
from model_artifacts import warmup_openai_endpoint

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


def _ensure_vllm_python(save):
    if subprocess.run([sys.executable, '-c', 'import vllm'], capture_output=True).returncode == 0:
        return sys.executable
    venv_dir = ROOT.parent / 'ai-workbench-cache' / 'vllm-venv'
    venv_py = venv_dir / 'bin/python'
    if venv_py.is_file() and subprocess.run([str(venv_py), '-c', 'import vllm'], capture_output=True).returncode == 0:
        return str(venv_py)
    save('installing_vllm')
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    if not venv_py.is_file():
        subprocess.run([sys.executable, '-m', 'venv', '--system-site-packages', str(venv_dir)], check=True, timeout=180)
    subprocess.run([str(venv_py), '-m', 'pip', 'install', '--no-cache-dir', 'vllm'], check=True, timeout=1200)
    return str(venv_py)


def main():
    cfg = json.loads((ROOT / 'deployment.json').read_text(encoding='utf8'))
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
        p.write_text(json.dumps(dict(stage=stage, model=cfg['alias'], engine='vllm', **kwargs), ensure_ascii=False), encoding='utf8')
        p.replace(ROOT / 'status.json')
        print(stage, flush=True)

    try:
        save('checking')
        port = int(cfg['remote_port'])
        keyfile = ROOT / 'api-key'
        if not keyfile.exists():
            keyfile.write_text('sk-' + secrets.token_urlsafe(32), encoding='utf8')
        keyfile.chmod(0o600)
        api_key = keyfile.read_text(encoding='utf8').strip()

        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', port)) == 0:
                r = client.get(f'http://127.0.0.1:{port}/v1/models', headers={'Authorization': 'Bearer ' + api_key}, timeout=10)
                if r.ok and cfg['alias'] in [x.get('id') for x in r.json().get('data', [])]:
                    save('ready')
                    return
                raise RuntimeError('Selected port belongs to another process; it was preserved')

        py_exe = _ensure_vllm_python(save)
        artifact = cfg.get('artifact') or {}
        repo = artifact.get('repository') or cfg.get('repository')
        rev = artifact.get('revision')
        task_mode = str(cfg.get('task') or artifact.get('task') or 'chat').strip().lower()

        def _resolve_trust_remote_code(cfg_obj, art_obj):
            explicit = cfg_obj.get('trust_remote_code')
            if explicit is None and isinstance(art_obj, dict):
                explicit = art_obj.get('trust_remote_code')
            if isinstance(explicit, bool):
                return explicit
            return str(os.environ.get('AETHERHUB_TRUST_REMOTE_CODE') or '').strip().lower() in {'1', 'true', 'yes', 'on'}

        default_util = 0.90
        for _cg_p in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
            try:
                _cg_raw = Path(_cg_p).read_text(encoding='utf8').strip()
                if _cg_raw and _cg_raw != 'max' and 0 < int(_cg_raw) <= 64 * (1024 ** 3):
                    default_util = 0.85
                    break
            except (OSError, ValueError):
                pass
        args = [
            py_exe, '-m', 'vllm.entrypoints.openai.api_server',
            '--model', str(repo),
            '--served-model-name', str(cfg['alias']),
            '--host', '127.0.0.1',
            '--port', str(port),
            '--max-model-len', str(cfg['context']),
            '--gpu-memory-utilization', str(cfg.get('gpu_memory_utilization', default_util)),
            '--api-key', api_key,
        ]
        if _resolve_trust_remote_code(cfg, artifact):
            args.append('--trust-remote-code')
        if rev and len(str(rev)) == 40:
            args.extend(['--revision', str(rev)])
        if cfg.get('quantization'):
            args.extend(['--quantization', str(cfg['quantization'])])
        if task_mode == 'embedding':
            args.extend(['--task', 'embed'])
        elif task_mode == 'rerank':
            args.extend(['--task', 'score'])
        else:
            hay = f"{repo} {cfg.get('family', '')}".lower()
            parser = cfg.get('tool_call_parser')
            if not parser:
                if any(tok in hay for tok in ('qwen', 'qwq', 'hermes', 'muse', 'glm')):
                    parser = 'hermes'
                elif 'deepseek' in hay:
                    parser = 'deepseek_v3'
                elif 'llama-3' in hay or 'llama3' in hay or 'llama-4' in hay:
                    parser = 'llama3_json'
                elif 'mistral' in hay or 'devstral' in hay or 'mixtral' in hay:
                    parser = 'mistral'
            if parser:
                args.extend(['--enable-auto-tool-choice', '--tool-call-parser', str(parser)])

        env = os.environ.copy()
        tokens = _load_hub_tokens()
        if tokens.get('hf_token'):
            env['HF_TOKEN'] = tokens['hf_token']
            env['HUGGING_FACE_HUB_TOKEN'] = tokens['hf_token']
        if artifact.get('source_platform') == 'modelscope':
            env['VLLM_USE_MODELSCOPE'] = 'True'
            if tokens.get('modelscope_token'):
                env['MODELSCOPE_API_TOKEN'] = tokens['modelscope_token']
        env.setdefault('HF_HUB_CACHE', str(Path(cfg.get('weight_dir') or (ROOT / 'hf-cache'))))
        env.setdefault('MALLOC_ARENA_MAX', '2')
        env.setdefault('PYTORCH_HIP_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.7')

        save('loading_model', context_length=cfg['context'])
        log_path = ROOT / 'server.log'
        with log_path.open('ab') as log:
            process = subprocess.Popen(
                args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
            )
        try:
            Path(f'/proc/{process.pid}/oom_score_adj').write_text('500', encoding='utf8')
        except OSError:
            pass
        (ROOT / 'server.pid').write_text(str(process.pid), encoding='utf8')
        (ROOT / 'server.meta.json').write_text(
            json.dumps(
                {
                    'pid': process.pid,
                    'engine': 'vllm',
                    'module': 'vllm.entrypoints.openai.api_server',
                    'port': port,
                    'model': cfg['alias'],
                },
                ensure_ascii=False,
            ),
            encoding='utf8',
        )

        base = f'http://127.0.0.1:{port}'
        for _ in range(360):
            if process.poll() is not None:
                tail = log_path.read_text(errors='replace')[-800:] if log_path.exists() else ''
                raise RuntimeError('vLLM exited during model load: ' + tail.strip()[-180:])
            try:
                if client.get(base + '/health', timeout=3).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise RuntimeError('vLLM server startup timeout')

        warmup = warmup_openai_endpoint(client, base, api_key, cfg['alias'], timeout=60, task=task_mode)
        save('ready', actual_context=cfg['context'], warmup=warmup)
    except Exception as exc:
        if process is not None and process.poll() is None:
            process.terminate()
        save('failed', error=str(exc)[:250])
        raise SystemExit(1)
    finally:
        client.close()


if __name__ == '__main__':
    main()
'''


def build_vllm_worker_source() -> str:
    return _VLLM_WORKER_TEMPLATE
