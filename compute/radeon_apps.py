"""Managed Radeon Cloud WebApp / Hugging Face Space deployment, adoption, and scoped shutdown."""
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import urlsplit

import requests

from compute import radeon as radeon_compute
from compute import radeon_env
from compute import radeon_tasks
from compute import recipe_schema
from gateway import Attention, Stopped, session

ROOT = Path(__file__).resolve().parent.parent
BRIDGE_SCRIPT = ROOT / 'compute/radeon_webapp_bridge.py'
RELAY_SCRIPT = ROOT / 'compute/radeon_relay.py'

WEBAPP_PORT_BASE = 18600
WEBAPP_PORT_SPAN = 390
RESERVED_LOCAL_PORTS = {18090, 18189, 18190, 18191, 18192, 18195, 18196, 18197, 18205}

H3_NCNN_ZIP_REL = 'h3-ncnn-vulkan-20261127/h3-ncnn-vulkan-20261127-linux.zip'
H3_NCNN_ZIP_URL = 'https://github.com/nihui/h3-ncnn-vulkan/releases/download/20261127/h3-ncnn-vulkan-20261127-linux.zip'
H3_NCNN_ZIP_SHA256 = '6012f9106c60652ae9e3cb642602b36faba0eb8a222d884854d9f16721a28ef3'

PRESETS = recipe_schema.build_preset_registry()


def preset_for_space(space_id):
    target = str(space_id or '').strip().lower()
    for preset in PRESETS.values():
        if preset['space_id'].lower() == target:
            return dict(preset)
    return None


def _safe_slug(space_id):
    slug = re.sub(r'[^a-z0-9]+', '-', str(space_id or '').lower()).strip('-')[:28].rstrip('-')
    digest = hashlib.sha256(str(space_id or '').lower().encode()).hexdigest()[:6]
    return f'radeon-space-{slug or "app"}-{digest}'


def allocate_webapp_ports(space_id, existing_services=None):
    used = set(RESERVED_LOCAL_PORTS)
    for svc in (existing_services or {}).values():
        if isinstance(svc, dict):
            for key in ('local_port', 'remote_port', 'port'):
                if isinstance(svc.get(key), int):
                    used.add(svc[key])
    seed = int(hashlib.sha256(str(space_id).lower().encode()).hexdigest()[:8], 16) % WEBAPP_PORT_SPAN
    for step in range(WEBAPP_PORT_SPAN):
        port = WEBAPP_PORT_BASE + ((seed + step) % WEBAPP_PORT_SPAN)
        if port not in used:
            return port, port
    raise Attention('本地 WebApp 端口池已满，请先清理不再使用的应用服务。')


def webapp_spec(model_id, *, existing_services=None):
    """Resolve a curated WebApp preset ID or dynamic 'space:<owner>/<space>' into a deployable spec."""
    text = str(model_id or '').strip()
    if text in PRESETS:
        return dict(PRESETS[text])
    if text.startswith('space:'):
        space_id = text.removeprefix('space:').strip()
        if (
            not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', space_id)
            or any(part in {'.', '..'} for part in space_id.split('/'))
        ):
            raise Attention('Hugging Face Space 标识无效，格式应为 owner/space。')
        curated = preset_for_space(space_id)
        if curated:
            return curated
        # Reuse existing port assignment if this space was already registered.
        local_port = remote_port = None
        for svc in (existing_services or {}).values():
            if isinstance(svc, dict) and svc.get('space_id', '').lower() == space_id.lower():
                if isinstance(svc.get('local_port'), int) and isinstance(svc.get('remote_port'), int):
                    local_port, remote_port = svc['local_port'], svc['remote_port']
                    break
        if local_port is None:
            local_port, remote_port = allocate_webapp_ports(space_id, existing_services)
        slug = _safe_slug(space_id)
        remote_root = f'/workspace/{slug}'
        base = f'http://127.0.0.1:{local_port}'
        return recipe_schema.validate_spec_dict({
            'id': f'space:{space_id}',
            'mode': 'space',
            'runtime_kind': 'hf_space',
            'space_id': space_id,
            'title': f'{space_id} · HF Space',
            'provider': 'radeon',
            'platform': 'Radeon Cloud · 48GB',
            'slug': slug,
            'local_port': local_port,
            'remote_port': remote_port,
            'remote_name': slug,
            'remote_root': remote_root,
            'remote_script': f'{remote_root}/terminal-relay.py',
            'remote_processes': [('webapp.pid', 'webapp-runner.py')],
            'health_path': '/',
            'bridge_base': base,
            'ui_url': f'{base}/',
            'entry_links': [{'label': '打开 Space', 'url': f'{base}/'}],
            'min_vram_gib': 16,
            'min_storage_gib': 20,
        })
    if text.startswith('hf-image:'):
        repo_id = text.removeprefix('hf-image:').strip()
        if (
            not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo_id)
            or any(part in {'.', '..'} for part in repo_id.split('/'))
        ):
            raise Attention('Hugging Face 生图模型标识无效，格式应为 owner/repo。')
        local_port = remote_port = None
        for svc in (existing_services or {}).values():
            if isinstance(svc, dict) and svc.get('space_id', '').lower() == repo_id.lower():
                if isinstance(svc.get('local_port'), int) and isinstance(svc.get('remote_port'), int):
                    local_port, remote_port = svc['local_port'], svc['remote_port']
                    break
        if local_port is None:
            local_port, remote_port = allocate_webapp_ports(repo_id, existing_services)
        slug = _safe_slug('img-' + repo_id)
        remote_root = f'/workspace/{slug}'
        base = f'http://127.0.0.1:{local_port}'
        return recipe_schema.validate_spec_dict({
            'id': f'hf-image:{repo_id}',
            'mode': 'diffusers',
            'runtime_kind': 'diffusers_webui',
            'space_id': repo_id,
            'title': f'{repo_id.split("/")[-1]} · 生图 WebUI',
            'provider': 'radeon',
            'platform': 'Radeon Cloud · 48GB',
            'slug': slug,
            'local_port': local_port,
            'remote_port': remote_port,
            'remote_name': slug,
            'remote_root': remote_root,
            'remote_script': f'{remote_root}/terminal-relay.py',
            'remote_processes': [('webapp.pid', 'webapp-runner.py')],
            'health_path': '/',
            'bridge_base': base,
            'ui_url': f'{base}/',
            'entry_links': [{'label': '打开生图界面', 'url': f'{base}/'}],
            'min_vram_gib': 20,
            'min_storage_gib': 30,
        })
    raise Attention(f'未识别的 WebApp 部署项：{text}')


def bridge_paths(config, slug):
    base = Path(config.get('workbench_root', ROOT))
    folder = base / 'private/webapps' / slug
    folder.mkdir(parents=True, exist_ok=True)
    log_dir = base / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    return {
        'folder': folder,
        'pid_file': folder / 'bridge.pid',
        'log_file': log_dir / f'{slug}-bridge.log',
    }


def find_running_bridge_pid(local_port):
    """Locate an already-running radeon_webapp_bridge.py holding local_port."""
    import psutil

    expected_script = str(BRIDGE_SCRIPT.resolve()).casefold()
    port_str = str(int(local_port))
    for proc in psutil.process_iter(['pid', 'cmdline']):
        try:
            cmd = proc.info.get('cmdline') or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if len(cmd) < 2:
            continue
        resolved = []
        for arg in cmd[1:]:
            if not arg.startswith('-'):
                try:
                    resolved.append(str(Path(arg).resolve()).casefold())
                except OSError:
                    pass
        if expected_script not in resolved:
            continue
        for idx, arg in enumerate(cmd):
            if arg == '--local-port' and idx + 1 < len(cmd) and cmd[idx + 1] == port_str:
                return proc.info['pid']
            if arg == f'--local-port={port_str}':
                return proc.info['pid']
    return None


def probe_webapp(bridge_base, health_path='/', *, http_client=None):
    """Probe local bridge health first, then remote app reachability through the bridge."""
    own = http_client is None
    client = http_client if http_client is not None else session()
    try:
        if bridge_base.startswith('https://'):
            try:
                rh = client.get(bridge_base.rstrip('/') + health_path, timeout=8.0, allow_redirects=True)
                app_ok = 200 <= rh.status_code < 400
            except requests.RequestException:
                app_ok = False
            return {
                'ready': app_ok,
                'bridge_ready': True,
                'label': '已就绪' if app_ok else '远端隧道未响应',
                'url': bridge_base,
            }
        try:
            bh = client.get(bridge_base.rstrip('/') + '/_bridge_health', timeout=2.5)
            bridge_ok = bh.status_code == 200
            bridge_data = bh.json() if bridge_ok else {}
        except (requests.RequestException, ValueError):
            return {
                'ready': False,
                'bridge_ready': False,
                'label': '桥接未连接',
                'url': bridge_base,
            }
        if not bridge_ok:
            return {
                'ready': False,
                'bridge_ready': False,
                'label': f'桥接异常 ({bh.status_code})',
                'url': bridge_base,
            }
        try:
            rh = client.get(bridge_base.rstrip('/') + health_path, timeout=6.0, allow_redirects=True)
            app_ok = 200 <= rh.status_code < 400
        except requests.RequestException:
            app_ok = False
        return {
            'ready': app_ok,
            'bridge_ready': True,
            'pid': bridge_data.get('pid'),
            'label': '已就绪' if app_ok else '远端未响应',
            'url': bridge_base,
        }
    finally:
        if own:
            client.close()


def ensure_local_bridge(config, spec, emit, *, cancel=None):
    """Delegate to the in-process BridgeManager when active, or adopt/spawn a detached bridge subprocess."""
    from compute import bridge_manager

    mgr = bridge_manager.get_active_bridge_manager()
    if mgr is not None:
        return mgr.ensure_radeon_bridge(config, spec, emit=emit, cancel=cancel)

    paths = bridge_paths(config, spec['slug'])
    bridge_base = spec['bridge_base']
    with session() as client:
        try:
            r = client.get(bridge_base + '/_bridge_health', timeout=2.0)
            if r.status_code == 200:
                data = r.json()
                pid = data.get('pid') or find_running_bridge_pid(spec['local_port'])
                if pid:
                    paths['pid_file'].write_text(str(pid), encoding='utf8')
                emit(f"复用已运行的本机桥接（127.0.0.1:{spec['local_port']}）。")
                return {
                    'bridge_pid': pid,
                    'bridge_pid_file': str(paths['pid_file']),
                    'bridge_log': str(paths['log_file']),
                    'adopted': True,
                }
        except (requests.RequestException, ValueError):
            pass

    cfg_file = Path(config.get('workbench_root', ROOT)) / 'config.json'
    if not cfg_file.is_file():
        cfg_file = ROOT / 'config.json'

    py_exe = Path(sys.executable)
    if os.name == 'nt':
        pythonw = py_exe.with_name('pythonw.exe')
        if pythonw.is_file():
            py_exe = pythonw

    cmd = [
        str(py_exe),
        '-B',
        '-X',
        'utf8',
        str(BRIDGE_SCRIPT),
        '--local-port',
        str(spec['local_port']),
        '--remote-port',
        str(spec['remote_port']),
        '--remote-script',
        spec['remote_script'],
        '--config',
        str(cfg_file),
        '--log-file',
        str(paths['log_file']),
        '--pid-file',
        str(paths['pid_file']),
    ]
    creationflags = 0
    if os.name == 'nt':
        creationflags = (
            getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            | getattr(subprocess, 'DETACHED_PROCESS', 0)
            | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        )
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
        start_new_session=(os.name != 'nt'),
    )
    deadline = time.monotonic() + 15
    with session() as client:
        while time.monotonic() < deadline:
            if cancel is not None and cancel.is_set():
                raise Stopped('已取消等待本机桥接启动。')
            try:
                r = client.get(bridge_base + '/_bridge_health', timeout=1.5)
                if r.status_code == 200:
                    data = r.json()
                    pid = data.get('pid') or proc.pid
                    if not paths['pid_file'].exists():
                        paths['pid_file'].write_text(str(pid), encoding='utf8')
                    emit(f"本机 Radeon 桥接已就绪（127.0.0.1:{spec['local_port']}）。")
                    return {
                        'bridge_pid': pid,
                        'bridge_pid_file': str(paths['pid_file']),
                        'bridge_log': str(paths['log_file']),
                        'adopted': False,
                    }
            except (requests.RequestException, ValueError):
                pass
            if proc.poll() is not None:
                raise Attention(f"本机 Radeon 桥接启动失败，请查看日志：{paths['log_file']}")
            time.sleep(0.3)
    raise Attention(f"等待本机 Radeon 桥接（:{spec['local_port']}）就绪超时。")


_HF_OFFICIAL_HOSTS = frozenset({'huggingface.co', 'www.huggingface.co'})
_HF_TOKEN_ENV_KEYS = ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_TOKEN')


def is_official_hf_endpoint(endpoint):
    parsed = urlsplit(str(endpoint or '').strip())
    return parsed.scheme.lower() == 'https' and (parsed.hostname or '').lower() in _HF_OFFICIAL_HOSTS


def sanitize_hf_mirror_env(env):
    """Strip official HF tokens whenever HF_ENDPOINT targets a third-party mirror such as hf-mirror.com."""
    out = dict(env or {})
    endpoint = str(out.get('HF_ENDPOINT') or '').strip() or 'https://hf-mirror.com'
    out['HF_ENDPOINT'] = endpoint
    if not is_official_hf_endpoint(endpoint):
        for key in _HF_TOKEN_ENV_KEYS:
            out.pop(key, None)
        out['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    return out


def _generic_space_runner_code(spec, weight_dir):
    return (
        f'SPACE_DIR = {repr(spec["remote_root"] + "/space")}\n'
        f'SHIM_DIR = {repr(spec["remote_root"] + "/shims")}\n'
        f'PORT = {int(spec["remote_port"])}\n'
        f'WEIGHT_DIR = {repr(weight_dir)}\n'
        + r'''"""Managed Hugging Face Space launcher for Radeon Cloud (with ZeroGPU shim)."""
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

space = Path(SPACE_DIR)
shims = Path(SHIM_DIR)
shims.mkdir(parents=True, exist_ok=True)
# Dedicated Radeon GPU replaces Hugging Face ZeroGPU @spaces.GPU decorator transparently.
(shims / 'spaces.py').write_text(
    'def GPU(fn=None, *args, **kwargs):\n'
    '    if callable(fn):\n'
    '        return fn\n'
    '    return lambda f: f\n',
    encoding='utf8',
)
os.chdir(space)
env = dict(os.environ)
old_pp = env.get('PYTHONPATH', '')
env['PYTHONPATH'] = str(shims) + (':' + old_pp if old_pp else '')
hf_endpoint = str(env.get('HF_ENDPOINT') or '').strip() or 'https://hf-mirror.com'
parsed_ep = urlsplit(hf_endpoint)
is_official_hf = (
    parsed_ep.scheme.lower() == 'https'
    and (parsed_ep.hostname or '').lower() in {'huggingface.co', 'www.huggingface.co'}
)
env.update({
    'HF_HOME': WEIGHT_DIR,
    'HUGGINGFACE_HUB_CACHE': WEIGHT_DIR + '/hub',
    'TORCH_HOME': WEIGHT_DIR + '/torch',
    'HF_ENDPOINT': hf_endpoint,
    'GRADIO_SERVER_NAME': '127.0.0.1',
    'GRADIO_SERVER_PORT': str(PORT),
    'STREAMLIT_SERVER_ADDRESS': '127.0.0.1',
    'STREAMLIT_SERVER_PORT': str(PORT),
    'PORT': str(PORT),
    'MALLOC_ARENA_MAX': '2',
    'PYTORCH_HIP_ALLOC_CONF': 'expandable_segments:True,garbage_collection_threshold:0.7',
})
try:
    Path(f'/proc/{os.getpid()}/oom_score_adj').write_text('500', encoding='utf8')
except OSError:
    pass
if not is_official_hf:
    for _tok_key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_TOKEN'):
        env.pop(_tok_key, None)
    env['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
Path(WEIGHT_DIR).mkdir(parents=True, exist_ok=True)
entry = space / 'app.py'
if not entry.is_file():
    candidates = sorted(space.glob('*.py'))
    if not candidates:
        raise RuntimeError('Space directory contains no Python entrypoint')
    entry = candidates[0]
os.execve(sys.executable, [sys.executable, '-u', str(entry)], env)
'''
    )


def _diffusers_image_runner_code(spec, weight_dir, stream_offload=True, trust_remote_code=None):
    explicit_trc = trust_remote_code if isinstance(trust_remote_code, bool) else (
        spec.get('trust_remote_code') if isinstance(spec.get('trust_remote_code'), bool) else None
    )
    return (
        f'REPO_ID = {repr(spec["space_id"])}\n'
        f'PORT = {int(spec["remote_port"])}\n'
        f'WEIGHT_DIR = {repr(weight_dir)}\n'
        f'OFFLOAD = {bool(stream_offload)!r}\n'
        f'TRUST_REMOTE_CODE_CFG = {explicit_trc!r}\n'
        + r'''"""Managed Diffusers Gradio WebUI launcher for arbitrary HF image models on Radeon Cloud."""
import os
from pathlib import Path
from urllib.parse import urlsplit

Path(WEIGHT_DIR).mkdir(parents=True, exist_ok=True)
os.environ.setdefault('HF_HOME', WEIGHT_DIR)
os.environ.setdefault('HUGGINGFACE_HUB_CACHE', WEIGHT_DIR + '/hub')
hf_endpoint = str(os.environ.get('HF_ENDPOINT') or '').strip() or 'https://hf-mirror.com'
os.environ['HF_ENDPOINT'] = hf_endpoint
parsed_ep = urlsplit(hf_endpoint)
is_official_hf = (
    parsed_ep.scheme.lower() == 'https'
    and (parsed_ep.hostname or '').lower() in {'huggingface.co', 'www.huggingface.co'}
)
if not is_official_hf:
    for _tok_key in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_TOKEN'):
        os.environ.pop(_tok_key, None)
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
os.environ.setdefault('MALLOC_ARENA_MAX', '2')
os.environ.setdefault('PYTORCH_HIP_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.7')
try:
    Path(f'/proc/{os.getpid()}/oom_score_adj').write_text('500', encoding='utf8')
except OSError:
    pass

import gc
if isinstance(TRUST_REMOTE_CODE_CFG, bool):
    trust_remote_code = TRUST_REMOTE_CODE_CFG
else:
    trust_remote_code = str(os.environ.get('AETHERHUB_TRUST_REMOTE_CODE') or '').strip().lower() in {'1', 'true', 'yes', 'on'}

import gradio as gr
import torch
from diffusers import AutoPipelineForText2Image, DiffusionPipeline

dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
hf_token_arg = None if is_official_hf else False
try:
    pipe = AutoPipelineForText2Image.from_pretrained(REPO_ID, torch_dtype=dtype, trust_remote_code=trust_remote_code, token=hf_token_arg)
except Exception:
    pipe = DiffusionPipeline.from_pretrained(REPO_ID, torch_dtype=dtype, trust_remote_code=trust_remote_code, token=hf_token_arg)

if torch.cuda.is_available():
    if OFFLOAD and hasattr(pipe, 'enable_model_cpu_offload'):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to('cuda')


def generate(prompt, negative_prompt, width, height, steps, guidance, seed):
    w, h = int(width), int(height)
    if OFFLOAD and (w * h > 2048 * 2048 or max(w, h) > 2560):
        raise gr.Error(f'AetherHub Radeon OOM Guard：分辨率 {w}×{h} 超过 55 GiB 容器安全上限（最大 2048×2048），请调低分辨率以免容器 OOM 销毁。')
    gen = None
    if int(seed) >= 0:
        gen = torch.Generator(device='cuda' if torch.cuda.is_available() else 'cpu').manual_seed(int(seed))
    kwargs = {
        'prompt': prompt,
        'width': w,
        'height': h,
        'num_inference_steps': int(steps),
        'guidance_scale': float(guidance),
    }
    if negative_prompt and negative_prompt.strip():
        kwargs['negative_prompt'] = negative_prompt
    if gen is not None:
        kwargs['generator'] = gen
    try:
        out = pipe(**kwargs)
        return out.images[0]
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


with gr.Blocks(title=f'{REPO_ID} · AetherHub') as demo:
    gr.Markdown(f'### {REPO_ID}')
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label='提示词 (Prompt)', lines=3)
            neg = gr.Textbox(label='反向提示词 (可选)', lines=2)
            with gr.Row():
                width = gr.Slider(512, 1536, value=1024, step=64, label='宽')
                height = gr.Slider(512, 1536, value=1024, step=64, label='高')
            with gr.Row():
                steps = gr.Slider(1, 50, value=20, step=1, label='步数')
                guidance = gr.Slider(0.0, 12.0, value=4.0, step=0.5, label='CFG')
                seed = gr.Number(value=-1, label='Seed (-1随机)')
            btn = gr.Button('生成图片', variant='primary')
        with gr.Column():
            img = gr.Image(label='生成结果')
    btn.click(generate, [prompt, neg, width, height, steps, guidance, seed], img)

demo.launch(server_name='127.0.0.1', server_port=PORT, show_error=True)
'''
    )


def deploy_radeon_webapp(config, identity, row, emit, cancel, *, existing_services=None, radeon_notebook_fn=None):
    """Deploy or reconnect a Radeon Cloud WebApp / Hugging Face Space end-to-end."""
    import managed_services

    spec = webapp_spec(row['model'], existing_services=existing_services)
    nb_fn = radeon_notebook_fn or (
        lambda cfg, log_emit: radeon_compute.radeon_notebook(
            cfg, log_emit, remote_name=spec['remote_name'], remote_dir=spec['remote_root']
        )
    )
    gateway = nb_fn(config, emit)
    gateway.remote = spec['remote_root']
    gateway.relative = spec['remote_root'].removeprefix('/workspace/')
    gateway.ensure_dirs()

    emit('探测 Radeon 容器显存、cgroup 实际内存上限与磁盘空间…')
    env = radeon_env.probe_remote_environment(gateway)
    min_storage = float(spec.get('min_storage_gib', 20))
    weight_dir = radeon_env.choose_weight_storage_dir(
        env,
        spec['slug'],
        min_free_gib=min_storage,
        prefer_persistent=(spec.get('runtime_kind') == 'comfyui_rocm'),
    )
    headroom = radeon_env.check_storage_headroom(
        env,
        min_storage,
        app_slug=spec['slug'],
        weight_dir=weight_dir,
    )
    emit(
        f"环境检测：GPU={env['gpu_arch']}，真实内存上限={env['effective_ram_gib']} GiB"
        + (f"（宿主机 {env['host_ram_gib']} GiB，已启用流式保护）" if env['cgroup_limited'] else '')
        + f"，权重目录={weight_dir}（剩余 {headroom['free_gib']} GiB）"
    )

    gateway.put('terminal-relay.py', RELAY_SCRIPT.read_text(encoding='utf8'))
    gateway.put('download_helper.py', radeon_env.REMOTE_DOWNLOAD_HELPER_PY)

    # Check whether the remote WebApp is already serving cleanly.
    check_code = (
        f'PORT = {int(spec["remote_port"])}\n'
        f'HEALTH = {repr(spec["health_path"])}\n'
        f'ROOT_DIR = {repr(spec["remote_root"])}\n'
        + r"""
import pathlib, requests
s = requests.Session(); s.trust_env = False
healthy = False
try:
    r = s.get(f'http://127.0.0.1:{PORT}{HEALTH}', timeout=4, allow_redirects=True)
    healthy = 200 <= r.status_code < 400
except Exception:
    healthy = False
root = pathlib.Path(ROOT_DIR)
result = {
    'healthy': healthy,
    'has_pih3_server': (root / 'pih3-server.py').is_file(),
}
"""
    )
    probe = gateway.run(check_code, timeout=25)
    if probe.get('healthy'):
        emit(f"检测到云端 {spec['title']} 已在 127.0.0.1:{spec['remote_port']} 运行，直接复用。")
    elif spec['id'] == 'radeon-pih3':
        if not probe.get('has_pih3_server'):
            raise Attention(
                '当前 Radeon 实例尚未初始化 pi-H3 服务端脚本（/workspace/radeon-pih3/pih3-server.py）。'
                '请确认使用的是已部署 pi-H3 的实例或先执行初始化。'
            )
        emit('正在启动云端 pi-H3 服务进程…')
        start_code = (
            f'ROOT_DIR = {repr(spec["remote_root"])}\n'
            + r"""
import pathlib, subprocess
root = pathlib.Path(ROOT_DIR)
with (root / 'pih3-server.log').open('ab') as log:
    proc = subprocess.Popen(
        ['/opt/venv/bin/python3', '-u', str(root / 'pih3-server.py')],
        cwd=str(root), stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
    )
(root / 'pih3-server.pid').write_text(str(proc.pid))
result = {'pid': proc.pid}
"""
        )
        gateway.run(start_code, timeout=30)
        _wait_remote_healthy(gateway, spec, emit, cancel, timeout=300)
    elif spec['id'] == 'radeon-h3-ncnn':
        import json as _json
        import deployment_progress
        import providers

        proxy = radeon_compute._select_download_proxy(H3_NCNN_ZIP_URL)
        import runtime_versions
        zip_path = providers.ensure_cache(
            str(runtime_versions.cache_path(H3_NCNN_ZIP_REL, config)),
            H3_NCNN_ZIP_URL,
            H3_NCNN_ZIP_SHA256,
            emit,
            proxy=proxy,
        )
        emit('上传 h3-ncnn-vulkan Linux 便携包与部署脚本至 Radeon…')
        gateway.put('h3-ncnn-vulkan-20261127-linux.zip', zip_path.read_bytes(), binary=True, missing_only=True)
        import aetherhub_paths
        gateway.put('setup-worker.py', aetherhub_paths.asset_path('recipes', 'h3-ncnn', 'setup_worker.py', code_root=ROOT).read_text(encoding='utf8'))
        gateway.put('h3-ncnn-server.py', aetherhub_paths.asset_path('recipes', 'h3-ncnn', 'h3_ncnn_server.py', code_root=ROOT).read_text(encoding='utf8'))
        gateway.put('deployment.json', _json.dumps({
            'weight_dir': weight_dir,
            'remote_port': spec['remote_port'],
            'include_ref2va': False,
        }, ensure_ascii=False, indent=2))
        launched = radeon_tasks.launch_detached_worker(
            gateway,
            remote_root=spec['remote_root'],
            script_name='setup-worker.py',
            pid_file='worker.pid',
            log_file='worker.log',
            status_file='status.json',
            python_exe=None,
        )
        if launched.get('reused_worker'):
            emit(f"检测到云端已有运行中的 H3-ncnn 部署进程（PID {launched.get('pid')}），自动续接进度…")
        radeon_tasks.poll_detached_worker(
            gateway,
            remote_root=spec['remote_root'],
            status_file='status.json',
            pid_file='worker.pid',
            script_name='setup-worker.py',
            log_file='worker.log',
            emit=emit,
            cancel=cancel,
            prefix='Radeon H3-ncnn：',
            error_prefix='h3-ncnn-vulkan 部署失败',
            timeout=3600,
            max_consecutive_errors=12,
        )
    elif spec['id'] == 'radeon-h3-comfy':
        import json as _json
        import runtime_versions

        emit('本机拉取最新 ComfyUI 源码归档并上传至 Radeon（绕过云端 GitHub 代理限制）…')
        comfy_tar = runtime_versions.cache_path('comfyui-master/ComfyUI-master.tar.gz', config)
        if not comfy_tar.is_file() or comfy_tar.stat().st_size < 100_000:
            comfy_tar.parent.mkdir(parents=True, exist_ok=True)
            proxy = radeon_compute._select_download_proxy('https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz')
            proxies = {'https': proxy, 'http': proxy} if proxy else None
            r = requests.get(
                'https://github.com/comfyanonymous/ComfyUI/archive/refs/heads/master.tar.gz',
                timeout=(15, 180),
                proxies=proxies,
            )
            r.raise_for_status()
            comfy_tar.write_bytes(r.content)
        gateway.put('comfyui-master.tar.gz', comfy_tar.read_bytes(), binary=True, missing_only=True)
        import aetherhub_paths
        gateway.put('setup-worker.py', aetherhub_paths.asset_path('recipes', 'h3-comfy', 'setup_worker.py', code_root=ROOT).read_text(encoding='utf8'))
        gateway.put('deployment.json', _json.dumps({
            'weight_dir': weight_dir,
            'remote_port': spec['remote_port'],
        }, ensure_ascii=False, indent=2))
        launched = radeon_tasks.launch_detached_worker(
            gateway,
            remote_root=spec['remote_root'],
            script_name='setup-worker.py',
            pid_file='worker.pid',
            log_file='worker.log',
            status_file='status.json',
            python_exe=None,
        )
        if launched.get('reused_worker'):
            emit(f"检测到云端已有运行中的 ComfyUI H3 部署进程（PID {launched.get('pid')}），自动续接进度…")
        radeon_tasks.poll_detached_worker(
            gateway,
            remote_root=spec['remote_root'],
            status_file='status.json',
            pid_file='worker.pid',
            script_name='setup-worker.py',
            log_file='worker.log',
            emit=emit,
            cancel=cancel,
            prefix='Radeon H3-ComfyUI：',
            error_prefix='ComfyUI MiniMax-H3 部署失败',
            timeout=3600,
            max_consecutive_errors=12,
        )
    elif spec['id'] == 'radeon-ideogram46':
        emit('同步 Ideogram 4.6 Studio 服务端脚本至 Radeon…')
        import aetherhub_paths
        gateway.put('webui.py', aetherhub_paths.asset_path('recipes', 'ideogram46', 'webui.py', code_root=ROOT).read_text(encoding='utf8'))
        launch_code = (
            f'ROOT_DIR = {repr(spec["remote_root"])}\n'
            f'FALLBACK_WEIGHTS = {repr(weight_dir)}\n'
            f'PORT = {int(spec["remote_port"])}\n'
            + r"""
import os, pathlib, subprocess
root = pathlib.Path(ROOT_DIR)
default_w = pathlib.Path('/workspace/models/Ideogram-4.6-dev')
weights_dir = str(default_w) if (default_w / 'text_encoder/model.safetensors').is_file() else FALLBACK_WEIGHTS
py = '/opt/venv/bin/python3' if pathlib.Path('/opt/venv/bin/python3').is_file() else 'python3'
env = dict(os.environ)
env['TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL'] = '1'
env.setdefault('MALLOC_ARENA_MAX', '2')
env.setdefault('PYTORCH_HIP_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.7')
env['IDEOGRAM_WEIGHTS_DIR'] = weights_dir
env['IDEOGRAM_PORT'] = str(PORT)
env['IDEOGRAM_OUT_DIR'] = str(root / 'outputs')
with (root / 'ideogram46.log').open('ab') as log:
    proc = subprocess.Popen(
        [py, '-u', str(root / 'webui.py')],
        cwd=str(root), env=env, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
    )
try:
    pathlib.Path(f'/proc/{proc.pid}/oom_score_adj').write_text('500', encoding='utf8')
except OSError:
    pass
(root / 'ideogram46.pid').write_text(str(proc.pid), encoding='utf8')
result = {'pid': proc.pid, 'weights_dir': weights_dir}
"""
        )
        launched = gateway.run(launch_code, timeout=45)
        emit(f"已拉起 Ideogram 4.6 Studio（PID {launched.get('pid')}，权重目录 {launched.get('weights_dir')}），等待健康就绪…")
        _wait_remote_healthy(gateway, spec, emit, cancel, timeout=300)
    elif spec.get('mode') == 'diffusers':
        emit(f"准备 Diffusers 生图服务：{spec['space_id']}（权重目录 {weight_dir}）…")
        gateway.put(
            'webapp-runner.py',
            _diffusers_image_runner_code(
                spec,
                weight_dir,
                stream_offload=env.get('stream_loading_recommended', True),
                trust_remote_code=row.get('trust_remote_code', spec.get('trust_remote_code')),
            ),
        )
        launch_code = (
            f'ROOT_DIR = {repr(spec["remote_root"])}\n'
            + r"""
import pathlib, subprocess
root = pathlib.Path(ROOT_DIR)
py = '/opt/venv/bin/python3' if pathlib.Path('/opt/venv/bin/python3').is_file() else 'python3'
with (root / 'webapp.log').open('ab') as log:
    proc = subprocess.Popen(
        [py, '-u', str(root / 'webapp-runner.py')],
        cwd=str(root), stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
    )
(root / 'webapp.pid').write_text(str(proc.pid))
result = {'pid': proc.pid}
"""
        )
        gateway.run(launch_code, timeout=60)
        _wait_remote_healthy(gateway, spec, emit, cancel, timeout=600)
    else:
        emit(f"正在拉取 Space 源码：{spec['space_id']}…")
        radeon_env.stage_space_repo(gateway, spec['space_id'], 'space', emit)
        emit('在后台脱钩安装 Space 依赖并启动服务…')
        gateway.put('webapp-runner.py', _generic_space_runner_code(spec, weight_dir))
        bootstrap_script = (
            f'ROOT_DIR = {repr(spec["remote_root"])}\n'
            + r"""
import json, pathlib, subprocess, sys, time

root = pathlib.Path(ROOT_DIR)
status_path = root / 'status.json'
def write_status(payload):
    payload = dict(payload, updated_at=time.time())
    tmp = status_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf8')
    tmp.replace(status_path)

try:
    req = root / 'space/requirements.txt'
    py = '/opt/venv/bin/python3' if pathlib.Path('/opt/venv/bin/python3').is_file() else sys.executable
    if req.is_file():
        write_status({'stage': 'installing_runtime', 'detail': 'pip install requirements.txt'})
        subprocess.run(
            [py, '-m', 'pip', 'install', '--no-cache-dir', '-r', str(req)],
            cwd=str(root / 'space'),
            stdout=(root / 'pip-install.log').open('wb'),
            stderr=subprocess.STDOUT,
            timeout=900,
            check=False,
        )
    write_status({'stage': 'loading_model', 'detail': '启动 Space 服务'})
    with (root / 'webapp.log').open('ab') as log:
        proc = subprocess.Popen(
            [py, '-u', str(root / 'webapp-runner.py')],
            cwd=str(root / 'space'),
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    (root / 'webapp.pid').write_text(str(proc.pid), encoding='utf8')
    write_status({'stage': 'ready', 'pid': proc.pid})
except Exception as exc:
    write_status({'stage': 'failed', 'error': f'{type(exc).__name__}: {exc}'})
    raise
"""
        )
        gateway.put('space-bootstrap.py', bootstrap_script)
        radeon_tasks.launch_detached_worker(
            gateway,
            remote_root=spec['remote_root'],
            script_name='space-bootstrap.py',
            pid_file='bootstrap.pid',
            log_file='bootstrap.log',
            status_file='status.json',
        )
        radeon_tasks.poll_detached_worker(
            gateway,
            remote_root=spec['remote_root'],
            status_file='status.json',
            pid_file='bootstrap.pid',
            script_name='space-bootstrap.py',
            log_file='bootstrap.log',
            emit=emit,
            cancel=cancel,
            prefix=f"{spec['space_id']}：",
            error_prefix='Space 依赖安装/启动失败',
            timeout=1200,
        )
        _wait_remote_healthy(gateway, spec, emit, cancel, timeout=300)

    bridge_info = ensure_local_bridge(config, spec, emit, cancel=cancel)
    record = managed_services.webapp_record(
        config,
        spec,
        bridge_pid_file=bridge_info['bridge_pid_file'],
        bridge_log=bridge_info['bridge_log'],
    )
    managed_services.register(config, record)
    return {
        'ui_url': spec['ui_url'],
        'bridge_base': spec['bridge_base'],
        'health_path': spec['health_path'],
        'entry_links': spec['entry_links'],
        'space_id': spec['space_id'],
        'local_port': spec['local_port'],
        'remote_port': spec['remote_port'],
        'remote_root': spec['remote_root'],
        'remote_script': spec['remote_script'],
        'slug': spec['slug'],
        'remote_processes': [list(p) for p in spec['remote_processes']],
        'bridge_pid_file': bridge_info['bridge_pid_file'],
        'bridge_log': bridge_info['bridge_log'],
        'managed_id': record['id'],
        'environment': env,
    }


def _wait_remote_healthy(gateway, spec, emit, cancel, timeout=300):
    deadline = time.monotonic() + timeout
    snippet = (
        f'PORT = {int(spec["remote_port"])}\n'
        f'HEALTH = {repr(spec["health_path"])}\n'
        + r"""
import requests
s = requests.Session(); s.trust_env = False
try:
    r = s.get(f'http://127.0.0.1:{PORT}{HEALTH}', timeout=4, allow_redirects=True)
    result = {'ok': 200 <= r.status_code < 400, 'status': r.status_code}
except Exception as exc:
    result = {'ok': False, 'error': type(exc).__name__}
"""
    )
    while time.monotonic() < deadline:
        if cancel.is_set():
            raise Stopped('已取消等待远端 WebApp 启动。')
        res = gateway.run(snippet, timeout=20)
        if res.get('ok'):
            emit(f"云端服务已就绪（HTTP {res.get('status')}）。")
            return
        cancel.wait(4)
    raise Attention(f"等待云端 {spec['title']} 启动超时，请检查远端日志。")


def adopt_running_webapp(config, model_id='radeon-pih3', *, http_client=None):
    """Adopt an already-running local bridge + Radeon WebApp without restarting it."""
    import managed_services

    spec = webapp_spec(model_id)
    probe = probe_webapp(spec['bridge_base'], spec['health_path'], http_client=http_client)
    if not probe.get('bridge_ready'):
        raise Attention(f"未检测到正在运行的本机桥接（{spec['bridge_base']}）。")
    if not probe.get('ready'):
        raise Attention(f"本机桥接在线，但远端应用 {spec['title']} 健康检查未通过。")

    paths = bridge_paths(config, spec['slug'])
    pid = probe.get('pid') or find_running_bridge_pid(spec['local_port'])
    if pid:
        paths['pid_file'].write_text(str(pid), encoding='utf8')
    record = managed_services.webapp_record(
        config,
        spec,
        bridge_pid_file=str(paths['pid_file']),
        bridge_log=str(paths['log_file']),
    )
    managed_services.register(config, record)
    return {
        'spec': spec,
        'record': record,
        'endpoint': {
            'ui_url': spec['ui_url'],
            'bridge_base': spec['bridge_base'],
            'health_path': spec['health_path'],
            'entry_links': spec['entry_links'],
            'space_id': spec['space_id'],
            'local_port': spec['local_port'],
            'remote_port': spec['remote_port'],
            'remote_root': spec['remote_root'],
            'remote_script': spec['remote_script'],
            'slug': spec['slug'],
            'remote_processes': [list(p) for p in spec['remote_processes']],
            'bridge_pid_file': str(paths['pid_file']),
            'bridge_log': str(paths['log_file']),
            'managed_id': record['id'],
        },
        'bridge_pid': pid,
    }


def stop_radeon_webapp(config, service, emit, cancel, *, radeon_notebook_fn=None):
    """Stop the remote Radeon process safely and then terminate ONLY this WebApp's local bridge."""
    import managed_services
    import service_lifecycle

    spec_id = service.get('managed_id') or f"webapp:radeon:{service.get('space_id', service.get('id'))}"
    pid_file = service.get('bridge_pid_file')
    bridge_log = service.get('bridge_log')
    required_args = [bridge_log] if bridge_log else []
    record = {
        'id': spec_id,
        'kind': 'webapp',
        'title': service.get('title', 'Radeon WebApp'),
        'provider': 'radeon',
        'platform': 'Radeon Cloud · 48GB',
        'remote_root': service.get('remote_root'),
        'remote_port': service.get('remote_port'),
        'remote_processes': [tuple(p) for p in service.get('remote_processes', [])],
        'local_process': {
            'pid_file': pid_file,
            'script': str(BRIDGE_SCRIPT),
            'required_args': required_args,
        } if pid_file else None,
        'state': 'registered',
    }
    remote_result = radeon_compute.stop_radeon_service(
        config,
        record,
        emit,
        cancel,
        radeon_notebook_fn=radeon_notebook_fn,
    )
    local_result = {'state': 'no_local_bridge'}
    from compute import bridge_manager
    from urllib.parse import urlsplit

    mgr = bridge_manager.get_active_bridge_manager()
    local_port = service.get('local_port')
    if local_port is None:
        raw_base = service.get('bridge_base') or service.get('ui_url') or ''
        try:
            local_port = urlsplit(str(raw_base)).port
        except ValueError:
            local_port = None
    stopped_in_process = False
    if mgr is not None:
        stopped_in_process = mgr.stop_bridge(
            service_id=service.get('id') or spec_id,
            local_port=local_port,
        )
        if stopped_in_process:
            local_result = {'state': 'stopped', 'mode': 'in_process'}
    if not stopped_in_process and pid_file:
        skip_self = False
        try:
            pf = Path(pid_file)
            if pf.is_file() and pf.read_text(encoding='utf8').strip() == str(os.getpid()):
                pf.unlink(missing_ok=True)
                skip_self = True
        except OSError:
            pass
        if not skip_self:
            local_result = service_lifecycle.stop_local(pid_file, BRIDGE_SCRIPT, required_args)
    managed_services.set_state(config, record, 'stopped')
    return {'remote': remote_result, 'local': local_result, 'state': 'stopped'}
