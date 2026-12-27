"""Separate ModelScope NVIDIA and AMD language deployments; never start instances."""
import json
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit
import requests

from gateway import Attention, Notebook, Stopped, atomic_json
from deployment_progress import worker_update
import model_catalog as catalog

ROOT = Path(__file__).resolve().parent
SPECS = {
    'modelscope-nvidia': {'accelerator': 'GPU', 'name': '魔搭 NVIDIA 24GB',
        'relative': 'ai-workbench-language-nvidia', 'local_port': 18191, 'remote_port': 18082},
    'modelscope-amd': {'accelerator': 'AMD', 'name': '魔搭 AMD 192GB',
        'relative': 'qwen38-hauhau-download', 'local_port': 18192, 'remote_port': 18081},
}

DEFAULT_WAIT_HEARTBEAT_SEC = 45
TERMINAL_FAILURE_STAGES = frozenset({
    'failed', 'error', 'crashed', 'stopped', 'exited', 'aborted',
    'killed', 'terminated', 'cancelled', 'canceled', 'deleted',
})
TERMINAL_INSTANCE_STATUSES = frozenset({
    'failed', 'error', 'crashed', 'stopped', 'stopping',
    'exited', 'deleted', 'terminated', 'closed', 'released',
})


def remote_processes_for_engine(engine_id, provider):
    eng = str(engine_id or '').strip().lower()
    if eng == 'strata':
        return [['server.pid', 'runtime/terminal/serve/server.py'], ['worker.pid', 'engine-worker.py']]
    if eng == 'vllm':
        return [['server.pid', 'module:vllm.entrypoints.openai.api_server'], ['worker.pid', 'engine-worker.py']]
    if eng in {'audio', 'media'}:
        return [['server.pid', 'engine-worker.py'], ['worker.pid', 'engine-worker.py']]
    if provider == 'modelscope-nvidia':
        return [['server.pid', 'runtime/llama-server'], ['worker.pid', 'worker.py']]
    return [['server.pid', 'runtime/llama-server'], ['worker.pid', 'catalog-amd-worker.py']]


def choose_notebook(rows, provider, instance=None):
    spec = SPECS[provider]
    matches = [row for row in rows if row.get('AcceleratorType') == spec['accelerator']
               and row.get('ResourceType') == 'free' and (not instance or row.get('InstanceId') == instance)]
    if len(matches) != 1:
        raise Attention('未找到唯一的' + spec['name'] + '免费实例；请在平台确认实例，未提交部署。')
    notebook = matches[0]
    status = notebook.get('Status')
    if status != 'Running':
        label = {'Stopped': '已停止', 'Failed': '启动失败', 'Starting': '启动中', 'Stopping': '停止中'}.get(status, '未就绪')
        raise Attention(spec['name'] + '当前' + label + '。请在魔搭启动对应实例并完成平台验证，再准备模型；当前酒馆模型保留。')
    return notebook


def connect(config, selection, emit):
    import providers
    core = providers.load_image_core(config)
    spec = SPECS[selection['provider']]
    try:
        client = core.ModelScopeClient(config['image_root'])
        try:
            notebooks = client.notebooks()
        except core.LoginRequired:
            from compute import modelscope as compute_ms
            if compute_ms.refresh_modelscope_session_from_token(config, root=Path(config.get('workbench_root', ROOT))):
                client = core.ModelScopeClient(config['image_root'])
                notebooks = client.notebooks()
            else:
                raise
        notebook = choose_notebook(notebooks, selection['provider'],
                                   (config.get('modelscope_instances') or {}).get(selection['provider']))
        folder = Path(config.get('workbench_root', ROOT)) / 'private/language-options' / selection['provider']
        if catalog.is_new(selection):
            folder /= catalog.key(selection)
        (folder / 'private').mkdir(parents=True, exist_ok=True)
        # Keep the existing encrypted platform login, but isolate this Notebook's
        # token and gateway files from the image service and the other accelerator.
        client.root = folder
        gateway = client.gateway(notebook)
        parsed = urlsplit(notebook['Url']['WebIDEUrl'])
        gateway.state['login_base'] = parsed.scheme + '://' + parsed.netloc + parsed.path.split('/ide/')[0].rstrip('/') + '/'
        atomic_json(folder / 'private/gateway-session.json', gateway.state)
    except core.UserError as error:
        raise Attention(str(error)) from None
    emit('已连接' + spec['name'] + '现有实例；未启动或切换平台实例。')
    relative = catalog.deployment(selection, config=config)['relative'] if catalog.is_new(selection) else spec['relative']
    remote = '/mnt/workspace/' + relative
    nb = Notebook(gateway.state['api'], gateway.state['cookies'], relative, remote)
    nb._modelscope_meta = {
        'config': config,
        'provider': selection['provider'],
        'instance_id': notebook.get('InstanceId'),
        'accelerator': notebook.get('AcceleratorType') or spec['accelerator'],
        'client': client,
    }
    return nb, folder


def run_starter(gateway, source):
    # Legacy starters print progress and may exit when their own worker already exists.
    code = 'import contextlib,io\nwith contextlib.redirect_stdout(io.StringIO()):\n'
    code += ' try:exec(compile(' + repr(source) + ", 'workbench-starter', 'exec'), {'__name__':'__main__'})\n"
    code += ' except SystemExit as e:\n  if e.code not in (None,0):raise RuntimeError("Cloud starter failed")\n'
    code += "result={'scheduled':True}"
    return gateway.run(code, timeout=90)


def _format_wait_elapsed(seconds):
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    if mins > 0:
        return f'{mins}分{secs:02d}秒'
    return f'{secs}秒'


def _build_instance_hooks(gateway):
    meta = getattr(gateway, '_modelscope_meta', None)
    if not isinstance(meta, dict):
        return None, None
    client = meta.get('client')
    instance_id = meta.get('instance_id')
    accelerator = meta.get('accelerator')
    config = meta.get('config') or {}
    if client is None or not instance_id:
        return None, None

    def _instance_check():
        rows = None
        try:
            rows = client.notebooks()
        except Exception as exc:
            if type(exc).__name__ == 'LoginRequired':
                from compute import modelscope as compute_ms
                if compute_ms.refresh_modelscope_session_from_token(config, root=Path(config.get('workbench_root', ROOT))):
                    import providers
                    core = providers.load_image_core(config)
                    refreshed = core.ModelScopeClient(config['image_root'])
                    meta['client'] = refreshed
                    rows = refreshed.notebooks()
                else:
                    return None
            else:
                return None
        if not isinstance(rows, list):
            return None
        row = next((r for r in rows if isinstance(r, dict) and r.get('InstanceId') == instance_id), None)
        if row is None:
            return 'Deleted'
        return row.get('Status')

    def _auto_stop():
        active_client = meta.get('client') or client
        cur_status = _instance_check()
        if str(cur_status or '').strip().lower() in {'stopped', 'deleted'}:
            return {'instance': instance_id, 'state': 'already_stopped'}
        from compute import modelscope as compute_ms
        return compute_ms.stop_modelscope_instance(
            active_client,
            instance_id,
            accelerator or 'GPU',
            emit=None,
            cancel=None,
            verify_rounds=2,
            max_polls=5,
            poll_interval=2,
        )

    return _instance_check, _auto_stop


def _try_auto_stop_abnormal_instance(auto_stop_fn, emit, *, instance_status=None):
    if not callable(auto_stop_fn):
        return
    if str(instance_status or '').strip().lower() in {'stopped', 'deleted'}:
        return
    emit('检测到魔搭实例或部署进入异常终态，正在尝试自动关闭异常实例…')
    try:
        stop_res = auto_stop_fn()
        state = stop_res.get('state') if isinstance(stop_res, dict) else None
        if state == 'already_stopped':
            emit('异常魔搭实例已处于停止状态。')
        else:
            emit('已自动关闭异常魔搭实例。')
    except Exception as stop_err:
        emit(f'自动关闭异常魔搭实例未完成（{str(stop_err)[:160]}），请在魔搭控制台手动核对。')


def wait_state(
    gateway,
    filename,
    emit,
    cancel,
    complete,
    timeout=2400,
    *,
    heartbeat_interval=DEFAULT_WAIT_HEARTBEAT_SEC,
    instance_check_fn=None,
    auto_stop_fn=None,
):
    if instance_check_fn is None and auto_stop_fn is None:
        instance_check_fn, auto_stop_fn = _build_instance_hooks(gateway)
    started_at = time.monotonic()
    deadline = started_at + timeout
    last_emit_at = started_at
    last_instance_check = None
    instance_check_interval = min(heartbeat_interval, 30) if heartbeat_interval else 30
    previous = None
    last_phase = None
    highest = -1
    last_instance_status = None
    complete_set = set(complete)
    complete_lower = {str(c).strip().lower() for c in complete_set}

    def _poll_instance_status():
        nonlocal last_instance_status, last_instance_check
        if not callable(instance_check_fn):
            return None
        last_instance_check = time.monotonic()
        try:
            status = instance_check_fn()
        except Exception:
            return None
        if status is not None and str(status).strip():
            last_instance_status = str(status).strip()
            if last_instance_status.lower() in TERMINAL_INSTANCE_STATUSES:
                _try_auto_stop_abnormal_instance(auto_stop_fn, emit, instance_status=last_instance_status)
                raise Attention(
                    f'魔搭实例已进入异常终态（{last_instance_status}），已提前终止等待；请检查魔搭控制台日志后重试。'
                )
        return last_instance_status

    while time.monotonic() < deadline:
        if cancel.is_set():
            raise Stopped('已取消等待，魔搭后台任务保留。')
        now_pre = time.monotonic()
        if callable(instance_check_fn) and (
            last_instance_check is None or (now_pre - last_instance_check) >= instance_check_interval
        ):
            _poll_instance_status()
        try:
            state = gateway.read(filename, {})
        except (requests.ConnectionError, requests.Timeout):
            _poll_instance_status()
            now = time.monotonic()
            if previous != 'offline':
                emit('魔搭连接暂时中断，正在重新读取原任务的进度。')
                previous = 'offline'
                last_emit_at = now
            elif heartbeat_interval and (now - last_emit_at) >= heartbeat_interval:
                inst_hint = f'（实例状态：{last_instance_status}）' if last_instance_status else ''
                emit(f'魔搭等待进度心跳：连接重试中{inst_hint}，已等待 {_format_wait_elapsed(now - started_at)}…')
                last_emit_at = now
            if cancel.wait(5):
                raise Stopped('已取消等待，魔搭后台任务保留。')
            continue
        except (requests.HTTPError, Attention):
            _poll_instance_status()
            raise
        now = time.monotonic()
        state = state if isinstance(state, dict) else {}
        stage = state.get('stage', '准备中')
        stage_norm = str(stage or '').strip().lower()
        state_status = state.get('status')
        state_status_norm = str(state_status or '').strip().lower()
        state_inst = state.get('instance_status')
        state_inst_norm = str(state_inst or '').strip().lower()
        if state_inst and str(state_inst).strip():
            last_instance_status = str(state_inst).strip()

        message = worker_update(state, filename)
        if state and stage != last_phase:
            last_phase, highest = stage, -1
            deadline = now + timeout
        done = (message.download or {}).get('completed_bytes')
        if isinstance(done, int) and done > highest:
            highest = done
            deadline = now + timeout
        if message != previous:
            emit(message)
            previous = message
            last_emit_at = now

        if (
            (stage_norm in TERMINAL_FAILURE_STAGES and stage not in complete_set and stage_norm not in complete_lower)
            or (state_status_norm in TERMINAL_FAILURE_STAGES and state_status not in complete_set and state_status_norm not in complete_lower)
            or (state_inst_norm in TERMINAL_INSTANCE_STATUSES)
        ):
            detail = (
                state.get('error')
                or state.get('error_type')
                or state.get('message')
                or f'状态变为 {state_inst or state_status or stage}'
            )
            _try_auto_stop_abnormal_instance(auto_stop_fn, emit, instance_status=state_inst or last_instance_status)
            raise Attention('魔搭模型准备未完成：' + str(detail)[:350])

        if stage in complete_set:
            return state

        if heartbeat_interval and (now - last_emit_at) >= heartbeat_interval:
            _poll_instance_status()
            inst_hint = f'｜实例状态：{last_instance_status}' if last_instance_status else ''
            emit(
                f'魔搭等待进度心跳：当前阶段「{stage}」{inst_hint}｜已等待 {_format_wait_elapsed(now - started_at)}，仍在等待就绪…'
            )
            last_emit_at = now

        if cancel.wait(5):
            raise Stopped('已取消等待，魔搭后台任务保留。')
    raise Attention('魔搭模型仍未就绪，下载和后台任务已保留，可再次准备续接。')


def prepare_amd(gateway, config, emit, cancel):
    import providers
    source_root = Path(config.get('modelscope_amd_root', ROOT.parent / 'modelscope-qwen38'))
    inspection = gateway.run("""import pathlib,subprocess,re,json
root=pathlib.Path('/mnt/workspace/qwen38-hauhau-download')
p=subprocess.run(['/opt/rocm/bin/rocminfo'],capture_output=True,text=True,timeout=20)
architectures=sorted(set(re.findall(r'gfx[0-9a-f]+',p.stdout)))
memory=[int(p.read_text()) for p in pathlib.Path('/sys/class/drm').glob('card*/device/mem_info_vram_total')]
status=root/'download-status.json';d=json.loads(status.read_text()) if status.exists() else {}
weight=root/'models/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q6_K_P.gguf'
result={'gpu_ok':'gfx942' in architectures and max(memory,default=0)>160*1024**3,
        'architectures':architectures,'binary':(root/'runtime/llama-server').is_file(),
        'model_verified':bool(d.get('sha256_verified')) and d.get('actual_sha256')=='70c8139f4dcd05d3818bc9843cde7301faa44f66321e5966965929baa9c24a6a'
                         and weight.is_file() and weight.stat().st_size==25924151424}
""")
    if not inspection['gpu_ok']:
        raise Attention('魔搭 AMD 实际设备不符合原 gfx942 / 192GB 方案，未下载或启动错误运行库。')
    if not inspection['model_verified']:
        for name in ['check-download-source.py', 'start-download.py']:
            if not (source_root / name).is_file():
                raise Attention('缺少原魔搭 AMD 下载脚本，请检查 modelscope_amd_root。')
        run_starter(gateway, (source_root / 'check-download-source.py').read_text(encoding='utf8'))
        run_starter(gateway, (source_root / 'start-download.py').read_text(encoding='utf8'))
        wait_state(gateway, 'download-status.json', emit, cancel, {'complete'})
    else:
        emit('复用原魔搭 Q6 权重及完整SHA256校验记录。')
    if not inspection['binary']:
        import runtime_versions
        archive = providers.ensure_cache(
            str(runtime_versions.cache_path('llama.cpp-8954f1948/llama.cpp-8954f1948.tar.gz', config)),
            'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/8954f1948',
            '7d644b7ad3f9138435d82ae1b2b3d7f39879999dbacc51b4cdd79b40b221231b', emit)
        gateway.put('run/llama-source.tar.gz', archive.read_bytes(), binary=True)
        gateway.run("""import pathlib,shutil,json,hashlib
root=pathlib.Path('/mnt/workspace/qwen38-hauhau-download');source=root/'run/llama-source.tar.gz'
expected='7d644b7ad3f9138435d82ae1b2b3d7f39879999dbacc51b4cdd79b40b221231b'
with source.open('rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
build=pathlib.Path('/tmp/modelscope-qwen38-build');build.mkdir(exist_ok=True)
shutil.copy2(source,build/'llama.cpp-8954f1948.tar.gz')
(root/'source-transfer.json').write_text(json.dumps({'bytes':source.stat().st_size,'sha256':expected}))
result={'source_verified':True}
""")
    run_starter(gateway, (source_root / 'start-service.py').read_text(encoding='utf8'))
    wait_state(gateway, 'service-status.json', emit, cancel, {'ready', 'already_running'})


def prepare_nvidia(gateway, config, emit, cancel):
    import runtime_versions

    selection = catalog.validate(config.get('language_selection'), config=config)
    import aetherhub_paths
    source = aetherhub_paths.asset_path('modelscope-nvidia-worker.py', code_root=ROOT).read_text(encoding='utf8')
    gateway.put('runtime_download.py', (ROOT / 'runtime_download.py').read_text(encoding='utf8'))
    if catalog.is_new(selection):
        source = nvidia_source(source, selection, config=config)
        gateway.put('model_artifacts.py', (ROOT / 'model_artifacts.py').read_text(encoding='utf8'))
    gateway.put('worker.py', source)
    hub_tokens = runtime_versions.load_hub_tokens(config)
    if hub_tokens.get('hf_token') or hub_tokens.get('modelscope_token'):
        gateway.put('.hub-tokens.json', json.dumps(hub_tokens))
        gateway.run(
            f'import pathlib\np = pathlib.Path({repr(gateway.remote)}) / ".hub-tokens.json"\n'
            'if p.is_file(): p.chmod(0o600)\nresult = {"secured": True}',
            timeout=15,
        )
    inspection = gateway.run("import importlib.util,sys\nsys.path.insert(0," + repr(gateway.remote) + ")\n" + """
spec=importlib.util.spec_from_file_location('workbench_nvidia',REMOTE+'/worker.py')
worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
result=worker.inspect_resources()
""".replace('REMOTE', repr(gateway.remote)))
    if inspection['already_loaded']:
        emit('复用魔搭 NVIDIA 上已加载的模型实例。')
        return
    gateway.run("""import pathlib,subprocess,sys,json
root=pathlib.Path(REMOTE);pidfile=root/'worker.pid'
active=False
if pidfile.exists():
 command=pathlib.Path('/proc')/pidfile.read_text().strip()/'cmdline'
 active=command.exists() and str(root/'worker.py').encode() in command.read_bytes()
if not active:
 (root/'status.json').write_text(json.dumps({'stage':'starting'}))
 with (root/'worker.log').open('ab') as log:
  child=subprocess.Popen([sys.executable,'-u',str(root/'worker.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 pidfile.write_text(str(child.pid))
result={'reused_worker':active}
""".replace('REMOTE', repr(gateway.remote)))
    wait_state(gateway, 'status.json', emit, cancel, {'ready'})


def nvidia_source(source, selection, config=None):
    import re
    import runtime_versions

    _, _, model = catalog.details(selection, config=config)
    spec = catalog.deployment(selection, config=config)
    min_vram = model['min_vram_gib']
    if min_vram > 22:
        # Hybrid GPU+RAM offload on 24GB NVIDIA: require ~18 GiB free VRAM while overflow uses 32GB host RAM.
        min_mib = 18000
    else:
        min_mib = int(min_vram * 1024 + (512 if selection['context'] > 4096 else 0))
    values = {'ROOT': "Path(" + repr('/mnt/workspace/' + spec['relative']) + ")",
              'MODEL': repr(model['alias']), 'CONTEXT': str(selection['context']),
              'PORT': str(spec['remote_port']), 'ARTIFACT': repr(catalog.manifest(selection, config=config)),
              'MIN_MIB': str(min_mib)}
    for name, expression in values.items():
        source, count = re.subn(r'(?m)^' + name + r' = .+$', lambda _: name + ' = ' + expression, source)
        if count != 1:
            raise Attention('魔搭NVIDIA参考字段变化，未提交部署。')
    optional_values = {
        'LLAMA_TAG': repr(runtime_versions.llama_tag(config)),
        'TASK': repr(model.get('task', 'chat')),
    }
    for name, expression in optional_values.items():
        source, _ = re.subn(r'(?m)^' + name + r' = .+$', lambda _: name + ' = ' + expression, source)
    return source


def prepare_catalog_amd(gateway, config, emit, cancel):
    import runtime_versions

    selection, _, model = catalog.details(config['language_selection'], config=config)
    request = dict(
        catalog.deployment(selection, config=config),
        artifact=catalog.manifest(selection, config=config),
        alias=model['alias'],
        context=selection['context'],
        min_vram_gib=model['min_vram_gib'],
        llama_tag=runtime_versions.llama_tag(config),
        task=model.get('task', 'chat'),
    )
    gateway.put('deployment.json', json.dumps(request))
    hub_tokens = runtime_versions.load_hub_tokens(config)
    if hub_tokens.get('hf_token') or hub_tokens.get('modelscope_token'):
        gateway.put('.hub-tokens.json', json.dumps(hub_tokens))
        gateway.run(
            f'import pathlib\np = pathlib.Path({repr(gateway.remote)}) / ".hub-tokens.json"\n'
            'if p.is_file(): p.chmod(0o600)\nresult = {"secured": True}',
            timeout=15,
        )
    import aetherhub_paths
    for name in ['catalog-amd-worker.py', 'model_artifacts.py']:
        gateway.put(name, aetherhub_paths.asset_path(name, code_root=ROOT).read_text(encoding='utf8'))
    gateway.run("ROOT=" + repr(gateway.remote) + '\n' + """import pathlib,subprocess,sys,json
root=pathlib.Path(ROOT);pidfile=root/'worker.pid'
active=False
if pidfile.exists():
 command=pathlib.Path('/proc')/pidfile.read_text().strip()/'cmdline'
 active=command.exists() and str(root/'catalog-amd-worker.py').encode() in command.read_bytes()
if not active:
 (root/'status.json').write_text(json.dumps({'stage':'starting'}))
 with (root/'worker.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-u',str(root/'catalog-amd-worker.py')],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 pidfile.write_text(str(p.pid))
result={'submitted':True}
""")
    wait_state(gateway, 'status.json', emit, cancel, {'ready'})


def start_bridge(config_file, folder, cancel):
    config = json.loads(config_file.read_text(encoding='utf8'))
    script = ROOT / 'notebook_model_bridge.py'
    pidfile = folder / 'bridge.pid'
    with socket.socket() as probe:
        occupied = probe.connect_ex(('127.0.0.1', config['local_port'])) == 0
    if occupied:
        try:
            import psutil
            command = psutil.Process(int(pidfile.read_text())).cmdline()
            owned = str(script) in command and str(config_file) in command
        except Exception:
            owned = False
        if not owned:
            raise Attention('本机魔搭模型端口被其他程序占用，未停止或替换该程序。')
        return
    with (folder / 'bridge.log').open('ab') as log:
        process = subprocess.Popen([sys.executable, '-B', '-X', 'utf8', str(script), str(config_file)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    pidfile.write_text(str(process.pid))
    for _ in range(40):
        if cancel.is_set():
            raise Stopped('已取消等待，云端和本机连接保留。')
        if process.poll() is not None:
            raise Attention('魔搭本机连接未启动，请查看私有目录的bridge.log。')
        with socket.socket() as probe:
            if probe.connect_ex(('127.0.0.1', config['local_port'])) == 0:
                return
        cancel.wait(.25)
    raise Attention('魔搭本机连接尚未就绪，请稍后再次准备。')


def prepare_engine_worker(gateway, config, selection, model, artifact, engine_id, emit, cancel):
    """Deploy a pluggable engine worker (Strata / vLLM / Audio / Media) on ModelScope NVIDIA or AMD."""
    import runtime_versions
    from engines import audio as audio_engine
    from engines import media as media_engine
    from engines import strata as strata_engine
    from engines import vllm as vllm_engine

    backend = 'rocm' if selection['provider'] == 'modelscope-amd' else 'cuda'
    request = dict(
        catalog.deployment(selection, config=config),
        artifact=artifact,
        alias=model['alias'],
        context=selection['context'],
        min_vram_gib=model['min_vram_gib'],
        engine=engine_id,
        task=model.get('task', artifact.get('task', 'chat')),
    )
    if engine_id == 'strata':
        request['strata_release'] = strata_engine.resolve_strata_release(config)
        request['strata_arch'] = strata_engine.detect_strata_arch(
            artifact.get('repository', ''), artifact.get('filename', ''),
        )
        worker_source = strata_engine.build_strata_worker_source(
            release=request['strata_release'], backend=backend, arch=request['strata_arch'],
        )
    elif engine_id == 'vllm':
        if artifact.get('quantization'):
            request['quantization'] = artifact['quantization']
        worker_source = vllm_engine.build_vllm_worker_source()
    elif engine_id == 'audio':
        worker_source = audio_engine.build_audio_worker_source()
    elif engine_id == 'media':
        worker_source = media_engine.build_media_worker_source()
    else:
        raise Attention(f'暂不支持魔搭引擎：{engine_id}')

    gateway.put('deployment.json', json.dumps(request, ensure_ascii=False, indent=2))
    hub_tokens = runtime_versions.load_hub_tokens(config)
    if hub_tokens.get('hf_token') or hub_tokens.get('modelscope_token'):
        gateway.put('.hub-tokens.json', json.dumps(hub_tokens))
        gateway.run(
            f'import pathlib\np = pathlib.Path({repr(gateway.remote)}) / ".hub-tokens.json"\n'
            'if p.is_file(): p.chmod(0o600)\nresult = {"secured": True}',
            timeout=15,
        )
    gateway.put('model_artifacts.py', (ROOT / 'model_artifacts.py').read_text(encoding='utf8'))
    gateway.put('engine-worker.py', worker_source)
    gateway.run("ROOT=" + repr(gateway.remote) + '\n' + """import pathlib,subprocess,sys,json
root=pathlib.Path(ROOT);pidfile=root/'worker.pid'
active=False
if pidfile.exists():
 command=pathlib.Path('/proc')/pidfile.read_text().strip()/'cmdline'
 active=command.exists() and str(root/'engine-worker.py').encode() in command.read_bytes()
if not active:
 (root/'status.json').write_text(json.dumps({'stage':'starting'}))
 with (root/'worker.log').open('ab') as log:
  p=subprocess.Popen([sys.executable,'-u',str(root/'engine-worker.py')],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 pidfile.write_text(str(p.pid))
result={'submitted':True}
""")
    wait_state(gateway, 'status.json', emit, cancel, {'ready'})


def prepare_modelscope(config, emit, cancel):
    import language_options
    selection = catalog.validate(config.get('language_selection'), config=config)
    if cancel.is_set():
        raise Stopped('已取消等待。')
    gateway, folder = connect(config, selection, emit)
    spec = catalog.deployment(selection, config=config) if catalog.is_new(selection) else SPECS[selection['provider']]
    gateway.ensure_dirs()
    _, _, model = catalog.details(selection, config=config)
    artifact = catalog.manifest(selection, config=config) if catalog.is_new(selection) else {}
    engine_id = str(model.get('engine') or artifact.get('engine') or '').strip().lower()
    if engine_id in {'strata', 'vllm', 'audio', 'media'}:
        prepare_engine_worker(gateway, config, selection, model, artifact, engine_id, emit, cancel)
    elif selection['provider'] == 'modelscope-amd':
        if catalog.is_new(selection):
            prepare_catalog_amd(gateway, config, emit, cancel)
        else:
            prepare_amd(gateway, config, emit, cancel)
    else:
        prepare_nvidia(gateway, config, emit, cancel)
    if cancel.is_set():
        raise Stopped('已取消等待，云端任务保留。')
    key = gateway.run('from pathlib import Path\nimport secrets\np=Path(' + repr(gateway.remote + '/api-key') + ")\nif not p.exists():p.write_text('sk-'+secrets.token_urlsafe(32))\np.chmod(0o600)\nresult={'api_key':p.read_text().strip()}")['api_key']
    if engine_id in {'strata', 'vllm', 'audio', 'media'}:
        engine_name = engine_id
    else:
        engine_name = 'ollama' if (selection['provider'] == 'modelscope-nvidia' and not catalog.is_new(selection)) else 'llama.cpp'
    value = {'api_key': key, 'model': model['alias'],
             'base_url': 'http://127.0.0.1:' + str(spec['local_port']) + '/v1',
             'context_length': selection['context'], 'local_port': spec['local_port'],
             'remote_port': spec['remote_port'], 'engine': engine_name,
             'gateway_session': str(folder / 'private/gateway-session.json'),
             'token_entry': str(folder / 'private/private-token-entry.json')}
    if catalog.is_new(selection):
        remote_procs = remote_processes_for_engine(engine_id, selection['provider'])
        value.update(remote_root=gateway.remote, bridge_folder=str(folder), remote_processes=remote_procs)
    file = language_options.connection_path(config, selection)
    atomic_json(file, value)
    start_bridge(file, folder, cancel)
    language_options.verify_connection(value, selection, chat=False, config=config)
    emit('魔搭模型目录已验证，下一步测试真实回答。')
    return value
