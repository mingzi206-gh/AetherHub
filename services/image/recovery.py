"""ComfyUI image service recovery on ModelScope NVIDIA."""
import json
from pathlib import Path

from gateway import Attention, Notebook

ROOT = Path(__file__).resolve().parent.parent.parent
COMFY = (
    'https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/c5751c81abe131202eea9e4c66d000589013dd0b',
    'c983ed82b6f56f6c5377633fcb47283ea57867239c2d43df32850583c157c84a',
)


def recover_image(
    config,
    emit,
    cancel,
    *,
    load_image_core_fn=None,
    ensure_cache_fn=None,
    poll_fn=None,
    root=ROOT,
):
    if load_image_core_fn is None:
        from compute.modelscope import load_image_core as load_image_core_fn
    if ensure_cache_fn is None or poll_fn is None:
        import providers
        ensure_cache_fn = ensure_cache_fn or providers.ensure_cache
        poll_fn = poll_fn or providers.poll

    project_root = Path(root)
    core = load_image_core_fn(config)
    image_root = Path(config['image_root'])
    manager = core.RecoveryManager(image_root, emit=emit, cancel=cancel, allow_browser=False)
    try:
        notebook = manager.connect(timeout=90)
    except core.UserError as error:
        raise Attention(str(error)) from None
    gateway = Notebook(
        manager.gateway.state['api'],
        manager.gateway.state['cookies'],
        'qwen-image-21',
        '/mnt/workspace/qwen-image-21',
    )
    gateway.ensure_dirs()
    state = manager.cloud('inspect')
    missing_weights = not all(item['ok'] for item in state['models'])
    runtime = gateway.run("from pathlib import Path\nresult={'source':Path('/mnt/workspace/qwen-image-21/source/ComfyUI/main.py').is_file()}")
    missing_runtime = not state['python_exists'] or not state['start_script_exists'] or not runtime['source']
    if missing_weights or missing_runtime:
        emit('检测到缺失文件，进入固定版本安装；已有用户文件保留。')
        gateway.ensure_dirs('logs')
        gateway.ensure_dirs('source')
        if missing_weights:
            gateway.put('workbench-image-manifest.json', json.dumps(manager.manifest))
            import aetherhub_paths
            gateway.put('image-download.py', aetherhub_paths.asset_path('image-download.py', code_root=project_root).read_text(encoding='utf8'))
        if missing_runtime:
            import runtime_versions
            cache_root = runtime_versions.cache_dir(config)
            archive = ensure_cache_fn(
                cache_root / 'ComfyUI-c5751c81abe131202eea9e4c66d000589013dd0b/ComfyUI-c5751c81abe131202eea9e4c66d000589013dd0b.tar.gz',
                'https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/c5751c81abe131202eea9e4c66d000589013dd0b',
                'c983ed82b6f56f6c5377633fcb47283ea57867239c2d43df32850583c157c84a',
                emit,
            )
            gateway.put('run/comfy-source-upload.tar.gz', archive.read_bytes(), binary=True, missing_only=True)
            import aetherhub_paths
            gateway.put('image-setup.py', aetherhub_paths.asset_path('image-setup.py', code_root=project_root).read_text(encoding='utf8'))
            gateway.put('start-comfy.sh', (project_root / 'start-comfy.sh').read_text(encoding='utf8'), missing_only=True)
            gateway.put('extra_model_paths.yaml', (project_root / 'extra_model_paths.yaml').read_text(encoding='utf8'), missing_only=True)
        operations = (
            ([('image-download.py', 'workbench-image-download')] if missing_weights else [])
            + ([('image-setup.py', 'workbench-image-setup')] if missing_runtime else [])
        )
        code = "import pathlib,subprocess,sys,json\nroot=pathlib.Path('/mnt/workspace/qwen-image-21')\nresult={'workers':{}}\n"
        code += 'operations=' + repr(operations) + '\n'
        code += """for script,name in operations:
 p=root/'run'/(name+'.pid');active=False
 if p.exists():
  proc=pathlib.Path('/proc')/p.read_text().strip()/'cmdline'
  active=proc.exists() and str(root/script).encode() in proc.read_bytes()
 if not active:
  state=root/'run'/('workbench-image-download.json' if script=='image-download.py' else 'setup-progress.json')
  state.write_text(json.dumps({'phase':'starting'} if script=='image-download.py' else {'stage':'starting'}))
  with (root/'logs'/(name+'.log')).open('ab') as log:
   child=subprocess.Popen([sys.executable,'-u',str(root/script)],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
  p.write_text(str(child.pid))
 result['workers'][name]='reused' if active else 'started'
"""
        gateway.run(code)
        checks = {}
        if missing_weights:
            checks['生图权重'] = 'run/workbench-image-download.json'
        if missing_runtime:
            checks['ComfyUI 环境'] = 'run/setup-progress.json'
        poll_fn(gateway, checks, emit, cancel)
    manager.ensure_worker_files()
    gateway.run("""from pathlib import Path
import shutil
root=Path('/mnt/workspace/qwen-image-21');folder=root/'user/default/workflows';folder.mkdir(parents=True,exist_ok=True)
path=folder/'Qwen_Image_21_A10.json'
if not path.exists():shutil.copy2(root/'workflow-ui.json',path)
result={'workflow_available':path.exists()}
""")
    try:
        # Original lock, bridge ownership, real-image and WebSocket verification remain in use.
        result = manager.recover(periodic=False, timeout=90)
    except core.UserError as error:
        raise Attention(str(error)) from None
    import managed_services
    managed_services.register(config, managed_services.image_record(config))
    return {
        'connected': result['passed'],
        'instance': notebook['InstanceId'],
        'image': result['generation'],
        'periodic_started': False,
        'downloaded_models': missing_weights,
    }
