"""Managed Colab Pro (A100 High-RAM) WebApp deployment and CCU-safe teardown."""
import json
from pathlib import Path
import subprocess
import sys

from gateway import Attention, Stopped, atomic_json

ROOT = Path(__file__).resolve().parent.parent


def _replica_python(config):
    from compute import colab as _colab

    venv_py, replica_root = _colab._replica_venv_python(config, root=ROOT)
    return (venv_py or sys.executable), replica_root


def deploy_colab_webapp(config, identity, row, spec, emit, cancel, *, command_fn=None):
    py_exe, replica_root = _replica_python(config)
    wb_root = Path(config.get('workbench_root', ROOT))
    ctrl_dir = wb_root / 'private/webapps' / spec['slug']
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    control_path = ctrl_dir / 'colab-deploy.json'
    result_path = ctrl_dir / 'colab-deploy.result.json'
    result_path.unlink(missing_ok=True)

    from compute import colab as _colab
    c_opts = _colab.colab_settings(config)
    account = (
        (row or {}).get('colab_account')
        or config.get('colab_a100_account')
        or config.get('colab_account')
    )
    atomic_json(
        control_path,
        {
            'replica_root': str(replica_root),
            'account': account,
            'deployment_id': f"{spec['provider']}:{spec['id']}",
            'remote_root': f"/content/{spec['slug']}",
            'worker_script': str((ROOT / spec['worker_script']).resolve()),
            'accelerators': c_opts['gpu_order'] or ['G4', 'A100', 'H100', 'L4'],
            'adopt_existing': True,
            'result_file': str(result_path),
            'timeout': 2400,
        },
    )
    if command_fn is None:
        import providers
        command_fn = providers.command
    command_fn([py_exe, '-B', '-X', 'utf8', str(ROOT / 'colab_webapp_runner.py'), 'deploy', str(control_path)], emit, cancel, timeout=2460)
    if not result_path.is_file():
        raise Attention('Colab WebApp 部署未返回结果，请检查日志。')
    res = json.loads(result_path.read_text(encoding='utf8'))
    ui_url = res['ui_url']
    acc_label = res.get('accelerator') or 'GPU'
    resolved_account = res.get('colab_account') or res.get('account') or account
    return {
        'ui_url': ui_url,
        'bridge_base': ui_url,
        'health_path': spec['health_path'],
        'entry_links': [{'label': f'打开 ComfyUI (Colab {acc_label})', 'url': ui_url}],
        'space_id': spec['space_id'],
        'colab_endpoint': res.get('endpoint'),
        'colab_runtime_id': res.get('runtime_id'),
        'colab_accelerator': res.get('accelerator'),
        'colab_account': resolved_account,
        'colab_deployment_id': f"{spec['provider']}:{spec['id']}",
        'remote_root': f"/content/{spec['slug']}",
    }


def stop_colab_webapp(config, service, emit, cancel, *, command_fn=None):
    py_exe, replica_root = _replica_python(config)
    wb_root = Path(config.get('workbench_root', ROOT))
    ctrl_dir = wb_root / 'private/webapps/colab-stop'
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    control_path = ctrl_dir / f"{service.get('id', 'svc')}.json"
    result_path = ctrl_dir / f"{service.get('id', 'svc')}.result.json"
    result_path.unlink(missing_ok=True)

    account = (
        (service or {}).get('colab_account')
        or (service or {}).get('account')
        or config.get('colab_a100_account')
        or config.get('colab_account')
    )
    atomic_json(
        control_path,
        {
            'replica_root': str(replica_root),
            'account': account,
            'deployment_id': service.get('colab_deployment_id') or 'colab-a100:colab-h3-comfy',
            'runtime_id': service.get('colab_runtime_id'),
            'result_file': str(result_path),
        },
    )
    if command_fn is None:
        import providers
        command_fn = providers.command
    acc_label = service.get('colab_accelerator') or 'GPU'
    emit(f'正在释放 Colab {acc_label} 运行时以停止计费（CCU 归零）…')
    command_fn([py_exe, '-B', '-X', 'utf8', str(ROOT / 'colab_webapp_runner.py'), 'stop', str(control_path)], emit, cancel, timeout=120)
    return json.loads(result_path.read_text(encoding='utf8')) if result_path.is_file() else {'ok': True}
