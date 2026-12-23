"""Small recovery operations executed inside this owner's existing Notebook."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess

ROOT = Path('/mnt/workspace/qwen-image-21')


def inspect(manifest):
    files = []
    for entry in manifest['files']:
        path = ROOT / 'models' / entry['path']
        size = path.stat().st_size if path.is_file() else None
        files.append({'path': entry['path'], 'size': size,
                      'expected_size': entry['size'], 'ok': size == entry['size']})
    gpu = subprocess.run(
        ['nvidia-smi', '--query-gpu=name,memory.total,memory.used', '--format=csv,noheader'],
        capture_output=True, text=True, timeout=15)
    status_file = ROOT / 'run/periodic-image-status.json'
    previous = json.loads(status_file.read_text()) if status_file.exists() else {}
    return {'root_exists': ROOT.is_dir(), 'models': files,
            'python_exists': (ROOT / 'venv/bin/python').exists(),
            'start_script_exists': (ROOT / 'start-comfy.sh').is_file(),
            'gpu': gpu.stdout.strip() if gpu.returncode == 0 else 'unavailable',
            'previous_worker': {key: previous.get(key) for key in
                                ['completed', 'failed', 'last_success_at', 'phase']}}


def start_comfy(manifest):
    current = inspect(manifest)
    if not all(item['ok'] for item in current['models']):
        return {'ok': False, 'reason': 'model_files_missing_or_wrong_size', 'inspection': current}
    if not current['python_exists'] or not current['start_script_exists']:
        return {'ok': False, 'reason': 'runtime_missing', 'inspection': current}
    if current['gpu'] == 'unavailable':
        return {'ok': False, 'reason': 'gpu_unavailable', 'inspection': current}
    result = subprocess.run(['bash', str(ROOT / 'start-comfy.sh')],
                            capture_output=True, text=True, timeout=30)
    return {'ok': result.returncode == 0, 'exit_code': result.returncode,
            'inspection': current}


def periodic(action):
    path = ROOT / 'periodic-image.py'
    if not path.is_file():
        return {'ok': False, 'reason': 'periodic_script_missing'}
    spec = importlib.util.spec_from_file_location('periodic_recovery', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        module.control(action)
    worker = json.loads(output.getvalue())
    if action == 'start':
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            module.control('status')
        worker = json.loads(output.getvalue())
    worker.pop('history', None)
    return {'ok': True, 'worker': worker}
