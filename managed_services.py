"""Model deployment registry decoupled from any external client app."""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import threading

from gateway import Attention, atomic_json
import model_catalog as catalog

ROOT = Path(__file__).resolve().parent
LOCK = threading.RLock()


def registry_path(config):
    return Path(config.get('workbench_root', ROOT)) / 'private/managed-services.json'


def language_record(config, selection):
    import language_options

    selection, provider, model = catalog.details(selection, config=config)
    root = Path(config.get('workbench_root', ROOT))
    connection_file = language_options.connection_path(config, selection)
    if selection['provider'] == 'radeon' and not catalog.is_new(selection) and config.get('language_root'):
        connection_file = Path(config['language_root']) / 'private/connection.json'
    elif selection['provider'] == 'colab-a100' and not catalog.is_new(selection):
        connection_file = Path(config.get('colab_root', ROOT.parent / 'colab-qwen38')) / '.private/connection.json'
    identity = 'language:' + selection['provider'] + ':' + (selection['model'] + ':' if catalog.is_new(selection) else '') + str(selection['context'])
    record = {
        'id': identity,
        'kind': 'language',
        'title': model['name'],
        'provider': selection['provider'],
        'platform': provider['name'],
        'selection': selection,
        'connection_file': str(connection_file),
        'state': 'registered',
    }
    if connection_file.exists() and catalog.is_new(selection):
        value = json.loads(connection_file.read_text(encoding='utf8'))
        record.update({k: value[k] for k in ['remote_root', 'remote_processes', 'remote_port', 'bridge_folder', 'kernel_metadata', 'local_process'] if k in value})
    return record


def image_record(config):
    return {
        'id': 'image:modelscope-nvidia:qwen-image-21',
        'kind': 'image',
        'title': 'Qwen-Image 2.1 Turbo',
        'provider': 'modelscope-nvidia',
        'platform': '魔搭 · NVIDIA 24GB',
        'connection_file': str(Path(config['image_root']) / 'private/connection.json'),
        'remote_root': '/mnt/workspace/qwen-image-21',
        'state': 'registered',
    }


def webapp_record(config, spec, *, bridge_pid_file=None, bridge_log=None):
    slug = spec.get('slug') or spec.get('id', 'webapp')
    record = {
        'id': 'webapp:' + spec.get('provider', 'radeon') + ':' + slug,
        'kind': 'webapp',
        'title': spec['title'],
        'provider': spec.get('provider', 'radeon'),
        'platform': spec.get('platform', 'Radeon Cloud · 48GB'),
        'space_id': spec.get('space_id', ''),
        'ui_url': spec.get('ui_url', ''),
        'bridge_base': spec.get('bridge_base', ''),
        'health_path': spec.get('health_path', '/'),
        'local_port': spec.get('local_port'),
        'remote_port': spec.get('remote_port'),
        'remote_root': spec.get('remote_root'),
        'remote_processes': [list(p) for p in spec.get('remote_processes', [])],
        'state': 'registered',
    }
    if bridge_pid_file:
        record['local_process'] = {
            'pid_file': str(bridge_pid_file),
            'script': str(ROOT / 'compute/radeon_webapp_bridge.py'),
            'required_args': [str(bridge_log)] if bridge_log else [],
        }
    return record


def records(config):
    path = registry_path(config)
    with LOCK:
        values = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
    seeds = []
    root = Path(config.get('workbench_root', ROOT)) / 'private/language-options'
    models, providers, _, _ = catalog._runtime_catalog(config)
    for provider in providers:
        if provider['id'] == 'local-gpu':
            continue
        for model in models:
            if model['id'] not in provider['models']:
                continue
            for context in model['contexts']:
                selection = {'provider': provider['id'], 'model': model['id'], 'context': context}
                connection = root / (catalog.key(selection) + '.json')
                if connection.exists():
                    value = json.loads(connection.read_text(encoding='utf8'))
                    if value.get('base_url') and value.get('model') == model['alias']:
                        seeds.append(language_record(config, selection))
    if config.get('image_root') and not config.get('portable'):
        seeds.append(image_record(config))
    by_id = {v['id']: v for v in seeds}
    by_id.update({v['id']: v for v in values})
    return copy.deepcopy(list(by_id.values()))


def register(config, record):
    if record.get('kind') not in {'language', 'image', 'webapp', 'video', 'audio', 'embedding'}:
        raise Attention('模型服务类型尚未定义。')
    if not record.get('id') or not record.get('provider'):
        raise Attention('模型服务缺少部署标识。')
    value = copy.deepcopy(record)
    value['registered_at'] = datetime.now(timezone.utc).isoformat()
    with LOCK:
        path = registry_path(config)
        old = json.loads(path.read_text(encoding='utf8')) if path.exists() else []
        atomic_json(path, [r for r in old if r['id'] != value['id']] + [value])


def set_state(config, record, state):
    register(config, dict(record, state=state))


def mark_stopped_by_service(config, service):
    """Synchronize legacy managed-services.json when a service is dismissed or stopped in deployments.json."""
    if not isinstance(service, dict):
        return False
    path = registry_path(config)
    with LOCK:
        if not path.is_file():
            return False
        try:
            old = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            return False
        if not isinstance(old, list):
            return False
        changed = False
        svc_machine = service.get('machine')
        svc_conn = str(service.get('connection_file') or '')
        svc_remote = str(service.get('remote_root') or '')
        svc_sel = service.get('selection') if isinstance(service.get('selection'), dict) else None
        for rec in old:
            if not isinstance(rec, dict) or rec.get('state') == 'stopped':
                continue
            matched = False
            if svc_conn and str(rec.get('connection_file') or '') == svc_conn:
                matched = True
            elif svc_remote and str(rec.get('remote_root') or '') == svc_remote:
                matched = True
            elif svc_sel and rec.get('selection') == svc_sel:
                matched = True
            elif service.get('kind') == 'image' and rec.get('kind') == 'image' and rec.get('provider') == svc_machine:
                matched = True
            if matched:
                rec['state'] = 'stopped'
                changed = True
        if changed:
            atomic_json(path, old)
        return changed


def find(config, identity):
    value = next((r for r in records(config) if r['id'] == identity), None)
    if value is None:
        raise Attention('未找到该模型服务，未停止任何资源。')
    return value


def public(config):
    values = records(config)
    return [
        {
            'id': r['id'],
            'kind': r['kind'],
            'title': r['title'],
            'platform': r['platform'],
            'provider': r['provider'],
            'state': r.get('state', 'registered'),
        }
        for r in values
    ]
