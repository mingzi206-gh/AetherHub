"""Cloud language model orchestration: connection resolution, verification, and platform preparation."""
import json
from pathlib import Path
import re
import secrets
import sys
import time

import requests

from compute import kaggle as _kaggle
from gateway import Attention, Stopped, atomic_json, session
import model_catalog as catalog

ROOT = Path(__file__).resolve().parent


def private_root(config):
    return Path(config.get('workbench_root', ROOT)) / 'private/language-options'


def candidate(config):
    return catalog.validate(config.get('language_selection'), config=config, for_deployment=True)


def connection_path(config, selection):
    return private_root(config) / (catalog.key(selection) + '.json')


def _check_cancel(cancel, message='已取消后续模型部署操作。'):
    if cancel is not None and cancel.is_set():
        raise Stopped(message)


def connection(config, selection, cancel=None):
    _check_cancel(cancel, '已取消连接复用检查。')
    selection = catalog.validate(selection, config=config)
    provider = selection['provider']
    paths = [connection_path(config, selection)]
    if provider == 'radeon' and not catalog.is_new(selection):
        if not config.get('language_root'):
            raise Attention('尚未配置 Radeon 语言模型目录（config.json -> language_root）。')
        paths = [Path(config['language_root']) / 'private/connection.json']
    elif provider == 'colab-a100' and not catalog.is_new(selection):
        paths = [Path(config.get('colab_root', ROOT.parent / 'colab-qwen38')) / '.private/connection.json']
    elif provider == 'kaggle' and not catalog.is_new(selection):
        kaggle_root = config.get('kaggle_root')
        if kaggle_root:
            paths += [Path(kaggle_root) / 'connection.json']
    elif provider == 'colab-t4' and not catalog.is_new(selection):
        replica = Path(config.get('colab_replica_root', ROOT.parent / 'colab-replica'))
        settings_file = replica / 'config.json'
        if settings_file.exists():
            _check_cancel(cancel, '已取消连接复用检查。')
            settings = json.loads(settings_file.read_text(encoding='utf8'))
            state_file = Path(settings.get('state_file', 'current_cf_url.txt'))
            if not state_file.is_absolute():
                state_file = replica / state_file
            key_file = replica / 'runtime_api_key.txt'
            if state_file.exists() and key_file.exists():
                _check_cancel(cancel, '已取消连接复用检查。')
                url = state_file.read_text(encoding='utf8').strip()
                if re.fullmatch(r'https://[a-z0-9-]+\.trycloudflare\.com', url):
                    if not paths[0].exists():
                        _check_cancel(cancel, '已取消连接复用检查。')
                        return {'base_url': url + '/v1', 'api_key': key_file.read_text().strip(), 'model': 'deepseek-heretic-9b'}
    for path in paths:
        _check_cancel(cancel, '已取消连接复用检查。')
        if path.exists():
            value = json.loads(path.read_text(encoding='utf8'))
            if value.get('model') == catalog.details(selection, config=config)[2]['alias']:
                return value
    raise Attention('尚无该模型的可用连接，请先部署。')


def verify_connection(value, selection, chat=True, cancel=None, config=None):
    _, _, model = catalog.details(selection, config=config)
    base = value['base_url'].rstrip('/')
    if not re.fullmatch(r'(?:https://[a-zA-Z0-9.-]+|http://(?:127\.0\.0\.1|localhost)(?::\d+)?)/v1', base):
        raise Attention('模型连接地址不符合本机或 HTTPS 服务格式。')
    headers = {'Authorization': 'Bearer ' + value['api_key']} if value.get('api_key') else {}
    client = session()
    _check_cancel(cancel, '已取消连接验证，尚未发起外部请求。')
    is_https_tunnel = base.startswith('https://')
    is_loopback = base.startswith(('http://127.0.0.1', 'http://localhost'))
    deadline = time.monotonic() + (45.0 if is_https_tunnel else (30.0 if is_loopback else 0.0))
    req_timeout = 20 if is_loopback else 12
    last_exc = None
    r = None
    while True:
        _check_cancel(cancel, '已取消连接验证。')
        try:
            r = client.get(base + '/models', headers=headers, timeout=req_timeout)
            if r.status_code in {502, 503, 504} and (is_https_tunnel or is_loopback) and time.monotonic() < deadline:
                last_exc = requests.HTTPError(f'HTTP {r.status_code}')
                if cancel is not None and hasattr(cancel, 'wait'):
                    if cancel.wait(3.0):
                        raise Stopped('已取消连接验证。')
                else:
                    time.sleep(3.0)
                continue
            r.raise_for_status()
            break
        except (requests.exceptions.SSLError, requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            last_exc = exc
            if not (is_https_tunnel or is_loopback) or time.monotonic() >= deadline:
                raise
            if cancel is not None and hasattr(cancel, 'wait'):
                if cancel.wait(3.0):
                    raise Stopped('已取消连接验证。')
            else:
                time.sleep(3.0)
    if r is None and last_exc is not None:
        raise last_exc
    _check_cancel(cancel, '模型列表已读取；已取消后续上下文核验。')
    ids = [item.get('id') for item in r.json().get('data', [])]
    if model['alias'] not in ids:
        raise Attention('上游连接返回了其他模型，未登记此服务。')
    engine = value.get('engine') or {
        'kaggle': 'ollama',
        'modelscope-nvidia': 'ollama',
        'modelscope-amd': 'llama.cpp',
        'colab-t4': 'llama.cpp',
        'colab-a100': 'llama.cpp',
        'radeon': 'llama.cpp',
    }.get(selection['provider'])
    try:
        _check_cancel(cancel, '已取消上下文核验。')
        if engine == 'ollama':
            response = client.get(base[:-3] + '/api/ps', headers=headers, timeout=req_timeout)
            response.raise_for_status()
            models = response.json().get('models', [])
            loaded = next(
                (
                    item for item in models
                    if item.get('name', '') == model['alias']
                    or item.get('name', '').startswith(model['alias'] + ':')
                    or item.get('model', '') == model['alias']
                ),
                None,
            )
            actual_context = loaded.get('context_length') if loaded else None
        elif engine == 'llama.cpp':
            response = client.get(base[:-3] + '/props', headers=headers, timeout=req_timeout)
            response.raise_for_status()
            actual_context = response.json().get('default_generation_settings', {}).get('n_ctx')
        elif engine in {'strata', 'vllm', 'audio', 'media'}:
            models_data = r.json().get('data', [])
            matched = next((item for item in models_data if item.get('id') == model['alias']), None)
            ctx_hint = matched.get('max_model_len') if isinstance(matched, dict) else None
            actual_context = ctx_hint if isinstance(ctx_hint, int) and ctx_hint >= 1024 else selection['context']
        else:
            actual_context = None
    except (requests.RequestException, ValueError, TypeError, AttributeError):
        raise Attention('无法读取模型运行实例的实际上下文，连接保持未验证。') from None
    requested_ctx = selection['context']
    if type(actual_context) is not int or actual_context < 1024:
        raise Attention('模型运行实例上下文无法验证。')
    fallback_ok = (
        actual_context < requested_ctx
        and (
            bool(value.get('fallback_note'))
            or value.get('actual_context') == actual_context
            or value.get('context_length') == actual_context
        )
    )
    if actual_context != requested_ctx and not fallback_ok:
        raise Attention(f'模型运行实例上下文（{actual_context}）与所选值（{requested_ctx}）不符或无法验证。')
    _check_cancel(cancel, '运行实例上下文已核验；已取消后续推理测试。')
    answer = None
    if chat:
        _check_cancel(cancel, '已取消后续推理测试。')
        task_mode = str(model.get('task') or 'chat').strip().lower()
        if task_mode == 'embedding':
            r = client.post(
                base + '/embeddings',
                headers=headers,
                json={'model': model['alias'], 'input': 'connectivity check'},
                timeout=90,
            )
            r.raise_for_status()
            _check_cancel(cancel, '向量接口已返回；已取消后续登记。')
            if not (r.json().get('data') or []):
                raise Attention('向量接口未返回有效 embedding 数据。')
            answer = 'embedding_ok'
        elif task_mode == 'rerank':
            r = client.post(
                base + '/rerank',
                headers=headers,
                json={'model': model['alias'], 'query': 'test', 'documents': ['doc a', 'doc b']},
                timeout=90,
            )
            r.raise_for_status()
            _check_cancel(cancel, '重排接口已返回；已取消后续登记。')
            answer = 'rerank_ok'
        elif task_mode in {'asr', 'tts', 'image', 'video'}:
            answer = f'{task_mode}_ok'
        else:
            import model_capabilities
            cap = model_capabilities.resolve_capabilities(model)
            base_payload = {
                'model': model['alias'],
                'stream': False,
                'max_tokens': cap['probe_max_tokens'],
                'temperature': 0,
                'messages': [
                    {'role': 'system', 'content': '直接简短回答。'},
                    {'role': 'user', 'content': '17乘19是多少？只回答数字。'},
                ],
            }
            payload = dict(base_payload)
            model_capabilities.apply_thinking(payload, cap, enable=False)
            r = client.post(
                base + '/chat/completions',
                headers=headers,
                json=payload,
                timeout=150,
            )
            if r.status_code in {400, 422, 500}:
                r = client.post(
                    base + '/chat/completions',
                    headers=headers,
                    json=base_payload,
                    timeout=150,
                )
            r.raise_for_status()
            _check_cancel(cancel, '推理请求已返回；已取消后续登记。')
            msg_obj = (r.json().get('choices') or [{}])[0].get('message') or {}
            answer = str(msg_obj.get('content') or '')
            reasoning = str(msg_obj.get('reasoning_content') or msg_obj.get('reasoning') or '')
            if not answer.strip() and not reasoning.strip():
                raise Attention('接口已返回，但模型输出为空，未通过连通性验证。')
    return {
        'passed': True,
        'model': model['alias'],
        'context': actual_context,
        'answer': answer,
        'context_verified': True,
    }


kaggle_api = _kaggle.kaggle_api
kernel_state = _kaggle.kernel_state
initial_kernel_state = _kaggle.initial_kernel_state
parse_endpoint = _kaggle.parse_endpoint
pushed_kernel_ref = _kaggle.pushed_kernel_ref


def kaggle_service_source(source, old_key, key, selection=None, config=None):
    return _kaggle.kaggle_service_source(source, old_key, key, selection=selection, config=config, root=ROOT)


def prepare_kaggle(config, emit, cancel):
    return _kaggle.prepare_kaggle(
        config,
        emit,
        cancel,
        candidate_fn=candidate,
        connection_path_fn=connection_path,
        private_root_fn=private_root,
        verify_connection_fn=verify_connection,
        kaggle_api_fn=kaggle_api,
        initial_kernel_state_fn=initial_kernel_state,
        kernel_state_fn=kernel_state,
        parse_endpoint_fn=parse_endpoint,
        pushed_kernel_ref_fn=pushed_kernel_ref,
        kaggle_service_source_fn=kaggle_service_source,
        root=ROOT,
    )


def prepare(config, emit, cancel):
    import providers

    selection = candidate(config)
    try:
        existing = connection(config, selection, cancel)
        verify_connection(existing, selection, chat=False, cancel=cancel, config=config)
        emit('当前模型接口可用，复用已有服务。')
        return {'reused': True}
    except Exception as error:
        if isinstance(error, Stopped):
            raise
        if cancel.is_set():
            raise Stopped('已取消检查并复用已有模型。') from None
    provider = selection['provider']
    if provider == 'radeon':
        if catalog.is_new(selection):
            from compute import radeon as _radeon
            _radeon.prepare_radeon_language(config, emit, cancel)
        else:
            providers.recover_language(config, emit, cancel)
    elif provider in {'modelscope-nvidia', 'modelscope-amd'}:
        from modelscope_adapter import prepare_modelscope
        prepare_modelscope(config, emit, cancel)
    elif provider == 'kaggle':
        prepare_kaggle(config, emit, cancel)
    elif provider == 'colab-a100' and not catalog.is_new(selection):
        root = Path(config.get('colab_root', ROOT.parent / 'colab-qwen38'))
        emit('仅恢复已有 Colab A100 的本机转发，不创建计费实例。')
        providers.command([sys.executable, '-B', '-X', 'utf8', str(root / 'manage.py'), 'connect'], emit, cancel, timeout=100)
    else:
        keyfile = connection_path(config, selection)
        value = json.loads(keyfile.read_text(encoding='utf8')) if keyfile.exists() else {
            'model': catalog.details(selection, config=config)[2]['alias'],
            'api_key': secrets.token_urlsafe(48),
        }
        atomic_json(keyfile, value)
        control = private_root(config) / ('colab-a100-request.json' if provider == 'colab-a100' else 'colab-request.json')
        replica_root = Path(config.get('colab_replica_root', str(ROOT.parent / 'colab-replica'))).resolve()
        colab_account = (
            config.get('colab_a100_account') if provider == 'colab-a100' else config.get('colab_account')
        )
        force_account = config.get('_force_colab_account') or None
        force_gpu_order = config.get('_force_colab_gpu_order') or None
        from compute import colab as _colab
        c_opts = _colab.colab_settings(config)
        atomic_json(
            control,
            {
                'replica_root': str(replica_root),
                'workbench_root': str(Path(config.get('workbench_root', ROOT))),
                'context': selection['context'],
                'connection_file': str(keyfile),
                'account': force_account or colab_account,
                'force_account': force_account,
                'disabled_accounts': c_opts['disabled_accounts'],
                'min_ccu_floor': c_opts['min_ccu_floor'],
                'selection': selection,
                'gpu_order': list(force_gpu_order) if force_gpu_order else c_opts['gpu_order'],
                'strict_gpu_order': bool(force_gpu_order),
                'drive_cache': c_opts['drive_cache'],
                'allow_cohost': bool(config.get('_allow_cohost')),
                'target_colab_endpoint': str(config.get('_target_colab_endpoint') or ''),
            },
        )
        venv_py = replica_root / '.venv/Scripts/python.exe'
        if not venv_py.is_file():
            venv_py = replica_root / '.venv/bin/python'
        runner_py = str(venv_py) if venv_py.is_file() else sys.executable
        on_gpu_acq = config.get('_on_gpu_acquired')

        def _colab_emit(message):
            text = getattr(message, 'message', str(message))
            if isinstance(text, str) and text.startswith('WORKBENCH_GPU_ACQUIRED='):
                if callable(on_gpu_acq):
                    try:
                        payload = json.loads(text.split('=', 1)[1])
                        on_gpu_acq(payload if isinstance(payload, dict) else {})
                    except Exception:
                        pass
                return
            emit(message)

        providers.command([runner_py, '-B', '-X', 'utf8', str(ROOT / 'colab_adapter.py'), str(control)], _colab_emit, cancel, timeout=2400)
    return {'prepared': True, 'selection': selection}


def check_candidate(config, emit, cancel, *, chat=True):
    if cancel.is_set():
        raise Stopped('已取消等待。')
    selection = candidate(config)
    result = verify_connection(connection(config, selection, cancel), selection, chat=chat, cancel=cancel, config=config)
    _check_cancel(cancel)
    import managed_services
    managed_services.register(config, managed_services.language_record(config, selection))
    emit('模型接口连通性验证通过。')
    return result
