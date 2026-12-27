"""Kaggle platform integration: auth, notebook lifecycle, preparation, and graceful shutdown."""
import contextlib
import io
import json
from pathlib import Path
import re
import secrets
import time

import requests

from gateway import Attention, Stopped, atomic_json, session
import model_catalog as catalog

ROOT = Path(__file__).resolve().parent.parent


def launch_kaggle_login():
    import subprocess
    import sys

    subprocess.Popen(
        [sys.executable, '-m', 'kaggle', 'auth', 'login'],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    return {'message': '已在浏览器发起 Kaggle 授权，完成后点击「刷新状态」。'}


def _check_cancel(cancel, message='已取消后续模型接入操作。'):
    if cancel is not None and cancel.is_set():
        raise Stopped(message)


def kaggle_api(config):
    import os
    ssl_ca = os.environ.get('SSL_CERT_FILE', '').strip()
    if ssl_ca and Path(ssl_ca).is_file() and not os.environ.get('REQUESTS_CA_BUNDLE'):
        os.environ['REQUESTS_CA_BUNDLE'] = ssl_ca
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise Attention('当前环境未安装 kaggle SDK，请执行 `pip install "aetherhub[kaggle]"` 或升级至最新版 `uvx aetherhub`。') from None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            api = KaggleApi()
            api.authenticate()
            return api
        except (Exception, SystemExit):
            raise Attention('Kaggle 尚未登录。请通过 Agent 引导登录（aetherhub_auth_flow）或执行 `aetherhub auth kaggle --start` 完成后重试。') from None


def kernel_state(value):
    status = value.get('status', '') if isinstance(value, dict) else getattr(value, 'status', '')
    return str(getattr(status, 'name', status)).split('.')[-1].upper()


def initial_kernel_state(api, ref):
    """Kaggle masks absent private kernels as 403; confirm absence in our own list."""
    try:
        return kernel_state(api.kernels_status(ref))
    except Exception as error:
        if getattr(error, 'status', None) == 404 or getattr(getattr(error, 'response', None), 'status_code', None) == 404:
            return 'NEW'
        if isinstance(error, ValueError) and 'Cannot access kernel' in str(error):
            owner = api.get_config_value('username')
            if owner and ref.split('/')[0].lower() == owner.lower():
                for page in range(1, 21):
                    try:
                        items = api.kernels_list(mine=True, page=page, page_size=100) or []
                    except Exception:
                        break
                    if any((item.get('ref') if isinstance(item, dict) else getattr(item, 'ref', None)) == ref for item in items):
                        break
                    if len(items) < 100:
                        return 'NEW'
        raise Attention('无法确认 Kaggle 任务状态；请检查登录与平台权限，未重复提交。') from None


def parse_endpoint(text):
    # The API may wrap log data in JSON or SSE events.
    decoded = text
    try:
        events = json.loads(text)
        if isinstance(events, list):
            decoded += '\n' + ''.join(e.get('data', '') for e in events if isinstance(e, dict))
    except (ValueError, TypeError):
        pass
    decoded = decoded.replace('\\/', '/')
    matches = re.findall(r'SERVICE_URL\s+(https://[a-z0-9-]+\.trycloudflare\.com/v1)', decoded)
    return matches[-1] if matches else None


def pushed_kernel_ref(response, expected, api=None, cancel=None):
    def field(record, name):
        return record.get(name) if isinstance(record, dict) else getattr(record, name, None)

    if response is None or field(response, 'error'):
        raise Attention('Kaggle 未接受部署，请检查平台权限与配额；未切换当前模型。')
    owner = expected.split('/')[0].lower()
    candidates = set()
    for name in ('ref', 'url'):
        value = field(response, name)
        if not isinstance(value, str):
            continue
        match = re.fullmatch(
            r'(?:https://(?:www\.)?kaggle\.com/(?:code/|kernels/)?)?'
            r'([a-z0-9_-]+)/([a-z0-9-]+)(?:/versions?/\d+)?/?(?:[?#].*)?',
            value.strip(),
            re.I,
        )
        if match:
            candidates.add('/'.join(match.groups()).lower())
    if len(candidates) == 1:
        ref = next(iter(candidates))
        if ref.split('/')[0] == owner:
            return ref

    # A save receipt can be opaque. Independently confirm only the requested
    # notebook in the authenticated account, without ever submitting again.
    if api is not None:
        for attempt in range(4):
            if attempt and (cancel is None or cancel.wait(4)):
                break
            _check_cancel(cancel, '已结束等待，Kaggle 已提交任务保持原状。')
            try:
                for page in range(1, 21):
                    items = api.kernels_list(mine=True, page=page, page_size=100) or []
                    if any(str(field(item, 'ref')).lower() == expected.lower() for item in items):
                        if kernel_state(api.kernels_status(expected)) in {'QUEUED', 'RUNNING'}:
                            return expected
                        break
                    if len(items) < 100:
                        break
            except Exception:
                # The account index and execution status can lag the save.
                pass
        _check_cancel(cancel, '已结束等待，Kaggle 已提交任务保持原状。')
    raise Attention('已收到 Kaggle 回执，尚未确认本账号的任务正在运行。请查看平台任务，稍后点击「继续这项部署」。')


def kaggle_service_source(source, old_key, key, selection=None, config=None, *, root=ROOT):
    if old_key not in source:
        raise Attention('原Kaggle服务脚本与连接密钥不一致。')
    anchor = 'from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler\n'
    check = "  if self.path.split('?')[0] not in"
    if source.count(anchor) != 1 or source.count(check) != 1 or source.count('  time.sleep(10)') != 1:
        raise Attention('Kaggle参考脚本结构变化，未提交未经核对的关闭接口。')
    source = source.replace(old_key, key).replace(anchor, anchor + '_workbench_stop=threading.Event()\n')
    lifecycle = '''  path=self.path.split('?')[0]
  if path in ['/v1/workbench/lifecycle','/v1/workbench/shutdown']:
   expected='POST' if path.endswith('/shutdown') else 'GET'
   if self.command!=expected:self.send_response(405);self.end_headers();return
   payload=json.dumps({'project':'ai-workbench','graceful_shutdown':True,'accepted':path.endswith('/shutdown')}).encode()
   self.send_response(202 if path.endswith('/shutdown') else 200)
   self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers()
   self.wfile.write(payload);self.wfile.flush()
   if path.endswith('/shutdown'):_workbench_stop.set()
   return
'''
    source = source.replace(check, lifecycle + check)
    source = source.replace('  time.sleep(10)', '  if _workbench_stop.wait(10):break')
    if selection and catalog.is_new(selection):
        _, _, model = catalog.details(selection, config=config)
        source, n = re.subn(r'(?m)^MODEL=.+$', 'MODEL=' + repr(model['alias']), source)
        if n != 1:
            raise Attention('Kaggle参考脚本的模型字段变化，未提交。')
        source = source.replace('OLLAMA_CONTEXT_LENGTH="32768"', 'OLLAMA_CONTEXT_LENGTH=' + repr(str(selection['context'])))
        begin = source.index("with requests.post('http://127.0.0.1:11434/api/pull'")
        end = source.index("print('MODEL_DOWNLOADED'", begin)
        helper = (Path(root) / 'model_artifacts.py').read_text(encoding='utf8')
        source = (
            source[:begin]
            + (
                'exec(compile('
                + repr(helper)
                + ', "model_artifacts.py", "exec"), globals())\nimport_ollama(requests.Session(), "http://127.0.0.1:11434", MODEL, '
                + repr(catalog.manifest(selection, config=config))
                + ', "/kaggle/working", lambda stage, **kw: print(stage, kw, flush=True))\n'
            )
            + source[end:]
        )
        marker = 'import threading,hmac,re'
        residency = (
            "_loaded=next((m for m in result['ps'].get('models',[]) if m.get('model')==MODEL and m.get('context_length')=="
            + str(selection['context'])
            + "),None)\nif not _loaded or _loaded.get('size_vram',0)<_loaded.get('size',1)*.95:raise RuntimeError('Selected model is not GPU resident with the requested context')\n"
        )
        if source.count(marker) != 1:
            raise Attention('Kaggle参考脚本的模型验证位置变化，未提交。')
        source = source.replace(marker, residency + marker)
    return source


def kaggle_llama_service_source(key, selection, config=None, *, root=ROOT):
    """Build self-contained CUDA llama-server Kaggle Dual-T4 script (/tmp storage, MoE offload, 128K KV)."""
    import runtime_versions

    _, _, model = catalog.details(selection, config=config)
    artifact = catalog.manifest(selection, config=config)
    import aetherhub_paths
    template = aetherhub_paths.asset_path('recipes', 'kaggle', 'llama_service.py', code_root=Path(root)).read_text(encoding='utf8')
    helper = (Path(root) / 'model_artifacts.py').read_text(encoding='utf8')
    inject = 'exec(compile(' + repr(helper) + ', "model_artifacts.py", "exec"), globals())\n'
    source = template.replace("MODEL = '__MODEL_ALIAS__'", inject + 'MODEL = ' + repr(model['alias']), 1)
    source = source.replace('CONTEXT = 32768', 'CONTEXT = ' + str(int(selection['context'])), 1)
    source = source.replace("KEY = '__WORKBENCH_KEY__'", 'KEY = ' + repr(key), 1)
    source = source.replace('ARTIFACT = {}', 'ARTIFACT = ' + repr(artifact), 1)
    source = source.replace("LLAMA_TAG = 'b13509'", 'LLAMA_TAG = ' + repr(runtime_versions.llama_tag(config)), 1)
    source = source.replace("TASK = 'chat'", 'TASK = ' + repr(model.get('task', 'chat')), 1)
    return source


def kaggle_strata_service_source(key, selection, config=None, *, root=ROOT):
    """Build self-contained Strata CUDA (sm_75+) Kaggle Dual-T4 script with /kaggle/input auto-mount."""
    _, _, model = catalog.details(selection, config=config)
    artifact = catalog.manifest(selection, config=config)
    import aetherhub_paths
    template = aetherhub_paths.asset_path('recipes', 'kaggle', 'strata_service.py', code_root=Path(root)).read_text(encoding='utf8')
    source = template.replace("MODEL = '__MODEL_ALIAS__'", 'MODEL = ' + repr(model['alias']), 1)
    source = source.replace('CONTEXT = 65536', 'CONTEXT = ' + str(int(selection['context'])), 1)
    source = source.replace("KEY = '__WORKBENCH_KEY__'", 'KEY = ' + repr(key), 1)
    source = source.replace('ARTIFACT = {}', 'ARTIFACT = ' + repr(artifact), 1)
    return source


def prepare_kaggle(
    config,
    emit,
    cancel,
    *,
    candidate_fn=None,
    connection_path_fn=None,
    private_root_fn=None,
    verify_connection_fn=None,
    kaggle_api_fn=None,
    initial_kernel_state_fn=None,
    kernel_state_fn=None,
    parse_endpoint_fn=None,
    pushed_kernel_ref_fn=None,
    kaggle_service_source_fn=None,
    root=ROOT,
):
    if candidate_fn is None or connection_path_fn is None or private_root_fn is None or verify_connection_fn is None:
        import language_options
        candidate_fn = candidate_fn or language_options.candidate
        connection_path_fn = connection_path_fn or language_options.connection_path
        private_root_fn = private_root_fn or language_options.private_root
        verify_connection_fn = verify_connection_fn or language_options.verify_connection

    api_fn = kaggle_api_fn or kaggle_api
    initial_state_fn = initial_kernel_state_fn or initial_kernel_state
    state_fn = kernel_state_fn or kernel_state
    endpoint_fn = parse_endpoint_fn or parse_endpoint
    pushed_ref_fn = pushed_kernel_ref_fn or pushed_kernel_ref
    service_source_fn = kaggle_service_source_fn or kaggle_service_source

    selection = candidate_fn(config)
    _check_cancel(cancel)
    api = api_fn(config)
    _check_cancel(cancel, '已取消Kaggle准备，尚未检查远端任务。')
    old_root = Path(config.get('kaggle_root', Path(config.get('workbench_root', root)) / 'private/kaggle'))
    if config.get('portable') or config.get('release_task'):
        old = {'api_key': '__WORKBENCH_KEY__'}
        import aetherhub_paths
        source = aetherhub_paths.asset_path('recipes', 'kaggle', 'service.py', code_root=Path(root)).read_text(encoding='utf8')
        metadata = dict(
            code_file='service.py',
            language='python',
            kernel_type='script',
            is_private=True,
            enable_gpu=True,
            enable_internet=True,
            dataset_sources=[],
            competition_sources=[],
            kernel_sources=[],
        )
    else:
        old = json.loads((old_root / 'connection.json').read_text(encoding='utf8'))
        source = (old_root / 'service/service.py').read_text(encoding='utf8')
        metadata = json.loads((old_root / 'service/kernel-metadata.json').read_text(encoding='utf8'))
    if old['api_key'] not in source:
        raise Attention('原 Kaggle 服务脚本与连接密钥不一致，请检查原部署文件。')
    target = connection_path_fn(config, selection)
    if target.exists():
        value = json.loads(target.read_text(encoding='utf8'))
    else:
        value = {'model': catalog.details(selection, config=config)[2]['alias'], 'api_key': secrets.token_urlsafe(40)}
        atomic_json(target, value)
    folder = private_root_fn(config) / ('kaggle-worker-' + catalog.key(selection) if catalog.is_new(selection) else 'kaggle-worker')
    folder.mkdir(parents=True, exist_ok=True)
    _, _, selected_model = catalog.details(selection, config=config)
    if selected_model.get('engine') == 'strata' and kaggle_service_source_fn is None:
        (folder / 'service.py').write_text(
            kaggle_strata_service_source(value['api_key'], selection, config=config, root=root),
            encoding='utf8',
        )
        extra_ds = config.get('kaggle_strata_datasets')
        if isinstance(extra_ds, list) and extra_ds:
            metadata['dataset_sources'] = [str(d) for d in extra_ds if isinstance(d, str) and d.strip()]
    elif catalog.is_new(selection) and kaggle_service_source_fn is None:
        (folder / 'service.py').write_text(
            kaggle_llama_service_source(value['api_key'], selection, config=config, root=root),
            encoding='utf8',
        )
    else:
        guard = (
            "import subprocess\n"
            "_cards=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines()\n"
            "if len(_cards)<2 or sum(int(x) for x in _cards)<28000:raise RuntimeError('Expected two T4 GPUs; leaving the current client unchanged')\n"
        )
        (folder / 'service.py').write_text(
            guard + service_source_fn(source, old['api_key'], value['api_key'], selection, config=config),
            encoding='utf8',
        )
    owner = api.get_config_value('username') or metadata.get('id', '').split('/')[0]
    if not owner:
        raise Attention('请先用自己的 Kaggle 账号登录并确认用户名。')
    metadata.update(id=owner + '/tingyulou-qwen-27b-workbench', title='TingYuLou Qwen 27B Workbench', is_private=True)
    if catalog.is_new(selection):
        slug = 'wb-' + selection['model'] + '-' + str(selection['context'])
        metadata.update(id=owner + '/' + slug, title=slug)
    atomic_json(folder / 'kernel-metadata.json', metadata)
    ref = metadata['id']
    _check_cancel(cancel, '本地Kaggle任务配置已准备；已取消远端查询与提交。')
    status = initial_state_fn(api, ref)
    if status not in {'QUEUED', 'RUNNING'}:
        _check_cancel(cancel, '本地Kaggle任务配置已准备；已取消远端提交。')
        emit('提交工作台专用的私有 Kaggle 双 T4 任务，使用账号 GPU 配额。')
        response = api.kernels_push(str(folder), timeout='8400', acc='NvidiaTeslaT4')
        ref = pushed_ref_fn(response, ref, api, cancel)
        if metadata['id'] != ref:
            metadata['id'] = ref
            atomic_json(folder / 'kernel-metadata.json', metadata)
    else:
        emit('复用工作台任务，当前状态：' + status + '。')
    deadline = time.monotonic() + 1800
    running_since = None
    last_heartbeat = 0.0
    previous = None
    seen_log_markers = set()
    recent_log_lines = []
    last_stream_err = ''
    last_verify_err = ''
    log_tags = (
        '[kaggle-llama] ',
        '[kaggle-strata] ',
        'MODEL_DOWNLOADED',
        'LLAMA_SERVER_READY',
        'STRATA_SERVER_READY',
        'OLLAMA_READY',
        'PULL ',
        'ERROR:',
        'Traceback',
        'RuntimeError:',
    )
    while time.monotonic() < deadline:
        if cancel.is_set():
            raise Stopped('已取消等待，Kaggle 已提交任务保持原状。')
        raw_status = api.kernels_status(ref)
        status = state_fn(raw_status)
        failure_msg = ''
        if isinstance(raw_status, dict):
            failure_msg = str(raw_status.get('failureMessage') or raw_status.get('failure_message') or '').strip()
        elif hasattr(raw_status, 'failure_message'):
            failure_msg = str(getattr(raw_status, 'failure_message') or '').strip()
        if status != previous:
            emit('Kaggle：' + status + '；排队不等于模型就绪。')
            previous = status
            if status == 'RUNNING':
                running_since = time.monotonic()
                last_heartbeat = running_since
        elif status == 'RUNNING' and running_since is not None and time.monotonic() - last_heartbeat >= 30:
            elapsed_s = int(time.monotonic() - running_since)
            mins, secs = divmod(elapsed_s, 60)
            tail_hint = f'｜最近日志：{recent_log_lines[-1][:90]}' if recent_log_lines else ''
            err_hint = f'｜诊断：{last_verify_err or last_stream_err}' if (last_verify_err or last_stream_err) else ''
            emit(f'Kaggle：RUNNING（已运行 {mins}分{secs:02d}秒{tail_hint}{err_hint}）')
            last_heartbeat = time.monotonic()
        if status in {'ERROR', 'CANCELLED', 'CANCELED', 'COMPLETE'}:
            extra = ''
            if failure_msg:
                extra += f' 平台原因：{failure_msg[:200]}'
            elif recent_log_lines:
                extra += f' 最近日志：{recent_log_lines[-1][:160]}'
            raise Attention(f'Kaggle 任务已结束或未启动成功（状态：{status}）。{extra} 请检查平台日志；当前模型保留。')
        if status == 'RUNNING':
            # Use the authenticated SDK session and a bounded log stream, matching the successful deployment.
            with api.build_kaggle_client() as client:
                http = client._http_client
                http._init_session()
                response = http._session.get(
                    'https://api.kaggle.com/v1/kernels/logs/stream/' + ref,
                    stream=True,
                    timeout=(10, 30),
                )
                chunks = []
                try:
                    response.raise_for_status()
                    last_stream_err = ''
                    for line in response.iter_lines(decode_unicode=True):
                        if line:
                            chunks.append(line)
                            stripped = line.strip()
                            if stripped and (not recent_log_lines or recent_log_lines[-1] != stripped):
                                recent_log_lines.append(stripped[:180])
                                if len(recent_log_lines) > 12:
                                    recent_log_lines.pop(0)
                            for tag_prefix in log_tags:
                                if tag_prefix in line:
                                    cleaned = line[line.find(tag_prefix):].strip()[:180]
                                    if cleaned not in seen_log_markers:
                                        seen_log_markers.add(cleaned)
                                        emit('Kaggle：' + cleaned)
                                    break
                        endpoint = endpoint_fn('\n'.join(chunks))
                        if endpoint:
                            value.update(
                                base_url=endpoint,
                                context_length=selection['context'],
                                kernel_ref=ref,
                                kernel_metadata=str(folder / 'kernel-metadata.json'),
                            )
                            try:
                                verify_connection_fn(value, selection, chat=False, cancel=cancel, config=config)
                            except Stopped:
                                raise
                            except Exception as v_err:
                                last_verify_err = f'隧道验活暂未通过({v_err.__class__.__name__}: {str(v_err)[:80]})'
                                break
                            atomic_json(target, value)
                            return value
                except Stopped:
                    raise
                except requests.exceptions.ReadTimeout:
                    # Quiet compile/model-load phase on Kaggle; normal to have >30s without stdout lines.
                    pass
                except Exception as stream_err:
                    err_txt = f'{stream_err.__class__.__name__}: {str(stream_err)[:100]}'
                    if err_txt != last_stream_err:
                        last_stream_err = err_txt
                        emit(f'Kaggle 日志流读取波动（{err_txt}），继续轮询…')
                finally:
                    response.close()
        if cancel.wait(8):
            raise Stopped('已取消等待，云端任务保持原状。')
    diag_parts = []
    if failure_msg:
        diag_parts.append(f'平台消息：{failure_msg[:160]}')
    if last_verify_err:
        diag_parts.append(last_verify_err)
    elif last_stream_err:
        diag_parts.append(f'日志流异常：{last_stream_err}')
    if recent_log_lines:
        diag_parts.append(f'末条日志：{recent_log_lines[-1][:140]}')
    diag = ('（' + '；'.join(diag_parts) + '）') if diag_parts else ''
    raise Attention(f'Kaggle 仍未就绪，任务已保留{diag}。请检查 Active Events 与配额，再继续准备。')


def stop_kaggle(config, record, emit, cancel, *, kaggle_api_fn=None, kernel_state_fn=None, session_fn=None, root=ROOT):
    api_fn = kaggle_api_fn or kaggle_api
    state_fn = kernel_state_fn or kernel_state
    session_factory = session_fn or session
    connection = json.loads(Path(record['connection_file']).read_text(encoding='utf8'))
    metadata = Path(
        connection.get('kernel_metadata')
        or record.get('kernel_metadata')
        or (Path(config.get('workbench_root', root)) / 'private/language-options/kaggle-worker/kernel-metadata.json')
    )
    ref = json.loads(metadata.read_text(encoding='utf8'))['id']
    api = api_fn(config)
    if ref.split('/')[0] != api.get_config_value('username'):
        raise Attention('Kaggle任务不属于当前授权账号，未停止。')
    status = state_fn(api.kernels_status(ref))
    if status in {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED'}:
        return {'state': 'already_stopped', 'kernel_status': status}
    client = session_factory()
    headers = {'Authorization': 'Bearer ' + connection['api_key']}
    base = connection['base_url'].rstrip('/')
    response = client.get(base + '/workbench/lifecycle', headers=headers, timeout=12)
    if response.status_code == 404:
        raise Attention('该旧Kaggle任务尚无关闭接口；请在Active Events结束本工作台任务。下次恢复后将支持正常退出；未停止其他Notebook。')
    response.raise_for_status()
    if response.json().get('project') != 'ai-workbench':
        raise Attention('Kaggle关闭接口归属不符，未发送停止请求。')
    response = client.post(base + '/workbench/shutdown', headers=headers, json={}, timeout=12)
    response.raise_for_status()
    emit('已请求Kaggle脚本正常结束，等待平台确认释放GPU。')
    for _ in range(30):
        if cancel.wait(3):
            raise Stopped('已取消等待；Kaggle停止请求仍可能继续完成。')
        status = state_fn(api.kernels_status(ref))
        if status == 'COMPLETE':
            return {
                'state': 'stopped',
                'kernel_status': status,
                'cache': 'Temporary model cache will be downloaded again',
            }
        if status in {'ERROR', 'CANCELLED', 'CANCELED'}:
            raise Attention('Kaggle任务已结束，但不是正常完成；请在平台检查输出保存情况。')
    raise Attention('Kaggle停止请求已发出，平台仍未确认结束；未标记GPU已关闭。')
