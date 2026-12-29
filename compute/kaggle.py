"""Kaggle platform integration: auth, notebook lifecycle, preparation, and graceful shutdown."""
import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import secrets
import time

import requests

from gateway import Attention, Stopped, atomic_json, session
import model_catalog as catalog

ROOT = Path(__file__).resolve().parent.parent


def _parse_iso_expired(raw_ts) -> bool:
    text = str(raw_ts or '').strip()
    if not text:
        return False
    try:
        dt = datetime.fromisoformat(text.replace('Z', '+00:00'))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt <= datetime.now(timezone.utc)
    except ValueError:
        return False


def _inspect_kaggle_json_file(path: Path, *, kind_hint: str = ''):
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    refresh_tok = str(data.get('refresh_token') or '').strip()
    access_tok = str(data.get('access_token') or data.get('token') or '').strip()
    username = str(data.get('username') or '').strip()
    key = str(data.get('key') or '').strip()
    if refresh_tok or access_tok:
        expired = (not refresh_tok) and _parse_iso_expired(data.get('access_token_expiration'))
        source = kind_hint or ('credentials_json' if path.name == 'credentials.json' else 'oauth_json')
        return {
            'configured': True,
            'source': source,
            'via': 'kaggle_oauth',
            'username': username,
            'path': str(path),
            'has_refresh_token': bool(refresh_tok),
            'has_access_token': bool(access_tok),
            'expired': expired,
        }
    if username and key:
        return {
            'configured': True,
            'source': kind_hint or 'kaggle_json',
            'via': 'kaggle_json',
            'username': username,
            'path': str(path),
            'has_refresh_token': False,
            'has_access_token': False,
            'expired': False,
        }
    return None


def discover_kaggle_credentials(config=None, *, home_dir=None, root=ROOT) -> dict:
    """Discover Kaggle credentials across env vars, ~/.kaggle/credentials.json (kaggle>=2.2.5), kaggle.json, and AetherHub private files."""
    env_token = os.environ.get('KAGGLE_API_TOKEN', '').strip()
    env_user = os.environ.get('KAGGLE_USERNAME', '').strip()
    env_key = os.environ.get('KAGGLE_KEY', '').strip()
    if env_token:
        return {
            'configured': True,
            'source': 'env_token',
            'via': 'env',
            'username': env_user,
            'path': None,
            'has_refresh_token': False,
            'has_access_token': True,
            'expired': False,
        }
    if env_user and env_key:
        return {
            'configured': True,
            'source': 'env_legacy',
            'via': 'env',
            'username': env_user,
            'path': None,
            'has_refresh_token': False,
            'has_access_token': False,
            'expired': False,
        }

    cfg = config if isinstance(config, dict) else {}
    target_home = Path(home_dir) if home_dir is not None else Path.home()
    candidate_dirs: list[tuple[Path, str]] = []
    env_cfg_dir = os.environ.get('KAGGLE_CONFIG_DIR', '').strip()
    if env_cfg_dir:
        candidate_dirs.append((Path(env_cfg_dir), ''))
    candidate_dirs.append((target_home / '.kaggle', ''))

    data_root = Path(cfg.get('workbench_root') or root)
    if cfg.get('kaggle_root'):
        candidate_dirs.append((Path(cfg['kaggle_root']), 'private_credentials'))
    candidate_dirs.append((data_root / 'private' / 'kaggle', 'private_credentials'))

    seen_dirs: set[Path] = set()
    for folder, hint in candidate_dirs:
        try:
            resolved = folder.resolve()
        except OSError:
            resolved = folder
        if resolved in seen_dirs or not folder.is_dir():
            continue
        seen_dirs.add(resolved)
        # 1) kaggle>=2.2.5 OAuth credentials.json
        info = _inspect_kaggle_json_file(folder / 'credentials.json', kind_hint=hint or 'credentials_json')
        if info is not None:
            return info
        # 2) Legacy kaggle.json
        info = _inspect_kaggle_json_file(folder / 'kaggle.json', kind_hint=hint or 'kaggle_json')
        if info is not None:
            return info
        # 3) Plain access_token file
        tok_file = folder / 'access_token'
        if tok_file.is_file():
            try:
                if tok_file.read_text(encoding='utf8').strip():
                    return {
                        'configured': True,
                        'source': hint or 'access_token',
                        'via': 'kaggle_oauth',
                        'username': '',
                        'path': str(tok_file),
                        'has_refresh_token': False,
                        'has_access_token': True,
                        'expired': False,
                    }
            except OSError:
                pass
        # 4) oauth.json or *oauth*.json (excluding pending handshake state)
        for cand in sorted(folder.glob('*oauth*.json')):
            if cand.name == 'kaggle-oauth-pending.json':
                continue
            info = _inspect_kaggle_json_file(cand, kind_hint=hint or 'oauth_json')
            if info is not None:
                return info

    # 5) AetherHub private standalone credential files
    priv_dir = data_root / 'private'
    explicit_cred = cfg.get('kaggle_credentials')
    private_files = ([Path(explicit_cred)] if explicit_cred else []) + [
        priv_dir / 'kaggle-credentials.json',
        priv_dir / 'kaggle-auth.json',
    ]
    for p in private_files:
        info = _inspect_kaggle_json_file(p, kind_hint='private_credentials')
        if info is not None:
            return info

    return {
        'configured': False,
        'source': '',
        'via': '',
        'username': '',
        'path': None,
        'has_refresh_token': False,
        'has_access_token': False,
        'expired': False,
    }


def has_kaggle_credentials(config=None, *, home_dir=None, root=ROOT) -> bool:
    return bool(discover_kaggle_credentials(config, home_dir=home_dir, root=root).get('configured'))


def kaggle_auth_status(config=None, *, home_dir=None, root=ROOT) -> dict:
    info = discover_kaggle_credentials(config, home_dir=home_dir, root=root)
    configured = bool(info.get('configured'))
    expired = bool(info.get('expired'))
    return {
        **info,
        'authenticated': configured and not expired,
        'login': ('expired' if expired else 'ready') if configured else 'unconfigured',
    }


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


def _authenticate_from_discovered_file(api, cred: dict) -> bool:
    path_str = cred.get('path')
    if not path_str:
        return False
    cred_path = Path(path_str)
    if not cred_path.is_file():
        return False
    if not isinstance(getattr(api, 'config_values', None), dict):
        api.config_values = {}
    # Prefer KaggleCredentials.load() for kaggle>=2.2.5 credentials.json at custom/private paths.
    try:
        from kaggle.api import kaggle_api_extended as kae
        creds_cls = getattr(kae, 'KaggleCredentials', None)
        if creds_cls is not None and cred.get('via') == 'kaggle_oauth' and hasattr(api, 'build_kaggle_client'):
            with api.build_kaggle_client() as kaggle_client:
                creds = creds_cls.load(client=kaggle_client, file_path=str(cred_path))
                if creds is not None:
                    token = creds.get_access_token()
                    if token:
                        api.config_values[getattr(api, 'CONFIG_NAME_TOKEN', 'token')] = token
                        user = creds.get_username() or cred.get('username') or ''
                        if user:
                            api.config_values[getattr(api, 'CONFIG_NAME_USER', 'username')] = user
                        api._authenticated = True
                        return True
    except Exception:
        pass
    try:
        data = json.loads(cred_path.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    token = str(data.get('access_token') or data.get('token') or '').strip()
    user = str(data.get('username') or cred.get('username') or '').strip()
    key = str(data.get('key') or '').strip()
    if token and not cred.get('expired'):
        api.config_values[getattr(api, 'CONFIG_NAME_TOKEN', 'token')] = token
        if user:
            api.config_values[getattr(api, 'CONFIG_NAME_USER', 'username')] = user
        api._authenticated = True
        return True
    if user and key:
        api.config_values[getattr(api, 'CONFIG_NAME_USER', 'username')] = user
        api.config_values[getattr(api, 'CONFIG_NAME_KEY', 'key')] = key
        api._authenticated = True
        return True
    return False


def kaggle_api(config):
    ssl_ca = os.environ.get('SSL_CERT_FILE', '').strip()
    if ssl_ca and Path(ssl_ca).is_file() and not os.environ.get('REQUESTS_CA_BUNDLE'):
        os.environ['REQUESTS_CA_BUNDLE'] = ssl_ca
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        raise Attention('当前环境未安装 kaggle SDK，请执行 `pip install "aetherhub[kaggle]"` 或升级至最新版 `uvx aetherhub`。') from None
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        api = KaggleApi()
        authenticated = False
        try:
            api.authenticate()
            authenticated = True
        except (Exception, SystemExit):
            cred = discover_kaggle_credentials(config)
            if cred.get('configured') and _authenticate_from_discovered_file(api, cred):
                authenticated = True
        if not authenticated:
            raise Attention('Kaggle 尚未登录。请通过 Agent 引导登录（aetherhub_auth_flow）或执行 `aetherhub auth kaggle --start` 完成后重试。') from None
        if not api.get_config_value('username'):
            cred = discover_kaggle_credentials(config)
            if cred.get('username'):
                if not isinstance(getattr(api, 'config_values', None), dict):
                    api.config_values = {}
                api.config_values[getattr(api, 'CONFIG_NAME_USER', 'username')] = cred['username']
        return api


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


def _wrap_python_as_ipynb(source_code: str) -> str:
    """Wrap a Python launcher script as a valid nbformat v4 single-cell notebook JSON.

    Kaggle Python 3.13 + kagglesdk SaveKernel routes batch runs through jupyter nbconvert,
    which raises nbformat.reader.NotJSONError on plain .py script uploads.
    """
    lines = str(source_code or '').splitlines(keepends=True)
    if not lines:
        lines = ['pass\n']
    nb = {
        'cells': [
            {
                'cell_type': 'code',
                'execution_count': None,
                'id': 'aetherhub-worker',
                'metadata': {},
                'outputs': [],
                'source': lines,
            }
        ],
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3',
            },
            'language_info': {
                'name': 'python',
                'version': '3.11.0',
            },
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    return json.dumps(nb, ensure_ascii=False, indent=1)


def _parse_duration_sec(val) -> float | None:
    if val is None:
        return None
    if hasattr(val, 'total_seconds'):
        try:
            return max(0.0, float(val.total_seconds()))
        except Exception:
            return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return max(0.0, float(val))
    text = str(val).strip().lower()
    if not text:
        return None
    if text.endswith('s'):
        text = text[:-1].strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        return None


def _kaggle_gpu_time_reserved_sec(api) -> float | None:
    """Return currently reserved GPU quota seconds via kagglesdk, or None when unavailable."""
    if not hasattr(api, 'build_kaggle_client'):
        return None
    try:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetAcceleratorQuotaStatisticsRequest
    except (ImportError, AttributeError):
        return None
    try:
        with api.build_kaggle_client() as kaggle_client:
            kernels_ns = getattr(kaggle_client, 'kernels', None)
            kernels_client = getattr(kernels_ns, 'kernels_api_client', None)
            quota_fn = getattr(kernels_client, 'get_accelerator_quota_statistics', None)
            if not callable(quota_fn):
                return None
            resp = quota_fn(ApiGetAcceleratorQuotaStatisticsRequest())
            gpu_q = _extract_field(resp, ('gpu_quota', 'gpuQuota'))
            if gpu_q is None:
                return None
            raw_res = _extract_field(gpu_q, ('time_reserved', 'timeReserved'))
            if raw_res is None:
                return 0.0
            return _parse_duration_sec(raw_res)
    except Exception:
        return None


def _is_remote_script_kernel(api, ref: str) -> bool:
    """Return True if an existing remote Kaggle kernel has legacy kernel_type=='script'."""
    if not hasattr(api, 'build_kaggle_client') or not isinstance(ref, str) or '/' not in ref:
        return False
    try:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
    except (ImportError, AttributeError):
        return False
    owner, _, slug = ref.partition('/')
    try:
        with api.build_kaggle_client() as kaggle_client:
            kernels_ns = getattr(kaggle_client, 'kernels', None)
            kernels_client = getattr(kernels_ns, 'kernels_api_client', None)
            get_fn = getattr(kernels_client, 'get_kernel', None)
            if not callable(get_fn):
                return False
            req = ApiGetKernelRequest()
            req.user_name = owner
            req.kernel_slug = slug
            resp = get_fn(req)
            meta = _extract_field(resp, ('metadata',))
            ktype = str(_extract_field(meta, ('kernel_type', 'kernelType')) or '').strip().lower()
            return ktype == 'script'
    except Exception:
        return False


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
            code_file='service.ipynb',
            language='python',
            kernel_type='notebook',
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
    prev_meta = {}
    meta_path = folder / 'kernel-metadata.json'
    if meta_path.is_file():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            prev_meta = {}
    _, _, selected_model = catalog.details(selection, config=config)
    if selected_model.get('engine') == 'strata' and kaggle_service_source_fn is None:
        worker_py_source = kaggle_strata_service_source(value['api_key'], selection, config=config, root=root)
        extra_ds = config.get('kaggle_strata_datasets')
        if isinstance(extra_ds, list) and extra_ds:
            metadata['dataset_sources'] = [str(d) for d in extra_ds if isinstance(d, str) and d.strip()]
    elif catalog.is_new(selection) and kaggle_service_source_fn is None:
        worker_py_source = kaggle_llama_service_source(value['api_key'], selection, config=config, root=root)
    else:
        guard = (
            "import subprocess\n"
            "_cards=subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True).strip().splitlines()\n"
            "if len(_cards)<2 or sum(int(x) for x in _cards)<28000:raise RuntimeError('Expected two T4 GPUs; leaving the current client unchanged')\n"
        )
        worker_py_source = guard + service_source_fn(source, old['api_key'], value['api_key'], selection, config=config)
    # Package as nbformat v4 single-cell .ipynb (notebook) so Kaggle Python 3.13 nbconvert never fails with NotJSONError.
    (folder / 'service.ipynb').write_text(_wrap_python_as_ipynb(worker_py_source), encoding='utf8')
    metadata['code_file'] = 'service.ipynb'
    metadata['kernel_type'] = 'notebook'
    owner = api.get_config_value('username') or metadata.get('id', '').split('/')[0]
    if not owner:
        raise Attention('请先用自己的 Kaggle 账号登录并确认用户名。')
    metadata.update(id=owner + '/tingyulou-qwen-27b-workbench-nb', title='TingYuLou Qwen 27B Workbench NB', is_private=True)
    if catalog.is_new(selection):
        slug = 'wb-' + selection['model'] + '-' + str(selection['context']) + '-nb'
        metadata.update(id=owner + '/' + slug, title=slug)
    atomic_json(meta_path, metadata)
    ref = metadata['id']
    _check_cancel(cancel, '本地Kaggle任务配置已准备；已取消远端查询与提交。')
    status = initial_state_fn(api, ref)

    def _push_fresh_kernel():
        nonlocal ref
        _check_cancel(cancel, '本地Kaggle任务配置已准备；已取消远端提交。')
        emit('提交工作台专用的私有 Kaggle 双 T4 Notebook 任务，使用账号 GPU 配额。')
        response = api.kernels_push(str(folder), timeout='8400', acc='NvidiaTeslaT4')
        ref = pushed_ref_fn(response, ref, api, cancel)
        meta_changed = False
        if metadata['id'] != ref:
            metadata['id'] = ref
            meta_changed = True
        metadata['pushed_at'] = round(time.time(), 2)
        value['pushed_at'] = metadata['pushed_at']
        meta_changed = True
        pushed_kid = _positive_int(_extract_field(response, ('kernel_id', 'kernelId')))
        pushed_sid = _positive_int(_extract_field(response, ('kernel_session_id', 'kernelSessionId', 'session_id', 'sessionId')))
        pushed_ver = _positive_int(_extract_field(response, ('version_number', 'versionNumber')))
        if pushed_kid is not None:
            metadata['kernel_id'] = pushed_kid
            value['kernel_id'] = pushed_kid
        if pushed_sid is not None:
            metadata['kernel_session_id'] = pushed_sid
            value['kernel_session_id'] = pushed_sid
        if pushed_ver is not None:
            metadata['version_number'] = pushed_ver
            value['version_number'] = pushed_ver
        if meta_changed:
            atomic_json(meta_path, metadata)
            atomic_json(target, value)

    def _flush_zombie_queue_and_repush(reason_label: str):
        emit(f'检测到 Kaggle 远端任务疑似僵死排队（{reason_label}），正在自动刷新草稿并重新提交…')
        flushed = False
        try:
            cancel_res = cancel_kaggle_kernel_session(
                api,
                ref,
                kernel_id=_positive_int(prev_meta.get('kernel_id') or value.get('kernel_id')),
                emit=None,
            )
            flushed = bool(cancel_res.get('cancelled'))
        except Exception:
            flushed = False
        if not flushed:
            try:
                api.kernels_push(str(folder), no_run=True)
            except Exception:
                pass
        _push_fresh_kernel()

    unstuck_done = False
    if status not in {'QUEUED', 'RUNNING'}:
        _push_fresh_kernel()
    elif status == 'QUEUED':
        prev_pushed_at = prev_meta.get('pushed_at') or value.get('pushed_at')
        queue_age_sec = (
            max(0.0, time.time() - float(prev_pushed_at))
            if isinstance(prev_pushed_at, (int, float)) and prev_pushed_at > 0
            else None
        )
        reserved_sec = _kaggle_gpu_time_reserved_sec(api)
        if _is_remote_script_kernel(api, ref):
            unstuck_done = True
            _flush_zombie_queue_and_repush('旧版 script 格式不兼容 nbconvert')
        elif reserved_sec is not None and reserved_sec <= 0.0 and (queue_age_sec is None or queue_age_sec >= 180.0):
            unstuck_done = True
            _flush_zombie_queue_and_repush('gpuQuota.timeReserved=0s，未实际分配队列')
        else:
            emit('复用工作台任务，当前状态：' + status + '。')
    else:
        emit('复用工作台任务，当前状态：' + status + '。')
    stall_timeout = 1800.0
    now_start = time.monotonic()
    deadline = now_start + stall_timeout
    hard_deadline = now_start + 10800.0
    running_since = None
    queued_since = now_start if status == 'QUEUED' else None
    last_heartbeat = 0.0
    previous = None
    seen_log_markers = set()
    recent_log_lines = []
    last_stream_err = ''
    last_verify_err = ''
    consecutive_status_errs = 0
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
        try:
            raw_status = api.kernels_status(ref)
            consecutive_status_errs = 0
        except (requests.RequestException, ConnectionError, OSError) as status_err:
            consecutive_status_errs += 1
            if consecutive_status_errs == 1:
                emit(f'Kaggle 状态查询连接短暂波动（{status_err.__class__.__name__}），自动重试…')
            if consecutive_status_errs >= 10:
                raise Attention(f'Kaggle 状态查询连续失败（{status_err.__class__.__name__}），云端任务已保留，请检查网络后重试。') from None
            if cancel.wait(5):
                raise Stopped('已取消等待，云端任务保持原状。')
            continue
        status = state_fn(raw_status)
        failure_msg = ''
        if isinstance(raw_status, dict):
            failure_msg = str(raw_status.get('failureMessage') or raw_status.get('failure_message') or '').strip()
        elif hasattr(raw_status, 'failure_message'):
            failure_msg = str(getattr(raw_status, 'failure_message') or '').strip()
        if status != previous:
            emit('Kaggle：' + status + '；排队不等于模型就绪。')
            previous = status
            deadline = min(hard_deadline, time.monotonic() + stall_timeout)
            if status == 'RUNNING':
                running_since = time.monotonic()
                queued_since = None
                last_heartbeat = running_since
            elif status == 'QUEUED':
                queued_since = queued_since or time.monotonic()
        elif (
            status == 'QUEUED'
            and not unstuck_done
            and queued_since is not None
            and (time.monotonic() - queued_since) >= 300.0
        ):
            reserved_now = _kaggle_gpu_time_reserved_sec(api)
            if reserved_now is not None and reserved_now <= 0.0:
                unstuck_done = True
                queued_since = time.monotonic()
                _flush_zombie_queue_and_repush('排队超过 5 分钟且 timeReserved=0s')
                previous = None
                if cancel.wait(4):
                    raise Stopped('已取消等待，云端任务保持原状。')
                continue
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
                                deadline = min(hard_deadline, time.monotonic() + stall_timeout)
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


def _positive_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and value.strip().isdigit():
        num = int(value.strip())
        return num if num > 0 else None
    return None


def _extract_field(obj, names):
    if obj is None:
        return None
    for name in names:
        val = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if val is not None and val != '' and val != 0:
            return val
    return None


_SESSION_ID_FIELDS = (
    'kernel_session_id',
    'kernelSessionId',
    'current_kernel_session_id',
    'currentKernelSessionId',
    'session_id',
    'sessionId',
)


def _quick_save_cancel_kaggle_kernel(kernels_client, ref, *, kernel_id=None, emit=None) -> dict:
    """Eject a QUEUED/RUNNING Kaggle GPU notebook cleanly via QUICK_SAVE with enable_gpu=False, preserving source."""
    if not isinstance(ref, str) or '/' not in ref:
        return {'attempted': False, 'cancelled': False, 'reason': 'invalid_ref', 'method': 'quick_save_draft'}
    get_kernel_fn = getattr(kernels_client, 'get_kernel', None)
    save_kernel_fn = getattr(kernels_client, 'save_kernel', None)
    if not callable(get_kernel_fn) or not callable(save_kernel_fn):
        return {'attempted': False, 'cancelled': False, 'reason': 'sdk_unsupported', 'method': 'quick_save_draft'}
    try:
        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest, ApiSaveKernelRequest
        from kagglesdk.kernels.types.kernels_enums import KernelExecutionType
    except (ImportError, AttributeError):
        return {'attempted': False, 'cancelled': False, 'reason': 'sdk_unsupported', 'method': 'quick_save_draft'}

    owner, _, slug = ref.partition('/')
    try:
        get_req = ApiGetKernelRequest()
        get_req.user_name = owner
        get_req.kernel_slug = slug
        k_resp = get_kernel_fn(get_req)
    except Exception as exc:
        return {
            'attempted': True,
            'cancelled': False,
            'reason': 'get_kernel_failed',
            'method': 'quick_save_draft',
            'error': str(exc)[:200],
        }

    k_meta = _extract_field(k_resp, ('metadata',))
    k_blob = _extract_field(k_resp, ('blob',))
    source_text = _extract_field(k_blob, ('source', 'text'))
    if not isinstance(source_text, str) or not source_text:
        return {
            'attempted': True,
            'cancelled': False,
            'reason': 'missing_kernel_source',
            'method': 'quick_save_draft',
            'error': '未能读取远端 Notebook 源码，为避免覆盖代码已放弃 QUICK_SAVE。',
        }

    save_req = ApiSaveKernelRequest()
    resolved_kid = _positive_int(_extract_field(k_meta, ('id', 'kernel_id', 'kernelId'))) or _positive_int(kernel_id)
    if resolved_kid is not None:
        save_req.id = resolved_kid
    save_req.slug = str(_extract_field(k_meta, ('ref', 'slug')) or ref)
    title = _extract_field(k_meta, ('title',))
    if isinstance(title, str) and title.strip():
        save_req.new_title = title.strip()
    save_req.text = source_text
    lang = _extract_field(k_blob, ('language',)) or _extract_field(k_meta, ('language',)) or 'python'
    if isinstance(lang, str) and lang.strip():
        save_req.language = lang.strip().lower()
    ktype = _extract_field(k_blob, ('kernel_type', 'kernelType')) or _extract_field(k_meta, ('kernel_type', 'kernelType')) or 'script'
    if isinstance(ktype, str) and ktype.strip():
        save_req.kernel_type = ktype.strip().lower()

    is_priv = _extract_field(k_meta, ('is_private', 'isPrivate'))
    save_req.is_private = True if is_priv is None else bool(is_priv)
    enable_net = _extract_field(k_meta, ('enable_internet', 'enableInternet'))
    if isinstance(enable_net, bool):
        save_req.enable_internet = enable_net
    for attr in (
        'dataset_data_sources',
        'competition_data_sources',
        'kernel_data_sources',
        'model_data_sources',
        'category_ids',
    ):
        vals = _extract_field(k_meta, (attr,))
        if isinstance(vals, list) and all(isinstance(v, str) for v in vals):
            setattr(save_req, attr, list(vals))
    docker_img = _extract_field(k_meta, ('docker_image', 'dockerImage'))
    if isinstance(docker_img, str) and docker_img.strip():
        save_req.docker_image = docker_img.strip()

    # Force CPU quick-save draft so Kaggle immediately drops any QUEUED/RUNNING GPU allocation without losing code.
    save_req.enable_gpu = False
    save_req.enable_tpu = False
    save_req.kernel_execution_type = KernelExecutionType.QUICK_SAVE

    try:
        save_resp = save_kernel_fn(save_req)
    except Exception as exc:
        return {
            'attempted': True,
            'cancelled': False,
            'reason': 'quick_save_exception',
            'method': 'quick_save_draft',
            'error': str(exc)[:200],
        }

    err_msg = str(_extract_field(save_resp, ('error', 'error_message', 'errorMessage')) or '').strip()
    if err_msg:
        return {
            'attempted': True,
            'cancelled': False,
            'reason': 'quick_save_error',
            'method': 'quick_save_draft',
            'error': err_msg[:200],
        }
    if callable(emit):
        emit('已通过 Kaggle QUICK_SAVE（关闭 GPU、保留原源码）保存新草稿版本，将远端任务安全移出 GPU 队列。')
    return {
        'attempted': True,
        'cancelled': True,
        'reason': 'ok',
        'method': 'quick_save_draft',
        'session_id': None,
        'kernel_id': resolved_kid,
        'version_number': _positive_int(_extract_field(save_resp, ('version_number', 'versionNumber'))),
    }


def cancel_kaggle_kernel_session(
    api,
    ref,
    *,
    session_id=None,
    kernel_id=None,
    raw_status=None,
    emit=None,
) -> dict:
    """Cancel a running/queued Kaggle kernel session safely.

    Never confuses Notebook ``kernel_id`` (``ApiKernelMetadata.id``) with a run's ``kernel_session_id``
    (which causes HTTP 403 Forbidden by hitting unrelated sessions). Uses native ``cancel_kernel_session``
    only when an explicit session ID is present, and falls back to ``KernelExecutionType.QUICK_SAVE``
    (preserving ``blob.source`` with ``enable_gpu=False``) to cleanly eject QUEUED/RUNNING GPU runs.
    """
    if not hasattr(api, 'build_kaggle_client'):
        return {'attempted': False, 'cancelled': False, 'reason': 'sdk_unsupported', 'session_id': None}

    known_kernel_id = _positive_int(kernel_id)
    target_session_id = (
        _positive_int(session_id)
        or _positive_int(_extract_field(raw_status, _SESSION_ID_FIELDS))
    )

    try:
        with api.build_kaggle_client() as kaggle_client:
            kernels_ns = getattr(kaggle_client, 'kernels', None)
            kernels_client = getattr(kernels_ns, 'kernels_api_client', None)
            cancel_fn = getattr(kernels_client, 'cancel_kernel_session', None)
            save_fn = getattr(kernels_client, 'save_kernel', None)
            if not callable(cancel_fn) and not callable(save_fn):
                return {'attempted': False, 'cancelled': False, 'reason': 'sdk_unsupported', 'session_id': target_session_id}

            if target_session_id is None and isinstance(ref, str) and '/' in ref:
                owner, _, slug = ref.partition('/')
                get_kernel_fn = getattr(kernels_client, 'get_kernel', None)
                if callable(get_kernel_fn):
                    try:
                        from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
                        get_req = ApiGetKernelRequest()
                        get_req.user_name = owner
                        get_req.kernel_slug = slug
                        k_resp = get_kernel_fn(get_req)
                        k_meta = _extract_field(k_resp, ('metadata',))
                        meta_kid = _positive_int(_extract_field(k_meta, ('id', 'kernel_id', 'kernelId')))
                        if meta_kid is not None and known_kernel_id is None:
                            known_kernel_id = meta_kid
                        # Strictly read session-ID fields ONLY — NEVER k_meta.id (that is kernel_id!).
                        target_session_id = _positive_int(_extract_field(k_meta, _SESSION_ID_FIELDS))
                    except Exception:
                        pass

            if target_session_id is None and hasattr(api, 'kernels_list'):
                try:
                    items = api.kernels_list(mine=True, page=1, page_size=100) or []
                    for item in items:
                        item_ref = str(_extract_field(item, ('ref',)) or '')
                        if item_ref.lower() == str(ref or '').lower():
                            # Strictly read session-ID fields ONLY — NEVER item.id (that is kernel_id!).
                            target_session_id = _positive_int(_extract_field(item, _SESSION_ID_FIELDS))
                            if target_session_id is not None:
                                break
                except Exception:
                    pass

            # Defense in depth: if a caller accidentally passed kernel_id without an explicit session_id, do not send it.
            if session_id is None and target_session_id is not None and known_kernel_id is not None and target_session_id == known_kernel_id:
                target_session_id = None

            cancel_err = None
            if target_session_id is not None and callable(cancel_fn):
                try:
                    from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest
                    req = ApiCancelKernelSessionRequest()
                    req.kernel_session_id = target_session_id
                    resp = cancel_fn(req)
                    err_msg = str(_extract_field(resp, ('error_message', 'errorMessage', 'error')) or '').strip()
                    if not err_msg:
                        return {
                            'attempted': True,
                            'cancelled': True,
                            'method': 'cancel_kernel_session',
                            'reason': 'ok',
                            'session_id': target_session_id,
                        }
                    cancel_err = err_msg[:200]
                except (ImportError, AttributeError):
                    cancel_err = None
                except Exception as exc:
                    cancel_err = str(exc)[:200]

            # Fallback: Kaggle's public API does not expose kernel_session_id on ApiKernelMetadata/ApiSaveKernelResponse,
            # or the cached session_id may be rejected (e.g. 403). Save a CPU QUICK_SAVE draft preserving blob.source.
            qs_res = _quick_save_cancel_kaggle_kernel(
                kernels_client,
                ref,
                kernel_id=known_kernel_id,
                emit=emit,
            )
            if qs_res.get('cancelled'):
                if cancel_err:
                    qs_res['fallback_from'] = cancel_err
                return qs_res

            if cancel_err:
                return {
                    'attempted': True,
                    'cancelled': False,
                    'reason': 'api_error',
                    'session_id': target_session_id,
                    'error': cancel_err,
                    'quick_save_reason': qs_res.get('reason'),
                }
            if not callable(cancel_fn):
                return {'attempted': False, 'cancelled': False, 'reason': 'sdk_unsupported', 'session_id': None}
            return {
                'attempted': bool(qs_res.get('attempted')),
                'cancelled': False,
                'reason': qs_res.get('reason') if qs_res.get('attempted') else 'missing_session_id',
                'session_id': None,
                'error': qs_res.get('error', ''),
            }
    except (ImportError, AttributeError):
        return {'attempted': False, 'cancelled': False, 'reason': 'sdk_unsupported', 'session_id': target_session_id}
    except Exception as exc:
        return {
            'attempted': True,
            'cancelled': False,
            'reason': 'exception',
            'session_id': target_session_id,
            'error': str(exc)[:200],
        }


def stop_kaggle(
    config,
    record,
    emit,
    cancel,
    *,
    kaggle_api_fn=None,
    kernel_state_fn=None,
    session_fn=None,
    cancel_session_fn=None,
    root=ROOT,
):
    api_fn = kaggle_api_fn or kaggle_api
    state_fn = kernel_state_fn or kernel_state
    session_factory = session_fn or session
    cancel_fn = cancel_session_fn or cancel_kaggle_kernel_session

    connection = {}
    conn_file = record.get('connection_file')
    if conn_file and Path(conn_file).is_file():
        connection = json.loads(Path(conn_file).read_text(encoding='utf8'))
    metadata = Path(
        connection.get('kernel_metadata')
        or record.get('kernel_metadata')
        or (Path(config.get('workbench_root', root)) / 'private/language-options/kaggle-worker/kernel-metadata.json')
    )
    meta_data = json.loads(metadata.read_text(encoding='utf8')) if metadata.is_file() else {}
    ref = str(connection.get('kernel_ref') or meta_data.get('id') or '').strip()
    if not ref or '/' not in ref:
        raise Attention('缺少 Kaggle 任务标识（kernel_ref），无法确认停止目标。')
    api = api_fn(config)
    owner = str(api.get_config_value('username') or '').strip()
    if not owner or ref.split('/')[0].lower() != owner.lower():
        raise Attention('Kaggle任务不属于当前授权账号，未停止。')
    raw_status = api.kernels_status(ref)
    status = state_fn(raw_status)
    if status in {'COMPLETE', 'ERROR', 'CANCELLED', 'CANCELED'}:
        return {'state': 'already_stopped', 'kernel_status': status}

    saved_session_id = (
        _positive_int(connection.get('kernel_session_id'))
        or _positive_int(record.get('kernel_session_id'))
        or _positive_int(meta_data.get('kernel_session_id'))
    )
    saved_kernel_id = (
        _positive_int(connection.get('kernel_id'))
        or _positive_int(record.get('kernel_id'))
        or _positive_int(meta_data.get('kernel_id'))
        or _positive_int(meta_data.get('id_no'))
    )

    graceful_requested = False
    graceful_error = ''
    base = str(connection.get('base_url') or '').rstrip('/')
    api_key = str(connection.get('api_key') or '').strip()
    if base and api_key:
        client = session_factory()
        try:
            headers = {'Authorization': 'Bearer ' + api_key}
            response = client.get(base + '/workbench/lifecycle', headers=headers, timeout=12)
            if response.status_code == 404:
                graceful_error = '该旧Kaggle任务尚无HTTP关闭接口'
            else:
                response.raise_for_status()
                if response.json().get('project') != 'ai-workbench':
                    raise Attention('Kaggle关闭接口归属不符，未发送停止请求。')
                shutdown_resp = client.post(base + '/workbench/shutdown', headers=headers, json={}, timeout=12)
                shutdown_resp.raise_for_status()
                graceful_requested = True
                emit('已请求Kaggle脚本正常结束，等待平台确认释放GPU。')
        except Attention:
            raise
        except Exception as exc:
            graceful_error = f'HTTP关闭通道不可达（{exc.__class__.__name__}）'
        finally:
            if hasattr(client, 'close'):
                try:
                    client.close()
                except Exception:
                    pass

    def _try_native_cancel():
        res = cancel_fn(
            api,
            ref,
            session_id=saved_session_id,
            kernel_id=saved_kernel_id,
            raw_status=raw_status,
            emit=emit,
        )
        if res.get('cancelled'):
            if res.get('method') != 'quick_save_draft':
                emit('已调用 Kaggle 官方接口 cancel_kernel_session 取消远端会话，等待平台确认释放 GPU。')
        return res

    native_cancel_res = None
    if graceful_requested:
        for attempt in range(30):
            if cancel.wait(3):
                raise Stopped('已取消等待；Kaggle停止请求仍可能继续完成。')
            raw_status = api.kernels_status(ref)
            status = state_fn(raw_status)
            if status in {'COMPLETE', 'CANCELLED', 'CANCELED'}:
                out = {
                    'state': 'stopped',
                    'kernel_status': status,
                    'cache': 'Temporary model cache will be downloaded again',
                }
                if native_cancel_res and native_cancel_res.get('cancelled'):
                    out['method'] = native_cancel_res.get('method') or 'cancel_kernel_session'
                    out['session_id'] = native_cancel_res.get('session_id')
                return out
            if status == 'ERROR':
                if native_cancel_res and native_cancel_res.get('cancelled'):
                    return {
                        'state': 'stopped',
                        'kernel_status': status,
                        'method': native_cancel_res.get('method') or 'cancel_kernel_session',
                        'session_id': native_cancel_res.get('session_id'),
                    }
                raise Attention('Kaggle任务已结束，但不是正常完成；请在平台检查输出保存情况。')
            if attempt == 9 and native_cancel_res is None:
                emit('Kaggle 优雅停机超时未退出，正在自动升级取消远端会话…')
                native_cancel_res = _try_native_cancel()
        raise Attention('Kaggle停止请求已发出，平台仍未确认结束；未标记GPU已关闭。')

    # Tunnel absent/dead/404 or queued: directly call kagglesdk native cancel (or QUICK_SAVE fallback).
    native_cancel_res = _try_native_cancel()
    if native_cancel_res.get('cancelled'):
        cancel_method = native_cancel_res.get('method') or 'cancel_kernel_session'
        done_states = {'COMPLETE', 'CANCELLED', 'CANCELED', 'ERROR', 'NEW'} if cancel_method == 'quick_save_draft' else {'COMPLETE', 'CANCELLED', 'CANCELED', 'ERROR'}
        for _ in range(30):
            if cancel.wait(3):
                raise Stopped('已取消等待；Kaggle取消请求仍可能继续完成。')
            raw_status = api.kernels_status(ref)
            status = state_fn(raw_status)
            if status in done_states:
                return {
                    'state': 'stopped',
                    'kernel_status': status,
                    'method': cancel_method,
                    'session_id': native_cancel_res.get('session_id'),
                    'cache': 'Temporary model cache will be downloaded again',
                }
        raise Attention(f'已通过 Kaggle {cancel_method} 取消会话，平台仍未确认结束；请在 Active Events 核对。')

    reason = native_cancel_res.get('reason')
    if reason == 'sdk_unsupported':
        detail = '当前 kagglesdk 版本不支持 cancel_kernel_session，请升级 kaggle/kagglesdk 或在 Active Events 手动停止'
    elif reason == 'missing_session_id':
        detail = '未能解析该任务的 kernel_session_id，请在 Active Events 手动停止'
    else:
        detail = f"cancel_kernel_session 未能完成（{native_cancel_res.get('error') or reason}），请在 Active Events 核对"
    prefix = (graceful_error + '；') if graceful_error else ''
    raise Attention(f'{prefix}{detail}；未停止其他 Notebook。')
