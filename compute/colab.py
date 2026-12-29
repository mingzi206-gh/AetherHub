"""Colab platform shutdown orchestration and paid-runtime tunnel keep-alive."""
import json
from pathlib import Path
import re
import secrets
import subprocess
import sys
import threading
import time

from gateway import Attention, atomic_json

ROOT = Path(__file__).resolve().parent.parent
_KEEPALIVE_LOCK = threading.Lock()
_LAST_KEEPALIVE_TS: dict[str, float] = {}
_LAST_KERNEL_PING_TS: dict[str, float] = {}
_LAST_TUNNEL_HEAL_TS: dict[str, float] = {}
_OAUTH_LOCK = threading.Lock()
_OAUTH_FLOWS: dict[str, dict] = {}
_FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

DEFAULT_COLAB_SETTINGS = {
    'gpu_order': ['G4', 'A100', 'H100', 'L4'],
    'keepalive_enabled': True,
    'idle_release_sec': 3600,
    'min_ccu_floor': 2.0,
    'release_on_stop': True,
    'drive_cache': True,
    'disabled_accounts': [],
}
KNOWN_COLAB_GPUS = ('G4', 'A100', 'H100', 'L4', 'T4')
_GPU_NAME_RE = re.compile(r'^[A-Z][A-Z0-9_]{0,15}$')
_ACCOUNT_FILE_RE = re.compile(r'^token\.[a-zA-Z0-9._-]{1,40}\.json$')
_LABEL_SLUG_RE = re.compile(r'^[a-zA-Z0-9._-]{1,40}$')


def _replica_venv_python(config, root=ROOT):
    import importlib.util

    replica_root = Path((config or {}).get('colab_replica_root', str(Path(root).parent / 'colab-replica'))).resolve()
    venv_py = replica_root / '.venv/Scripts/python.exe'
    if not venv_py.is_file():
        venv_py = replica_root / '.venv/bin/python'
    if venv_py.is_file():
        return str(venv_py), replica_root
    if importlib.util.find_spec('colab_cli') is not None:
        return sys.executable, Path((config or {}).get('workbench_root', root)) / 'private/colab'
    return None, replica_root


def colab_settings(config) -> dict:
    """Return normalized Colab scheduling, keep-alive, account toggle, and CCU safety-valve settings."""
    raw = (config or {}).get('colab_settings')
    raw = raw if isinstance(raw, dict) else {}
    order = raw.get('gpu_order')
    if isinstance(order, list):
        clean_order = []
        for x in order:
            name = str(x or '').strip().upper()
            if _GPU_NAME_RE.match(name) and name not in clean_order:
                clean_order.append(name)
            if len(clean_order) >= 12:
                break
        if not clean_order:
            clean_order = list(DEFAULT_COLAB_SETTINGS['gpu_order'])
    else:
        clean_order = list(DEFAULT_COLAB_SETTINGS['gpu_order'])
    try:
        idle_sec = max(0, min(int(raw.get('idle_release_sec', DEFAULT_COLAB_SETTINGS['idle_release_sec'])), 86400))
    except (TypeError, ValueError):
        idle_sec = DEFAULT_COLAB_SETTINGS['idle_release_sec']
    try:
        ccu_floor = max(0.0, min(float(raw.get('min_ccu_floor', DEFAULT_COLAB_SETTINGS['min_ccu_floor'])), 500.0))
    except (TypeError, ValueError):
        ccu_floor = DEFAULT_COLAB_SETTINGS['min_ccu_floor']
    raw_disabled = raw.get('disabled_accounts')
    disabled_accounts = []
    if isinstance(raw_disabled, list):
        for item in raw_disabled:
            fname = str(item or '').strip()
            if _ACCOUNT_FILE_RE.match(fname) and fname not in disabled_accounts:
                disabled_accounts.append(fname)
    return {
        'gpu_order': clean_order,
        'keepalive_enabled': bool(raw.get('keepalive_enabled', DEFAULT_COLAB_SETTINGS['keepalive_enabled'])),
        'idle_release_sec': idle_sec,
        'min_ccu_floor': round(ccu_floor, 2),
        'release_on_stop': bool(raw.get('release_on_stop', DEFAULT_COLAB_SETTINGS['release_on_stop'])),
        'drive_cache': bool(raw.get('drive_cache', DEFAULT_COLAB_SETTINGS['drive_cache'])),
        'disabled_accounts': disabled_accounts,
    }


def normalize_colab_account(raw_label: str) -> tuple[str, str]:
    """Convert user-supplied account label or token filename into (token.<slug>.json, slug)."""
    text = str(raw_label or '').strip()
    if not text:
        raise Attention('请输入账号代号（如 account4 或 free1）。')
    if _ACCOUNT_FILE_RE.match(text):
        slug = text[len('token.'):-len('.json')]
        return text, slug
    if text.startswith('token.'):
        text = text[len('token.'):]
    if text.endswith('.json'):
        text = text[:-len('.json')]
    if not _LABEL_SLUG_RE.match(text) or text in {'.', '..'} or '..' in text:
        raise Attention('账号代号仅支持 1-40 位字母、数字、点、下划线或连字符（如 account4、free-t4）。')
    return f'token.{text}.json', text


_OAUTH_START_SNIPPET = r"""
import json, sys
from importlib import resources
from colab_cli.auth import InstalledAppFlow, PUBLIC_SCOPES, REMOTE_REDIRECT_URI

req = {}
try:
    raw = sys.stdin.read().strip()
    if raw:
        req = json.loads(raw)
except Exception:
    req = {}

cfg_res = resources.files('colab_cli').joinpath('oauth_config.json')
if not cfg_res.is_file():
    raise RuntimeError('colab_cli 内置 OAuth 配置缺失')
client_config = json.loads(cfg_res.read_text(encoding='utf8'))
scopes = list(dict.fromkeys([*PUBLIC_SCOPES, 'https://www.googleapis.com/auth/drive.file']))
flow = InstalledAppFlow.from_client_config(client_config, scopes=scopes)
custom_redirect = str(req.get('redirect_uri') or '').strip()
custom_state = str(req.get('state') or '').strip()
if custom_redirect:
    flow.redirect_uri = custom_redirect
    kwargs = {'access_type': 'offline', 'prompt': 'consent'}
    if custom_state:
        kwargs['state'] = custom_state
    auth_url, state = flow.authorization_url(**kwargs)
else:
    flow.redirect_uri = REMOTE_REDIRECT_URI
    kwargs = {'access_type': 'offline', 'prompt': 'consent', 'token_usage': 'remote'}
    if custom_state:
        kwargs['state'] = custom_state
    auth_url, state = flow.authorization_url(**kwargs)
print(json.dumps({
    'auth_url': auth_url,
    'state': state or custom_state,
    'redirect_uri': flow.redirect_uri,
    'code_verifier': getattr(flow, 'code_verifier', '') or '',
}))
"""

_OAUTH_COMPLETE_SNIPPET = r"""
import json, os, sys
from importlib import resources
from pathlib import Path

payload = json.load(sys.stdin)
replica_root = payload['replica_root']
wb_root = payload['wb_root']
token_name = payload['account']
auth_code = payload['code']
code_verifier = payload.get('code_verifier') or ''
custom_redirect = str(payload.get('redirect_uri') or '').strip()

sys.path.insert(0, wb_root)
from compute.colab_runtime import resolve_colab_helpers
settings, _, _, _ = resolve_colab_helpers(replica_root)

from colab_cli.auth import InstalledAppFlow, PUBLIC_SCOPES, REMOTE_REDIRECT_URI
cfg_res = resources.files('colab_cli').joinpath('oauth_config.json')
client_config = json.loads(cfg_res.read_text(encoding='utf8'))
scopes = list(dict.fromkeys([*PUBLIC_SCOPES, 'https://www.googleapis.com/auth/drive.file']))
flow = InstalledAppFlow.from_client_config(client_config, scopes=scopes)
flow.redirect_uri = custom_redirect or REMOTE_REDIRECT_URI
if code_verifier:
    flow.code_verifier = code_verifier
proxies = dict(getattr(settings, 'PROXIES', None) or {})
flow.oauth2session.proxies = proxies
flow.oauth2session.trust_env = not bool(proxies)
os.environ['OAUTHLIB_RELAX_TOKEN_SCOPE'] = '1'
flow.fetch_token(code=auth_code)
creds = flow.credentials
if not getattr(creds, 'refresh_token', None):
    raise RuntimeError('Google 未返回 refresh_token，请确认在授权页点击了允许。')
cfg_dir = Path(settings.CONFIG_DIR)
cfg_dir.mkdir(parents=True, exist_ok=True)
target = cfg_dir / token_name
tmp = target.with_suffix(target.suffix + '.tmp')
tmp.write_text(creds.to_json(), encoding='utf8')
try:
    tmp.chmod(0o600)
except OSError:
    pass
tmp.replace(target)
print(json.dumps({'ok': True, 'account': token_name}))
"""

_DELETE_ACCOUNT_SNIPPET = r"""
import json, sys
from pathlib import Path
replica_root, wb_root, token_name = sys.argv[1:4]
sys.path.insert(0, wb_root)
from compute.colab_runtime import resolve_colab_helpers
settings, _, _, _ = resolve_colab_helpers(replica_root)
target = Path(settings.CONFIG_DIR) / token_name
existed = target.is_file()
if existed:
    target.unlink()
print(json.dumps({'ok': True, 'deleted': existed, 'account': token_name}))
"""


def _prune_oauth_flows(now=None):
    ts = time.monotonic() if now is None else now
    expired = [fid for fid, item in _OAUTH_FLOWS.items() if ts - item.get('created_at', 0) > 600]
    for fid in expired:
        _OAUTH_FLOWS.pop(fid, None)


def start_colab_oauth(
    config,
    raw_label: str,
    *,
    root=ROOT,
    redirect_uri: str = '',
    state: str = '',
) -> dict:
    """Create a browser OAuth authorization link for adding or re-authorizing a Google Colab account."""
    account_file, label = normalize_colab_account(raw_label)
    venv_py, _ = _replica_venv_python(config, root=root)
    if not venv_py:
        raise Attention('未检测到 Google Colab 运行环境（需要 Python 3.12+ 并安装 google-colab-cli，可执行 `pip install "aetherhub[colab]"` 或用 Python 3.12+ 运行 `uvx aetherhub`）。')
    start_req = {'redirect_uri': str(redirect_uri or '').strip(), 'state': str(state or '').strip()}
    try:
        proc = subprocess.run(
            [venv_py, '-B', '-X', 'utf8', '-c', _OAUTH_START_SNIPPET],
            input=json.dumps(start_req),
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=20,
            creationflags=_FLAGS,
        )
    except subprocess.TimeoutExpired:
        raise Attention('生成 Google 授权链接超时，请稍后重试。')
    if proc.returncode != 0 or not (proc.stdout or '').strip():
        err = (proc.stderr or proc.stdout or '').strip().splitlines()[-1:] or ['未知错误']
        raise Attention(f'生成 Google 授权链接失败：{err[0][:180]}')
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    auth_url = str(data.get('auth_url') or '')
    if not auth_url.startswith('https://accounts.google.com/'):
        raise Attention('未能生成有效的 Google 授权链接。')
    flow_id = secrets.token_urlsafe(16)
    with _OAUTH_LOCK:
        _prune_oauth_flows()
        _OAUTH_FLOWS[flow_id] = {
            'account': account_file,
            'label': label,
            'code_verifier': str(data.get('code_verifier') or ''),
            'redirect_uri': str(data.get('redirect_uri') or ''),
            'state': str(data.get('state') or state or ''),
            'created_at': time.monotonic(),
        }
    return {
        'flow_id': flow_id,
        'account': account_file,
        'label': label,
        'auth_url': auth_url,
        'state': str(data.get('state') or state or ''),
        'redirect_uri': str(data.get('redirect_uri') or ''),
    }


def complete_colab_oauth(config, flow_id: str, auth_code: str, *, root=ROOT) -> dict:
    """Exchange Google authorization code for refreshable Colab credentials and save atomically."""
    clean_code = str(auth_code or '').strip()
    if not clean_code or len(clean_code) < 10:
        raise Attention('请粘贴 Google 页面显示的完整授权码。')
    with _OAUTH_LOCK:
        _prune_oauth_flows()
        entry = _OAUTH_FLOWS.get(str(flow_id or '').strip())
    if not entry:
        raise Attention('本次授权会话已过期，请重新点击「生成授权链接」。')
    venv_py, replica_root = _replica_venv_python(config, root=root)
    if not venv_py:
        raise Attention('未检测到 Google Colab 运行环境（缺少 google-colab-cli）。')
    req_payload = {
        'replica_root': str(replica_root),
        'wb_root': str(Path(root).resolve()),
        'account': entry['account'],
        'code': clean_code,
        'code_verifier': entry['code_verifier'],
        'redirect_uri': entry.get('redirect_uri') or '',
    }
    try:
        proc = subprocess.run(
            [venv_py, '-B', '-X', 'utf8', '-c', _OAUTH_COMPLETE_SNIPPET],
            input=json.dumps(req_payload),
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=30,
            creationflags=_FLAGS,
        )
    except subprocess.TimeoutExpired:
        raise Attention('换取 Google 授权凭据超时，请检查本机网络或代理后重试。')
    if proc.returncode != 0 or not (proc.stdout or '').strip():
        tail = (proc.stderr or proc.stdout or '').strip().splitlines()[-1:] or ['换取凭据失败']
        msg = tail[0]
        if 'invalid_grant' in msg.lower():
            raise Attention('授权码无效或已过期，请重新打开授权页获取新授权码。')
        raise Attention(f'完成账号绑定失败：{msg[:180]}')
    with _OAUTH_LOCK:
        _OAUTH_FLOWS.pop(str(flow_id or '').strip(), None)
    return {'ok': True, 'account': entry['account'], 'label': entry['label']}


def delete_colab_account(config, account_file: str, *, root=ROOT) -> dict:
    """Remove a stored Colab OAuth token file safely by validated filename."""
    clean = str(account_file or '').strip()
    if not _ACCOUNT_FILE_RE.match(clean):
        raise Attention('无效的 Colab 账号文件名。')
    venv_py, replica_root = _replica_venv_python(config, root=root)
    if not venv_py:
        raise Attention('未检测到 Google Colab 运行环境（缺少 google-colab-cli）。')
    proc = subprocess.run(
        [venv_py, '-B', '-X', 'utf8', '-c', _DELETE_ACCOUNT_SNIPPET, str(replica_root), str(Path(root).resolve()), clean],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=15,
        creationflags=_FLAGS,
    )
    if proc.returncode != 0:
        raise Attention('移除账号凭据失败。')
    return json.loads((proc.stdout or '{}').strip().splitlines()[-1])


_KEEPALIVE_SNIPPET = r"""
import hashlib, json, os, sys
replica_root, wb_root, account, endpoint, runtime_id, mode, remote_root, min_ccu_str = sys.argv[1:9]
send_ka = (sys.argv[9] != '0') if len(sys.argv) > 9 else (mode != 'ccu_check')
min_ccu = float(min_ccu_str or '0')
sys.path.insert(0, wb_root)
from compute.colab_runtime import resolve_colab_helpers
settings, credentials, execute_script, _ = resolve_colab_helpers(replica_root)
from colab_cli.client import Client, Prod
_, sess = credentials(account)
cli = Client(Prod(), sess)
target_ep = endpoint
target_proxy = None
found_in_assignments = False
try:
    assignments = cli.list_assignments()
except Exception as exc:
    print(json.dumps({'ok': False, 'reason': 'list_failed:' + type(exc).__name__}))
    raise SystemExit(0)
for a in assignments:
    p = getattr(a, 'runtime_proxy_info', None)
    ep = getattr(a, 'endpoint', '') or ''
    rid = hashlib.sha256(p.url.rstrip('/').encode()).hexdigest() if p and getattr(p, 'url', None) else ''
    if (endpoint and ep == endpoint) or (runtime_id and rid == runtime_id) or (not endpoint and not runtime_id):
        target_ep = ep
        target_proxy = p
        found_in_assignments = True
        break
if not target_ep:
    print(json.dumps({'ok': False, 'reason': 'no_endpoint', 'gone': True}))
    raise SystemExit(0)

if mode == 'unassign':
    if not found_in_assignments and (endpoint or runtime_id):
        print(json.dumps({'ok': True, 'released': True, 'gone': True, 'reason': 'already_gone', 'endpoint': target_ep}))
        raise SystemExit(0)
    # Workload-aware guard: never blindly tear down a runtime with an active kernel, GPU compute app,
    # ComfyUI/vLLM/download worker, or recent terminal activity.
    if target_proxy and getattr(target_proxy, 'url', None):
        p_url = target_proxy.url.rstrip('/')
        p_tok = target_proxy.token
        hdrs = {'X-Colab-Runtime-Proxy-Token': p_tok}
        params = {'colab-runtime-proxy-token': p_tok}
        active_reason = ''
        try:
            kr = sess.get(p_url + '/api/kernels', params=params, headers=hdrs, timeout=8)
            if kr.ok:
                for k in (kr.json() or []):
                    if isinstance(k, dict) and str(k.get('execution_state') or '').lower() == 'busy':
                        active_reason = 'kernel_busy'
                        break
        except Exception:
            pass
        if not active_reason and callable(execute_script):
            try:
                wl_code = (
                    "import json, pathlib, subprocess\n"
                    "gpu_busy = False\n"
                    "worker_busy = False\n"
                    "try:\n"
                    "  g = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'], text=True, timeout=5)\n"
                    "  gpu_busy = any(ln.strip() for ln in g.splitlines())\n"
                    "except Exception:\n"
                    "  pass\n"
                    "try:\n"
                    "  hints = ('comfyui', 'main.py', 'aria2c', 'wget', 'curl', 'huggingface-cli', 'hf_transfer', 'setup_worker.py', 'runner.py', 'vllm')\n"
                    "  for p in pathlib.Path('/proc').iterdir():\n"
                    "    if not p.name.isdigit(): continue\n"
                    "    try: raw = (p / 'cmdline').read_bytes().decode('utf-8', 'ignore').lower()\n"
                    "    except Exception: continue\n"
                    "    if any(h in raw for h in hints):\n"
                    "      worker_busy = True; break\n"
                    "except Exception:\n"
                    "  pass\n"
                    "print('WL_CHECK=' + json.dumps({'gpu_busy': gpu_busy, 'worker_busy': worker_busy}))\n"
                )
                wl_out = execute_script(sess, p_url, p_tok, wl_code, timeout=12, filename='<aetherhub-ka-wl>')
                for ln in reversed((wl_out or '').splitlines()):
                    if ln.strip().startswith('WL_CHECK='):
                        wdata = json.loads(ln.strip()[len('WL_CHECK='):])
                        if wdata.get('gpu_busy') or wdata.get('worker_busy'):
                            active_reason = 'gpu_or_worker_active'
                        break
            except Exception:
                pass
        if active_reason:
            print(json.dumps({
                'ok': True,
                'released': False,
                'deferred': True,
                'reason': active_reason,
                'endpoint': target_ep,
            }))
            raise SystemExit(0)
    try:
        cli.unassign(target_ep)
        print(json.dumps({'ok': True, 'released': True, 'endpoint': target_ep}))
    except Exception as exc:
        status = getattr(exc, 'status_code', None) or getattr(exc, 'status', None)
        resp = getattr(exc, 'response', None)
        if status is None and resp is not None:
            status = getattr(resp, 'status_code', None)
        msg = str(exc or '').lower()
        is_gone = (status == 404) or ('404' in msg) or ('not found' in msg)
        print(json.dumps({
            'ok': bool(is_gone),
            'released': bool(is_gone),
            'gone': bool(is_gone),
            'reason': 'already_gone' if is_gone else type(exc).__name__,
            'endpoint': target_ep,
        }))
    raise SystemExit(0)

out = {'ok': False, 'endpoint': target_ep}
# Check CCU floor when configured (runs even when keepalive_enabled=False)
if min_ccu > 0:
    try:
        usage = cli.get_consumption_user_info()
        bal = float(getattr(usage, 'paid_compute_units_balance', 0) or 0)
        out['ccu_balance'] = round(bal, 2)
        if bal < min_ccu:
            cli.unassign(target_ep)
            out.update(ok=True, released=True, reason='ccu_floor_reached')
            print(json.dumps(out))
            raise SystemExit(0)
        if mode == 'ccu_check':
            out['ok'] = True
    except Exception as exc:
        if mode == 'ccu_check':
            out['reason'] = type(exc).__name__

if mode == 'ccu_check':
    print(json.dumps(out))
    raise SystemExit(0)

# Layer 1: TFE tunnel keep-alive (only when keepalive is enabled)
if send_ka:
    url = f'https://colab.research.google.com/tun/m/{target_ep}/keep-alive/?authuser=0'
    try:
        r = sess.get(url, headers={'X-Colab-Tunnel': 'Google', 'X-Colab-Client-Agent': 'colab-cli'}, timeout=12)
        out['status'] = r.status_code
        out['ok'] = bool(r.ok)
        if r.status_code in (401, 404):
            out['gone'] = True
    except Exception as exc:
        out['reason'] = type(exc).__name__

# Layer 2 + Layer 3: Kernel activity / proxy token refresh + lightweight execution heartbeat
# and Tunnel 530 self-heal (cf_url.txt recovery works even when keepalive is disabled)
if mode in ('kernel', 'recover_url') and target_proxy and getattr(target_proxy, 'url', None):
    p_url = target_proxy.url.rstrip('/')
    p_tok = target_proxy.token
    hdrs = {'X-Colab-Runtime-Proxy-Token': p_tok}
    params = {'colab-runtime-proxy-token': p_tok}
    if send_ka:
        try:
            kr = sess.get(p_url + '/api/kernels', params=params, headers=hdrs, timeout=10)
            out['kernels_status'] = kr.status_code
            if kr.ok:
                out['ok'] = True
        except Exception:
            pass
        if mode == 'kernel' and callable(execute_script):
            try:
                execute_script(sess, p_url, p_tok, "import time; print('ka', int(time.time()))", timeout=15, filename='<aetherhub-ka>')
                out['kernel_exec_ok'] = True
                out['ok'] = True
            except Exception as kexc:
                out['kernel_exec_warn'] = type(kexc).__name__
    # Tunnel 530 self-heal: read latest cf_url.txt via Contents API
    if mode == 'recover_url' and remote_root:
        rel = remote_root.removeprefix('/content/').strip('/')
        if rel:
            try:
                cr = sess.get(f'{p_url}/api/contents/content/{rel}/cf_url.txt', params=params, headers=hdrs, timeout=10)
                if cr.status_code == 200:
                    val = str(cr.json().get('content') or '').strip()
                    if val.startswith('https://') and ('.trycloudflare.com' in val or '.pinggy.' in val or '.pinggy-free.' in val or '.lhr.life' in val):
                        out['cf_url'] = val
                        out['ok'] = True
            except Exception:
                pass

print(json.dumps(out))
"""


def _resolve_colab_service_meta(config, svc):
    endpoint = str(svc.get('colab_endpoint') or '')
    runtime_id = str(svc.get('colab_runtime_id') or '')
    remote_root = str(svc.get('remote_root') or '')
    default_acc = (
        config.get('colab_a100_account') or 'token.account2.json'
        if svc.get('machine') == 'colab-a100'
        else (config.get('colab_account') or 'token.account1.json')
    )
    account = str(svc.get('colab_account') or default_acc)
    conn_path = svc.get('connection_file')
    if conn_path and (not endpoint or not runtime_id or not remote_root or not svc.get('colab_account')):
        try:
            cpath = Path(conn_path)
            if cpath.is_file():
                cdata = json.loads(cpath.read_text(encoding='utf8'))
                endpoint = endpoint or str(cdata.get('colab_endpoint') or '')
                runtime_id = runtime_id or str(cdata.get('runtime_id') or '')
                remote_root = remote_root or str(cdata.get('remote_root') or '')
                account = str(cdata.get('colab_account') or account)
        except Exception:
            pass
    return account, endpoint, runtime_id, remote_root


def ping_paid_colab_keepalive(
    config,
    services,
    *,
    interval_sec=240,
    kernel_interval_sec=1080,
    heal_interval_sec=25,
    metrics_snapshot=None,
    health_services=None,
    delivery=None,
    colab_registry=None,
    active_deploy_endpoints=frozenset(),
    active_deploy_accounts=frozenset(),
    root=ROOT,
):
    """Dual-layer keep-alive, 530 tunnel URL recovery, and workload/lock-aware idle/CCU safety-valve release."""
    if not isinstance(services, dict) or not services:
        return []
    opts = colab_settings(config)
    keepalive_enabled = bool(opts['keepalive_enabled'])

    now_mono = time.monotonic()
    now_wall = time.time()
    metrics_map = (metrics_snapshot or {}).get('services') if isinstance(metrics_snapshot, dict) else {}
    health_map = health_services if isinstance(health_services, dict) else {}
    deploy_ep_set = {str(e).strip() for e in (active_deploy_endpoints or ()) if str(e).strip()}
    deploy_acc_set: set[str] = set()
    for a in (active_deploy_accounts or ()):
        raw_a = str(a or '').strip()
        if not raw_a:
            continue
        deploy_acc_set.add(raw_a)
        try:
            acc_file, _ = normalize_colab_account(raw_a)
            deploy_acc_set.add(acc_file)
        except Exception:
            pass

    targets = []
    for sid, svc in list(services.items()):
        if not isinstance(svc, dict) or svc.get('status') != 'ready':
            continue
        if svc.get('machine') not in {'colab-a100', 'colab-t4'}:
            continue
        is_paid = svc.get('machine') == 'colab-a100'
        account, endpoint, runtime_id, remote_root = _resolve_colab_service_meta(config, svc)
        svc_kind = str(svc.get('kind') or '').strip().lower()
        m_info = metrics_map.get(sid) if isinstance(metrics_map, dict) else None
        inflight = int((m_info or {}).get('inflight') or 0)
        last_used = (m_info or {}).get('last_used_at')
        started_at = svc.get('started_at') or now_wall
        idle_base = float(last_used) if isinstance(last_used, (int, float)) and last_used > 0 else float(started_at)

        lease_locked = False
        if colab_registry is not None and endpoint:
            lease_info = None
            if hasattr(colab_registry, 'get_lease'):
                try:
                    lease_info = colab_registry.get_lease(endpoint)
                except Exception:
                    lease_info = None
            elif hasattr(colab_registry, 'leases_snapshot'):
                try:
                    for item in colab_registry.leases_snapshot():
                        if isinstance(item, dict) and item.get('endpoint') == endpoint:
                            lease_info = item
                            break
                except Exception:
                    lease_info = None
            if isinstance(lease_info, dict):
                if lease_info.get('auto_unassign') is False:
                    lease_locked = True
                lease_act = lease_info.get('last_activity_at')
                if isinstance(lease_act, (int, float)) and lease_act > idle_base:
                    idle_base = float(lease_act)

        idle_sec = max(0.0, now_wall - idle_base)
        is_non_v1_app = svc_kind in {'image', 'webapp'}
        is_deploying = bool(
            (endpoint and endpoint in deploy_ep_set)
            or (account and account in deploy_acc_set)
        )

        h_info = health_map.get(sid) if isinstance(health_map, dict) else None
        needs_tunnel_heal = bool(
            isinstance(h_info, dict)
            and h_info.get('ready') is False
            and (
                h_info.get('status_code') in {502, 503, 504, 522, 524, 530}
                or h_info.get('unreachable') is True
                or int(h_info.get('consecutive_failures') or 0) >= 2
            )
        )
        should_idle_release = bool(
            is_paid
            and not lease_locked
            and not is_non_v1_app
            and not is_deploying
            and opts['idle_release_sec'] > 0
            and inflight == 0
            and idle_sec >= opts['idle_release_sec']
        )
        needs_ccu_check = bool(is_paid and opts['min_ccu_floor'] > 0)

        if not keepalive_enabled and not should_idle_release and not needs_tunnel_heal and not needs_ccu_check:
            continue

        with _KEEPALIVE_LOCK:
            last = _LAST_KEEPALIVE_TS.get(sid)
            last_k = _LAST_KERNEL_PING_TS.get(sid)
            last_h = _LAST_TUNNEL_HEAL_TS.get(sid)
            if not should_idle_release:
                if needs_tunnel_heal:
                    if last_h is not None and (now_mono - last_h < heal_interval_sec):
                        continue
                elif last is not None and (now_mono - last < interval_sec):
                    continue
            _LAST_KEEPALIVE_TS[sid] = now_mono
            if should_idle_release:
                mode = 'unassign'
            elif needs_tunnel_heal:
                _LAST_TUNNEL_HEAL_TS[sid] = now_mono
                mode = 'recover_url'
            elif not keepalive_enabled:
                mode = 'ccu_check'
            elif last_k is not None and (now_mono - last_k >= kernel_interval_sec):
                mode = 'kernel'
                _LAST_KERNEL_PING_TS[sid] = now_mono
            else:
                if last_k is None:
                    _LAST_KERNEL_PING_TS[sid] = now_mono
                mode = 'tfe'
        targets.append((sid, svc, mode))
    if not targets:
        return []

    venv_py, replica_root = _replica_venv_python(config, root=root)
    if not venv_py:
        return []

    results = []
    send_ka_flag = '1' if keepalive_enabled else '0'
    for sid, svc, mode in targets:
        account, endpoint, runtime_id, remote_root = _resolve_colab_service_meta(config, svc)
        floor = opts['min_ccu_floor'] if svc.get('machine') == 'colab-a100' else 0.0
        try:
            proc = subprocess.run(
                [
                    str(venv_py), '-B', '-X', 'utf8', '-c', _KEEPALIVE_SNIPPET,
                    str(replica_root), str(Path(root).resolve()),
                    account, endpoint, runtime_id, mode, remote_root, str(floor), send_ka_flag,
                ],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=38,
                creationflags=_FLAGS,
            )
            line = (proc.stdout or '').strip().splitlines()[-1] if (proc.stdout or '').strip() else '{}'
            res = json.loads(line)
            results.append({'service_id': sid, 'mode': mode, **res})
            # Auto hot-swap recovered trycloudflare URL
            new_cf = res.get('cf_url')
            if isinstance(new_cf, str) and new_cf.startswith('https://') and delivery is not None:
                new_base = new_cf.rstrip('/') + '/v1'
                if delivery.update_service_endpoint(sid, new_base):
                    with _KEEPALIVE_LOCK:
                        _LAST_TUNNEL_HEAL_TS.pop(sid, None)
                    conn_path = svc.get('connection_file')
                    if conn_path and Path(conn_path).is_file():
                        try:
                            cdata = json.loads(Path(conn_path).read_text(encoding='utf8'))
                            cdata['base_url'] = new_base
                            atomic_json(Path(conn_path), cdata)
                        except Exception:
                            pass
            # Mark locally stopped if safety valve unassigned the GPU (or confirmed already gone on unassign)
            if (res.get('released') or (mode == 'unassign' and res.get('gone'))) and delivery is not None:
                try:
                    delivery.dismiss_service(sid)
                except Exception:
                    pass
        except Exception as exc:
            results.append({'service_id': sid, 'mode': mode, 'ok': False, 'reason': type(exc).__name__})
    return results


def stop_colab_service(config, record, emit, cancel, *, command_fn=None, root=ROOT):
    provider = record['provider']
    sel = record.get('selection') or {}
    import model_catalog as catalog
    if provider == 'colab-a100' and not (sel.get('model') and catalog.is_new(sel)):
        raise Attention('已有Colab A100尚未登记安全关闭流程，请在Colab停止；未释放可能含临时数据的运行时。')
    if command_fn is None:
        import providers
        command_fn = providers.command
    workbench_root = Path(config.get('workbench_root', root))
    control = workbench_root / 'private/language-options/colab-shutdown.json'
    connection = json.loads(Path(record['connection_file']).read_text(encoding='utf8'))
    remote_root = connection.get('remote_root') or '/content/ai-workbench-9b-' + str(sel.get('context', 32768))
    runtime_id = connection.get('runtime_id')
    replica_root = Path(config.get('colab_replica_root', str(Path(root).parent / 'colab-replica'))).resolve()
    account = connection.get('colab_account') or (
        config.get('colab_a100_account') if provider == 'colab-a100' else config.get('colab_account')
    )
    if not account and provider == 'colab-a100':
        account = 'token.account2.json'
    opts = colab_settings(config)
    keep_runtime = bool(config.get('_keep_runtime'))
    release_gpu = False if keep_runtime else bool(opts['release_on_stop'])
    atomic_json(
        control,
        {
            'replica_root': str(replica_root),
            'provider': provider,
            'account': account,
            'remote_root': remote_root,
            'deployment_id': (
                connection.get('deployment_id')
                or provider + ':' + sel.get('model', 'deepseek9-q4') + ':' + str(sel.get('context', 32768))
            ),
            'runtime_id': runtime_id,
            'remote_port': connection.get('remote_port', 11434),
            'release_gpu': release_gpu,
        },
    )
    venv_py = replica_root / '.venv/Scripts/python.exe'
    if not venv_py.is_file():
        venv_py = replica_root / '.venv/bin/python'
    runner_py = str(venv_py) if venv_py.is_file() else sys.executable
    command_fn([runner_py, '-B', '-X', 'utf8', Path(root) / 'colab_shutdown.py', control], emit, cancel, timeout=120)
    value = json.loads(control.with_suffix('.result.json').read_text(encoding='utf8'))
    if value.get('state') == 'unknown' or value.get('gpu_running') is None:
        raise Attention('Colab服务归属或停止状态无法确认；GPU会话可能仍在运行，需人工检查。')
    if value.get('gpu_running') and not keep_runtime and not int(value.get('cohosted_remaining') or 0):
        gpu_label = 'Colab 高显存 GPU' if provider == 'colab-a100' else 'Colab T4'
        config.setdefault('_close_manual', []).append(
            f'{gpu_label} 服务已停；为保留临时磁盘，GPU 未自动释放，请在 Colab 检查保存后结束会话。'
        )
    return value
