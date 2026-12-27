"""ModelScope platform integration: DPAPI store, login import, gateway, and instance stop."""
import importlib.util
import json
import os
from pathlib import Path
import sys

import aetherhub_paths
from gateway import Attention, Notebook, Stopped, atomic_json, browser_cookies, session

ROOT = Path(__file__).resolve().parent.parent
MODELSCOPE_LOGIN_API = 'https://www.modelscope.cn/api/v1/login'


def load_image_core(config=None):
    name = '_workbench_image_recovery'
    if name not in sys.modules:
        packaged = aetherhub_paths.asset_path('recipes', 'modelscope', 'recovery_core.py', code_root=ROOT)
        if packaged.is_file():
            candidate = packaged
        else:
            image_root = (config or {}).get('image_root')
            candidate = Path(image_root) / 'recovery_core.py' if image_root else packaged
        spec = importlib.util.spec_from_file_location(name, candidate)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def modelscope_token_path(config=None, root=ROOT) -> Path:
    base = Path((config or {}).get('workbench_root') or root)
    return base / 'private' / 'modelscope-token.json'


def load_modelscope_access_token(config=None, *, root=ROOT) -> str:
    """Read saved ModelScope official SDK AccessToken from private/modelscope-token.json or env."""
    p = modelscope_token_path(config, root)
    if p.is_file():
        try:
            raw = p.read_text(encoding='utf8').strip()
            if raw.startswith('{'):
                data = json.loads(raw)
                if isinstance(data, dict):
                    for key in ('token', 'access_token', 'AccessToken', 'modelscope_token'):
                        val = str(data.get(key) or '').strip()
                        if val:
                            return val
            elif raw:
                return raw
        except (OSError, ValueError):
            pass
    for env_key in ('MODELSCOPE_API_TOKEN', 'MODELSCOPE_SDK_TOKEN'):
        val = os.environ.get(env_key, '').strip()
        if val:
            return val
    try:
        import runtime_versions
        toks = runtime_versions.load_hub_tokens(config or {})
        val = str((toks or {}).get('modelscope_token') or '').strip()
        if val:
            return val
    except Exception:
        pass
    return ''


def has_modelscope_access_token(config=None, *, root=ROOT) -> bool:
    return bool(load_modelscope_access_token(config, root=root))


def save_modelscope_access_token(config, access_token: str, *, root=ROOT) -> Path:
    tok = str(access_token or '').strip()
    if not tok or any(ord(c) < 32 for c in tok):
        raise Attention('魔搭 Access Token 不能为空或包含控制字符。')
    p = modelscope_token_path(config, root)
    atomic_json(p, {'token': tok, 'source': 'modelscope_access_token'})
    if os.name != 'nt':
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
    return p


def login_modelscope_with_token(
    config,
    access_token: str,
    *,
    save_token: bool = True,
    root=ROOT,
    session_fn=None,
    load_image_core_fn=None,
):
    """Official zero-browser ModelScope login: exchange AccessToken via POST /api/v1/login for m_session_id + Notebook access."""
    tok = str(access_token or '').strip()
    if not tok or any(ord(c) < 32 for c in tok):
        raise Attention('请输入有效的魔搭官方 Access Token（在 https://modelscope.cn/my/access/token 复制）。')

    http = (session_fn or session)()
    try:
        resp = http.post(
            MODELSCOPE_LOGIN_API,
            json={'AccessToken': tok},
            headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'},
            timeout=25,
        )
        if resp.status_code in {401, 403}:
            raise Attention('魔搭 Access Token 无效或已过期，请在 https://modelscope.cn/my/access/token 重新复制。')
        if not resp.ok:
            raise Attention(f'魔搭官方令牌登录失败（HTTP {resp.status_code}），请稍后重试。')
        try:
            payload = resp.json()
        except ValueError as exc:
            raise Attention('魔搭登录接口未返回有效 JSON，请稍后重试。') from exc
        if not payload.get('Success', True) and payload.get('Code') not in {200, '200', None}:
            msg = str(payload.get('Message') or '令牌校验未通过')
            raise Attention(f'魔搭 Access Token 校验失败：{msg}')
        cookies = [
            {
                'name': c.name,
                'value': c.value,
                'domain': c.domain or '.modelscope.cn',
                'path': c.path or '/',
                'secure': bool(c.secure),
                'expires': c.expires,
            }
            for c in http.cookies
            if c.name and c.value
        ]
        if not any(c['name'] == 'm_session_id' for c in cookies):
            raise Attention('魔搭令牌登录未返回 m_session_id 会话 Cookie，请确认使用的是具有完整权限的访问令牌。')
    except Attention:
        raise
    except Exception as exc:
        raise Attention(f'连接魔搭官方登录接口失败：{exc}') from exc
    finally:
        if hasattr(http, 'close'):
            try:
                http.close()
            except Exception:
                pass

    loader = load_image_core_fn or load_image_core
    core = loader(config)
    try:
        client = core.ModelScopeClient(Path(config['image_root']), cookies=cookies)
        rows = client.notebooks()
        client.save_login()
    except core.UserError as err:
        raise Attention(f'已换取魔搭会话但 Notebook 接口校验未通过：{err}') from None

    if save_token:
        save_modelscope_access_token(config, tok, root=root)

    return {
        'saved': True,
        'authenticated': True,
        'via': 'access_token',
        'auto_refresh': bool(save_token),
        'provider': 'modelscope',
        'notebooks_count': len(rows) if isinstance(rows, list) else 0,
        'storage': 'Windows DPAPI' if os.name == 'nt' else 'POSIX 0600',
        'message': '已通过魔搭官方 Access Token 完成登录并启用过期自动续登（零 Cookie / 零滑块）。',
    }


def refresh_modelscope_session_from_token(config, *, root=ROOT, session_fn=None, load_image_core_fn=None) -> bool:
    """Silently re-authenticate ModelScope using saved modelscope-token.json when m_session_id expires."""
    tok = load_modelscope_access_token(config, root=root)
    if not tok:
        return False
    try:
        res = login_modelscope_with_token(
            config,
            tok,
            save_token=False,
            root=root,
            session_fn=session_fn,
            load_image_core_fn=load_image_core_fn,
        )
        return bool(res.get('authenticated'))
    except Exception:
        return False


def secret_store(config, provider, *, load_image_core_fn=None, root=ROOT):
    loader = load_image_core_fn or load_image_core
    base = Path((config or {}).get('workbench_root') or root)
    store = loader(config).LoginStore(base)
    store.path = base / 'private' / (provider + '-login.dpapi.json')
    return store


def import_modelscope_login(config, *, load_image_core_fn=None, browser_cookies_fn=None):
    loader = load_image_core_fn or load_image_core
    cookies_fn = browser_cookies_fn or browser_cookies
    cookies = cookies_fn(
        config['browser_discovery'],
        ['https://www.modelscope.cn/', 'https://modelscope.cn/'],
        {'modelscope.cn', 'www.modelscope.cn'},
    )
    core = loader(config)
    client = core.ModelScopeClient(Path(config['image_root']), cookies=cookies)
    client.notebooks()
    client.save_login()
    return {'saved': True, 'provider': 'image', 'storage': 'Windows DPAPI'}


def modelscope_target(config, record, *, load_image_core_fn=None):
    loader = load_image_core_fn or load_image_core
    connection = json.loads(Path(record['connection_file']).read_text(encoding='utf8'))
    state = json.loads(Path(connection['gateway_session']).read_text(encoding='utf8'))
    instance = state.get('instance')
    if not instance:
        raise Attention('缺少该部署的实例标识，未操作其他实例。')
    core = loader(config)
    client = core.ModelScopeClient(config['image_root'])
    try:
        rows = client.notebooks()
    except Exception as exc:
        if type(exc).__name__ == 'LoginRequired' and refresh_modelscope_session_from_token(config, load_image_core_fn=loader):
            client = core.ModelScopeClient(config['image_root'])
            rows = client.notebooks()
        else:
            raise
    row = next((n for n in rows if n.get('InstanceId') == instance), None)
    accelerator = 'AMD' if record['provider'] == 'modelscope-amd' else 'GPU'
    if row and (row.get('AcceleratorType') != accelerator or row.get('ResourceType') != 'free'):
        raise Attention('实例类型与该部署不一致，未停止云端实例。')
    return client, row, instance


def modelscope_gateway(config, record, client, row, *, root=ROOT):
    folder = Path(config.get('workbench_root', root)) / 'private/shutdown-gateways' / row['InstanceId']
    (folder / 'private').mkdir(parents=True, exist_ok=True)
    client.root = folder
    state = client.gateway(row).state
    remote = record.get('remote_root') or (
        '/mnt/workspace/qwen38-hauhau-download'
        if record['provider'] == 'modelscope-amd'
        else '/mnt/workspace/ai-workbench-language-nvidia'
    )
    if not remote.startswith('/mnt/workspace/') or '..' in remote.split('/'):
        raise Attention('模型服务未使用已知持久化目录，未停止实例。')
    return Notebook(state['api'], state['cookies'], remote.removeprefix('/mnt/workspace/'), remote)


def remote_stop_code(remote, kind, processes, port=None):
    # All executable identities come from the registered deployment, not an HTTP request.
    return (
        'ROOT=' + repr(remote)
        + '\nKIND=' + repr(kind)
        + '\nPROCESSES=' + repr(processes)
        + '\nPORT=' + repr(port)
        + '\n'
        + r'''
import os,signal,time,json,socket
from pathlib import Path
import requests
root=Path(ROOT)
root_resolved=root.resolve()
if KIND=='image':
 s=requests.Session();s.trust_env=False
 try:
  q=s.get('http://127.0.0.1:8188/queue',timeout=3).json()
  if q.get('queue_running') or q.get('queue_pending'):raise RuntimeError('Images are still being generated; wait before stopping')
 except requests.RequestException:pass
 status=root/'run/periodic-image-status.json'
 if status.exists():
  data=json.loads(status.read_text());pid=data.get('pid')
  command=Path('/proc')/str(pid)/'cmdline'
  if command.exists() and b'periodic-image.py' in command.read_bytes():raise RuntimeError('An independent periodic image worker is active; stop it explicitly first')
def _has_port(args,port_val):
 if not port_val:return True
 pstr=str(port_val)
 return any((args[i]=='--port' and i+1<len(args) and args[i+1]==pstr) or args[i]==f'--port={pstr}' for i in range(len(args)))
def _match_module(args,mod,port_val=None):
 if not any(args[i]=='-m' and i+1<len(args) and args[i+1]==mod for i in range(len(args))):return False
 return _has_port(args,port_val)
def _match_path(args,cwd,rel_path):
 expected_path=(root/rel_path).resolve()
 for a in args:
  if not a or a.startswith('-'):continue
  try:
   cand=(Path(a) if Path(a).is_absolute() else cwd/a).resolve()
  except OSError:
   continue
  if cand==expected_path:return True
 return False
def _matches_expected(pid,pidfile,expected,args,cwd):
 exp=str(expected or '').strip()
 port_check=PORT if pidfile=='server.pid' else None
 if exp.startswith('module:'):
  if _match_module(args,exp[len('module:'):].strip(),port_check):return True
 else:
  if _match_path(args,cwd,exp):return True
  if '/' not in exp and not exp.endswith('.py') and '.' in exp:
   if _match_module(args,exp,port_check):return True
 if pidfile=='server.pid':
  meta_path=root/'server.meta.json'
  if meta_path.is_file():
   try:
    meta=json.loads(meta_path.read_text(encoding='utf8'))
   except (OSError,ValueError):
    meta=None
   if isinstance(meta,dict) and meta.get('pid')==pid:
    ep=meta.get('entrypoint')
    if isinstance(ep,str) and ep.strip():
     try:
      ep_resolved=(root/ep).resolve()
      if ep_resolved.is_relative_to(root_resolved) and _match_path(args,cwd,ep):return True
     except OSError:
      pass
    mod=meta.get('module')
    if isinstance(mod,str) and mod.strip():
     if _match_module(args,mod.strip(),meta.get('port') or port_check):return True
 return False
result={'stopped':[],'already_stopped':[]}
stopped_pids=set()
for pidfile,expected in PROCESSES:
 path=root/pidfile
 if not path.exists():result['already_stopped'].append(pidfile);continue
 raw_pid=path.read_text().strip()
 if not raw_pid.isdigit():raise RuntimeError('Invalid managed PID')
 pid=int(raw_pid)
 if pid<=1:raise RuntimeError('Invalid managed PID')
 if pid in stopped_pids:result['already_stopped'].append(pidfile);continue
 stat=Path('/proc')/str(pid)/'stat'
 command=Path('/proc')/str(pid)/'cmdline'
 if not command.exists() or not stat.exists():result['already_stopped'].append(pidfile);continue
 stat_parts=stat.read_text().rsplit(')',1)[1].split()
 if stat_parts and stat_parts[0]=='Z':result['already_stopped'].append(pidfile);continue
 raw=command.read_bytes().split(b'\0')
 args=[x.decode('utf8','replace') for x in raw if x]
 # ComfyUI is started with a relative main.py in the persistent project directory.
 cwd=(Path('/proc')/str(pid)/'cwd').resolve()
 if not _matches_expected(pid,pidfile,expected,args,cwd):raise RuntimeError('Recorded PID belongs to another program; left running')
 identity=stat_parts[19]
 os.kill(pid,signal.SIGTERM)
 deadline=time.monotonic()+15
 while time.monotonic()<deadline and stat.exists():
  current=stat.read_text().rsplit(')',1)[1].split()
  if current[0]=='Z' or current[19]!=identity:break
  time.sleep(.2)
 else:
  if stat.exists():raise RuntimeError('Managed process has not exited; no forced kill was used')
 stopped_pids.add(pid)
 result['stopped'].append(pidfile)
if PORT:
 with socket.socket() as probe:
  probe.settimeout(2)
  if probe.connect_ex(('127.0.0.1',PORT))==0:raise RuntimeError('Model port is still listening; shutdown has not been confirmed')
'''
    )


def remote_verify_stopped_code(remote, processes, port=None):
    """Independent post-stop verification script confirming managed PIDs exited and port is closed."""
    return (
        'ROOT=' + repr(remote)
        + '\nPROCESSES=' + repr(processes)
        + '\nPORT=' + repr(port)
        + '\n'
        + r'''
import json,socket
from pathlib import Path
root=Path(ROOT)
root_resolved=root.resolve()
def _has_port(args,port_val):
 if not port_val:return True
 pstr=str(port_val)
 return any((args[i]=='--port' and i+1<len(args) and args[i+1]==pstr) or args[i]==f'--port={pstr}' for i in range(len(args)))
def _match_module(args,mod,port_val=None):
 if not any(args[i]=='-m' and i+1<len(args) and args[i+1]==mod for i in range(len(args))):return False
 return _has_port(args,port_val)
def _match_path(args,cwd,rel_path):
 expected_path=(root/rel_path).resolve()
 for a in args:
  if not a or a.startswith('-'):continue
  try:
   cand=(Path(a) if Path(a).is_absolute() else cwd/a).resolve()
  except OSError:
   continue
  if cand==expected_path:return True
 return False
def _matches_expected(pid,pidfile,expected,args,cwd):
 exp=str(expected or '').strip()
 port_check=PORT if pidfile=='server.pid' else None
 if exp.startswith('module:'):
  if _match_module(args,exp[len('module:'):].strip(),port_check):return True
 else:
  if _match_path(args,cwd,exp):return True
  if '/' not in exp and not exp.endswith('.py') and '.' in exp:
   if _match_module(args,exp,port_check):return True
 if pidfile=='server.pid':
  meta_path=root/'server.meta.json'
  if meta_path.is_file():
   try:
    meta=json.loads(meta_path.read_text(encoding='utf8'))
   except (OSError,ValueError):
    meta=None
   if isinstance(meta,dict) and meta.get('pid')==pid:
    ep=meta.get('entrypoint')
    if isinstance(ep,str) and ep.strip():
     try:
      ep_resolved=(root/ep).resolve()
      if ep_resolved.is_relative_to(root_resolved) and _match_path(args,cwd,ep):return True
     except OSError:
      pass
    mod=meta.get('module')
    if isinstance(mod,str) and mod.strip():
     if _match_module(args,mod.strip(),meta.get('port') or port_check):return True
 return False
alive=[]
for pidfile,expected in PROCESSES:
 path=root/pidfile
 if not path.exists():continue
 raw_pid=path.read_text().strip()
 if not raw_pid.isdigit():continue
 pid=int(raw_pid)
 if pid<=1:continue
 stat=Path('/proc')/str(pid)/'stat'
 command=Path('/proc')/str(pid)/'cmdline'
 if not stat.exists() or not command.exists():continue
 stat_parts=stat.read_text().rsplit(')',1)[1].split()
 if stat_parts and stat_parts[0]=='Z':continue
 raw=command.read_bytes().split(b'\0')
 args=[x.decode('utf8','replace') for x in raw if x]
 try:
  cwd=(Path('/proc')/str(pid)/'cwd').resolve()
 except OSError:
  continue
 if _matches_expected(pid,pidfile,expected,args,cwd):
  alive.append(pidfile)
port_open=False
if PORT:
 with socket.socket() as probe:
  probe.settimeout(2)
  port_open=probe.connect_ex(('127.0.0.1',PORT))==0
result={'alive':alive,'port_open':port_open,'verified':(not alive and not port_open)}
'''
    )


def _default_remote_processes(record, connection=None):
    if record.get('remote_processes'):
        return record['remote_processes']
    conn = connection if isinstance(connection, dict) else {}
    if conn.get('remote_processes'):
        return conn['remote_processes']
    if record.get('kind') == 'image':
        return [('run/comfy.pid', 'source/ComfyUI/main.py')]
    engine = str(conn.get('engine') or record.get('engine') or '').strip().lower()
    if engine == 'strata':
        return [('server.pid', 'runtime/terminal/serve/server.py'), ('worker.pid', 'engine-worker.py')]
    if engine == 'vllm':
        return [('server.pid', 'module:vllm.entrypoints.openai.api_server'), ('worker.pid', 'engine-worker.py')]
    if engine in {'audio', 'media'}:
        return [('server.pid', 'engine-worker.py'), ('worker.pid', 'engine-worker.py')]
    if record.get('provider') == 'modelscope-nvidia':
        if engine == 'llama.cpp':
            return [('server.pid', 'runtime/llama-server'), ('worker.pid', 'worker.py')]
        return [('server.pid', 'runtime/bin/ollama'), ('worker.pid', 'worker.py')]
    return [('server.pid', 'runtime/llama-server')]


def stop_modelscope_service(
    config,
    record,
    emit,
    cancel,
    *,
    modelscope_target_fn=None,
    modelscope_gateway_fn=None,
    remote_stop_code_fn=None,
    verify_stop_code_fn=None,
):
    target_fn = modelscope_target_fn or modelscope_target
    gateway_fn = modelscope_gateway_fn or modelscope_gateway
    stop_code_fn = remote_stop_code_fn or remote_stop_code
    verify_code_fn = verify_stop_code_fn or remote_verify_stopped_code
    client, row, instance = target_fn(config, record)
    if row is None or row.get('Status') in {'Stopped', 'Failed', 'Deleted'}:
        return {'state': 'already_stopped', 'instance': instance, 'verified': True}
    if row.get('Status') != 'Running':
        raise Attention('魔搭实例处于过渡状态，未强行关闭，请稍后重试。')
    gateway = gateway_fn(config, record, client, row)
    connection = json.loads(Path(record['connection_file']).read_text(encoding='utf8'))
    processes = _default_remote_processes(record, connection)
    port = connection.get('remote_port', 18081 if record['kind'] == 'language' else (8188 if record['kind'] == 'image' else None))
    result = gateway.run(stop_code_fn(gateway.remote, record['kind'], processes, port), timeout=55)
    # Post-stop secondary verification: independently confirm managed PIDs exited and port is closed.
    try:
        verify = gateway.run(verify_code_fn(gateway.remote, processes, port), timeout=20)
    except Exception:
        # If the container itself stopped concurrently, confirm via platform API before failing.
        try:
            current = next((r for r in client.notebooks() if r.get('InstanceId') == instance), None)
        except Exception:
            current = None
        if current is None or current.get('Status') in {'Stopped', 'Failed', 'Deleted'}:
            result['verified'] = True
            result['instance_status'] = current.get('Status') if current else 'Deleted'
            result['state'] = 'stopped'
            return result
        raise
    if isinstance(verify, dict) and verify.get('verified') is False:
        alive = verify.get('alive') or []
        port_open = bool(verify.get('port_open'))
        raise Attention(
            f"魔搭停服二次核验未通过（残留进程：{', '.join(alive) or '无'}，端口占用：{'是' if port_open else '否'}），未标记已停止。"
        )
    if callable(emit):
        emit('魔搭模型停服二次核验通过（进程已退出且端口已释放）。')
    result['verified'] = True
    result['state'] = 'stopped'
    return result


def stop_modelscope_instance(
    client,
    instance,
    accelerator,
    emit=None,
    cancel=None,
    *,
    verify_rounds=2,
    max_polls=30,
    poll_interval=3,
):
    """Stop a ModelScope DSW instance and require consecutive secondary status confirmations."""
    response = client.session.put(
        'https://modelscope.cn/api/v1/notebooks/stop',
        json={'InstanceId': instance, 'AcceleratorType': accelerator, 'Channel': 'dsw'},
        timeout=25,
    )
    response.raise_for_status()
    if not response.json().get('Success'):
        raise Attention('魔搭未接受停止请求，未标记GPU已关闭。')
    if callable(emit):
        emit('已请求停止魔搭实例，等待平台二次核验确认；/mnt/workspace中的文件保留。')
    required_confirmations = max(1, int(verify_rounds))
    confirmed = 0
    last_status = None
    for _ in range(max_polls):
        if cancel is not None and cancel.wait(poll_interval):
            raise Stopped('已取消等待；平台停止请求仍可能继续完成。')
        current = next((r for r in client.notebooks() if r.get('InstanceId') == instance), None)
        status = current.get('Status') if isinstance(current, dict) else 'Deleted'
        last_status = status
        if status in {'Stopped', 'Deleted'}:
            confirmed += 1
            if confirmed >= required_confirmations:
                return {'instance': instance, 'state': 'stopped'}
        else:
            if confirmed > 0 and callable(emit):
                emit(f'魔搭停机二次核验检测到状态回弹为 {status}，继续等待真正停止…')
            confirmed = 0
    raise Attention(f'停止请求已发出，平台二次核验仍未确认已停止（最近状态：{last_status or "未知"}）。')


def release_modelscope_instance(config, record, records, emit, cancel, *, modelscope_target_fn=None, target=None):
    target_fn = modelscope_target_fn or modelscope_target
    provider = record['provider']
    client, row, instance = target if target is not None else target_fn(config, record)
    # A busy/unknown service sharing this instance prevents the entire GPU stop.
    for other in records:
        if other.get('state') == 'stopped':
            continue
        if other['provider'] not in {'modelscope-nvidia', 'modelscope-amd'}:
            continue
        try:
            _, _, other_instance = target_fn(config, other)
        except Exception:
            if other['provider'] == provider:
                raise Attention('同平台另一模型的归属未确认，GPU保持运行。')
            continue
        if other_instance == instance and other['id'] in config.get('_close_blocked_instances', []):
            raise Attention('该GPU上仍有未停止的服务，未释放整个实例。')
    if row is None or row.get('Status') in {'Stopped', 'Failed', 'Deleted'}:
        return {'instance': instance, 'state': 'already_stopped'}
    if cancel.is_set():
        raise Stopped('已取消后续GPU释放。')
    return stop_modelscope_instance(
        client,
        instance,
        row['AcceleratorType'],
        emit=emit,
        cancel=cancel,
        verify_rounds=2,
        max_polls=30,
        poll_interval=3,
    )


def import_modelscope_cookie_header(config, cookie_input, *, load_image_core_fn=None):
    """Headless Linux/Muse login import for ModelScope via Cookie header or JSON array."""
    import os
    from compute.radeon import parse_cookie_input
    loader = load_image_core_fn or load_image_core
    cookies = parse_cookie_input(cookie_input, '.modelscope.cn', {'modelscope.cn', 'www.modelscope.cn'})
    if not cookies:
        raise Attention('未解析到有效的魔搭 Cookie，请粘贴浏览器中的 Cookie 请求头（需含 m_session_id）或 Cookie JSON。')
    core = loader(config)
    try:
        client = core.ModelScopeClient(Path(config['image_root']), cookies=cookies)
        client.notebooks()
        client.save_login()
    except core.UserError as err:
        raise Attention(f'魔搭 Cookie 校验失败：{err}') from None
    return {
        'saved': True,
        'authenticated': True,
        'via': 'cookie_import',
        'provider': 'modelscope',
        'storage': 'Windows DPAPI' if os.name == 'nt' else 'POSIX 0600',
        'message': '已验证并安全保存魔搭登录会话。',
    }


def interactive_modelscope_login(root, config, *, on_authenticated=None):
    """Open built-in WebView2 login window (or fallback dedicated Chrome/Edge) and import cookies."""
    import os
    import re
    import subprocess
    import requests
    from compute import builtin_browser
    from gateway import session

    def _verify_and_save(cookies):
        if not cookies:
            return False
        core = load_image_core(config)
        try:
            client = core.ModelScopeClient(config['image_root'], cookies=cookies)
            client.notebooks()
            client.save_login()
            return True
        except core.UserError:
            return False

    # 1) Prefer AetherHub's zero-bloat built-in WebView2 child window when running desktop shell.
    if builtin_browser.is_available():
        ms_domains = {'www.modelscope.cn', 'modelscope.cn'}
        if builtin_browser.has_open_window('modelscope'):
            cookies = builtin_browser.extract_window_cookies('modelscope', ms_domains)
            if _verify_and_save(cookies):
                builtin_browser.close_window('modelscope')
                if callable(on_authenticated):
                    try:
                        on_authenticated()
                    except Exception:
                        pass
                return {
                    'authenticated': True,
                    'via': 'builtin_webview',
                    'message': '已通过内置窗口验证魔搭账号，正在刷新算力状态。',
                }
            builtin_browser.open_platform_window(
                'modelscope',
                'https://www.modelscope.cn/my/mynotebook',
                config=config,
                use_saved_cookies=False,
            )
            raise Attention('请在已打开的内置魔搭窗口完成登录（登录成功后会自动同步，也可完成后再点一次确认）。')
        if builtin_browser.open_platform_window(
            'modelscope',
            'https://www.modelscope.cn/my/mynotebook',
            config=config,
            use_saved_cookies=False,
        ):
            builtin_browser.start_login_watcher(
                'modelscope',
                ms_domains,
                _verify_and_save,
                on_success=on_authenticated,
            )
            return {
                'authenticated': False,
                'via': 'builtin_webview',
                'message': '已在应用内置窗口打开魔搭登录页；完成登录后会自动同步并关闭窗口。',
            }

    profile = Path(root) / 'private/modelscope-browser'
    marker = profile / 'DevToolsActivePort'
    if marker.is_file():
        try:
            port, path = marker.read_text().splitlines()[:2]
            if port.isdigit() and re.fullmatch(r'/devtools/browser/[\w-]+', path):
                with session() as client:
                    version = client.get(f'http://127.0.0.1:{port}/json/version', timeout=2).json()
                if version.get('webSocketDebuggerUrl', '').endswith(path):
                    cookies = browser_cookies(
                        'ws://127.0.0.1:' + port + path,
                        ['https://www.modelscope.cn/', 'https://modelscope.cn/'],
                        {'www.modelscope.cn', 'modelscope.cn'},
                    )
                    if not _verify_and_save(cookies):
                        raise Attention('请完成浏览器中的魔搭登录，再点一次「连接魔搭账号」。')
                    return {'authenticated': True, 'message': '已验证魔搭账号，正在刷新算力状态。'}
        except Attention:
            raise
        except (OSError, ValueError, requests.RequestException):
            pass
    from compute.radeon import _find_chromium_browser
    browser = _find_chromium_browser()
    if browser is not None and (os.name == 'nt' or os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY') or sys.platform == 'darwin'):
        profile.mkdir(parents=True, exist_ok=True)
        subprocess.Popen([
            str(browser),
            '--user-data-dir=' + str(profile),
            '--remote-debugging-port=0',
            '--no-first-run',
            'https://www.modelscope.cn/my/mynotebook',
        ])
        return {'authenticated': False, 'message': '已打开专用魔搭登录窗口。完成登录后，再点一次「连接账号」。'}
    raise Attention('当前为无图形界面 Linux/容器环境，推荐运行 `echo "<TOKEN>" | aetherhub auth modelscope --token-stdin`（免滑块、自动续登），或使用 `aetherhub login modelscope --cookie-stdin` 导入魔搭会话。')
