"""One selected Colab identity, owned T4 runtime, resumable background setup."""
import json
import hashlib
from pathlib import Path
import re
import sys
import time
import uuid


def deployment_source(reference, remote, key, context, artifact=None, alias='deepseek-heretic-9b', port=11434):
    if "ROOT = Path('/content')" not in reference:
        raise RuntimeError('Colab 参考脚本版本变化，请检查适配器。')
    source = reference.replace("ROOT = Path('/content')", 'ROOT = Path(' + repr(remote) + ')')
    if artifact:
        if not re.fullmatch(r'[0-9a-f]{40}', artifact['revision']) or not re.fullmatch(r'[0-9a-f]{64}', artifact['sha256']):
            raise RuntimeError('模型清单缺少有效修订或SHA256。')
        for field, value in {'MODEL_NAME': artifact['filename'], 'MODEL_REPO': artifact['repository'],
                             'MODEL_REVISION': artifact['revision'], 'MODEL_SHA256': artifact['sha256'],
                             'MODEL_SIZE': artifact['bytes']}.items():
            source, count = re.subn(r'(?m)^' + field + r' = .+$', field + ' = ' + repr(value), source)
            if count != 1:
                raise RuntimeError('模型参考脚本字段变化，请检查清单适配。')
    source = source.replace("Path('/usr/local/lib/llama-cpp')", 'ROOT / "runtime"')
    source = source.replace("'/tmp/llama-server.log'", 'str(ROOT / "llama-server.log")')
    source = source.replace("'/tmp/cloudflared.log'", 'str(ROOT / "cloudflared.log")')
    source = source.replace("'--no-autoupdate'", "'--protocol', 'http2', '--no-autoupdate'")
    source = source.replace("'--host', '127.0.0.1', '--port', '11434'",
        "'--jinja', '--chat-template-kwargs', '{\"enable_thinking\":false}', '--host', '127.0.0.1', '--port', '11434'")
    source = source.replace('deepseek-heretic-9b', alias).replace('11434', str(port))
    return 'REMOTE_API_KEY=' + repr(key) + '\nREMOTE_CONTEXT_SIZE=' + repr(context) + '\n' + source


def modern_worker_source(
    template, remote, key, context, artifact, alias, port, *,
    drive_cache=True, llama_tag=None, task='chat',
):
    """Populate colab_llama_worker.py template for modern CUDA llama-server + multi-shard GGUF."""
    values = {
        'ROOT': 'Path(' + repr(remote) + ')',
        'MODEL': repr(alias),
        'CONTEXT': str(context),
        'PORT': str(port),
        'API_KEY': repr(key),
        'ARTIFACT': repr(artifact),
        'DRIVE_CACHE': 'True' if drive_cache else 'False',
    }
    source = template
    for name, expr in values.items():
        source, count = re.subn(r'(?m)^' + name + r' = .+$', lambda _: name + ' = ' + expr, source)
        if count != 1:
            if name == 'DRIVE_CACHE':
                continue
            raise RuntimeError(f'Colab 现代 Worker 字段 {name} 变化，请检查适配器。')
    optional_values = {'TASK': repr(str(task or 'chat'))}
    if llama_tag:
        optional_values['LLAMA_TAG'] = repr(str(llama_tag))
    for name, expr in optional_values.items():
        source, _ = re.subn(r'(?m)^' + name + r' = .+$', lambda _: name + ' = ' + expr, source)
    return source


def _fix_replica_proxy(settings_mod):
    from compute.proxy import fix_replica_proxy
    fix_replica_proxy(settings_mod)


_VRAM_BY_ACCEL = {'H100': 80, 'G4': 96, 'A100': 40, 'L4': 24, 'T4': 15}


def _discover_accounts(settings_mod, preferred_account, is_high_vram, *, disabled_accounts=None, force_account=None):
    """Collect all configured token files, respecting explicit account pinning and disabled list."""
    cfg_dir = Path(settings_mod.CONFIG_DIR)
    if force_account:
        return [force_account] if (cfg_dir / force_account).is_file() else []
    disabled = set(str(x) for x in (disabled_accounts or ()))
    ordered = []
    if preferred_account and (cfg_dir / preferred_account).is_file() and preferred_account not in disabled:
        ordered.append(preferred_account)
    if (
        is_high_vram
        and (cfg_dir / 'token.account2.json').is_file()
        and 'token.account2.json' not in ordered
        and 'token.account2.json' not in disabled
    ):
        ordered.append('token.account2.json')
    for acc in getattr(settings_mod, 'ACCOUNTS', ()):
        if (cfg_dir / acc).is_file() and acc not in ordered and acc not in disabled:
            ordered.append(acc)
    for p in sorted(cfg_dir.glob('token*.json')):
        if p.name not in ordered and p.name not in disabled:
            ordered.append(p.name)
    return ordered


def _select_free_accounts_order(free_accounts, is_high_vram):
    """Sort idle accounts: highest CCU first for high-VRAM Pro, 0-CU free accounts first for T4."""
    items = list(free_accounts)
    if is_high_vram:
        items.sort(key=lambda a: (a['ccu'] is not None, a['ccu'] or 0.0), reverse=True)
    else:
        items.sort(
            key=lambda a: (
                0 if (a['ccu'] is not None and a['ccu'] < 0.5) else 1,
                a['ccu'] if a['ccu'] is not None else 0.0,
            )
        )
    return items


def _filter_gpu_order(raw_order, min_vram_gib, *, strict=False):
    """Filter requested high-VRAM GPU order by model minimum VRAM unless strict per-deploy order is pinned."""
    order = [str(x).upper() for x in (raw_order or ('G4', 'A100', 'H100', 'L4')) if str(x or '').strip()]
    if not order:
        order = ['G4', 'A100', 'H100', 'L4']
    if strict:
        return order
    req = float(min_vram_gib or 0)
    filtered = [name for name in order if _VRAM_BY_ACCEL.get(name, 80) >= req]
    return filtered or [name for name in order if name in ('G4', 'A100', 'H100')] or order


def _filter_accels_for_account(target_accels, eligible_gpus):
    """Intersect target Accelerator list with an account's live eligibleGpus set (None = unknown/unfiltered)."""
    if not eligible_gpus:
        return list(target_accels), []
    allowed = {str(g).strip().upper() for g in eligible_gpus if str(g or '').strip()}
    kept = []
    skipped = []
    for acc in target_accels:
        name = getattr(acc, 'name', None) or str(acc).split('.')[-1]
        if name.upper() in allowed:
            kept.append(acc)
        else:
            skipped.append(name.upper())
    return kept, skipped


def _fetch_account_ccu(cand_cli):
    """Return (ccu_balance_or_None, eligible_gpus_list_or_None) for one Colab client."""
    from urllib.parse import urljoin

    colab_domain = getattr(cand_cli, 'colab_domain', None)
    sess = getattr(cand_cli, 'session', None)
    if colab_domain and sess is not None and hasattr(sess, 'get'):
        try:
            resp = sess.get(
                urljoin(colab_domain, '/tun/m/ccu-info'),
                params={'authuser': '0'},
                headers={'Accept': 'application/json', 'X-Colab-Client-Agent': 'vscode'},
                timeout=20,
            )
            if resp.ok:
                raw = resp.text or ''
                if raw.startswith(")]}'\n"):
                    raw = raw[5:]
                elif raw.startswith(")]}'"):
                    raw = raw[4:]
                data = json.loads(raw)
                if isinstance(data, dict) and 'currentBalance' in data:
                    bal = float(data.get('currentBalance') or 0)
                    elig = data.get('eligibleGpus')
                    elig_list = (
                        [str(x).strip().upper() for x in elig if str(x or '').strip()]
                        if isinstance(elig, list)
                        else None
                    )
                    return bal, elig_list
        except Exception:
            pass
    try:
        usage = cand_cli.get_consumption_user_info()
        return float(getattr(usage, 'paid_compute_units_balance', 0) or 0), None
    except Exception:
        return None, None


def _read_contents_text(session_obj, proxy, rel_path, timeout=20):
    resp = session_obj.get(
        proxy.url.rstrip('/') + '/api/contents/content/' + rel_path.lstrip('/'),
        params={'colab-runtime-proxy-token': proxy.token},
        headers={'X-Colab-Runtime-Proxy-Token': proxy.token},
        timeout=timeout,
    )
    if resp.status_code != 200:
        return None
    content = resp.json().get('content')
    return content if isinstance(content, str) else json.dumps(content)


def _read_contents_json(session_obj, proxy, rel_path, timeout=20):
    try:
        resp = session_obj.request(
            'GET',
            proxy.url.rstrip('/') + '/api/contents/content/' + rel_path.lstrip('/'),
            params={'colab-runtime-proxy-token': proxy.token},
            headers={'X-Colab-Runtime-Proxy-Token': proxy.token},
            timeout=timeout,
        )
    except Exception:
        return None
    if getattr(resp, 'status_code', None) != 200:
        return None
    try:
        content = resp.json().get('content')
        parsed = json.loads(content) if isinstance(content, str) else content
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, TypeError, AttributeError):
        return None


def _load_adopted_leases(control):
    """Load explicitly adopted Colab runtime endpoints/runtime_ids from control and lease ledger."""
    endpoints = {}
    runtime_ids = {}
    raw_eps = (control or {}).get('adopted_endpoints')
    if isinstance(raw_eps, list):
        for item in raw_eps:
            if isinstance(item, str) and item.strip():
                endpoints[item.strip()] = {}
            elif isinstance(item, dict):
                ep = str(item.get('endpoint') or '').strip()
                rid = str(item.get('runtime_id') or '').strip()
                if ep:
                    endpoints[ep] = dict(item)
                if rid:
                    runtime_ids[rid] = dict(item)

    wb_root = Path((control or {}).get('workbench_root') or Path(__file__).resolve().parent)
    lease_file = wb_root / 'private' / 'colab-runtime-leases.json'
    if lease_file.is_file():
        try:
            data = json.loads(lease_file.read_text(encoding='utf8'))
            leases = data.get('leases') if isinstance(data, dict) else None
            if isinstance(leases, dict):
                for ep, val in leases.items():
                    if not isinstance(val, dict):
                        continue
                    clean_ep = str(ep or val.get('endpoint') or '').strip()
                    clean_rid = str(val.get('runtime_id') or '').strip()
                    if clean_ep:
                        endpoints[clean_ep] = dict(val)
                    if clean_rid:
                        runtime_ids[clean_rid] = dict(val)
        except Exception:
            pass
    return {'endpoints': endpoints, 'runtime_ids': runtime_ids}


def _is_explicitly_adopted(adopted_info, account, assignment, runtime_id):
    """Return True only when this exact runtime was explicitly adopted via ColabRuntimeRegistry or control."""
    if not adopted_info:
        return False
    ep = str(getattr(assignment, 'endpoint', '') or '').strip()
    if ep and ep in adopted_info.get('endpoints', {}):
        lease = adopted_info['endpoints'][ep]
        lease_acc = str((lease or {}).get('account') or '').strip()
        if not lease_acc or lease_acc == account:
            return True
    if runtime_id and runtime_id in adopted_info.get('runtime_ids', {}):
        lease = adopted_info['runtime_ids'][runtime_id]
        lease_acc = str((lease or {}).get('account') or '').strip()
        if not lease_acc or lease_acc == account:
            return True
    return False


def _is_previous_deployment_active(session_obj, proxy, marker_value):
    """Return True if an existing ai-workbench deployment on a warm runtime appears still active."""
    prev_remote = str((marker_value or {}).get('remote_root') or '').strip()
    prev_dep = str((marker_value or {}).get('deployment_id') or '').strip()
    if not prev_remote:
        return False
    prev_rel = prev_remote.removeprefix('/content/').strip('/')
    if not prev_rel:
        return False
    receipt = _read_contents_json(session_obj, proxy, f'{prev_rel}/workbench-stop-receipt.json', timeout=15)
    if isinstance(receipt, dict) and receipt.get('model_stopped') is True:
        if not prev_dep or receipt.get('deployment_id') == prev_dep:
            return False
    status = _read_contents_json(session_obj, proxy, f'{prev_rel}/status.json', timeout=15)
    if not isinstance(status, dict):
        return False
    stage = str(status.get('stage') or '').strip().lower()
    if not stage or stage in {'failed', 'stopped'}:
        return False
    return True


def _build_launch_script(remote, source, artifacts_src, hub_tokens_json, port, api_key, alias, min_mib):
    """Build remote launch script that atomically clears stale stop/status/tunnel artifacts before starting setup.py."""
    prefix = (
        "from pathlib import Path\n"
        "import json,os,subprocess,sys,time,requests\n"
        "root=Path(" + repr(remote) + ");root.mkdir(parents=True,exist_ok=True)\n"
    )
    body = """active=False
pidfile=root/'setup.pid'
if pidfile.exists():
 try:
  pid=int(pidfile.read_text());active=str(root/'setup.py').encode() in (Path('/proc')/str(pid)/'cmdline').read_bytes()
 except (OSError,ValueError):pass
ready=False
try:
 r=requests.get(BASE+'/v1/models',headers={'Authorization':'Bearer '+KEY},timeout=2)
 ready=r.ok and ALIAS in [m['id'] for m in r.json().get('data',[])] and (root/'cf_url.txt').exists()
except requests.RequestException:pass
changed=(root/'setup.py').exists() and (root/'setup.py').read_text(encoding='utf8')!=SOURCE
if changed and not active:ready=False
if not active and not ready:
 check=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
 if int(check.stdout.strip().splitlines()[0])<MIN_MIB:raise RuntimeError('Colab空闲显存不足；其他服务保持运行，请先检查原运行时。')
 import socket
 with socket.socket() as probe:
  if probe.connect_ex(('127.0.0.1',PORT))==0:raise RuntimeError('Selected model port is occupied; existing service preserved')
 for stale_name in ('workbench-stop-receipt.json','cf_url.txt','cf_url.tmp','status.json','status.tmp'):
  try:
   (root/stale_name).unlink(missing_ok=True)
  except OSError:
   pass
 if ARTIFACTS_SRC:
  (root/'model_artifacts.py').write_text(ARTIFACTS_SRC,encoding='utf8')
 if HUB_TOKENS_JSON:
  tp=root/'.hub-tokens.json'
  tp.write_text(HUB_TOKENS_JSON,encoding='utf8')
  tp.chmod(0o600)
 (root/'setup.py').write_text(SOURCE,encoding='utf8')
 if (root/'setup.log').exists():
  import shutil
  shutil.copy2(root/'setup.log',root/('setup-before-'+str(time.time_ns())+'.log'))
 with (root/'setup.log').open('wb') as log:
  p=subprocess.Popen([sys.executable,'-u',str(root/'setup.py')],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 pidfile.write_text(str(p.pid))
print('WORKBENCH_SETUP_SUBMITTED')
"""
    return (
        prefix
        + 'SOURCE=' + repr(source)
        + '\nARTIFACTS_SRC=' + repr(artifacts_src)
        + '\nHUB_TOKENS_JSON=' + repr(hub_tokens_json)
        + '\nBASE=' + repr('http://127.0.0.1:' + str(port))
        + '\nKEY=' + repr(api_key)
        + '\nALIAS=' + repr(alias)
        + '\nPORT=' + str(port)
        + '\nMIN_MIB=' + str(min_mib) + '\n'
        + body
    )


def main(control_file):
    control = json.loads(Path(control_file).read_text(encoding='utf8'))
    root = Path(control['replica_root']).resolve()
    import model_catalog as catalog
    from compute.colab_runtime import resolve_colab_helpers
    settings, credentials, execute_script, is_owned_runtime = resolve_colab_helpers(root)
    from colab_cli.client import Accelerator, Client, Prod, Shape, Variant

    wb_cfg = {'workbench_root': control['workbench_root']} if control.get('workbench_root') else None
    selection = catalog.validate(control.get('selection', {'provider': 'colab-t4', 'model': 'deepseek9-q4', 'context': control['context']}), config=wb_cfg)
    provider = selection['provider']
    is_high_vram = provider == 'colab-a100'

    model = catalog.details(selection, config=wb_cfg)[2]
    remote = '/content/' + catalog.deployment(selection, config=wb_cfg)['relative'] if catalog.is_new(selection) else '/content/ai-workbench-9b-' + str(control['context'])
    deployment_id = provider + ':' + selection['model'] + ':' + str(selection['context'])

    force_account = control.get('force_account') or None
    disabled_accounts = control.get('disabled_accounts') or []
    try:
        min_ccu_floor = max(0.5, float(control.get('min_ccu_floor') or 0.5))
    except (TypeError, ValueError):
        min_ccu_floor = 0.5

    if is_high_vram:
        gpu_names = _filter_gpu_order(
            control.get('gpu_order'),
            model.get('min_vram_gib'),
            strict=bool(control.get('strict_gpu_order')),
        )
        target_accels = [getattr(Accelerator, n) for n in gpu_names if hasattr(Accelerator, n)]
        if not target_accels:
            target_accels = [getattr(Accelerator, n) for n in ('G4', 'A100', 'H100', 'L4') if hasattr(Accelerator, n)]
    else:
        gpu_names = ['T4']
        target_accels = [Accelerator.T4]

    candidate_accounts = _discover_accounts(
        settings,
        control.get('account'),
        is_high_vram,
        disabled_accounts=disabled_accounts,
        force_account=force_account,
    )
    if not candidate_accounts:
        if force_account:
            raise RuntimeError(f'指定的 Colab 账号配置 {force_account} 不存在，请先授权。')
        raise RuntimeError('没有可用的 Colab 已授权账号（请添加账号或检查是否已全部暂停调度）。')

    # Pre-flight all configured accounts: prefer reusable matching/owned/explicitly-adopted runtime,
    # NEVER implicitly take over an unmarked personal Colab Notebook.
    allow_cohost = bool(control.get('allow_cohost'))
    target_endpoint = str(control.get('target_colab_endpoint') or '').strip()
    port = catalog.deployment(selection, config=wb_cfg)['remote_port'] if catalog.is_new(selection) else 11434
    adopted_info = _load_adopted_leases(control)
    inspected_accounts = []
    chosen = None
    chosen_account = None
    client_session = None
    client = None
    reused_warm = False
    for cand_acc in candidate_accounts:
        try:
            _, cand_sess = credentials(cand_acc)
            cand_cli = Client(Prod(), cand_sess)
            cand_assigns = cand_cli.list_assignments()
            ccu_bal, elig_gpus = _fetch_account_ccu(cand_cli)
            inspected_accounts.append({
                'account': cand_acc,
                'session': cand_sess,
                'client': cand_cli,
                'assignments': cand_assigns,
                'ccu': ccu_bal,
                'eligible_gpus': elig_gpus,
            })
            # Check immediately if this account already has a matching owned or explicitly adopted runtime
            for assignment in cand_assigns:
                if target_endpoint and str(getattr(assignment, 'endpoint', '') or '').strip() != target_endpoint:
                    continue
                if not target_endpoint and getattr(assignment, 'accelerator', None) not in target_accels:
                    continue
                proxy = assignment.runtime_proxy_info
                marker = cand_sess.request(
                    'GET', proxy.url.rstrip('/') + '/api/contents/content/ai-workbench-owner.json',
                    params={'colab-runtime-proxy-token': proxy.token},
                    headers={'X-Colab-Runtime-Proxy-Token': proxy.token}, timeout=20,
                )
                marker_value = None
                if marker.status_code == 200:
                    try:
                        marker_value = marker.json().get('content')
                        marker_value = json.loads(marker_value) if isinstance(marker_value, str) else marker_value
                    except (ValueError, AttributeError):
                        marker_value = None
                runtime_id = hashlib.sha256(proxy.url.rstrip('/').encode()).hexdigest()
                existing_deps = (
                    dict(marker_value.get('deployments'))
                    if isinstance(marker_value, dict) and isinstance(marker_value.get('deployments'), dict)
                    else {}
                )
                marked = (
                    isinstance(marker_value, dict) and marker_value.get('project') == 'ai-workbench'
                    and marker_value.get('runtime_id') == runtime_id
                    and (
                        (marker_value.get('deployment_id') == deployment_id and marker_value.get('remote_root') == remote)
                        or (
                            isinstance(existing_deps.get(deployment_id), dict)
                            and existing_deps[deployment_id].get('remote_root') == remote
                        )
                    )
                )
                legacy_owned = is_owned_runtime(cand_sess, assignment)
                explicitly_adopted = _is_explicitly_adopted(adopted_info, cand_acc, assignment, runtime_id)
                if not (marked or legacy_owned or explicitly_adopted):
                    continue
                if not marked:
                    if marker.status_code not in (200, 404):
                        continue
                    if marker.status_code == 200:
                        if not isinstance(marker_value, dict) or marker_value.get('project') != 'ai-workbench':
                            print(f'跳过存在非本工具归属标记的 Colab 运行时（{cand_acc}），保留原状态。', flush=True)
                            continue
                        if marker_value.get('runtime_id') not in (None, runtime_id):
                            print(f'跳过 runtime_id 不匹配的 Colab 运行时（{cand_acc}），保留原状态。', flush=True)
                            continue
                        prev_active = (
                            marker_value.get('deployment_id') not in (None, deployment_id)
                            or marker_value.get('remote_root') not in (None, remote)
                        ) and _is_previous_deployment_active(cand_sess, proxy, marker_value)
                        if prev_active and not allow_cohost:
                            print(f'跳过仍有活跃部署运行中的 Colab 运行时（{cand_acc}），请先停止原模型后再切换。', flush=True)
                            continue
                        if prev_active and allow_cohost:
                            prev_dep = str(marker_value.get('deployment_id') or '').strip()
                            prev_root = str(marker_value.get('remote_root') or '').strip()
                            if prev_dep and prev_root and prev_dep not in existing_deps:
                                existing_deps[prev_dep] = {'remote_root': prev_root}
                            print(f'大显存热卡同卡共存模式：复用已有 Colab 运行时（{cand_acc}），以独立端口挂载新模型。', flush=True)
                    existing_deps[deployment_id] = {'remote_root': remote, 'remote_port': port}
                    ownership = {
                        'project': 'ai-workbench',
                        'deployment_id': deployment_id,
                        'runtime_id': runtime_id,
                        'remote_root': remote,
                        'deployments': existing_deps,
                    }
                    cand_sess.request(
                        'PUT', proxy.url.rstrip('/') + '/api/contents/content/ai-workbench-owner.json',
                        params={'colab-runtime-proxy-token': proxy.token},
                        headers={'X-Colab-Runtime-Proxy-Token': proxy.token}, timeout=20,
                        json={'type': 'file', 'format': 'text', 'content': json.dumps(ownership, separators=(',', ':'))},
                    ).raise_for_status()
                chosen = assignment
                chosen_account = cand_acc
                client_session = cand_sess
                client = cand_cli
                reused_warm = True
                break
            if chosen is not None:
                break
        except Exception as pre_err:
            print(f'跳过暂不可用账号 {cand_acc}（{type(pre_err).__name__}）…', flush=True)

    if not inspected_accounts:
        raise RuntimeError('所有已授权 Colab 账号均无法连接，请检查网络或代理设置。')

    def request(assignment, method, path, **kwargs):
        proxy = assignment.runtime_proxy_info
        return client_session.request(method, proxy.url.rstrip('/') + '/api/contents/content/' + path,
            params={'colab-runtime-proxy-token': proxy.token},
            headers={'X-Colab-Runtime-Proxy-Token': proxy.token}, timeout=25, **kwargs)

    if chosen is None:
        # Sort free accounts (no conflicting assignments) by highest CCU balance first
        free_accounts = [a for a in inspected_accounts if not a['assignments']]
        if not free_accounts:
            raise RuntimeError('所有已授权 Colab 账号均有其他运行中实例，未占用或释放它们。请先释放或添加空闲账号。')
        free_accounts = _select_free_accounts_order(free_accounts, is_high_vram)
        import os as _os
        _os.environ['COLAB_CLI_ASSIGN_RETRIES'] = '0'
        _os.environ['COLAB_CLI_RETRY_BACKOFF'] = '3'
        last_err = None
        skipped_ineligible = 0
        for acct_entry in free_accounts:
            cand_acc = acct_entry['account']
            cand_ccu = acct_entry['ccu']
            if is_high_vram and not force_account and isinstance(cand_ccu, float) and cand_ccu < min_ccu_floor:
                print(f'跳过低余额/免费账号 {cand_acc}（剩余 {cand_ccu:.2f} CCU < 安全底线 {min_ccu_floor:.1f}）…', flush=True)
                continue
            acct_accels, skipped_gpus = _filter_accels_for_account(target_accels, acct_entry.get('eligible_gpus'))
            if skipped_gpus:
                kept_names = '›'.join(getattr(a, 'name', str(a)) for a in acct_accels) or '无'
                print(
                    f'账号 {cand_acc} 当前订阅权限不含 {"/".join(skipped_gpus)}，已自动跳过，仅尝试 {kept_names}…',
                    flush=True,
                )
            if not acct_accels:
                skipped_ineligible += 1
                print(f'跳过账号 {cand_acc}（权限不支持所选卡型 {"/".join(gpu_names)}）…', flush=True)
                continue
            client_session = acct_entry['session']
            client = acct_entry['client']
            chosen_account = cand_acc
            bal_note = f' · 剩余 {cand_ccu:.1f} CCU' if isinstance(cand_ccu, float) else ''
            print(f'使用 Colab 账号 {cand_acc}{bal_note} 尝试申请 GPU…', flush=True)
            if is_high_vram:
                high_ram = getattr(Shape, 'HIGH_RAM', Shape.STANDARD)
                hm_supported = {getattr(Accelerator, n, None) for n in ('A100', 'T4')}
                for acc in acct_accels:
                    # Google Colab only accepts shape=hm on A100/T4; H100/G4/L4 require Shape.STANDARD.
                    shapes = (high_ram, Shape.STANDARD) if acc in hm_supported else (Shape.STANDARD,)
                    for shp in shapes:
                        print(f'申请 Colab {acc} (shape={shp}, account={cand_acc})…', flush=True)
                        try:
                            chosen = client.assign(uuid.uuid4(), variant=Variant.GPU, accelerator=acc, shape=shp)
                            print(f'已成功分配 Colab {acc} 高显存运行时（{cand_acc}）。', flush=True)
                            break
                        except Exception as exc:
                            last_err = exc
                            code = getattr(exc, 'status_code', None) or getattr(getattr(exc, 'response', None), 'status_code', None)
                            print(f'申请 {acc} 未成功（{type(exc).__name__}{f" HTTP {code}" if code else ""}）…', flush=True)
                            if code == 429:
                                time.sleep(6)
                    if chosen is not None:
                        break
            else:
                try:
                    print(f'申请 Colab T4 运行时（account={cand_acc}）…', flush=True)
                    chosen = client.assign(uuid.uuid4(), variant=Variant.GPU, accelerator=Accelerator.T4)
                except Exception as exc:
                    last_err = exc
                    print(f'申请 T4 未成功（{type(exc).__name__}）…', flush=True)
            if chosen is not None:
                break
        if chosen is None:
            if skipped_ineligible > 0 and last_err is None:
                raise RuntimeError(
                    f'当前可用 Colab 账号权限均不支持所选卡型（{"/".join(gpu_names)}），'
                    '请在部署页改选账号支持的 GPU（如 A100 / L4）或切回智能轮询。'
                )
            raise RuntimeError(f'未能申请到 Colab GPU（已轮询 {len(free_accounts)} 个空闲账号）：{last_err}')
        proxy = chosen.runtime_proxy_info
        ownership = {
            'project': 'ai-workbench',
            'deployment_id': deployment_id,
            'runtime_id': hashlib.sha256(proxy.url.rstrip('/').encode()).hexdigest(),
            'remote_root': remote,
            'deployments': {deployment_id: {'remote_root': remote, 'remote_port': port}},
        }
        request(chosen, 'PUT', 'ai-workbench-owner.json', json={
            'type': 'file', 'format': 'text', 'content': json.dumps(ownership, separators=(',', ':'))}).raise_for_status()
        marker = request(chosen, 'GET', 'ai-workbench-owner.json')
        readback = marker.json().get('content') if marker.status_code == 200 else None
        readback = json.loads(readback) if isinstance(readback, str) else readback
        if readback != ownership:
            raise RuntimeError('新Colab运行时归属标记回读失败。')
    else:
        print(f'复用已确认归属的 Colab {getattr(chosen, "accelerator", "GPU")}（{chosen_account}），不释放其他运行时。', flush=True)
    account = chosen_account
    chosen_accel_name = str(getattr(getattr(chosen, 'accelerator', None), 'name', None) or getattr(chosen, 'accelerator', '') or '').upper()
    print(
        'WORKBENCH_GPU_ACQUIRED=' + json.dumps({
            'provider': provider,
            'account': account,
            'endpoint': getattr(chosen, 'endpoint', '') or '',
            'accelerator': chosen_accel_name,
            'reused': bool(reused_warm),
        }, ensure_ascii=False),
        flush=True,
    )

    connection_file = Path(control['connection_file'])
    value = json.loads(connection_file.read_text(encoding='utf8'))
    manifest = catalog.manifest(selection, config=wb_cfg)
    import runtime_versions
    llama_tag = runtime_versions.llama_tag(wb_cfg)
    hub_tokens = runtime_versions.load_hub_tokens(wb_cfg)
    has_tokens = bool(hub_tokens.get('hf_token') or hub_tokens.get('modelscope_token'))
    use_modern_worker = bool(
        is_high_vram
        or catalog.is_new(selection)
        or manifest.get('shards')
        or manifest.get('mmproj')
        or 'qwen4' in (manifest.get('repository', '') + ' ' + manifest.get('filename', '')).lower()
        or manifest.get('source_platform') == 'modelscope'
    )
    wb_root = Path(__file__).resolve().parent
    if use_modern_worker:
        source = modern_worker_source(
            (wb_root / 'colab_llama_worker.py').read_text(encoding='utf8'),
            remote, value['api_key'], control['context'], manifest, model['alias'], port,
            drive_cache=bool(control.get('drive_cache', True)),
            llama_tag=llama_tag,
            task=model.get('task', 'chat'),
        )
        artifacts_src = (wb_root / 'model_artifacts.py').read_text(encoding='utf8')
    else:
        source = deployment_source((root / '_colab_one_shot.py').read_text(encoding='utf8'), remote,
                                   value['api_key'], control['context'], manifest, model['alias'], port)
        artifacts_src = None
    proxy = chosen.runtime_proxy_info
    min_mib = 18000 if (is_high_vram and model['min_vram_gib'] > 22) else model['min_vram_gib'] * 1024
    launch = _build_launch_script(
        remote,
        source,
        artifacts_src,
        json.dumps(hub_tokens) if has_tokens else '',
        port,
        value['api_key'],
        model['alias'],
        min_mib,
    )
    try:
        execute_script(client_session, proxy.url, proxy.token, launch, timeout=90)
    except Exception as error:
        detail = str(error).replace(value['api_key'], '[redacted]').replace(proxy.token, '[redacted]')
        detail = re.sub(r'https?://\S+', '[remote URL]', detail)
        connection_file.with_name('colab-last-error.txt').write_text(detail, encoding='utf8')
        raise
    print('已提交或复用云端准备任务，取消等待不会销毁 Colab 运行时。', flush=True)
    rel_remote = remote.removeprefix('/content/').strip('/')
    last_status_sig = None
    consecutive_net_err = 0
    stall_timeout_sec = max(300.0, float(control.get('stall_timeout', 1800) or 1800))
    hard_deadline = time.monotonic() + max(stall_timeout_sec * 4.0, 14400.0)
    last_progress_at = time.monotonic()
    while (time.monotonic() - last_progress_at) < stall_timeout_sec and time.monotonic() < hard_deadline:
        try:
            raw_status = _read_contents_text(client_session, proxy, f'{rel_remote}/status.json', timeout=20)
            raw_url = _read_contents_text(client_session, proxy, f'{rel_remote}/cf_url.txt', timeout=15)
            status_data = json.loads(raw_status) if raw_status else {}
            if not isinstance(status_data, dict):
                status_data = {}
            url = (raw_url or status_data.get('url') or '').strip()
            failed = status_data.get('stage') == 'failed'
            if not failed and not url and not status_data.get('stage'):
                raw_log = _read_contents_text(client_session, proxy, f'{rel_remote}/setup.log', timeout=15) or ''
                if 'Traceback (most recent call last)' in raw_log[-1500:]:
                    failed = True
            consecutive_net_err = 0
        except Exception as poll_err:
            consecutive_net_err += 1
            if consecutive_net_err >= 10:
                raise
            print(f'Colab 状态轮询瞬断（第 {consecutive_net_err}/10 次，{type(poll_err).__name__}），6 秒后重连…', flush=True)
            time.sleep(6)
            continue

        state = {
            'url': url,
            'stage': status_data.get('stage', ''),
            'error': status_data.get('error', ''),
            'completed': status_data.get('completed'),
            'total': status_data.get('total'),
            'bytes_per_second': status_data.get('bytes_per_second'),
            'source': status_data.get('source', ''),
            'fallback_note': status_data.get('fallback_note', ''),
            'actual_context': status_data.get('actual_context'),
            'failed': bool(failed),
        }
        sig = (state['stage'], state['completed'], state['total'], state['fallback_note'])
        if state['stage'] and sig != last_status_sig:
            last_status_sig = sig
            last_progress_at = time.monotonic()
            print('WORKBENCH_STATUS=' + json.dumps(state, ensure_ascii=False), flush=True)
        elif isinstance(state.get('bytes_per_second'), (int, float)) and state['bytes_per_second'] > 0:
            last_progress_at = time.monotonic()
        if state['url']:
            actual_ctx = state.get('actual_context')
            effective_ctx = actual_ctx if isinstance(actual_ctx, int) and actual_ctx >= 4096 else control['context']
            value.update(
                base_url=state['url'].rstrip('/') + '/v1',
                context_length=effective_ctx,
                actual_context=effective_ctx,
                fallback_note=state.get('fallback_note') or '',
                remote_root=remote,
                remote_port=port,
                deployment_id=deployment_id,
                runtime_id=hashlib.sha256(proxy.url.rstrip('/').encode()).hexdigest(),
                colab_endpoint=getattr(chosen, 'endpoint', '') or '',
                colab_account=account,
                colab_accelerator=chosen_accel_name,
                engine='llama.cpp',
            )
            connection_file.write_text(json.dumps(value), encoding='utf8')
            print('Colab 模型已生成连接，交给工作台验证实际回答。', flush=True)
            return
        if state['failed']:
            err = state.get('error') or '云端 setup.log 已保留，请检查网络与显存'
            raise RuntimeError(f'Colab 模型准备失败：{err}')
        time.sleep(6)
    raise RuntimeError('Colab 准备仍未完成，保留运行时和进度，可再次准备。')


def _safe_colab_error(error):
    if type(error) is RuntimeError:
        return str(error)
    name = type(error).__name__
    status = getattr(error, 'status', None) or getattr(error, 'status_code', None)
    resp = getattr(error, 'response', None)
    if status is None and resp is not None:
        status = getattr(resp, 'status_code', None)
    raw = re.sub(r'https?://\S+', '[url]', str(error or ''))
    raw = re.sub(r'(?:token|key|bearer|cookie|secret)[=:\s]+\S+', '[redacted]', raw, flags=re.IGNORECASE)
    raw = ' '.join(raw.split())[:140]
    hint = ''
    if status in (403, 429) or 'quota' in raw.lower() or 'limit' in raw.lower() or 'unavailable' in raw.lower():
        hint = '（Colab 当前账号免费 GPU 额度受限或暂时无可用库存，请稍后重试或改用 Kaggle / Radeon / 魔搭）'
    code_part = f' HTTP {status}' if status else ''
    detail_part = f': {raw}' if raw and raw != name else ''
    return f'{name}{code_part}{detail_part}{hint}'


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as error:
        # Authentication errors and transport exceptions can contain runtime tokens.
        print('Colab 未完成：' + _safe_colab_error(error), flush=True)
        raise SystemExit(1)
