"""Stop only workbench-marked Colab services; retain unverified transient storage."""
import json
import hashlib
from pathlib import Path
import re
import sys


def stop_script(remote, port, deployment_id):
    return ('TARGET=' + repr(remote) + '\nPORT=' + str(int(port)) +
            '\nDEPLOYMENT=' + repr(deployment_id) + '\n') + r'''
from pathlib import Path
import json,os,signal,socket,time
for root in [Path(TARGET)]:
 pidfile=root/'setup.pid'
 receipt=root/'workbench-stop-receipt.json'
 active=False
 owned_pid=False
 root_b=str(root).encode('utf8')
 if pidfile.exists():
  try:
   pid=int(pidfile.read_text());cmd=Path('/proc')/str(pid)/'cmdline'
   owned_pid=pid>1 and cmd.exists() and str(root/'setup.py').encode() in cmd.read_bytes()
   active=owned_pid
   if active:os.kill(pid,signal.SIGTERM)
  except (OSError,ValueError):pass
 child_pids=[]
 for pn in ('tunnel_watchdog.pid','cloudflared.pid','server.pid'):
  pf=root/pn
  if pf.is_file():
   try:
    cpid=int(pf.read_text().strip())
    ccmd=Path('/proc')/str(cpid)/'cmdline'
    if cpid>1 and ccmd.exists() and root_b in ccmd.read_bytes():
     owned_pid=True
     child_pids.append(cpid)
   except (OSError,ValueError):pass
 with socket.socket() as probe:
  initially_running=probe.connect_ex(('127.0.0.1',PORT))==0
 if not active and not child_pids and not initially_running:
  try:
   prior=json.loads(receipt.read_text())
   if prior.get('deployment_id')==DEPLOYMENT and prior.get('model_stopped') is True:print('WORKBENCH_MODEL_ALREADY_STOPPED');raise SystemExit(0)
  except FileNotFoundError:pass
  raise RuntimeError('model is absent without matching stop evidence')
 if initially_running and not owned_pid:
  raise RuntimeError('model port is active without matching owned process')
 script=root/'setup.py'
 if active and script.exists():
  namespace={'__name__':'workbench_stop'}
  exec(compile(script.read_text(),'workbench-owned-setup','exec'),namespace)
  stop_fn=namespace.get('stop_runtime')
  if callable(stop_fn):
   stop_fn()
 for cpid in child_pids:
  try:os.kill(cpid,signal.SIGTERM)
  except OSError:pass
 deadline=time.monotonic()+5.0
 running=True
 while time.monotonic()<deadline:
  with socket.socket() as probe:
   running=probe.connect_ex(('127.0.0.1',PORT))==0
  if not running:break
  time.sleep(0.25)
 if running:raise RuntimeError('model service still responds')
 receipt.write_text(json.dumps({'deployment_id':DEPLOYMENT,'model_stopped':True}))
print('WORKBENCH_MODEL_STOPPED')
'''


def _fix_replica_proxy(settings_mod):
    wb_root = str(Path(__file__).resolve().parent)
    if wb_root not in sys.path:
        sys.path.insert(0, wb_root)
    from compute.proxy import fix_replica_proxy
    fix_replica_proxy(settings_mod)


def main(control_file):
    path = Path(control_file)
    control = json.loads(path.read_text(encoding='utf8'))
    root = Path(control['replica_root']).resolve()
    wb_root = str(Path(__file__).resolve().parent)
    if wb_root not in sys.path:
        sys.path.insert(0, wb_root)
    from compute.colab_runtime import resolve_colab_helpers
    settings, credentials, execute_script, _ = resolve_colab_helpers(root)
    from colab_cli.client import Client, Prod, Accelerator
    account = control.get('account') or settings.ACCOUNTS[0]
    if account not in settings.ACCOUNTS and not (Path(getattr(settings, 'CONFIG_DIR', root)) / account).is_file():
        raise RuntimeError('The selected Colab identity is not configured')
    _, client_session = credentials(account)
    client = Client(Prod(), client_session)
    assignments = client.list_assignments()
    result = {'state': 'unknown', 'gpu_running': None,
              'reason': 'No matching runtime ownership and stop evidence was found'}
    matched = False
    release_gpu = bool(control.get('release_gpu', False))
    provider = str(control.get('provider') or '')
    deployment_id = str(control.get('deployment_id') or '')
    if provider == 'colab-a100' or deployment_id.startswith('colab-a100:'):
        allowed_accels = {
            getattr(Accelerator, n) for n in ('G4', 'A100', 'H100', 'L4', 'T4') if hasattr(Accelerator, n)
        }
    else:
        allowed_accels = {
            getattr(Accelerator, n) for n in ('T4', 'L4', 'G4', 'A100', 'H100') if hasattr(Accelerator, n)
        }
    for assignment in assignments:
        acc = getattr(assignment, 'accelerator', None)
        if allowed_accels and acc not in allowed_accels:
            continue
        proxy = assignment.runtime_proxy_info
        response = client_session.get(proxy.url.rstrip('/') + '/api/contents/content/ai-workbench-owner.json',
            params={'colab-runtime-proxy-token': proxy.token},
            headers={'X-Colab-Runtime-Proxy-Token': proxy.token}, timeout=25)
        if response.status_code != 200:
            continue
        marker = response.json().get('content')
        marker = json.loads(marker) if isinstance(marker, str) else marker
        if not isinstance(marker, dict) or marker.get('project') != 'ai-workbench':
            continue
        remote = control.get('remote_root')
        deployment_id = control.get('deployment_id')
        runtime_id = control.get('runtime_id')
        current_runtime_id = hashlib.sha256(proxy.url.rstrip('/').encode()).hexdigest()
        deployments_map = marker.get('deployments') if isinstance(marker.get('deployments'), dict) else {}
        top_matches = marker.get('remote_root') == remote and marker.get('deployment_id') == deployment_id
        map_entry = deployments_map.get(deployment_id) if isinstance(deployments_map.get(deployment_id), dict) else None
        map_matches = bool(map_entry and map_entry.get('remote_root') == remote)
        if (not remote or not re.fullmatch(r'/content/ai-workbench-[a-z0-9-]+', remote)
                or not (top_matches or map_matches)
                or not runtime_id or marker.get('runtime_id') != runtime_id
                or runtime_id != current_runtime_id):
            continue
        matched = True
        source = stop_script(remote, control.get('remote_port', 0), deployment_id)
        text = execute_script(client_session, proxy.url, proxy.token, source, timeout=60)
        if 'WORKBENCH_MODEL_ALREADY_STOPPED' in text:
            stop_state = 'already_stopped'
        elif 'WORKBENCH_MODEL_STOPPED' not in text:
            raise RuntimeError('The Colab stop script did not confirm completion')
        else:
            stop_state = 'stopped'

        # Update co-hosted deployments ledger in ai-workbench-owner.json; NEVER unassign if sibling models remain.
        remaining_deps = {k: v for k, v in deployments_map.items() if k != deployment_id}
        if deployments_map:
            updated_marker = dict(marker)
            updated_marker['deployments'] = remaining_deps
            if remaining_deps:
                nxt_id, nxt_meta = next(iter(remaining_deps.items()))
                updated_marker['deployment_id'] = nxt_id
                if isinstance(nxt_meta, dict) and nxt_meta.get('remote_root'):
                    updated_marker['remote_root'] = nxt_meta['remote_root']
            try:
                client_session.request(
                    'PUT',
                    proxy.url.rstrip('/') + '/api/contents/content/ai-workbench-owner.json',
                    params={'colab-runtime-proxy-token': proxy.token},
                    headers={'X-Colab-Runtime-Proxy-Token': proxy.token},
                    timeout=20,
                    json={'type': 'file', 'format': 'text', 'content': json.dumps(updated_marker, separators=(',', ':'))},
                )
            except Exception:
                pass

        gpu_running = True
        if remaining_deps:
            release_gpu = False
            reason = f'Model process stopped; Colab GPU kept alive for {len(remaining_deps)} co-hosted model(s)'
        else:
            reason = (
                'Owned runtime and stopped model process were verified; Colab GPU session remains allocated'
                if stop_state == 'already_stopped'
                else 'Model process stop was confirmed; Colab GPU session remains allocated'
            )
        ep = getattr(assignment, 'endpoint', '') or ''
        if release_gpu and ep and hasattr(client, 'unassign'):
            try:
                client.unassign(ep)
                gpu_running = False
                reason = 'Model process stopped and Colab GPU runtime unassigned (CCU billing stopped)'
            except Exception as unassign_err:
                reason = f'Model stopped, but GPU unassign failed ({type(unassign_err).__name__}); please verify in Colab'

        result = {
            'state': stop_state,
            'gpu_running': gpu_running,
            'gpu_released': not gpu_running,
            'cohosted_remaining': len(remaining_deps),
            'reason': reason,
        }
        path.with_suffix('.result.json').write_text(json.dumps(result), encoding='utf8')
        print(
            'Colab GPU runtime unassigned; CCU billing stopped.'
            if not gpu_running
            else 'Colab model process stop checked; GPU session remains allocated.',
            flush=True,
        )
        return
    if not matched:
        result = {'state': 'unknown', 'gpu_running': None,
                  'reason': 'Runtime ownership or prior stop evidence could not be confirmed'}
    path.with_suffix('.result.json').write_text(json.dumps(result), encoding='utf8')
    print('Colab service stop checked; unrelated runtimes and transient files preserved.', flush=True)


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as error:
        detail = re.sub(r'https?://\S+', '[url]', str(error or ''))[:140]
        print(f'Colab shutdown requires attention: {type(error).__name__}: {detail}', flush=True)
        raise SystemExit(1)
