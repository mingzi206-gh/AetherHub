"""Standalone Colab A100 WebApp lifecycle runner (executed under colab-replica's .venv)."""
import hashlib
import json
from pathlib import Path
import socket
import sys
import time
import urllib.request
import uuid


def _proxy_alive(url):
    from urllib.parse import urlsplit

    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlsplit(url if '://' in url else 'http://' + url)
    host, port = parsed.hostname or '', parsed.port
    if host in {'127.0.0.1', 'localhost'} and port:
        try:
            with socket.create_connection((host, port), timeout=0.6):
                return True
        except Exception:
            return False
    return True


def _configure_replica_proxy(settings_mod):
    """If settings.PROXIES points to a dead local port (e.g. 12334), clear it or use an actually-listening proxy."""
    proxies = getattr(settings_mod, 'PROXIES', None)
    if isinstance(proxies, dict) and proxies:
        sample = next(iter(proxies.values()), '')
        if not _proxy_alive(sample):
            proxies.clear()
            sys_p = urllib.request.getproxies()
            active = sys_p.get('https') or sys_p.get('http')
            if _proxy_alive(active):
                proxies['http'] = active
                proxies['https'] = active


def _contents_request(session, assignment, method, path, **kwargs):
    proxy = assignment.runtime_proxy_info
    return session.request(
        method,
        proxy.url.rstrip('/') + '/api/contents/content/' + path.lstrip('/'),
        params={'colab-runtime-proxy-token': proxy.token},
        headers={'X-Colab-Runtime-Proxy-Token': proxy.token},
        timeout=30,
        **kwargs,
    )


def _read_owner_state(session, assignment):
    """Return ('ok', dict) | ('missing', None) | ('error', reason)."""
    try:
        resp = _contents_request(session, assignment, 'GET', 'ai-workbench-owner.json')
    except Exception as exc:
        return 'error', str(exc)
    if resp.status_code == 404:
        return 'missing', None
    if resp.status_code != 200:
        return 'error', f'HTTP {resp.status_code}'
    try:
        content = resp.json().get('content')
        parsed = json.loads(content) if isinstance(content, str) else content
        if isinstance(parsed, dict):
            return 'ok', parsed
        return 'error', 'invalid owner payload'
    except Exception as exc:
        return 'error', str(exc)


def _read_owner(session, assignment):
    state, data = _read_owner_state(session, assignment)
    return data if state == 'ok' else None


def _write_owner(session, assignment, deployment_id, remote_root):
    proxy = assignment.runtime_proxy_info
    runtime_id = hashlib.sha256(proxy.url.rstrip('/').encode()).hexdigest()
    ownership = {
        'project': 'ai-workbench',
        'deployment_id': deployment_id,
        'runtime_id': runtime_id,
        'remote_root': remote_root,
    }
    _contents_request(
        session,
        assignment,
        'PUT',
        'ai-workbench-owner.json',
        json={'type': 'file', 'format': 'text', 'content': json.dumps(ownership, separators=(',', ':'))},
    ).raise_for_status()
    return ownership


def _read_remote_json(session, assignment, rel_path):
    resp = _contents_request(session, assignment, 'GET', rel_path)
    if resp.status_code != 200:
        return {}
    try:
        content = resp.json().get('content')
        return json.loads(content) if isinstance(content, str) else (content or {})
    except Exception:
        return {}


def _deploy(control):
    replica_root = Path(control['replica_root']).resolve()
    from compute.colab_runtime import resolve_colab_helpers
    settings, credentials, execute_script, _ = resolve_colab_helpers(replica_root)
    from colab_cli.client import Accelerator, Client, Prod, Shape, Variant

    account = control.get('account')
    if not account:
        acc2 = Path(settings.CONFIG_DIR) / 'token.account2.json'
        account = 'token.account2.json' if acc2.is_file() else settings.ACCOUNTS[0]
    _, sess = credentials(account)
    client = Client(Prod(), sess)

    deployment_id = control['deployment_id']
    remote_root = control['remote_root']
    remote_rel = remote_root.removeprefix('/content/').strip('/')
    acc_list = control.get('accelerators') or [control.get('accelerator', 'A100')]

    assignments = client.list_assignments()
    chosen = None
    ownership = None
    acc_name = acc_list[0]
    allowed_accs = set(acc_list)
    for a in assignments:
        cand_acc = getattr(getattr(a, 'accelerator', None), 'name', '')
        if allowed_accs and cand_acc not in allowed_accs:
            continue
        state, owner = _read_owner_state(sess, a)
        if state == 'ok' and owner.get('project') == 'ai-workbench' and owner.get('deployment_id') == deployment_id:
            chosen = a
            ownership = owner
            acc_name = cand_acc
            print(f'复用已归属的 Colab {acc_name} 运行时（账号 {account}）。', flush=True)
            break

    if chosen is None and control.get('adopt_existing'):
        for a in assignments:
            cand_acc = getattr(getattr(a, 'accelerator', None), 'name', '')
            if allowed_accs and cand_acc not in allowed_accs:
                continue
            state, reason = _read_owner_state(sess, a)
            if state == 'missing':
                chosen = a
                acc_name = cand_acc
                print(f'检测到浏览器已连接的 Colab {acc_name} 运行时，自动接管并写入归属标记…', flush=True)
                ownership = _write_owner(sess, chosen, deployment_id, remote_root)
                break
            if state == 'error':
                print(f'跳过无法确认归属的 Colab {cand_acc} 运行时（{reason}），避免误接管。', flush=True)

    if chosen is None:
        import os as _os

        info = client.get_consumption_user_info()
        print(
            f'账号 {account} 当前余额 {getattr(info, "paid_compute_units_balance", "?")} CCU，按序尝试申请 {acc_list}…',
            flush=True,
        )
        _os.environ['COLAB_CLI_ASSIGN_RETRIES'] = '0'
        _os.environ['COLAB_CLI_RETRY_BACKOFF'] = '3'
        last_err = None
        for cand in acc_list:
            accelerator = getattr(Accelerator, cand, None)
            if accelerator is None:
                continue
            req_shape = Shape.HIGH_RAM if cand == 'T4' else None
            try:
                print(f'尝试申请 Colab {cand} 运行时…', flush=True)
                chosen = client.assign(uuid.uuid4(), variant=Variant.GPU, accelerator=accelerator, shape=req_shape)
                acc_name = cand
                break
            except Exception as exc:
                print(f'Colab {cand} 暂不可用：{exc}', flush=True)
                last_err = exc
        if chosen is None:
            raise RuntimeError(f'未能申请到可用 GPU（尝试了 {acc_list}）：{last_err}')
        if not getattr(chosen, 'runtime_proxy_info', None):
            for a in client.list_assignments():
                if getattr(getattr(a, 'accelerator', None), 'name', None) == acc_name:
                    chosen = a
                    break
        ownership = _write_owner(sess, chosen, deployment_id, remote_root)

    proxy = chosen.runtime_proxy_info
    # Check GPU & disk on VM
    probe_out = execute_script(
        sess,
        proxy.url,
        proxy.token,
        "import shutil, subprocess\n"
        "gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'], text=True).strip()\n"
        "df = shutil.disk_usage('/content')\n"
        "import psutil\n"
        "ram = round(psutil.virtual_memory().total / (1024**3), 1)\n"
        "print(f'COLAB_VM: GPU={gpu} | RAM={ram} GiB | DISK_FREE={df.free/(1024**3):.1f} GiB', flush=True)\n",
        'probe_vm.py',
        timeout=60,
    )
    print(probe_out.strip(), flush=True)

    # Ensure remote directory exists and upload setup_worker.py
    worker_src = Path(control['worker_script']).read_text(encoding='utf8')
    launch_code = (
        f'REMOTE_ROOT = {repr(remote_root)}\n'
        f'WORKER_SRC = {repr(worker_src)}\n'
        + r"""
import json, pathlib, subprocess, sys, time
root = pathlib.Path(REMOTE_ROOT)
root.mkdir(parents=True, exist_ok=True)
script = root / 'setup_worker.py'
script.write_text(WORKER_SRC, encoding='utf8')
pid_file = root / 'worker.pid'
active = False
if pid_file.exists():
    raw = pid_file.read_text(encoding='utf8').strip()
    if raw.isdigit() and (pathlib.Path('/proc') / raw / 'cmdline').exists():
        try:
            active = b'setup_worker.py' in (pathlib.Path('/proc') / raw / 'cmdline').read_bytes()
        except OSError:
            active = False
if not active:
    (root / 'status.json').write_text(json.dumps({'stage': 'starting', 'updated_at': time.time()}), encoding='utf8')
    with (root / 'worker.log').open('ab') as log:
        proc = subprocess.Popen(
            [sys.executable, '-u', str(script)],
            cwd=str(root),
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pid_file.write_text(str(proc.pid), encoding='utf8')
    print(f'WORKER_PID={proc.pid}', flush=True)
else:
    print(f'WORKER_REUSED={pid_file.read_text().strip()}', flush=True)
"""
    )
    execute_script(sess, proxy.url, proxy.token, launch_code, 'launch_h3_comfy.py', timeout=90)

    # Poll status.json via Contents API (progress-aware stall timeout instead of blind wall-clock)
    last_msg = None
    last_sig = None
    stall_timeout = max(300.0, float(control.get('timeout', 2400) or 2400))
    hard_deadline = time.monotonic() + max(stall_timeout * 3.0, 14400.0)
    last_progress = time.monotonic()
    while (time.monotonic() - last_progress) < stall_timeout and time.monotonic() < hard_deadline:
        st = _read_remote_json(sess, chosen, f'{remote_rel}/status.json')
        stage = st.get('stage')
        detail = st.get('detail') or ''
        bps = st.get('bytes_per_second')
        speed_txt = f' · {bps / (1024*1024):.1f} MB/s' if isinstance(bps, int) and bps > 0 else ''
        msg = f'[{stage}] {detail}{speed_txt}'
        sig = (stage, detail, st.get('completed'), st.get('completed_bytes'), st.get('updated_at'))
        if sig != last_sig and stage:
            last_sig = sig
            last_progress = time.monotonic()
        elif isinstance(bps, (int, float)) and bps > 0:
            last_progress = time.monotonic()
        if msg != last_msg and stage:
            print('PROGRESS:', msg, flush=True)
            last_msg = msg
        if stage == 'ready' and st.get('cf_url'):
            result = {
                'ok': True,
                'ui_url': st['cf_url'],
                'bridge_base': st['cf_url'],
                'endpoint': getattr(chosen, 'endpoint', None),
                'runtime_id': ownership.get('runtime_id'),
                'accelerator': acc_name,
            }
            Path(control['result_file']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
            return
        if stage == 'failed':
            raise RuntimeError('Colab 远端部署失败：' + str(st.get('error', '请检查 worker.log')))
        time.sleep(5)
    raise RuntimeError('等待 Colab 部署超时')


def _stop(control):
    replica_root = Path(control['replica_root']).resolve()
    from compute.colab_runtime import resolve_colab_helpers
    settings, credentials, _, _ = resolve_colab_helpers(replica_root)
    from colab_cli.client import Client, Prod

    account = control.get('account')
    if not account:
        acc2 = Path(settings.CONFIG_DIR) / 'token.account2.json'
        account = 'token.account2.json' if acc2.is_file() else settings.ACCOUNTS[0]
    _, sess = credentials(account)
    client = Client(Prod(), sess)
    deployment_id = control['deployment_id']
    target_runtime_id = control.get('runtime_id')

    released = []
    for a in client.list_assignments():
        owner = _read_owner(sess, a)
        if not isinstance(owner, dict) or owner.get('project') != 'ai-workbench':
            continue
        if owner.get('deployment_id') != deployment_id:
            continue
        if target_runtime_id and owner.get('runtime_id') != target_runtime_id:
            continue
        endpoint = getattr(a, 'endpoint', None)
        if endpoint:
            client.unassign(endpoint)
            released.append(endpoint)
    result = {'ok': True, 'released': released, 'gpu_running': False}
    Path(control['result_file']).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print('COLAB_RELEASED:', released, flush=True)


def main():
    action = sys.argv[1]
    control = json.loads(Path(sys.argv[2]).read_text(encoding='utf8'))
    if action == 'deploy':
        _deploy(control)
    elif action == 'stop':
        _stop(control)
    else:
        raise SystemExit(f'Unknown action: {action}')


if __name__ == '__main__':
    main()
