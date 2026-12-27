"""Universal detached cloud task runner with aria2c resumable prefetch and heartbeat polling.

Eliminates the 30-second silent disconnect trap of synchronous `colab exec` / SSH foreground calls:
1. Upload tiny self-contained runner + task payload over short HTTP/SSH (<5s).
2. Bootstrap detached `start_new_session=True` process (<10s) and return `task_id` immediately.
3. Remote runner writes atomic `status.json` every 10s (heartbeat + download bytes + exit code)
   and streams output to `task.log`.
4. Client polls `status.json` + compact `task.log` tail via short HTTP GET / SSH reads (<2s).
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import threading
import time
from urllib.parse import urlsplit

from compute import colab as compute_colab
from gateway import Attention, atomic_json

ROOT = Path(__file__).resolve().parent.parent
_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

TASK_ID_RE = re.compile(r'^[a-z0-9_-]{4,40}$')
SAFE_FILENAME_RE = re.compile(r'^[a-zA-Z0-9._-]{1,180}$')
ACTIVE_STAGES = frozenset({'submitted', 'starting', 'downloading', 'running'})
ALLOWED_INJECT_TOKENS = frozenset({'hf', 'modelscope'})

# Self-contained stdlib-only remote runner executed detached on Colab or Linux SSH GPU hosts.
REMOTE_TASK_RUNNER_PY = r'''#!/usr/bin/env python3
"""AetherHub detached remote task runner (aria2c prefetch + hardware telemetry + atomic artifacts + 10s heartbeat)."""
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request

TASK_DIR = Path(__file__).resolve().parent
PAYLOAD_PATH = TASK_DIR / 'payload.json'
STATUS_PATH = TASK_DIR / 'status.json'
PROGRESS_PATH = TASK_DIR / 'progress.json'
LOG_PATH = TASK_DIR / 'task.log'
PID_PATH = TASK_DIR / 'task.pid'
DRIVE_CACHE_ROOT = Path('/content/drive/MyDrive/AetherHubCache/downloads')

_STATUS_LOCK = threading.Lock()
_STOP_HB = threading.Event()
_ARTIFACT_CFG = {'dir': '', 'glob': '*'}
_STATE = {
    'task_id': '',
    'stage': 'starting',
    'pid': os.getpid(),
    'child_pid': None,
    'started_at': time.time(),
    'updated_at': time.time(),
    'heartbeat_at': time.time(),
    'finished_at': None,
    'exit_code': None,
    'log_bytes': 0,
    'downloads': [],
    'hardware': {},
    'progress': None,
    'artifacts': [],
    'error': '',
}


def _probe_hardware():
    gpu_name = ''
    vram_gb = 0
    ram_gb = 0
    try:
        meminfo = Path('/proc/meminfo')
        if meminfo.is_file():
            for ln in meminfo.read_text(encoding='utf8', errors='ignore').splitlines():
                if ln.startswith('MemTotal:'):
                    kb = int(ln.split()[1])
                    ram_gb = max(1, int(round(kb / (1024 * 1024))))
                    break
    except Exception:
        pass
    try:
        if shutil.which('nvidia-smi'):
            out = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                text=True,
                timeout=8,
            ).strip().splitlines()
            if out:
                parts = [p.strip() for p in out[0].split(',')]
                gpu_name = parts[0] if parts else ''
                total_mb = sum(int(float(ln.split(',')[1].strip())) for ln in out if ',' in ln)
                vram_gb = max(0, int(round(total_mb / 1024.0)))
    except Exception:
        pass
    if vram_gb >= 75:
        tier = 'bf16_full'
    elif vram_gb >= 36:
        tier = 'bf16_offload'
    elif vram_gb >= 20:
        tier = 'fp8_layerwise'
    else:
        tier = 'low_vram'
    return {
        'gpu_name': gpu_name,
        'vram_gb': vram_gb,
        'ram_gb': ram_gb,
        'precision_tier': tier,
    }


def _scan_artifacts(*, final_pass=False):
    art_dir_raw = str(_ARTIFACT_CFG.get('dir') or '').strip()
    if not art_dir_raw:
        return []
    art_dir = Path(art_dir_raw).expanduser()
    if not art_dir.is_dir():
        return []
    pattern = str(_ARTIFACT_CFG.get('glob') or '*').strip() or '*'
    now = time.time()
    out = []
    try:
        for p in sorted(art_dir.rglob('*')):
            if not p.is_file():
                continue
            name = p.name
            if name.startswith('.') or name.endswith(('.part', '.tmp', '.incomplete')):
                continue
            rel = p.relative_to(art_dir).as_posix()
            if not (fnmatch.fnmatch(name, pattern) or fnmatch.fnmatch(rel, pattern)):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size <= 0:
                continue
            # Skip actively written files during live run unless on final pass
            if not final_pass and (now - st.st_mtime) < 2.0:
                continue
            out.append({
                'rel_path': rel,
                'remote_path': str(p),
                'size_bytes': int(st.st_size),
                'mtime': round(float(st.st_mtime), 2),
                'ready': True,
            })
            if len(out) >= 200:
                break
    except Exception:
        pass
    return out


def _read_progress():
    if not PROGRESS_PATH.is_file():
        return None
    try:
        data = json.loads(PROGRESS_PATH.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_status(*, final_pass=False, **updates):
    with _STATUS_LOCK:
        now = time.time()
        _STATE.update(updates)
        _STATE['updated_at'] = round(now, 2)
        _STATE['heartbeat_at'] = round(now, 2)
        try:
            _STATE['log_bytes'] = LOG_PATH.stat().st_size if LOG_PATH.is_file() else 0
        except OSError:
            pass
        prog = _read_progress()
        if prog is not None:
            _STATE['progress'] = prog
        if _ARTIFACT_CFG.get('dir'):
            _STATE['artifacts'] = _scan_artifacts(final_pass=final_pass)
        tmp = STATUS_PATH.with_suffix('.json.tmp')
        tmp.write_text(json.dumps(_STATE, ensure_ascii=False, indent=2), encoding='utf8')
        tmp.replace(STATUS_PATH)


def _heartbeat_loop():
    while not _STOP_HB.wait(10.0):
        _write_status()


def _log(msg):
    ts = time.strftime('%H:%M:%S')
    line = f'[{ts}] [aetherhub-task] {msg}\n'
    with LOG_PATH.open('a', encoding='utf8', errors='replace') as fh:
        fh.write(line)
        fh.flush()


def _ensure_aria2c():
    if shutil.which('aria2c'):
        return shutil.which('aria2c')
    if shutil.which('apt-get'):
        _log('aria2c not found; installing via apt-get...')
        try:
            subprocess.run(['apt-get', 'update', '-qq'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'aria2'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        except Exception as exc:
            _log(f'apt-get aria2 install skipped ({type(exc).__name__}); falling back to Python streaming.')
    return shutil.which('aria2c')


def _download_with_urllib(url, dest_path, headers, item_state):
    part_path = dest_path.with_name(dest_path.name + '.part')
    existing = part_path.stat().st_size if part_path.is_file() else 0
    req_headers = dict(headers or {})
    if existing > 0:
        req_headers['Range'] = f'bytes={existing}-'
    req = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, 'status', 200)
        mode = 'ab' if (existing > 0 and status == 206) else 'wb'
        downloaded = existing if mode == 'ab' else 0
        total_hdr = resp.headers.get('Content-Length')
        total = (int(total_hdr) + downloaded) if (total_hdr and total_hdr.isdigit()) else None
        last_flush = time.monotonic()
        with part_path.open(mode) as out_fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out_fh.write(chunk)
                downloaded += len(chunk)
                if time.monotonic() - last_flush >= 5.0:
                    item_state['downloaded_bytes'] = downloaded
                    if total:
                        item_state['total_bytes'] = total
                    _write_status()
                    last_flush = time.monotonic()
        item_state['downloaded_bytes'] = downloaded
        if total:
            item_state['total_bytes'] = total
    part_path.replace(dest_path)


def _run_downloads(downloads, workdir, use_drive_cache):
    if not downloads:
        return
    aria2 = _ensure_aria2c()
    drive_ok = bool(use_drive_cache and Path('/content/drive/MyDrive').is_dir())
    if drive_ok:
        try:
            DRIVE_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
        except OSError:
            drive_ok = False

    dl_states = []
    for raw in downloads:
        url = str(raw.get('url') or '').strip()
        filename = str(raw.get('filename') or '').strip()
        dest_raw = str(raw.get('dest') or '').strip()
        if dest_raw:
            dest_path = Path(dest_raw)
            if not dest_path.is_absolute():
                dest_path = workdir / dest_path
            if not filename:
                filename = dest_path.name
        else:
            if not filename:
                filename = Path(url.split('?', 1)[0]).name or 'download.bin'
            dest_path = workdir / filename
        dl_states.append({
            'filename': filename,
            'dest': str(dest_path),
            'status': 'pending',
            'cached': False,
            'downloaded_bytes': 0,
        })
    _write_status(stage='downloading', downloads=dl_states)

    for idx, raw in enumerate(downloads):
        url = str(raw.get('url') or '').strip()
        headers = raw.get('headers') if isinstance(raw.get('headers'), dict) else {}
        item_state = dl_states[idx]
        dest_path = Path(item_state['dest'])
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        cache_key = hashlib.sha256(url.encode('utf8')).hexdigest()[:16] + '_' + dest_path.name
        cache_path = (DRIVE_CACHE_ROOT / cache_key) if drive_ok else None

        if dest_path.is_file() and dest_path.stat().st_size > 0:
            item_state['status'] = 'done'
            item_state['cached'] = True
            item_state['downloaded_bytes'] = dest_path.stat().st_size
            _log(f'Reuse existing file: {dest_path} ({item_state["downloaded_bytes"]} bytes)')
            _write_status(downloads=dl_states)
            continue

        if cache_path is not None and cache_path.is_file() and cache_path.stat().st_size > 0:
            _log(f'Restoring from Drive cache: {cache_path.name} -> {dest_path}')
            try:
                os.symlink(str(cache_path), str(dest_path))
            except OSError:
                shutil.copy2(str(cache_path), str(dest_path))
            item_state['status'] = 'done'
            item_state['cached'] = True
            item_state['downloaded_bytes'] = cache_path.stat().st_size
            _write_status(downloads=dl_states)
            continue

        item_state['status'] = 'downloading'
        _write_status(downloads=dl_states)
        _log(f'Downloading {dest_path.name} ({ "aria2c -x16 -s16" if aria2 else "urllib" })...')

        if aria2:
            cmd = [
                aria2,
                '-c',
                '-x', '16',
                '-s', '16',
                '-k', '1M',
                '--file-allocation=none',
                '--auto-file-renaming=false',
                '--allow-overwrite=true',
                '--max-tries=5',
                '--retry-wait=2',
                '--connect-timeout=15',
                '--timeout=60',
                '--console-log-level=warn',
                '--summary-interval=10',
                '-d', str(dest_path.parent),
                '-o', dest_path.name,
            ]
            for hk, hv in headers.items():
                cmd.extend(['--header', f'{hk}: {hv}'])
            cmd.append(url)
            with LOG_PATH.open('ab') as log_fh:
                proc = subprocess.Popen(cmd, stdout=log_fh, stderr=log_fh, stdin=subprocess.DEVNULL)
                _write_status(child_pid=proc.pid)
                rc = proc.wait()
            if rc != 0:
                item_state['status'] = 'failed'
                _write_status(downloads=dl_states)
                raise RuntimeError(f'aria2c failed (exit {rc}) for {dest_path.name}')
        else:
            _download_with_urllib(url, dest_path, headers, item_state)

        size_bytes = dest_path.stat().st_size if dest_path.is_file() else 0
        item_state['downloaded_bytes'] = size_bytes
        item_state['status'] = 'done'
        _log(f'Downloaded {dest_path.name} ({size_bytes} bytes)')
        if cache_path is not None and size_bytes > 0 and not cache_path.exists():
            try:
                tmp_cache = cache_path.with_name(cache_path.name + '.tmp')
                shutil.copy2(str(dest_path), str(tmp_cache))
                tmp_cache.replace(cache_path)
                _log(f'Cached {dest_path.name} to Google Drive')
            except Exception as exc:
                _log(f'Drive cache save skipped ({type(exc).__name__})')
        _write_status(downloads=dl_states, child_pid=None)


def main():
    payload = json.loads(PAYLOAD_PATH.read_text(encoding='utf8'))
    # Scrub sensitive env & download auth headers from payload.json immediately after loading into memory
    try:
        sanitized = dict(payload)
        if isinstance(sanitized.get('env'), dict):
            sanitized['env'] = {k: '[REDACTED]' for k in sanitized['env'].keys()}
        if isinstance(sanitized.get('downloads'), list):
            sanitized['downloads'] = [
                {k: v for k, v in d.items() if k != 'headers'} if isinstance(d, dict) else d
                for d in sanitized['downloads']
            ]
        PAYLOAD_PATH.write_text(json.dumps(sanitized, ensure_ascii=False), encoding='utf8')
    except OSError:
        pass

    task_id = str(payload.get('task_id') or TASK_DIR.name)
    _STATE['task_id'] = task_id
    workdir = Path(str(payload.get('workdir') or '/content')).expanduser()
    workdir.mkdir(parents=True, exist_ok=True)
    art_dir_raw = str(payload.get('artifact_dir') or '').strip()
    if art_dir_raw:
        art_p = Path(art_dir_raw)
        if not art_p.is_absolute():
            art_p = workdir / art_p
        art_p.mkdir(parents=True, exist_ok=True)
        _ARTIFACT_CFG['dir'] = str(art_p)
        _ARTIFACT_CFG['glob'] = str(payload.get('artifact_glob') or '*').strip() or '*'

    hw = _probe_hardware()
    PID_PATH.write_text(str(os.getpid()), encoding='utf8')
    _write_status(stage='starting', pid=os.getpid(), hardware=hw)

    hb = threading.Thread(target=_heartbeat_loop, daemon=True)
    hb.start()
    try:
        downloads = payload.get('downloads') or []
        use_drive_cache = bool(payload.get('use_drive_cache', True))
        if downloads:
            _run_downloads(downloads, workdir, use_drive_cache)

        command = str(payload.get('command') or '').strip()
        script = str(payload.get('script') or '')
        env = dict(os.environ)
        env['PYTHONUNBUFFERED'] = '1'
        env['AETHERHUB_GPU_NAME'] = str(hw.get('gpu_name') or '')
        env['AETHERHUB_VRAM_GB'] = str(hw.get('vram_gb') or 0)
        env['AETHERHUB_RAM_GB'] = str(hw.get('ram_gb') or 0)
        env['AETHERHUB_PRECISION_TIER'] = str(hw.get('precision_tier') or 'low_vram')
        env['AETHERHUB_PROGRESS_FILE'] = str(PROGRESS_PATH)
        if _ARTIFACT_CFG.get('dir'):
            env['AETHERHUB_ARTIFACT_DIR'] = _ARTIFACT_CFG['dir']
        for ek, ev in (payload.get('env') or {}).items():
            env[str(ek)] = str(ev)

        exit_code = 0
        if script.strip():
            script_path = TASK_DIR / 'user_script.py'
            script_path.write_text(script, encoding='utf8')
            _write_status(stage='running')
            _log(f'Running Python script in {workdir} (tier={hw["precision_tier"]}, vram={hw["vram_gb"]}GB)')
            with LOG_PATH.open('ab') as log_fh:
                proc = subprocess.Popen(
                    [sys.executable, '-u', str(script_path)],
                    cwd=str(workdir),
                    env=env,
                    stdout=log_fh,
                    stderr=log_fh,
                    stdin=subprocess.DEVNULL,
                )
                _write_status(child_pid=proc.pid)
                exit_code = proc.wait()
        elif command:
            _write_status(stage='running')
            _log(f'Running command in {workdir} (tier={hw["precision_tier"]}, vram={hw["vram_gb"]}GB): {command[:200]}')
            shell_cmd = ['bash', '-lc', command] if shutil.which('bash') else [command]
            use_shell = not shutil.which('bash')
            with LOG_PATH.open('ab') as log_fh:
                proc = subprocess.Popen(
                    shell_cmd,
                    cwd=str(workdir),
                    env=env,
                    stdout=log_fh,
                    stderr=log_fh,
                    stdin=subprocess.DEVNULL,
                    shell=use_shell,
                )
                _write_status(child_pid=proc.pid)
                exit_code = proc.wait()
        else:
            _log('Download-only task completed.')

        stage = 'completed' if exit_code == 0 else 'failed'
        err_msg = '' if exit_code == 0 else f'Process exited with status {exit_code}'
        _log(f'Task finished: stage={stage}, exit_code={exit_code}')
        _write_status(
            final_pass=True,
            stage=stage,
            exit_code=exit_code,
            child_pid=None,
            finished_at=round(time.time(), 2),
            error=err_msg,
        )
    except Exception as exc:
        _log(f'Task error: {type(exc).__name__}: {exc}')
        _write_status(
            final_pass=True,
            stage='failed',
            exit_code=1,
            child_pid=None,
            finished_at=round(time.time(), 2),
            error=f'{type(exc).__name__}: {exc}',
        )
    finally:
        _STOP_HB.set()


if __name__ == '__main__':
    main()
'''


_COLAB_IO_SNIPPET = r"""
import base64, json, sys
replica_root, wb_root, op, account, endpoint, req_b64 = sys.argv[1:7]
req = json.loads(base64.b64decode(req_b64.encode('ascii')).decode('utf8'))
sys.path.insert(0, wb_root)
from compute.colab_runtime import resolve_colab_helpers
from colab_cli.client import Client, Prod

_, credentials, execute_script, _ = resolve_colab_helpers(replica_root)
_, sess = credentials(account)
with sess:
    cli = Client(Prod(), sess)
    assignments = cli.list_assignments()
    proxy = None
    for a in assignments:
        if getattr(a, 'endpoint', '') == endpoint:
            proxy = getattr(a, 'runtime_proxy_info', None)
            break
    if proxy is None or not getattr(proxy, 'url', None):
        print(json.dumps({'ok': False, 'gone': True, 'error': 'runtime_not_found'}))
        raise SystemExit(0)

    p_url = proxy.url.rstrip('/')
    p_tok = proxy.token
    hdrs = {'X-Colab-Runtime-Proxy-Token': p_tok}
    params = {'colab-runtime-proxy-token': p_tok}

    def _put_dir(rel_dir):
        parts = [p for p in rel_dir.strip('/').split('/') if p]
        cur = ''
        for part in parts:
            cur = f'{cur}/{part}' if cur else part
            sess.put(
                f'{p_url}/api/contents/content/{cur}',
                params=params,
                headers=hdrs,
                json={'type': 'directory'},
                timeout=15,
            )

    def _put_text(rel_path, content):
        r = sess.put(
            f'{p_url}/api/contents/content/{rel_path.lstrip("/")}',
            params=params,
            headers=hdrs,
            json={'type': 'file', 'format': 'text', 'content': content},
            timeout=25,
        )
        r.raise_for_status()

    def _get_text(rel_path):
        r = sess.get(
            f'{p_url}/api/contents/content/{rel_path.lstrip("/")}',
            params=params,
            headers=hdrs,
            timeout=15,
        )
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        content = data.get('content', '')
        if data.get('format') == 'base64' and isinstance(content, str):
            return base64.b64decode(content.encode('ascii')).decode('utf8', errors='replace')
        return str(content)

    if op == 'submit':
        rel_dir = str(req['rel_dir']).strip('/')
        _put_dir(rel_dir)
        _put_text(f'{rel_dir}/payload.json', req['payload_json'])
        _put_text(f'{rel_dir}/runner.py', req['runner_py'])
        remote_dir = '/content/' + rel_dir
        boot_code = (
            'import json, pathlib, subprocess, sys\n'
            f'd = pathlib.Path({repr(remote_dir)})\n'
            'log_fh = (d / "boot.log").open("ab")\n'
            'p = subprocess.Popen([sys.executable, "-u", str(d / "runner.py")], cwd=str(d), '
            'stdout=log_fh, stderr=log_fh, stdin=subprocess.DEVNULL, start_new_session=True)\n'
            'print(json.dumps({"pid": p.pid}))\n'
        )
        out = execute_script(sess, p_url, p_tok, boot_code, timeout=25, filename='<aetherhub-task-boot>')
        lines = [ln.strip() for ln in (out or '').splitlines() if ln.strip()]
        boot_info = json.loads(lines[-1]) if lines else {}
        print(json.dumps({'ok': True, 'pid': boot_info.get('pid')}))

    elif op == 'poll':
        rel_dir = str(req['rel_dir']).strip('/')
        st_raw = _get_text(f'{rel_dir}/status.json')
        log_raw = _get_text(f'{rel_dir}/task.log') or ''
        status_obj = json.loads(st_raw) if st_raw else {}
        tail_lines = max(1, min(int(req.get('tail_lines') or 40), 120))
        lines = log_raw.splitlines()
        log_tail = '\n'.join(lines[-tail_lines:])[-8000:]
        alive = None
        if req.get('check_pid') and status_obj.get('pid'):
            pid_int = int(status_obj['pid'])
            chk = (
                'import json, pathlib\n'
                f'print(json.dumps({{"alive": pathlib.Path("/proc/{pid_int}").exists()}}))\n'
            )
            try:
                out = execute_script(sess, p_url, p_tok, chk, timeout=12, filename='<aetherhub-task-ps>')
                ol = [ln.strip() for ln in (out or '').splitlines() if ln.strip()]
                alive = bool(json.loads(ol[-1]).get('alive')) if ol else None
            except Exception:
                alive = None
        print(json.dumps({
            'ok': True,
            'status': status_obj,
            'log_tail': log_tail,
            'total_log_lines': len(lines),
            'alive': alive,
        }, ensure_ascii=False))

    elif op == 'fetch_file':
        from pathlib import Path
        remote_path = str(req.get('remote_path') or '').strip()
        local_dest = Path(str(req.get('local_dest') or '').strip())
        rel = remote_path.lstrip('/')
        local_dest.parent.mkdir(parents=True, exist_ok=True)
        part = local_dest.with_name(local_dest.name + '.part')
        # Stream raw binary directly over Colab Jupyter /files/ endpoint (no base64 RAM bloat)
        r = sess.get(f'{p_url}/files/{rel}', params=params, headers=hdrs, stream=True, timeout=(15, 180))
        if r.status_code == 200:
            written = 0
            with part.open('wb') as fh:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
                        written += len(chunk)
            part.replace(local_dest)
            print(json.dumps({'ok': True, 'bytes': written, 'local_dest': str(local_dest)}))
        else:
            # Fallback to /api/contents/ if /files/ is unavailable
            r2 = sess.get(f'{p_url}/api/contents/{rel}', params={**params, 'format': 'base64'}, headers=hdrs, timeout=60)
            r2.raise_for_status()
            data = r2.json()
            raw = base64.b64decode(str(data.get('content') or '').encode('ascii'))
            part.write_bytes(raw)
            part.replace(local_dest)
            print(json.dumps({'ok': True, 'bytes': len(raw), 'local_dest': str(local_dest)}))

    elif op == 'cancel':
        pid = int(req.get('pid') or 0)
        child_pid = int(req.get('child_pid') or 0)
        rel_dir = str(req['rel_dir']).strip('/')
        kill_code = (
            'import json, os, pathlib, signal, time\n'
            f'pids = [p for p in ({pid}, {child_pid}) if p > 1]\n'
            'killed = []\n'
            'for p in pids:\n'
            '    try:\n'
            '        os.killpg(os.getpgid(p), signal.SIGTERM)\n'
            '        killed.append(p)\n'
            '    except OSError:\n'
            '        try:\n'
            '            os.kill(p, signal.SIGTERM)\n'
            '            killed.append(p)\n'
            '        except OSError:\n'
            '            pass\n'
            'time.sleep(0.6)\n'
            'for p in pids:\n'
            '    try:\n'
            '        os.killpg(os.getpgid(p), signal.SIGKILL)\n'
            '    except OSError:\n'
            '        pass\n'
            'print(json.dumps({"killed": killed}))\n'
        )
        out = execute_script(sess, p_url, p_tok, kill_code, timeout=18, filename='<aetherhub-task-cancel>')
        print(json.dumps({'ok': True, 'cancelled': True, 'raw': (out or '').strip()[:200]}))
    else:
        print(json.dumps({'ok': False, 'error': 'unknown_op'}))
"""


def _validate_downloads(downloads: list | None) -> list[dict]:
    if not downloads:
        return []
    if not isinstance(downloads, list) or len(downloads) > 32:
        raise Attention('downloads 必须为 1 至 32 项的列表。')
    cleaned = []
    for item in downloads:
        if isinstance(item, str):
            item = {'url': item}
        if not isinstance(item, dict):
            raise Attention('downloads 中的每一项都必须是对象或 URL 字符串。')
        url = str(item.get('url') or '').strip()
        parsed = urlsplit(url)
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc:
            raise Attention(f'无效的下载链接（仅支持 http/https）：{url[:120]}')
        entry: dict = {'url': url}
        if item.get('filename'):
            fname = str(item['filename']).strip()
            if not SAFE_FILENAME_RE.fullmatch(fname):
                raise Attention(f'无效的文件名：{fname!r}')
            entry['filename'] = fname
        if item.get('dest'):
            dest = str(item['dest']).strip()
            if '..' in Path(dest).parts:
                raise Attention(f'下载目标路径不允许包含上级目录遍历：{dest!r}')
            entry['dest'] = dest
        if isinstance(item.get('headers'), dict):
            entry['headers'] = {str(k): str(v) for k, v in item['headers'].items() if str(k).strip()}
        cleaned.append(entry)
    return cleaned


def _chmod_private(path: Path) -> None:
    if os.name != 'nt':
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


class CloudTaskManager:
    """Manages detached cloud background tasks (Colab & SSH) with persistent ledger and lease coordination."""

    def __init__(
        self,
        config: dict,
        root: Path | str | None = None,
        *,
        colab_registry=None,
        delivery=None,
        broadcast=None,
        colab_io_fn=None,
        ssh_run_fn=None,
        clock_fn=None,
    ):
        self.config = config
        self.root = Path(root or config.get('workbench_root') or ROOT).resolve()
        self.colab_registry = colab_registry
        self.delivery = delivery
        self.broadcast = broadcast or (lambda *a, **kw: None)
        self._colab_io_fn = colab_io_fn
        self._ssh_run_fn = ssh_run_fn
        self._clock = clock_fn or time.time
        self._lock = threading.RLock()
        self._store_path = self.root / 'private' / 'cloud-tasks.json'
        self._tasks: dict[str, dict] = {}
        self._load_store()

    def _load_store(self) -> None:
        if not self._store_path.is_file():
            return
        try:
            data = json.loads(self._store_path.read_text(encoding='utf8'))
            if isinstance(data, dict) and isinstance(data.get('tasks'), dict):
                self._tasks = {
                    str(tid): dict(val)
                    for tid, val in data['tasks'].items()
                    if isinstance(val, dict) and TASK_ID_RE.fullmatch(str(tid))
                }
        except Exception:
            self._tasks = {}

    def _save_store_locked(self) -> None:
        # Keep most recent 100 tasks bounded
        if len(self._tasks) > 100:
            ordered = sorted(self._tasks.items(), key=lambda kv: float(kv[1].get('created_at') or 0), reverse=True)
            self._tasks = dict(ordered[:100])
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self._store_path, {'version': 1, 'tasks': self._tasks})
        _chmod_private(self._store_path)

    def _colab_io(self, op: str, account: str, endpoint: str, req: dict) -> dict:
        if callable(self._colab_io_fn):
            return self._colab_io_fn(op, account, endpoint, req)
        venv_py, replica_root = compute_colab._replica_venv_python(self.config, root=ROOT)
        if not venv_py:
            raise Attention('未检测到 Google Colab 运行环境（需要 Python 3.12+ 并安装 `google-colab-cli`）。')
        req_b64 = base64.b64encode(json.dumps(req, ensure_ascii=False).encode('utf8')).decode('ascii')
        proc = subprocess.run(
            [
                str(venv_py), '-B', '-X', 'utf8', '-c', _COLAB_IO_SNIPPET,
                str(replica_root), str(ROOT.resolve()),
                op, account, endpoint, req_b64,
            ],
            capture_output=True,
            text=True,
            timeout=45,
            creationflags=_FLAGS,
        )
        lines = [ln.strip() for ln in (proc.stdout or '').splitlines() if ln.strip()]
        if not lines:
            err = (proc.stderr or '').strip()[:240]
            raise Attention(f'Colab 后台任务通信失败：{err or "无输出"}')
        try:
            res = json.loads(lines[-1])
        except ValueError as exc:
            raise Attention(f'Colab 后台任务返回格式异常：{lines[-1][:180]}') from exc
        if not res.get('ok'):
            raise Attention(f"Colab 后台任务失败：{res.get('error', 'unknown_error')}")
        return res

    def _ssh_exec(self, alias: str, python_code: str, *, timeout: int = 30) -> str:
        if callable(self._ssh_run_fn):
            return self._ssh_run_fn(alias, python_code, timeout=timeout)
        import ssh_compute
        return ssh_compute.remote(alias, python_code, timeout=timeout)

    def active_colab_endpoints(self) -> set[str]:
        with self._lock:
            return {
                str(t['endpoint'])
                for t in self._tasks.values()
                if t.get('target_kind') == 'colab'
                and t.get('stage') in ACTIVE_STAGES
                and t.get('endpoint')
            }

    def _public_task(self, rec: dict, now: float) -> dict:
        started = float(rec.get('started_at') or rec.get('created_at') or now)
        finished = rec.get('finished_at')
        hb = float(rec.get('heartbeat_at') or rec.get('updated_at') or started)
        elapsed = max(0.0, (float(finished) if isinstance(finished, (int, float)) and finished > 0 else now) - started)
        hb_age = max(0.0, now - hb) if rec.get('stage') in ACTIVE_STAGES else 0.0
        return {
            'task_id': rec.get('task_id'),
            'label': rec.get('label', ''),
            'target': rec.get('target'),
            'target_kind': rec.get('target_kind'),
            'account': rec.get('account', ''),
            'endpoint': rec.get('endpoint', ''),
            'accelerator': rec.get('accelerator', ''),
            'ssh_alias': rec.get('ssh_alias', ''),
            'remote_dir': rec.get('remote_dir', ''),
            'workdir': rec.get('workdir', ''),
            'stage': rec.get('stage', 'unknown'),
            'pid': rec.get('pid'),
            'exit_code': rec.get('exit_code'),
            'created_at': round(float(rec.get('created_at') or now), 2),
            'updated_at': round(float(rec.get('updated_at') or now), 2),
            'finished_at': round(float(finished), 2) if isinstance(finished, (int, float)) and finished > 0 else None,
            'elapsed_sec': round(elapsed, 1),
            'heartbeat_age_sec': round(hb_age, 1),
            'log_bytes': int(rec.get('log_bytes') or 0),
            'downloads': rec.get('downloads') or [],
            'hardware': rec.get('hardware') or {},
            'progress': rec.get('progress'),
            'artifact_dir': rec.get('artifact_dir', ''),
            'artifact_glob': rec.get('artifact_glob', '*'),
            'local_pull_dir': rec.get('local_pull_dir', ''),
            'artifacts': rec.get('artifacts') or [],
            'pulled_artifacts': rec.get('pulled_artifacts') or {},
            'injected_tokens': rec.get('injected_tokens') or [],
            'error': rec.get('error', ''),
            'reserve_minutes_after': float(rec.get('reserve_minutes_after') or 0.0),
        }

    def list_tasks(self, *, limit: int = 20) -> list[dict]:
        now = float(self._clock())
        cap = max(1, min(int(limit or 20), 50))
        with self._lock:
            ordered = sorted(self._tasks.values(), key=lambda t: float(t.get('created_at') or 0), reverse=True)
            return [self._public_task(t, now) for t in ordered[:cap]]

    def _resolve_injected_tokens(self, inject_tokens: list[str] | None) -> tuple[dict[str, str], list[str], str]:
        """Load whitelisted Hub tokens server-side so plaintext secrets never pass through LLM chat."""
        if not inject_tokens:
            return {}, [], ''
        wanted: list[str] = []
        for raw in inject_tokens:
            name = str(raw or '').strip().lower()
            if not name:
                continue
            if name not in ALLOWED_INJECT_TOKENS:
                raise Attention(f'不支持的密钥注入类型：{name!r}（仅支持 hf、modelscope）。')
            if name not in wanted:
                wanted.append(name)
        env_inject: dict[str, str] = {}
        injected_names: list[str] = []
        hf_tok = ''
        try:
            import runtime_versions
            hub_toks = runtime_versions.load_hub_tokens(self.config) or {}
        except Exception:
            hub_toks = {}

        if 'hf' in wanted:
            hf_tok = str(hub_toks.get('hf_token') or os.environ.get('HF_TOKEN') or '').strip()
            if hf_tok:
                env_inject['HF_TOKEN'] = hf_tok
                env_inject['HUGGING_FACE_HUB_TOKEN'] = hf_tok
                injected_names.append('hf')
        if 'modelscope' in wanted:
            from compute import modelscope as compute_ms
            ms_tok = str(
                hub_toks.get('modelscope_token')
                or compute_ms.load_modelscope_access_token(self.config, root=self.root)
                or ''
            ).strip()
            if ms_tok:
                env_inject['MODELSCOPE_API_TOKEN'] = ms_tok
                env_inject['MODELSCOPE_SDK_TOKEN'] = ms_tok
                injected_names.append('modelscope')
        return env_inject, injected_names, hf_tok

    def submit_task(
        self,
        *,
        target: str = 'colab',
        command: str = '',
        script: str = '',
        downloads: list | None = None,
        workdir: str = '',
        account: str = '',
        endpoint: str = '',
        label: str = '',
        use_drive_cache: bool = True,
        env: dict | None = None,
        inject_tokens: list[str] | None = None,
        artifact_dir: str = '',
        artifact_glob: str = '*',
        local_pull_dir: str = '',
        reserve_minutes_after: float = 0.0,
        sliding_idle_minutes: float | None = None,
        hard_ttl_minutes: float | None = None,
    ) -> dict:
        clean_cmd = str(command or '').strip()
        clean_script = str(script or '')
        clean_downloads = _validate_downloads(downloads)
        if not clean_cmd and not clean_script.strip() and not clean_downloads:
            raise Attention('请至少提供 command、script 或 downloads 之一。')

        clean_target = str(target or 'colab').strip()
        task_id = f"t_{time.strftime('%H%M%S')}_{secrets.token_hex(4)}"
        now = float(self._clock())
        clean_env = {str(k): str(v) for k, v in (env or {}).items() if str(k).strip()} if isinstance(env, dict) else {}
        secret_env, injected_names, hf_tok = self._resolve_injected_tokens(inject_tokens)
        for sk, sv in secret_env.items():
            clean_env.setdefault(sk, sv)
        # Auto-attach HF Authorization header for huggingface.co downloads when hf token is injected
        if hf_tok and clean_downloads:
            for item in clean_downloads:
                host = (urlsplit(item['url']).hostname or '').lower()
                if host == 'huggingface.co' or host.endswith('.huggingface.co'):
                    hdrs = dict(item.get('headers') or {})
                    if not any(k.lower() == 'authorization' for k in hdrs):
                        hdrs['Authorization'] = f'Bearer {hf_tok}'
                        item['headers'] = hdrs

        clean_art_dir = str(artifact_dir or '').strip()
        if clean_art_dir and '..' in Path(clean_art_dir).parts:
            raise Attention('artifact_dir 不允许包含上级目录遍历。')
        clean_art_glob = str(artifact_glob or '*').strip() or '*'
        clean_pull_dir = str(local_pull_dir or '').strip()
        reserve_after = max(0.0, min(float(reserve_minutes_after or 0.0), 720.0))

        payload = {
            'task_id': task_id,
            'command': clean_cmd,
            'script': clean_script,
            'downloads': clean_downloads,
            'workdir': workdir.strip() or ('/content' if clean_target == 'colab' else '~/aetherhub-work'),
            'use_drive_cache': bool(use_drive_cache),
            'artifact_dir': clean_art_dir,
            'artifact_glob': clean_art_glob,
            'env': clean_env,
        }
        # Strip custom download headers before storing in local ledger
        public_downloads = [
            {'filename': d.get('filename') or Path(d['url'].split('?', 1)[0]).name, 'dest': d.get('dest', ''), 'status': 'pending'}
            for d in clean_downloads
        ]

        if clean_target.lower() in {'colab', 'colab-a100', 'colab-t4'}:
            if self.colab_registry is None:
                raise Attention('Colab 运行时管理器未初始化。')
            rt = self.colab_registry.resolve_target_runtime(account, endpoint, force_scan=False)
            acc = rt['account']
            ep = rt['endpoint']
            rel_dir = f'aetherhub-tasks/{task_id}'
            remote_dir = f'/content/{rel_dir}'
            boot = self._colab_io(
                'submit',
                acc,
                ep,
                {
                    'rel_dir': rel_dir,
                    'payload_json': json.dumps(payload, ensure_ascii=False),
                    'runner_py': REMOTE_TASK_RUNNER_PY,
                },
            )
            # Keep existing lease warm or auto-adopt with Warm Lease v2 settings
            if reserve_after > 0 or sliding_idle_minutes is not None or hard_ttl_minutes is not None:
                try:
                    self.colab_registry.adopt_runtime(
                        account=acc,
                        endpoint=ep,
                        label=label or f'Task {task_id}',
                        reserve_minutes=reserve_after,
                        sliding_idle_minutes=sliding_idle_minutes,
                        hard_ttl_minutes=hard_ttl_minutes,
                        auto_unassign=True,
                    )
                except Exception:
                    pass
            else:
                self.colab_registry.touch_activity(ep)

            rec = {
                'task_id': task_id,
                'label': str(label or clean_cmd[:48] or f'Colab task {task_id}').strip()[:80],
                'target': 'colab',
                'target_kind': 'colab',
                'account': acc,
                'endpoint': ep,
                'accelerator': rt.get('accelerator', 'GPU'),
                'rel_dir': rel_dir,
                'remote_dir': remote_dir,
                'workdir': payload['workdir'],
                'stage': 'submitted',
                'pid': boot.get('pid'),
                'child_pid': None,
                'exit_code': None,
                'created_at': now,
                'started_at': now,
                'updated_at': now,
                'heartbeat_at': now,
                'finished_at': None,
                'log_bytes': 0,
                'downloads': public_downloads,
                'hardware': {},
                'progress': None,
                'artifact_dir': clean_art_dir,
                'artifact_glob': clean_art_glob,
                'local_pull_dir': clean_pull_dir,
                'artifacts': [],
                'pulled_artifacts': {},
                'injected_tokens': injected_names,
                'error': '',
                'reserve_minutes_after': reserve_after,
            }
        elif clean_target.lower().startswith('ssh:'):
            alias = clean_target.split(':', 1)[1].strip()
            if not alias or not re.fullmatch(r'[a-zA-Z0-9._-]{1,64}', alias):
                raise Attention(f'无效的 SSH 目标主机：{alias!r}')
            remote_dir = f'/tmp/aetherhub-tasks/{task_id}'
            payload_b64 = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode('utf8')).decode('ascii')
            runner_b64 = base64.b64encode(REMOTE_TASK_RUNNER_PY.encode('utf8')).decode('ascii')
            boot_code = (
                'import base64, json, pathlib, subprocess, sys\n'
                f'd = pathlib.Path({repr(remote_dir)})\n'
                'd.mkdir(parents=True, exist_ok=True)\n'
                f'(d / "payload.json").write_bytes(base64.b64decode({repr(payload_b64)}))\n'
                f'(d / "runner.py").write_bytes(base64.b64decode({repr(runner_b64)}))\n'
                'log_fh = (d / "boot.log").open("ab")\n'
                'p = subprocess.Popen([sys.executable, "-u", str(d / "runner.py")], cwd=str(d), '
                'stdout=log_fh, stderr=log_fh, stdin=subprocess.DEVNULL, start_new_session=True)\n'
                'print(json.dumps({"pid": p.pid}))\n'
            )
            out = self._ssh_exec(alias, boot_code, timeout=30)
            lines = [ln.strip() for ln in (out or '').splitlines() if ln.strip()]
            boot_info = json.loads(lines[-1]) if lines else {}
            rec = {
                'task_id': task_id,
                'label': str(label or clean_cmd[:48] or f'SSH task {task_id}').strip()[:80],
                'target': f'ssh:{alias}',
                'target_kind': 'ssh',
                'ssh_alias': alias,
                'remote_dir': remote_dir,
                'workdir': payload['workdir'],
                'stage': 'submitted',
                'pid': boot_info.get('pid'),
                'child_pid': None,
                'exit_code': None,
                'created_at': now,
                'started_at': now,
                'updated_at': now,
                'heartbeat_at': now,
                'finished_at': None,
                'log_bytes': 0,
                'downloads': public_downloads,
                'hardware': {},
                'progress': None,
                'artifact_dir': clean_art_dir,
                'artifact_glob': clean_art_glob,
                'local_pull_dir': clean_pull_dir,
                'artifacts': [],
                'pulled_artifacts': {},
                'injected_tokens': injected_names,
                'error': '',
                'reserve_minutes_after': 0.0,
            }
        else:
            raise Attention(f'暂不支持该后台任务目标：{clean_target!r}（支持 colab 或 ssh:<alias>）。')

        with self._lock:
            self._tasks[task_id] = rec
            self._save_store_locked()
        self.broadcast('state')
        return {
            'ok': True,
            'submitted': True,
            'task': self._public_task(rec, now),
            'next_step': f'Poll progress via aetherhub_cloud_task(action="status", task_id="{task_id}").',
        }

    def poll_task(self, task_id: str, *, tail_lines: int = 40, refresh: bool = True) -> dict:
        clean_id = str(task_id or '').strip()
        if not TASK_ID_RE.fullmatch(clean_id):
            raise Attention('无效的 task_id。')
        with self._lock:
            rec = dict(self._tasks[clean_id]) if clean_id in self._tasks else None
        if rec is None:
            return {'ok': False, 'found': False, 'task_id': clean_id}

        now = float(self._clock())
        log_tail = str(rec.get('last_log_tail') or '')
        total_log_lines = int(rec.get('total_log_lines') or 0)
        alive = None
        should_refresh = bool(refresh and (rec.get('stage') in ACTIVE_STAGES or not rec.get('finished_at')))

        if should_refresh:
            if rec.get('target_kind') == 'colab':
                hb_age = max(0.0, now - float(rec.get('heartbeat_at') or rec.get('updated_at') or now))
                res = self._colab_io(
                    'poll',
                    rec['account'],
                    rec['endpoint'],
                    {
                        'rel_dir': rec['rel_dir'],
                        'tail_lines': max(1, min(int(tail_lines or 40), 120)),
                        'check_pid': hb_age > 90.0,
                    },
                )
            elif rec.get('target_kind') == 'ssh':
                t_lines = max(1, min(int(tail_lines or 40), 120))
                code = (
                    'import json, pathlib\n'
                    f'd = pathlib.Path({repr(rec["remote_dir"])})\n'
                    'st = json.loads((d / "status.json").read_text(encoding="utf8")) if (d / "status.json").is_file() else {}\n'
                    'lines = (d / "task.log").read_text(encoding="utf8", errors="replace").splitlines() if (d / "task.log").is_file() else []\n'
                    'pid = st.get("pid")\n'
                    'alive = pathlib.Path(f"/proc/{pid}").exists() if isinstance(pid, int) and pid > 1 else None\n'
                    f'print(json.dumps({{"ok": True, "status": st, "log_tail": "\\n".join(lines[-{t_lines}:])[-8000:], "total_log_lines": len(lines), "alive": alive}}, ensure_ascii=False))\n'
                )
                out = self._ssh_exec(rec['ssh_alias'], code, timeout=20)
                ol = [ln.strip() for ln in (out or '').splitlines() if ln.strip()]
                res = json.loads(ol[-1]) if ol else {'ok': True, 'status': {}, 'log_tail': ''}
            else:
                res = {'status': {}, 'log_tail': ''}

            st = res.get('status') if isinstance(res.get('status'), dict) else {}
            log_tail = str(res.get('log_tail') or '')
            total_log_lines = int(res.get('total_log_lines') or 0)
            alive = res.get('alive')

            prev_stage = rec.get('stage')
            if st:
                for k in (
                    'stage', 'pid', 'child_pid', 'exit_code', 'started_at', 'updated_at',
                    'heartbeat_at', 'finished_at', 'log_bytes', 'downloads', 'hardware',
                    'progress', 'artifacts', 'error',
                ):
                    if k in st and st[k] is not None:
                        rec[k] = st[k]
            if log_tail:
                rec['last_log_tail'] = log_tail[-4000:]
            rec['total_log_lines'] = total_log_lines
            if alive is False and rec.get('stage') in ACTIVE_STAGES:
                rec['stage'] = 'failed'
                rec['error'] = rec.get('error') or 'Remote runner process exited unexpectedly.'
                rec['finished_at'] = now

            with self._lock:
                self._tasks[clean_id] = rec
                self._save_store_locked()

            if rec.get('target_kind') == 'colab' and self.colab_registry is not None and rec.get('endpoint'):
                if rec.get('stage') in ACTIVE_STAGES:
                    self.colab_registry.touch_activity(rec['endpoint'])
                elif prev_stage in ACTIVE_STAGES and rec.get('reserve_minutes_after', 0) > 0:
                    self.colab_registry.touch_activity(
                        rec['endpoint'],
                        extend_minutes=float(rec['reserve_minutes_after']),
                    )

        return {
            'ok': True,
            'found': True,
            'task': self._public_task(rec, float(self._clock())),
            'alive': alive,
            'total_log_lines': total_log_lines,
            'log_tail': log_tail,
        }

    def pull_artifacts(self, task_id: str, *, dest_dir: str = '', refresh: bool = True) -> dict:
        """Incrementally pull newly completed remote artifacts into dest_dir (survives disconnects/handoffs)."""
        clean_id = str(task_id or '').strip()
        if not TASK_ID_RE.fullmatch(clean_id):
            raise Attention('无效的 task_id。')
        if refresh:
            self.poll_task(clean_id, tail_lines=10, refresh=True)
        with self._lock:
            rec = dict(self._tasks[clean_id]) if clean_id in self._tasks else None
        if rec is None:
            raise Attention(f'未找到后台任务：{clean_id}')

        target_dir_raw = str(dest_dir or rec.get('local_pull_dir') or '').strip()
        if not target_dir_raw:
            target_dir = self.root / 'private' / 'task-artifacts' / clean_id
        else:
            target_dir = Path(target_dir_raw).expanduser()
        target_dir.mkdir(parents=True, exist_ok=True)
        target_root = target_dir.resolve()

        artifacts = list(rec.get('artifacts') or [])
        pulled_map = dict(rec.get('pulled_artifacts') or {})
        newly_pulled: list[dict] = []
        skipped = 0
        errors: list[dict] = []

        for item in artifacts:
            if not isinstance(item, dict) or not item.get('ready', True):
                continue
            rel = str(item.get('rel_path') or '').strip().replace('\\', '/').lstrip('/')
            remote_path = str(item.get('remote_path') or '').strip()
            expected_size = int(item.get('size_bytes') or 0)
            if not rel or not remote_path or '..' in Path(rel).parts:
                continue
            local_path = (target_root / rel).resolve()
            try:
                local_path.relative_to(target_root)
            except ValueError:
                continue

            prev = pulled_map.get(rel)
            if (
                local_path.is_file()
                and expected_size > 0
                and local_path.stat().st_size == expected_size
                and isinstance(prev, dict)
                and int(prev.get('size_bytes') or 0) == expected_size
            ):
                skipped += 1
                continue

            try:
                if rec.get('target_kind') == 'colab':
                    res = self._colab_io(
                        'fetch_file',
                        rec['account'],
                        rec['endpoint'],
                        {'remote_path': remote_path, 'local_dest': str(local_path)},
                    )
                    got_bytes = int(res.get('bytes') or (local_path.stat().st_size if local_path.is_file() else 0))
                elif rec.get('target_kind') == 'ssh':
                    code = (
                        'import base64, pathlib\n'
                        f'p = pathlib.Path({repr(remote_path)})\n'
                        'print(base64.b64encode(p.read_bytes()).decode("ascii"))\n'
                    )
                    b64_out = (self._ssh_exec(rec['ssh_alias'], code, timeout=90) or '').strip()
                    raw_bytes = base64.b64decode(b64_out.encode('ascii'))
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    part = local_path.with_name(local_path.name + '.part')
                    part.write_bytes(raw_bytes)
                    part.replace(local_path)
                    got_bytes = len(raw_bytes)
                else:
                    continue
                entry = {
                    'rel_path': rel,
                    'local_path': str(local_path),
                    'size_bytes': got_bytes,
                    'pulled_at': round(float(self._clock()), 2),
                }
                pulled_map[rel] = entry
                newly_pulled.append(entry)
            except Exception as exc:
                errors.append({'rel_path': rel, 'error': str(exc)[:180]})

        with self._lock:
            if clean_id in self._tasks:
                self._tasks[clean_id]['pulled_artifacts'] = pulled_map
                if target_dir_raw:
                    self._tasks[clean_id]['local_pull_dir'] = str(target_root)
                self._save_store_locked()
        if newly_pulled and rec.get('target_kind') == 'colab' and self.colab_registry is not None and rec.get('endpoint'):
            self.colab_registry.touch_activity(rec['endpoint'])

        return {
            'ok': len(errors) == 0,
            'task_id': clean_id,
            'dest_dir': str(target_root),
            'total_remote_artifacts': len(artifacts),
            'pulled_now': newly_pulled,
            'pulled_now_count': len(newly_pulled),
            'skipped_existing': skipped,
            'total_pulled': len(pulled_map),
            'errors': errors,
        }

    def cancel_task(self, task_id: str) -> dict:
        clean_id = str(task_id or '').strip()
        if not TASK_ID_RE.fullmatch(clean_id):
            raise Attention('无效的 task_id。')
        with self._lock:
            rec = dict(self._tasks[clean_id]) if clean_id in self._tasks else None
        if rec is None:
            raise Attention(f'未找到后台任务：{clean_id}')

        if rec.get('target_kind') == 'colab':
            self._colab_io(
                'cancel',
                rec['account'],
                rec['endpoint'],
                {'rel_dir': rec['rel_dir'], 'pid': rec.get('pid') or 0, 'child_pid': rec.get('child_pid') or 0},
            )
        elif rec.get('target_kind') == 'ssh':
            pid = int(rec.get('pid') or 0)
            cpid = int(rec.get('child_pid') or 0)
            code = (
                'import os, signal, time\n'
                f'for p in ({pid}, {cpid}):\n'
                '    if p > 1:\n'
                '        try: os.killpg(os.getpgid(p), signal.SIGTERM)\n'
                '        except OSError:\n'
                '            try: os.kill(p, signal.SIGTERM)\n'
                '            except OSError: pass\n'
                'time.sleep(0.4)\n'
                f'for p in ({pid}, {cpid}):\n'
                '    if p > 1:\n'
                '        try: os.killpg(os.getpgid(p), signal.SIGKILL)\n'
                '        except OSError: pass\n'
                'print("cancelled")\n'
            )
            self._ssh_exec(rec['ssh_alias'], code, timeout=15)

        now = float(self._clock())
        rec['stage'] = 'cancelled'
        rec['finished_at'] = now
        rec['updated_at'] = now
        with self._lock:
            self._tasks[clean_id] = rec
            self._save_store_locked()
        self.broadcast('state')
        return {'ok': True, 'cancelled': True, 'task': self._public_task(rec, now)}
