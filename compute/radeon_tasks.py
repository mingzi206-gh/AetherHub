"""Unified detached background worker runner & resumable progress state machine for Radeon Cloud."""
import json
import time

import requests

import deployment_progress
from gateway import Attention, Stopped


LONG_COMPUTE_STAGES = frozenset({
    'starting',
    'compiling_hip_engine',
    'compiling',
    'building',
    'installing_build_tools',
    'installing_deps',
    'installing_runtime',
    'installing_comfyui',
    'downloading_strata_runtime',
    'downloading_engine_source',
    'downloading_weights',
    'downloading_models',
    'downloading_model',
    'loading_model',
    'warming_up',
})


def _is_transient_probe_error(exc: Exception) -> bool:
    if isinstance(exc, (requests.RequestException, OSError, TimeoutError)):
        return True
    name = exc.__class__.__name__.lower()
    if 'timeout' in name or 'websocket' in name or 'connection' in name:
        return True
    if isinstance(exc, Attention):
        msg = str(exc).lower()
        return any(tok in msg for tok in ('超时', 'timeout', '波动', '中断', '连接', 'timed out'))
    return False


def check_worker_alive(gateway, *, remote_root, pid_file='worker.pid', script_name='', log_file='worker.log', tail_lines=12):
    """Probe whether a detached Radeon worker PID is still running, returning log tail if exited."""
    code = (
        f'ROOT_DIR = {repr(str(remote_root))}\n'
        f'PID_FILE = {repr(str(pid_file))}\n'
        f'SCRIPT_NAME = {repr(str(script_name))}\n'
        f'LOG_FILE = {repr(str(log_file))}\n'
        f'TAIL_LINES = {int(tail_lines)}\n'
        + r"""
import pathlib
root = pathlib.Path(ROOT_DIR)
pf = root / PID_FILE
alive = False
pid = None
if pf.exists():
    raw = pf.read_text(encoding='utf8', errors='replace').strip()
    if raw.isdigit():
        pid = int(raw)
        cmd_path = pathlib.Path('/proc') / raw / 'cmdline'
        if cmd_path.exists():
            try:
                cmd_bytes = cmd_path.read_bytes()
                alive = (not SCRIPT_NAME) or (SCRIPT_NAME.encode() in cmd_bytes)
            except OSError:
                alive = False
tail = ''
lf = root / LOG_FILE
if not alive and lf.is_file():
    try:
        lines = lf.read_text(encoding='utf8', errors='replace').splitlines()
        tail = '\n'.join(lines[-TAIL_LINES:])[-1200:]
    except OSError:
        tail = ''
result = {'alive': alive, 'pid': pid, 'tail': tail}
"""
    )
    return gateway.run(code, timeout=35)


def launch_detached_worker(
    gateway,
    *,
    remote_root,
    script_name,
    pid_file='worker.pid',
    log_file='worker.log',
    status_file='status.json',
    python_exe=None,
    cwd_subdir=None,
    force_restart=False,
):
    """Launch a SIGHUP-safe detached worker on Radeon, reusing an already-running instance unless forced."""
    code = (
        f'ROOT_DIR = {repr(str(remote_root))}\n'
        f'SCRIPT_NAME = {repr(str(script_name))}\n'
        f'PID_FILE = {repr(str(pid_file))}\n'
        f'LOG_FILE = {repr(str(log_file))}\n'
        f'STATUS_FILE = {repr(str(status_file))}\n'
        f'PYTHON_EXE = {repr(python_exe)}\n'
        f'CWD_SUBDIR = {repr(cwd_subdir)}\n'
        f'FORCE_RESTART = {bool(force_restart)}\n'
        + r"""
import json, os, pathlib, signal, subprocess, sys, time

root = pathlib.Path(ROOT_DIR)
root.mkdir(parents=True, exist_ok=True)
script_path = root / SCRIPT_NAME
pid_path = root / PID_FILE
status_path = root / STATUS_FILE
log_path = root / LOG_FILE
workdir = (root / CWD_SUBDIR) if CWD_SUBDIR else root
workdir.mkdir(parents=True, exist_ok=True)

active = False
existing_pid = None
if pid_path.exists():
    raw = pid_path.read_text(encoding='utf8', errors='replace').strip()
    if raw.isdigit():
        existing_pid = int(raw)
        cmd_path = pathlib.Path('/proc') / raw / 'cmdline'
        if cmd_path.exists():
            try:
                cmd_bytes = cmd_path.read_bytes()
                if SCRIPT_NAME.encode() in cmd_bytes:
                    if FORCE_RESTART:
                        try:
                            os.killpg(os.getpgid(existing_pid), signal.SIGTERM)
                        except OSError:
                            try:
                                os.kill(existing_pid, signal.SIGTERM)
                            except OSError:
                                pass
                        time.sleep(1.0)
                    else:
                        active = True
            except OSError:
                active = False

if not active:
    py = PYTHON_EXE or ('/opt/venv/bin/python3' if pathlib.Path('/opt/venv/bin/python3').is_file() else sys.executable)
    tmp_status = status_path.with_suffix('.json.tmp')
    tmp_status.write_text(
        json.dumps({'stage': 'starting', 'updated_at': time.time()}, ensure_ascii=False),
        encoding='utf8',
    )
    tmp_status.replace(status_path)
    with log_path.open('ab') as log:
        proc = subprocess.Popen(
            [py, '-u', str(script_path)],
            cwd=str(workdir),
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    pid_path.write_text(str(proc.pid), encoding='utf8')
    existing_pid = proc.pid

result = {'submitted': True, 'reused_worker': active, 'pid': existing_pid}
"""
    )
    return gateway.run(code, timeout=30)


def poll_detached_worker(
    gateway,
    *,
    remote_root,
    status_file='status.json',
    pid_file='worker.pid',
    script_name='',
    log_file='worker.log',
    emit=None,
    cancel=None,
    prefix='Radeon 任务：',
    error_prefix='云端任务失败',
    timeout=3600,
    poll_interval=5,
    liveness_check_every=4,
    stall_timeout=900,
    max_consecutive_errors=0,
):
    """Poll remote status.json until ready/failed, detecting worker crash or progress stall."""
    now_start = time.monotonic()
    timeout_f = max(0.1, float(timeout))
    extend_window = max(float(stall_timeout), timeout_f) if (stall_timeout and stall_timeout > 0) else timeout_f
    deadline = now_start + timeout_f
    hard_deadline = now_start + (max(timeout_f * 4.0, 14400.0) if timeout_f >= 600.0 else timeout_f * 4.0)
    last_change = now_start
    last_state_key = None
    previous_msg = None
    polls_without_change = 0
    consecutive_errors = 0

    while time.monotonic() < deadline:
        if cancel is not None and cancel.is_set():
            raise Stopped('已取消等待；云端后台任务仍继续运行，下次可自动续接。')

        try:
            state = gateway.read(status_file, {})
            consecutive_errors = 0
        except (requests.RequestException, OSError):
            if max_consecutive_errors <= 0:
                raise
            consecutive_errors += 1
            if consecutive_errors == 1 and emit:
                emit('Radeon 连接短暂波动，正在自动重连并继续读取云端进度…')
            if consecutive_errors >= max_consecutive_errors:
                raise Attention('与 Radeon 云端持续通信中断，云端下载/编译任务已保留，可稍后重试续接。') from None
            if cancel is not None:
                if cancel.wait(poll_interval):
                    raise Stopped('已取消等待；云端后台任务保持原状，下次可自动续接。')
            else:
                time.sleep(poll_interval)
            continue
        if not isinstance(state, dict):
            state = {}
        stage = state.get('stage')

        state_key = json.dumps(state, sort_keys=True, ensure_ascii=False)
        if state_key != last_state_key:
            last_state_key = state_key
            last_change = time.monotonic()
            polls_without_change = 0
            # Progress-aware extension: never kill an actively downloading/building worker at an arbitrary wall clock.
            deadline = min(hard_deadline, max(deadline, last_change + extend_window))
        else:
            polls_without_change += 1

        update = deployment_progress.worker_update(state, status_file, prefix=prefix)
        if state.get('detail') and isinstance(state.get('detail'), str):
            detail = state['detail'].strip()
            if detail and detail not in update.message:
                update = deployment_progress.StageUpdate(f'{update.message}（{detail}）', update.download)
        if emit and update != previous_msg:
            emit(update)
            previous_msg = update

        if stage == 'ready':
            return state
        if stage == 'failed':
            raise Attention(f"{error_prefix}：{state.get('error', '请查看云端 ' + log_file)}")

        effective_liveness = max(liveness_check_every, 12) if (liveness_check_every > 0 and stage in LONG_COMPUTE_STAGES) else liveness_check_every
        if effective_liveness > 0 and polls_without_change >= effective_liveness and polls_without_change % effective_liveness == 0:
            try:
                probe = check_worker_alive(
                    gateway,
                    remote_root=remote_root,
                    pid_file=pid_file,
                    script_name=script_name,
                    log_file=log_file,
                )
            except Exception as exc:
                is_ws_transient = 'websocket' in exc.__class__.__name__.lower()
                if _is_transient_probe_error(exc) and (max_consecutive_errors > 0 or stage in LONG_COMPUTE_STAGES or is_ws_transient):
                    consecutive_errors += 1
                    err_budget = max(max_consecutive_errors, 12)
                    if consecutive_errors == 1 and emit:
                        emit(f'{prefix}云端处于耗时阶段（{stage or "running"}），探活响应较慢或连接波动（{exc.__class__.__name__}），继续等待…')
                    if consecutive_errors >= err_budget:
                        raise Attention('与 Radeon 云端持续通信中断，云端下载/编译任务已保留，可稍后重试续接。') from None
                    if cancel is not None:
                        if cancel.wait(poll_interval):
                            raise Stopped('已取消等待；云端后台任务保持原状，下次可自动续接。')
                    else:
                        time.sleep(poll_interval)
                    continue
                raise
            consecutive_errors = 0
            if not probe.get('alive'):
                # Re-read status once in case the worker exited right after writing ready/failed
                try:
                    final_state = gateway.read(status_file, {})
                except (requests.RequestException, OSError):
                    final_state = {}
                if isinstance(final_state, dict):
                    if final_state.get('stage') == 'ready':
                        return final_state
                    if final_state.get('stage') == 'failed':
                        raise Attention(f"{error_prefix}：{final_state.get('error', '请查看云端 ' + log_file)}")
                tail = (probe.get('tail') or '').strip()
                hint = f' 日志末尾：{tail.splitlines()[-1]}' if tail else ''
                raise Attention(f'{error_prefix}：云端后台进程已意外退出（PID {probe.get("pid")}）。{hint}')
            elif stage in LONG_COMPUTE_STAGES:
                # Worker confirmed alive during a heavy compile/build phase; refresh stall & outer timers.
                last_change = time.monotonic()
                deadline = min(hard_deadline, max(deadline, last_change + extend_window))

        effective_stall = max(stall_timeout, 2100) if (stall_timeout > 0 and stage in LONG_COMPUTE_STAGES) else stall_timeout
        if effective_stall > 0 and (time.monotonic() - last_change) >= effective_stall:
            raise Attention(f'{error_prefix}：云端进度已停滞超过 {int(effective_stall)} 秒，已保留现场，可稍后重试续接。')

        if cancel is not None:
            if cancel.wait(poll_interval):
                raise Stopped('已取消等待；云端后台任务保持原状，下次可自动续接。')
        else:
            time.sleep(poll_interval)

    raise Attention(f'等待{error_prefix}超时，已保留云端进度，可点击重试续接。')
