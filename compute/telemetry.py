"""On-demand, read-only hardware telemetry collector (GPU utilization, VRAM, CPU, RAM, processes).

Design principles:
- Zero background polling: probes run strictly on explicit user request.
- Zero remote workspace pollution: never writes files to `/mnt/workspace` and never starts stopped cloud instances.
- Zero PTY / HSA churn on repeat cloud inspections: reuses a single idle-expiring stdlib Python worker over one
  Jupyter terminal WebSocket (self-exits after 90s of inactivity via `exec python3`, and closes deterministically
  on application shutdown), caching static GPU marketing names and reading `/sys` + `/proc` directly without
  spawning `rocminfo` or `ps` subprocesses on every sample.
- Secret hygiene: redacts bearer tokens, API keys, and credential flags from process command lines.
"""
from __future__ import annotations

import base64
from collections import deque
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any
from urllib.parse import unquote, urlsplit
import uuid

import psutil
import requests
import websocket

from gateway import Attention, session as gateway_session

ROOT = Path(__file__).resolve().parent.parent
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
HISTORY_LIMIT = 40
DEDUPE_CACHE_TTL = 1.5
GATEWAY_CACHE_TTL = 600.0
SESSION_IDLE_TTL = 80.0

_SECRET_RE = re.compile(
    r'(Bearer\s+[A-Za-z0-9._~+/=-]+|sk-[A-Za-z0-9._~+/=-]{8,}|ms-[A-Za-z0-9_-]{12,}|hf_[A-Za-z0-9]{12,}|'
    r'(?:--?(?:token|api[-_]?key|password|secret|cookie)\s+\S+)|'
    r'(?:token|api[_-]?key|password|secret|cookie)[=:]\s*[^\s,;]+)',
    re.IGNORECASE,
)

# Shared pure-stdlib Linux probe core. Used both by the resident Jupyter stdin/stdout worker
# (mode='daemon', self-reaping after 90s idle) and one-shot SSH execution (mode='oneshot').
_REMOTE_LINUX_WORKER = r"""
import json, os, pathlib, re, select, shutil, subprocess, sys, time

MODE = sys.argv[1] if len(sys.argv) > 1 else 'oneshot'
ONESHOT_SAMPLES = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 1
IDLE_TIMEOUT_SEC = 90.0
SAMPLE_INTERVAL = 0.22
CLK_TCK = float(os.sysconf('SC_CLK_TCK')) if hasattr(os, 'sysconf') else 100.0
PAGE_SIZE = int(os.sysconf('SC_PAGE_SIZE')) if hasattr(os, 'sysconf') else 4096
SELF_PID = os.getpid()

_STATIC_AMD_NAMES = None

def _read_text(p):
    try:
        return pathlib.Path(p).read_text(encoding='utf8', errors='replace').strip()
    except OSError:
        return ''

def _read_int(p):
    t = _read_text(p)
    if not t:
        return None
    try:
        return int(t)
    except ValueError:
        return None

def _float_or_none(val):
    try:
        s = str(val or '').strip()
        if not s or s.upper() in {'N/A', '[N/A]', 'NONE', 'UNKNOWN'}:
            return None
        return float(s)
    except ValueError:
        return None

def _read_proc_stat():
    lines = _read_text('/proc/stat').splitlines()
    if not lines:
        return None
    parts = lines[0].split()
    if len(parts) < 5 or parts[0] != 'cpu':
        return None
    vals = [int(x) for x in parts[1:] if x.isdigit()]
    idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
    return idle, sum(vals)

def _read_cgroup_cpu_usec():
    st = _read_text('/sys/fs/cgroup/cpu.stat')
    for ln in st.splitlines():
        if ln.startswith('usage_usec '):
            try:
                return float(ln.split()[1]), time.monotonic()
            except ValueError:
                pass
    v1 = _read_int('/sys/fs/cgroup/cpuacct/cpuacct.usage')
    if v1 is not None:
        return v1 / 1000.0, time.monotonic()
    return None

def _cgroup_cpu_quota_cores():
    mx = _read_text('/sys/fs/cgroup/cpu.max')
    if mx:
        parts = mx.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
            return max(0.25, int(parts[0]) / int(parts[1]))
    q = _read_int('/sys/fs/cgroup/cpu/cpu.cfs_quota_us')
    p = _read_int('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
    if q and p and q > 0 and p > 0:
        return max(0.25, q / p)
    return None

def _read_memory():
    info = {}
    for ln in _read_text('/proc/meminfo').splitlines():
        if ':' not in ln:
            continue
        k, v = ln.split(':', 1)
        m = re.search(r'(\d+)', v)
        if m:
            info[k.strip()] = int(m.group(1)) * 1024
    host_total = info.get('MemTotal', 0)
    host_avail = info.get('MemAvailable', info.get('MemFree', 0) + info.get('Buffers', 0) + info.get('Cached', 0))
    total = host_total
    used = max(0, host_total - host_avail)
    source = 'host'
    cg_max = _read_int('/sys/fs/cgroup/memory.max')
    cg_cur = _read_int('/sys/fs/cgroup/memory.current')
    if cg_max and cg_cur is not None and 64 * 1024 * 1024 < cg_max < host_total:
        total = cg_max
        used = min(cg_cur, cg_max)
        source = 'cgroup'
    else:
        v1_lim = _read_int('/sys/fs/cgroup/memory/memory.limit_in_bytes')
        v1_use = _read_int('/sys/fs/cgroup/memory/memory.usage_in_bytes')
        if v1_lim and v1_use is not None and 64 * 1024 * 1024 < v1_lim < host_total:
            total = v1_lim
            used = min(v1_use, v1_lim)
            source = 'cgroup'
    pct = round(used * 100.0 / total, 1) if total > 0 else None
    return {
        'used_gib': round(used / (1024 ** 3), 2),
        'total_gib': round(total / (1024 ** 3), 2),
        'percent': pct,
        'source': source,
    }

def _snapshot_proc_ticks():
    # Read per-PID CPU ticks and RSS directly from /proc/<pid>/stat (zero subprocess forks).
    snaps = {}
    proc_root = pathlib.Path('/proc')
    if not proc_root.is_dir():
        return snaps
    for entry in proc_root.iterdir():
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == SELF_PID:
            continue
        try:
            raw = (entry / 'stat').read_text(encoding='utf8', errors='replace')
        except OSError:
            continue
        lp = raw.find('(')
        rp = raw.rfind(')')
        if lp == -1 or rp == -1 or rp <= lp:
            continue
        comm = raw[lp + 1:rp]
        after = raw[rp + 2:].split()
        if len(after) < 22:
            continue
        try:
            ticks = int(after[11]) + int(after[12])
            rss_bytes = max(0, int(after[21])) * PAGE_SIZE
        except ValueError:
            continue
        snaps[pid] = (comm, ticks, rss_bytes)
    return snaps

def _collect_top_processes(t0_procs, t1_procs, elapsed_sec, mem_total_gib, gpu_procs):
    by_pid = {p['pid']: dict(p) for p in gpu_procs if p.get('scope') != 'host_kfd'}
    kfd_only = [dict(p) for p in gpu_procs if p.get('scope') == 'host_kfd']
    denom = max(0.05, elapsed_sec) * max(1.0, CLK_TCK)
    mem_total_mib = max(1.0, (mem_total_gib or 0.0) * 1024.0)
    candidates = []
    for pid, (comm, ticks1, rss_bytes) in t1_procs.items():
        prev = t0_procs.get(pid)
        dticks = max(0, ticks1 - prev[1]) if prev else 0
        cpu_pct = round((dticks / denom) * 100.0, 1)
        ram_mib = round(rss_bytes / (1024.0 * 1024.0), 1)
        if pid not in by_pid and cpu_pct < 0.5 and ram_mib < 64.0:
            continue
        if comm in {'sh', 'bash', 'ps'} and pid not in by_pid and cpu_pct < 1.0:
            continue
        row = by_pid.pop(pid, {'pid': pid, 'name': comm, 'vram_mib': 0.0, 'vram_gib': 0.0})
        row['cpu_pct'] = cpu_pct
        row['ram_mib'] = ram_mib
        row['ram_pct'] = round(min(100.0, ram_mib * 100.0 / mem_total_mib), 1)
        candidates.append(row)
    for rem in by_pid.values():
        candidates.append(rem)
    candidates.sort(
        key=lambda x: (x.get('vram_mib', 0) > 0, x.get('vram_mib', 0), x.get('cpu_pct', 0), x.get('ram_mib', 0)),
        reverse=True,
    )
    selected = candidates[:8]
    for item in selected:
        pid = item.get('pid')
        if pid and 'cmd' not in item:
            try:
                raw_cmd = pathlib.Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\x00', b' ').decode('utf8', 'replace').strip()
                if raw_cmd:
                    item['cmd'] = raw_cmd[:220]
            except OSError:
                pass
    all_rows = selected + kfd_only
    all_rows.sort(
        key=lambda x: (x.get('vram_mib', 0) > 0, x.get('vram_mib', 0), x.get('cpu_pct', 0)),
        reverse=True,
    )
    return all_rows[:10]

def _get_amd_gpu_names():
    global _STATIC_AMD_NAMES
    if _STATIC_AMD_NAMES is not None:
        return _STATIC_AMD_NAMES
    names = []
    rocm_info = shutil.which('rocminfo') or ('/opt/rocm/bin/rocminfo' if pathlib.Path('/opt/rocm/bin/rocminfo').is_file() else None)
    if rocm_info:
        try:
            txt = subprocess.check_output([rocm_info], text=True, timeout=6, stderr=subprocess.DEVNULL)
            for blk in txt.split('*******'):
                if 'Device Type:' in blk and 'GPU' in blk:
                    m_mkt = re.search(r'Marketing Name:[ \t]*([^\r\n]+)', blk)
                    m_gfx = re.search(r'(?:^|\n)[ \t]*Name:[ \t]*(gfx[0-9a-z]+)', blk)
                    mkt = m_mkt.group(1).strip() if m_mkt else ''
                    if mkt.lower().startswith('vendor name'):
                        mkt = ''
                    gfx = m_gfx.group(1).strip() if m_gfx else ''
                    if mkt and gfx and gfx not in mkt:
                        label = f'{mkt} ({gfx})'
                    elif mkt:
                        label = mkt
                    elif gfx:
                        label = f'AMD ROCm ({gfx})'
                    else:
                        label = ''
                    if label:
                        names.append(label)
        except Exception:
            pass
    _STATIC_AMD_NAMES = names
    return names

def _probe_nvidia(samples):
    exe = shutil.which('nvidia-smi')
    if not exe:
        return [], []
    try:
        out = subprocess.check_output(
            [
                exe,
                '--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit',
                '--format=csv,noheader,nounits',
            ],
            text=True,
            timeout=6,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return [], []
    gpus = []
    for ln in out.strip().splitlines():
        parts = [p.strip() for p in ln.split(',')]
        if len(parts) < 6:
            continue
        idx = int(parts[0]) if parts[0].isdigit() else len(gpus)
        util = _float_or_none(parts[2])
        mem_util = _float_or_none(parts[3])
        used_mib = _float_or_none(parts[4]) or 0.0
        total_mib = _float_or_none(parts[5]) or 0.0
        temp_c = _float_or_none(parts[6]) if len(parts) > 6 else None
        power_w = _float_or_none(parts[7]) if len(parts) > 7 else None
        power_lim = _float_or_none(parts[8]) if len(parts) > 8 else None
        gpus.append({
            'index': idx,
            'name': parts[1],
            'vendor': 'NVIDIA',
            'gpu_util_pct': round(util, 1) if util is not None else None,
            'mem_util_pct': round(mem_util, 1) if mem_util is not None else None,
            'vram_used_mib': round(used_mib, 1),
            'vram_total_mib': round(total_mib, 1),
            'vram_used_gib': round(used_mib / 1024.0, 2),
            'vram_total_gib': round(total_mib / 1024.0, 2),
            'vram_pct': round(used_mib * 100.0 / total_mib, 1) if total_mib > 0 else None,
            'temp_c': round(temp_c, 1) if temp_c is not None else None,
            'power_w': round(power_w, 1) if power_w is not None else None,
            'power_limit_w': round(power_lim, 1) if power_lim is not None else None,
            'util_samples': [round(util, 1)] if util is not None else [],
        })
    if not gpus:
        return [], []
    for _ in range(samples - 1):
        time.sleep(SAMPLE_INTERVAL)
        try:
            u_out = subprocess.check_output(
                [exe, '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                text=True,
                timeout=4,
                stderr=subprocess.DEVNULL,
            )
            by_idx = {}
            for ln in u_out.strip().splitlines():
                ps = [p.strip() for p in ln.split(',')]
                if len(ps) >= 3 and ps[0].isdigit():
                    by_idx[int(ps[0])] = (_float_or_none(ps[1]), _float_or_none(ps[2]))
            for g in gpus:
                pair = by_idx.get(g['index'])
                if pair:
                    if pair[0] is not None:
                        g['util_samples'].append(round(pair[0], 1))
                        g['gpu_util_pct'] = round(pair[0], 1)
                    if pair[1] is not None:
                        g['vram_used_mib'] = round(pair[1], 1)
                        g['vram_used_gib'] = round(pair[1] / 1024.0, 2)
                        if g['vram_total_mib'] > 0:
                            g['vram_pct'] = round(pair[1] * 100.0 / g['vram_total_mib'], 1)
        except Exception:
            break
    gpu_procs = []
    try:
        p_out = subprocess.check_output(
            [exe, '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader,nounits'],
            text=True,
            timeout=4,
            stderr=subprocess.DEVNULL,
        )
        for ln in p_out.strip().splitlines():
            ps = [p.strip() for p in ln.split(',')]
            if len(ps) >= 3 and ps[0].isdigit():
                v_mib = _float_or_none(ps[2]) or 0.0
                gpu_procs.append({
                    'pid': int(ps[0]),
                    'name': pathlib.Path(ps[1]).name or ps[1],
                    'scope': 'container',
                    'vram_mib': round(v_mib, 1),
                    'vram_gib': round(v_mib / 1024.0, 2),
                })
    except Exception:
        pass
    return gpus, gpu_procs

def _probe_amd(samples, cached_names=None):
    cards = sorted(pathlib.Path('/sys/class/drm').glob('card[0-9]*/device/mem_info_vram_total'))
    if not cards:
        return [], []
    mkt_names = cached_names if isinstance(cached_names, list) and cached_names else _get_amd_gpu_names()
    gpus = []
    for idx, total_file in enumerate(cards):
        dev = total_file.parent
        total_b = _read_int(total_file) or 0
        if total_b <= 0:
            continue
        used_b = _read_int(dev / 'mem_info_vram_used') or 0
        busy = _read_int(dev / 'gpu_busy_percent')
        temp_c = None
        power_w = None
        for hw in sorted(dev.glob('hwmon/hwmon*')):
            if temp_c is None:
                for tf in ('temp1_input', 'temp2_input'):
                    tv = _read_int(hw / tf)
                    if tv and tv > 0:
                        temp_c = round(tv / 1000.0, 1)
                        break
            if power_w is None:
                for pf in ('power1_average', 'power1_input'):
                    pv = _read_int(hw / pf)
                    if pv and pv > 0:
                        power_w = round(pv / 1_000_000.0, 1)
                        break
        prod = _read_text(dev / 'product_name')
        name = mkt_names[idx] if idx < len(mkt_names) else (prod or f'AMD ROCm GPU {idx}')
        if name == 'AMD ROCm (gfx942)' and total_b >= 160 * (1024 ** 3):
            name = 'AMD Instinct MI300X (gfx942)'
        total_mib = total_b / (1024.0 * 1024.0)
        used_mib = used_b / (1024.0 * 1024.0)
        gpus.append({
            'index': idx,
            'name': name,
            'vendor': 'AMD',
            '_dev': str(dev),
            'gpu_util_pct': float(busy) if busy is not None else None,
            'mem_util_pct': None,
            'vram_used_mib': round(used_mib, 1),
            'vram_total_mib': round(total_mib, 1),
            'vram_used_gib': round(used_b / (1024.0 ** 3), 2),
            'vram_total_gib': round(total_b / (1024.0 ** 3), 2),
            'vram_pct': round(used_b * 100.0 / total_b, 1) if total_b > 0 else None,
            'temp_c': temp_c,
            'power_w': power_w,
            'power_limit_w': None,
            'util_samples': [float(busy)] if busy is not None else [],
        })
    if not gpus:
        return [], []
    for _ in range(samples - 1):
        time.sleep(SAMPLE_INTERVAL)
        for g in gpus:
            dev = pathlib.Path(g['_dev'])
            b = _read_int(dev / 'gpu_busy_percent')
            u = _read_int(dev / 'mem_info_vram_used')
            if b is not None:
                g['util_samples'].append(float(b))
                g['gpu_util_pct'] = float(b)
            if u is not None and g['vram_total_mib'] > 0:
                g['vram_used_mib'] = round(u / (1024.0 * 1024.0), 1)
                g['vram_used_gib'] = round(u / (1024.0 ** 3), 2)
                g['vram_pct'] = round((u / (1024.0 * 1024.0)) * 100.0 / g['vram_total_mib'], 1)
    for g in gpus:
        g.pop('_dev', None)
    gpu_procs = []
    kfd_proc = pathlib.Path('/sys/class/kfd/kfd/proc')
    if kfd_proc.is_dir():
        for pdir in kfd_proc.iterdir():
            if not pdir.name.isdigit():
                continue
            pid = int(pdir.name)
            vram_b = 0
            for vf in pdir.glob('vram_*'):
                vv = _read_int(vf)
                if vv and vv > 0:
                    vram_b += vv
            if vram_b > 0:
                comm = _read_text(f'/proc/{pid}/comm')
                gpu_procs.append({
                    'pid': pid,
                    'name': comm or f'GPU Context (host:{pid})',
                    'scope': 'container' if comm else 'host_kfd',
                    'vram_mib': round(vram_b / (1024.0 * 1024.0), 1),
                    'vram_gib': round(vram_b / (1024.0 ** 3), 2),
                })
    gpu_procs.sort(key=lambda x: x.get('vram_mib', 0), reverse=True)
    return gpus, gpu_procs[:10]

def collect_once(samples=1, cached_names=None):
    samples = max(1, min(10, int(samples or 1)))
    t0_stat = _read_proc_stat()
    t0_cg = _read_cgroup_cpu_usec()
    t0_procs = _snapshot_proc_ticks()
    t0_mono = time.monotonic()

    gpus, gpu_procs = _probe_nvidia(samples)
    if not gpus:
        gpus, gpu_procs = _probe_amd(samples, cached_names=cached_names)

    elapsed = time.monotonic() - t0_mono
    if elapsed < SAMPLE_INTERVAL:
        time.sleep(SAMPLE_INTERVAL - elapsed)
        elapsed = time.monotonic() - t0_mono

    t1_stat = _read_proc_stat()
    t1_cg = _read_cgroup_cpu_usec()
    t1_procs = _snapshot_proc_ticks()

    cpu_cores = os.cpu_count() or 1
    cg_cores = _cgroup_cpu_quota_cores()
    effective_cores = round(min(cpu_cores, cg_cores), 2) if cg_cores else cpu_cores

    cpu_pct = None
    if t0_stat and t1_stat:
        d_idle = t1_stat[0] - t0_stat[0]
        d_total = t1_stat[1] - t0_stat[1]
        if d_total > 0:
            cpu_pct = round(max(0.0, min(100.0, (1.0 - d_idle / d_total) * 100.0)), 1)
    if t0_cg and t1_cg and cg_cores and cg_cores < cpu_cores:
        dt = max(0.05, t1_cg[1] - t0_cg[1])
        du = max(0.0, t1_cg[0] - t0_cg[0])
        cpu_pct = round(max(0.0, min(100.0, (du / (dt * 1_000_000.0 * cg_cores)) * 100.0)), 1)

    for g in gpus:
        s = g.get('util_samples') or []
        if s:
            g['gpu_util_avg_pct'] = round(sum(s) / len(s), 1)
            g['gpu_util_min_pct'] = round(min(s), 1)
            g['gpu_util_max_pct'] = round(max(s), 1)

    mem = _read_memory()
    procs = _collect_top_processes(t0_procs, t1_procs, elapsed, mem.get('total_gib'), gpu_procs)
    return {
        'ok': True,
        'gpus': gpus,
        'cpu': {'percent': cpu_pct, 'cores': effective_cores, 'host_cores': cpu_cores},
        'memory': mem,
        'processes': procs,
        'samples': samples,
    }

if MODE == 'daemon':
    print('AETHERHUB_TEL_READY={"ok":true}', flush=True)
    while True:
        rdy, _, _ = select.select([sys.stdin], [], [], IDLE_TIMEOUT_SEC)
        if not rdy:
            break
        line = sys.stdin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        if req.get('cmd') == 'quit':
            break
        req_id = str(req.get('id') or '')
        try:
            data = collect_once(req.get('samples', 1), cached_names=req.get('cached_names'))
            data['_req_id'] = req_id
        except Exception as exc:
            data = {'ok': False, '_req_id': req_id, 'error': f'{type(exc).__name__}: {str(exc)[:240]}'}
        print('AETHERHUB_TEL_RES=' + json.dumps(data, ensure_ascii=True), flush=True)
else:
    cached_env = os.environ.get('AH_CACHED_GPU_NAMES', '').strip()
    names_hint = json.loads(cached_env) if cached_env.startswith('[') else None
    print('AETHERHUB_TELEMETRY_JSON=' + json.dumps(collect_once(ONESHOT_SAMPLES, cached_names=names_hint), ensure_ascii=True), flush=True)
""".strip()


def _sanitize_cmd(text: str) -> str:
    cleaned = str(text or '').strip()
    if not cleaned:
        return ''
    return _SECRET_RE.sub('[redacted]', cleaned)[:200]


def _sanitize_processes(procs: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    out = []
    for item in (procs or [])[:10]:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        if 'cmd' in row:
            row['cmd'] = _sanitize_cmd(str(row.get('cmd') or ''))
        if 'name' in row:
            row['name'] = _sanitize_cmd(str(row.get('name') or ''))[:64]
        out.append(row)
    return out


def _float_or_none(val: Any) -> float | None:
    try:
        s = str(val or '').strip()
        if not s or s.upper() in {'N/A', '[N/A]', 'NONE', 'UNKNOWN'}:
            return None
        return float(s)
    except ValueError:
        return None


def _summarize_snapshot(target: str, label: str, raw: dict[str, Any], latency_ms: float) -> dict[str, Any]:
    """Attach top-level summary numbers alongside full per-GPU and process details."""
    gpus = raw.get('gpus') or []
    cpu = raw.get('cpu') or {}
    mem = raw.get('memory') or {}
    procs = _sanitize_processes(raw.get('processes'))

    total_vram_gib = round(sum(float(g.get('vram_total_gib') or 0.0) for g in gpus), 2)
    used_vram_gib = round(sum(float(g.get('vram_used_gib') or 0.0) for g in gpus), 2)
    vram_pct = round(used_vram_gib * 100.0 / total_vram_gib, 1) if total_vram_gib > 0 else None
    gpu_utils = [float(g['gpu_util_pct']) for g in gpus if g.get('gpu_util_pct') is not None]
    primary_gpu_util = round(max(gpu_utils), 1) if gpu_utils else None
    primary_temp = next((g.get('temp_c') for g in gpus if g.get('temp_c') is not None), None)
    primary_power = next((g.get('power_w') for g in gpus if g.get('power_w') is not None), None)
    primary_samples = (gpus[0].get('util_samples') if gpus else None) or []

    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        'ok': bool(raw.get('ok', True)),
        'target': target,
        'label': label,
        'status': raw.get('status') or 'running',
        'message': raw.get('message') or '',
        'sampled_at': now_iso,
        'ts': round(time.time(), 3),
        'latency_ms': round(latency_ms),
        'samples': int(raw.get('samples') or 1),
        'summary': {
            'gpu_util_pct': primary_gpu_util,
            'vram_used_gib': used_vram_gib if total_vram_gib > 0 else None,
            'vram_total_gib': total_vram_gib if total_vram_gib > 0 else None,
            'vram_pct': vram_pct,
            'cpu_pct': cpu.get('percent'),
            'ram_pct': mem.get('percent'),
            'ram_used_gib': mem.get('used_gib'),
            'ram_total_gib': mem.get('total_gib'),
            'temp_c': primary_temp,
            'power_w': primary_power,
            'gpu_util_samples': primary_samples,
        },
        'gpus': gpus,
        'cpu': cpu,
        'memory': mem,
        'processes': procs,
    }


def probe_local_telemetry(config: dict[str, Any], *, samples: int = 1) -> dict[str, Any]:
    """Collect real-time local GPU utilization, VRAM, CPU %, RAM %, and active GPU processes."""
    samples = max(1, min(10, int(samples or 1)))
    interval = 0.22
    t0 = time.perf_counter()

    psutil.cpu_percent(interval=None)
    gpus: list[dict[str, Any]] = []
    gpu_procs: list[dict[str, Any]] = []

    nvidia_smi = shutil.which('nvidia-smi')
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    '--query-gpu=index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit',
                    '--format=csv,noheader,nounits',
                ],
                capture_output=True,
                text=True,
                timeout=6,
                creationflags=FLAGS,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for ln in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in ln.split(',')]
                    if len(parts) < 7:
                        continue
                    idx = int(parts[0]) if parts[0].isdigit() else len(gpus)
                    util = _float_or_none(parts[3])
                    mem_util = _float_or_none(parts[4])
                    used_mib = _float_or_none(parts[5]) or 0.0
                    total_mib = _float_or_none(parts[6]) or 0.0
                    temp_c = _float_or_none(parts[7]) if len(parts) > 7 else None
                    power_w = _float_or_none(parts[8]) if len(parts) > 8 else None
                    power_lim = _float_or_none(parts[9]) if len(parts) > 9 else None
                    gpus.append({
                        'index': idx,
                        'uuid': parts[1],
                        'name': parts[2],
                        'vendor': 'NVIDIA',
                        'gpu_util_pct': round(util, 1) if util is not None else None,
                        'mem_util_pct': round(mem_util, 1) if mem_util is not None else None,
                        'vram_used_mib': round(used_mib, 1),
                        'vram_total_mib': round(total_mib, 1),
                        'vram_used_gib': round(used_mib / 1024.0, 2),
                        'vram_total_gib': round(total_mib / 1024.0, 2),
                        'vram_pct': round(used_mib * 100.0 / total_mib, 1) if total_mib > 0 else None,
                        'temp_c': round(temp_c, 1) if temp_c is not None else None,
                        'power_w': round(power_w, 1) if power_w is not None else None,
                        'power_limit_w': round(power_lim, 1) if power_lim is not None else None,
                        'util_samples': [round(util, 1)] if util is not None else [],
                    })
        except (OSError, subprocess.SubprocessError):
            pass

        if gpus and samples > 1:
            for _ in range(samples - 1):
                time.sleep(interval)
                try:
                    p2 = subprocess.run(
                        [nvidia_smi, '--query-gpu=index,utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                        capture_output=True,
                        text=True,
                        timeout=4,
                        creationflags=FLAGS,
                    )
                    if p2.returncode == 0:
                        by_idx = {}
                        for ln in p2.stdout.strip().splitlines():
                            ps = [p.strip() for p in ln.split(',')]
                            if len(ps) >= 3 and ps[0].isdigit():
                                by_idx[int(ps[0])] = (_float_or_none(ps[1]), _float_or_none(ps[2]))
                        for g in gpus:
                            pair = by_idx.get(g['index'])
                            if pair:
                                if pair[0] is not None:
                                    g['util_samples'].append(round(pair[0], 1))
                                    g['gpu_util_pct'] = round(pair[0], 1)
                                if pair[1] is not None:
                                    g['vram_used_mib'] = round(pair[1], 1)
                                    g['vram_used_gib'] = round(pair[1] / 1024.0, 2)
                                    if g['vram_total_mib'] > 0:
                                        g['vram_pct'] = round(pair[1] * 100.0 / g['vram_total_mib'], 1)
                except (OSError, subprocess.SubprocessError):
                    break

        if gpus:
            try:
                p_apps = subprocess.run(
                    [nvidia_smi, '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader,nounits'],
                    capture_output=True,
                    text=True,
                    timeout=4,
                    creationflags=FLAGS,
                )
                if p_apps.returncode == 0 and p_apps.stdout.strip():
                    for ln in p_apps.stdout.strip().splitlines():
                        ps = [p.strip() for p in ln.split(',')]
                        if len(ps) >= 3 and ps[0].isdigit():
                            v_mib = _float_or_none(ps[2]) or 0.0
                            gpu_procs.append({
                                'pid': int(ps[0]),
                                'name': Path(ps[1]).name or ps[1],
                                'vram_mib': round(v_mib, 1),
                                'vram_gib': round(v_mib / 1024.0, 2),
                            })
            except (OSError, subprocess.SubprocessError):
                pass

    if not gpus:
        from compute import local as compute_local
        for g in compute_local.detect_gpus():
            total_mib = float(g.get('total_mib') or 0)
            free_mib = g.get('free_mib')
            used_mib = max(0.0, total_mib - float(free_mib)) if isinstance(free_mib, (int, float)) and total_mib > 0 else 0.0
            gpus.append({
                'index': g.get('index', 0),
                'uuid': g.get('uuid', ''),
                'name': g.get('name', 'Local GPU'),
                'vendor': g.get('vendor', 'Local'),
                'gpu_util_pct': None,
                'mem_util_pct': None,
                'vram_used_mib': round(used_mib, 1),
                'vram_total_mib': round(total_mib, 1),
                'vram_used_gib': round(used_mib / 1024.0, 2),
                'vram_total_gib': round(total_mib / 1024.0, 2),
                'vram_pct': round(used_mib * 100.0 / total_mib, 1) if total_mib > 0 and free_mib is not None else None,
                'temp_c': None,
                'power_w': None,
                'power_limit_w': None,
                'util_samples': [],
            })

    for g in gpus:
        s = g.get('util_samples') or []
        if s:
            g['gpu_util_avg_pct'] = round(sum(s) / len(s), 1)
            g['gpu_util_min_pct'] = round(min(s), 1)
            g['gpu_util_max_pct'] = round(max(s), 1)

    elapsed = time.perf_counter() - t0
    if elapsed < 0.15:
        time.sleep(0.15 - elapsed)
    cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
    vm = psutil.virtual_memory()
    mem = {
        'used_gib': round((vm.total - vm.available) / (1024.0 ** 3), 2),
        'total_gib': round(vm.total / (1024.0 ** 3), 2),
        'percent': round(float(vm.percent), 1),
        'source': 'host',
    }
    cpu = {
        'percent': cpu_pct,
        'cores': os.cpu_count() or 1,
        'host_cores': os.cpu_count() or 1,
    }
    return _summarize_snapshot(
        'local-gpu',
        'Local GPU',
        {
            'ok': True,
            'status': 'running',
            'gpus': gpus,
            'cpu': cpu,
            'memory': mem,
            'processes': gpu_procs,
            'samples': samples,
        },
        (time.perf_counter() - t0) * 1000.0,
    )


class _JupyterProbeSession:
    """Reusable, idle-expiring Jupyter terminal worker that eliminates repeated PTY/Python/HSA startups."""

    def __init__(self, api_url: str, cookies: dict[str, str], headers: dict[str, str] | None = None, instance_id: str = ''):
        self.api = api_url.rstrip('/') + '/'
        self.cookies = dict(cookies)
        self.headers = dict(headers or {})
        self.instance_id = instance_id
        self.terminal_name = ''
        self.ws: websocket.WebSocket | None = None
        self.last_used_mono = 0.0
        self.cached_gpu_names: list[str] | None = None

    def is_alive(self) -> bool:
        return (
            self.ws is not None
            and bool(self.terminal_name)
            and (time.monotonic() - self.last_used_mono) < SESSION_IDLE_TTL
        )

    def _new_http(self):
        http = gateway_session()
        http.cookies.update(self.cookies)
        http.headers.update({'User-Agent': 'Mozilla/5.0'})
        if self.headers:
            http.headers.update(self.headers)
        xsrf = self.cookies.get('_xsrf') or ''
        if xsrf:
            http.headers['X-XSRFToken'] = unquote(xsrf)
        return http

    def connect(self, timeout: float = 15.0) -> None:
        self.close()
        http = self._new_http()
        try:
            resp = http.post(self.api + 'api/terminals', json={}, timeout=12)
            if resp.status_code in {401, 403}:
                raise PermissionError(f'Jupyter auth expired (HTTP {resp.status_code})')
            resp.raise_for_status()
            term = str(resp.json()['name'])
            parsed = urlsplit(self.api)
            ws_url = self.api.replace('https://', 'wss://', 1).replace('http://', 'ws://', 1) + 'terminals/websocket/' + term
            cookie_hdr = '; '.join(f'{k}={v}' for k, v in http.cookies.items())
            ws = websocket.create_connection(
                ws_url,
                origin=f'{parsed.scheme}://{parsed.netloc}',
                cookie=cookie_hdr,
                header=['User-Agent: ' + http.headers.get('User-Agent', 'Mozilla/5.0')],
                timeout=12,
            )
            self.terminal_name = term
            self.ws = ws
        finally:
            http.close()

        try:
            assert self.ws is not None
            self.ws.settimeout(1.5)
            b64_worker = base64.b64encode(_REMOTE_LINUX_WORKER.encode('utf8')).decode('ascii')
            # `exec` replaces the login shell with python3 directly so when python3 exits on idle timeout
            # or quit command, the remote PTY closes automatically with zero orphan shells.
            boot_cmd = (
                "stty -echo 2>/dev/null; "
                f"exec python3 -u -c \"import base64;exec(base64.b64decode('{b64_worker}').decode())\" daemon\n"
            )
            self.ws.send(json.dumps(['stdin', boot_cmd]))
            buf = ''
            deadline = time.monotonic() + max(8.0, timeout)
            while time.monotonic() < deadline:
                try:
                    pkt = json.loads(self.ws.recv())
                except websocket.WebSocketTimeoutException:
                    continue
                if isinstance(pkt, list) and len(pkt) >= 2 and pkt[0] == 'stdout':
                    buf += str(pkt[1])
                    if 'AETHERHUB_TEL_READY=' in buf:
                        self.last_used_mono = time.monotonic()
                        return
            raise Attention('初始化云端监控会话超时，请稍后重试。')
        except Exception:
            self.close()
            raise

    def query(self, samples: int = 1, timeout: float = 20.0) -> dict[str, Any]:
        if not self.is_alive():
            self.connect()
        assert self.ws is not None
        req_id = uuid.uuid4().hex[:12]
        req_payload: dict[str, Any] = {'id': req_id, 'samples': int(samples)}
        if self.cached_gpu_names:
            req_payload['cached_names'] = self.cached_gpu_names
        self.ws.settimeout(1.5)
        self.ws.send(json.dumps(['stdin', json.dumps(req_payload) + '\n']))
        buf = ''
        deadline = time.monotonic() + max(8.0, timeout)
        pattern = re.compile(r'AETHERHUB_TEL_RES=(\{[^\r\n]*\})')
        while time.monotonic() < deadline:
            try:
                pkt = json.loads(self.ws.recv())
            except websocket.WebSocketTimeoutException:
                continue
            if not (isinstance(pkt, list) and len(pkt) >= 2):
                continue
            if pkt[0] == 'disconnect':
                raise websocket.WebSocketConnectionClosedException('Remote terminal disconnected')
            if pkt[0] == 'stdout':
                buf += str(pkt[1])
                for match in pattern.finditer(buf):
                    parsed = json.loads(match.group(1))
                    if parsed.get('_req_id') == req_id:
                        self.last_used_mono = time.monotonic()
                        if parsed.get('error'):
                            raise Attention(f"云端硬件采样异常：{parsed['error']}")
                        if not self.cached_gpu_names:
                            names = [str(g.get('name') or '') for g in (parsed.get('gpus') or []) if g.get('name')]
                            if names:
                                self.cached_gpu_names = names
                        parsed.pop('_req_id', None)
                        return parsed
        raise Attention('读取云端硬件状态超时，请稍后重试。')

    def close(self) -> None:
        ws, term = self.ws, self.terminal_name
        self.ws = None
        self.terminal_name = ''
        self.last_used_mono = 0.0
        if ws is not None:
            try:
                ws.settimeout(0.8)
                ws.send(json.dumps(['stdin', '{"cmd":"quit"}\n']))
            except Exception:
                pass
            try:
                ws.close()
            except Exception:
                pass
        if term:
            http = self._new_http()
            try:
                http.delete(self.api + 'api/terminals/' + term, timeout=4)
            except Exception:
                pass
            finally:
                http.close()


class TelemetryCollector:
    """Thread-safe, strictly on-demand hardware telemetry collector with deterministic teardown."""

    def __init__(self, config: dict[str, Any], delivery=None, root: Path = ROOT):
        self.config = config
        self.delivery = delivery
        self.root = Path(root)
        self._lock = threading.RLock()
        self._target_locks: dict[str, threading.Lock] = {}
        self._latest: dict[str, dict[str, Any]] = {}
        self._history: dict[str, deque[dict[str, Any]]] = {}
        self._gw_cache: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, _JupyterProbeSession] = {}
        self._ssh_gpu_names: dict[str, list[str]] = {}
        self._closed = False

    def _lock_for(self, target: str) -> threading.Lock:
        with self._lock:
            lk = self._target_locks.get(target)
            if lk is None:
                lk = threading.Lock()
                self._target_locks[target] = lk
            return lk

    def _record_history(self, target: str, snap: dict[str, Any]) -> list[dict[str, Any]]:
        summary = snap.get('summary') or {}
        point = {
            'ts': snap.get('ts'),
            'sampled_at': snap.get('sampled_at'),
            'gpu_util_pct': summary.get('gpu_util_pct'),
            'vram_pct': summary.get('vram_pct'),
            'vram_used_gib': summary.get('vram_used_gib'),
            'vram_total_gib': summary.get('vram_total_gib'),
            'cpu_pct': summary.get('cpu_pct'),
            'ram_pct': summary.get('ram_pct'),
            'temp_c': summary.get('temp_c'),
            'power_w': summary.get('power_w'),
        }
        with self._lock:
            self._latest[target] = snap
            buf = self._history.get(target)
            if buf is None:
                buf = deque(maxlen=HISTORY_LIMIT)
                self._history[target] = buf
            if snap.get('ok') and snap.get('status') == 'running':
                buf.append(point)
            return list(buf)

    def get_history(self, target: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history.get(target) or ())

    def close(self, target: str | None = None) -> None:
        """Deterministically close active Jupyter probe sessions and delete remote terminals."""
        with self._lock:
            if target is None:
                self._closed = True
                sessions = list(self._sessions.values())
                self._sessions.clear()
                self._gw_cache.clear()
            else:
                sess = self._sessions.pop(target, None)
                sessions = [sess] if sess is not None else []
                self._gw_cache.pop(target, None)
        for sess in sessions:
            try:
                sess.close()
            except Exception:
                pass

    def _resolve_modelscope_gateway(self, provider: str, *, force_refresh: bool = False) -> tuple[dict[str, Any] | None, str, str]:
        """Return (gateway_info_or_None, runtime_status, label) without starting stopped instances."""
        import modelscope_adapter
        import providers as providers_mod
        from compute import modelscope as compute_ms

        spec = modelscope_adapter.SPECS[provider]
        label = spec['name']
        now = time.monotonic()
        if not force_refresh:
            with self._lock:
                cached = self._gw_cache.get(provider)
            if cached and now - cached['cached_at'] < GATEWAY_CACHE_TTL:
                return cached, 'running', label

        img_root = self.config.get('image_root')
        if not img_root:
            return None, 'unconfigured', label

        core = providers_mod.load_image_core(self.config)
        try:
            client = core.ModelScopeClient(img_root)
            try:
                rows = client.notebooks()
            except core.LoginRequired:
                if (
                    compute_ms.has_modelscope_access_token(self.config, root=self.root)
                    and compute_ms.refresh_modelscope_session_from_token(self.config, root=self.root)
                ):
                    client = core.ModelScopeClient(img_root)
                    rows = client.notebooks()
                else:
                    return None, 'expired', label
        except Exception as exc:
            if type(exc).__name__ == 'LoginRequired':
                return None, 'expired', label
            raise Attention(f'无法查询魔搭实例状态：{exc}') from None

        selected = (self.config.get('modelscope_instances') or {}).get(provider)
        matches = [
            row for row in rows
            if row.get('AcceleratorType') == spec['accelerator']
            and row.get('ResourceType') == 'free'
            and (not selected or row.get('InstanceId') == selected)
        ]
        if not matches:
            return None, 'stopped', label
        nb = matches[0]
        raw_status = str(nb.get('Status') or '').strip().lower()
        if raw_status != 'running':
            return None, raw_status or 'stopped', label

        tel_root = self.root / 'private' / 'telemetry' / provider
        (tel_root / 'private').mkdir(parents=True, exist_ok=True)
        client.root = tel_root
        gw = client.gateway(nb)
        entry = {
            'api': gw.state['api'],
            'cookies': dict(gw.state['cookies']),
            'headers': {},
            'instance_id': nb.get('InstanceId') or '',
            'cached_at': time.monotonic(),
        }
        with self._lock:
            self._gw_cache[provider] = entry
        return entry, 'running', label

    def _query_jupyter_target(
        self,
        target: str,
        api_url: str,
        cookies: dict[str, str],
        headers: dict[str, str] | None,
        instance_id: str,
        *,
        samples: int,
    ) -> dict[str, Any]:
        with self._lock:
            sess = self._sessions.get(target)
            if sess is not None and (sess.api != api_url.rstrip('/') + '/' or sess.instance_id != instance_id):
                self._sessions.pop(target, None)
                old_sess = sess
                sess = None
            else:
                old_sess = None
            if sess is None:
                sess = _JupyterProbeSession(api_url, cookies, headers=headers, instance_id=instance_id)
                self._sessions[target] = sess
        if old_sess is not None:
            old_sess.close()

        timeout = 18.0 + max(0, samples - 1) * 0.6
        return sess.query(samples=samples, timeout=timeout)

    def _probe_modelscope(self, provider: str, *, samples: int = 1) -> dict[str, Any]:
        t0 = time.perf_counter()
        gw, status, label = self._resolve_modelscope_gateway(provider, force_refresh=False)
        if gw is None:
            self.close(provider)
            return _summarize_snapshot(
                provider,
                label,
                {
                    'ok': False,
                    'status': status,
                    'message': '实例未运行或未登录' if status != 'expired' else '魔搭登录已过期，请刷新登录',
                    'gpus': [],
                    'cpu': {},
                    'memory': {},
                    'processes': [],
                    'samples': samples,
                },
                (time.perf_counter() - t0) * 1000.0,
            )
        try:
            raw = self._query_jupyter_target(
                provider,
                gw['api'],
                gw['cookies'],
                gw.get('headers'),
                gw.get('instance_id') or '',
                samples=samples,
            )
        except (PermissionError, requests.RequestException, websocket.WebSocketException, Attention):
            self.close(provider)
            gw, status, label = self._resolve_modelscope_gateway(provider, force_refresh=True)
            if gw is None:
                return _summarize_snapshot(
                    provider,
                    label,
                    {
                        'ok': False,
                        'status': status,
                        'message': '实例已停止或网关已失效',
                        'gpus': [],
                        'cpu': {},
                        'memory': {},
                        'processes': [],
                        'samples': samples,
                    },
                    (time.perf_counter() - t0) * 1000.0,
                )
            raw = self._query_jupyter_target(
                provider,
                gw['api'],
                gw['cookies'],
                gw.get('headers'),
                gw.get('instance_id') or '',
                samples=samples,
            )

        snap = _summarize_snapshot(provider, label, raw, (time.perf_counter() - t0) * 1000.0)
        if gw.get('instance_id'):
            snap['instance_id'] = gw['instance_id']
        return snap

    def _probe_radeon(self, *, samples: int = 1) -> dict[str, Any]:
        import providers as providers_mod
        from compute import radeon as compute_radeon

        t0 = time.perf_counter()
        label = 'AMD Radeon Cloud 48GB'
        with self._lock:
            existing = self._sessions.get('radeon')
        if existing is not None and existing.is_alive():
            try:
                raw = existing.query(samples=samples, timeout=18.0 + max(0, samples - 1) * 0.6)
                return _summarize_snapshot('radeon', label, raw, (time.perf_counter() - t0) * 1000.0)
            except Exception:
                self.close('radeon')

        try:
            nb = compute_radeon.radeon_notebook(
                self.config,
                lambda *_: None,
                secret_store_fn=providers_mod.secret_store,
                session_fn=gateway_session,
            )
        except Exception as exc:
            self.close('radeon')
            return _summarize_snapshot(
                'radeon',
                label,
                {
                    'ok': False,
                    'status': 'stopped',
                    'message': str(exc)[:180],
                    'gpus': [],
                    'cpu': {},
                    'memory': {},
                    'processes': [],
                    'samples': samples,
                },
                (time.perf_counter() - t0) * 1000.0,
            )
        cookies = {c.name: c.value for c in nb.http.cookies}
        headers = {k: v for k, v in nb.http.headers.items() if k.lower() in {'origin', 'referer', 'user-agent'}}
        raw = self._query_jupyter_target('radeon', nb.api, cookies, headers, nb.api, samples=samples)
        return _summarize_snapshot('radeon', label, raw, (time.perf_counter() - t0) * 1000.0)

    def _probe_ssh(self, machine_id: str, *, samples: int = 1) -> dict[str, Any]:
        import ssh_compute

        t0 = time.perf_counter()
        alias = machine_id
        if self.delivery is not None:
            with self.delivery.lock:
                machine = (self.delivery.data.get('machines') or {}).get(machine_id)
            if isinstance(machine, dict) and machine.get('alias'):
                alias = str(machine['alias'])
        cached_names = self._ssh_gpu_names.get(machine_id)
        prefix = 'import os, sys\n'
        if cached_names:
            prefix += f'os.environ["AH_CACHED_GPU_NAMES"] = {json.dumps(json.dumps(cached_names))}\n'
        prefix += f'sys.argv = ["probe", "oneshot", "{int(samples)}"]\n'
        timeout = int(15 + max(0, samples - 1) * 0.6)
        stdout = ssh_compute.remote(alias, prefix + _REMOTE_LINUX_WORKER, timeout=timeout)
        matches = re.findall(r'AETHERHUB_TELEMETRY_JSON=(\{[^\r\n]*\})', stdout)
        if not matches:
            raise Attention(f'SSH 主机 {alias} 未返回硬件监控数据。')
        raw = json.loads(matches[-1])
        if not cached_names:
            names = [str(g.get('name') or '') for g in (raw.get('gpus') or []) if g.get('name')]
            if names:
                self._ssh_gpu_names[machine_id] = names
        return _summarize_snapshot(f'ssh:{machine_id}', f'SSH · {alias}', raw, (time.perf_counter() - t0) * 1000.0)

    def sample(self, target: str = 'local-gpu', *, samples: int = 1, fresh: bool = False) -> dict[str, Any]:
        target_id = str(target or 'local-gpu').strip()
        sample_count = max(1, min(10, int(samples or 1)))

        if not fresh and sample_count == 1:
            with self._lock:
                prev = self._latest.get(target_id)
            if prev and (time.time() - float(prev.get('ts') or 0)) < DEDUPE_CACHE_TTL:
                return {**prev, 'history': self.get_history(target_id), 'cached': True}

        with self._lock_for(target_id):
            if not fresh and sample_count == 1:
                with self._lock:
                    prev = self._latest.get(target_id)
                if prev and (time.time() - float(prev.get('ts') or 0)) < DEDUPE_CACHE_TTL:
                    return {**prev, 'history': self.get_history(target_id), 'cached': True}

            if target_id == 'local-gpu':
                snap = probe_local_telemetry(self.config, samples=sample_count)
            elif target_id in {'modelscope-amd', 'modelscope-nvidia'}:
                snap = self._probe_modelscope(target_id, samples=sample_count)
            elif target_id == 'radeon':
                snap = self._probe_radeon(samples=sample_count)
            elif target_id.startswith('ssh:'):
                snap = self._probe_ssh(target_id[4:], samples=sample_count)
            else:
                raise Attention(f'暂不支持该算力节点的实时硬件监控：{target_id}')

            history = self._record_history(target_id, snap)
            return {**snap, 'history': history, 'cached': False}
