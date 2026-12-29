"""Radeon Cloud remote instance reconciler, bridge self-heal trigger, keepalive, and 5-gate auto-requeue."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import logging
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit
import uuid

import requests

from compute import radeon_rcc
from gateway import session

log = logging.getLogger('aetherhub.radeon_reconciler')

RECLAIMED_INSTANCE_STATUSES = frozenset({'not_found', 'stopped', 'deleted', 'terminated'})
ALIVE_INSTANCE_STATUSES = frozenset({'running', 'ready'})
QUEUED_INSTANCE_STATUSES = frozenset({
    'queued', 'allocating', 'pending', 'creating', 'starting', 'initializing', 'waiting_for_gpu',
})
STOP_JOB_ACTIONS = frozenset({'release_stop', 'stop_service', 'shutdown_all'})
_POST_ALLOCATION_STAGE_HINTS = (
    '下载推理引擎', '下载引擎源码', '编译', '下载模型权重', '下载视觉编码器',
    '校验权重', '加载模型进显存', '云端服务已启动', '已开机就绪', '已通过官方 RCC 通道就绪',
)

DEFAULT_RECONCILE_INTERVAL_SEC = 60.0
DEFAULT_KEEPALIVE_INTERVAL_SEC = 240.0
DEFAULT_QUEUE_TIMEOUT_SEC = 0.0
DEFAULT_QUEUE_HEARTBEAT_SEC = 60.0
DEFAULT_QUEUE_PROBE_INTERVAL_SEC = 30.0
MAX_NET_BACKOFF_SEC = 300.0
RECENT_TRAFFIC_WINDOW_SEC = 3600.0
REQUEUE_WINDOW_SEC = 6 * 3600.0
REQUEUE_COOLDOWN_SEC = 600.0
REQUEUE_MAX_PER_WINDOW = 2
MANUAL_STOP_SUPPRESS_SEC = 120.0
DEFAULT_MIN_CREDITS_FLOOR = 5.0
MAX_ALERTS = 20


def _service_local_port(svc: dict) -> int | None:
    """Resolve the local loopback port for a Radeon/ModelScope service record."""
    if not isinstance(svc, dict):
        return None
    raw_port = svc.get('local_port')
    if isinstance(raw_port, int) and not isinstance(raw_port, bool) and 1 <= raw_port <= 65535:
        return raw_port
    for key in ('bridge_base', 'base_url', 'ui_url'):
        raw_url = str(svc.get(key) or '').strip()
        if not raw_url:
            continue
        try:
            parsed = urlsplit(raw_url)
            if parsed.hostname in {'127.0.0.1', 'localhost'} and parsed.port:
                return int(parsed.port)
        except ValueError:
            continue
    conn_file = svc.get('connection_file')
    if isinstance(conn_file, str) and conn_file:
        try:
            path = Path(conn_file)
            if path.is_file():
                data = json.loads(path.read_text(encoding='utf8'))
                if isinstance(data, dict):
                    cp = data.get('local_port')
                    if isinstance(cp, int) and not isinstance(cp, bool) and 1 <= cp <= 65535:
                        return cp
                    bu = str(data.get('base_url') or '').strip()
                    if bu:
                        parsed = urlsplit(bu)
                        if parsed.hostname in {'127.0.0.1', 'localhost'} and parsed.port:
                            return int(parsed.port)
        except (OSError, ValueError):
            pass
    return None


def _lightweight_rcc_probe(config, *, session_factory=session) -> dict:
    """Lightweight RCC probe: ONLY GET /api/cli/instances/current + GET /api/cli/account (no /capabilities)."""
    cred = radeon_rcc.load_rcc_credential(config)
    if not cred:
        return {
            'authenticated': False,
            'reason': 'no_token',
            'credits': None,
            'unlimited_credits': False,
            'instance': {},
            'queue': {},
        }
    base = str(cred.get('base_url') or radeon_rcc.RCC_SITES[radeon_rcc.DEFAULT_RCC_SITE]).rstrip('/')
    hdr = radeon_rcc._rcc_headers(cred['access_token'])
    client = session_factory()
    try:
        r_inst = client.get(f'{base}/api/cli/instances/current', headers=hdr, timeout=10)
        if r_inst.status_code in {401, 403}:
            return {
                'authenticated': False,
                'reason': 'token_expired',
                'credits': None,
                'unlimited_credits': False,
                'instance': {},
                'queue': {},
            }
        if r_inst.status_code == 404:
            inst = {'status': 'not_found'}
        elif r_inst.ok:
            inst = r_inst.json() if r_inst.content else {}
            if not isinstance(inst, dict):
                inst = {}
        else:
            return {
                'authenticated': False,
                'reason': f'http_{r_inst.status_code}',
                'credits': None,
                'unlimited_credits': False,
                'instance': {},
                'queue': {},
            }

        r_acc = client.get(f'{base}/api/cli/account', headers=hdr, timeout=10)
        if r_acc.status_code in {401, 403}:
            return {
                'authenticated': False,
                'reason': 'token_expired',
                'credits': None,
                'unlimited_credits': False,
                'instance': {},
                'queue': {},
            }
        if not r_acc.ok:
            return {
                'authenticated': False,
                'reason': f'http_{r_acc.status_code}',
                'credits': None,
                'unlimited_credits': False,
                'instance': {},
                'queue': {},
            }
        acc = r_acc.json() if r_acc.content else {}
        if not isinstance(acc, dict):
            acc = {}
        credits = acc.get('credits')
        if credits is None and isinstance(acc.get('account'), dict):
            credits = acc['account'].get('credits')
        unlimited = bool(
            acc.get('unlimited_credits')
            or (isinstance(acc.get('account'), dict) and acc['account'].get('unlimited_credits'))
        )
        return {
            'authenticated': True,
            'credits': float(credits) if isinstance(credits, (int, float)) and not isinstance(credits, bool) else None,
            'unlimited_credits': unlimited,
            'instance': inst,
            'queue': radeon_rcc.extract_rcc_queue_info(inst),
        }
    except (requests.RequestException, ValueError) as exc:
        return {
            'authenticated': False,
            'reason': f'network_error:{type(exc).__name__}',
            'credits': None,
            'unlimited_credits': False,
            'instance': {},
            'queue': {},
        }
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass


class RadeonReconciler:
    """Reconciles bridges, runs Radeon Jupyter keepalive, probes RCC on failures, and gates auto-requeue."""

    def __init__(
        self,
        config,
        delivery,
        manager,
        metrics,
        *,
        bridge_manager=None,
        broadcast=None,
        rcc_probe_fn=None,
        rcc_cancel_fn=None,
        clock_mono=time.monotonic,
        clock_wall=time.time,
        reconcile_interval_sec: float = DEFAULT_RECONCILE_INTERVAL_SEC,
        keepalive_interval_sec: float = DEFAULT_KEEPALIVE_INTERVAL_SEC,
        queue_timeout_sec: float | None = None,
        queue_heartbeat_interval_sec: float | None = None,
        queue_probe_interval_sec: float = DEFAULT_QUEUE_PROBE_INTERVAL_SEC,
    ):
        self.config = config
        self.delivery = delivery
        self.manager = manager
        self.metrics = metrics
        self.bridge_manager = bridge_manager
        self.broadcast = broadcast or (lambda *a, **kw: None)
        self.rcc_probe_fn = rcc_probe_fn or _lightweight_rcc_probe
        self.rcc_cancel_fn = rcc_cancel_fn if rcc_cancel_fn is not None else radeon_rcc.rcc_delete_instance
        self.clock_mono = clock_mono
        self.clock_wall = clock_wall
        self.reconcile_interval_sec = max(0.0, float(reconcile_interval_sec))
        self.keepalive_interval_sec = max(0.0, float(keepalive_interval_sec))
        self._explicit_queue_timeout_sec = queue_timeout_sec
        self._explicit_queue_heartbeat_sec = queue_heartbeat_interval_sec
        self.queue_probe_interval_sec = max(0.0, float(queue_probe_interval_sec))
        self._requeue_clock = (
            clock_wall if (clock_mono is time.monotonic and clock_wall is not time.time) else clock_mono
        )

        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='radeon-reconcile')
        self.lock = threading.RLock()
        self._state: dict[str, dict] = {}
        self._last_probe_mono: dict[str, float] = {}
        self._net_error_streak: dict[str, int] = {}
        self._alerts: list[dict] = []
        self._requeue_ts: list[float] = []
        self._queue_state: dict[str, dict] = {}
        self._queue_timed_out: dict[str, dict] = {}

    def shutdown(self, wait: bool = False) -> None:
        try:
            self.executor.shutdown(wait=wait, cancel_futures=True)
        except TypeError:
            self.executor.shutdown(wait=wait)

    def alerts_snapshot(self) -> list[dict]:
        with self.lock:
            return copy.deepcopy(self._alerts)

    def clear_alert(self, service_id: str) -> None:
        if not service_id:
            return
        with self.lock:
            self._alerts = [a for a in self._alerts if a.get('service_id') != service_id]

    def queue_status_snapshot(self) -> dict[str, dict]:
        """Return active and recently timed-out Radeon deployment queue telemetry for UI/logs."""
        with self.lock:
            out: dict[str, dict] = {}
            for key, st in self._queue_state.items():
                out[key] = {k: copy.deepcopy(v) for k, v in st.items() if not k.startswith('_')}
            for key, st in self._queue_timed_out.items():
                if key not in out:
                    out[key] = {k: copy.deepcopy(v) for k, v in st.items() if not k.startswith('_')}
            return out

    def _resolve_queue_timeout_sec(self) -> float | None:
        if self._explicit_queue_timeout_sec is not None:
            val = float(self._explicit_queue_timeout_sec)
            return val if val > 0 else None
        gw = self._gateway_settings()
        for raw in (
            gw.get('radeon_queue_timeout_sec'),
            (self.config or {}).get('radeon_queue_timeout_sec') if isinstance(self.config, dict) else None,
            os.environ.get('AETHERHUB_RADEON_QUEUE_TIMEOUT_SEC'),
        ):
            if raw is False:
                return None
            if raw is None or raw == '':
                continue
            try:
                num = float(raw)
            except (TypeError, ValueError):
                continue
            if num <= 0:
                return None
            return num
        return DEFAULT_QUEUE_TIMEOUT_SEC if DEFAULT_QUEUE_TIMEOUT_SEC > 0 else None

    def _resolve_queue_heartbeat_sec(self) -> float:
        if self._explicit_queue_heartbeat_sec is not None:
            return max(1.0, float(self._explicit_queue_heartbeat_sec))
        for raw in (
            (self.config or {}).get('radeon_queue_heartbeat_sec') if isinstance(self.config, dict) else None,
            os.environ.get('AETHERHUB_RADEON_QUEUE_HEARTBEAT_SEC'),
        ):
            if raw is None or raw == '':
                continue
            try:
                num = float(raw)
                if num > 0:
                    return max(1.0, num)
            except (TypeError, ValueError):
                continue
        return DEFAULT_QUEUE_HEARTBEAT_SEC

    @staticmethod
    def _format_duration_zh(seconds: float) -> str:
        total = max(0, int(round(seconds)))
        mins, secs = divmod(total, 60)
        if mins >= 60:
            hrs, mins = divmod(mins, 60)
            return f'{hrs} 小时 {mins} 分 {secs} 秒'
        if mins >= 1:
            return f'{mins} 分 {secs} 秒'
        return f'{secs} 秒'

    @staticmethod
    def _extract_pool_capacity(probe: dict) -> dict:
        if not isinstance(probe, dict):
            return {
                'pool_status': 'probe_unavailable',
                'pool_status_label': '池状态暂不可用',
                'queue_position': None,
                'queue_size': None,
                'pool_available_slots': None,
                'phase': '',
                'gpu_allocated': False,
                'remote_instance_status': '',
                'credits_remaining': None,
            }
        if probe.get('authenticated') is not True:
            reason = str(probe.get('reason') or '')
            if reason == 'token_expired':
                return {
                    'pool_status': 'auth_expired',
                    'pool_status_label': 'RCC 授权已过期',
                    'queue_position': None,
                    'queue_size': None,
                    'pool_available_slots': None,
                    'phase': 'auth_expired',
                    'gpu_allocated': False,
                    'remote_instance_status': '',
                    'credits_remaining': None,
                }
            return {
                'pool_status': 'probe_unavailable',
                'pool_status_label': '池余量探测暂不可用',
                'queue_position': None,
                'queue_size': None,
                'pool_available_slots': None,
                'phase': reason,
                'gpu_allocated': False,
                'remote_instance_status': '',
                'credits_remaining': None,
            }

        inst = probe.get('instance') if isinstance(probe.get('instance'), dict) else {}
        qinfo = probe.get('queue') if isinstance(probe.get('queue'), dict) else radeon_rcc.extract_rcc_queue_info(inst)
        inst_status = str(inst.get('status') or qinfo.get('status') or '').strip().lower()
        phase = str(qinfo.get('phase') or inst.get('phase') or inst_status).strip().lower()
        qpos = qinfo.get('queue_position')
        qsize = qinfo.get('queue_size')
        credits = probe.get('credits')
        credits_val = float(credits) if isinstance(credits, (int, float)) and not isinstance(credits, bool) else None

        # Check explicit pool capacity fields if provided by RCC API or mocks.
        avail = None
        for src in (probe, inst, qinfo):
            if not isinstance(src, dict):
                continue
            for key in ('pool_available_slots', 'available_slots', 'free_gpus', 'remaining_slots', 'pool_available'):
                raw = src.get(key)
                if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                    avail = max(0, int(raw))
                    break
            if avail is not None:
                break
        if avail is None and isinstance(qpos, int) and isinstance(qsize, int):
            avail = max(0, qsize - qpos)

        gpu_allocated = bool(
            inst.get('ready') is True
            or inst_status in ALIVE_INSTANCE_STATUSES
            or qinfo.get('gpu_allocated') is True
        )

        if gpu_allocated:
            p_status = 'gpu_allocated'
            p_label = '已分配 GPU'
        elif inst_status in {'pool_full', 'pool_wait_full', 'launch_queue_full'} or avail == 0 or inst_status in RECLAIMED_INSTANCE_STATUSES:
            p_status = 'pool_full'
            if isinstance(qpos, int) and isinstance(qsize, int):
                p_label = f'资源池满员（排队 #{qpos}/{qsize}，余量 0）'
            else:
                p_label = '资源池满员（暂无空余 GPU）'
        elif inst_status in QUEUED_INSTANCE_STATUSES or phase == 'waiting_for_gpu':
            p_status = 'queued_waiting'
            if isinstance(qpos, int) and isinstance(qsize, int):
                p_label = f'排队中（#{qpos}/{qsize}）'
            elif isinstance(qpos, int):
                p_label = f'排队第 {qpos} 位'
            else:
                p_label = f'等待分配 GPU（{phase or inst_status}）'
        else:
            p_status = 'waiting'
            p_label = f'等待空位（{inst_status or "unknown"}）'

        return {
            'pool_status': p_status,
            'pool_status_label': p_label,
            'queue_position': qpos,
            'queue_size': qsize,
            'pool_available_slots': avail,
            'phase': phase,
            'gpu_allocated': gpu_allocated,
            'remote_instance_status': inst_status,
            'credits_remaining': credits_val,
        }

    def _list_queued_radeon_rows(self) -> list[dict]:
        """Collect Radeon batch rows currently waiting for a GPU slot (queued or pre-allocation running)."""
        if self.delivery is None:
            return []
        data = getattr(self.delivery, 'data', None)
        if not isinstance(data, dict):
            return []
        lock = getattr(self.delivery, 'lock', None)
        if lock is not None:
            with lock:
                batches = copy.deepcopy(data.get('batches') or {})
        else:
            batches = copy.deepcopy(data.get('batches') or {})
        rows_out: list[dict] = []
        if not isinstance(batches, dict):
            return rows_out
        for batch_id, batch in batches.items():
            if not isinstance(batch, dict):
                continue
            for idx, row in enumerate(batch.get('rows') or []):
                if not isinstance(row, dict):
                    continue
                if row.get('machine') != 'radeon':
                    continue
                state = str(row.get('state') or '').strip().lower()
                if state not in {'queued', 'running'}:
                    continue
                msg = str(row.get('message') or '')
                if state == 'running' and any(hint in msg for hint in _POST_ALLOCATION_STAGE_HINTS):
                    continue
                rows_out.append({
                    'key': f'{batch_id}:{idx}',
                    'batch_id': str(batch_id),
                    'row_index': idx,
                    'job_id': str(row.get('job') or ''),
                    'model': str(row.get('model') or ''),
                    'title': str(row.get('title') or row.get('model') or f'radeon-{idx}'),
                    'state': state,
                    'message': msg,
                })
        return rows_out

    def _update_row_and_job_log(
        self,
        batch_id: str,
        row_index: int,
        job_id: str,
        *,
        progress: dict,
        message: str,
        new_state: str | None = None,
        timed_out: bool = False,
    ) -> None:
        if self.delivery is not None and isinstance(getattr(self.delivery, 'data', None), dict):
            lock = getattr(self.delivery, 'lock', None)
            def _apply_row():
                batch = (self.delivery.data.get('batches') or {}).get(batch_id)
                if not isinstance(batch, dict):
                    return
                rows = batch.get('rows') or []
                if not (0 <= row_index < len(rows)) or not isinstance(rows[row_index], dict):
                    return
                row = rows[row_index]
                row['queue_progress'] = copy.deepcopy(progress)
                if new_state:
                    row['state'] = new_state
                    row['message'] = message
                if timed_out:
                    row['queue_timeout'] = True
                    row.pop('job', None)
                save_fn = getattr(self.delivery, 'save', None)
                if callable(save_fn):
                    try:
                        save_fn()
                    except Exception:
                        pass
            if lock is not None:
                with lock:
                    _apply_row()
            else:
                _apply_row()

        if job_id and self.manager is not None:
            runs = getattr(self.manager, 'runs', None)
            m_lock = getattr(self.manager, 'lock', None)
            if isinstance(runs, dict):
                def _append_log():
                    run = runs.get(job_id)
                    if run is None:
                        return
                    val = getattr(run, 'value', None)
                    if not isinstance(val, dict):
                        return
                    logs = val.setdefault('logs', [])
                    logs.append(f'[radeon-queue] {message}')
                    if len(logs) > 300:
                        del logs[:-300]
                if m_lock is not None:
                    with m_lock:
                        _append_log()
                else:
                    _append_log()

    def _cancel_timed_out_deployment(self, item: dict, cap: dict) -> dict:
        """Cleanly cancel the local waiting job and release any unallocated remote RCC queue reservation."""
        job_id = item.get('job_id') or ''
        local_cancelled = False
        remote_cancelled = False

        if job_id and self.manager is not None:
            stop_fn = getattr(self.manager, 'stop', None)
            if callable(stop_fn):
                try:
                    stop_fn(job_id)
                    local_cancelled = True
                except Exception:
                    pass
            if not local_cancelled:
                runs = getattr(self.manager, 'runs', None)
                if isinstance(runs, dict) and job_id in runs:
                    cancel_ev = getattr(runs[job_id], 'cancel', None)
                    if cancel_ev is not None and hasattr(cancel_ev, 'set'):
                        cancel_ev.set()
                        local_cancelled = True

        remote_st = str(cap.get('remote_instance_status') or '').lower()
        if (
            not cap.get('gpu_allocated')
            and remote_st in QUEUED_INSTANCE_STATUSES
            and callable(self.rcc_cancel_fn)
        ):
            try:
                res = self.rcc_cancel_fn(self.config)
                remote_cancelled = bool(isinstance(res, dict) and res.get('destroyed'))
            except Exception as exc:
                log.warning('Failed to withdraw remote Radeon queue reservation on timeout: %s', exc)

        return {'local_cancelled': local_cancelled, 'remote_cancelled': remote_cancelled}

    def _reconcile_queued_deployments(
        self,
        now_mono: float,
        now_wall: float,
        *,
        rcc_probe_cache: dict | None = None,
    ) -> tuple[dict[str, dict], dict | None]:
        """Track Radeon queued deployments, emit periodic heartbeats, and enforce configurable queue timeout."""
        queued_rows = self._list_queued_radeon_rows()
        active_keys = {item['key'] for item in queued_rows}

        with self.lock:
            for stale_key in list(self._queue_state.keys()):
                if stale_key not in active_keys:
                    self._queue_state.pop(stale_key, None)
            if len(self._queue_timed_out) > 20:
                for old_key in list(self._queue_timed_out.keys())[:-20]:
                    self._queue_timed_out.pop(old_key, None)

        if not queued_rows:
            return {}, rcc_probe_cache

        timeout_sec = self._resolve_queue_timeout_sec()
        heartbeat_sec = self._resolve_queue_heartbeat_sec()
        out: dict[str, dict] = {}
        any_release_broadcast = False

        for item in queued_rows:
            key = item['key']
            with self.lock:
                st = self._queue_state.get(key)
                if st is None or st.get('job_id') != item['job_id']:
                    st = {
                        'key': key,
                        'batch_id': item['batch_id'],
                        'row_index': item['row_index'],
                        'job_id': item['job_id'],
                        'model': item['model'],
                        'title': item['title'],
                        'queued_at_wall': round(now_wall, 2),
                        '_queued_at_mono': now_mono,
                        '_last_progress_mono': now_mono,
                        '_last_heartbeat_mono': None,
                        '_last_probe_mono': None,
                        'poll_count': 0,
                        'heartbeat_count': 0,
                        'progress_advances': 0,
                        'best_queue_position': None,
                        'status': 'waiting',
                        'pool_status': 'waiting',
                        'pool_status_label': '等待空位',
                        'queue_position': None,
                        'queue_size': None,
                        'pool_available_slots': None,
                        'credits_remaining': None,
                        'phase': '',
                        '_remote_instance_status': '',
                        'gpu_allocated': False,
                    }
                    self._queue_state[key] = st
                    self._queue_timed_out.pop(key, None)

                st['poll_count'] = int(st['poll_count']) + 1
                elapsed_sec = max(0.0, now_mono - float(st['_queued_at_mono']))
                stall_sec = max(0.0, now_mono - float(st.get('_last_progress_mono', st['_queued_at_mono'])))
                st['elapsed_sec'] = round(elapsed_sec, 1)
                st['stall_sec'] = round(stall_sec, 1)
                st['timeout_sec'] = round(timeout_sec, 1) if timeout_sec is not None else None
                st['remaining_sec'] = (
                    round(max(0.0, timeout_sec - stall_sec), 1)
                    if timeout_sec is not None
                    else None
                )
                last_probe = st.get('_last_probe_mono')
                will_timeout = timeout_sec is not None and stall_sec >= timeout_sec
                will_heartbeat = (
                    st.get('_last_heartbeat_mono') is None
                    or (now_mono - float(st['_last_heartbeat_mono'])) >= heartbeat_sec
                )
                need_probe = (
                    last_probe is None
                    or will_timeout
                    or (now_mono - float(last_probe)) >= self.queue_probe_interval_sec
                )

            if need_probe:
                if rcc_probe_cache is None:
                    try:
                        rcc_probe_cache = self.rcc_probe_fn(self.config) or {}
                    except Exception as exc:
                        rcc_probe_cache = {
                            'authenticated': False,
                            'reason': f'network_error:{type(exc).__name__}',
                        }
                cap = self._extract_pool_capacity(rcc_probe_cache)
                with self.lock:
                    prev_pool_status = str(st.get('pool_status') or '')
                    prev_best = st.get('best_queue_position')
                    st['_last_probe_mono'] = now_mono
                    st['pool_status'] = cap['pool_status']
                    st['pool_status_label'] = cap['pool_status_label']
                    st['queue_position'] = cap['queue_position']
                    st['queue_size'] = cap['queue_size']
                    st['pool_available_slots'] = cap['pool_available_slots']
                    st['credits_remaining'] = cap['credits_remaining']
                    st['phase'] = cap['phase']
                    st['_remote_instance_status'] = cap['remote_instance_status']
                    st['gpu_allocated'] = cap['gpu_allocated']
                    # Progress-aware reset: advancing queue position or entering official queue resets stall clock.
                    qpos_now = cap.get('queue_position')
                    progressed = False
                    if isinstance(qpos_now, int) and qpos_now >= 1:
                        if prev_best is None:
                            st['best_queue_position'] = qpos_now
                        elif qpos_now < int(prev_best):
                            st['best_queue_position'] = qpos_now
                            progressed = True
                    if prev_pool_status == 'pool_full' and cap['pool_status'] in {'queued', 'allocating', 'starting'}:
                        progressed = True
                    if progressed:
                        st['_last_progress_mono'] = now_mono
                        st['progress_advances'] = int(st.get('progress_advances') or 0) + 1
                    stall_sec = max(0.0, now_mono - float(st.get('_last_progress_mono', st['_queued_at_mono'])))
                    st['stall_sec'] = round(stall_sec, 1)
                    st['remaining_sec'] = (
                        round(max(0.0, timeout_sec - stall_sec), 1)
                        if timeout_sec is not None
                        else None
                    )
                    will_timeout = timeout_sec is not None and stall_sec >= timeout_sec
            else:
                with self.lock:
                    cap = {
                        'pool_status': st['pool_status'],
                        'pool_status_label': st['pool_status_label'],
                        'queue_position': st['queue_position'],
                        'queue_size': st['queue_size'],
                        'pool_available_slots': st['pool_available_slots'],
                        'credits_remaining': st['credits_remaining'],
                        'phase': st['phase'],
                        'remote_instance_status': st.get('_remote_instance_status', ''),
                        'gpu_allocated': bool(st.get('gpu_allocated')),
                    }

            if cap['gpu_allocated']:
                with self.lock:
                    st['status'] = 'allocated'
                    st['message'] = f"Radeon GPU 已分配就绪（累计排队 {self._format_duration_zh(elapsed_sec)}，轮询 {st['poll_count']} 次）"
                    snap_item = {k: copy.deepcopy(v) for k, v in st.items() if not k.startswith('_')}
                    self._queue_state.pop(key, None)
                out[key] = snap_item
                continue

            if will_timeout:
                assert timeout_sec is not None
                teardown = self._cancel_timed_out_deployment(item, cap)
                reason = (
                    f"Radeon Cloud 排队等待超时（已等待 {self._format_duration_zh(elapsed_sec)}，"
                    f"超过上限 {self._format_duration_zh(timeout_sec)}，累计轮询 {st['poll_count']} 次，"
                    f"当前池状态：{cap['pool_status_label']}），已干净中止排队；请稍后重试或切换其他算力节点。"
                )
                with self.lock:
                    st['status'] = 'timed_out'
                    st['timed_out_at'] = round(now_wall, 2)
                    st['reason'] = reason
                    st['message'] = reason
                    st['local_cancelled'] = teardown['local_cancelled']
                    st['remote_cancelled'] = teardown['remote_cancelled']
                    snap_item = {k: copy.deepcopy(v) for k, v in st.items() if not k.startswith('_')}
                    self._queue_state.pop(key, None)
                    self._queue_timed_out[key] = snap_item

                log.warning(
                    'Radeon deployment queue timed out (%s): elapsed=%.1fs timeout=%.1fs polls=%s pool=%s',
                    key,
                    elapsed_sec,
                    timeout_sec,
                    snap_item['poll_count'],
                    cap['pool_status'],
                )
                self._update_row_and_job_log(
                    item['batch_id'],
                    item['row_index'],
                    item['job_id'],
                    progress=snap_item,
                    message=reason,
                    new_state='attention',
                    timed_out=True,
                )
                self._emit_alert({
                    'ts': round(now_wall, 2),
                    'kind': 'radeon_queue_timeout',
                    'service_id': f"queue:{key}",
                    'batch_id': item['batch_id'],
                    'row_index': item['row_index'],
                    'machine': 'radeon',
                    'title': item['title'],
                    'message': reason,
                    'elapsed_sec': snap_item['elapsed_sec'],
                    'timeout_sec': snap_item['timeout_sec'],
                    'poll_count': snap_item['poll_count'],
                    'pool_status': cap['pool_status'],
                    'queue_position': cap['queue_position'],
                    'queue_size': cap['queue_size'],
                    'pool_available_slots': cap['pool_available_slots'],
                    'credits_remaining': cap['credits_remaining'],
                    'local_cancelled': teardown['local_cancelled'],
                    'remote_cancelled': teardown['remote_cancelled'],
                })
                try:
                    self.broadcast('radeon_queue_timeout', copy.deepcopy(snap_item))
                except Exception:
                    pass
                any_release_broadcast = True
                out[key] = snap_item
                continue

            if will_heartbeat:
                rem_part = (
                    f"，无进展剩余超时 {self._format_duration_zh(max(0.0, timeout_sec - stall_sec))}"
                    if timeout_sec is not None
                    else ''
                )
                hb_msg = (
                    f"Radeon 排队心跳：已等待 {self._format_duration_zh(elapsed_sec)}"
                    f"（轮询 {st['poll_count']} 次，当前池状态：{cap['pool_status_label']}{rem_part}）"
                )
                with self.lock:
                    st['_last_heartbeat_mono'] = now_mono
                    st['heartbeat_count'] = int(st['heartbeat_count']) + 1
                    st['last_heartbeat_at'] = round(now_wall, 2)
                    st['message'] = hb_msg
                    snap_item = {k: copy.deepcopy(v) for k, v in st.items() if not k.startswith('_')}
                log.info(
                    'Radeon queue heartbeat (%s): elapsed=%.1fs polls=%s heartbeats=%s pool=%s avail=%s',
                    key,
                    elapsed_sec,
                    snap_item['poll_count'],
                    snap_item['heartbeat_count'],
                    cap['pool_status'],
                    cap['pool_available_slots'],
                )
                self._update_row_and_job_log(
                    item['batch_id'],
                    item['row_index'],
                    item['job_id'],
                    progress=snap_item,
                    message=hb_msg,
                )
                try:
                    self.broadcast('radeon_queue_heartbeat', copy.deepcopy(snap_item))
                except Exception:
                    pass
                out[key] = snap_item
            else:
                with self.lock:
                    out[key] = {k: copy.deepcopy(v) for k, v in st.items() if not k.startswith('_')}

        if any_release_broadcast:
            try:
                self.broadcast('release')
            except Exception:
                pass
        return out, rcc_probe_cache

    def _emit_alert(self, alert: dict) -> bool:
        """Deduplicate by (service_id, kind); insert newest first (capped at MAX_ALERTS) and broadcast."""
        sid = alert.get('service_id')
        kind = alert.get('kind')
        with self.lock:
            for existing in self._alerts:
                if existing.get('service_id') == sid and existing.get('kind') == kind:
                    existing.update({
                        k: v for k, v in alert.items() if k != 'id'
                    })
                    return False
            entry = dict(alert)
            entry.setdefault('id', uuid.uuid4().hex[:16])
            self._alerts.insert(0, entry)
            del self._alerts[MAX_ALERTS:]
        try:
            self.broadcast('alert', copy.deepcopy(entry))
        except Exception:
            pass
        return True

    def _gateway_settings(self) -> dict:
        if self.delivery is None:
            return {}
        for attr in ('gateway_settings_snapshot', 'get_gateway_settings'):
            fn = getattr(self.delivery, attr, None)
            if callable(fn):
                try:
                    res = fn()
                    if isinstance(res, dict):
                        return res
                except Exception:
                    pass
        data = getattr(self.delivery, 'data', None)
        if isinstance(data, dict) and isinstance(data.get('gateway_settings'), dict):
            return dict(data['gateway_settings'])
        return {}

    def _recent_traffic_ok(self, sid: str, now_wall: float) -> bool:
        if self.metrics is None:
            return False
        try:
            snap = self.metrics.snapshot()
        except Exception:
            return False
        if not isinstance(snap, dict):
            return False
        svcs_map = snap.get('services') if isinstance(snap.get('services'), dict) else snap
        m_info = svcs_map.get(sid) if isinstance(svcs_map, dict) else None
        if not isinstance(m_info, dict):
            return False
        last_used = m_info.get('last_used_at')
        if not isinstance(last_used, (int, float)) or isinstance(last_used, bool) or last_used <= 0:
            return False
        return (now_wall - float(last_used)) <= RECENT_TRAFFIC_WINDOW_SEC

    def _has_active_stop_job(self) -> bool:
        if self.manager is None:
            return False
        recent_fn = getattr(self.manager, 'recent', None)
        if callable(recent_fn):
            try:
                for job in recent_fn() or []:
                    if (
                        isinstance(job, dict)
                        and job.get('state') in {'running', 'cancelling'}
                        and job.get('action') in STOP_JOB_ACTIONS
                    ):
                        return True
            except Exception:
                pass
        blocks_fn = getattr(self.manager, 'blocks', None)
        if callable(blocks_fn):
            try:
                if blocks_fn({'radeon'}):
                    return True
            except Exception:
                return True
        return False

    def _build_requeue_row(self, sid: str, svc: dict) -> dict | None:
        row = None
        find_row = getattr(self.delivery, 'find_service_row', None)
        if callable(find_row):
            try:
                row = find_row(sid)
            except Exception:
                row = None
        kind = svc.get('kind')
        if kind == 'webapp':
            model_id = svc.get('preset_id') or (row.get('model') if isinstance(row, dict) else None)
            if not model_id and svc.get('space_id'):
                model_id = f"space:{svc['space_id']}"
            if not model_id:
                return None
            return {'machine': 'radeon', 'model': str(model_id)}
        sel = svc.get('selection') if isinstance(svc.get('selection'), dict) else {}
        model_id = (
            sel.get('model')
            or (row.get('model') if isinstance(row, dict) else None)
            or svc.get('model')
        )
        if not model_id:
            return None
        requeue_row: dict = {'machine': 'radeon', 'model': str(model_id)}
        ctx = sel.get('context') or svc.get('context') or (row.get('context') if isinstance(row, dict) else None)
        if isinstance(ctx, int) and not isinstance(ctx, bool) and ctx >= 1024:
            requeue_row['context'] = ctx
        return requeue_row

    def _maybe_auto_requeue(
        self,
        sid: str,
        svc: dict,
        *,
        credits: float | None,
        unlimited_credits: bool,
        now_wall: float,
    ) -> tuple[bool, str]:
        """Enforce all 5 hard gates before auto-requeueing a reclaimed Radeon service."""
        gw_settings = self._gateway_settings()
        if gw_settings.get('auto_requeue_radeon') is not True:
            return False, 'disabled'

        # Gate 1: Credits floor
        raw_floor = gw_settings.get('radeon_min_credits_floor', DEFAULT_MIN_CREDITS_FLOOR)
        try:
            min_floor = max(0.0, float(raw_floor))
        except (TypeError, ValueError):
            min_floor = DEFAULT_MIN_CREDITS_FLOOR
        if not unlimited_credits:
            if not isinstance(credits, (int, float)) or isinstance(credits, bool) or float(credits) < min_floor:
                return False, 'below_credits_floor'

        # Gate 2: Recent traffic within last 3600s (never requeue an idle GPU)
        if not self._recent_traffic_ok(sid, now_wall):
            return False, 'idle_no_recent_traffic'

        # Gate 3: Rate limit (max 2 requeues per 6h AND >= 600s cooldown)
        rq_now = float(self._requeue_clock())
        with self.lock:
            self._requeue_ts = [t for t in self._requeue_ts if (rq_now - t) < REQUEUE_WINDOW_SEC]
            if len(self._requeue_ts) >= REQUEUE_MAX_PER_WINDOW:
                return False, 'rate_limit_window'
            if self._requeue_ts and (rq_now - self._requeue_ts[-1]) < REQUEUE_COOLDOWN_SEC:
                return False, 'rate_limit_cooldown'

        # Gate 4: Manual stop / shutdown suppression + resource lock check
        if self._has_active_stop_job():
            return False, 'suppressed_active_job'
        last_manual = float(getattr(self.delivery, 'last_manual_stop_at', 0.0) or 0.0)
        if last_manual > 0.0 and (now_wall - last_manual) <= MANUAL_STOP_SUPPRESS_SEC:
            return False, 'suppressed_recent_manual_stop'

        # Gate 5: Build requeue spec, dismiss reclaimed service first, then submit
        requeue_row = self._build_requeue_row(sid, svc)
        if not requeue_row or self.delivery is None:
            return False, 'missing_requeue_spec'

        try:
            try:
                self.delivery.dismiss_service(sid, manual=False)
            except TypeError:
                self.delivery.dismiss_service(sid)
            self.delivery.submit({'rows': [requeue_row]})
        except Exception as exc:
            return False, f'submit_failed:{type(exc).__name__}'

        with self.lock:
            self._requeue_ts.append(rq_now)
        return True, 'requeued'

    def _apply_cached_health(self, h: dict, cached: dict, bridge_alive: bool | None) -> None:
        if bridge_alive is not None:
            h['bridge_alive'] = bridge_alive
        if cached.get('remote_status'):
            h['remote_status'] = cached['remote_status']
        if 'credits_remaining' in cached:
            h['credits_remaining'] = cached['credits_remaining']
        if cached.get('reconciled_at') is not None:
            h['reconciled_at'] = cached['reconciled_at']
        if cached.get('reclaim_reason'):
            h['reclaim_reason'] = cached['reclaim_reason']
        if cached.get('remote_status') == 'reclaimed':
            h['unreachable'] = True
            h['bridge_alive'] = False
            if cached.get('label'):
                h['label'] = cached['label']
        elif cached.get('remote_status') == 'auth_expired' and cached.get('label'):
            h['label'] = cached['label']

    def tick(self, services_snapshot: dict, health_services: dict) -> dict:
        """Run bridge reconciliation, Radeon keepalive, throttled RCC probe, and alert/requeue logic."""
        services = services_snapshot if isinstance(services_snapshot, dict) else {}
        health = health_services if isinstance(health_services, dict) else {}
        now_mono = float(self.clock_mono())
        now_wall = float(self.clock_wall())

        ready_services = {
            sid: svc
            for sid, svc in services.items()
            if isinstance(svc, dict) and svc.get('status') == 'ready'
        }
        ready_ids = set(ready_services.keys())

        # 1) Prune state for stopped/dismissed or re-deployed services and clear stale alerts
        with self.lock:
            for stale_sid in list(self._state.keys()):
                if stale_sid not in ready_ids:
                    self._state.pop(stale_sid, None)
                    self._last_probe_mono.pop(stale_sid, None)
                    self._net_error_streak.pop(stale_sid, None)
                else:
                    cur_svc = ready_services[stale_sid]
                    cur_stamp = (cur_svc.get('started_at'), cur_svc.get('verified_at'))
                    prev_stamp = self._state[stale_sid].get('_service_stamp')
                    if prev_stamp is not None and cur_stamp != prev_stamp:
                        self._state.pop(stale_sid, None)
                        self._last_probe_mono.pop(stale_sid, None)
                        self._net_error_streak.pop(stale_sid, None)
                        self._alerts = [a for a in self._alerts if a.get('service_id') != stale_sid]
            self._alerts = [
                a for a in self._alerts
                if a.get('kind') in {'radeon_requeued', 'radeon_queue_timeout'} or a.get('service_id') in ready_ids
            ]

        # Clear alerts and reset state for any service that recovered (ready is True)
        any_radeon_ready = False
        for sid, svc in ready_services.items():
            h = health.get(sid)
            if isinstance(h, dict) and h.get('ready') is True:
                with self.lock:
                    self._state.pop(sid, None)
                    self._last_probe_mono.pop(sid, None)
                    self._net_error_streak.pop(sid, None)
                self.clear_alert(sid)
                if svc.get('machine') == 'radeon':
                    any_radeon_ready = True
                    with self.lock:
                        self._alerts = [a for a in self._alerts if a.get('kind') != 'radeon_requeued']

        # 2) Heal dead Radeon / ModelScope bridges via BridgeManager (skipping confirmed reclaimed services)
        with self.lock:
            reclaimed_ids = {
                sid for sid, st in self._state.items()
                if st.get('remote_status') == 'reclaimed'
            }
        reconcilable_services = {
            sid: svc for sid, svc in ready_services.items()
            if sid not in reclaimed_ids and svc.get('remote_status') != 'reclaimed'
        }
        bridge_reconcile: dict = {}
        if self.bridge_manager is not None and reconcilable_services:
            try:
                bridge_reconcile = self.bridge_manager.reconcile_bridges(reconcilable_services) or {}
            except Exception:
                bridge_reconcile = {}

        # 3) Run Radeon Jupyter HTTP keepalive whenever any non-reclaimed active Radeon service exists
        radeon_ready_services = {
            sid: svc for sid, svc in ready_services.items() if svc.get('machine') == 'radeon'
        }
        active_radeon_services = {
            sid: svc for sid, svc in radeon_ready_services.items()
            if sid not in reclaimed_ids and svc.get('remote_status') != 'reclaimed'
        }
        keepalive_results: dict = {}
        if self.bridge_manager is not None and active_radeon_services:
            try:
                keepalive_results = self.bridge_manager.ping_active_radeon_keepalive(
                    interval_sec=self.keepalive_interval_sec,
                ) or {}
            except Exception:
                keepalive_results = {}

        # 4) Reconcile failing Radeon services via throttled RCC probe
        rcc_probe_cache: dict | None = None
        reconciled_out: dict[str, dict] = {}

        for sid, svc in radeon_ready_services.items():
            h = health.get(sid)
            if not isinstance(h, dict):
                continue

            local_port = _service_local_port(svc)
            bstat = {}
            if self.bridge_manager is not None and local_port is not None:
                try:
                    bstat = self.bridge_manager.get_bridge_status(local_port) or {}
                except Exception:
                    bstat = {}
            bridge_alive = bool(bstat.get('alive')) if bstat else None

            if h.get('ready') is True:
                h['remote_status'] = 'alive'
                if bridge_alive is not None:
                    h['bridge_alive'] = bridge_alive
                reconciled_out[sid] = {'remote_status': 'alive', 'bridge_alive': bridge_alive}
                continue

            is_failing = (
                h.get('ready') is False
                and (
                    int(h.get('consecutive_failures') or 0) >= 2
                    or h.get('unreachable') is True
                    or h.get('status_code') in {502, 530}
                )
            )
            if not is_failing:
                with self.lock:
                    cached = dict(self._state.get(sid) or {})
                self._apply_cached_health(h, cached, bridge_alive)
                continue

            # Strict monotonic throttle (NEVER bypassed on repeated probe failures) + network backoff
            with self.lock:
                last_mono = self._last_probe_mono.get(sid)
                streak = self._net_error_streak.get(sid, 0)
                effective_interval = (
                    min(MAX_NET_BACKOFF_SEC, self.reconcile_interval_sec * (2 ** min(streak, 3)))
                    if streak > 0 and self.reconcile_interval_sec > 0
                    else self.reconcile_interval_sec
                )
                throttled = last_mono is not None and (now_mono - last_mono) < effective_interval
                if not throttled:
                    self._last_probe_mono[sid] = now_mono
                cached = dict(self._state.get(sid) or {})

            if throttled:
                self._apply_cached_health(h, cached, bridge_alive)
                reconciled_out[sid] = {'throttled': True, **cached}
                continue

            if rcc_probe_cache is None:
                try:
                    rcc_probe_cache = self.rcc_probe_fn(self.config) or {}
                except Exception as exc:
                    rcc_probe_cache = {
                        'authenticated': False,
                        'reason': f'network_error:{type(exc).__name__}',
                    }
            probe = rcc_probe_cache if isinstance(rcc_probe_cache, dict) else {}

            if probe.get('authenticated') is not True:
                reason = str(probe.get('reason') or '')
                if reason == 'token_expired':
                    with self.lock:
                        self._net_error_streak[sid] = 0
                    label = 'Radeon RCC 授权已过期，请重新授权'
                    entry = {
                        'remote_status': 'auth_expired',
                        'reconciled_at': round(now_wall, 2),
                        'label': label,
                    }
                    with self.lock:
                        self._state[sid] = entry
                    self._apply_cached_health(h, entry, bridge_alive)
                    self._emit_alert({
                        'ts': round(now_wall, 2),
                        'kind': 'radeon_auth_expired',
                        'service_id': sid,
                        'machine': 'radeon',
                        'title': svc.get('title', sid),
                        'message': label,
                        'credits_remaining': None,
                        'auto_requeued': False,
                    })
                else:
                    if reason.startswith(('network_error:', 'http_5')):
                        with self.lock:
                            self._net_error_streak[sid] = self._net_error_streak.get(sid, 0) + 1
                    entry = {
                        'remote_status': 'unknown',
                        'reconciled_at': round(now_wall, 2),
                    }
                    with self.lock:
                        self._state[sid] = entry
                    self._apply_cached_health(h, entry, bridge_alive)
                reconciled_out[sid] = dict(entry)
                continue

            # Authenticated RCC response
            with self.lock:
                self._net_error_streak[sid] = 0
            inst = probe.get('instance') if isinstance(probe.get('instance'), dict) else {}
            inst_status = str(inst.get('status') or '').strip().lower()
            credits = probe.get('credits')
            if not isinstance(credits, (int, float)) or isinstance(credits, bool):
                credits = None
            else:
                credits = float(credits)
            unlimited = bool(probe.get('unlimited_credits'))

            if inst.get('ready') is not True and inst_status in RECLAIMED_INSTANCE_STATUSES:
                if self.bridge_manager is not None:
                    try:
                        self.bridge_manager.stop_bridge(service_id=sid, local_port=local_port)
                    except Exception:
                        pass
                label = (
                    f'云端实例已消失/被回收（剩余积分 {credits:.1f}）'
                    if credits is not None
                    else '云端实例已消失/被回收'
                )
                entry = {
                    'remote_status': 'reclaimed',
                    'bridge_alive': False,
                    'credits_remaining': credits,
                    'reconciled_at': round(now_wall, 2),
                    'reclaim_reason': inst_status,
                    'label': label,
                }
                with self.lock:
                    self._state[sid] = {**entry, '_service_stamp': (svc.get('started_at'), svc.get('verified_at'))}
                self._apply_cached_health(h, entry, False)

                requeued, rq_reason = self._maybe_auto_requeue(
                    sid,
                    svc,
                    credits=credits,
                    unlimited_credits=unlimited,
                    now_wall=now_wall,
                )
                self._emit_alert({
                    'ts': round(now_wall, 2),
                    'kind': 'radeon_reclaimed',
                    'service_id': sid,
                    'machine': 'radeon',
                    'title': svc.get('title', sid),
                    'message': label,
                    'credits_remaining': credits,
                    'reclaim_reason': inst_status,
                    'auto_requeued': requeued,
                })
                if requeued:
                    self._emit_alert({
                        'ts': round(now_wall, 2),
                        'kind': 'radeon_requeued',
                        'service_id': sid,
                        'machine': 'radeon',
                        'title': svc.get('title', sid),
                        'message': f"检测到实例被回收，已自动重新排队部署 {svc.get('title', sid)}",
                        'credits_remaining': credits,
                        'auto_requeued': True,
                    })
                reconciled_out[sid] = {**entry, 'auto_requeued': requeued, 'requeue_gate': rq_reason}
            elif inst.get('ready') is True or inst_status in ALIVE_INSTANCE_STATUSES:
                rstatus = 'server_down' if (bstat.get('alive') and bstat.get('connected')) else 'alive'
                entry = {
                    'remote_status': rstatus,
                    'credits_remaining': credits,
                    'reconciled_at': round(now_wall, 2),
                }
                with self.lock:
                    self._state[sid] = entry
                self._apply_cached_health(h, entry, bridge_alive)
                reconciled_out[sid] = dict(entry)
            else:
                entry = {
                    'remote_status': 'unknown',
                    'credits_remaining': credits,
                    'reconciled_at': round(now_wall, 2),
                }
                with self.lock:
                    self._state[sid] = entry
                self._apply_cached_health(h, entry, bridge_alive)
                reconciled_out[sid] = dict(entry)

        # 5) Monitor queued Radeon deployments for periodic progress heartbeats and max queue timeout
        queue_deployments, rcc_probe_cache = self._reconcile_queued_deployments(
            now_mono,
            now_wall,
            rcc_probe_cache=rcc_probe_cache,
        )

        return {
            'bridges': bridge_reconcile,
            'keepalive': keepalive_results,
            'reconciled': reconciled_out,
            'queue_deployments': queue_deployments,
            'alerts': self.alerts_snapshot(),
            'any_radeon_ready': any_radeon_ready,
        }
