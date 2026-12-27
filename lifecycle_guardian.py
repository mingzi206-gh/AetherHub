"""Proactive cloud GPU quota/TTL guardian, warm-standby handover, and zero-downtime stream drain."""
from collections import deque
from datetime import datetime, timezone
import re
import threading
import time

from gateway import Attention

# Default maximum single-session runtime budgets (seconds) for ephemeral/cloud platforms
PLATFORM_SESSION_TTL_SEC: dict[str, int | None] = {
    'kaggle': 12 * 3600,            # Kaggle 12h kernel session cap
    'colab': 12 * 3600,
    'colab-t4': 12 * 3600,          # Colab T4/L4/G4 12h VM cap
    'colab-a100': 12 * 3600,        # Colab Pro A100/H100 session cap
    'modelscope-nvidia': 8 * 3600,  # ModelScope free notebook window
    'modelscope-amd': 8 * 3600,
    'radeon': 12 * 3600,            # Radeon 12h SSO / container lease
    'local-gpu': None,              # Unlimited local hardware
}

DEFAULT_PREEMPT_LEAD_SEC = 20 * 60  # Trigger warm standby 20 min before hard cutoff
DEFAULT_COOLDOWN_SEC = 300          # Min 5 min between auto-spawn attempts per alias
DEFAULT_MAX_DRAIN_SEC = 180         # Max 3 min wait for in-flight streams before stop
DEGRADED_TTFT_MS = 15000            # 15s streaming TTFT indicates severe throttling / stall
DEGRADED_WINDOW_SEC = 300           # 5-minute sliding window for TTFT & server error rate
DEGRADED_MIN_REQUESTS = 4           # Min non-4xx requests in window before error rate triggers
DEGRADED_ERROR_RATE = 0.5           # 5xx / network error rate threshold within window
DEGRADED_SLOW_TTFT_STREAK = 3       # Consecutive slow streaming TTFTs within window before degraded


class SlidingWindowTelemetry:
    """5-minute sliding window tracking upstream 5xx/network error rate and streaming-only TTFT."""

    def __init__(self, *, window_sec: float = DEGRADED_WINDOW_SEC, max_samples_per_service: int = 500):
        self.window_sec = max(1.0, float(window_sec))
        self.max_samples = max(16, int(max_samples_per_service))
        self._lock = threading.Lock()
        self._samples: dict[str, deque[dict]] = {}

    def record(
        self,
        service_id: str,
        *,
        status: int | None = None,
        ttft_ms: float | None = None,
        is_stream: bool = False,
        network_error: bool = False,
        ts: float | None = None,
    ) -> None:
        if not service_id:
            return
        ts_now = float(ts if ts is not None else time.time())
        status_int = int(status) if isinstance(status, (int, float)) and not isinstance(status, bool) else None
        # Exclude 4xx client errors from upstream server-health degradation metrics.
        if not network_error and status_int is not None and 400 <= status_int < 500:
            return
        is_server_error = bool(network_error or (status_int is not None and status_int >= 500))
        # Non-streaming total elapsed latency must NEVER impersonate streaming TTFT.
        stream_ttft = (
            float(ttft_ms)
            if is_stream
            and not is_server_error
            and isinstance(ttft_ms, (int, float))
            and not isinstance(ttft_ms, bool)
            and ttft_ms >= 0
            else None
        )
        cutoff = ts_now - self.window_sec
        with self._lock:
            dq = self._samples.get(service_id)
            if dq is None:
                dq = deque(maxlen=self.max_samples)
                self._samples[service_id] = dq
            dq.append({
                'ts': ts_now,
                'status': status_int,
                'server_error': is_server_error,
                'ttft_ms': stream_ttft,
            })
            while dq and dq[0]['ts'] < cutoff:
                dq.popleft()

    def summary(self, service_id: str, *, now: float | None = None) -> dict:
        ts_now = float(now if now is not None else time.time())
        cutoff = ts_now - self.window_sec
        with self._lock:
            dq = self._samples.get(service_id)
            if not dq:
                return {
                    'window_sec': int(self.window_sec),
                    'window_requests': 0,
                    'window_server_errors': 0,
                    'error_rate': 0.0,
                    'slow_ttft_streak': 0,
                    'window_last_ttft_ms': None,
                }
            while dq and dq[0]['ts'] < cutoff:
                dq.popleft()
            items = list(dq)

        reqs = len(items)
        errs = sum(1 for it in items if it.get('server_error'))
        stream_ttfts = [it['ttft_ms'] for it in items if it.get('ttft_ms') is not None]
        streak = 0
        for val in reversed(stream_ttfts):
            if val >= DEGRADED_TTFT_MS:
                streak += 1
            else:
                break
        return {
            'window_sec': int(self.window_sec),
            'window_requests': reqs,
            'window_server_errors': errs,
            'error_rate': round(errs / reqs, 4) if reqs > 0 else 0.0,
            'slow_ttft_streak': streak,
            'window_last_ttft_ms': round(stream_ttfts[-1], 1) if stream_ttfts else None,
        }


def _summarize_recent_window(
    service_id: str,
    metrics_recent: list[dict] | None,
    *,
    now: float,
    window_sec: float = DEGRADED_WINDOW_SEC,
) -> dict:
    """Compute 5-minute sliding window stats from GatewayMetrics.snapshot()['recent'] as a fallback."""
    cutoff = now - float(window_sec)
    # metrics_recent is newest-first; sort chronologically for streak computation.
    matched = []
    for item in (metrics_recent or ()):
        if not isinstance(item, dict) or item.get('service_id') != service_id:
            continue
        ts = item.get('ts')
        if not isinstance(ts, (int, float)) or isinstance(ts, bool) or float(ts) < cutoff:
            continue
        status = item.get('status')
        status_int = int(status) if isinstance(status, (int, float)) and not isinstance(status, bool) else None
        is_net_err = bool(item.get('network_error'))
        if not is_net_err and status_int is not None and 400 <= status_int < 500:
            continue
        is_server_err = bool(is_net_err or (status_int is not None and status_int >= 500))
        raw_ttft = item.get('ttft_ms')
        ttft = (
            float(raw_ttft)
            if not is_server_err
            and isinstance(raw_ttft, (int, float))
            and not isinstance(raw_ttft, bool)
            and raw_ttft >= 0
            else None
        )
        matched.append((float(ts), is_server_err, ttft))
    matched.sort(key=lambda x: x[0])
    reqs = len(matched)
    errs = sum(1 for _, err, _ in matched if err)
    stream_ttfts = [t for _, _, t in matched if t is not None]
    streak = 0
    for val in reversed(stream_ttfts):
        if val >= DEGRADED_TTFT_MS:
            streak += 1
        else:
            break
    return {
        'window_sec': int(window_sec),
        'window_requests': reqs,
        'window_server_errors': errs,
        'error_rate': round(errs / reqs, 4) if reqs > 0 else 0.0,
        'slow_ttft_streak': streak,
        'window_last_ttft_ms': round(stream_ttfts[-1], 1) if stream_ttfts else None,
    }


def _parse_started_epoch(service: dict, fallback_now: float) -> float:
    raw_started = service.get('started_at')
    if isinstance(raw_started, (int, float)) and raw_started > 0:
        return float(raw_started)
    raw_iso = service.get('verified_at')
    if isinstance(raw_iso, str) and raw_iso:
        try:
            dt = datetime.fromisoformat(raw_iso.replace('Z', '+00:00'))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            pass
    return fallback_now


def service_lifecycle_info(
    service: dict,
    *,
    now: float | None = None,
    health_services: dict | None = None,
    metrics_services: dict | None = None,
    metrics_recent: list[dict] | None = None,
    window_stats: dict | None = None,
    preempt_lead_sec: int = DEFAULT_PREEMPT_LEAD_SEC,
) -> dict:
    """Compute real-time TTL, remaining quota window, inflight stream count, and lifecycle state."""
    ts_now = float(now if now is not None else time.time())
    sid = service.get('id', '')
    machine = str(service.get('machine') or '')
    started_at = _parse_started_epoch(service, ts_now)
    age_sec = max(0.0, ts_now - started_at)

    custom_ttl = service.get('session_ttl_sec')
    if isinstance(custom_ttl, (int, float)) and custom_ttl > 0:
        ttl_sec = int(custom_ttl)
    else:
        ttl_sec = PLATFORM_SESSION_TTL_SEC.get(machine)

    expires_at = service.get('expires_at')
    if isinstance(expires_at, (int, float)) and expires_at > 0:
        remaining_sec = max(0.0, float(expires_at) - ts_now)
        if ttl_sec is None:
            ttl_sec = int(max(1.0, float(expires_at) - started_at))
    elif ttl_sec is not None:
        remaining_sec = max(0.0, float(ttl_sec) - age_sec)
    else:
        remaining_sec = None

    h_info = (health_services or {}).get(sid) if isinstance(health_services, dict) else None
    remote_status = (
        str(h_info.get('remote_status')).strip()
        if isinstance(h_info, dict) and isinstance(h_info.get('remote_status'), str) and h_info.get('remote_status').strip()
        else None
    )
    unreachable = bool(
        remote_status == 'reclaimed'
        or (
            isinstance(h_info, dict)
            and h_info.get('ready') is False
            and (h_info.get('unreachable') is True or h_info.get('status_code') in {502, 530})
        )
    )
    probe_failures = int(h_info.get('consecutive_failures') or 0) if isinstance(h_info, dict) else 0

    m_info = (metrics_services or {}).get(sid) if isinstance(metrics_services, dict) else None
    inflight = int(m_info.get('inflight') or 0) if isinstance(m_info, dict) else 0

    if isinstance(window_stats, dict):
        win = window_stats
    elif isinstance(metrics_recent, list):
        win = _summarize_recent_window(sid, metrics_recent, now=ts_now)
    else:
        win = {
            'window_sec': DEGRADED_WINDOW_SEC,
            'window_requests': 0,
            'window_server_errors': 0,
            'error_rate': 0.0,
            'slow_ttft_streak': 0,
            'window_last_ttft_ms': None,
        }

    w_reqs = int(win.get('window_requests') or 0)
    w_errs = int(win.get('window_server_errors') or 0)
    slow_streak = int(win.get('slow_ttft_streak') or 0)

    degraded = bool(
        probe_failures >= 1
        or slow_streak >= DEGRADED_SLOW_TTFT_STREAK
        or (w_reqs >= DEGRADED_MIN_REQUESTS and (w_errs / max(w_reqs, 1)) >= DEGRADED_ERROR_RATE)
    )

    draining = bool(service.get('draining'))
    if unreachable:
        state = 'unreachable'
    elif draining:
        state = 'draining'
    elif remaining_sec is not None and remaining_sec <= preempt_lead_sec:
        state = 'expiring_soon'
    elif degraded:
        state = 'degraded'
    else:
        state = 'healthy'

    out = {
        'id': sid,
        'machine': machine,
        'state': state,
        'started_at': round(started_at, 2),
        'age_sec': round(age_sec, 1),
        'ttl_sec': ttl_sec,
        'remaining_sec': round(remaining_sec, 1) if remaining_sec is not None else None,
        'inflight': inflight,
        'draining': draining,
        'degraded': degraded,
        'window_requests': w_reqs,
        'window_server_errors': w_errs,
        'slow_ttft_streak': slow_streak,
    }
    if remote_status:
        out['remote_status'] = remote_status
    return out


class LifecycleGuardian:
    """Monitors active services for approaching TTL/degradation, spawns warm standbys, and drains old nodes."""

    def __init__(self, delivery, manager, metrics, broadcast=None, *, window_sec: float = DEGRADED_WINDOW_SEC):
        self.delivery = delivery
        self.manager = manager
        self.metrics = metrics
        self.broadcast = broadcast or (lambda *a, **kw: None)
        self.lock = threading.Lock()
        self.window_telemetry = SlidingWindowTelemetry(window_sec=window_sec)
        # Runtime tracking per alias: {batch_id, standby_machine, triggered_at, reason}
        self.active_handovers: dict[str, dict] = {}
        self.events: list[dict] = []

    def record_request(
        self,
        *,
        service_id: str,
        status: int | None = None,
        ttft_ms: float | None = None,
        is_stream: bool = False,
        network_error: bool = False,
        ts: float | None = None,
    ) -> None:
        """Record a gateway request outcome into the 5-minute sliding window."""
        self.window_telemetry.record(
            service_id,
            status=status,
            ttft_ms=ttft_ms,
            is_stream=is_stream,
            network_error=network_error,
            ts=ts,
        )

    def _record_event(self, alias: str, action: str, detail: str, *, ts: float | None = None):
        entry = {
            'ts': round(float(ts if ts is not None else time.time()), 2),
            'alias': alias,
            'action': action,
            'detail': detail,
        }
        self.events.insert(0, entry)
        del self.events[30:]

    def validate_and_save_policy(self, alias: str, payload: dict) -> dict:
        if not isinstance(alias, str) or not re.fullmatch(r'[a-zA-Z0-9._-]{1,64}', alias):
            raise Attention('别名仅支持 1-64 位字母、数字、点、下划线或连字符。')
        if not isinstance(payload, dict):
            raise Attention('热备接力策略格式有误。')

        raw_rows = payload.get('standby_rows')
        if not isinstance(raw_rows, list) or not (1 <= len(raw_rows) <= 6):
            raise Attention('请提供 1 至 6 项备选算力部署配置（standby_rows）。')

        validated_rows = []
        stems_to_bind = []
        detected_kinds = set()
        for raw in raw_rows:
            if not isinstance(raw, dict):
                raise Attention('standby_rows 中的每一项都必须是部署对象。')
            spec = self.delivery.spec(raw)
            detected_kinds.add('visual' if spec['kind'] in {'webapp', 'image'} else 'language')
            clean_row = {'machine': spec['machine'], 'model': spec['model']}
            if spec.get('context') is not None:
                clean_row['context'] = spec['context']
            if spec.get('devices'):
                clean_row['devices'] = spec['devices']
            validated_rows.append(clean_row)
            stem = spec.get('client_model_stem') or spec['model']
            if stem and stem not in stems_to_bind:
                stems_to_bind.append(stem)

        if len(detected_kinds) > 1:
            raise Attention('同一别名的热备列表不能混用文字模型与视觉生图配方。')
        modality = payload.get('modality') or next(iter(detected_kinds))
        if modality not in {'language', 'visual'}:
            modality = next(iter(detected_kinds))

        try:
            lead = max(60, min(int(payload.get('preempt_lead_sec', DEFAULT_PREEMPT_LEAD_SEC)), 7200))
        except (TypeError, ValueError):
            lead = DEFAULT_PREEMPT_LEAD_SEC
        try:
            cooldown = max(30, min(int(payload.get('cooldown_sec', DEFAULT_COOLDOWN_SEC)), 3600))
        except (TypeError, ValueError):
            cooldown = DEFAULT_COOLDOWN_SEC
        try:
            max_drain = max(0, min(int(payload.get('max_drain_sec', DEFAULT_MAX_DRAIN_SEC)), 1800))
        except (TypeError, ValueError):
            max_drain = DEFAULT_MAX_DRAIN_SEC

        policy = {
            'alias': alias,
            'enabled': bool(payload.get('enabled', True)),
            'modality': modality,
            'preempt_lead_sec': lead,
            'cooldown_sec': cooldown,
            'max_drain_sec': max_drain,
            'auto_drain_old': bool(payload.get('auto_drain_old', True)),
            'degraded_handover': bool(payload.get('degraded_handover', True)),
            'standby_rows': validated_rows,
        }

        # Ensure the alias exists and includes all standby stems so cutover is automatic upon verify()
        with self.delivery.lock:
            self.delivery._merge_from_disk_locked()
            existing_target = str((self.delivery.data.get('aliases') or {}).get(alias) or '')
            merged_targets = [t.strip() for t in existing_target.split(',') if t.strip()]
            for stem in stems_to_bind:
                if stem not in merged_targets:
                    merged_targets.append(stem)
        if merged_targets:
            self.delivery.set_alias(alias, merged_targets[:8])

        self.delivery.set_handover_policy(alias, policy)
        return self.snapshot()

    def delete_policy(self, alias: str) -> dict:
        removed = self.delivery.delete_handover_policy(alias)
        with self.lock:
            self.active_handovers.pop(alias, None)
        return {'deleted': removed, 'alias': alias, **self.snapshot()}

    def _batch_still_inflight(self, batch_id: str) -> bool:
        if not batch_id:
            return False
        with self.delivery.lock:
            batch = (self.delivery.data.get('batches') or {}).get(batch_id)
            if not isinstance(batch, dict):
                return False
            return any(r.get('state') in {'queued', 'running'} for r in (batch.get('rows') or []))

    def _choose_available_standby(self, standby_rows: list[dict], health_services: dict | None) -> dict | None:
        with self.delivery.lock:
            services = list((self.delivery.data.get('services') or {}).values())
            batches = list((self.delivery.data.get('batches') or {}).values())

        busy_machines = set()
        for s in services:
            if s.get('status') == 'ready' and s.get('machine') != 'local-gpu':
                h_info = (health_services or {}).get(s.get('id')) if isinstance(health_services, dict) else None
                if isinstance(h_info, dict) and h_info.get('remote_status') == 'reclaimed':
                    continue
                # An unreachable stale service still occupies local registry until dismissed/stopped,
                # so avoid colliding on the exact same machine in Release.start_row.
                busy_machines.add(s.get('machine'))
        for b in batches:
            for r in (b.get('rows') or []):
                if r.get('state') in {'queued', 'running'} and r.get('machine') != 'local-gpu':
                    busy_machines.add(r.get('machine'))

        for row in standby_rows:
            machine = row.get('machine')
            if machine == 'local-gpu' or machine not in busy_machines:
                return dict(row)
        return None

    def _trigger_drain_stop(self, service: dict, *, now: float, alias: str = '') -> bool:
        sid = service['id']
        machine = service['machine']
        with self.manager.lock, self.delivery.lock:
            self.delivery._merge_from_disk_locked()
            cur = self.delivery.data['services'].get(sid)
            if not cur or cur.get('status') != 'ready' or cur.get('drain_stop_triggered'):
                return False
            if self.manager.blocks({machine}):
                return False
            row = self.delivery.find_service_row(sid)
            if row is None and machine != 'local-gpu' and cur.get('kind') != 'webapp':
                # Cannot safely remote-stop without batch row; locally dismiss instead
                cur['status'] = 'stopped'
                cur['draining'] = False
                self.delivery.save()
                self._record_event(alias or sid, 'dismiss_drained', f'已排空并摘除无批次记录的旧节点 {sid}', ts=now)
                return True
            devices = row['devices'] if row else cur.get('devices', [])
            deployment_meta = {
                'model': row['title'] if row else cur.get('title', sid),
                'platform': row['machine_name'] if row else machine,
            }
            cur['drain_stop_triggered'] = True
            self.delivery.save()
            self.manager.start(
                'release_stop',
                {'service': sid, 'devices': devices, 'deployment': deployment_meta, 'auto_drain': True},
                target=machine,
            )
        self._record_event(alias or sid, 'stop_drained', f'在途请求已排空，自动停止旧算力节点 {sid} ({machine})', ts=now)
        return True

    def _window_stats_for(self, service_id: str, *, now: float, metrics_recent: list[dict] | None) -> dict:
        w = self.window_telemetry.summary(service_id, now=now)
        if w['window_requests'] > 0:
            return w
        if isinstance(metrics_recent, list) and metrics_recent:
            return _summarize_recent_window(service_id, metrics_recent, now=now, window_sec=self.window_telemetry.window_sec)
        return w

    def tick(self, *, health_services: dict | None = None, now: float | None = None) -> dict:
        """Evaluate service lifecycles, trigger warm standbys for expiring/down aliases, and drain retired nodes."""
        ts_now = float(now if now is not None else time.time())
        metrics_snap = self.metrics.snapshot() if self.metrics is not None else {}
        metrics_svcs = metrics_snap.get('services') or {}
        metrics_recent = metrics_snap.get('recent') if isinstance(metrics_snap.get('recent'), list) else None

        with self.lock:
            policies = self.delivery.get_handover_policies()
            grant = self.delivery._master_grant_snapshot()

            # 1) Evaluate per-service lifecycle status
            all_ready = list(grant.get('services', [])) + list(grant.get('visual_services', []))
            svc_status = {
                s['id']: service_lifecycle_info(
                    s,
                    now=ts_now,
                    health_services=health_services,
                    metrics_services=metrics_svcs,
                    metrics_recent=metrics_recent,
                    window_stats=self._window_stats_for(s['id'], now=ts_now, metrics_recent=metrics_recent),
                )
                for s in all_ready
            }

            changed = False

            # 2) Evaluate enabled handover policies
            for alias, policy in policies.items():
                if not isinstance(policy, dict) or not policy.get('enabled', True):
                    continue
                modality = policy.get('modality', 'language')
                lead_sec = int(policy.get('preempt_lead_sec') or DEFAULT_PREEMPT_LEAD_SEC)
                cooldown_sec = int(policy.get('cooldown_sec') or DEFAULT_COOLDOWN_SEC)
                auto_drain = bool(policy.get('auto_drain_old', True))
                degraded_ok = bool(policy.get('degraded_handover', True))

                candidates = self.delivery.resolve_gateway_candidates(
                    grant,
                    alias,
                    health_services,
                    modality=modality,
                    metrics_services=metrics_svcs,
                )

                fresh_healthy = []
                retirable = []
                for s in candidates:
                    info = service_lifecycle_info(
                        s,
                        now=ts_now,
                        health_services=health_services,
                        metrics_services=metrics_svcs,
                        metrics_recent=metrics_recent,
                        window_stats=self._window_stats_for(s['id'], now=ts_now, metrics_recent=metrics_recent),
                        preempt_lead_sec=lead_sec,
                    )
                    svc_status[s['id']] = info
                    st = info['state']
                    if st == 'healthy' or (st == 'degraded' and not degraded_ok):
                        fresh_healthy.append(s)
                    elif st in {'expiring_soon', 'degraded'}:
                        retirable.append(s)

                # If at least one fresh healthy card is online -> cut over traffic & mark retirable cards as draining!
                if fresh_healthy:
                    if auto_drain and retirable:
                        for old_s in retirable:
                            if not old_s.get('draining'):
                                self.delivery.mark_service_draining(
                                    old_s['id'],
                                    draining=True,
                                    since=ts_now,
                                    max_drain_sec=int(policy.get('max_drain_sec', DEFAULT_MAX_DRAIN_SEC)),
                                    alias=alias,
                                )
                                svc_status[old_s['id']]['draining'] = True
                                svc_status[old_s['id']]['state'] = 'draining'
                                self._record_event(
                                    alias,
                                    'cutover_drain',
                                    f"热备节点 {fresh_healthy[0]['id']} 已就绪，旧节点 {old_s['id']} 进入排空退场",
                                    ts=ts_now,
                                )
                                changed = True
                    continue

                # Otherwise: ZERO fresh healthy cards remain for this alias! Spawn warm standby if possible.
                active = self.active_handovers.get(alias)
                if active and self._batch_still_inflight(active.get('batch_id', '')):
                    continue
                if active and (ts_now - float(active.get('triggered_at') or 0)) < cooldown_sec:
                    continue

                chosen = self._choose_available_standby(policy.get('standby_rows') or [], health_services)
                if not chosen:
                    continue

                reason = 'expiring_or_degraded' if retirable else 'no_healthy_primary'
                try:
                    submitted = self.delivery.submit({'rows': [chosen]})
                except Exception as exc:
                    self.active_handovers[alias] = {
                        'batch_id': '',
                        'standby_machine': chosen['machine'],
                        'standby_model': chosen['model'],
                        'triggered_at': round(ts_now, 2),
                        'reason': reason,
                        'error': str(exc)[:240],
                    }
                    self._record_event(
                        alias,
                        'spawn_standby_failed',
                        f"触发热备接力失败（{chosen['machine']} / {chosen['model']}）：{exc}",
                        ts=ts_now,
                    )
                    changed = True
                    continue
                batch_id = (
                    str(submitted.get('id') or submitted.get('batch_id') or '')
                    if isinstance(submitted, dict)
                    else ''
                )
                self.active_handovers[alias] = {
                    'batch_id': batch_id,
                    'standby_machine': chosen['machine'],
                    'standby_model': chosen['model'],
                    'triggered_at': round(ts_now, 2),
                    'reason': reason,
                }
                self._record_event(
                    alias,
                    'spawn_standby',
                    f"触发热备接力（原因：{reason}），已在 {chosen['machine']} 提交 {chosen['model']}",
                    ts=ts_now,
                )
                changed = True

            # 3) Retire draining services whose inflight streams have reached 0 (or exceeded max_drain_sec)
            with self.delivery.lock:
                draining_services = [
                    dict(s)
                    for s in (self.delivery.data.get('services') or {}).values()
                    if s.get('status') == 'ready' and s.get('draining') and not s.get('drain_stop_triggered')
                ]

            for d_svc in draining_services:
                sid = d_svc['id']
                inflight = self.metrics.inflight_count(sid) if self.metrics is not None else 0
                since = float(d_svc.get('draining_since') or ts_now)
                max_drain = int(d_svc.get('max_drain_sec') if d_svc.get('max_drain_sec') is not None else DEFAULT_MAX_DRAIN_SEC)
                if inflight <= 0 or (ts_now - since) >= max_drain:
                    if self._trigger_drain_stop(d_svc, now=ts_now, alias=str(d_svc.get('drain_alias') or '')):
                        changed = True

            if changed:
                self.broadcast('release')

            return self.snapshot(health_services=health_services, now=ts_now, precomputed_services=svc_status)

    def snapshot(
        self,
        *,
        health_services: dict | None = None,
        now: float | None = None,
        precomputed_services: dict | None = None,
    ) -> dict:
        ts_now = float(now if now is not None else time.time())
        if precomputed_services is None:
            metrics_snap = self.metrics.snapshot() if self.metrics is not None else {}
            metrics_svcs = metrics_snap.get('services') or {}
            metrics_recent = metrics_snap.get('recent') if isinstance(metrics_snap.get('recent'), list) else None
            grant = self.delivery._master_grant_snapshot()
            all_ready = list(grant.get('services', [])) + list(grant.get('visual_services', []))
            services_map = {
                s['id']: service_lifecycle_info(
                    s,
                    now=ts_now,
                    health_services=health_services,
                    metrics_services=metrics_svcs,
                    metrics_recent=metrics_recent,
                    window_stats=self._window_stats_for(s['id'], now=ts_now, metrics_recent=metrics_recent),
                )
                for s in all_ready
            }
        else:
            services_map = dict(precomputed_services)

        return {
            'policies': self.delivery.get_handover_policies(),
            'active_handovers': dict(self.active_handovers),
            'services': services_map,
            'events': list(self.events[:15]),
        }
