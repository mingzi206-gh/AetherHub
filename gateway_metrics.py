"""Lightweight in-memory telemetry for AetherHub /v1 gateway and built-in chat proxy."""
from collections import deque
import threading
import time


class GatewayMetrics:
    def __init__(self, max_recent=40):
        self.lock = threading.Lock()
        self.total_requests = 0
        self.total_errors = 0
        self.services: dict[str, dict] = {}
        self.inflight: dict[str, int] = {}
        self.recent: deque[dict] = deque(maxlen=max_recent)

    def begin_request(self, service_id: str) -> None:
        if not service_id:
            return
        with self.lock:
            self.inflight[service_id] = self.inflight.get(service_id, 0) + 1

    def end_request(self, service_id: str) -> None:
        if not service_id:
            return
        with self.lock:
            cur = self.inflight.get(service_id, 0)
            if cur <= 1:
                self.inflight.pop(service_id, None)
            else:
                self.inflight[service_id] = cur - 1

    def inflight_count(self, service_id: str) -> int:
        with self.lock:
            return int(self.inflight.get(service_id, 0))

    def record(
        self,
        *,
        service_id: str,
        model: str,
        endpoint: str,
        status: int,
        elapsed_ms: float,
        ttft_ms: float | None = None,
        tps: float | None = None,
    ):
        now = time.time()
        is_error = status >= 400
        with self.lock:
            self.total_requests += 1
            if is_error:
                self.total_errors += 1
            entry = self.services.setdefault(
                service_id,
                {
                    'requests': 0,
                    'errors': 0,
                    'last_status': None,
                    'last_ttft_ms': None,
                    'avg_tps': None,
                    '_tps_samples': 0,
                    'last_used_at': None,
                },
            )
            entry['requests'] += 1
            if is_error:
                entry['errors'] += 1
            entry['last_status'] = int(status)
            entry['last_used_at'] = round(now, 3)
            if ttft_ms is not None:
                entry['last_ttft_ms'] = round(float(ttft_ms))
            if tps is not None and tps > 0:
                n = entry['_tps_samples']
                prev = entry['avg_tps'] or 0.0
                # Bounded exponential/running average capped at 20 samples for responsiveness
                weight = min(n, 19)
                entry['avg_tps'] = round((prev * weight + float(tps)) / (weight + 1), 1)
                entry['_tps_samples'] = n + 1

            self.recent.appendleft(
                {
                    'ts': round(now, 3),
                    'service_id': service_id,
                    'model': model,
                    'endpoint': endpoint,
                    'status': int(status),
                    'elapsed_ms': round(float(elapsed_ms)),
                    'ttft_ms': round(float(ttft_ms)) if ttft_ms is not None else None,
                    'tps': round(float(tps), 1) if tps is not None else None,
                }
            )

    def snapshot(self):
        with self.lock:
            per_service = {
                sid: {
                    **{k: v for k, v in data.items() if not k.startswith('_')},
                    'inflight': int(self.inflight.get(sid, 0)),
                }
                for sid, data in self.services.items()
            }
            for sid, count in self.inflight.items():
                if count > 0 and sid not in per_service:
                    per_service[sid] = {
                        'requests': 0,
                        'errors': 0,
                        'last_status': None,
                        'last_ttft_ms': None,
                        'avg_tps': None,
                        'last_used_at': None,
                        'inflight': int(count),
                    }
            return {
                'total_requests': self.total_requests,
                'total_errors': self.total_errors,
                'services': per_service,
                'recent': list(self.recent)[:15],
            }
