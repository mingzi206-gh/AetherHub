"""Safe, rate-limited Google Colab GPU queue & multi-accelerator fallback manager.

Design guardrails (aligned with AetherHub anti-churn & billing policies):
- Never blind-hammers Colab ``assign()``: enforces ``interval_sec >= 30`` and a bounded
  total queue duration (``max_minutes <= 240``).
- Paid accelerators (everything except free ``T4``) require explicit literal boolean
  ``allow_paid=True`` and enforce ``colab_settings.min_ccu_floor`` on a fresh balance
  check immediately before calling ``assign()`` (including idle accounts).
- Respects ``ColabRuntimeRegistry`` 30-minute anti-churn cooldowns before *every*
  assignment attempt (including immediately after any rollback).
- Priority order across all accounts: iterates ``gpu_order`` outer and eligible
  accounts inner so higher-priority GPUs on account B are tried before falling back
  to lower-priority GPUs on account A.
- Warm reuse first: checks live runtimes for any *unoccupied* matching accelerator
  across eligible accounts, probes real GPU VRAM via ``nvidia-smi``, confirms Warm
  Lease adoption, and rolls back only the local lease entry (never unassigning the
  pre-existing runtime) if cancelled mid-adoption.
- Assignment safety: verifies delivered accelerator is in ``gpu_order``, probes real
  GPU VRAM via ``nvidia-smi``, reconciles timed-out ``assign()`` calls against pre-call
  live runtimes before trying another GPU, and rolls back newly assigned runtimes if
  hardware verification or lease adoption fails or if the queue was cancelled/restarted.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import threading
import time
from typing import Any, Callable

from compute import colab as compute_colab
from compute.colab_runtimes import (
    ColabRuntimeRegistry,
    ESTIMATED_CCU_PER_HOUR,
    _account_label,
    _is_paid_colab_accelerator,
)
from gateway import Attention

ROOT = Path(__file__).resolve().parent.parent
_FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)

MIN_INTERVAL_SEC = 30
MAX_INTERVAL_SEC = 600
DEFAULT_INTERVAL_SEC = 45
MIN_DURATION_MINUTES = 5
MAX_DURATION_MINUTES = 240
DEFAULT_DURATION_MINUTES = 60

DEFAULT_SLIDING_IDLE_MINUTES = 30.0
DEFAULT_HARD_TTL_MINUTES = 120.0
DEFAULT_ASSIGN_TIMEOUT_SEC = 60.0
DEFAULT_PROBE_TIMEOUT_SEC = 30.0
ADOPT_CONFIRM_RETRIES = 3
ADOPT_RETRY_DELAY_SEC = 1.0

SUPPORTED_QUEUE_GPUS: tuple[str, ...] = ('G4', 'H100', 'A100', 'L4', 'T4', 'V5E1', 'V6E1')
TPU_ACCELS = frozenset({'V5E1', 'V6E1'})
VALID_SHAPES = frozenset({'HIGH_RAM', 'STANDARD'})


_ASSIGN_ONE_SNIPPET = r"""
import hashlib, json, os, sys, uuid

replica_root, wb_root, account, accel, shape_name, ccu_floor_raw, is_paid_raw = sys.argv[1:8]
sys.path.insert(0, wb_root)
os.environ['COLAB_CLI_ASSIGN_RETRIES'] = '0'

from compute.colab_runtime import resolve_colab_helpers
from colab_cli.client import Accelerator, Client, Prod, Shape, Variant

_, credentials, _, _ = resolve_colab_helpers(replica_root)
_, sess = credentials(account)
accel_key = str(accel or '').strip().upper()
if accel_key in ('V5E1', 'V6E1'):
    variant = Variant.TPU
else:
    variant = Variant.GPU
accel_enum = getattr(Accelerator, accel_key, None)
if accel_enum is None:
    print(json.dumps({'ok': False, 'code': 'unsupported_accelerator', 'error': f'Unsupported accelerator: {accel_key}'}))
    raise SystemExit(0)
shape_enum = Shape.HIGH_RAM if str(shape_name or '').strip().upper() == 'HIGH_RAM' else Shape.STANDARD
try:
    ccu_floor = max(0.0, float(ccu_floor_raw or 0.0))
except (TypeError, ValueError):
    ccu_floor = 0.0
is_paid = str(is_paid_raw or '').strip().lower() in ('1', 'true', 'yes')

with sess:
    cli = Client(Prod(), sess)
    ccu_balance = None
    try:
        usage = cli.get_consumption_user_info()
        bal = getattr(usage, 'paid_compute_units_balance', None)
        if isinstance(bal, (int, float)):
            ccu_balance = round(float(bal), 2)
    except Exception:
        pass
    if is_paid and ccu_floor > 0.0:
        if ccu_balance is None:
            print(json.dumps({
                'ok': False,
                'code': 'ccu_balance_unknown',
                'account': account,
                'accelerator': accel_key,
                'ccu_balance': None,
                'error': f'Unable to verify CU balance against safety floor ({ccu_floor:.2f} CU); skipping paid assignment.',
            }, ensure_ascii=False))
            raise SystemExit(0)
        if ccu_balance < ccu_floor:
            print(json.dumps({
                'ok': False,
                'code': 'ccu_below_floor',
                'account': account,
                'accelerator': accel_key,
                'ccu_balance': ccu_balance,
                'error': f'CU balance {ccu_balance:.2f} is below configured safety floor {ccu_floor:.2f}.',
            }, ensure_ascii=False))
            raise SystemExit(0)
    try:
        res = cli.assign(uuid.uuid4(), variant=variant, accelerator=accel_enum, shape=shape_enum)
        endpoint = str(getattr(res, 'endpoint', '') or '').strip()
        proxy = getattr(res, 'runtime_proxy_info', None)
        p_url = getattr(proxy, 'url', '') if proxy is not None else ''
        rid = hashlib.sha256(p_url.rstrip('/').encode()).hexdigest() if p_url else ''
        outcome = str(getattr(res, 'outcome', '') or '')
        actual_accel_obj = getattr(res, 'accelerator', None)
        actual_accel = (
            getattr(actual_accel_obj, 'name', None)
            or (str(actual_accel_obj).split('.')[-1] if actual_accel_obj else '')
            or accel_key
        ).strip().upper()
        if actual_accel in ('', 'NONE'):
            actual_accel = accel_key
        if endpoint:
            print(json.dumps({
                'ok': True,
                'account': account,
                'endpoint': endpoint,
                'runtime_id': rid,
                'accelerator': actual_accel,
                'requested_accelerator': accel_key,
                'shape': shape_enum.name,
                'ccu_balance': ccu_balance,
                'outcome': outcome,
            }, ensure_ascii=False))
        else:
            print(json.dumps({
                'ok': False,
                'code': 'unavailable',
                'account': account,
                'accelerator': accel_key,
                'ccu_balance': ccu_balance,
                'outcome': outcome,
                'error': outcome or 'no_endpoint_assigned',
            }, ensure_ascii=False))
    except Exception as exc:
        ename = type(exc).__name__
        status = getattr(exc, 'status_code', None) or getattr(exc, 'status', None)
        resp = getattr(exc, 'response', None)
        if status is None and resp is not None:
            status = getattr(resp, 'status_code', None)
        msg = str(exc or '')
        low = (ename + ' ' + msg).lower()
        if status == 412 or 'toomanyassignments' in low or 'too many' in low:
            code = 'too_many_assignments'
        elif status == 429 or 'rate' in low or 'quota' in low or 'limit' in low:
            code = 'rate_limited'
        elif status in (401, 403) or 'unauthorized' in low or 'forbidden' in low:
            code = 'auth_error'
        elif 'unavailable' in low or 'capacity' in low or 'denylist' in low or 'not available' in low:
            code = 'unavailable'
        else:
            code = 'assign_failed'
        print(json.dumps({
            'ok': False,
            'code': code,
            'status': status,
            'account': account,
            'accelerator': accel_key,
            'ccu_balance': ccu_balance,
            'error': f'{ename}: {msg[:180]}' if msg else ename,
        }, ensure_ascii=False))
"""


_PROBE_HW_SNIPPET = r"""
import json, sys

replica_root, wb_root, account, endpoint = sys.argv[1:5]
sys.path.insert(0, wb_root)

from compute.colab_runtime import resolve_colab_helpers
from colab_cli.client import Client, Prod

_, credentials, execute_script, _ = resolve_colab_helpers(replica_root)
_, sess = credentials(account)
probe_code = r'''
import json, os, subprocess
for k in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
    os.environ.pop(k, None)
out = {'ok': False, 'gpu_name': '', 'vram_mib': 0}
try:
    raw = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
        text=True, timeout=15
    ).strip()
    first = [ln.strip() for ln in raw.splitlines() if ln.strip()][0]
    parts = [p.strip() for p in first.split(',')]
    out['gpu_name'] = parts[0] if parts else ''
    out['vram_mib'] = int(round(float(parts[1]))) if len(parts) > 1 else 0
    out['ok'] = bool(out['gpu_name'] and out['vram_mib'] > 0)
except Exception as exc:
    out['error'] = f'{type(exc).__name__}: {str(exc)[:140]}'
print('__AETHERHUB_HW__' + json.dumps(out, ensure_ascii=False))
'''

with sess:
    cli = Client(Prod(), sess)
    target = None
    for item in cli.list_assignments():
        if str(getattr(item, 'endpoint', '') or '').strip() == endpoint:
            target = item
            break
    if target is None:
        print(json.dumps({'ok': False, 'error': 'runtime_not_found'}))
        raise SystemExit(0)
    accel_obj = getattr(target, 'accelerator', None)
    accel = (getattr(accel_obj, 'name', None) or str(accel_obj or '').split('.')[-1]).strip().upper()
    if accel in ('V5E1', 'V6E1'):
        print(json.dumps({'ok': True, 'accelerator': accel, 'gpu_name': f'TPU {accel}', 'vram_gb': None, 'vram_verified': True}))
        raise SystemExit(0)
    proxy = getattr(target, 'runtime_proxy_info', None)
    p_url = getattr(proxy, 'url', '') if proxy is not None else ''
    p_tok = getattr(proxy, 'token', '') if proxy is not None else ''
    if not p_url or not p_tok:
        print(json.dumps({'ok': False, 'accelerator': accel, 'error': 'missing_proxy_info'}))
        raise SystemExit(0)
    try:
        stdout = execute_script(sess, p_url, p_tok, probe_code, timeout=25, filename='<colab-hw-probe>')
        parsed = None
        for ln in (stdout or '').splitlines():
            if '__AETHERHUB_HW__' in ln:
                parsed = json.loads(ln.split('__AETHERHUB_HW__', 1)[1].strip())
        if isinstance(parsed, dict) and parsed.get('ok'):
            vram_mib = int(parsed.get('vram_mib') or 0)
            vram_gb = int(round(vram_mib / 1024.0)) if vram_mib > 0 else None
            print(json.dumps({
                'ok': True,
                'accelerator': accel,
                'gpu_name': str(parsed.get('gpu_name') or ''),
                'vram_mib': vram_mib,
                'vram_gb': vram_gb,
                'vram_verified': bool(vram_gb),
            }, ensure_ascii=False))
        else:
            print(json.dumps({
                'ok': False,
                'accelerator': accel,
                'error': str((parsed or {}).get('error') or 'nvidia_smi_probe_failed'),
            }, ensure_ascii=False))
    except Exception as exc:
        print(json.dumps({'ok': False, 'accelerator': accel, 'error': f'{type(exc).__name__}: {str(exc)[:140]}'}))
"""


def normalize_gpu_order(raw_order: Any, fallback: list[str] | None = None) -> list[str]:
    """Validate and deduplicate a requested Colab accelerator priority list."""
    items = raw_order if isinstance(raw_order, list) else []
    if isinstance(raw_order, str) and raw_order.strip():
        items = [x.strip() for x in raw_order.split(',') if x.strip()]
    clean: list[str] = []
    for item in items:
        key = str(item or '').strip().upper()
        if key in SUPPORTED_QUEUE_GPUS and key not in clean:
            clean.append(key)
    if not clean:
        for item in (fallback or ['G4', 'H100', 'A100', 'L4']):
            key = str(item or '').strip().upper()
            if key in SUPPORTED_QUEUE_GPUS and key not in clean:
                clean.append(key)
    if not clean:
        clean = ['G4', 'A100', 'H100', 'L4']
    return clean


def _normalize_shape(raw: Any) -> str:
    val = str(raw or 'HIGH_RAM').strip().upper()
    return val if val in VALID_SHAPES else 'HIGH_RAM'


def _clamp_int(raw: Any, default: int, lo: int, hi: int) -> int:
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(val, hi))


def _clamp_float(raw: Any, default: float, lo: float, hi: float) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(val, hi))


def _is_runtime_occupied(rt: dict[str, Any]) -> bool:
    """Return True if a runtime is already managed, serving, or leased by any workload."""
    if rt.get('managed_by_aetherhub'):
        return True
    if rt.get('service_id'):
        return True
    if rt.get('adopted'):
        return True
    if isinstance(rt.get('lease'), dict) and rt.get('lease'):
        return True
    return False


def _infer_accel_from_gpu_name(gpu_name: str) -> str:
    upper = str(gpu_name or '').upper()
    if 'RTX PRO 6000' in upper or 'BLACKWELL' in upper:
        return 'G4'
    if 'H100' in upper:
        return 'H100'
    if 'A100' in upper:
        return 'A100'
    if 'L4' in upper and 'L40' not in upper:
        return 'L4'
    if 'T4' in upper:
        return 'T4'
    if 'V100' in upper:
        return 'V100'
    return ''


class ColabAcquireQueue:
    """Single-flight background safe polling queue for acquiring Google Colab GPUs."""

    def __init__(
        self,
        config: dict,
        root: Path | str | None = None,
        *,
        registry: ColabRuntimeRegistry | None = None,
        broadcast: Callable[..., Any] | None = None,
        assign_fn: Callable[..., dict[str, Any]] | None = None,
        probe_fn: Callable[..., dict[str, Any]] | None = None,
        clock_fn: Callable[[], float] | None = None,
        adopt_retry_delay_sec: float = ADOPT_RETRY_DELAY_SEC,
    ):
        self.config = config
        self.root = Path(root or config.get('workbench_root') or ROOT).resolve()
        self.registry = registry
        self.broadcast = broadcast or (lambda *a, **kw: None)
        self._assign_fn = assign_fn
        self._probe_fn = probe_fn
        self._clock = clock_fn or time.time
        self._adopt_retry_delay_sec = max(0.0, float(adopt_retry_delay_sec))
        self._lock = threading.RLock()
        self._generation: int = 0
        self._active_cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = self._idle_state()

    def _idle_state(self) -> dict[str, Any]:
        settings = compute_colab.colab_settings(self.config)
        return {
            'running': False,
            'state': 'idle',
            'gpu_order': normalize_gpu_order(settings.get('gpu_order')),
            'account': '',
            'shape': 'HIGH_RAM',
            'interval_sec': DEFAULT_INTERVAL_SEC,
            'max_minutes': DEFAULT_DURATION_MINUTES,
            'allow_paid': False,
            'prefer_warm': True,
            'sliding_idle_minutes': DEFAULT_SLIDING_IDLE_MINUTES,
            'hard_ttl_minutes': DEFAULT_HARD_TTL_MINUTES,
            'attempt': 0,
            'started_at': None,
            'expires_at': None,
            'next_attempt_at': None,
            'finished_at': None,
            'last_message': '',
            'last_error': '',
            'acquired_runtime': None,
            'history': [],
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            now = float(self._clock())
            snap = dict(self._state)
            snap['gpu_order'] = list(self._state.get('gpu_order') or [])
            snap['history'] = [dict(x) for x in (self._state.get('history') or [])]
            if isinstance(self._state.get('acquired_runtime'), dict):
                snap['acquired_runtime'] = dict(self._state['acquired_runtime'])
            nxt = snap.get('next_attempt_at')
            if snap.get('running') and isinstance(nxt, (int, float)):
                snap['next_attempt_in_sec'] = max(0, int(round(nxt - now)))
            else:
                snap['next_attempt_in_sec'] = None
            exp = snap.get('expires_at')
            if snap.get('running') and isinstance(exp, (int, float)):
                snap['remaining_queue_sec'] = max(0, int(round(exp - now)))
            else:
                snap['remaining_queue_sec'] = None
            snap['min_interval_sec'] = MIN_INTERVAL_SEC
            snap['supported_gpus'] = list(SUPPORTED_QUEUE_GPUS)
            return snap

    def _is_active_run_locked(self, gen: int, cancel_event: threading.Event) -> bool:
        return (
            gen == self._generation
            and not cancel_event.is_set()
            and bool(self._state.get('running'))
        )

    def _append_history_locked(self, entry: dict[str, Any]) -> None:
        hist = list(self._state.get('history') or [])
        hist.append(entry)
        self._state['history'] = hist[-25:]

    def _default_assign(
        self,
        account: str,
        accelerator: str,
        shape: str,
        *,
        ccu_floor: float = 0.0,
        is_paid: bool = False,
        timeout_sec: float = DEFAULT_ASSIGN_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        venv_py, replica_root = compute_colab._replica_venv_python(self.config, root=self.root)
        if not venv_py:
            return {
                'ok': False,
                'code': 'missing_colab_cli',
                'account': account,
                'accelerator': accelerator,
                'error': '未检测到 google-colab-cli 运行环境。',
            }
        effective_timeout = max(5.0, min(float(timeout_sec), DEFAULT_ASSIGN_TIMEOUT_SEC))
        try:
            proc = subprocess.run(
                [
                    venv_py, '-B', '-X', 'utf8', '-c', _ASSIGN_ONE_SNIPPET,
                    str(replica_root), str(ROOT), account, accelerator, shape,
                    f'{max(0.0, float(ccu_floor)):.2f}',
                    '1' if is_paid else '0',
                ],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=effective_timeout,
                creationflags=_FLAGS,
            )
        except subprocess.TimeoutExpired:
            return {
                'ok': False,
                'code': 'timeout',
                'account': account,
                'accelerator': accelerator,
                'error': f'Colab assign 请求超时（{int(round(effective_timeout))}s）。',
            }
        lines = [ln.strip() for ln in (proc.stdout or '').splitlines() if ln.strip()]
        if not lines:
            err = (proc.stderr or '').strip().splitlines()[-1:] or ['no_output']
            return {
                'ok': False,
                'code': 'assign_failed',
                'account': account,
                'accelerator': accelerator,
                'error': err[0][:180],
            }
        try:
            data = json.loads(lines[-1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {
            'ok': False,
            'code': 'invalid_json',
            'account': account,
            'accelerator': accelerator,
            'error': lines[-1][:180],
        }

    def _default_probe_hardware(
        self,
        account: str,
        endpoint: str,
        accelerator: str,
        *,
        timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        if str(accelerator or '').strip().upper() in TPU_ACCELS:
            return {
                'ok': True,
                'accelerator': str(accelerator).upper(),
                'gpu_name': f'TPU {str(accelerator).upper()}',
                'vram_gb': None,
                'vram_verified': True,
            }
        venv_py, replica_root = compute_colab._replica_venv_python(self.config, root=self.root)
        if not venv_py:
            return {'ok': False, 'error': 'missing_colab_cli'}
        effective_timeout = max(8.0, min(float(timeout_sec), DEFAULT_PROBE_TIMEOUT_SEC))
        try:
            proc = subprocess.run(
                [
                    venv_py, '-B', '-X', 'utf8', '-c', _PROBE_HW_SNIPPET,
                    str(replica_root), str(ROOT), account, endpoint,
                ],
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=effective_timeout,
                creationflags=_FLAGS,
            )
        except subprocess.TimeoutExpired:
            return {'ok': False, 'error': 'hardware_probe_timeout'}
        lines = [ln.strip() for ln in (proc.stdout or '').splitlines() if ln.strip()]
        if not lines:
            err = (proc.stderr or '').strip().splitlines()[-1:] or ['no_output']
            return {'ok': False, 'error': err[0][:160]}
        try:
            data = json.loads(lines[-1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {'ok': False, 'error': lines[-1][:160]}

    def _invoke_assign(
        self,
        account: str,
        accelerator: str,
        shape: str,
        *,
        ccu_floor: float,
        is_paid: bool,
        timeout_sec: float,
    ) -> dict[str, Any]:
        if self._assign_fn is None:
            return self._default_assign(
                account,
                accelerator,
                shape,
                ccu_floor=ccu_floor,
                is_paid=is_paid,
                timeout_sec=timeout_sec,
            )
        try:
            return self._assign_fn(
                account,
                accelerator,
                shape,
                ccu_floor=ccu_floor,
                is_paid=is_paid,
                timeout_sec=timeout_sec,
            )
        except TypeError:
            return self._assign_fn(account, accelerator, shape)

    def _invoke_probe(
        self,
        account: str,
        endpoint: str,
        accelerator: str,
        *,
        timeout_sec: float,
    ) -> dict[str, Any]:
        if self._probe_fn is None:
            return self._default_probe_hardware(account, endpoint, accelerator, timeout_sec=timeout_sec)
        try:
            return self._probe_fn(account, endpoint, accelerator, timeout_sec=timeout_sec)
        except TypeError:
            return self._probe_fn(account, endpoint, accelerator)

    def start(
        self,
        *,
        gpu_order: Any = None,
        account: str = '',
        shape: str = 'HIGH_RAM',
        interval_sec: int = DEFAULT_INTERVAL_SEC,
        max_minutes: int = DEFAULT_DURATION_MINUTES,
        allow_paid: Any = False,
        prefer_warm: bool = True,
        sliding_idle_minutes: float = DEFAULT_SLIDING_IDLE_MINUTES,
        hard_ttl_minutes: float = DEFAULT_HARD_TTL_MINUTES,
        label: str = '',
    ) -> dict[str, Any]:
        if self.registry is None:
            raise Attention('Colab 运行时管理器未初始化，无法启动抢卡队列。')
        if not isinstance(allow_paid, bool):
            raise Attention('参数 allow_paid 必须为布尔值（true/false）。')
        settings = compute_colab.colab_settings(self.config)
        disabled = set(settings.get('disabled_accounts') or [])
        clean_gpus = normalize_gpu_order(gpu_order, fallback=settings.get('gpu_order'))
        needs_paid = any(_is_paid_colab_accelerator(g) for g in clean_gpus)
        if needs_paid and not allow_paid:
            paid_list = ', '.join(g for g in clean_gpus if _is_paid_colab_accelerator(g))
            raise Attention(
                f'安全拦截：目标队列包含付费卡型（{paid_list}），请显式勾选允许付费 GPU（allow_paid=true）后再启动队列。'
            )

        clean_account = ''
        if str(account or '').strip():
            clean_account, _ = compute_colab.normalize_colab_account(str(account).strip())
            if clean_account in disabled:
                raise Attention(f'目标账号 {_account_label(clean_account)} 已被禁用，请先在 Colab 策略中启用后再启动队列。')
        clean_shape = _normalize_shape(shape)
        clean_interval = _clamp_int(interval_sec, DEFAULT_INTERVAL_SEC, MIN_INTERVAL_SEC, MAX_INTERVAL_SEC)
        clean_max_min = _clamp_int(max_minutes, DEFAULT_DURATION_MINUTES, MIN_DURATION_MINUTES, MAX_DURATION_MINUTES)
        clean_idle_min = _clamp_float(sliding_idle_minutes, DEFAULT_SLIDING_IDLE_MINUTES, 5.0, 240.0)
        clean_hard_min = _clamp_float(hard_ttl_minutes, DEFAULT_HARD_TTL_MINUTES, 15.0, 480.0)

        now = float(self._clock())
        with self._lock:
            if self._state.get('running'):
                raise Attention('Colab 抢卡队列正在运行中，请先停止当前队列再重新配置启动。')
            self._generation += 1
            gen = self._generation
            cancel_event = threading.Event()
            self._active_cancel = cancel_event
            run_cfg = {
                'gpu_order': clean_gpus,
                'account': clean_account,
                'shape': clean_shape,
                'interval_sec': clean_interval,
                'max_minutes': clean_max_min,
                'allow_paid': allow_paid,
                'prefer_warm': bool(prefer_warm),
                'sliding_idle_minutes': round(clean_idle_min, 1),
                'hard_ttl_minutes': round(clean_hard_min, 1),
                'label': str(label or '').strip()[:80],
                'expires_at': round(now + clean_max_min * 60.0, 2),
            }
            self._state = {
                'running': True,
                'state': 'queued',
                'gpu_order': list(clean_gpus),
                'account': clean_account,
                'shape': clean_shape,
                'interval_sec': clean_interval,
                'max_minutes': clean_max_min,
                'allow_paid': allow_paid,
                'prefer_warm': bool(prefer_warm),
                'sliding_idle_minutes': round(clean_idle_min, 1),
                'hard_ttl_minutes': round(clean_hard_min, 1),
                'label': run_cfg['label'],
                'attempt': 0,
                'started_at': round(now, 2),
                'expires_at': run_cfg['expires_at'],
                'next_attempt_at': round(now, 2),
                'finished_at': None,
                'last_message': f"已启动安全排队（目标：{' → '.join(clean_gpus)}，间隔 {clean_interval}s）",
                'last_error': '',
                'acquired_runtime': None,
                'history': [],
            }
            worker = threading.Thread(
                target=self._run_loop,
                args=(gen, cancel_event, run_cfg),
                name=f'aetherhub-colab-queue-{gen}',
                daemon=True,
            )
            self._thread = worker
            worker.start()

        self.broadcast('state')
        return self.status()

    def stop(self, reason: str = '已手动停止排队。') -> dict[str, Any]:
        with self._lock:
            was_running = bool(self._state.get('running'))
            if self._active_cancel is not None:
                self._active_cancel.set()
            if was_running:
                self._state['running'] = False
                self._state['state'] = 'stopped'
                self._state['next_attempt_at'] = None
                self._state['finished_at'] = round(float(self._clock()), 2)
                self._state['last_message'] = reason
        if was_running:
            self.broadcast('state')
        return self.status()

    def shutdown(self, wait: bool = False) -> None:
        self.stop(reason='AetherHub 正在关闭，队列已停止。')
        th = self._thread
        if wait and th is not None and th.is_alive():
            th.join(timeout=2.0)

    def _finish_locked(
        self,
        *,
        state: str,
        message: str,
        error: str = '',
        acquired_runtime: dict[str, Any] | None = None,
    ) -> None:
        self._state['running'] = False
        self._state['state'] = state
        self._state['next_attempt_at'] = None
        self._state['finished_at'] = round(float(self._clock()), 2)
        self._state['last_message'] = message
        self._state['last_error'] = error
        if acquired_runtime is not None:
            self._state['acquired_runtime'] = acquired_runtime

    def _revert_queue_lease_only(self, endpoint: str) -> None:
        """Undo a lease created by this queue during a cancelled warm adoption without unassigning the runtime."""
        if self.registry is None or not endpoint:
            return
        lock = getattr(self.registry, '_lock', None)
        leases = getattr(self.registry, '_leases', None)
        save_fn = getattr(self.registry, '_save_store_locked', None)
        if lock is None or not isinstance(leases, dict):
            return
        changed = False
        with lock:
            cur = leases.get(endpoint)
            if isinstance(cur, dict) and cur.get('owner_project') == 'aetherhub-colab-queue':
                leases.pop(endpoint, None)
                if callable(save_fn):
                    try:
                        save_fn()
                    except Exception:
                        pass
                changed = True
        if changed:
            self.broadcast('state')

    def _confirm_adopt(
        self,
        *,
        account: str,
        endpoint: str,
        accelerator: str,
        sliding_idle_minutes: float,
        hard_ttl_minutes: float,
        label: str,
        cancel_event: threading.Event,
        rescan_before_retry: bool = True,
    ) -> tuple[dict[str, Any] | None, str]:
        """Adopt runtime into a confirmed Warm Lease with bounded retries; returns (result, error)."""
        if self.registry is None:
            return None, 'registry_unavailable'
        last_err = ''
        for attempt in range(ADOPT_CONFIRM_RETRIES):
            if cancel_event.is_set():
                return None, 'cancelled'
            if rescan_before_retry or attempt > 0:
                try:
                    self.registry.list_runtimes(force=True)
                except Exception as exc:
                    last_err = f'rescan_failed: {exc}'
            try:
                res = self.registry.adopt_runtime(
                    account=account,
                    endpoint=endpoint,
                    label=label or f'Colab Queue ({accelerator})',
                    owner_project='aetherhub-colab-queue',
                    sliding_idle_minutes=sliding_idle_minutes,
                    hard_ttl_minutes=hard_ttl_minutes,
                    auto_unassign=True,
                )
                if isinstance(res, dict) and isinstance(res.get('lease'), dict) and res['lease'].get('endpoint'):
                    return res, ''
                last_err = 'lease_missing_in_adopt_response'
            except Exception as exc:
                last_err = str(exc)[:180]
            if attempt + 1 < ADOPT_CONFIRM_RETRIES and self._adopt_retry_delay_sec > 0:
                if cancel_event.wait(timeout=self._adopt_retry_delay_sec):
                    return None, 'cancelled'
        return None, last_err or 'adopt_failed'

    def _rollback_unassign(self, account: str, endpoint: str, reason: str) -> tuple[bool, str]:
        if self.registry is None:
            return False, 'registry_unavailable'
        try:
            res = self.registry.unassign_runtime(account=account, endpoint=endpoint, reason=reason)
            ok = bool(isinstance(res, dict) and (res.get('ok') or res.get('released') or res.get('gone')))
            return ok, '' if ok else str((res or {}).get('reason') or 'unassign_failed')
        except Exception as exc:
            return False, str(exc)[:180]

    def _remaining_budget(self, expires_at: float) -> float:
        return max(0.0, float(expires_at) - float(self._clock()))

    def _mark_timeout_if_active(self, gen: int, cancel_event: threading.Event) -> None:
        changed = False
        with self._lock:
            if self._is_active_run_locked(gen, cancel_event):
                self._finish_locked(
                    state='timeout',
                    message='已达到最长排队时限，队列自动结束。',
                )
                changed = True
        if changed:
            self.broadcast('state')

    def _verify_hardware(
        self,
        *,
        account: str,
        endpoint: str,
        reported_accel: str,
        allowed_gpus: list[str],
        expires_at: float,
    ) -> tuple[bool, dict[str, Any], str]:
        """Probe actual GPU/VRAM via nvidia-smi and ensure delivered accelerator is in allowed_gpus."""
        rem = self._remaining_budget(expires_at) if expires_at > 0 else DEFAULT_PROBE_TIMEOUT_SEC
        hw = self._invoke_probe(
            account,
            endpoint,
            reported_accel,
            timeout_sec=min(DEFAULT_PROBE_TIMEOUT_SEC, max(8.0, rem)),
        )
        if not isinstance(hw, dict) or not hw.get('ok'):
            return False, {}, str((hw or {}).get('error') or 'hardware_probe_failed')
        gpu_name = str(hw.get('gpu_name') or '').strip()
        inferred = _infer_accel_from_gpu_name(gpu_name)
        verified_accel = (
            inferred
            or str(hw.get('accelerator') or reported_accel or '').strip().upper()
            or reported_accel
        )
        if verified_accel not in allowed_gpus:
            return False, {'accelerator': verified_accel, 'gpu_name': gpu_name}, (
                f'delivered_accelerator_mismatch:{verified_accel}'
            )
        vram_gb = hw.get('vram_gb')
        vram_gb_val = int(vram_gb) if isinstance(vram_gb, (int, float)) and vram_gb > 0 else None
        return True, {
            'accelerator': verified_accel,
            'gpu_name': gpu_name,
            'vram_gb': vram_gb_val,
            'vram_verified': bool(hw.get('vram_verified', vram_gb_val is not None)),
        }, ''

    def _finalize_assigned_runtime(
        self,
        *,
        gen: int,
        cancel_event: threading.Event,
        attempt_no: int,
        acc: str,
        ep: str,
        reported_accel: str,
        wanted_gpu: str,
        shape: str,
        gpu_order: list[str],
        ccu_balance: float | None,
        sliding_idle: float,
        hard_ttl: float,
        label: str,
        expires_at: float,
        round_notes: list[str],
    ) -> str:
        """Verify hardware, adopt Warm Lease, or roll back a newly assigned runtime.

        Returns 'done' if queue finished/stopped, or 'continue' if caller should continue searching.
        """
        now = float(self._clock())

        # Reject mismatched downgrade accelerator immediately before burning CU
        if reported_accel not in gpu_order:
            rolled_back, rb_err = self._rollback_unassign(acc, ep, reason='accelerator_mismatch')
            with self._lock:
                if not self._is_active_run_locked(gen, cancel_event):
                    return 'done'
                detail = (
                    f'Colab 实际分配了非目标卡型 {reported_accel} ({ep})，已自动释放。'
                    if rolled_back
                    else f'Colab 分配了非目标卡型 {reported_accel} ({ep}) 且释放失败（{rb_err}），请立即手动释放！'
                )
                self._append_history_locked({
                    'ts': round(now, 2),
                    'attempt': attempt_no,
                    'account': _account_label(acc),
                    'accelerator': reported_accel,
                    'status': 'accelerator_mismatch',
                    'detail': detail,
                })
                if not rolled_back:
                    self._finish_locked(state='error', message=detail, error=f'mismatch_rollback_failed:{rb_err}')
                    self.broadcast('state')
                    return 'done'
            round_notes.append(f'{_account_label(acc)}/{wanted_gpu}: mismatch({reported_accel})')
            return 'continue'

        with self._lock:
            still_mine = self._is_active_run_locked(gen, cancel_event)
        if not still_mine:
            self._rollback_unassign(acc, ep, reason='stale_queue_cancelled')
            return 'done'

        # Verify actual GPU & VRAM via nvidia-smi (AGENTS.md invariant)
        hw_ok, hw_info, hw_err = self._verify_hardware(
            account=acc,
            endpoint=ep,
            reported_accel=reported_accel,
            allowed_gpus=gpu_order,
            expires_at=expires_at,
        )
        if not hw_ok:
            rolled_back, rb_err = self._rollback_unassign(acc, ep, reason='hardware_verify_failed')
            with self._lock:
                if not self._is_active_run_locked(gen, cancel_event):
                    return 'done'
                detail = (
                    f'{reported_accel} ({ep}) 硬件实测未通过（{hw_err}），已自动回滚释放。'
                    if rolled_back
                    else f'{reported_accel} ({ep}) 硬件实测未通过（{hw_err}）且回滚释放失败（{rb_err}），请立即手动释放！'
                )
                self._append_history_locked({
                    'ts': round(now, 2),
                    'attempt': attempt_no,
                    'account': _account_label(acc),
                    'accelerator': reported_accel,
                    'status': 'hardware_verify_failed',
                    'detail': detail,
                })
                if not rolled_back:
                    self._finish_locked(
                        state='error',
                        message=detail,
                        error=f'hw_verify_failed:{hw_err};rollback_failed:{rb_err}',
                    )
                    self.broadcast('state')
                    return 'done'
            round_notes.append(f'{_account_label(acc)}/{reported_accel}: hw_verify_failed')
            return 'continue'

        verified_accel = str(hw_info.get('accelerator') or reported_accel)

        with self._lock:
            still_mine = self._is_active_run_locked(gen, cancel_event)
        if not still_mine:
            self._rollback_unassign(acc, ep, reason='stale_queue_cancelled')
            return 'done'

        adopted, adopt_err = self._confirm_adopt(
            account=acc,
            endpoint=ep,
            accelerator=verified_accel,
            sliding_idle_minutes=sliding_idle,
            hard_ttl_minutes=hard_ttl,
            label=label,
            cancel_event=cancel_event,
            rescan_before_retry=True,
        )
        if not adopted:
            rolled_back, rb_err = self._rollback_unassign(acc, ep, reason='adopt_failed_rollback')
            with self._lock:
                if not self._is_active_run_locked(gen, cancel_event):
                    return 'done'
                if rolled_back:
                    detail = f'{verified_accel} ({ep}) 托管租约失败（{adopt_err}），已自动回滚释放避免空烧。'
                    round_notes.append(f'{_account_label(acc)}/{verified_accel}: adopt_failed_rolled_back')
                    self._append_history_locked({
                        'ts': round(now, 2),
                        'attempt': attempt_no,
                        'account': _account_label(acc),
                        'accelerator': verified_accel,
                        'status': 'adopt_failed_rolled_back',
                        'detail': detail,
                    })
                    return 'continue'
                detail = (
                    f'已申请到 {verified_accel} ({ep})，但自动托管租约失败（{adopt_err}）且自动回滚释放失败（{rb_err}），'
                    f'请立即在在线实例列表手动核查并释放！'
                )
                self._append_history_locked({
                    'ts': round(now, 2),
                    'attempt': attempt_no,
                    'account': _account_label(acc),
                    'accelerator': verified_accel,
                    'status': 'adopt_and_rollback_failed',
                    'detail': detail,
                })
                self._finish_locked(
                    state='error',
                    message=detail,
                    error=f'adopt_failed:{adopt_err};rollback_failed:{rb_err}',
                )
            self.broadcast('state')
            return 'done'

        vram_gb = hw_info.get('vram_gb')
        gpu_name = str(hw_info.get('gpu_name') or '')
        vram_text = f' {vram_gb}GB' if vram_gb else ''
        acquired = {
            'mode': 'assigned',
            'account': acc,
            'account_label': _account_label(acc),
            'endpoint': ep,
            'accelerator': verified_accel,
            'requested_accelerator': wanted_gpu,
            'gpu_name': gpu_name,
            'shape': shape,
            'vram_gb': vram_gb,
            'vram_verified': bool(hw_info.get('vram_verified')),
            'estimated_ccu_per_hour': ESTIMATED_CCU_PER_HOUR.get(verified_accel, 2.0),
            'ccu_balance': ccu_balance,
            'lease': adopted.get('lease'),
        }
        with self._lock:
            if not self._is_active_run_locked(gen, cancel_event):
                self._rollback_unassign(acc, ep, reason='stale_queue_cancelled')
                return 'done'
            self._append_history_locked({
                'ts': round(now, 2),
                'attempt': attempt_no,
                'account': _account_label(acc),
                'accelerator': verified_accel,
                'status': 'acquired',
                'detail': f'抢卡成功：{verified_accel}{vram_text} ({ep})，已实测显存并确认托管租约',
            })
            self._finish_locked(
                state='acquired',
                message=f'已成功申请 {verified_accel}{vram_text}（{_account_label(acc)}），实测硬件正常并已挂载空闲自动释卡租约。',
                acquired_runtime=acquired,
            )
        self.broadcast('state')
        return 'done'

    def _run_one_cycle(self, gen: int, cancel_event: threading.Event, run_cfg: dict[str, Any]) -> bool:
        """Execute a single scan + priority fallback assign pass. Returns True if queue should stop."""
        gpu_order = list(run_cfg['gpu_order'])
        target_account = str(run_cfg.get('account') or '')
        shape = str(run_cfg.get('shape') or 'HIGH_RAM')
        allow_paid = bool(run_cfg.get('allow_paid'))
        prefer_warm = bool(run_cfg.get('prefer_warm', True))
        sliding_idle = float(run_cfg.get('sliding_idle_minutes') or DEFAULT_SLIDING_IDLE_MINUTES)
        hard_ttl = float(run_cfg.get('hard_ttl_minutes') or DEFAULT_HARD_TTL_MINUTES)
        label = str(run_cfg.get('label') or '')
        expires_at = float(run_cfg.get('expires_at') or 0.0)

        with self._lock:
            if not self._is_active_run_locked(gen, cancel_event):
                return True
            if expires_at > 0 and self._remaining_budget(expires_at) <= 0:
                self._finish_locked(state='timeout', message='已达到最长排队时限，队列自动结束。')
                self.broadcast('state')
                return True
            self._state['attempt'] = int(self._state.get('attempt') or 0) + 1
            attempt_no = self._state['attempt']
            self._state['state'] = 'checking'
            self._state['next_attempt_at'] = None
            self._state['last_message'] = f'第 {attempt_no} 轮探测：扫描在线实例与账号状态…'
        self.broadcast('state')

        settings = compute_colab.colab_settings(self.config)
        ccu_floor = float(settings.get('min_ccu_floor', 2.0) or 0.0)
        disabled = set(settings.get('disabled_accounts') or [])

        try:
            scan = self.registry.list_runtimes(force=True)
        except Exception as exc:
            now = float(self._clock())
            with self._lock:
                if not self._is_active_run_locked(gen, cancel_event):
                    return True
                self._state['last_error'] = f'扫描账号失败：{exc}'
                self._append_history_locked({
                    'ts': round(now, 2),
                    'attempt': attempt_no,
                    'status': 'scan_error',
                    'detail': str(exc)[:180],
                })
            return False

        if cancel_event.is_set():
            return True
        if expires_at > 0 and self._remaining_budget(expires_at) <= 0:
            self._mark_timeout_if_active(gen, cancel_event)
            return True

        scanned_accounts = [
            acc for acc in (scan.get('accounts_scanned') or [])
            if acc not in disabled
        ]
        if target_account:
            if target_account in disabled:
                with self._lock:
                    if self._is_active_run_locked(gen, cancel_event):
                        self._finish_locked(
                            state='error',
                            message=f'目标账号 {_account_label(target_account)} 已被禁用，队列已停止。',
                            error='account_disabled',
                        )
                        self.broadcast('state')
                return True
            candidate_accounts = [target_account] if target_account in scanned_accounts else []
        else:
            candidate_accounts = list(scanned_accounts)

        if not candidate_accounts:
            msg = (
                f'目标账号 {_account_label(target_account)} 未登录或未启用，队列已停止。'
                if target_account
                else '未检测到已登录且启用的 Google Colab 账号，队列已停止。'
            )
            with self._lock:
                if self._is_active_run_locked(gen, cancel_event):
                    self._finish_locked(state='error', message=msg, error='no_colab_accounts')
                    self.broadcast('state')
            return True

        live_runtimes = list(scan.get('runtimes') or [])
        balance_by_acc: dict[str, float | None] = {}
        pre_endpoints_by_acc: dict[str, set[str]] = {acc: set() for acc in candidate_accounts}
        for rt in live_runtimes:
            acc = str(rt.get('account') or '')
            ep = str(rt.get('endpoint') or '').strip()
            if acc and ep:
                pre_endpoints_by_acc.setdefault(acc, set()).add(ep)
            if acc and isinstance(rt.get('ccu_balance'), (int, float)):
                balance_by_acc[acc] = float(rt['ccu_balance'])

        # 1) Warm reuse check first (strictly excluding occupied/managed/leased runtimes)
        if prefer_warm:
            for wanted_gpu in gpu_order:
                for rt in live_runtimes:
                    if cancel_event.is_set():
                        return True
                    if expires_at > 0 and self._remaining_budget(expires_at) <= 0:
                        self._mark_timeout_if_active(gen, cancel_event)
                        return True
                    rt_acc = str(rt.get('account') or '')
                    rt_accel = str(rt.get('accelerator') or '').upper()
                    rt_ep = str(rt.get('endpoint') or '').strip()
                    if not rt_ep or rt_accel != wanted_gpu:
                        continue
                    if rt_acc not in candidate_accounts:
                        continue
                    if _is_runtime_occupied(rt):
                        continue
                    if _is_paid_colab_accelerator(rt_accel) and not allow_paid:
                        continue

                    hw_ok, hw_info, hw_err = self._verify_hardware(
                        account=rt_acc,
                        endpoint=rt_ep,
                        reported_accel=rt_accel,
                        allowed_gpus=gpu_order,
                        expires_at=expires_at,
                    )
                    now = float(self._clock())
                    if not hw_ok:
                        with self._lock:
                            if not self._is_active_run_locked(gen, cancel_event):
                                return True
                            self._append_history_locked({
                                'ts': round(now, 2),
                                'attempt': attempt_no,
                                'account': _account_label(rt_acc),
                                'accelerator': rt_accel,
                                'status': 'warm_hw_probe_failed',
                                'detail': f'热机 {rt_ep} 硬件核验未通过：{hw_err}',
                            })
                        continue

                    verified_accel = str(hw_info.get('accelerator') or rt_accel)
                    adopted, adopt_err = self._confirm_adopt(
                        account=rt_acc,
                        endpoint=rt_ep,
                        accelerator=verified_accel,
                        sliding_idle_minutes=sliding_idle,
                        hard_ttl_minutes=hard_ttl,
                        label=label,
                        cancel_event=cancel_event,
                        rescan_before_retry=False,
                    )
                    now = float(self._clock())
                    if not adopted:
                        with self._lock:
                            if not self._is_active_run_locked(gen, cancel_event):
                                return True
                            self._append_history_locked({
                                'ts': round(now, 2),
                                'attempt': attempt_no,
                                'account': _account_label(rt_acc),
                                'accelerator': verified_accel,
                                'status': 'adopt_failed',
                                'detail': f'热机 {rt_ep} 纳管失败：{adopt_err}',
                            })
                        continue

                    vram_gb = hw_info.get('vram_gb')
                    vram_text = f' {vram_gb}GB' if vram_gb else ''
                    acquired = {
                        'mode': 'warm_reused',
                        'account': rt_acc,
                        'account_label': _account_label(rt_acc),
                        'endpoint': rt_ep,
                        'accelerator': verified_accel,
                        'gpu_name': str(hw_info.get('gpu_name') or ''),
                        'vram_gb': vram_gb,
                        'vram_verified': bool(hw_info.get('vram_verified')),
                        'estimated_ccu_per_hour': ESTIMATED_CCU_PER_HOUR.get(verified_accel, 2.0),
                        'ccu_balance': rt.get('ccu_balance'),
                        'lease': adopted.get('lease'),
                    }
                    with self._lock:
                        if not self._is_active_run_locked(gen, cancel_event):
                            # Undo only the local lease we just persisted; never unassign pre-existing runtime
                            self._revert_queue_lease_only(rt_ep)
                            return True
                        self._append_history_locked({
                            'ts': round(now, 2),
                            'attempt': attempt_no,
                            'account': _account_label(rt_acc),
                            'accelerator': verified_accel,
                            'status': 'reused_warm',
                            'detail': f'已复用空闲热机 {verified_accel}{vram_text} ({rt_ep}) 并确认托管租约',
                        })
                        self._finish_locked(
                            state='acquired',
                            message=f'已复用空闲热机 {verified_accel}{vram_text}（{_account_label(rt_acc)}），并已确认挂载空闲自动释卡租约。',
                            acquired_runtime=acquired,
                        )
                    self.broadcast('state')
                    return True

        # 2) Priority-ordered allocation across all eligible accounts:
        #    iterate gpu_order OUTER and accounts INNER so account B's G4 is tried before account A's T4.
        round_notes: list[str] = []
        any_eligible_attempt = False
        all_cooling_down = True
        blocked_accounts_this_round: set[str] = set()
        cooldown_noted: set[str] = set()

        for wanted_gpu in gpu_order:
            if cancel_event.is_set():
                return True
            is_paid = _is_paid_colab_accelerator(wanted_gpu)
            if is_paid and not allow_paid:
                continue

            for acc in candidate_accounts:
                if cancel_event.is_set():
                    return True
                if acc in blocked_accounts_this_round:
                    continue
                rem_budget = self._remaining_budget(expires_at) if expires_at > 0 else DEFAULT_ASSIGN_TIMEOUT_SEC
                if expires_at > 0 and rem_budget <= 0:
                    self._mark_timeout_if_active(gen, cancel_event)
                    return True

                # Re-check churn cooldown before EVERY assignment (including right after rollback)
                churn = self.registry.account_churn_status(acc)
                if str(churn.get('risk') or '').lower() == 'cooldown':
                    if acc not in cooldown_noted:
                        cd_sec = int(round(float(churn.get('cooldown_remaining_sec') or 0)))
                        round_notes.append(f'{_account_label(acc)}: 防抖冷却中({cd_sec}s)')
                        cooldown_noted.add(acc)
                    blocked_accounts_this_round.add(acc)
                    continue
                all_cooling_down = False

                acc_bal = balance_by_acc.get(acc)
                if is_paid and acc_bal is not None and acc_bal < ccu_floor:
                    round_notes.append(f'{_account_label(acc)}/{wanted_gpu}: 余额 {acc_bal:.2f} < 底线 {ccu_floor:.2f}')
                    continue

                any_eligible_attempt = True
                with self._lock:
                    if not self._is_active_run_locked(gen, cancel_event):
                        return True
                    self._state['last_message'] = f'第 {attempt_no} 轮：正在为 {_account_label(acc)} 申请 {wanted_gpu}…'
                self.broadcast('state')

                pre_eps = set(pre_endpoints_by_acc.get(acc) or set())
                call_timeout = min(DEFAULT_ASSIGN_TIMEOUT_SEC, max(5.0, rem_budget))
                res = self._invoke_assign(
                    acc,
                    wanted_gpu,
                    shape,
                    ccu_floor=ccu_floor,
                    is_paid=is_paid,
                    timeout_sec=call_timeout,
                )
                now = float(self._clock())

                if isinstance(res, dict) and res.get('ok') and res.get('endpoint'):
                    ep = str(res['endpoint']).strip()
                    actual_accel = str(res.get('accelerator') or wanted_gpu).strip().upper() or wanted_gpu
                    pre_endpoints_by_acc.setdefault(acc, set()).add(ep)
                    try:
                        self.registry.record_churn_event(acc, 'assign', actual_accel)
                    except Exception:
                        pass
                    outcome = self._finalize_assigned_runtime(
                        gen=gen,
                        cancel_event=cancel_event,
                        attempt_no=attempt_no,
                        acc=acc,
                        ep=ep,
                        reported_accel=actual_accel,
                        wanted_gpu=wanted_gpu,
                        shape=shape,
                        gpu_order=gpu_order,
                        ccu_balance=res.get('ccu_balance', acc_bal),
                        sliding_idle=sliding_idle,
                        hard_ttl=hard_ttl,
                        label=label,
                        expires_at=expires_at,
                        round_notes=round_notes,
                    )
                    if outcome == 'done':
                        return True
                    continue

                code = str((res or {}).get('code') or 'unavailable')
                err_txt = str((res or {}).get('error') or code)[:140]
                if isinstance((res or {}).get('ccu_balance'), (int, float)):
                    acc_bal = float(res['ccu_balance'])
                    balance_by_acc[acc] = acc_bal

                # Reconcile timed-out assign() before allowing any further assignment on this account
                if code == 'timeout':
                    try:
                        post_scan = self.registry.list_runtimes(force=True)
                        post_rts = [
                            rt for rt in (post_scan.get('runtimes') or [])
                            if str(rt.get('account') or '') == acc
                        ]
                        new_rts = [
                            rt for rt in post_rts
                            if str(rt.get('endpoint') or '').strip() not in pre_eps
                            and str(rt.get('endpoint') or '').strip()
                        ]
                    except Exception as rec_exc:
                        new_rts = []
                        blocked_accounts_this_round.add(acc)
                        round_notes.append(f'{_account_label(acc)}/{wanted_gpu}: timeout_unreconciled')
                        with self._lock:
                            if self._is_active_run_locked(gen, cancel_event):
                                self._append_history_locked({
                                    'ts': round(now, 2),
                                    'attempt': attempt_no,
                                    'account': _account_label(acc),
                                    'accelerator': wanted_gpu,
                                    'status': 'timeout_unreconciled',
                                    'detail': f'申请超时且复查失败（{rec_exc}），本轮暂停该账号防重复开卡',
                                })
                        continue

                    if new_rts:
                        rt_new = new_rts[0]
                        ep_new = str(rt_new.get('endpoint') or '').strip()
                        accel_new = str(rt_new.get('accelerator') or wanted_gpu).strip().upper() or wanted_gpu
                        pre_endpoints_by_acc.setdefault(acc, set()).add(ep_new)
                        try:
                            self.registry.record_churn_event(acc, 'assign', accel_new)
                        except Exception:
                            pass
                        outcome = self._finalize_assigned_runtime(
                            gen=gen,
                            cancel_event=cancel_event,
                            attempt_no=attempt_no,
                            acc=acc,
                            ep=ep_new,
                            reported_accel=accel_new,
                            wanted_gpu=wanted_gpu,
                            shape=shape,
                            gpu_order=gpu_order,
                            ccu_balance=rt_new.get('ccu_balance', acc_bal),
                            sliding_idle=sliding_idle,
                            hard_ttl=hard_ttl,
                            label=label,
                            expires_at=expires_at,
                            round_notes=round_notes,
                        )
                        if outcome == 'done':
                            return True
                        blocked_accounts_this_round.add(acc)
                        continue
                    # Even if no runtime showed up immediately, stop allocating on this account this cycle
                    blocked_accounts_this_round.add(acc)

                round_notes.append(f'{_account_label(acc)}/{wanted_gpu}: {code}')
                with self._lock:
                    if not self._is_active_run_locked(gen, cancel_event):
                        return True
                    self._append_history_locked({
                        'ts': round(now, 2),
                        'attempt': attempt_no,
                        'account': _account_label(acc),
                        'accelerator': wanted_gpu,
                        'status': code,
                        'detail': err_txt,
                    })
                    if code == 'missing_colab_cli':
                        self._finish_locked(
                            state='error',
                            message='缺少 google-colab-cli，无法申请 Colab 显卡。',
                            error=err_txt,
                        )
                        self.broadcast('state')
                        return True
                if code in {'too_many_assignments', 'auth_error', 'rate_limited', 'ccu_below_floor', 'ccu_balance_unknown'}:
                    blocked_accounts_this_round.add(acc)

        summary = '；'.join(round_notes[:4]) or '暂无可用空闲卡'
        if all_cooling_down and not any_eligible_attempt:
            summary = f'全部候选账号处于防抖冷却中（{summary}），等待下一轮复查。'
        with self._lock:
            if self._is_active_run_locked(gen, cancel_event):
                self._state['last_message'] = f'第 {attempt_no} 轮未命中：{summary}'
                self._state['last_error'] = ''
        return False

    def _run_loop(self, gen: int, cancel_event: threading.Event, run_cfg: dict[str, Any]) -> None:
        expires_at = float(run_cfg.get('expires_at') or 0.0)
        interval = int(run_cfg.get('interval_sec') or DEFAULT_INTERVAL_SEC)
        try:
            while not cancel_event.is_set():
                with self._lock:
                    if not self._is_active_run_locked(gen, cancel_event):
                        return
                    if expires_at > 0 and self._remaining_budget(expires_at) <= 0:
                        self._finish_locked(
                            state='timeout',
                            message='已达到最长排队时限，队列自动结束。',
                        )
                        self.broadcast('state')
                        return

                done = self._run_one_cycle(gen, cancel_event, run_cfg)
                if done or cancel_event.is_set():
                    return

                now_after = float(self._clock())
                with self._lock:
                    if not self._is_active_run_locked(gen, cancel_event):
                        return
                    if expires_at > 0 and now_after >= expires_at:
                        self._finish_locked(
                            state='timeout',
                            message='已达到最长排队时限，队列自动结束。',
                        )
                        self.broadcast('state')
                        return
                    wait_sec = min(float(interval), max(1.0, expires_at - now_after)) if expires_at > 0 else float(interval)
                    self._state['state'] = 'queued'
                    self._state['next_attempt_at'] = round(now_after + wait_sec, 2)
                self.broadcast('state')

                if cancel_event.wait(timeout=wait_sec):
                    return
        except Exception as exc:
            with self._lock:
                if self._is_active_run_locked(gen, cancel_event):
                    self._finish_locked(
                        state='error',
                        message=f'抢卡队列异常中止：{type(exc).__name__}',
                        error=str(exc)[:200],
                    )
                    self.broadcast('state')
