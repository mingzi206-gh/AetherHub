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
import random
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
MAX_DURATION_MINUTES = 480
DEFAULT_DURATION_MINUTES = 120

DEFAULT_SLIDING_IDLE_MINUTES = 30.0
DEFAULT_HARD_TTL_MINUTES = 240.0
DEFAULT_ASSIGN_TIMEOUT_SEC = 60.0
DEFAULT_PROBE_TIMEOUT_SEC = 30.0
ADOPT_CONFIRM_RETRIES = 3
ADOPT_RETRY_DELAY_SEC = 1.0
DEFAULT_MAX_ATTEMPTS_PER_ACCOUNT = 0
DEFAULT_INTRA_ACCOUNT_PACING_SEC = 3.0
DEFAULT_JITTER_RATIO = 0.15
RATE_LIMIT_BACKOFF_SCHEDULE: tuple[float, ...] = (300.0, 900.0)
VALID_WARM_POLICIES = frozenset({'managed_only', 'adopt_external', 'disabled'})
REUSABLE_WARM_OWNERS = frozenset({'', 'aetherhub-colab-queue', 'aetherhub-warm-pool'})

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
# Google Colab only accepts shape=hm (HIGH_RAM) on A100/T4; G4/H100/L4/TPU require Shape.STANDARD.
if accel_key in ('A100', 'T4') and str(shape_name or '').strip().upper() == 'HIGH_RAM':
    shape_enum = Shape.HIGH_RAM
else:
    shape_enum = Shape.STANDARD
try:
    ccu_floor = max(0.0, float(ccu_floor_raw or 0.0))
except (TypeError, ValueError):
    ccu_floor = 0.0
is_paid = str(is_paid_raw or '').strip().lower() in ('1', 'true', 'yes')

with sess:
    cli = Client(Prod(), sess)
    ccu_balance = None
    eligible_set = None
    ineligible_set = set()
    try:
        raw_ccu = cli._issue_request(f'{cli.colab_domain.rstrip("/")}/tun/m/ccu-info', schema=None)
        if not isinstance(raw_ccu, dict):
            raw_resp = sess.get(
                f'{cli.colab_domain.rstrip("/")}/tun/m/ccu-info',
                params={'authuser': '0'},
                headers={'Accept': 'application/json', 'X-Colab-Client-Agent': 'vscode'},
                timeout=15,
            )
            if raw_resp.ok:
                txt = raw_resp.text.lstrip()
                if txt.startswith(")]}'"):
                    txt = txt.split('\n', 1)[1] if '\n' in txt else txt[4:]
                raw_ccu = json.loads(txt)
        if isinstance(raw_ccu, dict):
            bal = raw_ccu.get('currentBalance')
            if isinstance(bal, (int, float)):
                ccu_balance = round(float(bal), 2)
            elig_items = []
            for key in ('eligibleGpus', 'eligibleTpus', 'eligibleAccelerators'):
                vals = raw_ccu.get(key)
                if isinstance(vals, list):
                    elig_items.extend(str(v).strip().upper() for v in vals if str(v).strip())
            if elig_items:
                eligible_set = set(elig_items)
            inelig_vals = raw_ccu.get('ineligibleGpus')
            if isinstance(inelig_vals, list):
                ineligible_set.update(str(v).strip().upper() for v in inelig_vals if str(v).strip())
    except Exception:
        pass
    if ccu_balance is None:
        try:
            usage = cli.get_consumption_user_info()
            bal = getattr(usage, 'paid_compute_units_balance', None)
            if isinstance(bal, (int, float)):
                ccu_balance = round(float(bal), 2)
        except Exception:
            pass
    if accel_key in ineligible_set or (eligible_set is not None and accel_key not in eligible_set and accel_key != 'T4'):
        elig_desc = ', '.join(sorted(eligible_set)) if eligible_set else 'unknown'
        print(json.dumps({
            'ok': False,
            'code': 'ineligible_gpu',
            'account': account,
            'accelerator': accel_key,
            'ccu_balance': ccu_balance,
            'error': f'账号套餐不支持 {accel_key}（可用: {elig_desc}），后续轮次自动跳过。',
        }, ensure_ascii=False))
        raise SystemExit(0)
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
        req = getattr(exc, 'request', None)
        method = str(getattr(req, 'method', '') or '').upper()
        reason = str(getattr(resp, 'reason', '') or '').strip()
        if status is None and resp is not None:
            status = getattr(resp, 'status_code', None)
        msg = str(exc or '')
        body = str(getattr(exc, 'response_body', '') or '')
        low = (ename + ' ' + msg + ' ' + body + ' ' + reason).lower()
        if status == 412 or 'toomanyassignments' in low or 'too many' in low:
            code = 'too_many_assignments'
        elif status == 429 or 'rate' in low or 'quota' in low or 'limit' in low:
            code = 'rate_limited'
        elif status in (401, 403) or 'unauthorized' in low or 'forbidden' in low:
            code = 'auth_error'
        elif status == 503 or 'unavailable' in low or 'capacity' in low or 'denylist' in low or 'not available' in low:
            code = 'unavailable'
        else:
            code = 'assign_failed'
        short_err = f'HTTP {status} {reason}'.strip() if status else f'{ename}: {msg[:160]}'
        if method and status:
            short_err = f'{short_err} ({method} /tun/m/assign)'
        print(json.dumps({
            'ok': False,
            'code': code,
            'status': status,
            'account': account,
            'accelerator': accel_key,
            'ccu_balance': ccu_balance,
            'error': short_err[:180],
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


def _is_reusable_managed_warm(rt: dict[str, Any]) -> bool:
    """Return True only if a runtime is an idle AetherHub-owned warm lease (not a personal browser notebook or busy service)."""
    if rt.get('managed_by_aetherhub') or rt.get('service_id'):
        return False
    lease = rt.get('lease') if isinstance(rt.get('lease'), dict) else None
    if not rt.get('adopted') or not lease:
        return False
    owner = str(lease.get('owner_project') or '').strip()
    return owner in REUSABLE_WARM_OWNERS


def _normalize_warm_policy(warm_policy: Any, prefer_warm: bool) -> str:
    if warm_policy is None or str(warm_policy).strip() == '':
        return 'managed_only' if prefer_warm else 'disabled'
    val = str(warm_policy).strip().lower()
    if val not in VALID_WARM_POLICIES:
        raise Attention(f'无效的 warm_policy：{val}（仅支持 managed_only / adopt_external / disabled）。')
    return val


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
        pacing_sec: float = DEFAULT_INTRA_ACCOUNT_PACING_SEC,
        jitter_ratio: float = DEFAULT_JITTER_RATIO,
        max_attempts_per_account: int = DEFAULT_MAX_ATTEMPTS_PER_ACCOUNT,
    ):
        self.config = config
        self.root = Path(root or config.get('workbench_root') or ROOT).resolve()
        self.registry = registry
        self.broadcast = broadcast or (lambda *a, **kw: None)
        self._assign_fn = assign_fn
        self._probe_fn = probe_fn
        self._clock = clock_fn or time.time
        self._adopt_retry_delay_sec = max(0.0, float(adopt_retry_delay_sec))
        self._pacing_sec = max(0.0, float(pacing_sec))
        self._jitter_ratio = max(0.0, min(0.5, float(jitter_ratio)))
        self._max_attempts_per_account = max(0, int(max_attempts_per_account))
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
            'warm_policy': 'managed_only',
            'auto_unassign': True,
            'min_vram_gb': 0,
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
            'detected_external_runtimes': [],
            'orphan_warnings': [],
            'history': [],
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            now = float(self._clock())
            snap = dict(self._state)
            snap['gpu_order'] = list(self._state.get('gpu_order') or [])
            snap['history'] = [dict(x) for x in (self._state.get('history') or [])]
            snap['detected_external_runtimes'] = [
                dict(x) for x in (self._state.get('detected_external_runtimes') or [])
            ]
            snap['orphan_warnings'] = [
                dict(x) for x in (self._state.get('orphan_warnings') or [])
            ]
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
            snap['max_duration_minutes'] = MAX_DURATION_MINUTES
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
        warm_policy: Any = None,
        auto_unassign: Any = True,
        min_vram_gb: Any = 0,
        sliding_idle_minutes: float = DEFAULT_SLIDING_IDLE_MINUTES,
        hard_ttl_minutes: float = DEFAULT_HARD_TTL_MINUTES,
        label: str = '',
    ) -> dict[str, Any]:
        if self.registry is None:
            raise Attention('Colab 运行时管理器未初始化，无法启动抢卡队列。')
        if not isinstance(allow_paid, bool):
            raise Attention('参数 allow_paid 必须为布尔值（true/false）。')
        if not isinstance(auto_unassign, bool):
            raise Attention('参数 auto_unassign 必须为布尔值（true/false）。')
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
        clean_warm_policy = _normalize_warm_policy(warm_policy, bool(prefer_warm))
        clean_min_vram = _clamp_int(min_vram_gb, 0, 0, 256)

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
                'prefer_warm': clean_warm_policy != 'disabled',
                'warm_policy': clean_warm_policy,
                'auto_unassign': auto_unassign,
                'min_vram_gb': clean_min_vram,
                'sliding_idle_minutes': round(clean_idle_min, 1),
                'hard_ttl_minutes': round(clean_hard_min, 1),
                'label': str(label or '').strip()[:80],
                'expires_at': round(now + clean_max_min * 60.0, 2),
                'rate_limit_strikes': {},
                'backoff_until': {},
                'disqualified_accounts': set(),
                'attempts_by_account': {},
                'timed_out_pre_eps': {},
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
                'prefer_warm': clean_warm_policy != 'disabled',
                'warm_policy': clean_warm_policy,
                'auto_unassign': auto_unassign,
                'min_vram_gb': clean_min_vram,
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
                'detected_external_runtimes': [],
                'orphan_warnings': [],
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
        auto_unassign: bool = True,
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
                    auto_unassign=bool(auto_unassign),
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
        min_vram_gb: int = 0,
    ) -> tuple[bool, dict[str, Any], str]:
        """Probe actual GPU/VRAM via nvidia-smi and ensure delivered accelerator & VRAM meet requirements."""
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
        if min_vram_gb > 0 and verified_accel not in TPU_ACCELS:
            if vram_gb_val is None or vram_gb_val < int(min_vram_gb):
                return False, {'accelerator': verified_accel, 'gpu_name': gpu_name, 'vram_gb': vram_gb_val}, (
                    f'vram_below_minimum:{vram_gb_val or 0}GB<{int(min_vram_gb)}GB'
                )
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
        auto_unassign: bool = True,
        min_vram_gb: int = 0,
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
            min_vram_gb=min_vram_gb,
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
            auto_unassign=auto_unassign,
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
        warm_policy = str(run_cfg.get('warm_policy') or ('managed_only' if run_cfg.get('prefer_warm', True) else 'disabled'))
        auto_unassign = bool(run_cfg.get('auto_unassign', True))
        min_vram_gb = int(run_cfg.get('min_vram_gb') or 0)
        sliding_idle = float(run_cfg.get('sliding_idle_minutes') or DEFAULT_SLIDING_IDLE_MINUTES)
        hard_ttl = float(run_cfg.get('hard_ttl_minutes') or DEFAULT_HARD_TTL_MINUTES)
        label = str(run_cfg.get('label') or '')
        expires_at = float(run_cfg.get('expires_at') or 0.0)
        rate_limit_strikes: dict[str, int] = run_cfg.setdefault('rate_limit_strikes', {})
        backoff_until: dict[str, float] = run_cfg.setdefault('backoff_until', {})
        disqualified_accounts: set[str] = run_cfg.setdefault('disqualified_accounts', set())
        attempts_by_account: dict[str, int] = run_cfg.setdefault('attempts_by_account', {})
        timed_out_pre_eps: dict[str, set[str]] = run_cfg.setdefault('timed_out_pre_eps', {})
        ineligible_pairs: set[tuple[str, str]] = run_cfg.setdefault('ineligible_pairs', set())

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

        # 0) Cross-round delayed timeout orphan detection: if a previously timed-out account
        #    now shows a brand-new unmanaged paid runtime, do NOT double-assign on that account!
        for prev_acc, old_eps in list(timed_out_pre_eps.items()):
            if prev_acc not in candidate_accounts:
                continue
            late_orphans = [
                rt for rt in live_runtimes
                if str(rt.get('account') or '') == prev_acc
                and str(rt.get('endpoint') or '').strip()
                and str(rt.get('endpoint') or '').strip() not in old_eps
                and not _is_runtime_occupied(rt)
                and _is_paid_colab_accelerator(str(rt.get('accelerator') or '').upper())
            ]
            if late_orphans:
                disqualified_accounts.add(prev_acc)
                timed_out_pre_eps.pop(prev_acc, None)
                now_o = float(self._clock())
                with self._lock:
                    if self._is_active_run_locked(gen, cancel_event):
                        warnings_list = list(self._state.get('orphan_warnings') or [])
                        for ort in late_orphans:
                            o_ep = str(ort.get('endpoint') or '').strip()
                            o_acc_lbl = _account_label(prev_acc)
                            o_accel = str(ort.get('accelerator') or 'GPU').upper()
                            warnings_list.append({
                                'ts': round(now_o, 2),
                                'account': prev_acc,
                                'account_label': o_acc_lbl,
                                'endpoint': o_ep,
                                'accelerator': o_accel,
                                'detail': f'上轮超时后延迟冒出未托管付费卡 {o_accel} ({o_ep})，已暂停该账号防重复开卡，请核查接管或释放！',
                            })
                            self._append_history_locked({
                                'ts': round(now_o, 2),
                                'attempt': attempt_no,
                                'account': o_acc_lbl,
                                'accelerator': o_accel,
                                'status': 'orphan_runtime_detected',
                                'detail': f'检测到超时后延迟生效的未托管付费卡 {o_accel} ({o_ep})，已暂停该账号。',
                            })
                        self._state['orphan_warnings'] = warnings_list[-10:]
                self.broadcast('state')
            else:
                timed_out_pre_eps.pop(prev_acc, None)

        # Surface unmanaged external browser runtimes matching gpu_order so the UI can prompt
        # one-click adopt instead of silently hijacking personal notebooks.
        detected_external: list[dict[str, Any]] = []
        for rt in live_runtimes:
            rt_acc = str(rt.get('account') or '')
            rt_accel = str(rt.get('accelerator') or '').upper()
            rt_ep = str(rt.get('endpoint') or '').strip()
            if (
                rt_ep
                and rt_acc in candidate_accounts
                and rt_accel in gpu_order
                and not _is_runtime_occupied(rt)
            ):
                detected_external.append({
                    'account': rt_acc,
                    'account_label': _account_label(rt_acc),
                    'endpoint': rt_ep,
                    'accelerator': rt_accel,
                    'estimated_ccu_per_hour': rt.get('estimated_ccu_per_hour', ESTIMATED_CCU_PER_HOUR.get(rt_accel, 2.0)),
                    'ccu_balance': rt.get('ccu_balance'),
                })
        with self._lock:
            if self._is_active_run_locked(gen, cancel_event):
                self._state['detected_external_runtimes'] = detected_external

        # 1) Warm reuse check first (3-tier ownership policy):
        #    - managed_only (default): ONLY reuse idle AetherHub-owned warm leases; never hijack personal browser notebooks.
        #    - adopt_external (opt-in): also explicitly adopt unoccupied external browser runtimes.
        #    - disabled: skip warm reuse and assign fresh.
        if warm_policy in {'managed_only', 'adopt_external'}:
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
                    is_managed_warm = _is_reusable_managed_warm(rt)
                    is_unoccupied_external = not _is_runtime_occupied(rt)
                    if warm_policy == 'managed_only':
                        if not is_managed_warm:
                            continue
                    else:
                        if not (is_managed_warm or is_unoccupied_external):
                            continue
                    if _is_paid_colab_accelerator(rt_accel) and not allow_paid:
                        continue

                    hw_ok, hw_info, hw_err = self._verify_hardware(
                        account=rt_acc,
                        endpoint=rt_ep,
                        reported_accel=rt_accel,
                        allowed_gpus=gpu_order,
                        expires_at=expires_at,
                        min_vram_gb=min_vram_gb,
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
                        auto_unassign=auto_unassign,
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
                            # Undo only newly persisted lease for external runtimes; never unassign pre-existing runtime
                            if not is_managed_warm:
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
        used_accounts_this_round: set[str] = set()

        for wanted_gpu in gpu_order:
            if cancel_event.is_set():
                return True
            is_paid = _is_paid_colab_accelerator(wanted_gpu)
            if is_paid and not allow_paid:
                continue

            for acc in candidate_accounts:
                if cancel_event.is_set():
                    return True
                if acc in blocked_accounts_this_round or acc in disqualified_accounts:
                    continue
                if (acc, wanted_gpu) in ineligible_pairs:
                    continue
                now_chk = float(self._clock())
                rem_budget = self._remaining_budget(expires_at) if expires_at > 0 else DEFAULT_ASSIGN_TIMEOUT_SEC
                if expires_at > 0 and rem_budget <= 0:
                    self._mark_timeout_if_active(gen, cancel_event)
                    return True

                # Cross-round 429 exponential backoff check
                bo_until = float(backoff_until.get(acc, 0.0) or 0.0)
                if bo_until > now_chk:
                    rem_bo = int(round(bo_until - now_chk))
                    if acc not in cooldown_noted:
                        round_notes.append(f'{_account_label(acc)}: 429 限流退避中({rem_bo}s)')
                        cooldown_noted.add(acc)
                    blocked_accounts_this_round.add(acc)
                    continue

                # Per-account total assign budget cap for this queue session (0 = unbounded, paced by interval/backoff/cooldown)
                if self._max_attempts_per_account > 0 and int(attempts_by_account.get(acc, 0)) >= self._max_attempts_per_account:
                    disqualified_accounts.add(acc)
                    round_notes.append(f'{_account_label(acc)}: 已达防风控请求上限({self._max_attempts_per_account})')
                    continue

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

                # Intra-round pacing between sequential assigns on the same account
                if acc in used_accounts_this_round and self._pacing_sec > 0:
                    if cancel_event.wait(timeout=min(self._pacing_sec, max(0.0, rem_budget))):
                        return True
                    if expires_at > 0 and self._remaining_budget(expires_at) <= 0:
                        self._mark_timeout_if_active(gen, cancel_event)
                        return True

                any_eligible_attempt = True
                used_accounts_this_round.add(acc)
                attempts_by_account[acc] = int(attempts_by_account.get(acc, 0)) + 1
                with self._lock:
                    if not self._is_active_run_locked(gen, cancel_event):
                        return True
                    self._state['last_message'] = f'第 {attempt_no} 轮：正在为 {_account_label(acc)} 申请 {wanted_gpu}…'
                self.broadcast('state')

                pre_eps = set(pre_endpoints_by_acc.get(acc) or set())
                call_timeout = min(DEFAULT_ASSIGN_TIMEOUT_SEC, max(5.0, self._remaining_budget(expires_at) if expires_at > 0 else DEFAULT_ASSIGN_TIMEOUT_SEC))
                assign_lock_fn = getattr(self.registry, 'account_assign_lock', None)
                lock_obj = assign_lock_fn(acc) if callable(assign_lock_fn) else None
                acquired_lock = False
                if lock_obj is not None:
                    acquired_lock = lock_obj.acquire(blocking=False)
                    if not acquired_lock:
                        round_notes.append(f'{_account_label(acc)}: 账号正执行其他分配，本轮跳过防撞锁')
                        blocked_accounts_this_round.add(acc)
                        continue
                try:
                    res = self._invoke_assign(
                        acc,
                        wanted_gpu,
                        shape,
                        ccu_floor=ccu_floor,
                        is_paid=is_paid,
                        timeout_sec=call_timeout,
                    )
                finally:
                    if acquired_lock and lock_obj is not None:
                        lock_obj.release()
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
                        auto_unassign=auto_unassign,
                        min_vram_gb=min_vram_gb,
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
                        timed_out_pre_eps[acc] = set(pre_eps)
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
                            auto_unassign=auto_unassign,
                            min_vram_gb=min_vram_gb,
                        )
                        if outcome == 'done':
                            return True
                        blocked_accounts_this_round.add(acc)
                        continue
                    # Even if no runtime showed up immediately, remember pre_eps to catch delayed allocations next round
                    timed_out_pre_eps[acc] = set(pre_eps)
                    blocked_accounts_this_round.add(acc)

                # Cross-round exponential backoff on rate_limited (429)
                if code == 'rate_limited':
                    strikes = int(rate_limit_strikes.get(acc, 0)) + 1
                    rate_limit_strikes[acc] = strikes
                    if strikes <= len(RATE_LIMIT_BACKOFF_SCHEDULE):
                        bo_sec = RATE_LIMIT_BACKOFF_SCHEDULE[strikes - 1]
                        backoff_until[acc] = now + bo_sec
                        err_txt = f'触发限流（第 {strikes} 次），该账号进入 {int(bo_sec // 60)} 分钟退避保护。'
                    else:
                        disqualified_accounts.add(acc)
                        err_txt = f'连续 {strikes} 次触发限流，已将该账号移出本次队列以防风控。'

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
                if code == 'ineligible_gpu':
                    ineligible_pairs.add((acc, wanted_gpu))
                    # Preflight rejected by tier before cli.assign(); do not consume per-account assign budget
                    attempts_by_account[acc] = max(0, int(attempts_by_account.get(acc, 1)) - 1)
                if code in {'too_many_assignments', 'auth_error', 'rate_limited', 'ccu_below_floor', 'ccu_balance_unknown'}:
                    blocked_accounts_this_round.add(acc)
                if code == 'auth_error':
                    disqualified_accounts.add(acc)

        # If every candidate account has been disqualified (rate-limit cap / attempt budget / orphan / auth), stop cleanly
        active_gpus = [g for g in gpu_order if not (_is_paid_colab_accelerator(g) and not allow_paid)]
        all_pairs_ineligible = bool(active_gpus) and all(
            (acc in disqualified_accounts) or all((acc, g) in ineligible_pairs for g in active_gpus)
            for acc in candidate_accounts
        )
        if all(acc in disqualified_accounts for acc in candidate_accounts) or all_pairs_ineligible:
            summary = '；'.join(round_notes[:4]) or '所有候选账号已达安全保护上限或套餐均不支持所选显卡'
            with self._lock:
                if self._is_active_run_locked(gen, cancel_event):
                    self._finish_locked(
                        state='stopped',
                        message=f'安全保护已自动停止队列：{summary}',
                    )
                    self.broadcast('state')
            return True

        summary = '；'.join(round_notes[:4]) or '暂无可用空闲卡'
        if all_cooling_down and not any_eligible_attempt:
            summary = f'全部候选账号处于防抖/退避冷却中（{summary}），等待下一轮复查。'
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
                    base_wait = float(interval)
                    if self._jitter_ratio > 0:
                        base_wait = max(
                            float(MIN_INTERVAL_SEC),
                            base_wait * random.uniform(1.0 - self._jitter_ratio, 1.0 + self._jitter_ratio),
                        )
                    wait_sec = min(base_wait, max(1.0, expires_at - now_after)) if expires_at > 0 else base_wait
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
