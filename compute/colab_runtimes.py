"""External Colab runtime discovery, one-click adoption, countdown leases, and orphan-GPU unassign."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time

from compute import colab as compute_colab
from gateway import Attention, atomic_json

ROOT = Path(__file__).resolve().parent.parent
_FLAGS = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

ENDPOINT_RE = re.compile(r'^[a-zA-Z0-9._:-]{3,128}$')

ESTIMATED_CCU_PER_HOUR: dict[str, float] = {
    'G4': 14.0,
    'H100': 13.0,
    'A100': 13.0,
    'L4': 5.0,
    'V100': 5.5,
    'T4': 1.96,
    'TPU': 2.0,
    'CPU': 0.1,
}
HIGH_BURN_ACCELS = frozenset({'G4', 'H100', 'A100', 'L4', 'V100'})
DEFAULT_PAID_HARD_TTL_MINUTES = 240.0
RESERVATION_ACTIVE_GRACE_SEC = 600.0   # 10m recent kernel/terminal activity defers reservation expiry
RESERVATION_AUTO_EXTEND_SEC = 1800.0   # Auto-extend active reservation by 30m so work is never interrupted
CHURN_WINDOW_SEC = 1800.0        # 30-minute sliding window for anti-churn detection
CHURN_ELEVATED_COUNT = 2         # 2 assign/unassign events in 30m -> warn & prefer warm reuse
CHURN_COOLDOWN_COUNT = 3         # >=3 events in 30m -> Colab T4-jail risk, trigger cooldown
CHURN_COOLDOWN_SEC = 1500.0      # 25-minute cooldown before allowing fresh churn on same account
CHURN_RETENTION_SEC = 7200.0     # Keep 2 hours of churn history in ledger


def _is_paid_colab_accelerator(accel: str | None) -> bool:
    """Return True for paid/high-burn Colab accelerators (everything except free T4 / CPU)."""
    name = str(accel or '').strip().upper()
    if not name or name in {'T4', 'CPU', 'NONE'}:
        return False
    return True


def _is_remote_gone_response(res: dict | None) -> bool:
    """Return True when a remote unassign/keepalive response indicates the runtime no longer exists."""
    if not isinstance(res, dict):
        return False
    if res.get('gone') is True:
        return True
    status = res.get('status') if res.get('status') is not None else res.get('status_code')
    if status == 404:
        return True
    reason_text = str(res.get('reason') or res.get('error') or '').strip().lower()
    if any(
        tok in reason_text
        for tok in (
            '404',
            'not_found',
            'not found',
            'gone',
            'already_released',
            'already released',
            'no_endpoint',
            'no assignment',
            'does not exist',
        )
    ):
        return True
    if res.get('ok') is True and res.get('released') is False and not reason_text:
        return True
    return False


def _chmod_private(path: Path) -> None:
    if os.name != 'nt':
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _account_label(account_file: str) -> str:
    stem = str(account_file or '').strip()
    if stem.startswith('token.') and stem.endswith('.json'):
        return stem[len('token.'):-len('.json')]
    if stem.endswith('.json'):
        return stem[:-len('.json')]
    return stem


def _validate_endpoint(raw: str) -> str:
    clean = str(raw or '').strip()
    if not ENDPOINT_RE.fullmatch(clean):
        raise Attention('无效的 Colab 运行时 endpoint 标识。')
    return clean


def _normalize_optional_account(raw: str | None) -> str:
    val = str(raw or '').strip()
    if not val:
        return ''
    acc_file, _ = compute_colab.normalize_colab_account(val)
    return acc_file


_SCAN_ALL_SNIPPET = r"""
import hashlib, json, sys
from pathlib import Path

replica_root, wb_root, disabled_json = sys.argv[1:4]
sys.path.insert(0, wb_root)
from compute.colab_runtime import resolve_colab_helpers
from colab_cli.client import Client, Prod

settings, credentials, _, _ = resolve_colab_helpers(replica_root)
disabled = set(json.loads(disabled_json or '[]'))
cfg_dir = Path(settings.CONFIG_DIR)
accounts = []
if cfg_dir.is_dir():
    for f in sorted(cfg_dir.glob('token*.json')):
        if f.name not in disabled:
            accounts.append(f.name)

runtimes = []
errors = []
for acc in accounts:
    try:
        _, sess = credentials(acc)
        with sess:
            cli = Client(Prod(), sess)
            assignments = cli.list_assignments()
            ccu_balance = None
            try:
                usage = cli.get_consumption_user_info()
                bal = getattr(usage, 'paid_compute_units_balance', None)
                if isinstance(bal, (int, float)):
                    ccu_balance = round(float(bal), 2)
            except Exception:
                pass
            for item in assignments:
                ep = str(getattr(item, 'endpoint', '') or '').strip()
                if not ep:
                    continue
                accel_obj = getattr(item, 'accelerator', None)
                accel = getattr(accel_obj, 'name', None) or str(accel_obj or 'CPU').split('.')[-1]
                if not accel or accel == 'NONE':
                    accel = 'CPU'
                proxy = getattr(item, 'runtime_proxy_info', None)
                p_url = getattr(proxy, 'url', '') if proxy is not None else ''
                rid = hashlib.sha256(p_url.rstrip('/').encode()).hexdigest() if p_url else ''
                runtimes.append({
                    'account': acc,
                    'endpoint': ep,
                    'runtime_id': rid,
                    'accelerator': accel.upper(),
                    'ccu_balance': ccu_balance,
                })
    except Exception as exc:
        errors.append({'account': acc, 'error': type(exc).__name__})

print(json.dumps({
    'ok': True,
    'accounts_scanned': accounts,
    'runtimes': runtimes,
    'errors': errors,
}, ensure_ascii=False))
"""


_ACTION_SNIPPET = r"""
from datetime import datetime, timezone
import json, sys
replica_root, wb_root, action, account, endpoint = sys.argv[1:6]
exec_kernel_flag = str(sys.argv[6] if len(sys.argv) > 6 else '0').strip() in ('1', 'true', 'yes')
probe_workload_flag = str(sys.argv[7] if len(sys.argv) > 7 else '0').strip() in ('1', 'true', 'yes')
sys.path.insert(0, wb_root)
from compute.colab_runtime import resolve_colab_helpers
from colab_cli.client import Client, Prod

_, credentials, execute_script, _ = resolve_colab_helpers(replica_root)
_, sess = credentials(account)
with sess:
    cli = Client(Prod(), sess)
    if action == 'unassign':
        try:
            cli.unassign(endpoint)
            print(json.dumps({'ok': True, 'released': True, 'account': account, 'endpoint': endpoint}))
        except Exception as exc:
            status = getattr(exc, 'status_code', None) or getattr(exc, 'status', None)
            resp = getattr(exc, 'response', None)
            if status is None and resp is not None:
                status = getattr(resp, 'status_code', None)
            msg = str(exc or '').lower()
            is_gone = (status == 404) or ('404' in msg) or ('not found' in msg) or ('no assignment' in msg) or ('does not exist' in msg)
            if not is_gone:
                try:
                    live_eps = {str(getattr(a, 'endpoint', '') or '').strip() for a in cli.list_assignments()}
                    if endpoint not in live_eps:
                        is_gone = True
                except Exception:
                    pass
            print(json.dumps({
                'ok': bool(is_gone),
                'released': False,
                'gone': bool(is_gone),
                'status': status,
                'account': account,
                'endpoint': endpoint,
                'reason': 'already_gone' if is_gone else type(exc).__name__,
            }))
    elif action == 'keepalive':
        url = f'https://colab.research.google.com/tun/m/{endpoint}/keep-alive/?authuser=0'
        out = {'ok': False, 'account': account, 'endpoint': endpoint}
        try:
            r = sess.get(url, headers={'X-Colab-Tunnel': 'Google', 'X-Colab-Client-Agent': 'colab-cli'}, timeout=12)
            out['status'] = r.status_code
            out['ok'] = bool(r.ok)
            if r.status_code in (401, 404):
                out['gone'] = True
        except Exception as exc:
            out['reason'] = type(exc).__name__

        # Layer 2/3: Probe real Jupyter /api/kernels activity (detect browser cells) + optional 18m exec keepalive
        if not out.get('gone'):
            try:
                target_proxy = None
                for item in cli.list_assignments():
                    if str(getattr(item, 'endpoint', '') or '').strip() == endpoint:
                        target_proxy = getattr(item, 'runtime_proxy_info', None)
                        break
                p_url = str(getattr(target_proxy, 'url', '') or '').rstrip('/') if target_proxy is not None else ''
                p_tok = str(getattr(target_proxy, 'token', '') or '') if target_proxy is not None else ''
                if p_url and p_tok:
                    hdrs = {'X-Colab-Runtime-Proxy-Token': p_tok}
                    params = {'colab-runtime-proxy-token': p_tok}
                    kr = sess.get(p_url + '/api/kernels', params=params, headers=hdrs, timeout=10)
                    out['kernels_status'] = kr.status_code
                    if kr.ok:
                        out['ok'] = True
                        try:
                            klist = kr.json()
                            if isinstance(klist, list):
                                busy = False
                                max_act = None
                                for k in klist:
                                    if not isinstance(k, dict):
                                        continue
                                    if str(k.get('execution_state') or '').strip().lower() == 'busy':
                                        busy = True
                                    raw_ts = str(k.get('last_activity') or '').strip()
                                    if raw_ts:
                                        try:
                                            dt = datetime.fromisoformat(raw_ts.replace('Z', '+00:00'))
                                            if dt.tzinfo is None:
                                                dt = dt.replace(tzinfo=timezone.utc)
                                            ts_val = dt.timestamp()
                                            if max_act is None or ts_val > max_act:
                                                max_act = ts_val
                                        except Exception:
                                            pass
                                out['kernel_busy'] = busy
                                if max_act is not None:
                                    out['kernel_last_activity'] = round(max_act, 2)
                        except Exception:
                            pass
                    try:
                        tr = sess.get(p_url + '/api/terminals', params=params, headers=hdrs, timeout=6)
                        if tr.ok:
                            tlist = tr.json()
                            if isinstance(tlist, list):
                                out['terminals_count'] = len(tlist)
                                max_t_act = None
                                for t_item in tlist:
                                    if not isinstance(t_item, dict):
                                        continue
                                    raw_ts = str(t_item.get('last_activity') or '').strip()
                                    if raw_ts:
                                        try:
                                            dt = datetime.fromisoformat(raw_ts.replace('Z', '+00:00'))
                                            if dt.tzinfo is None:
                                                dt = dt.replace(tzinfo=timezone.utc)
                                            ts_val = dt.timestamp()
                                            if max_t_act is None or ts_val > max_t_act:
                                                max_t_act = ts_val
                                        except Exception:
                                            pass
                                if max_t_act is not None:
                                    out['terminal_last_activity'] = round(max_t_act, 2)
                    except Exception:
                        pass
                    if probe_workload_flag and not out.get('kernel_busy') and callable(execute_script):
                        probe_code = (
                            "import json, os, pathlib, subprocess\n"
                            "gpu_apps = []\n"
                            "try:\n"
                            "    raw = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'], text=True, timeout=6)\n"
                            "    gpu_apps = [ln.strip() for ln in raw.splitlines() if ln.strip()]\n"
                            "except Exception:\n"
                            "    pass\n"
                            "my_pid = os.getpid()\n"
                            "markers = ('comfy', 'main.py', 'llama-server', 'vllm', 'aria2c', 'setup_worker', 'worker.py', 'colab_llama_worker', 'pip ', 'huggingface-cli', 'hf_transfer', 'modelscope', 'cloudflared')\n"
                            "workers = []\n"
                            "for p in pathlib.Path('/proc').iterdir():\n"
                            "    if not p.name.isdigit() or int(p.name) == my_pid:\n"
                            "        continue\n"
                            "    try:\n"
                            "        cmd = p.joinpath('cmdline').read_bytes().replace(b'\\x00', b' ').decode('utf8', 'ignore').strip()\n"
                            "    except Exception:\n"
                            "        continue\n"
                            "    low = cmd.lower()\n"
                            "    if any(m in low for m in markers) and 'aetherhub-workload-probe' not in low:\n"
                            "        workers.append(cmd[:100])\n"
                            "print('__AH_WL__=' + json.dumps({'gpu_busy': bool(gpu_apps), 'worker_busy': bool(workers), 'gpu_apps': gpu_apps[:5], 'workers': workers[:5]}))\n"
                        )
                        try:
                            wl_out = execute_script(sess, p_url, p_tok, probe_code, timeout=12, filename='<aetherhub-workload-probe>')
                            txt = wl_out if isinstance(wl_out, str) else json.dumps(wl_out, ensure_ascii=False)
                            for ln in str(txt).splitlines():
                                if '__AH_WL__=' in ln:
                                    wl = json.loads(ln.split('__AH_WL__=', 1)[1].strip())
                                    if isinstance(wl, dict):
                                        out['gpu_busy'] = bool(wl.get('gpu_busy'))
                                        out['worker_busy'] = bool(wl.get('worker_busy'))
                                        out['workload_busy'] = bool(out['gpu_busy'] or out['worker_busy'])
                                    break
                        except Exception as wexc:
                            out['workload_probe_warn'] = type(wexc).__name__
                    if exec_kernel_flag and not out.get('kernel_busy') and callable(execute_script):
                        try:
                            execute_script(sess, p_url, p_tok, "import time; print('ka', int(time.time()))", timeout=15, filename='<aetherhub-lease-ka>')
                            out['kernel_exec_ok'] = True
                            out['ok'] = True
                        except Exception as kexc:
                            out['kernel_exec_warn'] = type(kexc).__name__
            except Exception:
                pass
        print(json.dumps(out))
    else:
        print(json.dumps({'ok': False, 'reason': 'unknown_action'}))
"""


class ColabRuntimeRegistry:
    """Manages external Colab runtime discovery, adoption, countdown leases, and automatic unassign."""

    def __init__(
        self,
        config: dict,
        root: Path | str | None = None,
        *,
        delivery=None,
        broadcast=None,
        runner_fn=None,
        clock_fn=None,
    ):
        self.config = config
        self.root = Path(root or config.get('workbench_root') or ROOT).resolve()
        self.delivery = delivery
        self.broadcast = broadcast or (lambda *a, **kw: None)
        self._runner_fn = runner_fn
        self._clock = clock_fn or time.time
        self._lock = threading.RLock()
        self._store_path = self.root / 'private' / 'colab-runtime-leases.json'
        self._churn_path = self.root / 'private' / 'colab-churn-ledger.json'
        self._leases: dict[str, dict] = {}
        self._churn_events: list[dict] = []
        self._alerts: list[dict] = []
        self._scan_cache: dict | None = None
        self._scan_ts: float = 0.0
        self._last_tick_ts: float = 0.0
        self._last_keepalive_ts: dict[str, float] = {}
        self._last_kernel_ka_ts: dict[str, float] = {}
        self._account_locks: dict[str, threading.Lock] = {}
        self._load_store()
        self._load_churn_ledger()

    def account_assign_lock(self, account: str) -> threading.Lock:
        """Return a shared per-account lock to serialize Colab assign() calls across queue, acquire, and deploy."""
        key = _normalize_optional_account(account) or str(account or '').strip() or '__default__'
        with self._lock:
            lock = self._account_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._account_locks[key] = lock
            return lock

    def _load_churn_ledger(self) -> None:
        if not self._churn_path.is_file():
            return
        try:
            data = json.loads(self._churn_path.read_text(encoding='utf8'))
            raw = data.get('events') if isinstance(data, dict) else None
            if isinstance(raw, list):
                self._churn_events = [
                    dict(e) for e in raw
                    if isinstance(e, dict) and e.get('account') and isinstance(e.get('ts'), (int, float))
                ]
        except Exception:
            self._churn_events = []

    def _save_churn_locked(self) -> None:
        now = float(self._clock())
        self._churn_events = [
            e for e in self._churn_events
            if (now - float(e.get('ts') or 0.0)) <= CHURN_RETENTION_SEC
        ][-200:]
        self._churn_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self._churn_path, {'version': 1, 'events': self._churn_events})
        _chmod_private(self._churn_path)

    def record_churn_event(self, account: str, event: str, accelerator: str = 'GPU') -> dict:
        """Record an assign/unassign lifecycle event for Colab T4-jail anti-churn tracking."""
        acc = _normalize_optional_account(account) or str(account or '').strip()
        if not acc:
            return {'account': '', 'risk': 'normal', 'cycles_30m': 0}
        now = float(self._clock())
        with self._lock:
            self._churn_events.append({
                'account': acc,
                'event': str(event or 'unassign').strip().lower(),
                'accelerator': str(accelerator or 'GPU').upper(),
                'ts': round(now, 2),
            })
            self._save_churn_locked()
            return self.account_churn_status(acc, now=now)

    def account_churn_status(self, account: str, *, now: float | None = None) -> dict:
        """Evaluate 30-minute assign/unassign churn density to guard against Colab T4 downgrade jail."""
        acc = _normalize_optional_account(account) or str(account or '').strip()
        cur = float(self._clock()) if now is None else float(now)
        with self._lock:
            recent = sorted(
                (
                    e for e in self._churn_events
                    if e.get('account') == acc and (cur - float(e.get('ts') or 0.0)) <= CHURN_WINDOW_SEC
                ),
                key=lambda e: float(e.get('ts') or 0.0),
                reverse=True,
            )
        count = len(recent)
        if count >= CHURN_COOLDOWN_COUNT:
            anchor_ts = float(recent[CHURN_COOLDOWN_COUNT - 1]['ts'])
            cooldown_rem = max(0.0, CHURN_COOLDOWN_SEC - (cur - anchor_ts))
            risk = 'cooldown' if cooldown_rem > 0 else 'elevated'
        elif count >= CHURN_ELEVATED_COUNT:
            cooldown_rem = 0.0
            risk = 'elevated'
        else:
            cooldown_rem = 0.0
            risk = 'normal'
        return {
            'account': acc,
            'account_label': _account_label(acc),
            'cycles_30m': count,
            'risk': risk,
            'cooldown_remaining_sec': round(cooldown_rem, 1),
            'warning': (
                f'账号 {_account_label(acc)} 近 30 分钟内已触发 {count} 次启停，处于防降级冷却期（剩余 {int(cooldown_rem // 60)} 分 {int(cooldown_rem % 60)} 秒），请优先复用热机或切换其他账号。'
                if risk == 'cooldown'
                else (
                    f'账号 {_account_label(acc)} 近 30 分钟内已启停 {count} 次，建议保留当前热机并使用滑动空闲租约，避免触发 Colab T4 小黑屋。'
                    if risk == 'elevated'
                    else ''
                )
            ),
        }

    def _load_store(self) -> None:
        if not self._store_path.is_file():
            return
        try:
            data = json.loads(self._store_path.read_text(encoding='utf8'))
            if isinstance(data, dict) and isinstance(data.get('leases'), dict):
                self._leases = {
                    str(ep): dict(val)
                    for ep, val in data['leases'].items()
                    if isinstance(val, dict) and ENDPOINT_RE.fullmatch(str(ep))
                }
        except Exception:
            self._leases = {}

    def _save_store_locked(self) -> None:
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(self._store_path, {'version': 1, 'leases': self._leases})
        _chmod_private(self._store_path)

    def _record_alert_locked(self, kind: str, message: str, **extra) -> dict:
        entry = {
            'ts': round(float(self._clock()), 2),
            'kind': kind,
            'message': message,
            **extra,
        }
        self._alerts.insert(0, entry)
        del self._alerts[20:]
        return entry

    def alerts_snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(a) for a in self._alerts]

    def _run_helper(self, mode: str, payload: dict) -> dict:
        if callable(self._runner_fn):
            return self._runner_fn(mode, payload)
        venv_py, replica_root = compute_colab._replica_venv_python(self.config, root=ROOT)
        if not venv_py:
            raise Attention('未检测到 Google Colab 运行环境（需要 Python 3.12+ 并安装 `google-colab-cli`，可执行 `pip install "aetherhub[colab]"`）。')
        if mode == 'scan':
            opts = compute_colab.colab_settings(self.config)
            cmd = [
                str(venv_py), '-B', '-X', 'utf8', '-c', _SCAN_ALL_SNIPPET,
                str(replica_root), str(ROOT.resolve()),
                json.dumps(opts.get('disabled_accounts') or []),
            ]
            timeout = 45
        elif mode in {'unassign', 'keepalive'}:
            exec_flag = '1' if (mode == 'keepalive' and payload.get('exec_kernel')) else '0'
            probe_flag = '1' if (mode == 'keepalive' and payload.get('probe_workload')) else '0'
            cmd = [
                str(venv_py), '-B', '-X', 'utf8', '-c', _ACTION_SNIPPET,
                str(replica_root), str(ROOT.resolve()),
                mode, str(payload.get('account') or ''), str(payload.get('endpoint') or ''),
                exec_flag, probe_flag,
            ]
            timeout = 30 if (exec_flag == '1' or probe_flag == '1') else 25
        else:
            raise ValueError(f'Unknown Colab helper mode: {mode}')
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=timeout,
            creationflags=_FLAGS,
        )
        lines = [ln.strip() for ln in (proc.stdout or '').splitlines() if ln.strip()]
        if not lines:
            err = (proc.stderr or '').strip()[:240]
            raise Attention(f'Colab 运行时查询失败：{err or "无输出"}')
        try:
            return json.loads(lines[-1])
        except ValueError as exc:
            raise Attention(f'Colab 运行时返回格式异常：{lines[-1][:180]}') from exc

    def get_lease(self, endpoint: str) -> dict | None:
        """Return a snapshot of a single lease by endpoint, or None if not leased."""
        clean_ep = str(endpoint or '').strip()
        if not clean_ep:
            return None
        now = float(self._clock())
        with self._lock:
            lease = self._leases.get(clean_ep)
            if not lease:
                return None
            return self._format_lease(lease, now)

    def _managed_endpoint_map(self) -> tuple[dict[str, str], dict[str, str]]:
        ep_to_sid: dict[str, str] = {}
        rid_to_sid: dict[str, str] = {}
        if self.delivery is None:
            return ep_to_sid, rid_to_sid
        try:
            svcs = self.delivery.services_snapshot()
        except Exception:
            return ep_to_sid, rid_to_sid
        for sid, svc in (svcs or {}).items():
            if not isinstance(svc, dict) or svc.get('status') != 'ready':
                continue
            if svc.get('machine') not in {'colab-a100', 'colab-t4'}:
                continue
            _, ep, rid, _ = compute_colab._resolve_colab_service_meta(self.config, svc)
            if ep:
                ep_to_sid[ep] = sid
            if rid:
                rid_to_sid[rid] = sid
        return ep_to_sid, rid_to_sid

    def _format_lease(self, lease: dict, now: float) -> dict:
        expires_at = float(lease.get('expires_at') or 0.0)
        hard_ttl_at = float(lease.get('hard_ttl_at') or 0.0)
        last_act = float(lease.get('last_activity_at') or lease.get('created_at') or now)
        idle_sec = int(lease.get('idle_release_sec') or 0)
        remaining_sec = max(0.0, expires_at - now) if expires_at > 0 else None
        hard_remaining = max(0.0, hard_ttl_at - now) if hard_ttl_at > 0 else None
        idle_remaining = max(0.0, idle_sec - max(0.0, now - last_act)) if idle_sec > 0 else None
        return {
            'account': lease.get('account', ''),
            'account_label': _account_label(lease.get('account', '')),
            'endpoint': lease.get('endpoint', ''),
            'accelerator': lease.get('accelerator', 'GPU'),
            'label': lease.get('label', ''),
            'owner_project': lease.get('owner_project', ''),
            'lease_policy': lease.get('lease_policy') or ('sliding_warm' if (hard_ttl_at > 0 or idle_sec > 0) else 'fixed'),
            'created_at': round(float(lease.get('created_at') or now), 2),
            'last_activity_at': round(last_act, 2),
            'expires_at': round(expires_at, 2) if expires_at > 0 else None,
            'remaining_sec': round(remaining_sec, 1) if remaining_sec is not None else None,
            'hard_ttl_at': round(hard_ttl_at, 2) if hard_ttl_at > 0 else None,
            'hard_remaining_sec': round(hard_remaining, 1) if hard_remaining is not None else None,
            'idle_release_sec': idle_sec,
            'idle_remaining_sec': round(idle_remaining, 1) if idle_remaining is not None else None,
            'auto_unassign': bool(lease.get('auto_unassign', True)),
        }

    def leases_snapshot(self) -> list[dict]:
        now = float(self._clock())
        with self._lock:
            return [self._format_lease(v, now) for v in self._leases.values()]

    def list_runtimes(self, *, force: bool = False) -> dict:
        now = float(self._clock())
        with self._lock:
            if not force and self._scan_cache is not None and (now - self._scan_ts) < 15.0:
                raw = self._scan_cache
            else:
                raw = None
        if raw is None:
            raw = self._run_helper('scan', {})
            with self._lock:
                self._scan_cache = raw
                self._scan_ts = float(self._clock())

        now = float(self._clock())
        ep_to_sid, rid_to_sid = self._managed_endpoint_map()
        enriched = []
        total_ccu_hr = 0.0
        unmanaged_count = 0
        burning_count = 0

        with self._lock:
            leases_copy = {k: dict(v) for k, v in self._leases.items()}

        for item in raw.get('runtimes') or []:
            ep = str(item.get('endpoint') or '').strip()
            acc = str(item.get('account') or '').strip()
            rid = str(item.get('runtime_id') or '').strip()
            accel = str(item.get('accelerator') or 'CPU').upper()
            sid = ep_to_sid.get(ep) or (rid_to_sid.get(rid) if rid else None)
            managed = bool(sid)
            lease_raw = leases_copy.get(ep)
            adopted = lease_raw is not None
            ccu_hr = ESTIMATED_CCU_PER_HOUR.get(accel, 2.0)
            total_ccu_hr += ccu_hr
            if not managed:
                unmanaged_count += 1
            burning_warning = bool((not managed) and (not adopted) and (accel in HIGH_BURN_ACCELS))
            if burning_warning:
                burning_count += 1
            enriched.append({
                'account': acc,
                'account_label': _account_label(acc),
                'endpoint': ep,
                'runtime_id': rid,
                'accelerator': accel,
                'estimated_ccu_per_hour': ccu_hr,
                'ccu_balance': item.get('ccu_balance'),
                'managed_by_aetherhub': managed,
                'service_id': sid,
                'adopted': adopted,
                'lease': self._format_lease(lease_raw, now) if lease_raw else None,
                'burning_warning': burning_warning,
            })

        accounts_scanned = list(raw.get('accounts_scanned') or [])
        churn_by_account = {
            acc: self.account_churn_status(acc, now=now)
            for acc in accounts_scanned
        }
        return {
            'ok': True,
            'checked_at': round(now, 2),
            'accounts_scanned': accounts_scanned,
            'account_churn': churn_by_account,
            'errors': list(raw.get('errors') or []),
            'total_runtimes': len(enriched),
            'unmanaged_count': unmanaged_count,
            'burning_count': burning_count,
            'estimated_total_ccu_per_hour': round(total_ccu_hr, 2),
            'runtimes': enriched,
        }

    def resolve_target_runtime(self, account: str = '', endpoint: str = '', *, force_scan: bool = False) -> dict:
        norm_acc = _normalize_optional_account(account)
        clean_ep = _validate_endpoint(endpoint) if str(endpoint or '').strip() else ''

        scan = self.list_runtimes(force=force_scan)
        runtimes = scan.get('runtimes') or []
        if not runtimes and not force_scan:
            scan = self.list_runtimes(force=True)
            runtimes = scan.get('runtimes') or []

        matches = []
        for rt in runtimes:
            if norm_acc and rt['account'] != norm_acc:
                continue
            if clean_ep and rt['endpoint'] != clean_ep:
                continue
            matches.append(rt)

        if len(matches) == 1:
            return matches[0]
        if len(matches) == 0:
            # If user explicitly supplied both account + endpoint and scan had transient error, fail clearly.
            hint = f'（账号 {norm_acc or "任意"} / endpoint {clean_ep or "任意"}）'
            raise Attention(f'未找到在线的 Colab 运行时{hint}。请先在浏览器开启 Colab 或确认该 Google 账号已绑定至 AetherHub。')

        # Prefer adopted runtime if exactly one of the matches is adopted and caller didn't specify endpoint
        if not clean_ep:
            adopted_matches = [rt for rt in matches if rt.get('adopted')]
            if len(adopted_matches) == 1:
                return adopted_matches[0]
        choices = ', '.join(f"{m['account_label']}:{m['accelerator']}({m['endpoint']})" for m in matches[:6])
        raise Attention(f'检测到多个在线 Colab 运行时，请指定 account 或 endpoint：{choices}')

    def adopt_runtime(
        self,
        *,
        account: str = '',
        endpoint: str = '',
        label: str = '',
        owner_project: str = '',
        reserve_minutes: float = 0,
        idle_release_sec: int | None = None,
        sliding_idle_minutes: float | None = None,
        hard_ttl_minutes: float | None = None,
        auto_unassign: bool = True,
    ) -> dict:
        rt = self.resolve_target_runtime(account, endpoint, force_scan=True)
        now = float(self._clock())
        opts = compute_colab.colab_settings(self.config)
        default_idle = int(opts.get('idle_release_sec', 3600))
        if sliding_idle_minutes is not None and float(sliding_idle_minutes) >= 0:
            eff_idle = max(0, min(int(round(float(sliding_idle_minutes) * 60.0)), 86400))
        elif idle_release_sec is None:
            eff_idle = default_idle
        else:
            eff_idle = max(0, min(int(idle_release_sec), 86400))

        reserve_min = max(0.0, min(float(reserve_minutes or 0.0), 720.0))
        ep = rt['endpoint']
        acc = rt['account']
        accel_upper = str(rt.get('accelerator') or 'GPU').upper()
        is_paid_card = _is_paid_colab_accelerator(accel_upper)

        with self._lock:
            existing = self._leases.get(ep) or {}
            created_at = float(existing.get('created_at') or now)
            expires_at = (now + reserve_min * 60.0) if reserve_min > 0 else float(existing.get('expires_at') or 0.0)
            if hard_ttl_minutes is not None:
                hard_min = max(0.0, min(float(hard_ttl_minutes), 720.0))
                hard_ttl_at = (now + hard_min * 60.0) if hard_min > 0 else 0.0
            else:
                hard_ttl_at = float(existing.get('hard_ttl_at') or 0.0)
                if hard_ttl_at <= 0.0 and is_paid_card:
                    default_hard = min(720.0, max(DEFAULT_PAID_HARD_TTL_MINUTES, reserve_min))
                    hard_ttl_at = now + default_hard * 60.0
            lease_policy = 'sliding_warm' if (sliding_idle_minutes is not None or hard_ttl_at > 0) else str(existing.get('lease_policy') or 'standard')
            lease = {
                'account': acc,
                'endpoint': ep,
                'runtime_id': rt.get('runtime_id', ''),
                'accelerator': rt.get('accelerator', 'GPU'),
                'label': str(label or existing.get('label') or f"Colab {rt.get('accelerator', 'GPU')}").strip()[:80],
                'owner_project': str(owner_project or existing.get('owner_project') or '').strip()[:80],
                'lease_policy': lease_policy,
                'created_at': created_at,
                'last_activity_at': now,
                'expires_at': expires_at,
                'hard_ttl_at': hard_ttl_at,
                'idle_release_sec': eff_idle,
                'auto_unassign': bool(auto_unassign),
            }
            self._leases[ep] = lease
            self._save_store_locked()
            formatted = self._format_lease(lease, now)
            churn = self.account_churn_status(acc, now=now)

        # Warm keep-alive immediately so Colab stays awake during the reservation
        ka = {}
        try:
            ka = self._run_helper('keepalive', {'account': acc, 'endpoint': ep})
            with self._lock:
                self._last_keepalive_ts[ep] = now
                self._last_kernel_ka_ts[ep] = now
        except Exception:
            ka = {'ok': False}

        self.broadcast('state')
        return {
            'ok': True,
            'adopted': True,
            'runtime': rt,
            'lease': formatted,
            'churn': churn,
            'keepalive': ka,
        }

    def touch_activity(
        self,
        endpoint: str,
        *,
        extend_minutes: float | None = None,
        extend_hard_minutes: float | None = None,
        owner_project: str | None = None,
    ) -> dict | None:
        clean_ep = str(endpoint or '').strip()
        if not clean_ep:
            return None
        now = float(self._clock())
        with self._lock:
            lease = self._leases.get(clean_ep)
            if not lease:
                return None
            lease['last_activity_at'] = now
            if extend_minutes is not None and float(extend_minutes) > 0:
                mins = min(float(extend_minutes), 720.0)
                lease['expires_at'] = now + mins * 60.0
            if extend_hard_minutes is not None and float(extend_hard_minutes) > 0:
                h_mins = min(float(extend_hard_minutes), 720.0)
                lease['hard_ttl_at'] = now + h_mins * 60.0
            if owner_project is not None and str(owner_project).strip():
                lease['owner_project'] = str(owner_project).strip()[:80]
            self._save_store_locked()
            return self._format_lease(lease, now)

    def _prune_dead_lease(self, ep: str, account: str = '', accel: str = 'GPU') -> bool:
        """Atomically remove a locally tracked lease whose remote runtime is already gone."""
        with self._lock:
            removed = self._leases.pop(ep, None) is not None
            self._last_keepalive_ts.pop(ep, None)
            self._last_kernel_ka_ts.pop(ep, None)
            self._scan_cache = None
            if removed:
                self._save_store_locked()
                self._record_alert_locked(
                    'colab_runtime_gone',
                    f'远端 Colab {accel} 运行时（{ep}）已消失或被回收，已自动清理本地失效租约。',
                    account=account,
                    endpoint=ep,
                    accelerator=accel,
                    reason='already_gone',
                )
        if removed:
            if self.delivery is not None:
                ep_to_sid, _ = self._managed_endpoint_map()
                sid = ep_to_sid.get(ep)
                if sid:
                    try:
                        self.delivery.dismiss_service(sid)
                    except Exception:
                        pass
            self.broadcast('state')
        return removed

    def unassign_runtime(
        self,
        *,
        account: str = '',
        endpoint: str = '',
        reason: str = 'manual',
    ) -> dict:
        norm_acc = _normalize_optional_account(account)
        clean_ep = _validate_endpoint(endpoint) if str(endpoint or '').strip() else ''

        # Allow direct unassign using cached lease metadata when endpoint is already leased
        lease_hit = None
        if clean_ep:
            with self._lock:
                lease_hit = dict(self._leases[clean_ep]) if clean_ep in self._leases else None

        accel = 'GPU'
        if lease_hit and (not norm_acc or norm_acc == lease_hit.get('account')):
            target_acc = lease_hit['account']
            target_ep = clean_ep
            accel = str(lease_hit.get('accelerator') or 'GPU')
        elif norm_acc and clean_ep:
            target_acc = norm_acc
            target_ep = clean_ep
        else:
            rt = self.resolve_target_runtime(norm_acc, clean_ep, force_scan=True)
            target_acc = rt['account']
            target_ep = rt['endpoint']
            accel = str(rt.get('accelerator') or 'GPU')

        res = self._run_helper('unassign', {'account': target_acc, 'endpoint': target_ep})
        released = bool(res.get('released'))
        already_gone = (not released) and _is_remote_gone_response(res)

        # Clean up local lease & managed service entry if released or confirmed gone remotely
        churn_info = None
        if released:
            churn_info = self.record_churn_event(target_acc, 'unassign', accel)
            with self._lock:
                self._leases.pop(target_ep, None)
                self._last_keepalive_ts.pop(target_ep, None)
                self._last_kernel_ka_ts.pop(target_ep, None)
                self._scan_cache = None
                self._save_store_locked()
                ccu_hr = ESTIMATED_CCU_PER_HOUR.get(accel.upper(), 2.0)
                self._record_alert_locked(
                    'colab_runtime_unassigned',
                    f'已自动释放 Colab {accel} 运行时（{target_ep}，原因：{reason}，节省约 {ccu_hr} CU/hr）。'
                    if reason != 'manual'
                    else f'已手动释放 Colab {accel} 运行时（{target_ep}，停止计费）。',
                    account=target_acc,
                    endpoint=target_ep,
                    accelerator=accel,
                    reason=reason,
                )
            if self.delivery is not None:
                ep_to_sid, _ = self._managed_endpoint_map()
                sid = ep_to_sid.get(target_ep)
                if sid:
                    try:
                        self.delivery.dismiss_service(sid)
                    except Exception:
                        pass
            self.broadcast('state')
        elif already_gone:
            self._prune_dead_lease(target_ep, target_acc, accel)

        return {
            'ok': bool(res.get('ok')) or already_gone,
            'released': released,
            'gone': already_gone or bool(res.get('gone')),
            'pruned': already_gone,
            'account': target_acc,
            'account_label': _account_label(target_acc),
            'endpoint': target_ep,
            'accelerator': accel,
            'reason': reason if released else ('already_gone' if already_gone else (res.get('reason') or 'unassign_failed')),
            'churn': churn_info,
        }

    def _safe_auto_unassign(self, *, account: str, endpoint: str, reason: str, action: str) -> dict:
        """Execute auto-unassign for one lease without allowing an error to starve subsequent leases."""
        try:
            res = self.unassign_runtime(account=account, endpoint=endpoint, reason=reason)
            return {'endpoint': endpoint, 'action': action, **res}
        except Exception as exc:
            return {
                'endpoint': endpoint,
                'account': account,
                'action': 'auto_unassign_error',
                'trigger': reason,
                'ok': False,
                'released': False,
                'reason': type(exc).__name__,
            }

    def _advance_last_activity(self, ep: str, candidate_ts: float, now: float) -> float:
        """Advance stored last_activity_at monotonically (clamped to now) if candidate_ts is newer."""
        clamped = min(float(now), float(candidate_ts))
        with self._lock:
            lease = self._leases.get(ep)
            if not lease:
                return clamped
            cur = float(lease.get('last_activity_at') or lease.get('created_at') or 0.0)
            if clamped > cur:
                lease['last_activity_at'] = round(clamped, 2)
                if (clamped - cur) >= 5.0:
                    self._save_store_locked()
                return clamped
            return cur

    def update_lease(
        self,
        endpoint: str,
        *,
        auto_unassign: bool | None = None,
        extend_minutes: float | None = None,
        extend_hard_minutes: float | None = None,
        sliding_idle_minutes: float | None = None,
    ) -> dict:
        """Update an existing Colab runtime lease (e.g., toggle auto_unassign lock or extend TTL)."""
        clean_ep = str(endpoint or '').strip()
        if not clean_ep or not ENDPOINT_RE.match(clean_ep):
            raise Attention('无效的 Colab 运行时 endpoint。')
        now = float(self._clock())
        with self._lock:
            lease = self._leases.get(clean_ep)
            if not lease:
                raise Attention('未找到该 Colab 运行时的托管租约，请先刷新或纳管。')
            lease['last_activity_at'] = now
            if isinstance(auto_unassign, bool):
                lease['auto_unassign'] = auto_unassign
            if extend_minutes is not None and float(extend_minutes) > 0:
                mins = min(float(extend_minutes), 720.0)
                lease['expires_at'] = max(float(lease.get('expires_at') or 0.0), now + mins * 60.0)
            if extend_hard_minutes is not None and float(extend_hard_minutes) > 0:
                h_mins = min(float(extend_hard_minutes), 720.0)
                lease['hard_ttl_at'] = max(float(lease.get('hard_ttl_at') or 0.0), now + h_mins * 60.0)
            if sliding_idle_minutes is not None and float(sliding_idle_minutes) >= 0:
                lease['idle_release_sec'] = max(0, min(int(round(float(sliding_idle_minutes) * 60.0)), 86400))
            self._save_store_locked()
            formatted = self._format_lease(lease, now)
        self.broadcast('state')
        return {'ok': True, 'lease': formatted}

    def _is_probe_workload_active(
        self,
        ep: str,
        ka: dict | None,
        *,
        recent_window_sec: float,
        now: float,
    ) -> tuple[bool, str]:
        """Return (is_active, reason) from live keepalive probe (kernel, GPU compute apps, workers, terminals)."""
        if not isinstance(ka, dict):
            return False, ''
        if ka.get('kernel_busy') is True:
            self.touch_activity(ep)
            return True, 'kernel_busy'
        if ka.get('gpu_busy') is True or ka.get('worker_busy') is True or ka.get('workload_busy') is True:
            self.touch_activity(ep)
            return True, 'gpu_or_worker_active'
        raw_k_ts = ka.get('kernel_last_activity')
        if isinstance(raw_k_ts, (int, float)) and raw_k_ts > 0:
            updated = self._advance_last_activity(ep, float(raw_k_ts), now)
            if recent_window_sec > 0 and (now - updated) < recent_window_sec:
                return True, 'kernel_recent_activity'
        raw_t_ts = ka.get('terminal_last_activity')
        if isinstance(raw_t_ts, (int, float)) and raw_t_ts > 0:
            updated_t = self._advance_last_activity(ep, float(raw_t_ts), now)
            if recent_window_sec > 0 and (now - updated_t) < recent_window_sec:
                return True, 'terminal_recent_activity'
        return False, ''

    def _sync_kernel_activity(self, ep: str, ka: dict | None, idle_sec: int, now: float) -> tuple[bool, float]:
        """Inspect keepalive's /api/kernels fields; return (is_recently_active, updated_last_act)."""
        if not isinstance(ka, dict):
            return False, 0.0
        if ka.get('kernel_busy') is True:
            self.touch_activity(ep)
            return True, now
        raw_k_ts = ka.get('kernel_last_activity')
        if isinstance(raw_k_ts, (int, float)) and raw_k_ts > 0:
            updated = self._advance_last_activity(ep, float(raw_k_ts), now)
            if idle_sec > 0 and (now - updated) < idle_sec:
                return True, updated
            return False, updated
        return False, 0.0

    def tick_leases(
        self,
        *,
        active_task_endpoints: set[str] | frozenset[str] = frozenset(),
        active_service_endpoints: set[str] | frozenset[str] = frozenset(),
        active_deploy_endpoints: set[str] | frozenset[str] = frozenset(),
        active_deploy_accounts: set[str] | frozenset[str] = frozenset(),
        service_last_used_by_endpoint: dict[str, float] | None = None,
        min_tick_interval_sec: float = 20.0,
        keepalive_interval_sec: float = 240.0,
        kernel_keepalive_interval_sec: float = 1080.0,
    ) -> list[dict]:
        """Enforce workload-aware reservation expiry, idle auto-unassign (kernel/GPU/worker aware), and keep-alive."""
        now = float(self._clock())
        with self._lock:
            if not self._leases:
                return []
            if min_tick_interval_sec > 0 and (now - self._last_tick_ts) < min_tick_interval_sec:
                return []
            self._last_tick_ts = now
            snapshot = [(ep, dict(lease)) for ep, lease in self._leases.items()]

        opts = compute_colab.colab_settings(self.config)
        keepalive_enabled = bool(opts.get('keepalive_enabled', True))
        actions: list[dict] = []
        active_set = (
            set(active_task_endpoints or ())
            | set(active_service_endpoints or ())
            | set(active_deploy_endpoints or ())
        )
        active_deploy_acc_set = {
            _normalize_optional_account(a) or str(a or '').strip()
            for a in (active_deploy_accounts or ())
            if str(a or '').strip()
        }
        svc_last_map = service_last_used_by_endpoint if isinstance(service_last_used_by_endpoint, dict) else {}

        for ep, lease in snapshot:
            acc = lease.get('account', '')
            if not acc:
                continue
            accel = str(lease.get('accelerator') or 'GPU')
            auto_unassign = bool(lease.get('auto_unassign', True))
            hard_ttl_at = float(lease.get('hard_ttl_at') or 0.0)

            # Absolute dead-man's switch: hard TTL enforces teardown only when auto_unassign is enabled.
            # Never pull the plug mid-deployment or while live GPU/worker/kernel execution is confirmed active;
            # truly idle or hung tasks (no active GPU/worker/kernel) are still safely reaped to protect CU balance.
            if auto_unassign and hard_ttl_at > 0 and now >= hard_ttl_at:
                if ep in active_deploy_endpoints or acc in active_deploy_acc_set:
                    self.touch_activity(ep, extend_hard_minutes=RESERVATION_AUTO_EXTEND_SEC / 60.0)
                    with self._lock:
                        self._record_alert_locked(
                            'colab_hard_ttl_deferred',
                            f'Colab {accel}（{ep}）已达硬上限但正在执行部署，已自动宽限 30 分钟；如需长期保留请点击锁卡。',
                            account=acc,
                            endpoint=ep,
                            accelerator=accel,
                            reason='active_deploy',
                        )
                    actions.append({'endpoint': ep, 'action': 'hard_ttl_deferred_deploy', 'active_reason': 'active_deploy'})
                    continue
                try:
                    probe_ka = self._run_helper(
                        'keepalive',
                        {'account': acc, 'endpoint': ep, 'exec_kernel': False, 'probe_workload': True},
                    )
                    if isinstance(probe_ka, dict) and probe_ka.get('gone'):
                        self._prune_dead_lease(ep, acc, accel)
                        actions.append({'endpoint': ep, 'action': 'pruned_gone', **probe_ka})
                        continue
                    live_exec = bool(
                        isinstance(probe_ka, dict)
                        and (
                            probe_ka.get('kernel_busy') is True
                            or probe_ka.get('gpu_busy') is True
                            or probe_ka.get('worker_busy') is True
                            or probe_ka.get('workload_busy') is True
                        )
                    )
                    if live_exec:
                        wl_reason = 'kernel_busy' if probe_ka.get('kernel_busy') is True else 'gpu_or_worker_active'
                        self._last_keepalive_ts[ep] = now
                        self.touch_activity(ep, extend_hard_minutes=RESERVATION_AUTO_EXTEND_SEC / 60.0)
                        with self._lock:
                            self._record_alert_locked(
                                'colab_hard_ttl_deferred',
                                f'Colab {accel}（{ep}）已达硬上限但检测到实时算力负载（{wl_reason}），已自动宽限 30 分钟避免中断；如确认不用请手动释放。',
                                account=acc,
                                endpoint=ep,
                                accelerator=accel,
                                reason=wl_reason,
                            )
                        actions.append({
                            'endpoint': ep,
                            'action': 'hard_ttl_deferred_active',
                            'active_reason': wl_reason,
                            **probe_ka,
                        })
                        continue
                except Exception:
                    pass
                actions.append(
                    self._safe_auto_unassign(
                        account=acc,
                        endpoint=ep,
                        reason='hard_ttl_expired',
                        action='auto_unassign_hard_ttl_expired',
                    )
                )
                continue

            # Sync recent /v1 model inference timestamps onto this runtime's lease
            svc_lu = svc_last_map.get(ep)
            if isinstance(svc_lu, (int, float)) and svc_lu > 0:
                self._advance_last_activity(ep, float(svc_lu), now)

            if ep in active_set or (acc in active_deploy_acc_set):
                last_ka = self._last_keepalive_ts.get(ep, 0.0)
                if (now - last_ka) >= keepalive_interval_sec:
                    last_k = self._last_kernel_ka_ts.get(ep, 0.0)
                    want_kernel = bool(keepalive_enabled and kernel_keepalive_interval_sec > 0 and (now - last_k) >= kernel_keepalive_interval_sec)
                    try:
                        ka = self._run_helper('keepalive', {'account': acc, 'endpoint': ep, 'exec_kernel': want_kernel})
                        self._last_keepalive_ts[ep] = now
                        if want_kernel:
                            self._last_kernel_ka_ts[ep] = now
                        if ka.get('gone'):
                            self._prune_dead_lease(ep, acc, accel)
                            actions.append({'endpoint': ep, 'action': 'pruned_gone', **ka})
                            continue
                        self.touch_activity(ep)
                        actions.append({'endpoint': ep, 'action': 'keepalive_active_task', **ka})
                    except Exception as exc:
                        self.touch_activity(ep)
                        actions.append({'endpoint': ep, 'action': 'keepalive_error', 'reason': type(exc).__name__})
                else:
                    # Sliding warm lease: reset idle clock while a deployment, cloud task, or service is active
                    self.touch_activity(ep)
                continue

            expires_at = float(lease.get('expires_at') or 0.0)
            with self._lock:
                live_lease = self._leases.get(ep) or lease
                last_act = float(live_lease.get('last_activity_at') or live_lease.get('created_at') or now)
            idle_sec = int(lease.get('idle_release_sec') or 0)

            if auto_unassign and expires_at > 0 and now >= expires_at:
                # Never blindly murder an active GPU at reservation expiry: probe live kernel,
                # GPU compute apps (ComfyUI / llama-server / vLLM), downloaders, and terminals first.
                try:
                    probe_ka = self._run_helper(
                        'keepalive',
                        {'account': acc, 'endpoint': ep, 'exec_kernel': False, 'probe_workload': True},
                    )
                    if isinstance(probe_ka, dict) and probe_ka.get('gone'):
                        self._prune_dead_lease(ep, acc, accel)
                        actions.append({'endpoint': ep, 'action': 'pruned_gone', **probe_ka})
                        continue
                    wl_active, wl_reason = self._is_probe_workload_active(
                        ep, probe_ka, recent_window_sec=RESERVATION_ACTIVE_GRACE_SEC, now=now,
                    )
                    if wl_active:
                        self._last_keepalive_ts[ep] = now
                        self.touch_activity(ep, extend_minutes=RESERVATION_AUTO_EXTEND_SEC / 60.0)
                        actions.append({
                            'endpoint': ep,
                            'action': 'reservation_deferred_active',
                            'active_reason': wl_reason,
                            **(probe_ka if isinstance(probe_ka, dict) else {}),
                        })
                        continue
                except Exception:
                    pass
                actions.append(
                    self._safe_auto_unassign(
                        account=acc,
                        endpoint=ep,
                        reason='reservation_expired',
                        action='auto_unassign_reservation_expired',
                    )
                )
                continue

            if auto_unassign and idle_sec > 0 and (now - last_act) >= idle_sec:
                # Before tearing down for idle timeout, probe real Jupyter /api/kernels, GPU compute apps,
                # background servers/downloaders, and active terminals so live workflows are never killed.
                try:
                    probe_ka = self._run_helper(
                        'keepalive',
                        {'account': acc, 'endpoint': ep, 'exec_kernel': False, 'probe_workload': True},
                    )
                    if isinstance(probe_ka, dict) and probe_ka.get('gone'):
                        self._prune_dead_lease(ep, acc, accel)
                        actions.append({'endpoint': ep, 'action': 'pruned_gone', **probe_ka})
                        continue
                    wl_active, wl_reason = self._is_probe_workload_active(
                        ep, probe_ka, recent_window_sec=float(idle_sec), now=now,
                    )
                    if wl_active:
                        self._last_keepalive_ts[ep] = now
                        act_name = (
                            'idle_deferred_kernel_active'
                            if wl_reason in {'kernel_busy', 'kernel_recent_activity'}
                            else 'idle_deferred_workload_active'
                        )
                        actions.append({
                            'endpoint': ep,
                            'action': act_name,
                            'active_reason': wl_reason,
                            **(probe_ka if isinstance(probe_ka, dict) else {}),
                        })
                        continue
                except Exception:
                    pass
                actions.append(
                    self._safe_auto_unassign(
                        account=acc,
                        endpoint=ep,
                        reason='idle_timeout',
                        action='auto_unassign_idle_timeout',
                    )
                )
                continue

            # Keep reserved/adopted runtime warm (Layer 1 TFE + Layer 2/3 18m Kernel exec heartbeat)
            last_ka = self._last_keepalive_ts.get(ep, 0.0)
            if (now - last_ka) >= keepalive_interval_sec:
                last_k = self._last_kernel_ka_ts.get(ep, 0.0)
                want_kernel = bool(keepalive_enabled and kernel_keepalive_interval_sec > 0 and (now - last_k) >= kernel_keepalive_interval_sec)
                try:
                    ka = self._run_helper('keepalive', {'account': acc, 'endpoint': ep, 'exec_kernel': want_kernel})
                    self._last_keepalive_ts[ep] = now
                    if want_kernel:
                        self._last_kernel_ka_ts[ep] = now
                    if ka.get('gone'):
                        self._prune_dead_lease(ep, acc, accel)
                        actions.append({'endpoint': ep, 'action': 'pruned_gone', **ka})
                    else:
                        self._sync_kernel_activity(ep, ka, idle_sec, now)
                        actions.append({'endpoint': ep, 'action': 'keepalive_reserved', **ka})
                except Exception as exc:
                    actions.append({'endpoint': ep, 'action': 'keepalive_error', 'reason': type(exc).__name__})
        return actions
