"""Capability-driven adaptive GPU tier scheduler for AetherHub v0.4 (M3).

Implements free-first hardware selection across warm Colab runtimes, local GPUs,
self-hosted SSH GPU hosts, free cloud pools (ModelScope AMD 192G / NVIDIA 24G,
Radeon Cloud 48G, Kaggle dual-T4 30G, Colab T4 15G), and explicitly authorized
Colab Pro+ paid tiers with CCU-floor and anti-churn cooldown protection.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any

from compute import colab as compute_colab

ROOT = Path(__file__).resolve().parent.parent

# Canonical paid Colab Pro+ accelerator specifications.
PAID_COLAB_SPECS: dict[str, dict[str, Any]] = {
    'G4': {'accelerator': 'G4', 'base_accel': 'G4', 'vram_gb': 96, 'ram_gb': 167, 'ccu_per_hour': 14.0},
    'G4-96G': {'accelerator': 'G4-96G', 'base_accel': 'G4', 'vram_gb': 96, 'ram_gb': 167, 'ccu_per_hour': 14.0},
    'H100': {'accelerator': 'H100', 'base_accel': 'H100', 'vram_gb': 80, 'ram_gb': 167, 'ccu_per_hour': 13.0},
    'H100-80G': {'accelerator': 'H100-80G', 'base_accel': 'H100', 'vram_gb': 80, 'ram_gb': 167, 'ccu_per_hour': 13.0},
    'A100-80G': {'accelerator': 'A100-80G', 'base_accel': 'A100', 'vram_gb': 80, 'ram_gb': 167, 'ccu_per_hour': 13.0},
    'A100': {'accelerator': 'A100', 'base_accel': 'A100', 'vram_gb': 40, 'ram_gb': 83, 'ccu_per_hour': 13.0},
    'A100-40G': {'accelerator': 'A100-40G', 'base_accel': 'A100', 'vram_gb': 40, 'ram_gb': 83, 'ccu_per_hour': 13.0},
    'L4': {'accelerator': 'L4', 'base_accel': 'L4', 'vram_gb': 24, 'ram_gb': 53, 'ccu_per_hour': 5.0},
    'L4-24G': {'accelerator': 'L4-24G', 'base_accel': 'L4', 'vram_gb': 24, 'ram_gb': 53, 'ccu_per_hour': 5.0},
    'V100': {'accelerator': 'V100', 'base_accel': 'V100', 'vram_gb': 16, 'ram_gb': 52, 'ccu_per_hour': 5.5},
    'V100-16G': {'accelerator': 'V100-16G', 'base_accel': 'V100', 'vram_gb': 16, 'ram_gb': 52, 'ccu_per_hour': 5.5},
}

PAID_COLAB_ACCELERATORS = frozenset(PAID_COLAB_SPECS.keys())
PAID_COLAB_BASE_ACCELS = frozenset({'G4', 'H100', 'A100', 'L4', 'V100'})

# Known Colab accelerator default hardware specs (paid + free T4 + CPU).
COLAB_ACCEL_SPECS: dict[str, dict[str, Any]] = {
    **PAID_COLAB_SPECS,
    'T4': {'accelerator': 'T4', 'base_accel': 'T4', 'vram_gb': 15, 'ram_gb': 12, 'ccu_per_hour': 0.0},
    'T4-15G': {'accelerator': 'T4-15G', 'base_accel': 'T4', 'vram_gb': 15, 'ram_gb': 12, 'ccu_per_hour': 0.0},
    'CPU': {'accelerator': 'CPU', 'base_accel': 'CPU', 'vram_gb': 0, 'ram_gb': 12, 'ccu_per_hour': 0.0},
}

# Free cloud pool provider specs.
FREE_CLOUD_SPECS: dict[str, dict[str, Any]] = {
    'modelscope-amd': {
        'provider': 'modelscope-amd',
        'target': 'modelscope-amd',
        'accelerator': 'MI300X',
        'base_accel': 'MI300X',
        'vram_gb': 192,
        'ram_gb': 200,
        'base_bonus': 95.0,
        'aliases': frozenset({'modelscope-amd', 'modelscope-192g', 'mi300x', 'mi300x-192g'}),
    },
    'radeon': {
        'provider': 'radeon',
        'target': 'radeon',
        'accelerator': 'RADEON-48G',
        'base_accel': 'RADEON',
        'vram_gb': 48,
        'ram_gb': 55,
        'base_bonus': 80.0,
        'aliases': frozenset({'radeon', 'radeon-48g', 'amd-48g', 'rcc'}),
    },
    'kaggle': {
        'provider': 'kaggle',
        'target': 'kaggle',
        'accelerator': 'T4x2',
        'base_accel': 'T4',
        'vram_gb': 30,
        'ram_gb': 29,
        'base_bonus': 65.0,
        'aliases': frozenset({'kaggle', 'kaggle-30g', 't4x2', '2xt4'}),
    },
    'modelscope-nvidia': {
        'provider': 'modelscope-nvidia',
        'target': 'modelscope-nvidia',
        'accelerator': 'NVIDIA-24G',
        'base_accel': 'NVIDIA-24G',
        'vram_gb': 24,
        'ram_gb': 32,
        'base_bonus': 60.0,
        'aliases': frozenset({'modelscope-nvidia', 'modelscope-24g', 'a10', 'a10-24g'}),
    },
    'colab-t4': {
        'provider': 'colab-t4',
        'target': 'colab-t4',
        'accelerator': 'T4',
        'base_accel': 'T4',
        'vram_gb': 15,
        'ram_gb': 12,
        'base_bonus': 45.0,
        'aliases': frozenset({'colab-t4', 't4', 't4-15g'}),
    },
}

_WORD_TOKEN_RE = re.compile(r'[A-Z0-9]+(?:-[A-Z0-9]+)?')


def precision_tier_for_vram(vram_gb: float) -> str:
    """Map effective GPU VRAM (GB) to the unified AETHERHUB_PRECISION_TIER label."""
    try:
        val = float(vram_gb)
    except (TypeError, ValueError):
        val = 0.0
    if not math.isfinite(val) or val < 0:
        val = 0.0
    if val >= 75:
        return 'bf16_full'
    if val >= 36:
        return 'bf16_offload'
    if val >= 20:
        return 'fp8_layerwise'
    return 'low_vram'


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        num = float(val)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    num = _safe_float(val, float(default))
    return int(round(num))


def _account_label(account_id: str) -> str:
    stem = str(account_id or '').strip()
    if stem.startswith('token.') and stem.endswith('.json'):
        return stem[len('token.'):-len('.json')]
    if stem.endswith('.json'):
        return stem[:-len('.json')]
    return stem


def _normalize_account_id(raw: str | None) -> str:
    text = str(raw or '').strip()
    if not text:
        return ''
    try:
        acc_file, _ = compute_colab.normalize_colab_account(text)
        return acc_file
    except Exception:
        return text


def _normalize_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(',')]
    elif isinstance(raw, (list, tuple, set)):
        items = [str(part or '').strip() for part in raw]
    else:
        items = [str(raw).strip()]
    out: list[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out


def is_paid_colab_accelerator(accel: str | None) -> bool:
    """Return True iff the accelerator name refers to a paid Colab Pro/Pro+ GPU tier."""
    name = str(accel or '').strip().upper()
    if not name or name in {'T4', 'T4-15G', 'CPU', 'NONE'}:
        return False
    if name in PAID_COLAB_ACCELERATORS:
        return True
    base = name.split('-', 1)[0]
    return base in PAID_COLAB_BASE_ACCELS


def _colab_accel_spec(accel: str | None, *, vram_override: Any = None, ram_override: Any = None) -> dict[str, Any]:
    raw = str(accel or 'CPU').strip().upper() or 'CPU'
    spec = COLAB_ACCEL_SPECS.get(raw)
    if spec is None:
        base = raw.split('-', 1)[0]
        spec = COLAB_ACCEL_SPECS.get(base)
    if spec is None:
        spec = {'accelerator': raw, 'base_accel': raw.split('-', 1)[0], 'vram_gb': 0, 'ram_gb': 12, 'ccu_per_hour': 0.0}
    out = dict(spec)
    if raw in PAID_COLAB_SPECS:
        out['accelerator'] = raw
    ov_vram = _safe_float(vram_override, -1.0)
    if ov_vram > 0:
        out['vram_gb'] = int(round(ov_vram))
    ov_ram = _safe_float(ram_override, -1.0)
    if ov_ram > 0:
        out['ram_gb'] = int(round(ov_ram))
    return out


def _candidate_exclude_tokens(
    *,
    accelerator: str,
    base_accel: str = '',
    provider: str = '',
    target: str = '',
) -> set[str]:
    tokens: set[str] = set()
    for val in (accelerator, base_accel, provider, target):
        upper = str(val or '').strip().upper()
        if not upper:
            continue
        tokens.add(upper)
        for m in _WORD_TOKEN_RE.findall(upper):
            tokens.add(m)
            if '-' in m:
                tokens.add(m.split('-', 1)[0])
    # Alias A100 (40GB default) with A100-40G, G4 with G4-96G, L4 with L4-24G, H100 with H100-80G
    acc_up = str(accelerator or '').strip().upper()
    if acc_up == 'A100':
        tokens.add('A100-40G')
    elif acc_up == 'G4':
        tokens.add('G4-96G')
    elif acc_up == 'H100':
        tokens.add('H100-80G')
    elif acc_up == 'L4':
        tokens.add('L4-24G')
    elif acc_up == 'V100':
        tokens.add('V100-16G')
    elif acc_up in {'T4X2', '2XT4'}:
        tokens.update({'T4', 'T4X2', '2XT4'})
    return tokens


def _is_excluded(
    excluded_norm: set[str],
    *,
    accelerator: str,
    base_accel: str = '',
    provider: str = '',
    target: str = '',
) -> bool:
    if not excluded_norm:
        return False
    tokens = _candidate_exclude_tokens(
        accelerator=accelerator,
        base_accel=base_accel,
        provider=provider,
        target=target,
    )
    return bool(tokens & excluded_norm)


def _canonicalize_ladder_entry(entry: str) -> dict[str, Any]:
    raw = str(entry or '').strip()
    low = raw.lower()
    up = raw.upper()
    if low == 'warm':
        return {'raw': raw, 'kind': 'warm', 'key': 'warm'}
    if low in {'local', 'local-gpu'}:
        return {'raw': raw, 'kind': 'local', 'key': 'local-gpu'}
    if low == 'ssh' or low.startswith(('ssh-', 'ssh:')):
        norm_ssh = low.replace(':', '-', 1) if low.startswith('ssh:') else low
        return {'raw': raw, 'kind': 'ssh', 'key': norm_ssh}
    if up.startswith('COLAB:'):
        sub = up.split(':', 1)[1].strip()
        if sub in PAID_COLAB_SPECS:
            return {'raw': raw, 'kind': 'paid_colab', 'key': sub, 'spec': PAID_COLAB_SPECS[sub]}
        if sub in {'T4', 'T4-15G'}:
            return {'raw': raw, 'kind': 'free_cloud', 'key': 'colab-t4'}
        return {'raw': raw, 'kind': 'paid_colab_any', 'key': 'colab-a100'}
    if up in PAID_COLAB_SPECS or up in {'COLAB-A100', 'COLAB-PRO', 'COLAB-PAID'}:
        if up in PAID_COLAB_SPECS:
            return {'raw': raw, 'kind': 'paid_colab', 'key': up, 'spec': PAID_COLAB_SPECS[up]}
        return {'raw': raw, 'kind': 'paid_colab_any', 'key': 'colab-a100'}
    for pid, spec in FREE_CLOUD_SPECS.items():
        if low == pid or low in spec['aliases']:
            return {'raw': raw, 'kind': 'free_cloud', 'key': pid}
    return {'raw': raw, 'kind': 'unknown', 'key': low}


def _extract_platforms_and_ssh(
    config: dict,
    compute_status: Any,
    *,
    ssh_machines: list[dict] | None = None,
    root: Path | str | None = None,
) -> tuple[dict[str, dict], list[dict]]:
    """Normalize compute_status (dict, ComputeStatus object, or None) into (platforms, ssh_machines)."""
    platforms: dict[str, dict] = {}
    machines: list[dict] = []

    if compute_status is not None:
        if hasattr(compute_status, 'platforms') and isinstance(compute_status.platforms, dict):
            platforms = {str(k): dict(v) for k, v in compute_status.platforms.items() if isinstance(v, dict)}
        elif isinstance(compute_status, dict):
            raw_plats = compute_status.get('platforms')
            if isinstance(raw_plats, dict):
                platforms = {str(k): dict(v) for k, v in raw_plats.items() if isinstance(v, dict)}
            else:
                known_keys = {
                    'local-gpu', 'modelscope-amd', 'modelscope-nvidia',
                    'radeon', 'kaggle', 'colab-t4', 'colab-a100',
                }
                for k, v in compute_status.items():
                    if k in known_keys and isinstance(v, dict):
                        platforms[k] = dict(v)
            if isinstance(compute_status.get('local'), dict) and 'local-gpu' not in platforms:
                platforms['local-gpu'] = dict(compute_status['local'])
            if isinstance(compute_status.get('ssh_machines'), list):
                machines.extend(dict(m) for m in compute_status['ssh_machines'] if isinstance(m, dict))
    else:
        # Standalone non-network fallback when caller didn't pass compute_status.
        try:
            from compute import local as compute_local
            platforms['local-gpu'] = compute_local.inspect_local(config or {})
        except Exception:
            pass
        try:
            from compute import radeon_rcc
            if radeon_rcc.has_rcc_credential(config or {}):
                platforms['radeon'] = {'login': 'ready', 'runtime': 'stopped'}
        except Exception:
            pass
        try:
            from compute import modelscope as compute_ms
            if compute_ms.has_modelscope_access_token(config or {}):
                platforms['modelscope-amd'] = {'login': 'ready', 'runtime': 'stopped'}
                platforms['modelscope-nvidia'] = {'login': 'ready', 'runtime': 'stopped'}
        except Exception:
            pass
        try:
            from compute import kaggle as compute_kaggle
            kst = compute_kaggle.kaggle_auth_status(config or {})
            if kst.get('configured') and not kst.get('expired'):
                platforms['kaggle'] = {'login': 'ready', 'runtime': 'stopped'}
        except Exception:
            pass

    if isinstance(ssh_machines, list):
        machines = [dict(m) for m in ssh_machines if isinstance(m, dict)]
    elif not machines:
        cfg_ssh = (config or {}).get('ssh_machines')
        if isinstance(cfg_ssh, list):
            machines = [dict(m) for m in cfg_ssh if isinstance(m, dict)]
        elif compute_status is None:
            data_root = Path(root or (config or {}).get('workbench_root') or ROOT)
            dep_path = data_root / 'private' / 'deployments.json'
            if dep_path.is_file():
                try:
                    dep_data = json.loads(dep_path.read_text(encoding='utf8'))
                    raw_m = dep_data.get('machines')
                    if isinstance(raw_m, dict):
                        machines = [dict(v) for v in raw_m.values() if isinstance(v, dict)]
                    elif isinstance(raw_m, list):
                        machines = [dict(v) for v in raw_m if isinstance(v, dict)]
                except Exception:
                    pass
    return platforms, machines


def _read_registry_churn_accounts(registry: Any) -> list[str]:
    """Read known accounts from registry leases/churn ledger without blocking or network I/O."""
    if registry is None:
        return []
    found: list[str] = []
    seen: set[str] = set()

    def _add(acc: Any) -> None:
        s = _normalize_account_id(str(acc or '').strip())
        if s and s not in seen:
            seen.add(s)
            found.append(s)

    try:
        for lease in registry.leases_snapshot() or []:
            if isinstance(lease, dict):
                _add(lease.get('account'))
    except Exception:
        pass
    lock = getattr(registry, '_lock', None)
    try:
        if lock is not None:
            with lock:
                events = list(getattr(registry, '_churn_events', ()) or ())
                scan_cache = getattr(registry, '_scan_cache', None)
        else:
            events = list(getattr(registry, '_churn_events', ()) or ())
            scan_cache = getattr(registry, '_scan_cache', None)
        for ev in events:
            if isinstance(ev, dict):
                _add(ev.get('account'))
        if isinstance(scan_cache, dict):
            for acc in scan_cache.get('accounts_scanned') or []:
                _add(acc)
            for rt in scan_cache.get('runtimes') or []:
                if isinstance(rt, dict):
                    _add(rt.get('account'))
    except Exception:
        pass
    return found


def _collect_colab_accounts_and_churn(
    config: dict,
    platforms: dict[str, dict],
    warm_scan: dict | None,
    registry: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Merge Colab account snapshots (balance, eligible GPUs, login, enabled) and churn summaries."""
    opts = compute_colab.colab_settings(config or {})
    disabled_set = set(opts.get('disabled_accounts') or [])
    accounts: dict[str, dict[str, Any]] = {}

    def _ensure(acc_raw: str) -> dict[str, Any]:
        acc_id = _normalize_account_id(acc_raw) or str(acc_raw).strip()
        if acc_id not in accounts:
            accounts[acc_id] = {
                'id': acc_id,
                'label': _account_label(acc_id),
                'login': 'ready',
                'running': False,
                'accelerators': [],
                'balance': None,
                'tier': 'unknown',
                'plan': 'unknown',
                'enabled': acc_id not in disabled_set,
                'eligible_gpus': None,
                'ineligible_gpus': None,
            }
        return accounts[acc_id]

    for plat_key in ('colab-a100', 'colab-t4'):
        snap = platforms.get(plat_key)
        if not isinstance(snap, dict):
            continue
        raw_accs = snap.get('accounts')
        if isinstance(raw_accs, list) and raw_accs:
            for item in raw_accs:
                if not isinstance(item, dict):
                    continue
                acc_raw = str(item.get('id') or item.get('account') or item.get('label') or '').strip()
                if not acc_raw:
                    continue
                rec = _ensure(acc_raw)
                if item.get('label'):
                    rec['label'] = str(item['label']).strip()
                if item.get('login'):
                    rec['login'] = str(item['login']).strip()
                if 'running' in item:
                    rec['running'] = bool(item['running'])
                if isinstance(item.get('accelerators'), list):
                    rec['accelerators'] = [str(a).upper() for a in item['accelerators'] if str(a or '').strip()]
                if item.get('balance') is not None:
                    rec['balance'] = _safe_float(item['balance'], 0.0)
                if item.get('tier'):
                    rec['tier'] = str(item['tier']).strip()
                if item.get('plan'):
                    rec['plan'] = str(item['plan']).strip()
                if 'enabled' in item:
                    rec['enabled'] = bool(item['enabled']) and (rec['id'] not in disabled_set)
                if isinstance(item.get('eligible_gpus'), list):
                    rec['eligible_gpus'] = [str(g).strip().upper() for g in item['eligible_gpus'] if str(g or '').strip()]
                if isinstance(item.get('ineligible_gpus'), list):
                    rec['ineligible_gpus'] = [str(g).strip().upper() for g in item['ineligible_gpus'] if str(g or '').strip()]
        elif snap.get('login') == 'ready' and plat_key == 'colab-a100':
            # Minimal snapshot without per-account list: synthesize default account if quota reported.
            quota = snap.get('quota') if isinstance(snap.get('quota'), dict) else None
            bal = _safe_float(quota.get('remaining'), -1.0) if quota and quota.get('remaining') is not None else None
            if bal is not None and bal < 0:
                bal = None
            default_acc = str((config or {}).get('colab_a100_account') or (config or {}).get('colab_account') or 'token.account1.json')
            rec = _ensure(default_acc)
            rec['login'] = 'ready'
            if bal is not None and rec['balance'] is None:
                rec['balance'] = bal
                rec['tier'] = 'paid' if bal >= 0.5 else 'free'
            if isinstance(snap.get('eligible_gpus'), list) and rec['eligible_gpus'] is None:
                rec['eligible_gpus'] = [str(g).strip().upper() for g in snap['eligible_gpus'] if str(g or '').strip()]

    if isinstance(warm_scan, dict):
        for acc_raw in warm_scan.get('accounts_scanned') or []:
            if str(acc_raw or '').strip():
                _ensure(str(acc_raw))
        for rt in warm_scan.get('runtimes') or []:
            if not isinstance(rt, dict):
                continue
            acc_raw = str(rt.get('account') or '').strip()
            if not acc_raw:
                continue
            rec = _ensure(acc_raw)
            rec['running'] = True
            if rt.get('ccu_balance') is not None and rec['balance'] is None:
                rec['balance'] = _safe_float(rt['ccu_balance'], 0.0)

    # Build churn summary across all known accounts (platforms + warm scan + registry ledger).
    churn_summary: dict[str, dict[str, Any]] = {}
    all_churn_ids = list(accounts.keys())
    for extra in _read_registry_churn_accounts(registry):
        if extra not in all_churn_ids:
            all_churn_ids.append(extra)
    scan_churn = (warm_scan.get('account_churn') or {}) if isinstance(warm_scan, dict) else {}
    for k in scan_churn:
        norm_k = _normalize_account_id(k) or str(k)
        if norm_k not in all_churn_ids:
            all_churn_ids.append(norm_k)

    for acc_id in all_churn_ids:
        raw_churn = None
        if registry is not None and hasattr(registry, 'account_churn_status'):
            try:
                raw_churn = registry.account_churn_status(acc_id)
            except Exception:
                raw_churn = None
        if raw_churn is None and isinstance(scan_churn, dict):
            raw_churn = scan_churn.get(acc_id) or scan_churn.get(_account_label(acc_id))
        if isinstance(raw_churn, dict):
            risk = str(raw_churn.get('risk') or raw_churn.get('churn_risk') or 'normal').strip().lower()
            rem = int(round(max(0.0, _safe_float(raw_churn.get('cooldown_remaining_sec'), 0.0))))
            cycles = int(raw_churn.get('cycles_30m') if raw_churn.get('cycles_30m') is not None else (raw_churn.get('recent_cycles') or 0))
            warning = str(raw_churn.get('warning') or '')
        else:
            risk, rem, cycles, warning = 'normal', 0, 0, ''
        churn_summary[acc_id] = {
            'account': acc_id,
            'account_label': _account_label(acc_id),
            'churn_risk': risk,
            'cooldown_remaining_sec': rem,
            'recent_cycles': cycles,
            'warning': warning,
        }

    return accounts, churn_summary


def rank_compute_candidates(
    config: dict,
    *,
    registry=None,
    compute_status=None,
    min_vram_gb: int | float = 16,
    min_ram_gb: int | float = 0,
    prefer_warm: bool = True,
    allow_paid: bool = False,
    exclude_accelerators: list[str] | tuple[str, ...] | None = None,
    ladder: list[str] | tuple[str, ...] | None = None,
    account: str = '',
    ignore_churn_guard: bool = False,
    owner_project: str = '',
    warm_runtimes: dict | None = None,
    ssh_machines: list[dict] | None = None,
    root: Path | str | None = None,
) -> dict:
    """Rank available compute candidates under free-first, VRAM/RAM, churn-guard, and ladder constraints."""
    cfg = config if isinstance(config, dict) else {}
    req_vram = max(0.0, _safe_float(min_vram_gb, 16.0))
    req_ram = max(0.0, _safe_float(min_ram_gb, 0.0))
    excluded_list = _normalize_str_list(exclude_accelerators)
    excluded_norm = {item.upper() for item in excluded_list}
    ladder_list = _normalize_str_list(ladder)
    ladder_entries = [_canonicalize_ladder_entry(item) for item in ladder_list]
    has_ladder = bool(ladder_entries)
    req_account_id = _normalize_account_id(account)
    req_account_label = _account_label(req_account_id) if req_account_id else ''
    req_project = str(owner_project or '').strip()

    opts = compute_colab.colab_settings(cfg)
    min_ccu_floor = float(opts.get('min_ccu_floor', 2.0))
    gpu_order = [str(g).strip().upper() for g in (opts.get('gpu_order') or ['G4', 'A100', 'H100', 'L4'])]

    platforms, machines = _extract_platforms_and_ssh(
        cfg,
        compute_status,
        ssh_machines=ssh_machines,
        root=root,
    )

    # Fetch warm runtimes snapshot (use caller's freshly scanned snapshot when supplied).
    warm_scan = warm_runtimes
    if warm_scan is None and registry is not None and hasattr(registry, 'list_runtimes'):
        try:
            warm_scan = registry.list_runtimes(force=False)
        except Exception:
            warm_scan = {'runtimes': [], 'accounts_scanned': [], 'account_churn': {}}

    colab_accounts, churn_summary = _collect_colab_accounts_and_churn(cfg, platforms, warm_scan, registry)

    candidates: list[dict[str, Any]] = []
    blocked_reasons: list[dict[str, Any]] = []

    def _add_blocked(
        code: str,
        *,
        target: str = '',
        provider: str = '',
        accelerator: str = '',
        account_id: str = '',
        detail: str = '',
        extra: dict[str, Any] | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            'code': code,
            'target': target,
            'provider': provider,
            'accelerator': accelerator,
            'account': account_id,
            'account_label': _account_label(account_id) if account_id else '',
            'detail': detail,
        }
        if extra:
            entry.update(extra)
        blocked_reasons.append(entry)

    def _matches_account_pin(acc_id: str) -> bool:
        if not req_account_id:
            return True
        norm = _normalize_account_id(acc_id)
        return norm == req_account_id or _account_label(norm) == req_account_label

    def _ladder_rank_for(kind: str, key: str, *, base_accel: str = '', accel: str = '') -> int | None:
        """Return 0-based index in custom ladder if matched, else None."""
        if not has_ladder:
            return None
        key_low = key.lower()
        acc_up = accel.upper()
        base_up = base_accel.upper()
        for idx, item in enumerate(ladder_entries):
            ik = item['kind']
            ikey = item['key']
            if kind == 'warm':
                if ik == 'warm':
                    return idx
                if prefer_warm:
                    if ik == 'paid_colab' and (ikey == acc_up or item['spec']['base_accel'] == base_up):
                        return idx
                    if ik == 'paid_colab_any' and is_paid_colab_accelerator(acc_up):
                        return idx
                    if ik == 'free_cloud' and ikey == 'colab-t4' and base_up == 'T4':
                        return idx
            elif kind == 'local' and ik == 'local':
                return idx
            elif kind == 'ssh' and ik == 'ssh' and (ikey == 'ssh' or ikey == key_low):
                return idx
            elif kind == 'free_cloud' and ik == 'free_cloud' and ikey == key_low:
                return idx
            elif kind == 'paid_colab':
                if ik == 'paid_colab' and ikey == acc_up:
                    return idx
                if ik == 'paid_colab_any':
                    return idx
        return None

    # 1) Warm online Colab runtimes (Tier 0: 0s cold start, 0 churn).
    raw_warm_list = list((warm_scan or {}).get('runtimes') or []) if isinstance(warm_scan, dict) else []
    for rt in raw_warm_list:
        if not isinstance(rt, dict):
            continue
        ep = str(rt.get('endpoint') or '').strip()
        acc_id = _normalize_account_id(str(rt.get('account') or '').strip())
        if not ep or not acc_id:
            continue
        if not _matches_account_pin(acc_id):
            continue
        lease = rt.get('lease') if isinstance(rt.get('lease'), dict) else None
        spec = _colab_accel_spec(
            rt.get('accelerator'),
            vram_override=rt.get('vram_gb') or (lease or {}).get('vram_gb'),
            ram_override=rt.get('ram_gb') or (lease or {}).get('ram_gb'),
        )
        accel = spec['accelerator']
        base_accel = spec['base_accel']
        vram_gb = int(spec['vram_gb'])
        ram_gb = int(spec['ram_gb'])
        is_paid = is_paid_colab_accelerator(accel)
        provider = 'colab-a100' if is_paid else 'colab-t4'

        ladder_idx = _ladder_rank_for('warm', 'warm', base_accel=base_accel, accel=accel)
        if has_ladder and ladder_idx is None:
            continue
        if not prefer_warm and not (has_ladder and any(e['kind'] == 'warm' for e in ladder_entries)):
            continue

        # Mutually exclusive owner_project isolation: never hijack another project's leased runtime.
        existing_owner = str((lease or {}).get('owner_project') or '').strip()
        if existing_owner and existing_owner != req_project:
            _add_blocked(
                'owner_project_conflict',
                target='colab',
                provider=provider,
                accelerator=accel,
                account_id=acc_id,
                detail=f'在线热机 {ep}（{accel}）已被项目 {existing_owner!r} 独占，已隔离保护。',
                extra={'endpoint': ep, 'owner_project': existing_owner},
            )
            continue

        if _is_excluded(excluded_norm, accelerator=accel, base_accel=base_accel, provider=provider, target='colab'):
            _add_blocked(
                'excluded_accelerator',
                target='colab',
                provider=provider,
                accelerator=accel,
                account_id=acc_id,
                detail=f'在线热机 {ep}（{accel}）命中 exclude_accelerators 过滤规则。',
                extra={'endpoint': ep},
            )
            continue

        if vram_gb < req_vram:
            _add_blocked(
                'vram_insufficient',
                target='colab',
                provider=provider,
                accelerator=accel,
                account_id=acc_id,
                detail=f'在线热机 {ep}（{accel}，{vram_gb}GB）低于 min_vram_gb={int(req_vram)}GB。',
                extra={'endpoint': ep, 'vram_gb': vram_gb},
            )
            continue

        if req_ram > 0 and ram_gb < req_ram:
            _add_blocked(
                'ram_insufficient',
                target='colab',
                provider=provider,
                accelerator=accel,
                account_id=acc_id,
                detail=f'在线热机 {ep}（{accel}，RAM {ram_gb}GB）低于 min_ram_gb={int(req_ram)}GB。',
                extra={'endpoint': ep, 'ram_gb': ram_gb},
            )
            continue

        if is_paid and not allow_paid:
            _add_blocked(
                'paid_blocked',
                target='colab',
                provider=provider,
                accelerator=accel,
                account_id=acc_id,
                detail=f'发现已在线的付费热机 {ep}（{accel}，{_account_label(acc_id)}），但默认 allow_paid=False 已拦截。',
                extra={'endpoint': ep, 'vram_gb': vram_gb, 'is_warm': True},
            )
            continue

        # Check CCU balance safety floor for paid warm runtimes when balance is known.
        acc_info = colab_accounts.get(acc_id) or {}
        bal = rt.get('ccu_balance') if rt.get('ccu_balance') is not None else acc_info.get('balance')
        bal_num = _safe_float(bal, -1.0) if bal is not None else None
        if bal_num is not None and bal_num < 0:
            bal_num = None
        if is_paid and bal_num is not None and bal_num < min_ccu_floor:
            _add_blocked(
                'ccu_floor_blocked',
                target='colab',
                provider=provider,
                accelerator=accel,
                account_id=acc_id,
                detail=f'账号 {_account_label(acc_id)} 剩余 CCU={bal_num:.2f} 低于底线 min_ccu_floor={min_ccu_floor:.2f}。',
                extra={'endpoint': ep, 'ccu_balance': bal_num, 'min_ccu_floor': min_ccu_floor},
            )
            continue

        churn_info = churn_summary.get(acc_id) or {}
        churn_risk = str(churn_info.get('churn_risk') or 'normal')

        if has_ladder and ladder_idx is not None:
            score = 2000.0 - ladder_idx * 50.0 + (25.0 if prefer_warm else 0.0)
        else:
            score = 1000.0 if prefer_warm else 500.0
        if req_project and existing_owner == req_project:
            score += 60.0
        if rt.get('adopted'):
            score += 20.0
        if not is_paid:
            score += 15.0
        score += min(vram_gb, 256) * 0.1

        candidates.append({
            'target': 'colab',
            'provider': provider,
            'kind': 'warm',
            'is_warm': True,
            'is_paid': is_paid,
            'endpoint': ep,
            'account': acc_id,
            'account_label': _account_label(acc_id),
            'accelerator': accel,
            'vram_gb': vram_gb,
            'ram_gb': ram_gb,
            'precision_tier': precision_tier_for_vram(vram_gb),
            'ccu_balance': bal_num,
            'churn_risk': churn_risk,
            'score': round(score, 2),
            'reason': f'0秒复用在线热机 {accel}（{ep}，{_account_label(acc_id)}）',
            'lease': lease,
        })

    # When caller pinned a specific Colab account, skip non-Colab providers so --account is honored.
    include_non_colab = not bool(req_account_id)

    # 2) Local GPU candidate.
    if include_non_colab:
        local_snap = platforms.get('local-gpu')
        ladder_idx_local = _ladder_rank_for('local', 'local-gpu')
        if isinstance(local_snap, dict) and (not has_ladder or ladder_idx_local is not None):
            local_ready = local_snap.get('login') == 'ready'
            gpus = local_snap.get('gpus') if isinstance(local_snap.get('gpus'), list) else []
            vram_val = _safe_float(local_snap.get('vram_gib') if local_snap.get('vram_gib') is not None else local_snap.get('vram_gb'), 0.0)
            if vram_val <= 0 and gpus:
                vram_val = max((_safe_float(g.get('total_mib'), 0.0) / 1024.0 for g in gpus if isinstance(g, dict)), default=0.0)
            vram_gb = int(round(vram_val))
            ram_gb = _safe_int(local_snap.get('system_ram_gib') if local_snap.get('system_ram_gib') is not None else local_snap.get('ram_gb'), 32)
            gpu_name = str((gpus[0].get('name') if gpus and isinstance(gpus[0], dict) else '') or local_snap.get('accelerator') or 'LOCAL-GPU').strip()
            if not local_ready or vram_gb <= 0:
                if has_ladder:
                    _add_blocked(
                        'unconfigured',
                        target='local-gpu',
                        provider='local-gpu',
                        accelerator=gpu_name,
                        detail='本机 GPU 未就绪或未检测到可用显存。',
                    )
            elif _is_excluded(excluded_norm, accelerator=gpu_name, provider='local-gpu', target='local-gpu'):
                _add_blocked(
                    'excluded_accelerator',
                    target='local-gpu',
                    provider='local-gpu',
                    accelerator=gpu_name,
                    detail=f'本机 GPU（{gpu_name}）命中 exclude_accelerators 过滤规则。',
                )
            elif vram_gb < req_vram:
                _add_blocked(
                    'vram_insufficient',
                    target='local-gpu',
                    provider='local-gpu',
                    accelerator=gpu_name,
                    detail=f'本机 GPU（{vram_gb}GB）低于 min_vram_gb={int(req_vram)}GB。',
                    extra={'vram_gb': vram_gb},
                )
            elif req_ram > 0 and ram_gb < req_ram:
                _add_blocked(
                    'ram_insufficient',
                    target='local-gpu',
                    provider='local-gpu',
                    accelerator=gpu_name,
                    detail=f'本机内存（{ram_gb}GB）低于 min_ram_gb={int(req_ram)}GB。',
                    extra={'ram_gb': ram_gb},
                )
            else:
                if has_ladder and ladder_idx_local is not None:
                    score = 2000.0 - ladder_idx_local * 50.0
                else:
                    score = 850.0 + (20.0 if local_snap.get('runtime') == 'running' else 0.0)
                score += min(vram_gb, 256) * 0.1
                candidates.append({
                    'target': 'local-gpu',
                    'provider': 'local-gpu',
                    'kind': 'local',
                    'is_warm': local_snap.get('runtime') == 'running',
                    'is_paid': False,
                    'endpoint': '',
                    'account': '',
                    'account_label': '',
                    'accelerator': gpu_name,
                    'vram_gb': vram_gb,
                    'ram_gb': ram_gb,
                    'precision_tier': precision_tier_for_vram(vram_gb),
                    'ccu_balance': None,
                    'churn_risk': 'normal',
                    'score': round(score, 2),
                    'reason': f'本机 GPU 直连（{gpu_name}，{vram_gb}GB，零费用零网络延迟）',
                    'lease': None,
                })

    # 3) Self-hosted SSH GPU machines.
    if include_non_colab:
        for m in machines:
            if not isinstance(m, dict):
                continue
            mid = str(m.get('id') or '').strip()
            alias = str(m.get('alias') or mid).strip()
            if not mid:
                if not alias:
                    continue
                mid = alias if alias.startswith('ssh-') else f'ssh-{alias}'
            ladder_idx_ssh = _ladder_rank_for('ssh', mid)
            if has_ladder and ladder_idx_ssh is None:
                ladder_idx_ssh = _ladder_rank_for('ssh', f'ssh-{alias}')
            if has_ladder and ladder_idx_ssh is None:
                continue
            devices = m.get('devices') if isinstance(m.get('devices'), list) else []
            vram_val = _safe_float(m.get('vram_gb') if m.get('vram_gb') is not None else m.get('vram_gib'), 0.0)
            if vram_val <= 0 and devices:
                vram_val = sum(_safe_float(d.get('total'), 0.0) for d in devices if isinstance(d, dict)) / 1024.0
            vram_gb = int(round(vram_val))
            ram_gb = _safe_int(m.get('ram_gb') if m.get('ram_gb') is not None else m.get('ram_gib'), 64)
            gpu_name = str((devices[0].get('name') if devices and isinstance(devices[0], dict) else '') or m.get('accelerator') or 'SSH-GPU').strip()
            if vram_gb <= 0:
                continue
            if _is_excluded(excluded_norm, accelerator=gpu_name, provider='ssh', target=mid):
                _add_blocked(
                    'excluded_accelerator',
                    target=mid,
                    provider='ssh',
                    accelerator=gpu_name,
                    detail=f'自有 SSH 主机 {alias}（{gpu_name}）命中 exclude_accelerators。',
                )
                continue
            if vram_gb < req_vram:
                _add_blocked(
                    'vram_insufficient',
                    target=mid,
                    provider='ssh',
                    accelerator=gpu_name,
                    detail=f'自有 SSH 主机 {alias}（{vram_gb}GB）低于 min_vram_gb={int(req_vram)}GB。',
                    extra={'vram_gb': vram_gb},
                )
                continue
            if req_ram > 0 and ram_gb < req_ram:
                _add_blocked(
                    'ram_insufficient',
                    target=mid,
                    provider='ssh',
                    accelerator=gpu_name,
                    detail=f'自有 SSH 主机 {alias}（RAM {ram_gb}GB）低于 min_ram_gb={int(req_ram)}GB。',
                    extra={'ram_gb': ram_gb},
                )
                continue
            if has_ladder and ladder_idx_ssh is not None:
                score = 2000.0 - ladder_idx_ssh * 50.0
            else:
                score = 800.0
            score += min(vram_gb, 256) * 0.1
            candidates.append({
                'target': mid,
                'provider': 'ssh',
                'kind': 'ssh',
                'is_warm': True,
                'is_paid': False,
                'endpoint': '',
                'account': '',
                'account_label': alias,
                'accelerator': gpu_name,
                'vram_gb': vram_gb,
                'ram_gb': ram_gb,
                'precision_tier': precision_tier_for_vram(vram_gb),
                'ccu_balance': None,
                'churn_risk': 'normal',
                'score': round(score, 2),
                'reason': f'自有 SSH 主机 {alias}（{gpu_name}，{vram_gb}GB）',
                'lease': None,
            })

    # 4) Free cloud GPU pool (ModelScope AMD 192G / Radeon 48G / Kaggle 30G / ModelScope NVIDIA 24G / Colab T4 15G).
    for pid, spec in FREE_CLOUD_SPECS.items():
        if not include_non_colab and pid != 'colab-t4':
            continue
        ladder_idx_free = _ladder_rank_for('free_cloud', pid)
        if has_ladder and ladder_idx_free is None:
            continue
        snap = platforms.get(pid)
        login_state = str((snap or {}).get('login') or 'unconfigured').strip().lower() if isinstance(snap, dict) else 'unconfigured'
        # For colab-t4, also check if any ready Colab account exists in colab_accounts.
        t4_account_id = ''
        if pid == 'colab-t4':
            eligible_t4_accs = [
                a for a in colab_accounts.values()
                if a.get('login') == 'ready' and a.get('enabled', True) and _matches_account_pin(a['id'])
            ]
            if eligible_t4_accs:
                # Prefer free (0 CCU) accounts for free T4 first so paid accounts stay clean.
                eligible_t4_accs.sort(
                    key=lambda a: (
                        0 if (a.get('balance') is None or _safe_float(a.get('balance'), 0.0) < 0.5) else 1,
                        0 if (churn_summary.get(a['id'], {}).get('churn_risk', 'normal') == 'normal') else 1,
                        a['id'],
                    )
                )
                t4_account_id = eligible_t4_accs[0]['id']
                login_state = 'ready'
            elif req_account_id:
                login_state = 'unconfigured'

        accel = spec['accelerator']
        base_accel = spec['base_accel']
        vram_gb = int(spec['vram_gb'])
        ram_gb = int(spec['ram_gb'])

        if login_state != 'ready':
            code = 'auth_expired' if login_state == 'expired' else 'unconfigured'
            _add_blocked(
                code,
                target=pid,
                provider=pid,
                accelerator=accel,
                account_id=t4_account_id,
                detail=f'免费算力 {pid}（{vram_gb}GB）当前状态为 {login_state}，尚未登录就绪。',
            )
            continue

        if _is_excluded(excluded_norm, accelerator=accel, base_accel=base_accel, provider=pid, target=pid):
            _add_blocked(
                'excluded_accelerator',
                target=pid,
                provider=pid,
                accelerator=accel,
                account_id=t4_account_id,
                detail=f'免费算力 {pid}（{accel}）命中 exclude_accelerators 过滤规则。',
            )
            continue

        if vram_gb < req_vram:
            _add_blocked(
                'vram_insufficient',
                target=pid,
                provider=pid,
                accelerator=accel,
                account_id=t4_account_id,
                detail=f'免费算力 {pid}（{vram_gb}GB）低于 min_vram_gb={int(req_vram)}GB。',
                extra={'vram_gb': vram_gb},
            )
            continue

        if req_ram > 0 and ram_gb < req_ram:
            _add_blocked(
                'ram_insufficient',
                target=pid,
                provider=pid,
                accelerator=accel,
                account_id=t4_account_id,
                detail=f'免费算力 {pid}（RAM {ram_gb}GB）低于 min_ram_gb={int(req_ram)}GB。',
                extra={'ram_gb': ram_gb},
            )
            continue

        if has_ladder and ladder_idx_free is not None:
            score = 2000.0 - ladder_idx_free * 50.0
        else:
            score = 600.0 + float(spec['base_bonus'])
        if isinstance(snap, dict) and snap.get('runtime') == 'running':
            score += 40.0
        if pid == 'radeon' and isinstance(snap, dict) and isinstance(snap.get('pool_status'), dict):
            pstate = str(snap['pool_status'].get('state') or '').lower()
            if pstate == 'full':
                score -= 30.0
            elif pstate == 'tight':
                score -= 10.0

        t4_churn = str((churn_summary.get(t4_account_id) or {}).get('churn_risk') or 'normal') if t4_account_id else 'normal'
        candidates.append({
            'target': pid,
            'provider': pid,
            'kind': 'free_cloud',
            'is_warm': bool(isinstance(snap, dict) and snap.get('runtime') == 'running'),
            'is_paid': False,
            'endpoint': '',
            'account': t4_account_id,
            'account_label': _account_label(t4_account_id) if t4_account_id else '',
            'accelerator': accel,
            'vram_gb': vram_gb,
            'ram_gb': ram_gb,
            'precision_tier': precision_tier_for_vram(vram_gb),
            'ccu_balance': None,
            'churn_risk': t4_churn,
            'score': round(score, 2),
            'reason': f'免费云端算力 {pid}（{accel}，{vram_gb}GB，零费用）',
            'lease': None,
        })

    # 5) Paid Colab Pro+ tier (STRICTLY gated by allow_paid=True + CCU floor + anti-churn guard).
    if has_ladder:
        paid_specs_to_eval: list[tuple[dict[str, Any], int]] = []
        seen_paid_keys: set[str] = set()
        for idx, item in enumerate(ladder_entries):
            if item['kind'] == 'paid_colab':
                key = item['key']
                if key not in seen_paid_keys:
                    seen_paid_keys.add(key)
                    paid_specs_to_eval.append((item['spec'], idx))
            elif item['kind'] == 'paid_colab_any':
                for gname in gpu_order:
                    if gname in PAID_COLAB_SPECS and gname not in seen_paid_keys:
                        seen_paid_keys.add(gname)
                        paid_specs_to_eval.append((PAID_COLAB_SPECS[gname], idx))
    else:
        ordered_names = list(gpu_order)
        for fallback_name in ('G4', 'H100', 'A100', 'L4', 'V100'):
            if fallback_name not in ordered_names:
                ordered_names.append(fallback_name)
        paid_specs_to_eval = [
            (PAID_COLAB_SPECS[name], idx)
            for idx, name in enumerate(ordered_names)
            if name in PAID_COLAB_SPECS
        ]

    # Collect matching Colab accounts for paid tier evaluation.
    paid_eval_accounts = [
        a for a in colab_accounts.values()
        if _matches_account_pin(a['id'])
    ]

    # Determine if any paid Colab tier matches hardware constraints.
    matching_paid_specs: list[tuple[dict[str, Any], int]] = []
    for pspec, pidx in paid_specs_to_eval:
        accel = pspec['accelerator']
        base_accel = pspec['base_accel']
        vram_gb = int(pspec['vram_gb'])
        ram_gb = int(pspec['ram_gb'])
        if _is_excluded(excluded_norm, accelerator=accel, base_accel=base_accel, provider='colab-a100', target='colab'):
            _add_blocked(
                'excluded_accelerator',
                target='colab',
                provider='colab-a100',
                accelerator=accel,
                detail=f'Colab 付费档位 {accel} 命中 exclude_accelerators。',
            )
            continue
        if vram_gb < req_vram:
            continue
        if req_ram > 0 and ram_gb < req_ram:
            continue
        matching_paid_specs.append((pspec, pidx))

    if matching_paid_specs:
        if not allow_paid:
            # Never admit paid candidates when allow_paid=False; emit clear paid_blocked diagnostics.
            has_paid_account_hint = any(
                a.get('login') == 'ready'
                and a.get('enabled', True)
                and (
                    (a.get('balance') is not None and _safe_float(a.get('balance'), 0.0) >= min_ccu_floor)
                    or a.get('tier') == 'paid'
                    or a.get('plan') in {'pro', 'pro_plus', 'paid'}
                )
                for a in paid_eval_accounts
            )
            has_paid_in_ladder = has_ladder and any(
                e['kind'] in {'paid_colab', 'paid_colab_any'} for e in ladder_entries
            )
            colab_a100_ready = (platforms.get('colab-a100') or {}).get('login') == 'ready'
            if has_paid_account_hint or has_paid_in_ladder or colab_a100_ready:
                best_paid_acc = ''
                ready_bal_accs = [
                    a for a in paid_eval_accounts
                    if a.get('login') == 'ready' and a.get('enabled', True)
                ]
                ready_bal_accs.sort(key=lambda a: _safe_float(a.get('balance'), -1.0), reverse=True)
                if ready_bal_accs:
                    best_paid_acc = ready_bal_accs[0]['id']
                card_names = ', '.join(ps['accelerator'] for ps, _ in matching_paid_specs[:4])
                _add_blocked(
                    'paid_blocked',
                    target='colab',
                    provider='colab-a100',
                    accelerator=matching_paid_specs[0][0]['accelerator'],
                    account_id=best_paid_acc,
                    detail=(
                        f'Colab Pro+ 付费高显存阶梯（{card_names}）满足需求，但默认 allow_paid=False 已拦截；'
                        '需显式开启 allow_paid=True 才纳入调度。'
                    ),
                )
        else:
            # allow_paid=True: filter accounts by login, enabled, CCU floor, GPU eligibility, and churn cooldown.
            healthy_accounts: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for acc in paid_eval_accounts:
                acc_id = acc['id']
                acc_label = acc['label']
                if acc.get('login') != 'ready':
                    _add_blocked(
                        'auth_expired' if acc.get('login') == 'expired' else 'unconfigured',
                        target='colab',
                        provider='colab-a100',
                        account_id=acc_id,
                        detail=f'Colab 账号 {acc_label} 登录状态为 {acc.get("login")}，无法调度付费卡。',
                    )
                    continue
                if not acc.get('enabled', True):
                    _add_blocked(
                        'account_disabled',
                        target='colab',
                        provider='colab-a100',
                        account_id=acc_id,
                        detail=f'Colab 账号 {acc_label} 已在配置中禁用。',
                    )
                    continue
                bal = acc.get('balance')
                bal_num = _safe_float(bal, -1.0) if bal is not None else None
                if bal_num is None or bal_num < min_ccu_floor:
                    _add_blocked(
                        'ccu_floor_blocked',
                        target='colab',
                        provider='colab-a100',
                        account_id=acc_id,
                        detail=(
                            f'Colab 账号 {acc_label} 剩余 CCU={bal_num if bal_num is not None else "未知"} '
                            f'低于安全底线 min_ccu_floor={min_ccu_floor:.2f}，已拦截。'
                        ),
                        extra={'ccu_balance': bal_num, 'min_ccu_floor': min_ccu_floor},
                    )
                    continue

                churn_info = churn_summary.get(acc_id) or {
                    'account': acc_id,
                    'account_label': acc_label,
                    'churn_risk': 'normal',
                    'cooldown_remaining_sec': 0,
                    'recent_cycles': 0,
                    'warning': '',
                }
                if churn_info['churn_risk'] == 'cooldown' and not ignore_churn_guard:
                    _add_blocked(
                        'cooldown_blocked',
                        target='colab',
                        provider='colab-a100',
                        account_id=acc_id,
                        detail=(
                            f'Colab 账号 {acc_label} 处于防降级冷却期（近 30 分钟启停 {churn_info["recent_cycles"]} 次，'
                            f'剩余 {churn_info["cooldown_remaining_sec"]}s），已自动跳过。'
                        ),
                        extra={
                            'cooldown_remaining_sec': churn_info['cooldown_remaining_sec'],
                            'recent_cycles': churn_info['recent_cycles'],
                        },
                    )
                    continue
                healthy_accounts.append((acc, churn_info))

            # Sort healthy accounts: normal before elevated before cooldown, then highest CCU balance first.
            churn_rank_map = {'normal': 0, 'elevated': 1, 'cooldown': 2}
            healthy_accounts.sort(
                key=lambda pair: (
                    churn_rank_map.get(pair[1].get('churn_risk', 'normal'), 1),
                    -_safe_float(pair[0].get('balance'), 0.0),
                    1 if pair[0].get('running') else 0,
                    pair[0]['id'],
                )
            )

            for pspec, pidx in matching_paid_specs:
                accel = pspec['accelerator']
                base_accel = pspec['base_accel']
                vram_gb = int(pspec['vram_gb'])
                ram_gb = int(pspec['ram_gb'])
                for acc, churn_info in healthy_accounts:
                    elig = acc.get('eligible_gpus')
                    inelig = acc.get('ineligible_gpus')
                    if isinstance(inelig, list) and base_accel in inelig:
                        _add_blocked(
                            'ineligible_gpu',
                            target='colab',
                            provider='colab-a100',
                            accelerator=accel,
                            account_id=acc['id'],
                            detail=f'账号 {acc["label"]} 当前套餐不支持 {accel}。',
                        )
                        continue
                    if isinstance(elig, list) and elig and base_accel not in elig:
                        _add_blocked(
                            'ineligible_gpu',
                            target='colab',
                            provider='colab-a100',
                            accelerator=accel,
                            account_id=acc['id'],
                            detail=f'账号 {acc["label"]} 可用 GPU 列表（{", ".join(elig)}）不包含 {accel}。',
                        )
                        continue

                    bal_val = _safe_float(acc.get('balance'), 0.0)
                    risk = churn_info.get('churn_risk', 'normal')
                    health_bonus = 20.0 if risk == 'normal' else (5.0 if risk == 'elevated' else -20.0)
                    bal_bonus = min(bal_val, 500.0) * 0.05
                    idle_acc_bonus = 0.0 if acc.get('running') else 2.0

                    if has_ladder:
                        score = 2000.0 - pidx * 50.0 + health_bonus * 0.4 + bal_bonus * 0.2 + idle_acc_bonus * 0.2
                    else:
                        order_bonus = max(0, 10 - pidx) * 4.0
                        score = 300.0 + order_bonus + min(vram_gb, 128) * 0.15 + health_bonus + bal_bonus + idle_acc_bonus

                    candidates.append({
                        'target': 'colab',
                        'provider': 'colab-a100',
                        'kind': 'paid_colab',
                        'is_warm': False,
                        'is_paid': True,
                        'endpoint': '',
                        'account': acc['id'],
                        'account_label': acc['label'],
                        'accelerator': accel,
                        'vram_gb': vram_gb,
                        'ram_gb': ram_gb,
                        'precision_tier': precision_tier_for_vram(vram_gb),
                        'ccu_balance': round(bal_val, 2),
                        'churn_risk': risk,
                        'score': round(score, 2),
                        'reason': f'已授权 Colab Pro+ {accel}（{vram_gb}GB，账号 {acc["label"]}，余额 {bal_val:.1f} CCU）',
                        'lease': None,
                    })

    # Final deterministic sort: highest score first, then higher VRAM, then higher balance, then target/account.
    candidates.sort(
        key=lambda c: (
            -float(c.get('score') or 0.0),
            -int(c.get('vram_gb') or 0),
            -_safe_float(c.get('ccu_balance'), -1.0),
            str(c.get('target') or ''),
            str(c.get('account') or ''),
        )
    )
    selected = candidates[0] if candidates else None

    return {
        'ok': selected is not None,
        'selected': selected,
        'candidates': candidates,
        'blocked_reasons': blocked_reasons,
        'churn_summary': churn_summary,
        'constraints': {
            'min_vram_gb': int(round(req_vram)),
            'min_ram_gb': int(round(req_ram)),
            'prefer_warm': bool(prefer_warm),
            'allow_paid': bool(allow_paid),
            'exclude_accelerators': excluded_list,
            'ladder': ladder_list,
            'account': req_account_id,
            'owner_project': req_project,
            'ignore_churn_guard': bool(ignore_churn_guard),
            'min_ccu_floor': min_ccu_floor,
        },
    }
