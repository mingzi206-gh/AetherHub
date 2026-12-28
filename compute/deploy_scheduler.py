"""Multi-GPU deployment scheduler: per-card VRAM occupancy ledger, co-hosting, warm swap, and parallel racing.

Design invariants:
1. Zero silent interruption: `placement_mode='auto'` co-hosts when remaining VRAM safely fits,
   never silently kills an existing model on a general node unless explicit `placement_mode='swap'`
   (or legacy single-card Radeon when VRAM cannot co-host).
2. Warm-card hot swap (`swap`): stops only the replaced model process(es) with `keep_runtime=True`,
   keeping the cloud GPU container / Colab runtime alive so the replacement model loads immediately.
3. Multi-GPU racing (`RaceCoordinator`): dispatches 2..6 eligible candidates concurrently, locks
   the first winner (`gpu_acquired` default for zero cloud waste, or `service_ready` for end-to-end
   speed), cancels all losers immediately, triggers loser rollback for late allocations, and
   auto-falls back to the next candidate if a `gpu_acquired` winner fails weight loading.
"""
from __future__ import annotations

import math
import threading
import time
import uuid
from typing import Any

import deployment_planner
from gateway import Attention
import model_catalog as catalog

COHOST_CAPABLE_PROVIDERS = frozenset({
    'local-gpu',
    'modelscope-amd',
    'modelscope-nvidia',
    'colab-a100',
    'radeon',
})

COLAB_ACCEL_VRAM_GIB: dict[str, int] = {
    'G4': 96,
    'H100': 80,
    'A100': 40,
    'L4': 24,
    'T4': 15,
}

VALID_PLACEMENT_MODES = frozenset({'auto', 'cohost', 'swap', 'strict'})
VALID_RACE_WIN_STAGES = frozenset({'gpu_acquired', 'service_ready'})


def supports_cohost(machine: str, kind: str = 'language', *, is_ssh: bool = False) -> bool:
    """Return True when the target node supports running multiple isolated language models concurrently."""
    if kind != 'language':
        return False
    if is_ssh:
        return True
    return str(machine or '') in COHOST_CAPABLE_PROVIDERS


def _find_model_info(model_id: str, config: dict) -> dict | None:
    if not model_id or model_id.startswith(('ollama:', 'space:', 'hf-image:')):
        return None
    try:
        pub = catalog.public(config)
        return next((m for m in (pub.get('models') or []) if m.get('id') == model_id), None)
    except Exception:
        return None


def estimate_model_vram_gib(
    model_id: str | None,
    context: int | None,
    config: dict,
    *,
    fallback_min_mib: int = 0,
    kind: str = 'language',
) -> float:
    """Estimate total VRAM (weights + KV cache + runtime overhead) in GiB for placement budgeting."""
    if kind == 'image':
        return max(22.0, round(fallback_min_mib / 1024.0, 2))
    if kind == 'webapp':
        return max(12.0, round(fallback_min_mib / 1024.0, 2))
    info = _find_model_info(str(model_id or ''), config)
    if info is not None:
        dl_gib = float(info.get('download_gib') or 0.0)
        params = float(info.get('params') or 0.0)
        min_vram = float(info.get('min_vram_gib') or 0.0)
        ctx = int(context or info.get('default_context') or 8192)
        if dl_gib > 0:
            try:
                budget = deployment_planner.estimate_memory_budget(
                    weights_gib=dl_gib,
                    context=ctx,
                    params_b=params if params > 0 else max(1.0, dl_gib * 1.4),
                )
                est = float(budget.get('total_vram_gib') or 0.0)
                if est > 0:
                    return round(max(est, min_vram * 0.85), 2)
            except Exception:
                pass
        if min_vram > 0:
            # Scale slightly when context exceeds default_context
            def_ctx = int(info.get('default_context') or 8192)
            extra_kv = 0.0
            if ctx > def_ctx and params > 0:
                extra_kv = max(0.0, (ctx - def_ctx) / 8192.0) * max(0.35, params * 0.045)
            return round(min_vram + extra_kv, 2)
    if fallback_min_mib > 0:
        return round(fallback_min_mib / 1024.0, 2)
    return 8.0


def _infer_colab_vram_gib(
    *,
    platforms: dict | None = None,
    services: dict | None = None,
    colab_account: str | None = None,
    colab_gpu_order: list[str] | None = None,
) -> float:
    """Resolve best-known Colab high-VRAM capacity from warm runtimes, probed accounts, or GPU order."""
    # 1. Check live warm services on colab-a100
    for svc in (services or {}).values():
        if not isinstance(svc, dict) or svc.get('status') != 'ready' or svc.get('machine') != 'colab-a100':
            continue
        if colab_account and svc.get('colab_account') and svc.get('colab_account') != colab_account:
            continue
        for key in ('colab_accelerator', 'accelerator'):
            acc = str(svc.get(key) or '').upper()
            if acc in COLAB_ACCEL_VRAM_GIB:
                return float(COLAB_ACCEL_VRAM_GIB[acc])
        vram_hint = svc.get('runtime_vram_gib')
        if isinstance(vram_hint, (int, float)) and vram_hint > 0:
            return float(vram_hint)

    # 2. Check probed platforms snapshot (running accelerators first, then eligible max_vram_gib)
    snap = (platforms or {}).get('colab-a100') if isinstance(platforms, dict) else None
    if isinstance(snap, dict):
        running_vrams: list[int] = []
        for acc_info in snap.get('accounts') or []:
            if not isinstance(acc_info, dict):
                continue
            if colab_account and acc_info.get('id') != colab_account and acc_info.get('label') != colab_account:
                continue
            if acc_info.get('running'):
                for gpu in acc_info.get('accelerators') or []:
                    g = str(gpu or '').upper()
                    if g in COLAB_ACCEL_VRAM_GIB:
                        running_vrams.append(COLAB_ACCEL_VRAM_GIB[g])
        if running_vrams:
            return float(max(running_vrams))
        if colab_gpu_order:
            order_vrams = [COLAB_ACCEL_VRAM_GIB[g.upper()] for g in colab_gpu_order if g.upper() in COLAB_ACCEL_VRAM_GIB]
            if order_vrams:
                return float(max(order_vrams))
        max_v = snap.get('max_vram_gib')
        if isinstance(max_v, (int, float)) and max_v > 0:
            return float(max_v)

    if colab_gpu_order:
        order_vrams = [COLAB_ACCEL_VRAM_GIB[g.upper()] for g in colab_gpu_order if g.upper() in COLAB_ACCEL_VRAM_GIB]
        if order_vrams:
            return float(max(order_vrams))
    return 40.0


def resolve_node_total_vram_gib(
    machine: str,
    devices: list[str] | None,
    *,
    config: dict,
    machines: dict | None = None,
    platforms: dict | None = None,
    services: dict | None = None,
    colab_account: str | None = None,
    colab_gpu_order: list[str] | None = None,
) -> float:
    """Resolve total usable VRAM in GiB for any local, SSH, or cloud compute node."""
    ssh = (machines or {}).get(machine)
    if isinstance(ssh, dict):
        dev_map = {d['uuid']: d for d in (ssh.get('devices') or []) if isinstance(d, dict) and d.get('uuid')}
        picked = [dev_map[u] for u in (devices or []) if u in dev_map]
        if not picked:
            picked = list(dev_map.values())
        return round(sum(float(d.get('total') or 0) for d in picked) / 1024.0, 2)

    if machine == 'colab-a100':
        return _infer_colab_vram_gib(
            platforms=platforms,
            services=services,
            colab_account=colab_account,
            colab_gpu_order=colab_gpu_order,
        )

    if machine == 'local-gpu':
        snap = (platforms or {}).get('local-gpu') if isinstance(platforms, dict) else None
        if isinstance(snap, dict):
            for k in ('vram_gib', 'max_vram_gib'):
                v = snap.get(k)
                if isinstance(v, (int, float)) and v > 0:
                    return float(v)
        try:
            from compute import local as _local
            gpus = _local.detect_gpus()
            if gpus:
                return round(sum(float(g.get('total_mib') or 0) for g in gpus) / 1024.0, 2)
        except Exception:
            pass
        return 0.0

    try:
        pub = catalog.public(config)
        prov = next((p for p in (pub.get('providers') or []) if p.get('id') == machine), None)
        if prov and float(prov.get('vram_gib') or 0) > 0:
            return float(prov['vram_gib'])
    except Exception:
        pass
    return float({
        'modelscope-amd': 192,
        'radeon': 48,
        'kaggle': 30,
        'modelscope-nvidia': 24,
        'colab-t4': 15,
    }.get(machine, 24))


def _find_service_row(batches: dict | None, service_id: str) -> dict | None:
    for batch in (batches or {}).values():
        if not isinstance(batch, dict):
            continue
        for row in batch.get('rows') or []:
            if isinstance(row, dict) and row.get('service') == service_id:
                return row
    return None


def _service_vram_gib(svc: dict, row: dict | None, config: dict) -> float:
    stored = svc.get('estimated_vram_gib')
    if isinstance(stored, (int, float)) and stored > 0:
        return round(float(stored), 2)
    sel = svc.get('selection') if isinstance(svc.get('selection'), dict) else {}
    model_id = (row or {}).get('model') or sel.get('model')
    ctx = svc.get('actual_context') or svc.get('context') or (row or {}).get('context') or sel.get('context')
    min_mib = int((row or {}).get('min_mib') or 0)
    return estimate_model_vram_gib(model_id, ctx, config, fallback_min_mib=min_mib, kind=str(svc.get('kind') or 'language'))


def assess_node_placement(
    row_spec: dict,
    *,
    services: dict,
    batches: dict | None,
    machines: dict | None,
    config: dict,
    platforms: dict | None = None,
    ignore_service_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate current VRAM occupancy on the target node and recommend `fresh`, `cohost`, or `swap`."""
    machine = str(row_spec.get('machine') or '')
    devices = list(row_spec.get('devices') or [])
    kind = str(row_spec.get('kind') or 'language')
    is_ssh = bool((machines or {}).get(machine))
    req_account = str(row_spec.get('colab_account') or '').strip()
    req_gpu_order = row_spec.get('colab_gpu_order')

    occupants: list[dict[str, Any]] = []
    for sid, svc in (services or {}).items():
        if not isinstance(svc, dict) or svc.get('status') != 'ready':
            continue
        if ignore_service_id and sid == ignore_service_id:
            continue
        if svc.get('machine') != machine:
            continue
        # Device overlap check for multi-GPU SSH nodes
        svc_devs = list(svc.get('devices') or [])
        if devices and svc_devs and not (set(devices) & set(svc_devs)):
            continue
        # For Colab high-VRAM pool, if caller pinned a specific account and occupant is on a DIFFERENT account,
        # they do not share the same GPU runtime!
        svc_acc = str(svc.get('colab_account') or '').strip()
        if machine in {'colab-a100', 'colab-t4'} and req_account and svc_acc and req_account != svc_acc:
            continue
        svc_row = _find_service_row(batches, sid)
        vram_gib = _service_vram_gib(svc, svc_row, config)
        sel = svc.get('selection') if isinstance(svc.get('selection'), dict) else {}
        occupants.append({
            'id': sid,
            'title': str(svc.get('title') or sid),
            'model': (svc_row or {}).get('model') or sel.get('model') or '',
            'context': svc.get('actual_context') or svc.get('context') or (svc_row or {}).get('context'),
            'kind': str(svc.get('kind') or 'language'),
            'vram_gib': vram_gib,
            'colab_endpoint': str(svc.get('colab_endpoint') or ''),
            'colab_account': svc_acc,
        })

    total_vram = resolve_node_total_vram_gib(
        machine,
        devices,
        config=config,
        machines=machines,
        platforms=platforms,
        services=services,
        colab_account=req_account or (occupants[0]['colab_account'] if occupants else None),
        colab_gpu_order=req_gpu_order,
    )
    requested_vram = estimate_model_vram_gib(
        row_spec.get('model'),
        row_spec.get('context'),
        config,
        fallback_min_mib=int(row_spec.get('min_mib') or 0),
        kind=kind,
    )
    used_vram = round(sum(o['vram_gib'] for o in occupants), 2)
    free_vram = round(max(0.0, total_vram - used_vram), 2) if total_vram > 0 else 0.0
    headroom = round(min(4.0, max(1.5, total_vram * 0.05)), 2) if total_vram > 0 else 1.5
    remaining_after = round(total_vram - used_vram - requested_vram - headroom, 2) if total_vram > 0 else 0.0

    cohost_supported = supports_cohost(machine, kind, is_ssh=is_ssh)
    all_lang = all(o['kind'] == 'language' for o in occupants)

    if not occupants:
        fits_card = (total_vram <= 0) or (total_vram >= requested_vram * 0.95)
        return {
            'machine': machine,
            'total_vram_gib': total_vram,
            'used_vram_gib': 0.0,
            'free_vram_gib': total_vram,
            'requested_vram_gib': requested_vram,
            'safety_headroom_gib': headroom,
            'remaining_after_cohost_gib': round(total_vram - requested_vram, 2) if total_vram > 0 else 0.0,
            'occupants': [],
            'supports_cohost': cohost_supported,
            'can_cohost': True,
            'can_swap': False,
            'recommendation': 'fresh' if fits_card else 'insufficient_vram',
            'reason': '目标节点当前空闲，可直接部署。' if fits_card else f'模型预计需要 ~{requested_vram:.1f}G 显存，超过该节点总显存 {total_vram:.1f}G。',
        }

    # Special case: local-gpu with unknown VRAM (e.g. unified memory / external Ollama) allows cohost freely
    if machine == 'local-gpu' and total_vram <= 0:
        can_cohost = cohost_supported and all_lang
    else:
        can_cohost = bool(cohost_supported and all_lang and total_vram > 0 and remaining_after >= 0)

    can_swap = (total_vram <= 0) or (total_vram >= requested_vram * 0.95)
    occ_names = '、'.join(o['title'] for o in occupants[:3])

    if can_cohost:
        rec = 'cohost'
        reason = (
            f'当前已运行「{occ_names}」（已占 ~{used_vram:.1f}G / 共 {total_vram:.0f}G），'
            f'加载新模型（~{requested_vram:.1f}G）后仍余 ~{max(0.0, remaining_after):.1f}G，支持同卡共存（独立端口，不中断旧服务）。'
        )
    elif can_swap:
        rec = 'swap'
        if not cohost_supported or not all_lang:
            reason = f'该节点当前运行「{occ_names}」，不支持多模型同卡共存；可使用「原地换模」卸载旧模型并保留热卡立即加载新模型。'
        else:
            reason = (
                f'当前已运行「{occ_names}」（已占 ~{used_vram:.1f}G / 共 {total_vram:.0f}G，剩余 ~{free_vram:.1f}G），'
                f'不足以与新模型（~{requested_vram:.1f}G + 安全余量 {headroom:.1f}G）共存；建议选择「原地换模（保卡不重抢）」。'
            )
    else:
        rec = 'insufficient_vram'
        reason = f'新模型预计需要 ~{requested_vram:.1f}G 显存，超过该卡总显存 {total_vram:.0f}G，即使卸载旧模型也放不下。'

    return {
        'machine': machine,
        'total_vram_gib': total_vram,
        'used_vram_gib': used_vram,
        'free_vram_gib': free_vram,
        'requested_vram_gib': requested_vram,
        'safety_headroom_gib': headroom,
        'remaining_after_cohost_gib': remaining_after,
        'occupants': occupants,
        'supports_cohost': cohost_supported,
        'can_cohost': can_cohost,
        'can_swap': can_swap,
        'recommendation': rec,
        'reason': reason,
    }


def resolve_placement_action(
    placement_mode: str | None,
    assessment: dict[str, Any],
    *,
    replace_services: list[str] | None = None,
) -> dict[str, Any]:
    """Translate `(placement_mode, assessment)` into an explicit executable plan or fail closed with Attention."""
    mode = str(placement_mode or 'auto').strip().lower()
    if mode not in VALID_PLACEMENT_MODES:
        raise Attention(f'不支持的节点调度模式：{mode}（可选 auto / cohost / swap / strict）。')

    occupants = list(assessment.get('occupants') or [])
    machine = str(assessment.get('machine') or '')
    if not occupants:
        return {
            'action': 'fresh',
            'stop_service_ids': [],
            'keep_runtime': False,
            'allow_cohost': False,
            'target_colab_endpoint': '',
            'target_colab_account': '',
        }

    first_occ = occupants[0]
    target_ep = str(first_occ.get('colab_endpoint') or '')
    target_acc = str(first_occ.get('colab_account') or '')
    occ_by_id = {o['id']: o for o in occupants}
    occ_names = '、'.join(o['title'] for o in occupants[:3])

    if mode == 'strict':
        raise Attention(f'该算力节点上已有服务「{occ_names}」，请先停止或改选其他节点。')

    if mode == 'cohost':
        if not assessment.get('can_cohost'):
            raise Attention(str(assessment.get('reason') or f'当前节点无法与「{occ_names}」同卡共存，请改选「原地换模」或更换节点。'))
        return {
            'action': 'cohost',
            'stop_service_ids': [],
            'keep_runtime': False,
            'allow_cohost': True,
            'target_colab_endpoint': target_ep,
            'target_colab_account': target_acc,
        }

    if mode == 'swap':
        if replace_services:
            stop_ids: list[str] = []
            for sid in replace_services:
                if sid not in occ_by_id:
                    raise Attention(f'要替换的服务 {sid} 当前未运行在该算力节点上。')
                if sid not in stop_ids:
                    stop_ids.append(sid)
            kept = [o for o in occupants if o['id'] not in stop_ids]
            if kept:
                if not assessment.get('supports_cohost') or any(o['kind'] != 'language' for o in kept):
                    raise Attention('该节点不支持保留其他服务并部分替换，请替换全部运行中服务。')
                total_v = float(assessment.get('total_vram_gib') or 0)
                kept_v = sum(float(o['vram_gib']) for o in kept)
                req_v = float(assessment.get('requested_vram_gib') or 0)
                headroom = float(assessment.get('safety_headroom_gib') or 1.5)
                if total_v > 0 and (total_v - kept_v - req_v - headroom) < 0:
                    raise Attention(
                        f'仅卸载所选服务后，剩余显存（~{max(0.0, total_v - kept_v):.1f}G）仍不足以与保留服务共存加载新模型（~{req_v:.1f}G）。'
                    )
            else:
                if not assessment.get('can_swap'):
                    raise Attention(str(assessment.get('reason') or '即使卸载旧模型，该卡总显存仍不足以放下新模型。'))
            first_stopped = occ_by_id[stop_ids[0]]
            return {
                'action': 'swap',
                'stop_service_ids': stop_ids,
                'keep_runtime': True,
                'allow_cohost': len(kept) > 0,
                'target_colab_endpoint': str(first_stopped.get('colab_endpoint') or target_ep),
                'target_colab_account': str(first_stopped.get('colab_account') or target_acc),
            }

        if not assessment.get('can_swap'):
            raise Attention(str(assessment.get('reason') or '即使卸载旧模型，该卡总显存仍不足以放下新模型。'))
        return {
            'action': 'swap',
            'stop_service_ids': [o['id'] for o in occupants],
            'keep_runtime': True,
            'allow_cohost': False,
            'target_colab_endpoint': target_ep,
            'target_colab_account': target_acc,
        }

    # mode == 'auto': safe co-host when VRAM comfortably fits; never silently kill existing models
    # except legacy Radeon single-GPU fallback when WebApp/VRAM cannot cohost.
    if assessment.get('can_cohost'):
        return {
            'action': 'cohost',
            'stop_service_ids': [],
            'keep_runtime': False,
            'allow_cohost': True,
            'target_colab_endpoint': target_ep,
            'target_colab_account': target_acc,
        }
    if machine == 'radeon' and assessment.get('can_swap'):
        return {
            'action': 'swap',
            'stop_service_ids': [o['id'] for o in occupants],
            'keep_runtime': True,
            'allow_cohost': False,
            'target_colab_endpoint': '',
            'target_colab_account': '',
        }
    raise Attention(
        str(assessment.get('reason') or f'该算力节点上已有服务「{occ_names}」，剩余显存不足以同卡共存，请选择「原地换模」或改选其他节点。')
    )


class RaceCoordinator:
    """Thread-safe coordinator for multi-GPU concurrent racing deployments with loser rollback & auto-fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._races: dict[str, dict[str, Any]] = {}

    def register_race(
        self,
        batch_id: str,
        *,
        win_on: str = 'gpu_acquired',
        auto_fallback: bool = True,
        candidate_indices: list[int] | None = None,
    ) -> dict[str, Any]:
        stage = str(win_on or 'gpu_acquired').strip().lower()
        if stage not in VALID_RACE_WIN_STAGES:
            raise Attention(f'不支持的竞速判定阶段：{stage}（可选 gpu_acquired / service_ready）。')
        indices = list(candidate_indices or [])
        with self._lock:
            entry = {
                'id': uuid.uuid4().hex[:16],
                'batch_id': batch_id,
                'mode': 'race',
                'win_on': stage,
                'auto_fallback': bool(auto_fallback),
                'state': 'racing',
                'candidate_indices': indices,
                'winner_index': None,
                'winner_machine': None,
                'winner_service': None,
                'failed_indices': [],
                'cancelled_by_race': [],
                'late_rollbacks': [],
                'started_at': time.time(),
                'won_at': None,
            }
            self._races[batch_id] = entry
            return self._public_copy(entry)

    def _public_copy(self, entry: dict[str, Any]) -> dict[str, Any]:
        return {
            'id': entry['id'],
            'mode': 'race',
            'win_on': entry['win_on'],
            'auto_fallback': entry['auto_fallback'],
            'state': entry['state'],
            'winner_index': entry['winner_index'],
            'winner_machine': entry['winner_machine'],
            'winner_service': entry['winner_service'],
            'failed_indices': list(entry['failed_indices']),
            'cancelled_by_race': list(entry['cancelled_by_race']),
            'late_rollbacks': list(entry['late_rollbacks']),
        }

    def snapshot(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._races.get(batch_id)
            return self._public_copy(entry) if entry else None

    def is_racing_batch(self, batch_id: str) -> bool:
        with self._lock:
            return batch_id in self._races

    def claim_gpu_acquired(
        self,
        batch_id: str,
        row_index: int,
        *,
        machine: str = '',
    ) -> dict[str, Any]:
        """Called as soon as a candidate acquires a GPU runtime (before or during model load)."""
        with self._lock:
            entry = self._races.get(batch_id)
            if not entry:
                return {'in_race': False, 'won': True, 'cancel_indices': [], 'should_rollback': False}
            if entry['win_on'] != 'gpu_acquired':
                # End-to-end speed race: acquiring GPU doesn't cancel siblings yet unless someone already became ready
                if entry['winner_index'] is not None and entry['winner_index'] != row_index:
                    return {
                        'in_race': True,
                        'won': False,
                        'already_won_by': entry['winner_index'],
                        'winner_machine': entry['winner_machine'],
                        'cancel_indices': [],
                        'should_rollback': True,
                        'race': self._public_copy(entry),
                    }
                return {'in_race': True, 'won': False, 'pending': True, 'cancel_indices': [], 'should_rollback': False, 'race': self._public_copy(entry)}

            if entry['winner_index'] is None:
                entry['winner_index'] = row_index
                entry['winner_machine'] = machine
                entry['state'] = 'won_gpu'
                entry['won_at'] = time.time()
                cancel_indices = [
                    i for i in entry['candidate_indices']
                    if i != row_index and i not in entry['failed_indices']
                ]
                for i in cancel_indices:
                    if i not in entry['cancelled_by_race']:
                        entry['cancelled_by_race'].append(i)
                return {
                    'in_race': True,
                    'won': True,
                    'already_won_by': None,
                    'winner_machine': machine,
                    'cancel_indices': cancel_indices,
                    'should_rollback': False,
                    'race': self._public_copy(entry),
                }

            if entry['winner_index'] == row_index:
                return {
                    'in_race': True,
                    'won': True,
                    'already_won_by': None,
                    'winner_machine': machine,
                    'cancel_indices': [],
                    'should_rollback': False,
                    'race': self._public_copy(entry),
                }

            return {
                'in_race': True,
                'won': False,
                'already_won_by': entry['winner_index'],
                'winner_machine': entry['winner_machine'],
                'cancel_indices': [],
                'should_rollback': True,
                'race': self._public_copy(entry),
            }

    def claim_service_ready(
        self,
        batch_id: str,
        row_index: int,
        *,
        service_id: str = '',
        machine: str = '',
    ) -> dict[str, Any]:
        """Called when a candidate passes service verification and becomes live."""
        with self._lock:
            entry = self._races.get(batch_id)
            if not entry:
                return {'in_race': False, 'won': True, 'cancel_indices': [], 'should_stop_self': False}
            if entry['winner_index'] is None or entry['winner_index'] == row_index:
                entry['winner_index'] = row_index
                entry['winner_machine'] = machine or entry['winner_machine']
                entry['winner_service'] = service_id
                entry['state'] = 'won'
                if entry['won_at'] is None:
                    entry['won_at'] = time.time()
                cancel_indices = [
                    i for i in entry['candidate_indices']
                    if i != row_index and i not in entry['failed_indices'] and i not in entry['cancelled_by_race']
                ]
                entry['cancelled_by_race'].extend(cancel_indices)
                return {
                    'in_race': True,
                    'won': True,
                    'already_won_by': None,
                    'winner_machine': entry['winner_machine'],
                    'cancel_indices': cancel_indices,
                    'should_stop_self': False,
                    'race': self._public_copy(entry),
                }
            # Another candidate already won -> this late-finishing service MUST be stopped & rolled back!
            return {
                'in_race': True,
                'won': False,
                'already_won_by': entry['winner_index'],
                'winner_machine': entry['winner_machine'],
                'cancel_indices': [],
                'should_stop_self': True,
                'race': self._public_copy(entry),
            }

    def record_late_rollback(self, batch_id: str, row_index: int, detail: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._races.get(batch_id)
            if not entry:
                return None
            entry['late_rollbacks'].append({'index': row_index, 'detail': detail, 'ts': time.time()})
            return self._public_copy(entry)

    def report_candidate_terminal(
        self,
        batch_id: str,
        row_index: int,
        *,
        failed: bool,
        cancelled: bool,
    ) -> dict[str, Any]:
        """Track candidate completion; auto-promote next candidate if a `gpu_acquired` winner fails."""
        with self._lock:
            entry = self._races.get(batch_id)
            if not entry:
                return {'in_race': False, 'fallback_index': None}
            if failed and row_index not in entry['failed_indices']:
                entry['failed_indices'].append(row_index)

            # Winner failed before becoming ready -> try automatic fallback to a cancelled-by-race sibling!
            if failed and entry['winner_index'] == row_index and entry['state'] != 'won':
                entry['winner_index'] = None
                entry['winner_machine'] = None
                entry['winner_service'] = None
                if entry['auto_fallback']:
                    fallback = next(
                        (
                            i for i in entry['candidate_indices']
                            if i not in entry['failed_indices'] and i != row_index
                        ),
                        None,
                    )
                    if fallback is not None:
                        entry['state'] = 'racing'
                        if fallback in entry['cancelled_by_race']:
                            entry['cancelled_by_race'].remove(fallback)
                        return {
                            'in_race': True,
                            'fallback_index': fallback,
                            'race': self._public_copy(entry),
                        }
                entry['state'] = 'failed'
                return {'in_race': True, 'fallback_index': None, 'race': self._public_copy(entry)}

            # Check if all candidates have now failed (no winner possible)
            if entry['winner_index'] is None:
                all_done = all(
                    i in entry['failed_indices'] or i in entry['cancelled_by_race']
                    for i in entry['candidate_indices']
                )
                if all_done:
                    entry['state'] = 'cancelled' if (cancelled and not entry['failed_indices']) else 'failed'
            return {'in_race': True, 'fallback_index': None, 'race': self._public_copy(entry)}
