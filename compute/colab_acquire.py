"""Control-plane / data-plane decoupled compute acquisition for AetherHub v0.4 (M3).

Implements the 3-tier acquisition flow:
- Tier 0 (Warm reuse): Force-scan online Colab runtimes -> adopt matching non-conflicting
  runtime with sliding idle & hard TTL lease -> return status="reused_warm".
- Tier 1 (Paid Colab control plane): Enforce allow_paid and anti-churn cooldown guards;
  when allow_paid=True and a strictly validated loopback cdp_url is supplied, probe CDP
  and poll list_runtimes to capture & adopt a newly connected endpoint; otherwise NEVER
  blind-hammer Colab CLI assign(), returning structured status="browser_acquire_required"
  guidance with colab_url and recommended_account.
- Tier 2 (Free pool & stable direct API): Local GPU / SSH / ModelScope / Radeon / Kaggle /
  Colab T4 return status="acquired" with target, provider, vram_gb, precision_tier, next_step.
"""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any
from urllib.parse import urlsplit

from compute import colab as compute_colab
from compute.colab_runtimes import ColabRuntimeRegistry
from compute.tier_scheduler import (
    _account_label,
    _colab_accel_spec,
    _is_excluded,
    _normalize_account_id,
    _normalize_str_list,
    _safe_float,
    is_paid_colab_accelerator,
    precision_tier_for_vram,
    rank_compute_candidates,
)
from gateway import Attention, session

ROOT = Path(__file__).resolve().parent.parent
COLAB_CREATE_URL = 'https://colab.research.google.com/#create=true'


def validate_cdp_url(raw: str | None) -> str:
    """Strictly validate an optional local Chrome DevTools Protocol URL (loopback only, anti-SSRF)."""
    text = str(raw or '').strip()
    if not text:
        return ''
    if any(ord(ch) < 32 for ch in text):
        raise Attention('安全限制：cdp_url 包含非法控制字符。')
    try:
        parsed = urlsplit(text)
    except ValueError as exc:
        raise Attention('安全限制：cdp_url 格式无效。') from exc
    scheme = (parsed.scheme or '').lower()
    if scheme not in {'http', 'https'}:
        raise Attention('安全限制：cdp_url 仅允许 http/https 本机回环地址（127.0.0.1 或 localhost）。')
    if parsed.username or parsed.password:
        raise Attention('安全限制：cdp_url 不允许包含用户凭据。')
    host = (parsed.hostname or '').strip().lower()
    if host not in {'127.0.0.1', 'localhost'}:
        raise Attention('安全限制：cdp_url 仅放行本机回环地址（127.0.0.1 或 localhost），禁止访问外部或内网地址。')
    try:
        port = parsed.port
    except ValueError as exc:
        raise Attention('安全限制：cdp_url 端口无效。') from exc
    if port is not None and not (1 <= port <= 65535):
        raise Attention('安全限制：cdp_url 端口超出有效范围（1-65535）。')
    netloc = f'{host}:{port}' if port else host
    return f'{scheme}://{netloc}'


def _probe_cdp_http(base_url: str) -> dict[str, Any]:
    """Probe a validated loopback CDP endpoint (/json/version and /json/list) without redirects."""
    clean_base = validate_cdp_url(base_url)
    if not clean_base:
        return {'ok': False, 'reason': 'empty_cdp_url'}
    try:
        with session() as client:
            ver_resp = client.get(
                f'{clean_base}/json/version',
                timeout=3.0,
                allow_redirects=False,
            )
            if ver_resp.status_code != 200:
                return {'ok': False, 'reason': f'http_{ver_resp.status_code}'}
            ver_data = ver_resp.json()
            if not isinstance(ver_data, dict):
                return {'ok': False, 'reason': 'invalid_version_json'}
            colab_tabs: list[dict[str, str]] = []
            try:
                list_resp = client.get(
                    f'{clean_base}/json/list',
                    timeout=3.0,
                    allow_redirects=False,
                )
                if list_resp.status_code == 200:
                    tabs = list_resp.json()
                    if isinstance(tabs, list):
                        for tab in tabs:
                            if not isinstance(tab, dict):
                                continue
                            tab_url = str(tab.get('url') or '')
                            if 'colab.research.google.com' in tab_url.lower():
                                colab_tabs.append({
                                    'id': str(tab.get('id') or ''),
                                    'title': str(tab.get('title') or ''),
                                    'url': tab_url[:200],
                                })
            except Exception:
                pass
            return {
                'ok': True,
                'browser': str(ver_data.get('Browser') or ''),
                'colab_tabs': colab_tabs,
            }
    except Exception as exc:
        return {'ok': False, 'reason': type(exc).__name__}


def _normalize_lease_for_response(lease: dict | None) -> dict | None:
    if not isinstance(lease, dict):
        return None
    out = dict(lease)
    if 'idle_release_sec' in out and 'sliding_idle_sec' not in out:
        out['sliding_idle_sec'] = out['idle_release_sec']
    if 'idle_remaining_sec' in out and 'sliding_idle_remaining_sec' not in out:
        out['sliding_idle_remaining_sec'] = out['idle_remaining_sec']
    if 'hard_remaining_sec' in out and 'hard_ttl_remaining_sec' not in out:
        out['hard_ttl_remaining_sec'] = out['hard_remaining_sec']
    return out


def _compact_candidates_checked(ranking: dict) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for cand in ranking.get('candidates') or []:
        items.append({
            'status': 'eligible',
            'target': cand.get('target', ''),
            'provider': cand.get('provider', ''),
            'kind': cand.get('kind', ''),
            'accelerator': cand.get('accelerator', ''),
            'account': cand.get('account', ''),
            'endpoint': cand.get('endpoint', ''),
            'vram_gb': int(cand.get('vram_gb') or 0),
            'ram_gb': int(cand.get('ram_gb') or 0),
            'score': cand.get('score', 0),
            'churn_risk': cand.get('churn_risk', 'normal'),
            'reason': cand.get('reason', ''),
        })
    for blk in ranking.get('blocked_reasons') or []:
        items.append({
            'status': 'blocked',
            'code': blk.get('code', ''),
            'target': blk.get('target', ''),
            'provider': blk.get('provider', ''),
            'accelerator': blk.get('accelerator', ''),
            'account': blk.get('account', ''),
            'detail': blk.get('detail', ''),
        })
    return items


def _build_response(
    *,
    ok: bool,
    status: str,
    target: str = '',
    provider: str = '',
    endpoint: str = '',
    account: str = '',
    accelerator: str = '',
    vram_gb: int = 0,
    ram_gb: int = 0,
    precision_tier: str = '',
    lease: dict | None = None,
    churn_risk: str = 'normal',
    candidates_checked: list[dict[str, Any]] | None = None,
    colab_url: str = '',
    recommended_account: str = '',
    next_step: str = '',
) -> dict[str, Any]:
    vram_int = max(0, int(round(_safe_float(vram_gb, 0.0))))
    ram_int = max(0, int(round(_safe_float(ram_gb, 0.0))))
    return {
        'ok': bool(ok),
        'status': str(status),
        'target': str(target or ''),
        'provider': str(provider or ''),
        'endpoint': str(endpoint or ''),
        'account': str(account or ''),
        'accelerator': str(accelerator or ''),
        'vram_gb': vram_int,
        'ram_gb': ram_int,
        'precision_tier': str(precision_tier or precision_tier_for_vram(vram_int)),
        'lease': _normalize_lease_for_response(lease),
        'churn_risk': str(churn_risk or 'normal'),
        'candidates_checked': list(candidates_checked or []),
        'colab_url': str(colab_url or ''),
        'recommended_account': str(recommended_account or ''),
        'next_step': str(next_step or ''),
    }


def _match_cdp_captured_runtime(
    runtimes: list[dict],
    *,
    known_endpoints: set[str],
    min_vram_gb: float,
    min_ram_gb: float,
    excluded_norm: set[str],
    req_account_id: str,
    req_project: str,
    min_ccu_floor: float,
) -> dict | None:
    """Select the first newly appeared (or matching unclaimed) runtime captured during CDP polling."""
    ranked: list[tuple[int, int, dict]] = []
    for rt in runtimes or []:
        if not isinstance(rt, dict):
            continue
        ep = str(rt.get('endpoint') or '').strip()
        acc_id = _normalize_account_id(str(rt.get('account') or '').strip())
        if not ep or not acc_id:
            continue
        if req_account_id and acc_id != req_account_id and _account_label(acc_id) != _account_label(req_account_id):
            continue
        lease = rt.get('lease') if isinstance(rt.get('lease'), dict) else None
        existing_owner = str((lease or {}).get('owner_project') or '').strip()
        if existing_owner and existing_owner != req_project:
            continue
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
        if _is_excluded(excluded_norm, accelerator=accel, base_accel=base_accel, provider=provider, target='colab'):
            continue
        if vram_gb < min_vram_gb:
            continue
        if min_ram_gb > 0 and ram_gb < min_ram_gb:
            continue
        bal = rt.get('ccu_balance')
        if is_paid and bal is not None and _safe_float(bal, 0.0) < min_ccu_floor:
            continue
        is_new = 1 if ep not in known_endpoints else 0
        if not is_new:
            continue
        ranked.append((is_new, vram_gb, {
            'runtime': rt,
            'endpoint': ep,
            'account': acc_id,
            'account_label': _account_label(acc_id),
            'accelerator': accel,
            'provider': provider,
            'vram_gb': vram_gb,
            'ram_gb': ram_gb,
        }))
    if not ranked:
        return None
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2]['endpoint']))
    return ranked[0][2]


def _free_tier_next_step(selected: dict) -> str:
    target = str(selected.get('target') or '')
    provider = str(selected.get('provider') or '')
    accel = str(selected.get('accelerator') or '')
    vram_gb = int(selected.get('vram_gb') or 0)
    tier = str(selected.get('precision_tier') or precision_tier_for_vram(vram_gb))
    if provider == 'local-gpu':
        return f'已命中本机 GPU（{accel}，{vram_gb}GB，precision_tier={tier}），可直接部署或本地运行任务。'
    if provider == 'ssh':
        return f'已命中自有 SSH 主机 {target}（{accel}，{vram_gb}GB，precision_tier={tier}），可直接提交云端/SSH 任务（target={target!r}）。'
    if provider == 'colab-t4':
        acc = selected.get('account_label') or ''
        hint = f'（账号 {acc}）' if acc else ''
        return f'已命中免费 Colab T4{hint}（{vram_gb}GB，precision_tier={tier}），可通过 aetherhub_deploy 或云端任务通道启动。'
    return (
        f'已命中免费云端算力 {target}（{accel}，{vram_gb}GB，precision_tier={tier}），'
        f'可直接调用 aetherhub_deploy(machine={target!r}) 或对应任务接口运行。'
    )


def acquire_compute(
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
    sliding_idle_minutes: float = 20,
    hard_ttl_minutes: float = 240,
    owner_project: str = '',
    account: str = '',
    cdp_url: str = '',
    ignore_churn_guard: bool = False,
    root: Path | str | None = None,
    ssh_machines: list[dict] | None = None,
    cdp_probe_fn=None,
    sleep_fn=None,
    cdp_poll_timeout_sec: float = 20.0,
    cdp_poll_interval_sec: float = 2.0,
) -> dict[str, Any]:
    """Acquire compute via Tier 0 (warm reuse) -> Tier 1 (paid Colab control plane) -> Tier 2 (free pool)."""
    cfg = config if isinstance(config, dict) else {}
    resolved_root = Path(root or cfg.get('workbench_root') or ROOT)

    # Always validate cdp_url upfront so SSRF attempts are rejected immediately regardless of tier.
    clean_cdp_url = validate_cdp_url(cdp_url)

    req_vram = max(0.0, _safe_float(min_vram_gb, 16.0))
    req_ram = max(0.0, _safe_float(min_ram_gb, 0.0))
    sliding_min = max(0.0, min(_safe_float(sliding_idle_minutes, 20.0), 720.0))
    hard_ttl_min = max(0.0, min(_safe_float(hard_ttl_minutes, 240.0), 720.0))
    clean_project = str(owner_project or '').strip()[:80]
    req_account_id = _normalize_account_id(account)
    excluded_norm = {item.upper() for item in _normalize_str_list(exclude_accelerators)}
    opts = compute_colab.colab_settings(cfg)
    min_ccu_floor = float(opts.get('min_ccu_floor', 2.0))

    # Instantiate registry lazily if caller didn't pass one (standalone CLI fallback).
    active_registry = registry
    if active_registry is None:
        try:
            active_registry = ColabRuntimeRegistry(cfg, root=resolved_root)
        except Exception:
            active_registry = None

    # Tier 0 discovery: force-scan online Colab runtimes (gracefully degrade when colab_cli absent).
    warm_scan: dict[str, Any] = {'runtimes': [], 'accounts_scanned': [], 'account_churn': {}}
    if active_registry is not None and hasattr(active_registry, 'list_runtimes'):
        try:
            scanned = active_registry.list_runtimes(force=True)
            if isinstance(scanned, dict):
                warm_scan = scanned
        except Exception:
            warm_scan = {'runtimes': [], 'accounts_scanned': [], 'account_churn': {}}

    known_endpoints = {
        str(rt.get('endpoint') or '').strip()
        for rt in (warm_scan.get('runtimes') or [])
        if isinstance(rt, dict) and str(rt.get('endpoint') or '').strip()
    }

    ranking = rank_compute_candidates(
        cfg,
        registry=active_registry,
        compute_status=compute_status,
        min_vram_gb=req_vram,
        min_ram_gb=req_ram,
        prefer_warm=bool(prefer_warm),
        allow_paid=bool(allow_paid),
        exclude_accelerators=exclude_accelerators,
        ladder=ladder,
        account=account,
        ignore_churn_guard=bool(ignore_churn_guard),
        owner_project=clean_project,
        warm_runtimes=warm_scan,
        ssh_machines=ssh_machines,
        root=resolved_root,
    )
    checked = _compact_candidates_checked(ranking)
    selected = ranking.get('selected')
    blocked = ranking.get('blocked_reasons') or []

    # No eligible candidate -> diagnose exact block reason (paid_blocked / cooldown_blocked / unavailable).
    if selected is None:
        paid_blocks = [b for b in blocked if b.get('code') == 'paid_blocked']
        if paid_blocks:
            first_pb = paid_blocks[0]
            rec_acc = str(first_pb.get('account_label') or _account_label(first_pb.get('account', '')) or '')
            return _build_response(
                ok=False,
                status='paid_blocked',
                target='colab',
                provider='colab-a100',
                account=str(first_pb.get('account') or ''),
                accelerator=str(first_pb.get('accelerator') or ''),
                vram_gb=int(first_pb.get('vram_gb') or 0),
                churn_risk='normal',
                candidates_checked=checked,
                colab_url='',
                recommended_account=rec_acc,
                next_step=(
                    '当前仅 Colab Pro+ 付费高显存卡满足约束，已按默认免费优先策略拦截。'
                    '如需启用付费卡，请在宿主机授权并显式传入 allow_paid=True'
                    '（MCP 需设置 AETHERHUB_MCP_ALLOW_PAID=1，CLI 使用 --allow-paid）。'
                ),
            )

        cooldown_blocks = [b for b in blocked if b.get('code') == 'cooldown_blocked']
        if cooldown_blocks:
            shortest = min(
                cooldown_blocks,
                key=lambda b: int(b.get('cooldown_remaining_sec') or 0),
            )
            rem_sec = int(shortest.get('cooldown_remaining_sec') or 0)
            rec_acc = str(shortest.get('account_label') or _account_label(shortest.get('account', '')) or '')
            return _build_response(
                ok=False,
                status='cooldown_blocked',
                target='colab',
                provider='colab-a100',
                account=str(shortest.get('account') or ''),
                churn_risk='cooldown',
                candidates_checked=checked,
                colab_url='',
                recommended_account=rec_acc,
                next_step=(
                    f'可用 Colab 付费账号均处于 30 分钟防降级冷却期（最短剩余约 {max(1, (rem_sec + 59) // 60)} 分钟），'
                    '为避免触发 Colab T4 小黑屋已自动熔断；请等待冷却结束、优先复用在线热机，'
                    '或仅在明确知晓风险后传入 ignore_churn_guard=True。'
                ),
            )

        ccu_blocks = [b for b in blocked if b.get('code') == 'ccu_floor_blocked']
        if ccu_blocks:
            first_cb = ccu_blocks[0]
            return _build_response(
                ok=False,
                status='unavailable',
                target='colab',
                provider='colab-a100',
                account=str(first_cb.get('account') or ''),
                churn_risk='normal',
                candidates_checked=checked,
                recommended_account=str(first_cb.get('account_label') or ''),
                next_step=(
                    f'所有候选 Colab 付费账号余额低于安全底线 min_ccu_floor={min_ccu_floor:.2f} CCU，'
                    '已自动停止调度；请充值 CCU、降低 min_vram_gb 切回免费池，或在设置中调整 min_ccu_floor。'
                ),
            )

        conflict_blocks = [b for b in blocked if b.get('code') == 'owner_project_conflict']
        if conflict_blocks:
            owners = ', '.join(sorted({str(b.get('owner_project') or '') for b in conflict_blocks if b.get('owner_project')}))
            return _build_response(
                ok=False,
                status='unavailable',
                candidates_checked=checked,
                next_step=(
                    f'在线热机已被其他互斥项目（{owners}）独占且无其他满足 min_vram_gb={int(req_vram)}GB 的候选算力；'
                    '请传入匹配的 owner_project、等待释放或启用其他平台/账号。'
                ),
            )

        return _build_response(
            ok=False,
            status='unavailable',
            candidates_checked=checked,
            next_step=(
                f'当前无满足 min_vram_gb={int(req_vram)}GB / min_ram_gb={int(req_ram)}GB 的可用算力；'
                '可先运行 aetherhub_auth_flow(action="discover") 点亮更多免费云卡，或放宽约束条件。'
            ),
        )

    # Tier 0: Warm online Colab runtime reuse (adopt + refresh sliding idle & hard TTL lease).
    if selected.get('kind') == 'warm':
        if active_registry is None or not hasattr(active_registry, 'adopt_runtime'):
            raise Attention('Colab 运行时管理器未初始化，无法接管热机租约。')
        adopted = active_registry.adopt_runtime(
            account=selected['account'],
            endpoint=selected['endpoint'],
            owner_project=clean_project,
            sliding_idle_minutes=sliding_min,
            hard_ttl_minutes=hard_ttl_min,
            auto_unassign=True,
        )
        lease_obj = adopted.get('lease') if isinstance(adopted, dict) else None
        churn_risk = str(((adopted.get('churn') or {}).get('risk')) if isinstance(adopted, dict) else selected.get('churn_risk') or 'normal')
        return _build_response(
            ok=True,
            status='reused_warm',
            target='colab',
            provider=selected['provider'],
            endpoint=selected['endpoint'],
            account=selected['account'],
            accelerator=selected['accelerator'],
            vram_gb=selected['vram_gb'],
            ram_gb=selected['ram_gb'],
            precision_tier=selected['precision_tier'],
            lease=lease_obj,
            churn_risk=churn_risk,
            candidates_checked=checked,
            colab_url='',
            recommended_account=selected.get('account_label', ''),
            next_step=(
                f"已 0 秒复用在线热机 {selected['accelerator']}（{selected['endpoint']}，账号 {selected.get('account_label', '')}），"
                f"并刷新滑动空闲 {int(round(sliding_min))}m / 硬上限 {int(round(hard_ttl_min))}m 租约；"
                f"可直接提交任务（target='colab', endpoint='{selected['endpoint']}'）。"
            ),
        )

    # Tier 1: Paid Colab control plane (optional loopback CDP capture -> adopt; never blind-hammer CLI).
    if selected.get('kind') == 'paid_colab':
        if not allow_paid:
            return _build_response(
                ok=False,
                status='paid_blocked',
                target='colab',
                provider='colab-a100',
                account=selected.get('account', ''),
                accelerator=selected.get('accelerator', ''),
                vram_gb=selected.get('vram_gb', 0),
                ram_gb=selected.get('ram_gb', 0),
                precision_tier=selected.get('precision_tier', ''),
                churn_risk=selected.get('churn_risk', 'normal'),
                candidates_checked=checked,
                recommended_account=selected.get('account_label', ''),
                next_step='默认免费优先策略已拦截 Colab Pro+ 付费卡；请显式传入 allow_paid=True 开启。',
            )

        rec_account_id = str(selected.get('account') or '')
        rec_account_label = str(selected.get('account_label') or _account_label(rec_account_id))
        cdp_note = ''

        if clean_cdp_url:
            probe_fn = cdp_probe_fn or _probe_cdp_http
            probe_res = probe_fn(clean_cdp_url)
            if isinstance(probe_res, dict) and probe_res.get('ok'):
                sleeper = sleep_fn or time.sleep
                poll_timeout = max(0.0, float(cdp_poll_timeout_sec))
                poll_interval = max(0.05, float(cdp_poll_interval_sec))
                deadline = time.monotonic() + poll_timeout
                attempt = 0
                captured: dict | None = None
                while True:
                    attempt += 1
                    polled_scan: dict[str, Any] = {}
                    if active_registry is not None and hasattr(active_registry, 'list_runtimes'):
                        try:
                            polled_scan = active_registry.list_runtimes(force=True) or {}
                        except Exception:
                            polled_scan = {}
                    captured = _match_cdp_captured_runtime(
                        polled_scan.get('runtimes') or [],
                        known_endpoints=known_endpoints,
                        min_vram_gb=req_vram,
                        min_ram_gb=req_ram,
                        excluded_norm=excluded_norm,
                        req_account_id=req_account_id,
                        req_project=clean_project,
                        min_ccu_floor=min_ccu_floor,
                    )
                    if captured is not None:
                        break
                    if time.monotonic() >= deadline or attempt >= 30:
                        break
                    sleeper(poll_interval)

                if captured is not None and active_registry is not None and hasattr(active_registry, 'adopt_runtime'):
                    adopted = active_registry.adopt_runtime(
                        account=captured['account'],
                        endpoint=captured['endpoint'],
                        owner_project=clean_project,
                        sliding_idle_minutes=sliding_min,
                        hard_ttl_minutes=hard_ttl_min,
                        auto_unassign=True,
                    )
                    lease_obj = adopted.get('lease') if isinstance(adopted, dict) else None
                    churn_risk = str(((adopted.get('churn') or {}).get('risk')) if isinstance(adopted, dict) else 'normal')
                    return _build_response(
                        ok=True,
                        status='acquired',
                        target='colab',
                        provider=captured['provider'],
                        endpoint=captured['endpoint'],
                        account=captured['account'],
                        accelerator=captured['accelerator'],
                        vram_gb=captured['vram_gb'],
                        ram_gb=captured['ram_gb'],
                        precision_tier=precision_tier_for_vram(captured['vram_gb']),
                        lease=lease_obj,
                        churn_risk=churn_risk,
                        candidates_checked=checked,
                        colab_url='',
                        recommended_account=captured['account_label'],
                        next_step=(
                            f"已通过本机 CDP 捕获并接管 Colab {captured['accelerator']}（{captured['endpoint']}），"
                            f"租约已配置（空闲 {int(round(sliding_min))}m / 硬上限 {int(round(hard_ttl_min))}m），"
                            '后续执行与释放已完全脱离浏览器由数据面接管。'
                        ),
                    )
                cdp_note = f'已探测到本机 CDP（{clean_cdp_url}），但轮询未捕获到新连接的满足条件 GPU；'
            else:
                reason = str((probe_res or {}).get('reason') or 'unreachable') if isinstance(probe_res, dict) else 'unreachable'
                cdp_note = f'本机 CDP（{clean_cdp_url}）不可达（{reason}），已避免盲刷 CLI；'

        return _build_response(
            ok=False,
            status='browser_acquire_required',
            target='colab',
            provider='colab-a100',
            endpoint='',
            account=rec_account_id,
            accelerator=selected['accelerator'],
            vram_gb=selected['vram_gb'],
            ram_gb=selected['ram_gb'],
            precision_tier=selected['precision_tier'],
            lease=None,
            churn_risk=selected.get('churn_risk', 'normal'),
            candidates_checked=checked,
            colab_url=COLAB_CREATE_URL,
            recommended_account=rec_account_label,
            next_step=(
                f"{cdp_note}请使用推荐账号 {rec_account_label or 'Pro+ 账号'} 在浏览器打开 {COLAB_CREATE_URL} "
                f"并连接 {selected['accelerator']}（{selected['vram_gb']}GB），连接后调用 "
                f"aetherhub_colab_runtimes(action='adopt', account='{rec_account_label}') 或重新执行 acquire 接管进入数据面。"
            ),
        )

    # Tier 2: Free cloud pool, local GPU, or self-hosted SSH host.
    return _build_response(
        ok=True,
        status='acquired',
        target=selected['target'],
        provider=selected['provider'],
        endpoint='',
        account=selected.get('account', ''),
        accelerator=selected['accelerator'],
        vram_gb=selected['vram_gb'],
        ram_gb=selected['ram_gb'],
        precision_tier=selected['precision_tier'],
        lease=None,
        churn_risk=selected.get('churn_risk', 'normal'),
        candidates_checked=checked,
        colab_url='',
        recommended_account=selected.get('account_label', ''),
        next_step=_free_tier_next_step(selected),
    )
