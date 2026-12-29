"""REST API routes for Colab runtime discovery/adoption/leases/unassign, compute acquire, and detached cloud tasks."""
import asyncio

from aiohttp import web

from compute.colab_acquire import acquire_compute
from compute.tier_scheduler import _account_label, _normalize_account_id
from gateway import Attention


def _format_lease_for_api(lease: dict) -> dict:
    idle_rem = lease.get('idle_remaining_sec')
    hard_rem = lease.get('hard_remaining_sec')
    fixed_rem = lease.get('remaining_sec')
    idle_val = int(round(float(idle_rem))) if isinstance(idle_rem, (int, float)) else None
    hard_val = int(round(float(hard_rem))) if isinstance(hard_rem, (int, float)) else None
    fixed_val = int(round(float(fixed_rem))) if isinstance(fixed_rem, (int, float)) else None
    candidates = [v for v in (fixed_val, idle_val, hard_val) if v is not None]
    expires_in = min(candidates) if candidates else None
    account = str(lease.get('account') or '')
    return {
        'endpoint': str(lease.get('endpoint') or ''),
        'account': account,
        'account_label': str(lease.get('account_label') or _account_label(account)),
        'accelerator': str(lease.get('accelerator') or 'GPU'),
        'label': str(lease.get('label') or ''),
        'owner_project': str(lease.get('owner_project') or ''),
        'lease_policy': str(lease.get('lease_policy') or 'standard'),
        'sliding_idle_remaining_sec': idle_val,
        'hard_ttl_remaining_sec': hard_val,
        'expires_in_sec': expires_in,
        'auto_unassign': bool(lease.get('auto_unassign', True)),
    }


def _collect_local_leases_and_churn(ctx) -> dict:
    """Zero-blocking local-only read of active Colab leases and per-account churn status."""
    registry = ctx.colab_registry
    if registry is None:
        return {'ok': True, 'leases': [], 'churn_by_account': {}}

    raw_leases = registry.leases_snapshot() or []
    leases = [_format_lease_for_api(item) for item in raw_leases if isinstance(item, dict)]

    # Gather known account identifiers strictly from local in-memory state (0 subprocess, 0 network).
    account_ids: list[str] = []
    seen: set[str] = set()

    def _add_acc(raw_acc) -> None:
        norm = _normalize_account_id(str(raw_acc or '').strip())
        if norm and norm not in seen:
            seen.add(norm)
            account_ids.append(norm)

    for item in raw_leases:
        if isinstance(item, dict):
            _add_acc(item.get('account'))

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
                _add_acc(ev.get('account'))
        if isinstance(scan_cache, dict):
            for acc in scan_cache.get('accounts_scanned') or []:
                _add_acc(acc)
    except Exception:
        pass

    platforms = getattr(ctx.compute, 'platforms', None) if ctx.compute is not None else None
    if isinstance(platforms, dict):
        for plat_key in ('colab-a100', 'colab-t4'):
            snap = platforms.get(plat_key)
            if isinstance(snap, dict) and isinstance(snap.get('accounts'), list):
                for acc in snap['accounts']:
                    if isinstance(acc, dict):
                        _add_acc(acc.get('id') or acc.get('account') or acc.get('label'))

    churn_by_account: dict[str, dict] = {}
    for acc_id in account_ids:
        info = registry.account_churn_status(acc_id)
        churn_by_account[acc_id] = {
            'account': info.get('account', acc_id),
            'account_label': info.get('account_label', _account_label(acc_id)),
            'churn_risk': str(info.get('risk') or 'normal'),
            'cooldown_remaining_sec': int(round(max(0.0, float(info.get('cooldown_remaining_sec') or 0.0)))),
            'recent_cycles': int(info.get('cycles_30m') or 0),
            'warning': str(info.get('warning') or ''),
        }

    return {
        'ok': True,
        'leases': leases,
        'churn_by_account': churn_by_account,
    }


def register(app, ctx):
    async def colab_runtimes_list(request):
        if ctx.colab_registry is None:
            raise Attention('Colab 运行时管理器未初始化。')
        force = request.query.get('refresh') == '1'
        res = await asyncio.to_thread(ctx.colab_registry.list_runtimes, force=force)
        return web.json_response(res)

    async def colab_leases_list(request):
        return web.json_response(_collect_local_leases_and_churn(ctx))

    async def compute_acquire(request):
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')

        def _parse_num(key, default, cast):
            raw = body.get(key)
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                return default
            try:
                return cast(raw)
            except (TypeError, ValueError) as exc:
                raise Attention(f'参数 {key} 格式无效。') from exc

        min_vram_gb = max(0, _parse_num('min_vram_gb', 16, int))
        min_ram_gb = max(0, _parse_num('min_ram_gb', 0, int))
        sliding_idle_minutes = max(0.0, _parse_num('sliding_idle_minutes', 20.0, float))
        hard_ttl_minutes = max(0.0, _parse_num('hard_ttl_minutes', 120.0, float))

        platforms = {}
        if ctx.compute is not None and isinstance(getattr(ctx.compute, 'platforms', None), dict):
            platforms = {k: dict(v) for k, v in ctx.compute.platforms.items() if isinstance(v, dict)}
        if 'local-gpu' not in platforms and callable(getattr(ctx, 'refresh_local', None)):
            try:
                local_snap = await ctx.refresh_local(force=False)
                if isinstance(local_snap, dict):
                    platforms['local-gpu'] = dict(local_snap)
            except Exception:
                pass
        ssh_machines = []
        if ctx.delivery is not None:
            try:
                snap = ctx.delivery.snapshot()
                if isinstance(snap, dict) and isinstance(snap.get('machines'), list):
                    ssh_machines = list(snap['machines'])
            except Exception:
                pass

        status_bundle = {'platforms': platforms, 'ssh_machines': ssh_machines}
        res = await asyncio.to_thread(
            acquire_compute,
            ctx.config,
            registry=ctx.colab_registry,
            compute_status=status_bundle,
            min_vram_gb=min_vram_gb,
            min_ram_gb=min_ram_gb,
            prefer_warm=body.get('prefer_warm', True) is not False,
            allow_paid=bool(body.get('allow_paid', False)),
            exclude_accelerators=body.get('exclude_accelerators'),
            ladder=body.get('ladder'),
            sliding_idle_minutes=sliding_idle_minutes,
            hard_ttl_minutes=hard_ttl_minutes,
            owner_project=str(body.get('owner_project') or ''),
            account=str(body.get('account') or ''),
            cdp_url=str(body.get('cdp_url') or ''),
            ignore_churn_guard=bool(body.get('ignore_churn_guard', False)),
            root=ctx.root,
        )
        return web.json_response(res)

    async def colab_runtime_adopt(request):
        if ctx.colab_registry is None:
            raise Attention('Colab 运行时管理器未初始化。')
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        idle_raw = body.get('idle_release_sec')
        idle_val = int(idle_raw) if idle_raw is not None and str(idle_raw).strip() != '' else None
        sliding_raw = body.get('sliding_idle_minutes')
        sliding_val = float(sliding_raw) if sliding_raw is not None and str(sliding_raw).strip() != '' else None
        hard_raw = body.get('hard_ttl_minutes')
        hard_val = float(hard_raw) if hard_raw is not None and str(hard_raw).strip() != '' else None
        res = await asyncio.to_thread(
            ctx.colab_registry.adopt_runtime,
            account=str(body.get('account') or ''),
            endpoint=str(body.get('endpoint') or ''),
            label=str(body.get('label') or ''),
            owner_project=str(body.get('owner_project') or ''),
            reserve_minutes=float(body.get('reserve_minutes') or 0),
            idle_release_sec=idle_val,
            sliding_idle_minutes=sliding_val,
            hard_ttl_minutes=hard_val,
            auto_unassign=body.get('auto_unassign', True) is not False,
        )
        return web.json_response(res)

    async def colab_runtime_unassign(request):
        if ctx.colab_registry is None:
            raise Attention('Colab 运行时管理器未初始化。')
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        res = await asyncio.to_thread(
            ctx.colab_registry.unassign_runtime,
            account=str(body.get('account') or ''),
            endpoint=str(body.get('endpoint') or ''),
            reason=str(body.get('reason') or 'manual').strip() or 'manual',
        )
        return web.json_response(res)

    async def colab_runtime_lease_update(request):
        if ctx.colab_registry is None:
            raise Attention('Colab 运行时管理器未初始化。')
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        raw_auto = body.get('auto_unassign')
        if raw_auto is not None and not isinstance(raw_auto, bool):
            raise Attention('参数 auto_unassign 必须为布尔值（true/false）。')
        ext_raw = body.get('extend_minutes')
        ext_val = float(ext_raw) if ext_raw is not None and str(ext_raw).strip() != '' else None
        ext_hard_raw = body.get('extend_hard_minutes')
        ext_hard_val = float(ext_hard_raw) if ext_hard_raw is not None and str(ext_hard_raw).strip() != '' else None
        sliding_raw = body.get('sliding_idle_minutes')
        sliding_val = float(sliding_raw) if sliding_raw is not None and str(sliding_raw).strip() != '' else None
        res = await asyncio.to_thread(
            ctx.colab_registry.update_lease,
            str(body.get('endpoint') or ''),
            auto_unassign=raw_auto,
            extend_minutes=ext_val,
            extend_hard_minutes=ext_hard_val,
            sliding_idle_minutes=sliding_val,
        )
        return web.json_response(res)

    async def cloud_tasks_list(request):
        if ctx.cloud_tasks is None:
            raise Attention('云端后台任务管理器未初始化。')
        try:
            limit = int(request.query.get('limit') or 20)
        except ValueError:
            limit = 20
        tasks = await asyncio.to_thread(ctx.cloud_tasks.list_tasks, limit=limit)
        return web.json_response({'ok': True, 'tasks': tasks})

    async def cloud_tasks_submit(request):
        if ctx.cloud_tasks is None:
            raise Attention('云端后台任务管理器未初始化。')
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        sliding_raw = body.get('sliding_idle_minutes')
        sliding_val = float(sliding_raw) if sliding_raw is not None and str(sliding_raw).strip() != '' else None
        hard_raw = body.get('hard_ttl_minutes')
        hard_val = float(hard_raw) if hard_raw is not None and str(hard_raw).strip() != '' else None
        res = await asyncio.to_thread(
            ctx.cloud_tasks.submit_task,
            target=str(body.get('target') or 'colab'),
            command=str(body.get('command') or ''),
            script=str(body.get('script') or ''),
            downloads=body.get('downloads'),
            workdir=str(body.get('workdir') or ''),
            account=str(body.get('account') or ''),
            endpoint=str(body.get('endpoint') or ''),
            label=str(body.get('label') or ''),
            use_drive_cache=body.get('use_drive_cache', True) is not False,
            env=body.get('env') if isinstance(body.get('env'), dict) else None,
            inject_tokens=body.get('inject_tokens') if isinstance(body.get('inject_tokens'), list) else None,
            artifact_dir=str(body.get('artifact_dir') or ''),
            artifact_glob=str(body.get('artifact_glob') or '*'),
            local_pull_dir=str(body.get('local_pull_dir') or ''),
            reserve_minutes_after=float(body.get('reserve_minutes_after') or 0),
            sliding_idle_minutes=sliding_val,
            hard_ttl_minutes=hard_val,
        )
        return web.json_response(res)

    async def cloud_task_pull(request):
        if ctx.cloud_tasks is None:
            raise Attention('云端后台任务管理器未初始化。')
        task_id = request.match_info['task_id']
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        res = await asyncio.to_thread(
            ctx.cloud_tasks.pull_artifacts,
            task_id,
            dest_dir=str(body.get('dest_dir') or ''),
            refresh=body.get('refresh', True) is not False,
        )
        return web.json_response(res)

    async def cloud_task_status(request):
        if ctx.cloud_tasks is None:
            raise Attention('云端后台任务管理器未初始化。')
        task_id = request.match_info['task_id']
        try:
            tail = int(request.query.get('tail') or 40)
        except ValueError:
            tail = 40
        refresh = request.query.get('refresh') != '0'
        res = await asyncio.to_thread(ctx.cloud_tasks.poll_task, task_id, tail_lines=tail, refresh=refresh)
        return web.json_response(res)

    async def cloud_task_cancel(request):
        if ctx.cloud_tasks is None:
            raise Attention('云端后台任务管理器未初始化。')
        task_id = request.match_info['task_id']
        res = await asyncio.to_thread(ctx.cloud_tasks.cancel_task, task_id)
        return web.json_response(res)

    async def colab_queue_status(request):
        if ctx.colab_queue is None:
            raise Attention('Colab 抢卡队列管理器未初始化。')
        return web.json_response({'ok': True, 'queue': ctx.colab_queue.status()})

    async def colab_queue_start(request):
        if ctx.colab_queue is None:
            raise Attention('Colab 抢卡队列管理器未初始化。')
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        raw_allow_paid = body.get('allow_paid', False)
        if not isinstance(raw_allow_paid, bool):
            raise Attention('参数 allow_paid 必须为布尔值（true/false）。')
        raw_prefer_warm = body.get('prefer_warm', True)
        if not isinstance(raw_prefer_warm, bool):
            raise Attention('参数 prefer_warm 必须为布尔值（true/false）。')
        raw_auto_unassign = body.get('auto_unassign', True)
        if not isinstance(raw_auto_unassign, bool):
            raise Attention('参数 auto_unassign 必须为布尔值（true/false）。')
        res = await asyncio.to_thread(
            ctx.colab_queue.start,
            gpu_order=body.get('gpu_order'),
            account=str(body.get('account') or ''),
            shape=str(body.get('shape') or 'HIGH_RAM'),
            interval_sec=body.get('interval_sec', 45),
            max_minutes=body.get('max_minutes', 30),
            allow_paid=raw_allow_paid,
            prefer_warm=raw_prefer_warm,
            warm_policy=body.get('warm_policy'),
            auto_unassign=raw_auto_unassign,
            min_vram_gb=body.get('min_vram_gb', 0),
            sliding_idle_minutes=body.get('sliding_idle_minutes', 30.0),
            hard_ttl_minutes=body.get('hard_ttl_minutes', 240.0),
            label=str(body.get('label') or ''),
        )
        return web.json_response({'ok': True, 'queue': res})

    async def colab_queue_stop(request):
        if ctx.colab_queue is None:
            raise Attention('Colab 抢卡队列管理器未初始化。')
        res = await asyncio.to_thread(ctx.colab_queue.stop)
        return web.json_response({'ok': True, 'queue': res})

    app.router.add_get('/api/colab/runtimes', colab_runtimes_list)
    app.router.add_get('/api/colab/leases', colab_leases_list)
    app.router.add_post('/api/colab/runtimes/adopt', colab_runtime_adopt)
    app.router.add_post('/api/colab/runtimes/lease', colab_runtime_lease_update)
    app.router.add_post('/api/colab/runtimes/unassign', colab_runtime_unassign)
    app.router.add_get('/api/colab/queue', colab_queue_status)
    app.router.add_post('/api/colab/queue/start', colab_queue_start)
    app.router.add_post('/api/colab/queue/stop', colab_queue_stop)
    app.router.add_post('/api/compute/acquire', compute_acquire)
    app.router.add_get('/api/cloud/tasks', cloud_tasks_list)
    app.router.add_post('/api/cloud/tasks', cloud_tasks_submit)
    app.router.add_get('/api/cloud/tasks/{task_id}', cloud_task_status)
    app.router.add_post('/api/cloud/tasks/{task_id}/pull', cloud_task_pull)
    app.router.add_post('/api/cloud/tasks/{task_id}/cancel', cloud_task_cancel)
