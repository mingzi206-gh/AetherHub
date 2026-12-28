"""Deployment lifecycle, service control, gateway credentials, and job history routes."""
import asyncio
import re

from aiohttp import web

from gateway import Attention


def register(app, ctx):
    async def deploy_submit(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        result = await asyncio.to_thread(ctx.delivery.submit, body)
        return web.json_response(result)

    async def deploy_race(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        result = await asyncio.to_thread(ctx.delivery.submit_race, body)
        return web.json_response(result)

    async def deploy_placement_check(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        platforms_snap = getattr(ctx.compute, 'platforms', None) if ctx.compute is not None else None
        result = await asyncio.to_thread(
            ctx.delivery.assess_placement,
            body,
            platforms=platforms_snap.copy() if isinstance(platforms_snap, dict) else None,
        )
        return web.json_response(result)

    async def service_swap(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        result = await asyncio.to_thread(ctx.delivery.swap_service, body)
        return web.json_response(result)

    async def deploy_retry(request):
        body = await request.json()
        result = await asyncio.to_thread(ctx.delivery.start_row, body.get('id'), body.get('index'))
        return web.json_response(result)

    async def deploy_withdraw(request):
        body = await request.json()
        result = await asyncio.to_thread(ctx.delivery.withdraw, body.get('id'), body.get('index'))
        return web.json_response(result)

    async def deploy_dismiss(request):
        body = await request.json()
        result = await asyncio.to_thread(ctx.delivery.dismiss, body.get('id'), body.get('index'))
        return web.json_response(result)

    async def webapp_adopt(request):
        body = await request.json() if request.can_read_body else {}
        model_id = body.get('model', 'radeon-pih3') if isinstance(body, dict) else 'radeon-pih3'
        result = await asyncio.to_thread(ctx.delivery.adopt_webapp, model_id)
        return web.json_response(result)

    async def service_connection(request):
        body = await request.json()
        return web.json_response(ctx.delivery.credentials(body.get('id')))

    async def service_stop(request):
        body = await request.json()
        service_id = body.get('id')
        keep_runtime = bool(body.get('keep_runtime', False)) if isinstance(body, dict) else False
        with ctx.manager.lock, ctx.delivery.lock:
            service = ctx.delivery.data['services'].get(service_id)
            if not service or service.get('status') != 'ready':
                raise Attention('该服务当前未处于运行状态。')
            row = ctx.delivery.find_service_row(service_id)
            has_self_meta = isinstance(service.get('selection'), dict) or service.get('kind') in {'webapp', 'image'}
            if row is None and service.get('machine') != 'local-gpu' and not has_self_meta:
                raise Attention('缺少该服务的部署记录，无法确认停机范围。')
            devices = row['devices'] if row else service.get('devices', [])
            deployment_meta = {
                'model': row['title'] if row else service.get('title', service_id),
                'platform': row['machine_name'] if row else service.get('machine', ''),
            }
            result = ctx.manager.start(
                'release_stop',
                {
                    'service': service['id'],
                    'devices': devices,
                    'deployment': deployment_meta,
                    **({'keep_runtime': True} if keep_runtime else {}),
                },
                target=service['machine'],
            )
        return web.json_response(result)

    async def service_dismiss(request):
        body = await request.json()
        service_id = body.get('id') if isinstance(body, dict) else None
        result = await asyncio.to_thread(ctx.delivery.dismiss_service, service_id)
        return web.json_response(result)

    async def gateway_key(request):
        return web.json_response(ctx.delivery.gateway_credentials())

    async def gateway_rotate(request):
        return web.json_response(ctx.delivery.rotate_gateway_key())

    async def gateway_alias_set(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        result = await asyncio.to_thread(ctx.delivery.set_alias, body.get('alias'), body.get('target'))
        return web.json_response(result)

    async def gateway_alias_delete(request):
        alias = request.match_info.get('alias', '')
        result = await asyncio.to_thread(ctx.delivery.delete_alias, alias)
        return web.json_response(result)

    async def gateway_settings_get(request):
        return web.json_response({'settings': ctx.delivery.get_gateway_settings()})

    async def gateway_settings_set(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        settings = await asyncio.to_thread(ctx.delivery.set_gateway_settings, body)
        return web.json_response({'settings': settings})

    async def gateway_handover_get(request):
        snap = ctx.guardian.snapshot(health_services=(ctx.health or {}).get('services')) if ctx.guardian else {'policies': {}, 'active_handovers': {}, 'services': {}, 'events': []}
        return web.json_response(snap)

    async def gateway_handover_set(request):
        body = await request.json()
        if not isinstance(body, dict) or ctx.guardian is None:
            raise Attention('请求格式有误。')
        alias = body.get('alias')
        result = await asyncio.to_thread(ctx.guardian.validate_and_save_policy, alias, body)
        return web.json_response(result)

    async def gateway_handover_delete(request):
        alias = request.match_info.get('alias', '')
        if ctx.guardian is None:
            raise Attention('生命周期守护未启用。')
        result = await asyncio.to_thread(ctx.guardian.delete_policy, alias)
        return web.json_response(result)

    async def gateway_handover_tick(request):
        body = await request.json() if request.can_read_body else {}
        now_override = body.get('now') if isinstance(body, dict) and isinstance(body.get('now'), (int, float)) else None
        if ctx.guardian is None:
            raise Attention('生命周期守护未启用。')
        result = await asyncio.to_thread(
            ctx.guardian.tick,
            health_services=(ctx.health or {}).get('services'),
            now=now_override,
        )
        return web.json_response(result)

    async def release_reload(request):
        reloaded = ctx.delivery.sync_from_disk(notify=True)
        return web.json_response({'reloaded': reloaded, 'release': ctx.delivery.snapshot()})

    async def shutdown_all(request):
        result = ctx.manager.start('shutdown_all')
        return web.json_response(result, status=202)

    async def cancel(request):
        body = await request.json() if request.can_read_body else {}
        job_id = body.get('job_id') if isinstance(body, dict) else None
        if job_id is not None and (not isinstance(job_id, str) or not re.fullmatch(r'[0-9a-f]{32}', job_id)):
            raise Attention('请选择要取消的任务。')
        ctx.manager.stop(job_id)
        return web.json_response({'cancelled_wait': True})

    async def history(request):
        job_id = request.query.get('job')
        if job_id is None:
            records = ctx.manager.history()
        else:
            if not re.fullmatch(r'[0-9a-f]{32}', job_id):
                return web.json_response({'error': '任务编号无效。'}, status=400)
            job = ctx.manager.history_job(job_id)
            records = [job] if job else []
        return web.json_response({'jobs': ctx.delivery.describe_history(records)})

    async def workflow(request):
        recipe_id = request.match_info.get('recipe_id', 'qwen-image')
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', recipe_id):
            return web.json_response({'error': '无效配方编号。'}, status=400)
        target = (ctx.root / 'recipes' / recipe_id / 'workflow-ui.json').resolve()
        recipes_root = (ctx.root / 'recipes').resolve()
        if not str(target).startswith(str(recipes_root)) or not target.is_file():
            return web.json_response({'error': '未找到该配方工作流文件。'}, status=404)
        return web.FileResponse(target)

    app.router.add_post('/api/deployments', deploy_submit)
    app.router.add_post('/api/deployments/race', deploy_race)
    app.router.add_post('/api/deployments/placement-check', deploy_placement_check)
    app.router.add_post('/api/deployments/retry', deploy_retry)
    app.router.add_post('/api/deployments/withdraw', deploy_withdraw)
    app.router.add_post('/api/deployments/dismiss', deploy_dismiss)
    app.router.add_post('/api/services/connection', service_connection)
    app.router.add_post('/api/services/stop', service_stop)
    app.router.add_post('/api/services/swap', service_swap)
    app.router.add_post('/api/services/dismiss', service_dismiss)
    app.router.add_post('/api/webapps/adopt', webapp_adopt)
    app.router.add_post('/api/release/reload', release_reload)
    app.router.add_post('/api/gateway/key', gateway_key)
    app.router.add_post('/api/gateway/rotate', gateway_rotate)
    app.router.add_post('/api/gateway/aliases', gateway_alias_set)
    app.router.add_delete('/api/gateway/aliases/{alias}', gateway_alias_delete)
    app.router.add_get('/api/gateway/settings', gateway_settings_get)
    app.router.add_post('/api/gateway/settings', gateway_settings_set)
    app.router.add_get('/api/gateway/handover', gateway_handover_get)
    app.router.add_post('/api/gateway/handover', gateway_handover_set)
    app.router.add_delete('/api/gateway/handover/{alias}', gateway_handover_delete)
    app.router.add_post('/api/gateway/handover/tick', gateway_handover_tick)
    app.router.add_post('/api/shutdown-all', shutdown_all)
    app.router.add_post('/api/cancel', cancel)
    app.router.add_get('/api/history', history)
    app.router.add_get('/api/workflow/{recipe_id}', workflow)
