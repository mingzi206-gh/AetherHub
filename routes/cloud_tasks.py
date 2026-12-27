"""REST API routes for Colab runtime discovery/adoption/leases/unassign and detached cloud tasks."""
import asyncio

from aiohttp import web

from gateway import Attention


def register(app, ctx):
    async def colab_runtimes_list(request):
        if ctx.colab_registry is None:
            raise Attention('Colab 运行时管理器未初始化。')
        force = request.query.get('refresh') == '1'
        res = await asyncio.to_thread(ctx.colab_registry.list_runtimes, force=force)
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

    app.router.add_get('/api/colab/runtimes', colab_runtimes_list)
    app.router.add_post('/api/colab/runtimes/adopt', colab_runtime_adopt)
    app.router.add_post('/api/colab/runtimes/unassign', colab_runtime_unassign)
    app.router.add_get('/api/cloud/tasks', cloud_tasks_list)
    app.router.add_post('/api/cloud/tasks', cloud_tasks_submit)
    app.router.add_get('/api/cloud/tasks/{task_id}', cloud_task_status)
    app.router.add_post('/api/cloud/tasks/{task_id}/pull', cloud_task_pull)
    app.router.add_post('/api/cloud/tasks/{task_id}/cancel', cloud_task_cancel)
