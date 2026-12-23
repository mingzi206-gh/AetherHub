"""Compute node status, local runtime settings, cloud logins, and SSH machine routes."""
import asyncio

from aiohttp import web

from compute import colab as compute_colab
from compute import kaggle as compute_kaggle
from compute import local as compute_local
from compute import modelscope as compute_modelscope
from compute import radeon as compute_radeon
from gateway import Attention
import runtime_versions


def register(app, ctx):
    async def compute_snapshot(request):
        if ctx.probe_state['paused']:
            local_snap = await ctx.refresh_local(force=request.query.get('refresh') == '1')
            return web.json_response({
                'paused': True,
                'refreshing': False,
                'platforms': {'local-gpu': local_snap},
            })
        return web.json_response(ctx.compute.read(force=request.query.get('refresh') == '1'))

    async def compute_pause(request):
        body = await request.json()
        paused = bool(body.get('paused'))
        ctx.probe_state['paused'] = paused
        ctx.health['paused'] = paused
        if paused:
            ctx.health['checking'] = False
        ctx.broadcast('state')
        return web.json_response({'paused': paused})

    async def local_settings_save(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('本机配置格式无效。')
        cleaned = compute_local.runtime_settings({'local_runtime': body})
        with ctx.manager.lock:
            ctx.config['local_runtime'] = cleaned
            ctx.save_config(ctx.manager, ctx.config)
        local_snap = await ctx.refresh_local(force=True)
        ctx.broadcast('state')
        return web.json_response({'local': local_snap})

    async def compute_login(request):
        provider = request.match_info['provider']
        body = {}
        if request.can_read_body:
            try:
                parsed = await request.json()
                if isinstance(parsed, dict):
                    body = parsed
            except Exception:
                body = {}
        cookie_payload = body.get('cookie_header') or body.get('cookies')

        def _on_auth():
            ctx.compute.invalidate()
            ctx.broadcast('state')

        if provider == 'modelscope':
            if cookie_payload:
                result = await asyncio.to_thread(
                    compute_modelscope.import_modelscope_cookie_header,
                    ctx.config,
                    cookie_payload,
                )
            else:
                result = await asyncio.to_thread(
                    compute_modelscope.interactive_modelscope_login,
                    ctx.manager.root,
                    ctx.config,
                    on_authenticated=_on_auth,
                )
            if result.get('authenticated'):
                ctx.compute.invalidate()
                ctx.broadcast('state')
            return web.json_response(result)
        if provider == 'kaggle':
            result = await asyncio.to_thread(compute_kaggle.launch_kaggle_login)
            ctx.compute.invalidate()
            return web.json_response(result)
        if provider == 'radeon':
            if cookie_payload:
                result = await asyncio.to_thread(
                    compute_radeon.import_radeon_cookie_header,
                    ctx.config,
                    cookie_payload,
                    root=ctx.manager.root,
                )
            else:
                result = await asyncio.to_thread(
                    compute_radeon.interactive_radeon_login,
                    ctx.manager.root,
                    ctx.config,
                    on_authenticated=_on_auth,
                )
            if result.get('authenticated'):
                ctx.compute.invalidate()
                ctx.broadcast('state')
            return web.json_response(result)
        raise Attention('暂不支持该平台的自动登录。')

    async def ssh_add(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        result = await asyncio.to_thread(ctx.delivery.add_machine, (body.get('alias') or '').strip())
        return web.json_response(result)

    async def ssh_remove(request):
        identity = request.match_info['identity']
        result = await asyncio.to_thread(ctx.delivery.remove_machine, identity)
        return web.json_response(result)

    async def colab_settings_get(request):
        return web.json_response({'colab_settings': compute_colab.colab_settings(ctx.config)})

    async def colab_settings_save(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('Colab 配置格式无效。')
        cleaned = compute_colab.colab_settings({'colab_settings': body})
        with ctx.manager.lock:
            ctx.config['colab_settings'] = cleaned
            ctx.save_config(ctx.manager, ctx.config)
        ctx.compute.invalidate()
        ctx.broadcast('state')
        return web.json_response({'colab_settings': cleaned})

    async def colab_oauth_start(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        result = await asyncio.to_thread(compute_colab.start_colab_oauth, ctx.config, body.get('label', ''))
        return web.json_response(result)

    async def colab_oauth_complete(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        result = await asyncio.to_thread(
            compute_colab.complete_colab_oauth,
            ctx.config,
            body.get('flow_id', ''),
            body.get('code', ''),
        )
        # Ensure re-authorized account is enabled if it was previously disabled
        acc_file = result.get('account')
        if acc_file:
            with ctx.manager.lock:
                cur = compute_colab.colab_settings(ctx.config)
                if acc_file in cur['disabled_accounts']:
                    cur['disabled_accounts'] = [x for x in cur['disabled_accounts'] if x != acc_file]
                    ctx.config['colab_settings'] = cur
                    ctx.save_config(ctx.manager, ctx.config)
        ctx.compute.invalidate()
        ctx.broadcast('state')
        return web.json_response(result)

    async def colab_account_delete(request):
        account = request.match_info['account']
        result = await asyncio.to_thread(compute_colab.delete_colab_account, ctx.config, account)
        with ctx.manager.lock:
            cur = compute_colab.colab_settings(ctx.config)
            if account in cur['disabled_accounts']:
                cur['disabled_accounts'] = [x for x in cur['disabled_accounts'] if x != account]
                ctx.config['colab_settings'] = cur
                ctx.save_config(ctx.manager, ctx.config)
        ctx.compute.invalidate()
        ctx.broadcast('state')
        return web.json_response(result)

    async def hub_tokens_get(request):
        return web.json_response({'hub_tokens': runtime_versions.hub_tokens_status(ctx.config)})

    async def hub_tokens_save(request):
        body = await request.json()
        with ctx.manager.lock:
            status = runtime_versions.save_hub_tokens(ctx.config, body)
        ctx.broadcast('state')
        return web.json_response({'hub_tokens': status})

    async def runtime_versions_get(request):
        return web.json_response({'runtime_versions': runtime_versions.runtime_versions_settings(ctx.config)})

    async def runtime_versions_save(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('引擎版本配置格式无效。')
        tag = runtime_versions.normalize_llama_tag(body.get('llama_cpp_tag'))
        with ctx.manager.lock:
            ctx.config['runtime_versions'] = {'llama_cpp_tag': tag}
            ctx.save_config(ctx.manager, ctx.config)
        cleaned = runtime_versions.runtime_versions_settings(ctx.config)
        ctx.broadcast('state')
        return web.json_response({'runtime_versions': cleaned})

    app.router.add_get('/api/compute/status', compute_snapshot)
    app.router.add_post('/api/compute/pause', compute_pause)
    app.router.add_post('/api/compute/local', local_settings_save)
    app.router.add_get('/api/compute/hub-tokens', hub_tokens_get)
    app.router.add_post('/api/compute/hub-tokens', hub_tokens_save)
    app.router.add_get('/api/compute/runtime-versions', runtime_versions_get)
    app.router.add_post('/api/compute/runtime-versions', runtime_versions_save)
    app.router.add_get('/api/compute/colab/settings', colab_settings_get)
    app.router.add_post('/api/compute/colab/settings', colab_settings_save)
    app.router.add_post('/api/compute/colab/oauth/start', colab_oauth_start)
    app.router.add_post('/api/compute/colab/oauth/complete', colab_oauth_complete)
    app.router.add_delete('/api/compute/colab/accounts/{account}', colab_account_delete)
    app.router.add_post('/api/compute/login/{provider:modelscope|kaggle|radeon}', compute_login)
    app.router.add_post('/api/compute/ssh', ssh_add)
    app.router.add_delete('/api/compute/ssh/{identity}', ssh_remove)
