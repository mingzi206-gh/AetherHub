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
        access_token = str(body.get('access_token') or body.get('token') or '').strip()

        def _on_auth():
            ctx.compute.invalidate()
            ctx.broadcast('state')

        if provider == 'modelscope':
            if not access_token and not cookie_payload:
                access_token = compute_modelscope.load_modelscope_access_token(
                    ctx.config, root=ctx.manager.root,
                )
            if access_token:
                result = await asyncio.to_thread(
                    compute_modelscope.login_modelscope_with_token,
                    ctx.config,
                    access_token,
                    root=ctx.manager.root,
                )
            elif cookie_payload:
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
            existing_rv = ctx.config.get('runtime_versions')
            merged_rv = dict(existing_rv) if isinstance(existing_rv, dict) else {}
            merged_rv['llama_cpp_tag'] = tag
            if 'strata_release' in body and isinstance(body.get('strata_release'), str) and body['strata_release'].strip():
                merged_rv['strata_release'] = body['strata_release'].strip()
            ctx.config['runtime_versions'] = merged_rv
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
    from compute import auth_sync as compute_auth_sync
    from compute import radeon_rcc as compute_radeon_rcc

    pairing_mgr = compute_auth_sync.PairingManager()

    async def radeon_rcc_start(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        site = str((body or {}).get('site') or 'china').strip().lower()
        base_url = str((body or {}).get('base_url') or '').strip() or None
        res = await asyncio.to_thread(
            compute_radeon_rcc.start_rcc_auth,
            ctx.config,
            site=site,
            base_url=base_url,
            root=ctx.root,
        )
        return web.json_response(res)

    async def radeon_rcc_poll(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        tx_id = str((body or {}).get('transaction_id') or '').strip() or None
        res = await asyncio.to_thread(
            compute_radeon_rcc.poll_rcc_auth,
            ctx.config,
            transaction_id=tx_id,
            root=ctx.root,
        )
        if res.get('authenticated'):
            ctx.compute.invalidate()
            ctx.broadcast('state')
        return web.json_response(res)

    async def radeon_rcc_logout(request):
        res = await asyncio.to_thread(compute_radeon_rcc.rcc_logout, ctx.config, root=ctx.root)
        ctx.compute.invalidate()
        ctx.broadcast('state')
        return web.json_response(res)

    async def auth_pair_start(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        ttl = int((body or {}).get('ttl_sec') or 300)
        provs = (body or {}).get('providers') if isinstance((body or {}).get('providers'), list) else None
        res = pairing_mgr.start(ttl_sec=ttl, providers=provs)
        return web.json_response(res)

    async def auth_pair_push(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('配对推送格式无效。')
        res = await asyncio.to_thread(
            pairing_mgr.consume_push,
            ctx.config,
            pair_id=str(body.get('pair_id') or ''),
            code=str(body.get('code') or ''),
            envelope=body.get('envelope') or {},
            root=ctx.root,
        )
        ctx.compute.invalidate()
        ctx.broadcast('state')
        return web.json_response(res)

    async def auth_sync_export(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        provs = (body or {}).get('providers') if isinstance((body or {}).get('providers'), list) else None
        passcode = str((body or {}).get('passcode') or '').strip() or None
        ttl = int((body or {}).get('ttl_sec') or 900)
        res = await asyncio.to_thread(
            compute_auth_sync.export_encrypted_sync_bundle,
            ctx.config,
            providers=provs,
            passcode=passcode,
            ttl_sec=ttl,
            root=ctx.root,
        )
        return web.json_response(res)

    async def auth_sync_import(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('加密同步导入请求格式无效。')
        res = await asyncio.to_thread(
            compute_auth_sync.import_encrypted_sync_bundle,
            ctx.config,
            body.get('envelope') or {},
            str(body.get('passcode') or ''),
            root=ctx.root,
        )
        ctx.compute.invalidate()
        ctx.broadcast('state')
        return web.json_response(res)

    async def kaggle_configure(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('Kaggle 配置格式无效。')
        res = await asyncio.to_thread(
            compute_auth_sync.configure_kaggle_headless,
            str(body.get('username') or ''),
            str(body.get('key') or ''),
        )
        ctx.compute.invalidate()
        ctx.broadcast('state')
        return web.json_response(res)

    async def remote_browser_start(request):
        from compute import remote_browser_auth
        try:
            body = await request.json()
        except Exception:
            body = {}
        provider = str((body or {}).get('provider') or 'modelscope').strip().lower()
        mode = str((body or {}).get('mode') or 'web').strip().lower()
        use_tunnel = False if mode == 'qr' else bool((body or {}).get('tunnel', True))
        ttl_sec = int((body or {}).get('ttl_sec') or 300)
        res = await asyncio.to_thread(
            remote_browser_auth.start_remote_auth_daemon,
            ctx.config,
            provider,
            mode=mode,
            use_tunnel=use_tunnel,
            ttl_sec=ttl_sec,
            root=ctx.root,
        )
        return web.json_response(res)

    async def remote_browser_status(request):
        from compute import remote_browser_auth
        res = await asyncio.to_thread(remote_browser_auth.read_remote_auth_status, ctx.config, root=ctx.root)
        if res.get('authenticated'):
            ctx.compute.invalidate()
            ctx.broadcast('state')
        return web.json_response(res)

    async def remote_browser_qr_image(request):
        from pathlib import Path
        from compute import remote_browser_auth
        st = await asyncio.to_thread(remote_browser_auth.read_remote_auth_status, ctx.config, root=ctx.root)
        field = 'page_image' if request.query.get('full') == '1' else 'qr_image'
        img_str = str(st.get(field) or st.get('qr_image') or '').strip()
        if not img_str or not Path(img_str).is_file():
            raise web.HTTPNotFound()
        return web.Response(
            body=Path(img_str).read_bytes(),
            content_type='image/png',
            headers={'Cache-Control': 'no-store'},
        )

    async def remote_browser_action(request):
        from compute import remote_browser_auth
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('操作参数无效。')
        res = await asyncio.to_thread(
            remote_browser_auth.send_remote_auth_action,
            ctx.config,
            str(body.get('action') or 'refresh'),
            x=body.get('x'),
            y=body.get('y'),
            x2=body.get('x2'),
            y2=body.get('y2'),
            text=str(body.get('text') or ''),
            key=str(body.get('key') or ''),
            root=ctx.root,
        )
        return web.json_response(res)

    async def remote_browser_stop(request):
        from compute import remote_browser_auth
        res = await asyncio.to_thread(remote_browser_auth.stop_remote_auth_session, ctx.config, root=ctx.root)
        return web.json_response(res)

    def _concierge():
        if ctx.auth_concierge is None:
            raise Attention('认证引导服务未初始化。')
        return ctx.auth_concierge

    async def auth_discover(request):
        auto_ref = request.query.get('auto_refresh') == '1'
        res = await asyncio.to_thread(_concierge().discover, auto_refresh_modelscope=auto_ref)
        return web.json_response(res)

    async def auth_concierge_start(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        open_raw = body.get('open_browser')
        open_opt = None if open_raw is None else bool(open_raw)
        port = int(ctx.config.get('port') or 18090)
        base_url = f'http://127.0.0.1:{port}'
        res = await asyncio.to_thread(
            _concierge().start,
            str(body.get('provider') or 'all'),
            mode=str(body.get('mode') or 'auto'),
            open_browser=open_opt,
            label=str(body.get('label') or 'account1'),
            site=str(body.get('site') or 'china'),
            server_base_url=base_url,
            force=bool(body.get('force', False)),
        )
        if res.get('authenticated'):
            ctx.compute.invalidate()
            ctx.broadcast('state')
        return web.json_response(res)

    async def auth_concierge_poll(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        fid = str(body.get('flow_id') or body.get('transaction_id') or '').strip()
        res = await asyncio.to_thread(
            _concierge().poll,
            fid,
            provider=str(body.get('provider') or ''),
        )
        if res.get('authenticated'):
            ctx.compute.invalidate()
            ctx.broadcast('state')
        return web.json_response(res)

    async def auth_concierge_complete(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        res = await asyncio.to_thread(
            _concierge().complete,
            str(body.get('flow_id') or ''),
            str(body.get('code') or ''),
            provider=str(body.get('provider') or ''),
        )
        if res.get('authenticated'):
            ctx.compute.invalidate()
            ctx.broadcast('state')
        return web.json_response(res)

    async def auth_vault_page(request):
        sid = str(request.query.get('session') or '').strip()
        try:
            page_html = await asyncio.to_thread(_concierge().get_vault_page, sid)
        except Attention as err:
            return web.Response(text=str(err), status=410, content_type='text/plain')
        return web.Response(text=page_html, content_type='text/html')

    async def auth_vault_submit(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('提交格式无效。')
        res = await asyncio.to_thread(
            _concierge().submit_vault_secret,
            session_id=str(body.get('session') or ''),
            csrf_token=str(body.get('csrf_token') or ''),
            token=str(body.get('token') or ''),
            username=str(body.get('username') or ''),
        )
        return web.json_response(res)

    async def auth_vault_desktop_login(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式无效。')
        res = await asyncio.to_thread(
            _concierge().trigger_vault_desktop_login,
            session_id=str(body.get('session') or ''),
            csrf_token=str(body.get('csrf_token') or ''),
        )
        return web.json_response(res)

    app.router.add_post('/api/compute/colab/settings', colab_settings_save)
    app.router.add_post('/api/compute/colab/oauth/start', colab_oauth_start)
    app.router.add_post('/api/compute/colab/oauth/complete', colab_oauth_complete)
    app.router.add_delete('/api/compute/colab/accounts/{account}', colab_account_delete)
    app.router.add_post('/api/compute/login/{provider:modelscope|kaggle|radeon}', compute_login)
    app.router.add_post('/api/compute/radeon/rcc/start', radeon_rcc_start)
    app.router.add_post('/api/compute/radeon/rcc/poll', radeon_rcc_poll)
    app.router.add_post('/api/compute/radeon/rcc/logout', radeon_rcc_logout)
    app.router.add_get('/api/compute/auth/discover', auth_discover)
    app.router.add_post('/api/compute/auth/concierge/start', auth_concierge_start)
    app.router.add_post('/api/compute/auth/concierge/poll', auth_concierge_poll)
    app.router.add_post('/api/compute/auth/concierge/complete', auth_concierge_complete)
    app.router.add_get('/auth/vault', auth_vault_page)
    app.router.add_post('/auth/vault/submit', auth_vault_submit)
    app.router.add_post('/auth/vault/desktop-login', auth_vault_desktop_login)
    app.router.add_post('/api/compute/auth/pair/start', auth_pair_start)
    app.router.add_post('/api/compute/auth/pair/push', auth_pair_push)
    app.router.add_post('/api/compute/auth/sync-export', auth_sync_export)
    app.router.add_post('/api/compute/auth/sync-import', auth_sync_import)
    app.router.add_post('/api/compute/auth/remote-browser/start', remote_browser_start)
    app.router.add_get('/api/compute/auth/remote-browser/status', remote_browser_status)
    app.router.add_get('/api/compute/auth/remote-browser/qr', remote_browser_qr_image)
    app.router.add_post('/api/compute/auth/remote-browser/action', remote_browser_action)
    app.router.add_post('/api/compute/auth/remote-browser/stop', remote_browser_stop)
    app.router.add_post('/api/compute/kaggle/configure', kaggle_configure)
    app.router.add_post('/api/compute/ssh', ssh_add)
    app.router.add_delete('/api/compute/ssh/{identity}', ssh_remove)
