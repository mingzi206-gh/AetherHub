"""Loopback-only AetherHub v2 API, real-time SSE stream, and unified OpenAI /v1 gateway."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import time
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from bootstrap import configuration
import aetherhub_paths
from compute import colab as compute_colab
from compute import local as compute_local
from compute import radeon_apps as compute_radeon_apps
from compute.auth_concierge import AuthConciergeManager
from compute.bridge_manager import BridgeManager, get_active_bridge_manager, set_active_bridge_manager
from compute.cloud_tasks import CloudTaskManager
from compute.colab_runtimes import ColabRuntimeRegistry
from compute.radeon_reconciler import RadeonReconciler
import compute_status
import engines
from gateway import Attention, atomic_json
from gateway_metrics import GatewayMetrics
from jobs import JobManager
import lifecycle_guardian
import model_catalog
import providers
import release
from routes import AppContext, register_all_routes
import runtime_versions
import verify as verifier

ROOT = Path(__file__).resolve().parent
HTTP_CLIENT_KEY = web.AppKey('http', ClientSession)
BRIDGE_MANAGER_KEY = web.AppKey('bridge_manager', BridgeManager)
RECONCILER_KEY = web.AppKey('reconciler', RadeonReconciler)
COLAB_REGISTRY_KEY = web.AppKey('colab_registry', ColabRuntimeRegistry)
CLOUD_TASKS_KEY = web.AppKey('cloud_tasks', CloudTaskManager)
AUTH_CONCIERGE_KEY = web.AppKey('auth_concierge', AuthConciergeManager)


def _save_config_file(manager, config):
    if (manager.root and (manager.root / 'config.json').exists()) or config.get('workbench_root'):
        target = Path(config.get('workbench_root', manager.root)) / 'config.json'
        atomic_json(target, {k: v for k, v in config.items() if k != 'workbench_root'})


def _is_loopback_host(host: str) -> bool:
    h = str(host or '').strip().lower()
    return h in {'127.0.0.1', 'localhost', '::1', ''}


def _resolve_admin_token(config, root: Path) -> str:
    """Resolve optional admin access token for non-loopback / remote Linux & Muse deployments."""
    explicit = str((config or {}).get('admin_token') or os.environ.get('AETHERHUB_ADMIN_TOKEN') or '').strip()
    if explicit:
        return explicit
    bind_host = str((config or {}).get('host') or '127.0.0.1').strip()
    if _is_loopback_host(bind_host):
        return ''
    # Non-loopback bind MUST always have an admin token; persist 0600 inside private/.
    base = Path((config or {}).get('workbench_root') or root)
    tok_path = base / 'private/admin-token'
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    if tok_path.is_file():
        saved = tok_path.read_text(encoding='utf8').strip()
        if len(saved) >= 16:
            return saved
    generated = 'ah-admin-' + secrets.token_urlsafe(24)
    tok_path.write_text(generated + '\n', encoding='utf8')
    if os.name != 'nt':
        try:
            tok_path.chmod(0o600)
        except OSError:
            pass
    return generated


_REMOTE_AUTH_HTML = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AetherHub · 远端访问验证</title>
<style>
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#fafafa;color:#111113;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;}
.card{width:360px;max-width:92vw;background:#fff;border:1px solid #e2e5ea;border-radius:14px;padding:24px;box-shadow:0 4px 18px rgba(0,0,0,.05);}
h1{margin:0 0 6px;font-size:16px;}p{margin:0 0 16px;font-size:12.5px;color:#646873;line-height:1.5;}
input{width:100%;box-sizing:border-box;border:1px solid #dcdfe5;border-radius:8px;padding:9px 11px;font-size:13px;font-family:monospace;outline:none;}
input:focus{border-color:#111113;}button{margin-top:12px;width:100%;border:0;border-radius:8px;padding:9px 12px;background:#111113;color:#fff;font-size:13px;font-weight:500;cursor:pointer;}
.err{margin-top:8px;font-size:12px;color:#dc2626;min-height:16px;}
</style></head><body><form class="card" id="f"><h1>AetherHub 远端控制面</h1>
<p>当前实例以远端模式运行，请输入管理员访问口令（<code>AETHERHUB_ADMIN_TOKEN</code> 或 <code>private/admin-token</code>）。</p>
<input id="t" type="password" placeholder="输入访问口令…" autocomplete="current-password" required>
<button type="submit">进入控制台</button><div class="err" id="e"></div></form>
<script>
document.getElementById('f').addEventListener('submit',async function(ev){
  ev.preventDefault();
  var e=document.getElementById('e');e.textContent='';
  var r=await fetch('/api/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:document.getElementById('t').value.trim()})});
  if(r.ok){location.reload();}else{e.textContent='口令无效，请核对后重试。';}
});
</script></body></html>"""


def create_app(config=None, jobs=None):
    data_root = aetherhub_paths.default_data_root(code_root=ROOT)
    config = config or configuration(data_root)
    data_dir = Path(config.get('workbench_root') or data_root)
    data_dir.mkdir(parents=True, exist_ok=True)
    config.setdefault('workbench_root', str(data_dir))
    token = secrets.token_urlsafe(32)
    manager = jobs or JobManager(data_dir, config)
    delivery = release.Release(manager)
    bind_host = str(config.get('host') or '127.0.0.1').strip()
    bind_port = int(config['port'])
    loopback_only = _is_loopback_host(bind_host)
    admin_token = _resolve_admin_token(config, manager.root)
    extra_hosts_raw = config.get('allowed_hosts') or os.environ.get('AETHERHUB_ALLOWED_HOSTS', '')
    if isinstance(extra_hosts_raw, str):
        extra_hosts = {h.strip().lower() for h in extra_hosts_raw.split(',') if h.strip()}
    elif isinstance(extra_hosts_raw, (list, tuple, set)):
        extra_hosts = {str(h).strip().lower() for h in extra_hosts_raw if str(h).strip()}
    else:
        extra_hosts = set()
    loopback_hosts = {f'127.0.0.1:{bind_port}', f'localhost:{bind_port}', f'[::1]:{bind_port}', '127.0.0.1', 'localhost'}
    allowed_origins = {f'http://127.0.0.1:{bind_port}', f'http://localhost:{bind_port}', 'null'}

    def _admin_authorized(request) -> bool:
        if not admin_token:
            return True
        hdr_tok = request.headers.get('X-AetherHub-Admin-Token', '').strip()
        if hdr_tok and secrets.compare_digest(hdr_tok, admin_token):
            return True
        auth_hdr = request.headers.get('Authorization', '').strip()
        if auth_hdr.lower().startswith('bearer '):
            cand = auth_hdr[7:].strip()
            if cand and secrets.compare_digest(cand, admin_token):
                return True
        cookie_tok = request.cookies.get('aetherhub_admin', '').strip()
        if cookie_tok and secrets.compare_digest(cookie_tok, admin_token):
            return True
        return False

    def _origin_matches_request(request) -> bool:
        origin = request.headers.get('Origin')
        if origin in allowed_origins:
            return True
        if not origin:
            return not loopback_only and _admin_authorized(request)
        if not loopback_only:
            try:
                orig_netloc = (urlsplit(origin).netloc or '').lower()
                req_host = (request.host or '').lower()
                if orig_netloc and req_host and orig_netloc == req_host:
                    return True
            except ValueError:
                pass
        return False

    @web.middleware
    async def local_only(request, handler):
        req_host = (request.host or '').lower()
        req_hostname = req_host.split(':', 1)[0]
        if loopback_only:
            if req_host not in loopback_hosts and req_host not in extra_hosts and req_hostname not in extra_hosts:
                raise web.HTTPForbidden()
        elif extra_hosts and req_host not in extra_hosts and req_hostname not in extra_hosts and req_host not in loopback_hosts:
            raise web.HTTPForbidden()

        is_v1 = request.path.startswith('/v1/')
        is_vault_route = request.path in {'/auth/vault', '/auth/vault/submit', '/auth/vault/desktop-login'}
        is_auth_route = request.path in {'/api/auth/login', '/api/auth/status', '/api/compute/auth/pair/push'}
        if is_vault_route:
            # Localhost zero-leak vault: strictly loopback host/peer; requires one-time session + CSRF inside handler
            peer = str(request.remote or '').strip()
            is_local_peer = peer in {'127.0.0.1', '::1', ''}
            if req_hostname not in {'127.0.0.1', 'localhost', '[::1]'} or (not loopback_only and not is_local_peer and not _admin_authorized(request)):
                raise web.HTTPForbidden()
            if request.method not in {'GET', 'HEAD', 'OPTIONS'}:
                origin = request.headers.get('Origin')
                if origin and origin not in allowed_origins:
                    raise web.HTTPForbidden()
        if admin_token and not is_v1 and not is_auth_route and not is_vault_route and request.path != '/favicon.svg' and not request.path.startswith(('/assets/', '/static/')):
            if not _admin_authorized(request):
                if request.path == '/' and request.method == 'GET':
                    return web.Response(text=_REMOTE_AUTH_HTML, content_type='text/html', status=401)
                return web.json_response({'error': '需要管理员访问口令（AETHERHUB_ADMIN_TOKEN）。', 'auth_required': True}, status=401)

        if request.method not in {'GET', 'HEAD', 'OPTIONS'} and not is_v1 and not is_auth_route and not is_vault_route:
            if not _origin_matches_request(request):
                raise web.HTTPForbidden()
            if not secrets.compare_digest(request.headers.get('X-Workbench-Token', ''), token):
                raise web.HTTPForbidden()
        try:
            response = await handler(request)
            response.headers['X-Content-Type-Options'] = 'nosniff'
            if request.path.startswith(('/api/', '/v1/', '/auth/vault')):
                response.headers['Cache-Control'] = 'no-store'
            elif request.path.startswith('/assets/'):
                response.headers['Cache-Control'] = 'public, max-age=31536000, immutable'
            else:
                response.headers['Cache-Control'] = 'no-cache'
            return response
        except Attention as error:
            return web.json_response({'error': str(error)}, status=409)

    app = web.Application(middlewares=[local_only], client_max_size=16 * 1024 * 1024)
    probe_state = {'paused': os.environ.get('AETHERHUB_PAUSE_STATUS_PROBES') == '1'}
    health = {'checked_at': None, 'services': {}, 'checking': not probe_state['paused'], 'paused': probe_state['paused']}
    failure_counts: dict[str, int] = {}
    metrics = GatewayMetrics()
    local_cache = {'snapshot': None, 'checked_at': 0.0}
    compute = compute_status.ComputeStatus(config)
    sse_queues: set[asyncio.Queue] = set()
    loop_ref = {'loop': None}

    def broadcast(kind='state', payload=None):
        loop = loop_ref['loop']
        if loop is None or loop.is_closed():
            return

        def _push():
            msg = json.dumps({'type': kind, 'data': payload, 'ts': time.time()}, ensure_ascii=False)
            for q in list(sse_queues):
                try:
                    if q.full():
                        q.get_nowait()
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

        loop.call_soon_threadsafe(_push)

    manager.subscribe(broadcast)
    guardian = lifecycle_guardian.LifecycleGuardian(delivery, manager, metrics, broadcast=broadcast)
    bridge_mgr = BridgeManager(config, root=manager.root)
    reconciler = RadeonReconciler(
        config,
        delivery,
        manager,
        metrics,
        bridge_manager=bridge_mgr,
        broadcast=broadcast,
    )
    app[BRIDGE_MANAGER_KEY] = bridge_mgr
    app[RECONCILER_KEY] = reconciler
    colab_registry = ColabRuntimeRegistry(config, root=manager.root, delivery=delivery, broadcast=broadcast)
    cloud_tasks = CloudTaskManager(config, root=manager.root, colab_registry=colab_registry, delivery=delivery, broadcast=broadcast)

    def _on_concierge_auth(_provider: str) -> None:
        compute.invalidate()
        broadcast('state')

    auth_concierge = AuthConciergeManager(config, root=manager.root, on_authenticated=_on_concierge_auth)
    app[COLAB_REGISTRY_KEY] = colab_registry
    app[CLOUD_TASKS_KEY] = cloud_tasks
    app[AUTH_CONCIERGE_KEY] = auth_concierge

    async def refresh_local(force=False):
        if force or local_cache['snapshot'] is None or time.monotonic() - local_cache['checked_at'] > 45:
            snap = await asyncio.to_thread(compute_local.inspect_local, config)
            local_cache['snapshot'] = snap
            local_cache['checked_at'] = time.monotonic()
        return local_cache['snapshot']

    async def refresh_loop(app):
        loop = asyncio.get_running_loop()
        while True:
            try:
                if delivery.sync_from_disk():
                    broadcast('release')
            except Exception:
                pass
            if not probe_state['paused']:
                try:
                    services = await asyncio.to_thread(providers.probe, config)
                    for sid, info in list(services.items()):
                        if not isinstance(info, dict):
                            continue
                        if info.get('ready'):
                            failure_counts[sid] = 0
                            info['consecutive_failures'] = 0
                            info['unreachable'] = False
                        else:
                            count = failure_counts.get(sid, 0) + 1
                            failure_counts[sid] = count
                            info['consecutive_failures'] = count
                            info['unreachable'] = count >= 2 or info.get('status_code') in {502, 530}
                    for stale_sid in list(failure_counts.keys()):
                        if stale_sid not in services:
                            failure_counts.pop(stale_sid, None)
                    services_snap = delivery.services_snapshot()
                    await loop.run_in_executor(
                        reconciler.executor,
                        reconciler.tick,
                        services_snap,
                        services,
                    )
                    health.update(services=services, checked_at=time.time(), checking=False, paused=False)
                    await asyncio.to_thread(guardian.tick, health_services=services)
                    await asyncio.to_thread(
                        compute_colab.ping_paid_colab_keepalive,
                        config,
                        services_snap,
                        metrics_snapshot=metrics.snapshot(),
                        health_services=services,
                        delivery=delivery,
                    )
                    await asyncio.to_thread(
                        colab_registry.tick_leases,
                        active_task_endpoints=cloud_tasks.active_colab_endpoints(),
                    )
                    await refresh_local(force=False)
                    broadcast('health')
                except Exception:
                    health['checking'] = False
            else:
                health.update(checking=False, paused=True)
            await asyncio.sleep(8)

    async def lifecycle(app):
        loop_ref['loop'] = asyncio.get_running_loop()
        app[HTTP_CLIENT_KEY] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=10, sock_read=300))
        await asyncio.to_thread(bridge_mgr.cleanup_stale_pid_files)
        bridge_mgr.start()
        set_active_bridge_manager(bridge_mgr)
        if not probe_state['paused']:
            try:
                await asyncio.to_thread(bridge_mgr.reconcile_bridges, delivery.services_snapshot())
            except Exception:
                pass
        task = asyncio.create_task(refresh_loop(app))
        yield
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await compute.close()
        auth_concierge.shutdown()
        await app[HTTP_CLIENT_KEY].close()
        reconciler.shutdown(wait=False)
        if get_active_bridge_manager() is bridge_mgr:
            set_active_bridge_manager(None)
        await asyncio.to_thread(bridge_mgr.stop_all, shutdown_timeout=3.0)
        manager.unsubscribe(broadcast)

    app.cleanup_ctx.append(lifecycle)

    async def state(request):
        local_snap = await refresh_local(force=False)
        catalog_data = model_catalog.public(config)
        catalog_data['webapps'] = list(compute_radeon_apps.PRESETS.values())
        gw_summary = delivery.gateway_summary(health.get('services'), metrics.snapshot())
        gw_summary['lifecycle'] = guardian.snapshot(health_services=health.get('services'))
        assets_web = aetherhub_paths.web_dir(ROOT)
        dist_status = (
            {'built': (assets_web / 'index.html').is_file(), 'stale': False, 'stale_files': []}
            if aetherhub_paths.is_site_packages_install(ROOT)
            else verifier.frontend_dist_status(ROOT)
        )
        return web.json_response({
            'app': 'aetherhub',
            'brand': 'AetherHub',
            'app_version': aetherhub_paths.APP_VERSION,
            'data_root': str(manager.root),
            'version': 4,
            'installation': hashlib.sha256(str(manager.root.resolve()).casefold().encode()).hexdigest()[:20],
            'csrf': token,
            'gateway': gw_summary,
            'local': local_snap,
            'colab_settings': compute_colab.colab_settings(config),
            'hub_tokens': runtime_versions.hub_tokens_status(config),
            'runtime_versions': runtime_versions.runtime_versions_settings(config),
            'engines': engines.list_engines(),
            'release': delivery.snapshot(),
            'health': health,
            'alerts': (reconciler.alerts_snapshot() + colab_registry.alerts_snapshot())[:25],
            'colab_leases': colab_registry.leases_snapshot(),
            'cloud_tasks': cloud_tasks.list_tasks(limit=15),
            'jobs': manager.recent(),
            'latest_job': manager.latest(),
            'catalog': catalog_data,
            'frontend_dist': dist_status,
            'status_probes_paused': probe_state['paused'],
            'runtime_env': {
                'os': os.name,
                'platform': sys.platform,
                'headless': os.name != 'nt' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY') or sys.platform == 'darwin'),
                'remote_auth': bool(admin_token),
            },
        })

    async def auth_status(request):
        return web.json_response({'required': bool(admin_token), 'authenticated': _admin_authorized(request)})

    async def auth_login(request):
        if not admin_token:
            return web.json_response({'authenticated': True})
        try:
            body = await request.json()
        except Exception:
            body = {}
        cand = str((body or {}).get('token') or '').strip()
        if not cand or not secrets.compare_digest(cand, admin_token):
            return web.json_response({'authenticated': False, 'error': '口令无效。'}, status=401)
        resp = web.json_response({'authenticated': True})
        resp.set_cookie('aetherhub_admin', admin_token, httponly=True, samesite='Lax', path='/')
        return resp

    async def events(request):
        response = web.StreamResponse(headers={
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-store',
            'X-Accel-Buffering': 'no',
        })
        await response.prepare(request)
        queue: asyncio.Queue = asyncio.Queue(maxsize=32)
        sse_queues.add(queue)
        try:
            await response.write(b'event: ready\ndata: {}\n\n')
            while True:
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20)
                    await response.write(f'event: update\ndata: {msg}\n\n'.encode('utf8'))
                except asyncio.TimeoutError:
                    await response.write(b': ping\n\n')
        except (asyncio.CancelledError, ConnectionResetError, ClientError):
            pass
        finally:
            sse_queues.discard(queue)
        return response

    async def page(request):
        index = aetherhub_paths.web_dir(ROOT) / 'index.html'
        if not index.is_file():
            return web.Response(text='AetherHub frontend not built yet. Run `npm run build` in frontend/.', status=503)
        return web.FileResponse(index)

    app.router.add_get('/api/auth/status', auth_status)
    app.router.add_post('/api/auth/login', auth_login)
    app.router.add_get('/api/state', state)
    app.router.add_get('/api/events', events)

    ctx = AppContext(
        root=manager.root,
        config=config,
        token=token,
        manager=manager,
        delivery=delivery,
        compute=compute,
        probe_state=probe_state,
        health=health,
        http_client_key=HTTP_CLIENT_KEY,
        refresh_local=refresh_local,
        broadcast=broadcast,
        save_config=_save_config_file,
        metrics=metrics,
        guardian=guardian,
        colab_registry=colab_registry,
        cloud_tasks=cloud_tasks,
        auth_concierge=auth_concierge,
    )
    register_all_routes(app, ctx)

    async def favicon_svg(request):
        icon = aetherhub_paths.web_dir(ROOT) / 'favicon.svg'
        if not icon.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(icon, headers={'Content-Type': 'image/svg+xml'})

    # SPA frontend
    app.router.add_get('/', page)
    app.router.add_get('/favicon.svg', favicon_svg)
    web_dir = aetherhub_paths.web_dir(ROOT)
    assets_dir = web_dir / 'assets'
    if assets_dir.is_dir():
        app.router.add_static('/assets', assets_dir, show_index=False)
    if web_dir.is_dir():
        app.router.add_static('/static', web_dir, show_index=False)
    return app


if __name__ == '__main__':
    settings = configuration(aetherhub_paths.default_data_root(code_root=ROOT))
    web.run_app(create_app(settings), host=settings['host'], port=settings['port'], access_log=None)
