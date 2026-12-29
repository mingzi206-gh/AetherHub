"""Loopback-only AetherHub v2 API, real-time SSE stream, and unified OpenAI /v1 gateway."""
import asyncio
import hashlib
import ipaddress
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import ssl
import sys
import threading
import time
from urllib.parse import urlsplit
import warnings

from aiohttp import ClientError, ClientSession, ClientTimeout, TCPConnector, web

from bootstrap import configuration
import aetherhub_paths
from compute import colab as compute_colab
from compute import local as compute_local
from compute import radeon_apps as compute_radeon_apps
from compute import update_check as compute_update_check
from compute.auth_concierge import AuthConciergeManager
from compute.bridge_manager import BridgeManager, get_active_bridge_manager, set_active_bridge_manager
from compute.cloud_tasks import ACTIVE_STAGES as CLOUD_TASK_ACTIVE_STAGES, CloudTaskManager
from compute.colab_queue import ColabAcquireQueue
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
from routes import AppContext, gateway_v1, register_all_routes
import runtime_versions
import verify as verifier

log = logging.getLogger('aetherhub.app')

ROOT = Path(__file__).resolve().parent
HTTP_LOCAL_CLIENT_KEY = web.AppKey('http_local', ClientSession)
HTTP_REMOTE_CLIENT_KEY = web.AppKey('http_remote', ClientSession)
HTTP_CLIENT_KEY = HTTP_LOCAL_CLIENT_KEY
REFRESH_ONCE_KEY = web.AppKey('refresh_once', object)
BRIDGE_MANAGER_KEY = web.AppKey('bridge_manager', BridgeManager)
RECONCILER_KEY = web.AppKey('reconciler', RadeonReconciler)
COLAB_REGISTRY_KEY = web.AppKey('colab_registry', ColabRuntimeRegistry)
COLAB_QUEUE_KEY = web.AppKey('colab_queue', ColabAcquireQueue)
CLOUD_TASKS_KEY = web.AppKey('cloud_tasks', CloudTaskManager)
AUTH_CONCIERGE_KEY = web.AppKey('auth_concierge', AuthConciergeManager)
LOGIN_RATE_LIMITER_KEY = web.AppKey('login_rate_limiter', object)
SHUTDOWN_HOOK_KEY = web.AppKey('shutdown_hook', object)
_CLOUD_TASK_POLL_INTERVAL_SEC = 45.0
_TRAFFIC_HEARTBEAT_SKIP_SEC = 15.0


class LoginRateLimiter:
    """Per-client exponential failure backoff limiter for /api/auth/login with injectable clock/reset."""

    def __init__(
        self,
        *,
        max_failures: int = 5,
        base_backoff_sec: float = 10.0,
        max_backoff_sec: float = 300.0,
        window_sec: float = 300.0,
        max_entries: int = 1024,
        clock=time.monotonic,
    ):
        self.max_failures = max(1, int(max_failures))
        self.base_backoff_sec = max(1.0, float(base_backoff_sec))
        self.max_backoff_sec = max(self.base_backoff_sec, float(max_backoff_sec))
        self.window_sec = max(10.0, float(window_sec))
        self.max_entries = max(32, int(max_entries))
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: dict[str, dict] = {}

    def set_clock(self, clock_fn) -> None:
        with self._lock:
            self._clock = clock_fn

    def reset(self, client_key: str | None = None) -> None:
        with self._lock:
            if client_key is None:
                self._entries.clear()
            else:
                self._entries.pop(str(client_key), None)

    def _prune_locked(self, now: float) -> None:
        stale = [
            k for k, v in self._entries.items()
            if (now - float(v.get('last_failure') or 0.0)) > self.window_sec
            and now >= float(v.get('blocked_until') or 0.0)
        ]
        for k in stale:
            self._entries.pop(k, None)
        while len(self._entries) > self.max_entries:
            oldest = min(self._entries.items(), key=lambda kv: float(kv[1].get('last_failure') or 0.0))[0]
            self._entries.pop(oldest, None)

    def check(self, client_key: str) -> tuple[bool, float]:
        key = str(client_key or 'unknown')
        with self._lock:
            now = float(self._clock())
            entry = self._entries.get(key)
            if not entry:
                return True, 0.0
            blocked_until = float(entry.get('blocked_until') or 0.0)
            if now < blocked_until:
                return False, blocked_until - now
            if (now - float(entry.get('last_failure') or 0.0)) > self.window_sec:
                self._entries.pop(key, None)
            return True, 0.0

    def record_failure(self, client_key: str) -> tuple[int, float]:
        key = str(client_key or 'unknown')
        with self._lock:
            now = float(self._clock())
            self._prune_locked(now)
            entry = self._entries.get(key)
            if not entry or (now - float(entry.get('last_failure') or 0.0)) > self.window_sec:
                entry = {'failures': 0, 'last_failure': now, 'blocked_until': 0.0}
                self._entries[key] = entry
            entry['failures'] = int(entry['failures']) + 1
            entry['last_failure'] = now
            backoff = 0.0
            if entry['failures'] >= self.max_failures:
                exp = min(entry['failures'] - self.max_failures, 10)
                backoff = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** exp))
                entry['blocked_until'] = now + backoff
            return int(entry['failures']), backoff

    def record_success(self, client_key: str) -> None:
        with self._lock:
            self._entries.pop(str(client_key or 'unknown'), None)


_FORWARDED_HTTPS_RE = re.compile(r'(?:^|[;,\s])proto=https(?=$|[;,\s])', re.IGNORECASE)


def _login_client_key(request) -> str:
    peer = str(getattr(request, 'remote', '') or '').strip()
    if _is_loopback_host(peer):
        xff = str(request.headers.get('X-Forwarded-For') or '').strip()
        if xff:
            first = xff.split(',', 1)[0].strip()
            if first:
                return first[:128]
    return peer or 'unknown'


def _signal_self_graceful_shutdown(root: Path) -> bool:
    """Trigger graceful in-process shutdown matching desktop.py's Windows Stop Event or POSIX SIGTERM."""
    if os.name == 'nt':
        try:
            import ctypes
            digest = hashlib.sha256(str(Path(root).resolve()).casefold().encode()).hexdigest()[:16]
            event_name = f'Local\\AetherHubStop_{digest}'
            k32 = ctypes.windll.kernel32
            k32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
            k32.OpenEventW.restype = ctypes.c_void_p
            k32.SetEvent.argtypes = [ctypes.c_void_p]
            k32.SetEvent.restype = ctypes.c_int
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.c_int
            handle = k32.OpenEventW(0x0002, False, event_name)
            if handle:
                try:
                    if k32.SetEvent(handle):
                        return True
                finally:
                    k32.CloseHandle(handle)
        except Exception:
            pass
    try:
        sig = signal.SIGTERM if os.name != 'nt' else signal.SIGINT
        os.kill(os.getpid(), sig)
        return True
    except Exception:
        return False


def _is_https_request(request) -> bool:
    if getattr(request, 'secure', False) or str(getattr(request, 'scheme', '') or '').lower() == 'https':
        return True
    xfp = str(request.headers.get('X-Forwarded-Proto') or '').strip()
    if xfp:
        first_proto = xfp.split(',', 1)[0].strip().lower()
        if first_proto == 'https':
            return True
    fwd = str(request.headers.get('Forwarded') or '').strip()
    if fwd and _FORWARDED_HTTPS_RE.search(fwd):
        return True
    return False


def _save_config_file(manager, config):
    if (manager.root and (manager.root / 'config.json').exists()) or config.get('workbench_root'):
        target = Path(config.get('workbench_root', manager.root)) / 'config.json'
        atomic_json(target, {k: v for k, v in config.items() if k != 'workbench_root'})


_PROXY_FORWARD_HEADERS = (
    'X-Forwarded-For',
    'X-Real-IP',
    'Forwarded',
    'CF-Connecting-IP',
    'True-Client-IP',
    'X-Forwarded-Host',
)


def _is_loopback_host(host: str) -> bool:
    h = str(host or '').strip().lower().strip('[]')
    if h in {'127.0.0.1', 'localhost', 'localhost.localdomain', '::1', ''}:
        return True
    if h.endswith('.localhost'):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _is_strict_loopback_request(request, config) -> bool:
    """Return True only when server bind host, peer IP, and Host header are direct loopback with zero proxy headers."""
    bind_host = str((config or {}).get('host') or '127.0.0.1').strip() or '127.0.0.1'
    if not _is_loopback_host(bind_host):
        return False
    for hdr in _PROXY_FORWARD_HEADERS:
        if request.headers.get(hdr):
            return False
    peer = str(request.remote or '').strip().strip('[]')
    if not peer:
        return False
    try:
        if not ipaddress.ip_address(peer).is_loopback:
            return False
    except ValueError:
        return False
    req_host = str(request.host or '').strip()
    if not req_host:
        return False
    parsed_host = (urlsplit(f'http://{req_host}').hostname or '').strip().lower()
    if not parsed_host:
        return False
    return _is_loopback_host(parsed_host)


def _configure_keepalive_socket(sock):
    raw = getattr(sock, '_sock', sock)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    except (OSError, AttributeError):
        pass
    if sys.platform == 'win32' and hasattr(socket, 'SIO_KEEPALIVE_VALS') and hasattr(raw, 'ioctl'):
        try:
            raw.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 30000, 10000))
        except (OSError, AttributeError):
            pass
    else:
        for opt_name, val in (('TCP_KEEPIDLE', 30), ('TCP_KEEPALIVE', 30), ('TCP_KEEPINTVL', 10), ('TCP_KEEPCNT', 3)):
            opt = getattr(socket, opt_name, None)
            if opt is not None:
                try:
                    raw.setsockopt(socket.IPPROTO_TCP, opt, val)
                except (OSError, AttributeError):
                    pass
    return sock


def _keepalive_socket_factory(addr_info):
    family, sock_type, proto, *_ = addr_info
    sock = socket.socket(family=family, type=sock_type, proto=proto)
    return _configure_keepalive_socket(sock)


class _KeepaliveTCPConnector(TCPConnector):
    """TCPConnector ensuring OS-level SO_KEEPALIVE so half-open sockets fail fast after sleep/network changes."""

    async def _wrap_create_connection(self, *args, **kwargs):
        transport, proto = await super()._wrap_create_connection(*args, **kwargs)
        if getattr(self, '_socket_factory', None) is None:
            sock = transport.get_extra_info('socket')
            if sock is not None:
                _configure_keepalive_socket(sock)
        return transport, proto


def _resolve_custom_ca_bundle() -> str | None:
    for env_key in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE'):
        raw = os.environ.get(env_key, '').strip()
        if raw and Path(raw).is_file():
            return raw
    return None


def _build_http_client(*, remote: bool) -> ClientSession:
    """Create loopback-direct or proxy/CA-aware aiohttp ClientSession with TCP SO_KEEPALIVE."""
    connector_kwargs: dict = {'enable_cleanup_closed': True}
    if remote:
        ca_bundle = _resolve_custom_ca_bundle()
        if ca_bundle:
            try:
                connector_kwargs['ssl'] = ssl.create_default_context(cafile=ca_bundle)
            except (OSError, ssl.SSLError) as exc:
                log.warning('Failed to load custom CA bundle %s: %s', ca_bundle, exc)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='enable_cleanup_closed ignored.*', category=DeprecationWarning)
        try:
            connector = _KeepaliveTCPConnector(socket_factory=_keepalive_socket_factory, **connector_kwargs)
        except TypeError:
            connector = _KeepaliveTCPConnector(**connector_kwargs)
    return ClientSession(
        connector=connector,
        trust_env=bool(remote),
        timeout=ClientTimeout(total=None, sock_connect=10, sock_read=300),
    )


def http_client_for_url(app: web.Application, url: str) -> ClientSession:
    """Select the direct loopback ClientSession or the proxy/CA-aware remote ClientSession by target host."""
    try:
        host = (urlsplit(str(url or '')).hostname or '').strip().lower()
    except ValueError:
        host = ''
    if _is_loopback_host(host):
        if HTTP_LOCAL_CLIENT_KEY in app:
            return app[HTTP_LOCAL_CLIENT_KEY]
        return app[HTTP_CLIENT_KEY]
    if HTTP_REMOTE_CLIENT_KEY in app:
        return app[HTTP_REMOTE_CLIENT_KEY]
    return app[HTTP_CLIENT_KEY]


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
    allowed_origins = {f'http://127.0.0.1:{bind_port}', f'http://localhost:{bind_port}'}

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
    delivery._platforms_provider = lambda: compute.platforms.copy()
    delivery._colab_registry = colab_registry
    colab_queue = ColabAcquireQueue(config, root=manager.root, registry=colab_registry, broadcast=broadcast)
    cloud_tasks = CloudTaskManager(config, root=manager.root, colab_registry=colab_registry, delivery=delivery, broadcast=broadcast)

    def _on_concierge_auth(_provider: str) -> None:
        compute.invalidate()
        broadcast('state')

    auth_concierge = AuthConciergeManager(
        config,
        root=manager.root,
        on_authenticated=_on_concierge_auth,
        status_provider=lambda: {'platforms': compute.platforms.copy()},
    )
    app[COLAB_REGISTRY_KEY] = colab_registry
    app[COLAB_QUEUE_KEY] = colab_queue
    app[CLOUD_TASKS_KEY] = cloud_tasks
    app[AUTH_CONCIERGE_KEY] = auth_concierge
    login_limiter = LoginRateLimiter()
    app[LOGIN_RATE_LIMITER_KEY] = login_limiter
    traffic_heartbeat = gateway_v1.TrafficHeartbeat()
    app[gateway_v1.TRAFFIC_HEARTBEAT_KEY] = traffic_heartbeat

    async def refresh_local(force=False):
        if force or local_cache['snapshot'] is None or time.monotonic() - local_cache['checked_at'] > 45:
            snap = await asyncio.to_thread(compute_local.inspect_local, config)
            local_cache['snapshot'] = snap
            local_cache['checked_at'] = time.monotonic()
        return local_cache['snapshot']

    cloud_task_poll_state: dict[str, float | None] = {'last_mono': None}

    async def run_refresh_once(*, now_mono: float | None = None):
        loop = asyncio.get_running_loop()
        ts_mono = float(time.monotonic() if now_mono is None else now_mono)

        try:
            if delivery.sync_from_disk():
                broadcast('release')
        except Exception as exc:
            log.warning('refresh_loop delivery.sync_from_disk failed: %s', exc)

        services_snap = {}
        try:
            services_snap = delivery.services_snapshot()
        except Exception as exc:
            log.warning('refresh_loop delivery.services_snapshot failed: %s', exc)

        if not probe_state['paused']:
            probed_services = None
            try:
                # Traffic-as-heartbeat: skip active /v1/models probes for nodes with inflight traffic
                # or a successful 2xx response within the last 15s (prevents probe-killing long Prefill).
                skip_reasons: dict[str, str] = {}
                for sid, svc in (services_snap or {}).items():
                    if not isinstance(svc, dict) or svc.get('status') != 'ready':
                        continue
                    if metrics.inflight_count(sid) > 0:
                        skip_reasons[sid] = 'inflight'
                        continue
                    active_recent, reason = traffic_heartbeat.is_active_or_recent(
                        sid,
                        now_mono=ts_mono,
                        recent_sec=_TRAFFIC_HEARTBEAT_SKIP_SEC,
                    )
                    if active_recent:
                        skip_reasons[sid] = reason

                if skip_reasons:
                    try:
                        services = await asyncio.to_thread(
                            providers.probe,
                            config,
                            skip_service_ids=set(skip_reasons.keys()),
                        )
                    except TypeError:
                        services = await asyncio.to_thread(providers.probe, config)
                else:
                    services = await asyncio.to_thread(providers.probe, config)

                if not isinstance(services, dict):
                    services = {}
                for sid, skip_reason in skip_reasons.items():
                    failure_counts[sid] = 0
                    services[sid] = {
                        'ready': True,
                        'label': '在线',
                        'status_code': 200,
                        'consecutive_failures': 0,
                        'unreachable': False,
                        'skipped_probe': True,
                        'skip_reason': skip_reason,
                    }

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
                probed_services = services
            except Exception as exc:
                health['checking'] = False
                log.warning('refresh_loop providers.probe failed: %s', exc)

            if probed_services is not None:
                try:
                    await loop.run_in_executor(
                        reconciler.executor,
                        reconciler.tick,
                        services_snap,
                        probed_services,
                    )
                except Exception as exc:
                    log.warning('refresh_loop reconciler.tick failed: %s', exc)

                health.update(services=probed_services, checked_at=time.time(), checking=False, paused=False)

            current_health_services = probed_services if probed_services is not None else (health.get('services') or {})
            try:
                await asyncio.to_thread(guardian.tick, health_services=current_health_services)
            except Exception as exc:
                log.warning('refresh_loop guardian.tick failed: %s', exc)

            try:
                await refresh_local(force=False)
            except Exception as exc:
                log.warning('refresh_loop refresh_local failed: %s', exc)

            if probed_services is not None:
                try:
                    broadcast('health')
                except Exception:
                    pass
        else:
            health.update(checking=False, paused=True)

        # Throttled background cloud task poll (~45s): always runs even when status probes are paused,
        # so finished Colab background tasks transition to terminal state and release paid leases.
        try:
            last_poll = cloud_task_poll_state['last_mono']
            if last_poll is None or (ts_mono - last_poll) >= _CLOUD_TASK_POLL_INTERVAL_SEC:
                tasks_list = await asyncio.to_thread(cloud_tasks.list_tasks, limit=50)
                active_tids = [
                    str(t['task_id'])
                    for t in (tasks_list or [])
                    if isinstance(t, dict) and t.get('task_id') and t.get('stage') in CLOUD_TASK_ACTIVE_STAGES
                ]
                if active_tids:
                    cloud_task_poll_state['last_mono'] = ts_mono
                    any_terminal = False
                    for tid in active_tids:
                        try:
                            polled = await asyncio.to_thread(cloud_tasks.poll_task, tid, tail_lines=1)
                            stage_after = (
                                (polled.get('task') or {}).get('stage')
                                if isinstance(polled, dict)
                                else None
                            )
                            if stage_after and stage_after not in CLOUD_TASK_ACTIVE_STAGES:
                                any_terminal = True
                        except Exception as exc:
                            log.warning('refresh_loop cloud_tasks.poll_task(%s) failed: %s', tid, exc)
                    if any_terminal:
                        try:
                            broadcast('state')
                        except Exception:
                            pass
        except Exception as exc:
            log.warning('refresh_loop cloud_tasks background poll failed: %s', exc)

        # Gather active Colab deployments & service telemetry upfront so BOTH keepalive and lease ticks stay aligned.
        active_deploy_endpoints: set[str] = set()
        active_deploy_accounts: set[str] = set()
        try:
            with delivery.lock:
                for batch in (delivery.data.get('batches') or {}).values():
                    for row in (batch.get('rows') or []):
                        if not isinstance(row, dict):
                            continue
                        if row.get('state') not in {'queued', 'running'}:
                            continue
                        if row.get('machine') not in {'colab-a100', 'colab-t4'}:
                            continue
                        row_ep = str(row.get('target_colab_endpoint') or '').strip()
                        if row_ep:
                            active_deploy_endpoints.add(row_ep)
                        plan = row.get('placement_plan') if isinstance(row.get('placement_plan'), dict) else {}
                        plan_ep = str(plan.get('target_colab_endpoint') or '').strip()
                        if plan_ep:
                            active_deploy_endpoints.add(plan_ep)
                        row_acc = str(row.get('colab_account') or plan.get('target_colab_account') or '').strip()
                        if row_acc:
                            active_deploy_accounts.add(row_acc)
        except Exception as exc:
            log.warning('refresh_loop active_deploy scan failed: %s', exc)

        # Paid Colab safety valve & keepalive: isolated and ALWAYS runs even when probes are paused.
        try:
            ka_kwargs = {
                'metrics_snapshot': metrics.snapshot(),
                'health_services': health.get('services') or {},
                'delivery': delivery,
                'colab_registry': colab_registry,
            }
            if active_deploy_endpoints:
                ka_kwargs['active_deploy_endpoints'] = active_deploy_endpoints
            if active_deploy_accounts:
                ka_kwargs['active_deploy_accounts'] = active_deploy_accounts
            await asyncio.to_thread(
                compute_colab.ping_paid_colab_keepalive,
                config,
                services_snap,
                **ka_kwargs,
            )
        except Exception as exc:
            log.warning('refresh_loop ping_paid_colab_keepalive failed: %s', exc)

        # Colab warm-lease dead-man's switch: isolated and ALWAYS runs even when probes are paused.
        try:
            active_endpoints = await asyncio.to_thread(cloud_tasks.active_colab_endpoints)
            metrics_snap = metrics.snapshot()
            metrics_svcs = metrics_snap.get('services') if isinstance(metrics_snap, dict) else {}
            active_svc_endpoints: set[str] = set()
            svc_last_used_by_ep: dict[str, float] = {}
            for sid, svc in (services_snap or {}).items():
                if not isinstance(svc, dict) or svc.get('status') != 'ready':
                    continue
                if svc.get('machine') not in {'colab-a100', 'colab-t4'}:
                    continue
                _, ep, _, _ = compute_colab._resolve_colab_service_meta(config, svc)
                if not ep:
                    continue
                # Non-/v1 ready services (e.g., ComfyUI / WebApp) bypass gateway_v1 metrics; protect them while ready.
                if str(svc.get('kind') or '').strip().lower() in {'image', 'webapp'}:
                    active_svc_endpoints.add(ep)
                m_info = metrics_svcs.get(sid) if isinstance(metrics_svcs, dict) else None
                if isinstance(m_info, dict):
                    if int(m_info.get('inflight') or 0) > 0:
                        active_svc_endpoints.add(ep)
                    lu = m_info.get('last_used_at')
                    if isinstance(lu, (int, float)) and lu > 0:
                        prev_lu = svc_last_used_by_ep.get(ep, 0.0)
                        if float(lu) > prev_lu:
                            svc_last_used_by_ep[ep] = float(lu)
            tick_kwargs = {'active_task_endpoints': active_endpoints}
            if active_svc_endpoints:
                tick_kwargs['active_service_endpoints'] = active_svc_endpoints
            if active_deploy_endpoints:
                tick_kwargs['active_deploy_endpoints'] = active_deploy_endpoints
            if active_deploy_accounts:
                tick_kwargs['active_deploy_accounts'] = active_deploy_accounts
            if svc_last_used_by_ep:
                tick_kwargs['service_last_used_by_endpoint'] = svc_last_used_by_ep
            await asyncio.to_thread(
                colab_registry.tick_leases,
                **tick_kwargs,
            )
        except Exception as exc:
            log.warning('refresh_loop colab_registry.tick_leases failed: %s', exc)

    app[REFRESH_ONCE_KEY] = run_refresh_once

    async def refresh_loop(app):
        while True:
            await run_refresh_once()
            await asyncio.sleep(8)

    async def lifecycle(app):
        loop_ref['loop'] = asyncio.get_running_loop()
        app[HTTP_LOCAL_CLIENT_KEY] = _build_http_client(remote=False)
        app[HTTP_REMOTE_CLIENT_KEY] = _build_http_client(remote=True)
        await asyncio.to_thread(bridge_mgr.cleanup_stale_pid_files)
        bridge_mgr.start()
        set_active_bridge_manager(bridge_mgr)
        update_cancel = threading.Event()
        if not probe_state['paused']:
            try:
                await asyncio.to_thread(bridge_mgr.reconcile_bridges, delivery.services_snapshot())
            except Exception:
                pass
            compute_update_check.start_background_update_check(
                manager.root,
                config=config,
                on_complete=lambda _res: broadcast('state'),
                cancel_event=update_cancel,
            )
        task = asyncio.create_task(refresh_loop(app))
        yield
        update_cancel.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await compute.close()
        auth_concierge.shutdown()
        for client_key in (HTTP_LOCAL_CLIENT_KEY, HTTP_REMOTE_CLIENT_KEY):
            sess = app.get(client_key)
            if sess is not None and not sess.closed:
                await sess.close()
        reconciler.shutdown(wait=False)
        colab_queue.shutdown(wait=False)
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
            'update': compute_update_check.cached_update_status(manager.root, config=config),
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
            'radeon_queue': reconciler.queue_status_snapshot(),
            'radeon_guard': reconciler.guard_snapshot(),
            'colab_queue': colab_queue.status(),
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
        client_key = _login_client_key(request)
        allowed, retry_after = login_limiter.check(client_key)
        if not allowed:
            wait_sec = max(1, int(math.ceil(retry_after)))
            return web.json_response(
                {
                    'authenticated': False,
                    'error': f'登录尝试过于频繁，请在 {wait_sec} 秒后重试。',
                    'retry_after': wait_sec,
                },
                status=429,
                headers={'Retry-After': str(wait_sec)},
            )
        try:
            body = await request.json()
        except Exception:
            body = {}
        cand = str((body or {}).get('token') or '').strip()
        if not cand or not secrets.compare_digest(cand, admin_token):
            login_limiter.record_failure(client_key)
            return web.json_response({'authenticated': False, 'error': '口令无效。'}, status=401)
        login_limiter.record_success(client_key)
        resp = web.json_response({'authenticated': True})
        resp.set_cookie(
            'aetherhub_admin',
            admin_token,
            httponly=True,
            secure=_is_https_request(request),
            samesite='Lax',
            path='/',
        )
        return resp

    async def internal_shutdown(request):
        peer = str(request.remote or '').strip()
        if (
            not _is_loopback_host(peer)
            or request.headers.get('X-Forwarded-For')
            or request.headers.get('Forwarded')
            or request.headers.get('X-Real-IP')
        ):
            raise web.HTTPForbidden()
        loop = asyncio.get_running_loop()
        hook = app.get(SHUTDOWN_HOOK_KEY)
        if callable(hook):
            loop.call_later(0.02, hook)
        else:
            loop.call_later(0.05, _signal_self_graceful_shutdown, manager.root)
        return web.json_response({'ok': True, 'shutting_down': True})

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

    async def update_status(request):
        refresh = str(request.query.get('refresh', '')).strip().lower() in {'1', 'true', 'yes'}
        if refresh:
            info = await asyncio.to_thread(
                compute_update_check.check_for_updates,
                manager.root,
                config=config,
                force=True,
            )
            broadcast('state')
        else:
            info = compute_update_check.cached_update_status(manager.root, config=config)
        return web.json_response(info)

    def _collect_live_active_workloads() -> list[str]:
        active: list[str] = []
        try:
            for sid, svc in (delivery.services_snapshot() or {}).items():
                if isinstance(svc, dict) and svc.get('status') in {'ready', 'running', 'starting', 'reloading'}:
                    label = svc.get('title') or sid or 'model'
                    machine = svc.get('machine') or ''
                    active.append(f'service:{label} ({machine})' if machine else f'service:{label}')
        except Exception:
            pass
        try:
            rel_snap = delivery.snapshot() or {}
            for batch in (rel_snap.get('batches') or [])[:6]:
                for row in (batch.get('rows') or []) if isinstance(batch, dict) else []:
                    if isinstance(row, dict) and row.get('state') in {'queued', 'running', 'withdrawing'}:
                        active.append(f"deployment:{row.get('title') or row.get('model') or 'pending'}")
        except Exception:
            pass
        try:
            for job in (manager.recent() or [])[:10]:
                if isinstance(job, dict) and job.get('state') in {'queued', 'running'}:
                    active.append(f"job:{job.get('action') or job.get('id') or 'running'}")
        except Exception:
            pass
        try:
            for task in (cloud_tasks.list_tasks(limit=15) or []):
                if isinstance(task, dict) and task.get('stage') in CLOUD_TASK_ACTIVE_STAGES:
                    active.append(f"cloud_task:{task.get('label') or task.get('task_id') or 'running'}")
        except Exception:
            pass
        try:
            q_snap = colab_queue.status() or {}
            if q_snap.get('running'):
                active.append('colab_queue:active')
        except Exception:
            pass
        return list(dict.fromkeys(active))

    async def update_apply(request):
        if not _is_strict_loopback_request(request, config):
            return web.json_response(
                {
                    'ok': False,
                    'status': 'forbidden',
                    'error': '安全限制：仅允许本机回环桌面环境执行一键更新与重启。',
                },
                status=403,
            )
        body: dict = {}
        if request.can_read_body:
            raw_text = (await request.text()).strip()
            if raw_text:
                try:
                    parsed = json.loads(raw_text)
                except Exception:
                    return web.json_response(
                        {'ok': False, 'status': 'invalid_argument', 'error': '请求体不是有效的 JSON 对象。'},
                        status=400,
                    )
                if not isinstance(parsed, dict):
                    return web.json_response(
                        {'ok': False, 'status': 'invalid_argument', 'error': '请求体必须为 JSON 对象。'},
                        status=400,
                    )
                body = parsed
        if 'force' in body and not isinstance(body['force'], bool):
            return web.json_response(
                {'ok': False, 'status': 'invalid_argument', 'error': 'force 参数必须为布尔值（true/false）。'},
                status=400,
            )
        force = bool(body.get('force', False))
        active_work = [] if force else await asyncio.to_thread(_collect_live_active_workloads)
        res = await asyncio.to_thread(
            compute_update_check.start_in_app_update,
            manager.root,
            config=config,
            force=force,
            active_work=active_work,
            parent_pid=os.getpid(),
        )
        if res.get('ok') and res.get('will_restart'):
            loop = asyncio.get_running_loop()
            hook = app.get(SHUTDOWN_HOOK_KEY)
            if callable(hook):
                loop.call_later(0.35, hook)
            else:
                loop.call_later(0.35, _signal_self_graceful_shutdown, manager.root)
            return web.json_response(res, status=200)
        if res.get('ok'):
            return web.json_response(res, status=200)
        st = str(res.get('status') or '')
        if st in {'busy', 'dirty_git_worktree', 'deps_changed'}:
            http_status = 409
        elif st in {'disabled', 'missing_tool'}:
            http_status = 400
        elif st in {'check_failed', 'staging_failed'}:
            http_status = 502
        else:
            http_status = 500
        return web.json_response(res, status=http_status)

    async def desktop_runtime_get(request):
        if not _is_strict_loopback_request(request, config):
            return web.json_response({'ok': False, 'supported': False}, status=403)
        import desktop as _desktop
        snap = await asyncio.to_thread(_desktop.collect_desktop_memory_snapshot, manager.root, config)
        return web.json_response({'ok': True, 'supported': True, **snap})

    async def desktop_mode_set(request):
        if not _is_strict_loopback_request(request, config):
            return web.json_response(
                {'ok': False, 'error': '安全限制：仅允许本机回环桌面环境切换运行模式。'},
                status=403,
            )
        try:
            body = await request.json() if request.can_read_body else {}
        except Exception:
            return web.json_response({'ok': False, 'error': '请求体不是有效的 JSON 对象。'}, status=400)
        if not isinstance(body, dict):
            return web.json_response({'ok': False, 'error': '请求体必须为 JSON 对象。'}, status=400)
        mode = str(body.get('mode') or '').strip().lower()
        if mode not in {'native', 'tray_browser'}:
            return web.json_response({'ok': False, 'error': 'mode 必须为 native 或 tray_browser。'}, status=400)
        suspend_sec = None
        if 'tray_suspend_sec' in body and body['tray_suspend_sec'] is not None:
            if isinstance(body['tray_suspend_sec'], bool) or not isinstance(body['tray_suspend_sec'], (int, float)):
                return web.json_response({'ok': False, 'error': 'tray_suspend_sec 必须为数字。'}, status=400)
            suspend_sec = float(body['tray_suspend_sec'])
        restart = bool(body.get('restart', False))
        if 'restart' in body and not isinstance(body['restart'], bool):
            return web.json_response({'ok': False, 'error': 'restart 必须为布尔值。'}, status=400)
        if restart:
            active_work = await asyncio.to_thread(_collect_live_active_workloads)
            if active_work and not bool(body.get('force', False)):
                return web.json_response(
                    {
                        'ok': False,
                        'status': 'busy',
                        'active_work': active_work,
                        'error': '当前有正在运行的模型或云卡任务，已保存模式偏好；下次重启生效或先停止服务后再切换重启。',
                    },
                    status=409,
                )
        import desktop as _desktop
        saved = await asyncio.to_thread(
            _desktop.save_desktop_mode_preference,
            manager.root,
            config,
            mode,
            tray_suspend_sec=suspend_sec,
        )
        if restart:
            await asyncio.to_thread(_desktop.spawn_mode_relaunch, manager.root, config, mode, parent_pid=os.getpid())
            loop = asyncio.get_running_loop()
            hook = app.get(SHUTDOWN_HOOK_KEY)
            if callable(hook):
                loop.call_later(0.35, hook)
            else:
                loop.call_later(0.35, _signal_self_graceful_shutdown, manager.root)
        return web.json_response({'ok': True, 'will_restart': restart, **saved})

    app.router.add_get('/api/auth/status', auth_status)
    app.router.add_post('/api/auth/login', auth_login)
    app.router.add_post('/api/internal/shutdown', internal_shutdown)
    app.router.add_get('/api/state', state)
    app.router.add_get('/api/update/status', update_status)
    app.router.add_post('/api/update/apply', update_apply)
    app.router.add_get('/api/desktop/runtime', desktop_runtime_get)
    app.router.add_post('/api/desktop/mode', desktop_mode_set)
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
        colab_queue=colab_queue,
        cloud_tasks=cloud_tasks,
        auth_concierge=auth_concierge,
        reconciler=reconciler,
    )
    ctx.http_client_for_url = http_client_for_url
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
