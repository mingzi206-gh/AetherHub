"""Generalized local loopback HTTP/SSE/WebSocket bridge over Radeon Notebook PTY."""
import argparse
import asyncio
import base64
import json
import logging
import os
from pathlib import Path
import re
import shlex
import ssl
import sys
import time
from urllib.parse import unquote, urlsplit
import uuid

from aiohttp import ClientSession, ClientTimeout, TCPConnector, WSMsgType, web
from multidict import CIMultiDict

ROOT = Path(__file__).resolve().parent.parent
PREFIX = 'AETHER_RELAY='
HOP = {
    'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
    'te', 'trailer', 'transfer-encoding', 'upgrade', 'host', 'cookie',
    'origin', 'content-length', 'set-cookie',
}
_ENV_PROXY_KEYS = ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy')
_LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}
_PROBE_PATHS = {'/v1/models', '/health', '/props'}
PORT_KEY = web.AppKey('port', int)
IN_PROCESS_KEY = web.AppKey('in_process', bool)
RELAY_KEY = web.AppKey('relay', object)
log = logging.getLogger('radeon-webapp-bridge')


def _has_explicit_env_proxy() -> bool:
    try:
        from gateway import has_explicit_env_proxy
        return bool(has_explicit_env_proxy())
    except Exception:
        return any(bool(os.environ.get(k, '').strip()) for k in _ENV_PROXY_KEYS)


def _build_remote_client_session(base_url: str = '', *, timeout: ClientTimeout | None = None) -> ClientSession:
    """Create an aiohttp ClientSession honoring sandbox HTTP(S)_PROXY & SSL_CERT_FILE while bypassing loopback."""
    host = (urlsplit(str(base_url or '')).hostname or '').strip().lower()
    is_loopback = host in _LOOPBACK_HOSTS
    use_proxy = (not is_loopback) and _has_explicit_env_proxy()
    connector = None
    if not is_loopback:
        ssl_ca = os.environ.get('SSL_CERT_FILE', '').strip()
        if ssl_ca and Path(ssl_ca).is_file():
            connector = TCPConnector(ssl=ssl.create_default_context(cafile=ssl_ca))
    return ClientSession(
        connector=connector,
        trust_env=use_proxy,
        timeout=timeout or ClientTimeout(total=30),
    )


def _load_bridge_config(config_path: Path | None, config: dict | None = None) -> dict:
    """Return a live config copy guaranteed to include workbench_root for ~/.aetherhub / uvx installs."""
    if isinstance(config, dict):
        cfg = dict(config)
        if not cfg.get('workbench_root') and config_path is not None:
            cfg['workbench_root'] = str(Path(config_path).resolve().parent)
        return cfg
    if config_path is None:
        return {'workbench_root': str(ROOT)}
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    if not isinstance(cfg, dict):
        cfg = {}
    cfg.setdefault('workbench_root', str(cfg_path.resolve().parent))
    return cfg


def _meta_to_base_headers(meta: dict) -> tuple[str, dict[str, str]]:
    base = (str(meta['origin']).rstrip('/') + '/' + str(meta['base']).lstrip('/')).rstrip('/') + '/'
    cookies = meta.get('cookies') or []
    headers = {
        'Cookie': '; '.join(c['name'] + '=' + c['value'] for c in cookies),
        'Origin': meta['origin'],
        'User-Agent': meta.get('user_agent', 'Mozilla/5.0'),
    }
    xsrf = next((unquote(c['value']) for c in cookies if c.get('name') == '_xsrf'), '')
    if xsrf:
        headers['X-XSRFToken'] = xsrf
    return base, headers


def _refresh_auth_if_needed(config_path: Path, config: dict | None = None):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import compute.radeon as radeon
    cfg = _load_bridge_config(config_path, config)
    radeon.radeon_notebook(cfg, lambda m: log.info('%s', m))


class Relay:
    def __init__(
        self,
        auth_path: Path,
        config_path: Path,
        remote_script: str,
        remote_port: int,
        *,
        config: dict | None = None,
        first_header_timeout: float = 120.0,
        stream_timeout: float = 1800.0,
        queue_maxsize: int = 64,
    ):
        self.auth_path = Path(auth_path)
        self.config_path = Path(config_path)
        self.config = dict(config) if isinstance(config, dict) else None
        self.remote_script = remote_script
        self.remote_port = int(remote_port)
        self.first_header_timeout = float(first_header_timeout)
        self.stream_timeout = float(stream_timeout)
        self.queue_maxsize = max(1, int(queue_maxsize))
        self.session = self.ws = self.reader = None
        self.terminal = None
        self.base = ''
        self.headers = {}
        self.queues = {}
        self.active_non_probe_ids: set[str] = set()
        self.buffer = ''
        self.connect_lock = asyncio.Lock()
        self.send_lock = asyncio.Lock()
        self.stamp = None
        self.last_activity: float = 0.0
        self.last_response_activity: float = 0.0
        self.last_error: str = ''
        self._consecutive_timeouts: int = 0

    def has_active_streams(self, *, exclude_id: str | None = None) -> bool:
        """Return True if at least one active non-probe inference/WebSocket stream is currently in flight."""
        return any(
            rid in self.queues and rid != exclude_id
            for rid in self.active_non_probe_ids
        )

    def note_activity(self):
        now = time.monotonic()
        self.last_activity = now
        self.last_response_activity = now
        self.last_error = ''
        self._consecutive_timeouts = 0

    async def record_timeout(self, reason: str = '', *, is_probe: bool = False) -> bool:
        reason_str = str(reason or '')
        is_probe_disconnect = reason_str.startswith('probe_disconnect')
        is_probe_event = bool(
            is_probe
            or is_probe_disconnect
            or any(reason_str.endswith(p) or f' {p}' in reason_str for p in _PROBE_PATHS)
        )
        # Never tear down the shared PTY WebSocket due to a health probe timeout/disconnect while
        # active inference streams are in flight (prevents killing long Prefill / SSE generations).
        if is_probe_event and self.has_active_streams():
            log.info(
                'Suppressing Radeon PTY relay reset on %s while %s active stream(s) are in flight',
                reason_str or 'probe',
                len(self.active_non_probe_ids),
            )
            return False
        if is_probe_disconnect and self.last_response_activity > 0.0 and (time.monotonic() - self.last_response_activity) < 15.0:
            log.info('Suppressing Radeon PTY relay reset on %s due to recent remote response activity', reason_str)
            return False

        self._consecutive_timeouts += 1
        self.last_error = f'timeout ({reason_str})' if reason_str else 'timeout'
        if self._consecutive_timeouts >= 2:
            log.warning(
                'Radeon PTY relay hit %s consecutive timeouts (%s); closing WebSocket for reconnect',
                self._consecutive_timeouts,
                reason_str or 'unknown',
            )
            self._consecutive_timeouts = 0
            await self.close()
            return True
        return False

    async def close(self):
        if self.reader and self.reader is not asyncio.current_task():
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        self.reader = None
        if self.ws:
            try:
                await self.ws.close()
            except Exception:
                pass
        self.ws = None
        if self.terminal and self.session:
            try:
                async with self.session.delete(
                    self.base + 'api/terminals/' + self.terminal,
                    headers=self.headers,
                    timeout=ClientTimeout(total=8),
                ):
                    pass
            except Exception:
                pass
        self.terminal = None
        if self.session:
            try:
                await self.session.close()
            except Exception:
                pass
        self.session = None

    async def connect(self):
        async with self.connect_lock:
            if not self.auth_path.exists():
                await asyncio.to_thread(_refresh_auth_if_needed, self.config_path, self.config)
            stamp = self.auth_path.stat().st_mtime_ns
            if self.ws and not self.ws.closed and self.reader and not self.reader.done() and self.stamp == stamp:
                return
            await self.close()
            try:
                for attempt in range(2):
                    meta = json.loads(self.auth_path.read_text(encoding='utf8'))
                    self.base, self.headers = _meta_to_base_headers(meta)
                    self.session = _build_remote_client_session(self.base, timeout=ClientTimeout(total=30))
                    async with self.session.post(
                        self.base + 'api/terminals', headers=self.headers, json={}, allow_redirects=False
                    ) as response:
                        if response.status in (401, 403) and attempt == 0:
                            await self.session.close()
                            self.session = None
                            await asyncio.to_thread(_refresh_auth_if_needed, self.config_path, self.config)
                            stamp = self.auth_path.stat().st_mtime_ns
                            continue
                        if response.status != 200:
                            raise RuntimeError(f'Notebook terminal authentication failed (HTTP {response.status})')
                        self.terminal = (await response.json())['name']
                        break
                self.ws = await self.session.ws_connect(
                    self.base + 'terminals/websocket/' + self.terminal,
                    headers=self.headers,
                    heartbeat=20.0,
                    max_msg_size=64 * 1024 * 1024,
                )
                greeting = ''
                deadline = asyncio.get_running_loop().time() + 12
                while asyncio.get_running_loop().time() < deadline:
                    try:
                        message = await asyncio.wait_for(self.ws.receive(), 3)
                    except asyncio.TimeoutError:
                        break
                    if message.type != WSMsgType.TEXT:
                        continue
                    packet = json.loads(message.data)
                    if packet[0] == 'stdout':
                        greeting += packet[1]
                        plain = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', greeting).rstrip()
                        if plain.endswith(('#', '$', '>')):
                            break
                command = (
                    f'stty -echo; exec /opt/venv/bin/python3 -u {shlex.quote(self.remote_script)} '
                    f'--port {int(self.remote_port)}\n'
                )
                await self.ws.send_json(['stdin', command])
                self.buffer = ''
                async with asyncio.timeout(30):
                    while True:
                        message = await self.ws.receive()
                        if message.type != WSMsgType.TEXT:
                            raise RuntimeError('Notebook relay startup failed')
                        for packet in self.decode(message.data):
                            if packet.get('event') == 'ready':
                                self.stamp = stamp
                                self.reader = asyncio.create_task(self.read_packets())
                                self.note_activity()
                                log.info('Connected Radeon PTY relay -> remote 127.0.0.1:%s', self.remote_port)
                                return
            except Exception as exc:
                self.last_error = f'{type(exc).__name__}: {exc}'[:200]
                await self.close()
                raise

    async def ping_jupyter_http(self) -> bool:
        """Issue an authenticated Jupyter HTTP request to genuinely refresh Radeon idle timers."""
        try:
            if not self.auth_path.exists():
                await asyncio.to_thread(_refresh_auth_if_needed, self.config_path, self.config)
            for attempt in range(2):
                meta = json.loads(self.auth_path.read_text(encoding='utf8'))
                base, headers = _meta_to_base_headers(meta)
                async with _build_remote_client_session(base, timeout=ClientTimeout(total=15)) as http:
                    async with http.get(base + 'api/terminals', headers=headers, allow_redirects=False) as resp:
                        if resp.status == 200:
                            self.base = base
                            self.headers = headers
                            self.last_activity = time.monotonic()
                            self.last_error = ''
                            return True
                        if resp.status in (401, 403) and attempt == 0:
                            await asyncio.to_thread(_refresh_auth_if_needed, self.config_path, self.config)
                            continue
                    async with http.get(base + 'api/status', headers=headers, allow_redirects=False) as resp2:
                        if resp2.status == 200:
                            self.base = base
                            self.headers = headers
                            self.last_activity = time.monotonic()
                            self.last_error = ''
                            return True
                        if resp2.status in (401, 403) and attempt == 0:
                            await asyncio.to_thread(_refresh_auth_if_needed, self.config_path, self.config)
                            continue
                        self.last_error = f'jupyter_http_{resp2.status}'
                        return False
            return False
        except Exception as exc:
            self.last_error = f'{type(exc).__name__}: {exc}'[:200]
            return False

    def decode(self, text):
        message = json.loads(text)
        if message[0] != 'stdout':
            return []
        self.buffer += message[1]
        packets = []
        while '\n' in self.buffer:
            line, self.buffer = self.buffer.split('\n', 1)
            at = line.find(PREFIX)
            if at >= 0:
                payload = line[at + len(PREFIX):]
                packets.append(json.loads(payload))
        return packets

    async def read_packets(self):
        try:
            async for message in self.ws:
                if message.type == WSMsgType.TEXT:
                    for packet in self.decode(message.data):
                        now = time.monotonic()
                        self.last_activity = now
                        self.last_response_activity = now
                        req_id = packet.get('id')
                        queue = self.queues.get(req_id)
                        if queue is not None:
                            try:
                                queue.put_nowait(packet)
                            except asyncio.QueueFull:
                                log.warning('Relay queue full for request %s; aborting slow consumer', req_id)
                                self.queues.pop(req_id, None)
                                while not queue.empty():
                                    try:
                                        queue.get_nowait()
                                    except asyncio.QueueEmpty:
                                        break
                                try:
                                    queue.put_nowait({'event': 'error', 'reason': 'queue_overflow'})
                                except asyncio.QueueFull:
                                    pass
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.last_error = f'{type(error).__name__}: {error}'[:200]
            log.warning('Notebook relay read failed: %s', type(error).__name__)
        finally:
            for queue in list(self.queues.values()):
                try:
                    queue.put_nowait({'event': 'error'})
                except asyncio.QueueFull:
                    try:
                        queue.get_nowait()
                        queue.put_nowait({'event': 'error'})
                    except Exception:
                        pass

    async def send(self, packet):
        data = json.dumps(packet, separators=(',', ':'), ensure_ascii=False) + '\n'
        try:
            async with self.send_lock:
                if not self.ws or self.ws.closed:
                    raise RuntimeError('Relay WebSocket is closed')
                for offset in range(0, len(data), 16384):
                    await self.ws.send_json(['stdin', data[offset:offset + 16384]])
                    if len(data) > 16384:
                        await asyncio.sleep(0.0005)
            self.last_activity = time.monotonic()
        except Exception as exc:
            self.last_error = f'{type(exc).__name__}: {exc}'[:200]
            await self.close()
            raise

    async def open(self, kind, *, is_probe: bool = False, **fields):
        await self.connect()
        identity = uuid.uuid4().hex
        queue = asyncio.Queue(maxsize=self.queue_maxsize)
        self.queues[identity] = queue
        if not is_probe:
            self.active_non_probe_ids.add(identity)
        try:
            await self.send({'id': identity, 'kind': kind, **fields})
        except Exception:
            self.queues.pop(identity, None)
            self.active_non_probe_ids.discard(identity)
            raise
        return identity, queue

    async def release(self, identity, kind):
        self.queues.pop(identity, None)
        self.active_non_probe_ids.discard(identity)
        if self.ws and not self.ws.closed:
            try:
                await self.send({'id': identity, 'kind': kind})
            except Exception:
                pass


def _allowed_host(request):
    port = request.app[PORT_KEY]
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
    return request.host in hosts


async def _handle_websocket(request):
    relay = request.app[RELAY_KEY]
    identity, queue = await relay.open('ws_open', path=request.rel_url.raw_path_qs)
    downstream = None
    try:
        first = await asyncio.wait_for(queue.get(), 30)
        if first.get('event') != 'ws_ready':
            return web.json_response({'error': 'Remote WebSocket unavailable'}, status=502)
        downstream = web.WebSocketResponse(max_msg_size=64 * 1024 * 1024)
        await downstream.prepare(request)

        async def upload():
            async for message in downstream:
                if message.type == WSMsgType.TEXT:
                    await relay.send({'id': identity, 'kind': 'ws_text', 'data': message.data})
                elif message.type == WSMsgType.BINARY:
                    await relay.send({
                        'id': identity,
                        'kind': 'ws_binary',
                        'data': base64.b64encode(message.data).decode(),
                    })

        async def download():
            while True:
                packet = await queue.get()
                event = packet['event']
                if event == 'ws_text':
                    await downstream.send_str(packet['data'])
                elif event == 'ws_binary':
                    await downstream.send_bytes(base64.b64decode(packet['data']))
                elif event in {'error', 'ws_end'}:
                    return

        tasks = [asyncio.create_task(upload()), asyncio.create_task(download())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return downstream
    finally:
        await relay.release(identity, 'ws_close')
        if downstream:
            await downstream.close()


async def forward(request):
    if not _allowed_host(request):
        return web.json_response({'error': 'Unexpected local host'}, status=403)
    if request.path == '/_bridge_health':
        relay = request.app[RELAY_KEY]
        return web.json_response({
            'status': 'ok',
            'local_port': request.app[PORT_KEY],
            'remote_port': relay.remote_port,
            'pid': os.getpid(),
            'connected': bool(relay.ws and not relay.ws.closed),
            'mode': 'in_process' if request.app.get(IN_PROCESS_KEY) else 'subprocess',
            'last_activity': float(getattr(relay, 'last_activity', 0.0) or 0.0),
            'last_error': str(getattr(relay, 'last_error', '') or ''),
        })
    if request.headers.get('Upgrade', '').lower() == 'websocket':
        return await _handle_websocket(request)
    identity = None
    response = None
    relay = request.app[RELAY_KEY]
    started = time.monotonic()
    is_probe = request.method == 'GET' and request.path in _PROBE_PATHS
    try:
        body = await request.read()
        if request.method == 'POST' and request.path in ('/prompt', '/api/prompt') and body:
            try:
                from compute import radeon_h3_guard
                prompt_payload = json.loads(body.decode('utf-8'))
            except Exception:
                prompt_payload = None
            if isinstance(prompt_payload, dict):
                decision = radeon_h3_guard.inspect_h3_prompt(prompt_payload)
                if decision.get('action') == 'block':
                    log.warning(
                        'Blocked unsafe Radeon MiniMax-H3 prompt before forwarding: %s',
                        decision.get('body', {}).get('error', {}).get('details', ''),
                    )
                    return web.json_response(decision['body'], status=int(decision.get('status', 400)))
                if decision.get('action') == 'clamp' and isinstance(decision.get('payload'), dict):
                    log.warning(
                        'Clamped Radeon MiniMax-H3 prompt to safe 55 GiB bounds: %s',
                        '; '.join(decision.get('adjustments') or []),
                    )
                    body = json.dumps(decision['payload'], ensure_ascii=False).encode('utf-8')
        identity, queue = await relay.open(
            'http',
            is_probe=is_probe,
            method=request.method,
            path=request.rel_url.raw_path_qs,
            headers={k: v for k, v in request.headers.items() if k.lower() not in HOP},
            body=base64.b64encode(body).decode() if body else '',
        )
        first_timeout = float(getattr(relay, 'first_header_timeout', 120.0))
        if is_probe:
            first_timeout = min(first_timeout, 15.0)
        stream_timeout = float(getattr(relay, 'stream_timeout', 1800.0))
        while True:
            wait_sec = first_timeout if response is None else stream_timeout
            packet = await asyncio.wait_for(queue.get(), wait_sec)
            event = packet['event']
            if event == 'headers':
                if hasattr(relay, 'note_activity'):
                    relay.note_activity()
                hdrs = CIMultiDict()
                raw_h = packet.get('headers') or []
                if isinstance(raw_h, dict):
                    for k, v in raw_h.items():
                        hdrs.add(k, v)
                else:
                    for k, v in raw_h:
                        hdrs.add(k, v)
                response = web.StreamResponse(status=packet['status'], headers=hdrs)
                await response.prepare(request)
            elif event == 'data' and response:
                await response.write(base64.b64decode(packet['data']))
            elif event == 'end' and response:
                await response.write_eof()
                return response
            elif event == 'error':
                raise RuntimeError(packet.get('reason') or 'Remote relay returned error')
    except asyncio.TimeoutError:
        log.warning('Bridge request timed out (%s %s)', request.method, request.path)
        if hasattr(relay, 'record_timeout'):
            await relay.record_timeout(f'{request.method} {request.path}', is_probe=is_probe)
        if response and response.prepared:
            if request.transport:
                request.transport.close()
            return response
        return web.json_response(
            {'error': 'Radeon Cloud service timed out; relay will reconnect automatically.'},
            status=502,
        )
    except (ConnectionResetError, asyncio.CancelledError):
        if (
            response is None
            and is_probe
            and (time.monotonic() - started) >= 2.5
            and hasattr(relay, 'record_timeout')
            and not (hasattr(relay, 'has_active_streams') and relay.has_active_streams(exclude_id=identity))
        ):
            asyncio.create_task(relay.record_timeout(f'probe_disconnect {request.path}', is_probe=True))
        raise
    except Exception as error:
        log.warning('Bridge request failed (%s %s): %s', request.method, request.path, type(error).__name__)
        if response and response.prepared:
            if request.transport:
                request.transport.close()
            return response
        return web.json_response(
            {'error': 'Radeon Cloud service unavailable; check remote server logs.'},
            status=502,
        )
    finally:
        if identity:
            await relay.release(identity, 'cancel')


def create_bridge_app(
    auth_path: Path,
    config_path: Path,
    remote_script: str,
    remote_port: int,
    local_port: int,
    *,
    relay_factory=None,
    config: dict | None = None,
    in_process: bool = False,
):
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app[PORT_KEY] = local_port
    app[IN_PROCESS_KEY] = bool(in_process)

    async def lifecycle(application):
        application[RELAY_KEY] = (
            relay_factory()
            if relay_factory is not None
            else Relay(auth_path, config_path, remote_script, remote_port, config=config)
        )
        yield
        await application[RELAY_KEY].close()

    app.cleanup_ctx.append(lifecycle)
    app.router.add_route('*', '/{path:.*}', forward)
    return app


def _write_pid_file(pid_path: Path):
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = pid_path.with_name(pid_path.name + '.tmp')
    tmp.write_text(str(os.getpid()), encoding='utf8')
    tmp.replace(pid_path)


def _clear_pid_file(pid_path: Path):
    try:
        if pid_path.is_file() and pid_path.read_text(encoding='utf8').strip() == str(os.getpid()):
            pid_path.unlink(missing_ok=True)
    except OSError:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description='AetherHub Radeon WebApp Loopback Bridge')
    parser.add_argument('--local-port', type=int, required=True)
    parser.add_argument('--remote-port', type=int, required=True)
    parser.add_argument('--remote-script', default='/workspace/radeon-pih3/terminal-relay.py')
    parser.add_argument('--config', default=str(ROOT / 'config.json'))
    parser.add_argument('--log-file', default='')
    parser.add_argument('--pid-file', default='')
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = _load_bridge_config(cfg_path)
    auth_path = Path(cfg.get('radeon_auth') or (Path(cfg['workbench_root']) / 'private/radeon/connection.json'))

    handlers = [logging.FileHandler(args.log_file, encoding='utf8')] if args.log_file else None
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=handlers)
    pid_path = Path(args.pid_file) if args.pid_file else None
    if pid_path:
        _write_pid_file(pid_path)
    app = create_bridge_app(
        auth_path,
        cfg_path,
        args.remote_script,
        args.remote_port,
        args.local_port,
        config=cfg,
        in_process=False,
    )
    try:
        web.run_app(app, host='127.0.0.1', port=args.local_port, access_log=None)
    finally:
        if pid_path:
            _clear_pid_file(pid_path)


if __name__ == '__main__':
    main()
