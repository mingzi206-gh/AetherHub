"""Generalized local Windows loopback HTTP/SSE/WebSocket bridge over Radeon Notebook PTY."""
import argparse
import asyncio
import base64
import json
import logging
import os
from pathlib import Path
import re
import shlex
import sys
from urllib.parse import unquote
import uuid

from aiohttp import ClientSession, ClientTimeout, WSMsgType, web
from multidict import CIMultiDict

ROOT = Path(__file__).resolve().parent.parent
PREFIX = 'AETHER_RELAY='
HOP = {
    'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
    'te', 'trailer', 'transfer-encoding', 'upgrade', 'host', 'cookie',
    'origin', 'content-length', 'set-cookie',
}
log = logging.getLogger('radeon-webapp-bridge')


def _refresh_auth_if_needed(config_path: Path):
    sys.path.insert(0, str(ROOT))
    import compute.radeon as radeon
    cfg = json.loads(config_path.read_text(encoding='utf8'))
    radeon.radeon_notebook(cfg, lambda m: log.info('%s', m))


class Relay:
    def __init__(self, auth_path: Path, config_path: Path, remote_script: str, remote_port: int):
        self.auth_path = auth_path
        self.config_path = config_path
        self.remote_script = remote_script
        self.remote_port = remote_port
        self.session = self.ws = self.reader = None
        self.terminal = None
        self.base = ''
        self.headers = {}
        self.queues = {}
        self.buffer = ''
        self.connect_lock = asyncio.Lock()
        self.send_lock = asyncio.Lock()
        self.stamp = None

    async def close(self):
        if self.reader and self.reader is not asyncio.current_task():
            self.reader.cancel()
            await asyncio.gather(self.reader, return_exceptions=True)
        self.reader = None
        if self.ws:
            await self.ws.close()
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
            await self.session.close()
        self.session = None

    async def connect(self):
        async with self.connect_lock:
            if not self.auth_path.exists():
                await asyncio.to_thread(_refresh_auth_if_needed, self.config_path)
            stamp = self.auth_path.stat().st_mtime_ns
            if self.ws and not self.ws.closed and self.reader and not self.reader.done() and self.stamp == stamp:
                return
            await self.close()
            for attempt in range(2):
                meta = json.loads(self.auth_path.read_text(encoding='utf8'))
                self.base = meta['origin'] + meta['base']
                self.headers = {
                    'Cookie': '; '.join(c['name'] + '=' + c['value'] for c in meta['cookies']),
                    'Origin': meta['origin'],
                    'User-Agent': meta.get('user_agent', 'Mozilla/5.0'),
                }
                xsrf = next((unquote(c['value']) for c in meta['cookies'] if c['name'] == '_xsrf'), '')
                if xsrf:
                    self.headers['X-XSRFToken'] = xsrf
                self.session = ClientSession(trust_env=False, timeout=ClientTimeout(total=30))
                async with self.session.post(
                    self.base + 'api/terminals', headers=self.headers, json={}, allow_redirects=False
                ) as response:
                    if response.status in (401, 403) and attempt == 0:
                        await self.session.close()
                        self.session = None
                        await asyncio.to_thread(_refresh_auth_if_needed, self.config_path)
                        stamp = self.auth_path.stat().st_mtime_ns
                        continue
                    if response.status != 200:
                        raise RuntimeError(f'Notebook terminal authentication failed (HTTP {response.status})')
                    self.terminal = (await response.json())['name']
                    break
            self.ws = await self.session.ws_connect(
                self.base + 'terminals/websocket/' + self.terminal,
                headers=self.headers,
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
                            log.info('Connected Radeon PTY relay -> remote 127.0.0.1:%s', self.remote_port)
                            return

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
                        queue = self.queues.get(packet.get('id'))
                        if queue is not None:
                            queue.put_nowait(packet)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            log.warning('Notebook relay read failed: %s', type(error).__name__)
        finally:
            for queue in list(self.queues.values()):
                queue.put_nowait({'event': 'error'})

    async def send(self, packet):
        data = json.dumps(packet, separators=(',', ':'), ensure_ascii=False) + '\n'
        async with self.send_lock:
            for offset in range(0, len(data), 16384):
                await self.ws.send_json(['stdin', data[offset:offset + 16384]])
                if len(data) > 16384:
                    await asyncio.sleep(0.0005)

    async def open(self, kind, **fields):
        await self.connect()
        identity = uuid.uuid4().hex
        queue = asyncio.Queue()
        self.queues[identity] = queue
        try:
            await self.send({'id': identity, 'kind': kind, **fields})
        except Exception:
            self.queues.pop(identity, None)
            raise
        return identity, queue

    async def release(self, identity, kind):
        self.queues.pop(identity, None)
        if self.ws and not self.ws.closed:
            try:
                await self.send({'id': identity, 'kind': kind})
            except Exception:
                pass


def _allowed_host(request):
    port = request.app['port']
    hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
    return request.host in hosts


async def _handle_websocket(request):
    relay = request.app['relay']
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
        relay = request.app['relay']
        return web.json_response({
            'status': 'ok',
            'local_port': request.app['port'],
            'remote_port': relay.remote_port,
            'pid': os.getpid(),
            'connected': bool(relay.ws and not relay.ws.closed),
        })
    if request.headers.get('Upgrade', '').lower() == 'websocket':
        return await _handle_websocket(request)
    identity = None
    response = None
    relay = request.app['relay']
    try:
        body = await request.read()
        identity, queue = await relay.open(
            'http',
            method=request.method,
            path=request.rel_url.raw_path_qs,
            headers={k: v for k, v in request.headers.items() if k.lower() not in HOP},
            body=base64.b64encode(body).decode() if body else '',
        )
        while True:
            packet = await asyncio.wait_for(queue.get(), 1800)
            event = packet['event']
            if event == 'headers':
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
                raise RuntimeError('Remote relay returned error')
    except (ConnectionResetError, asyncio.CancelledError):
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
):
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app['port'] = local_port

    async def lifecycle(application):
        application['relay'] = (
            relay_factory()
            if relay_factory is not None
            else Relay(auth_path, config_path, remote_script, remote_port)
        )
        yield
        await application['relay'].close()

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
    cfg = json.loads(cfg_path.read_text(encoding='utf8'))
    auth_path = Path(cfg.get('radeon_auth') or (ROOT / 'private/radeon/connection.json'))

    handlers = [logging.FileHandler(args.log_file, encoding='utf8')] if args.log_file else None
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=handlers)
    pid_path = Path(args.pid_file) if args.pid_file else None
    if pid_path:
        _write_pid_file(pid_path)
    app = create_bridge_app(auth_path, cfg_path, args.remote_script, args.remote_port, args.local_port)
    try:
        web.run_app(app, host='127.0.0.1', port=args.local_port, access_log=None)
    finally:
        if pid_path:
            _clear_pid_file(pid_path)


if __name__ == '__main__':
    main()
