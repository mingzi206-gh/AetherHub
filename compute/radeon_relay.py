"""Parameterized HTTP / SSE / WebSocket relay running inside an authenticated Radeon Notebook PTY."""
import argparse
import asyncio
import base64
import json
import os
import sys
import tty

from aiohttp import ClientSession, ClientTimeout, WSMsgType
from yarl import URL

PREFIX = 'AETHER_RELAY='
OUTPUT = None
HOP = {
    'connection', 'keep-alive', 'proxy-authenticate', 'proxy-authorization',
    'te', 'trailer', 'transfer-encoding', 'upgrade', 'host', 'cookie',
    'origin', 'content-length', 'set-cookie',
}


def emit(value):
    data = memoryview((PREFIX + json.dumps(value, separators=(',', ':')) + '\n').encode())
    while data:
        written = os.write(OUTPUT, data)
        if written <= 0:
            raise OSError('PTY output made no progress')
        data = data[written:]


async def run_relay(remote_host: str, remote_port: int):
    global OUTPUT
    tty.setraw(sys.stdin.fileno())
    OUTPUT = os.open(os.ttyname(sys.stdout.fileno()), os.O_WRONLY | os.O_NOCTTY)
    reader = asyncio.StreamReader(limit=256 * 1024 * 1024)
    await asyncio.get_running_loop().connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), sys.stdin
    )
    tasks, sockets = {}, {}
    limit = asyncio.Semaphore(32)
    base_url = f'http://{remote_host}:{remote_port}'

    async with ClientSession(
        trust_env=False,
        auto_decompress=False,
        timeout=ClientTimeout(total=None, sock_connect=10, sock_read=3600),
    ) as session:

        async def http(packet):
            identity = packet['id']
            try:
                async with limit:
                    url = URL(base_url + packet['path'], encoded=True)
                    headers = {
                        k: v for k, v in packet.get('headers', {}).items()
                        if k.lower() not in HOP
                    }
                    body = base64.b64decode(packet.get('body', '')) if packet.get('body') else b''
                    async with session.request(
                        packet['method'], url, headers=headers, data=body, allow_redirects=False
                    ) as response:
                        resp_headers = [
                            [k, v] for k, v in response.raw_headers
                            if k.decode('latin1').lower() not in HOP
                        ]
                        emit({
                            'id': identity,
                            'event': 'headers',
                            'status': response.status,
                            'headers': [
                                [k.decode('latin1'), v.decode('latin1')] for k, v in resp_headers
                            ],
                        })
                        async for block in response.content.iter_any():
                            if not block:
                                continue
                            emit({
                                'id': identity,
                                'event': 'data',
                                'data': base64.b64encode(block).decode(),
                            })
                        emit({'id': identity, 'event': 'end'})
            except asyncio.CancelledError:
                raise
            except Exception as error:
                emit({'id': identity, 'event': 'error', 'error_type': type(error).__name__})
            finally:
                tasks.pop(identity, None)

        async def ws_open(packet):
            identity = packet['id']
            try:
                url = URL(base_url + packet['path'], encoded=True)
                async with session.ws_connect(url, max_msg_size=64 * 1024 * 1024) as socket:
                    sockets[identity] = socket
                    emit({'id': identity, 'event': 'ws_ready'})
                    async for message in socket:
                        if message.type == WSMsgType.TEXT:
                            emit({'id': identity, 'event': 'ws_text', 'data': message.data})
                        elif message.type == WSMsgType.BINARY:
                            emit({
                                'id': identity,
                                'event': 'ws_binary',
                                'data': base64.b64encode(message.data).decode(),
                            })
            except asyncio.CancelledError:
                raise
            except Exception as error:
                emit({'id': identity, 'event': 'error', 'error_type': type(error).__name__})
            finally:
                sockets.pop(identity, None)
                tasks.pop(identity, None)
                emit({'id': identity, 'event': 'ws_end'})

        emit({'event': 'ready', 'remote_port': remote_port})
        try:
            while line := await reader.readline():
                try:
                    packet = json.loads(line)
                    identity, kind = packet['id'], packet['kind']
                    if kind == 'http' and packet.get('path', '').startswith('/'):
                        tasks[identity] = asyncio.create_task(http(packet))
                    elif kind == 'ws_open' and packet.get('path', '').startswith('/'):
                        tasks[identity] = asyncio.create_task(ws_open(packet))
                    elif kind == 'ws_text' and identity in sockets:
                        await sockets[identity].send_str(packet['data'])
                    elif kind == 'ws_binary' and identity in sockets:
                        await sockets[identity].send_bytes(base64.b64decode(packet['data']))
                    elif kind in {'ws_close', 'cancel'}:
                        if identity in sockets:
                            await sockets[identity].close()
                        if identity in tasks:
                            tasks[identity].cancel()
                except Exception as error:
                    emit({
                        'id': packet.get('id') if isinstance(locals().get('packet'), dict) else None,
                        'event': 'error',
                        'error_type': type(error).__name__,
                    })
        finally:
            pending = list(tasks.values())
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description='AetherHub Radeon PTY HTTP/WS Relay')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    asyncio.run(run_relay(args.host, args.port))


if __name__ == '__main__':
    main()
