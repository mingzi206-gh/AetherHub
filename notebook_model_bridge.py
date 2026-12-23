"""Private loopback model proxy over the owner's authenticated Notebook gateway."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
from pathlib import Path
import sys
import threading
from urllib.parse import urlsplit

import requests

from gateway import atomic_json, session

ALLOWED = {'/v1/models', '/v1/chat/completions', '/health', '/props'}
REFRESH_LOCK = threading.Lock()


def refresh_gateway(config, state, client):
    with REFRESH_LOCK:
        entry = json.loads(Path(config['token_entry']).read_text(encoding='utf8'))
        token = entry['tokenResponse']['Data']['Result']['Token']
        response = client.get(state['login_base'] + 'gateway-login', params={'token': token},
                              allow_redirects=False, timeout=(10, 25))
        if response.status_code != 204:
            return False
        cookies = requests.utils.dict_from_cookiejar(client.cookies)
        cookies.update(requests.utils.dict_from_cookiejar(response.cookies))
        # The persisted gateway uses flat cookies. Remove stale domainless
        # duplicates before retrying with cookies set by this login response.
        client.cookies.clear()
        client.cookies.update(cookies)
        state['cookies'] = cookies
        atomic_json(config['gateway_session'], state)
        return True


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        if not getattr(self, '_body_drained', False):
            try:
                unread = int(self.headers.get('Content-Length', '0') or 0)
            except (TypeError, ValueError):
                unread = 0
            if 0 < unread <= 65536:
                try:
                    self.rfile.read(unread)
                except Exception:
                    pass
            self._body_drained = True
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True
        self.wfile.write(data)
        self.wfile.flush()

    def do_GET(self):
        self.forward()

    def do_POST(self):
        self.forward()

    def forward(self):
        path = urlsplit(self.path).path
        ollama_ps = self.path == '/api/ps' and self.command == 'GET'
        if path == '/api/ps' and self.path != '/api/ps':
            return self.reply(404, {'error': {'message': 'Unknown model API path'}})
        if self.path == '/api/ps' and self.command != 'GET':
            return self.reply(405, {'error': {'message': 'Method not allowed'}})
        if path not in ALLOWED and not ollama_ps:
            return self.reply(404, {'error': {'message': 'Unknown model API path'}})
        config = json.loads(self.server.config_file.read_text(encoding='utf8'))
        if ollama_ps and config.get('engine') != 'ollama':
            return self.reply(404, {'error': {'message': 'Unknown model API path'}})
        if path != '/health' and not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + config['api_key']):
            return self.reply(401, {'error': {'message': 'Invalid model API key'}})
        if self.command == 'POST' and path != '/v1/chat/completions':
            return self.reply(405, {'error': {'message': 'Method not allowed'}})
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            return self.reply(400, {'error': {'message': 'Invalid request length'}})
        if not 0 <= length <= 16 * 1024 * 1024:
            return self.reply(413, {'error': {'message': 'Request too large'}})
        body = self.rfile.read(length) if length else None
        self._body_drained = True
        client = session()
        started = False
        try:
            state = json.loads(Path(config['gateway_session']).read_text(encoding='utf8'))
            client.cookies.update(state['cookies'])
            remote_path = ('/api/version' if path == '/health' and config.get('engine') == 'ollama'
                           else '/api/ps' if ollama_ps else self.path)
            url = state['api'].rstrip('/') + '/proxy/' + str(config['remote_port']) + remote_path
            headers = {'Authorization': 'Bearer ' + config['api_key'], 'Content-Type': 'application/json',
                       'Accept-Encoding': 'identity'}
            response = client.request(self.command, url, data=body, headers=headers, stream=True,
                                      allow_redirects=False, timeout=(15, 1800))
            if response.status_code in {302, 401, 403}:
                response.close()
                if not refresh_gateway(config, state, client):
                    return self.reply(502, {'error': {'message': 'Notebook login expired; prepare the model again'}})
                response = client.request(self.command, url, data=body, headers=headers, stream=True,
                                          allow_redirects=False, timeout=(15, 1800))
            with response:
                content_type = response.headers.get('Content-Type', 'application/json')
                if 'text/html' in content_type or 300 <= response.status_code < 400:
                    return self.reply(502, {'error': {'message': 'Notebook proxy unavailable; check the instance'}})
                if 'text/event-stream' in content_type:
                    self.send_response(response.status_code)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = started = True
                    for line in response.iter_lines(chunk_size=1):
                        self.wfile.write(line + b'\n')
                        self.wfile.flush()
                else:
                    data = response.content
                    self.send_response(response.status_code)
                    self.send_header('Content-Type', content_type)
                    self.send_header('Content-Length', str(len(data)))
                    self.send_header('Connection', 'close')
                    self.end_headers()
                    self.close_connection = started = True
                    self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            # Upstream errors may contain credential-bearing URLs; return no exception text.
            if not started:
                try:
                    self.reply(502, {'error': {'message': 'Model connection failed; prepare the model again'}})
                except (BrokenPipeError, ConnectionResetError):
                    pass
        finally:
            client.close()


def create_server(config_file):
    path = Path(config_file)
    config = json.loads(path.read_text(encoding='utf8'))
    server = ThreadingHTTPServer(('127.0.0.1', config['local_port']), Handler)
    server.daemon_threads = True
    server.config_file = path
    return server


if __name__ == '__main__':
    server = create_server(sys.argv[1])
    try:
        server.serve_forever()
    finally:
        server.server_close()
