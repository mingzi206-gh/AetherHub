"""Authenticated Notebook operations for the user's two deployment providers."""
import base64
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time
from urllib.parse import urlsplit, unquote
import uuid

import requests
import websocket


class Attention(Exception):
    """A concrete user action is needed before a provider can continue."""


class Stopped(Exception):
    pass


_ENV_PROXY_KEYS = ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy')
_LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}


def has_explicit_env_proxy() -> bool:
    return any(bool(os.environ.get(k, '').strip()) for k in _ENV_PROXY_KEYS)


def _is_loopback_host(host: str) -> bool:
    h = (host or '').strip().lower().rstrip('.')
    if not h:
        return False
    if h in _LOOPBACK_HOSTS or h.startswith('127.'):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


class _LoopbackBypassSession(requests.Session):
    """Requests Session that always keeps loopback direct while honoring sandbox/OS proxies for remote hosts."""

    def merge_environment_settings(self, url, proxies, stream, verify, cert):
        settings = super().merge_environment_settings(url, proxies, stream, verify, cert)
        host = (urlsplit(str(url or '')).hostname or '').strip().lower()
        if _is_loopback_host(host):
            settings['proxies'] = {'http': None, 'https': None, 'all': None}
            return settings
        # requests checks REQUESTS_CA_BUNDLE / CURL_CA_BUNDLE, not SSL_CERT_FILE; bridge SSL_CERT_FILE cleanly.
        if self.trust_env and settings.get('verify') is True:
            ssl_ca = os.environ.get('SSL_CERT_FILE', '').strip()
            if ssl_ca and Path(ssl_ca).is_file():
                settings['verify'] = ssl_ca
        return settings


def session():
    """Always return _LoopbackBypassSession so loopback requests are never hijacked by OS/env proxies."""
    value = _LoopbackBypassSession()
    value.trust_env = has_explicit_env_proxy()
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}')
    payload = json.dumps(value, ensure_ascii=False, indent=2)
    try:
        temp.write_text(payload, encoding='utf8')
        delays = (0.02, 0.05, 0.1, 0.2, 0.35)
        for attempt in range(len(delays) + 1):
            try:
                temp.replace(path)
                break
            except PermissionError:
                if attempt >= len(delays):
                    raise
                time.sleep(delays[attempt])
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def browser_cookies(discovery, urls, domains):
    """An explicit login-import action, restricted to the selected provider."""
    if discovery.startswith('ws://127.0.0.1:'):
        return _cookies_from_socket(discovery,urls,domains)
    js = "import {selectBrowser} from " + json.dumps(Path(discovery).as_uri()) + ";const r=await selectBrowser('chrome');if(r.kind!=='ok')throw Error('Chrome unavailable');const b=r.browser;process.stdout.write(JSON.stringify({url:'ws://127.0.0.1:'+b.port+(b.wsPath||'/devtools/browser')}));"
    result = subprocess.run(['node', '--input-type=module', '-e', js], capture_output=True,
                            text=True, timeout=20, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise Attention('请在 Chrome 登录对应平台，并允许远程调试，然后再次更新登录。')
    return _cookies_from_socket(json.loads(result.stdout)['url'],urls,domains)


def _cookies_from_socket(address, urls, domains):
    connection = websocket.create_connection(address, timeout=15,
        suppress_origin=True, http_no_proxy=['127.0.0.1', 'localhost'])
    attached = created = None
    counter = 0
    def call(method, params=None, sid=None):
        nonlocal counter
        counter += 1
        packet = {'id': counter, 'method': method, 'params': params or {}}
        if sid:
            packet['sessionId'] = sid
        connection.send(json.dumps(packet))
        while True:
            reply = json.loads(connection.recv())
            if reply.get('id') == counter:
                if 'error' in reply:
                    raise Attention('Chrome 尚未允许读取平台登录，请检查浏览器调试授权。')
                return reply['result']
    try:
        targets = call('Target.getTargets')['targetInfos']
        target = next((t['targetId'] for t in targets if t.get('type') == 'page'
                       and urlsplit(t.get('url','')).hostname in domains), None)
        if not target:
            created = call('Target.createTarget', {'url': urls[0], 'background': True})['targetId']
            target = created
        attached = call('Target.attachToTarget', {'targetId': target, 'flatten': True})['sessionId']
        cookies = [c for c in call('Network.getCookies', {'urls': urls}, attached)['cookies']
                   if c['domain'].lstrip('.') in domains]
        if not cookies:
            raise Attention('Chrome 中没有该平台的有效登录，请先登录再更新。')
        return cookies
    finally:
        try:
            if attached:
                call('Target.detachFromTarget', {'sessionId': attached})
            if created:
                call('Target.closeTarget', {'targetId': created})
        except Exception:
            pass
        connection.close()


class Notebook:
    def __init__(self, api, cookies, relative, remote, user_agent='Mozilla/5.0', headers=None):
        self.api = api.rstrip('/') + '/'
        self.relative = relative.strip('/')
        self.remote = remote.rstrip('/')
        self.http = session()
        if isinstance(cookies, dict):
            self.http.cookies.update(cookies)
        else:
            for c in cookies:
                self.http.cookies.set(c['name'], c['value'], domain=c.get('domain', ''), path=c.get('path', '/'))
        self.http.headers.update({'User-Agent': user_agent})
        xsrf = next((unquote(c.value) for c in self.http.cookies if c.name == '_xsrf'), '')
        if xsrf:
            self.http.headers['X-XSRFToken'] = xsrf
        if headers:
            self.http.headers.update(headers)

    def request(self, method, path, **kwargs):
        response = self.http.request(method, self.api + path.lstrip('/'),
                                     timeout=kwargs.pop('timeout', 30), **kwargs)
        if response.status_code in {401, 403}:
            raise Attention('Notebook 授权已失效，请更新对应平台登录后继续。')
        response.raise_for_status()
        return response

    def ensure_dirs(self, suffix='run'):
        path = ''
        for part in (self.relative + '/' + suffix).strip('/').split('/'):
            path += ('/' if path else '') + part
            response = self.http.get(self.api + 'api/contents/' + path, params={'content': 0}, timeout=20)
            if response.status_code == 404:
                self.request('PUT', 'api/contents/' + path, json={'type': 'directory'})
            elif response.status_code in {401, 403}:
                raise Attention('Notebook 授权已失效，请更新登录。')
            else:
                response.raise_for_status()

    def read(self, name, default=None):
        response = self.http.get(self.api + 'api/contents/' + self.relative + '/' + name,
                                 params={'content': 1}, timeout=25)
        if response.status_code == 404:
            return default
        if response.status_code in {401, 403}:
            raise Attention('Notebook 授权已失效，请更新登录。')
        response.raise_for_status()
        content = response.json()['content']
        return json.loads(content) if name.endswith('.json') else content

    def put(self, name, content, binary=False, missing_only=False):
        if missing_only:
            r = self.http.get(self.api + 'api/contents/' + self.relative + '/' + name,
                              params={'content': 0}, timeout=20)
            if r.status_code == 200:
                return False
            if r.status_code != 404:
                r.raise_for_status()
        self.request('PUT', 'api/contents/' + self.relative + '/' + name,
            json={'type': 'file', 'format': 'base64' if binary else 'text',
                  'content': base64.b64encode(content).decode() if binary else content}, timeout=100)
        return True

    def run(self, code, timeout=55):
        self.ensure_dirs()
        identity = 'workbench-' + uuid.uuid4().hex + '.py'
        source = "import json,traceback\ntry:\n" + '\n'.join(' '+line for line in code.splitlines())
        source += "\n print('WORKBENCH_JSON='+json.dumps(result,ensure_ascii=True),flush=True)\nexcept Exception as e:\n print('WORKBENCH_JSON='+json.dumps({'error':type(e).__name__,'detail':str(e)[:400]}),flush=True)\n"
        self.put('run/' + identity, source)
        terminal = None
        connection = None
        marker = '__WORKBENCH_END_' + uuid.uuid4().hex + '__'
        try:
            terminal = self.request('POST', 'api/terminals', json={}).json()['name']
            parsed = urlsplit(self.api)
            ws_url = self.api.replace('https://', 'wss://', 1) + 'terminals/websocket/' + terminal
            ws_headers = ['User-Agent: ' + self.http.headers['User-Agent']]
            if self.http.headers.get('X-XSRFToken'):
                ws_headers.append('X-XSRFToken: ' + str(self.http.headers['X-XSRFToken']))
            ws_cookie = '; '.join(c.name + '=' + c.value for c in self.http.cookies)
            last_ws_err = None
            for ws_attempt in range(2):
                try:
                    connection = websocket.create_connection(
                        ws_url,
                        origin=parsed.scheme + '://' + parsed.netloc,
                        cookie=ws_cookie,
                        header=ws_headers,
                        timeout=15,
                    )
                    last_ws_err = None
                    break
                except websocket.WebSocketException as ws_err:
                    last_ws_err = ws_err
                    if ws_attempt == 0:
                        time.sleep(1.5)
            if last_ws_err is not None:
                raise last_ws_err
            connection.settimeout(2)
            connection.send(json.dumps(['stdin', 'stty -echo\n']))
            try:
                connection.recv()
            except websocket.WebSocketTimeoutException:
                pass
            command = 'python3 ' + shlex.quote(self.remote + '/run/' + identity)
            connection.send(json.dumps(['stdin', command + "; wb_exit=$?; printf '\\n"+marker+":%s\\n' \"$wb_exit\"\n"]))
            output = ''
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    packet = json.loads(connection.recv())
                except websocket.WebSocketTimeoutException:
                    continue
                if packet[0] == 'stdout':
                    output += packet[1]
                completed = re.search(re.escape(marker) + r':(\d+)', output)
                if completed:
                    records = re.findall(r'WORKBENCH_JSON=(\{[^\r\n]*\})', output)
                    if not records:
                        raise Attention('云端步骤没有返回状态，请检查 Notebook 终端。')
                    result = json.loads(records[-1])
                    if result.get('error'):
                        raise Attention('云端步骤失败：' + result['error'] + ' ' + result.get('detail', ''))
                    return result
            raise Attention('云端步骤等待超时；后台任务可能仍在运行，可再次恢复检查进度。')
        finally:
            if connection:
                connection.close()
            for path in (['api/terminals/' + terminal] if terminal else []) + ['api/contents/' + self.relative + '/run/' + identity]:
                try:
                    self.request('DELETE', path, timeout=8)
                except Exception:
                    pass
