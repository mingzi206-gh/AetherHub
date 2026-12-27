"""One-click recovery using the owner's saved ModelScope session.

Ordinary runs use HTTPS and the Notebook API. Chrome is only needed to import
the initial login, or to update an expired login at the user's request.
"""
import base64
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import platform
import re
import secrets
import shlex
import socket
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import uuid

import requests
import websocket

ROOT = Path(__file__).resolve().parent
REMOTE_ROOT = '/mnt/workspace/qwen-image-21'
SITE = 'https://www.modelscope.cn'
MARKER = '__QWEN_RECOVERY_JSON__'


class UserError(Exception):
    """An actionable message safe to show without exposing credentials."""


class LoginRequired(UserError):
    pass


class Cancelled(UserError):
    pass


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, data, *, private_mode=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    payload = json.dumps(data, ensure_ascii=False, indent=2).encode('utf8')
    try:
        if private_mode and not _use_dpapi():
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
            fd = os.open(str(temporary), flags, 0o600)
            try:
                os.write(fd, payload)
            finally:
                os.close(fd)
            _enforce_private_mode(temporary)
        else:
            temporary.write_bytes(payload)
        temporary.replace(path)
        if private_mode:
            _enforce_private_mode(path)
    finally:
        temporary.unlink(missing_ok=True)


def http_session():
    try:
        from gateway import session as _gw_session
        return _gw_session()
    except Exception:
        pass
    has_proxy = any(
        os.environ.get(k, '').strip()
        for k in ('HTTPS_PROXY', 'https_proxy', 'HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy')
    )
    sess = requests.Session()
    sess.trust_env = has_proxy
    if has_proxy:
        ssl_ca = os.environ.get('SSL_CERT_FILE', '').strip()
        if ssl_ca and Path(ssl_ca).is_file() and not os.environ.get('REQUESTS_CA_BUNDLE'):
            sess.verify = ssl_ca
    return sess


class _Blob(ctypes.Structure):
    _fields_ = [('size', wintypes.DWORD), ('data', ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi(data, protect):
    if os.name != 'nt':
        raise UserError('此程序的本地登录保存功能需要 Windows。')
    crypt = ctypes.WinDLL('crypt32', use_last_error=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    buffer = ctypes.create_string_buffer(data)
    incoming = _Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    outgoing = _Blob()
    if protect:
        function = crypt.CryptProtectData
        function.argtypes = [ctypes.POINTER(_Blob), wintypes.LPCWSTR, ctypes.c_void_p,
                             ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD,
                             ctypes.POINTER(_Blob)]
        arguments = [ctypes.byref(incoming), 'ModelScope image recovery login',
                     None, None, None, 1, ctypes.byref(outgoing)]
    else:
        function = crypt.CryptUnprotectData
        function.argtypes = [ctypes.POINTER(_Blob), ctypes.c_void_p, ctypes.c_void_p,
                             ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD,
                             ctypes.POINTER(_Blob)]
        arguments = [ctypes.byref(incoming), None, None, None, None, 1,
                     ctypes.byref(outgoing)]
    function.restype = wintypes.BOOL
    if not function(*arguments):
        raise LoginRequired('保存的登录无法解密，请点击“更新登录”。')
    try:
        return ctypes.string_at(outgoing.data, outgoing.size)
    finally:
        kernel.LocalFree(ctypes.cast(outgoing.data, ctypes.c_void_p))


def _use_dpapi():
    return os.name == 'nt'


_POSIX_ENC_PREFIX = 'enc-v1:'
_POSIX_LEGACY_B64_PREFIX = 'b64:'
_POSIX_KEY_DERIVE_ITERATIONS = 100_000
_POSIX_ENC_DOMAIN = b'aetherhub-local-secret-enc-v1'


def _enforce_private_mode(path: Path) -> None:
    if not _use_dpapi():
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _resolve_secret_key_path(key_path=None) -> Path:
    if key_path is not None:
        return Path(key_path).expanduser()
    explicit = os.environ.get('AETHERHUB_SECRET_KEY_PATH', '').strip()
    if explicit:
        return Path(explicit).expanduser()
    ah_home = os.environ.get('AETHERHUB_HOME', '').strip()
    if ah_home:
        return Path(ah_home).expanduser() / 'private' / '.secret.key'
    return Path.home() / '.aetherhub' / 'private' / '.secret.key'


def _machine_binding_material() -> bytes:
    parts = [
        'aetherhub-local-secret-v1',
        sys.platform,
        platform.machine() or '',
        socket.gethostname() or '',
        str(getattr(os, 'getuid', lambda: -1)()),
        os.environ.get('USER') or os.environ.get('USERNAME') or '',
    ]
    for mid_path in ('/etc/machine-id', '/var/lib/dbus/machine-id'):
        try:
            p = Path(mid_path)
            if p.is_file():
                mid = p.read_text(encoding='utf8', errors='ignore').strip()
                if mid:
                    parts.append(mid)
                    break
        except OSError:
            pass
    return hashlib.sha256('\x00'.join(parts).encode('utf8')).digest()


def _load_or_create_master_key(key_path=None, *, create: bool = True) -> bytes:
    path = _resolve_secret_key_path(key_path)
    if path.is_file():
        try:
            raw = path.read_text(encoding='ascii').strip()
            key = base64.b64decode(raw, validate=True)
        except Exception as exc:
            raise LoginRequired('本机主密钥文件损坏，请重新登录。') from exc
        if len(key) < 32:
            raise LoginRequired('本机主密钥长度无效，请重新登录。')
        _enforce_private_mode(path)
        return key[:32]

    if not create:
        raise LoginRequired('缺少本机解密主密钥文件，请重新登录。')

    path.parent.mkdir(parents=True, exist_ok=True)
    if not _use_dpapi():
        try:
            os.chmod(path.parent, 0o700)
        except OSError:
            pass
    key = secrets.token_bytes(32)
    encoded = (base64.b64encode(key).decode('ascii') + '\n').encode('ascii')
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_BINARY', 0)
    try:
        fd = os.open(str(path), flags, 0o600)
        try:
            os.write(fd, encoded)
        finally:
            os.close(fd)
        _enforce_private_mode(path)
        return key
    except FileExistsError:
        return _load_or_create_master_key(path, create=False)


def _ctr_xor(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    block_idx = 0
    pos = 0
    total = len(data)
    while pos < total:
        keystream = hashlib.sha256(enc_key + nonce + struct.pack('>I', block_idx)).digest()
        chunk = min(32, total - pos)
        for i in range(chunk):
            out[pos + i] = data[pos + i] ^ keystream[i]
        pos += chunk
        block_idx += 1
    return bytes(out)


def _posix_derive_keys(master_key: bytes, salt: bytes) -> tuple[bytes, bytes]:
    ikm = master_key + _machine_binding_material()
    material = hashlib.pbkdf2_hmac('sha256', ikm, salt, _POSIX_KEY_DERIVE_ITERATIONS, dklen=64)
    return material[:32], material[32:]


def encrypt_local_secret(payload: bytes, *, key_path=None) -> str:
    """Authenticate-encrypt bytes with local 0600 master key + machine binding (enc-v1:)."""
    master_key = _load_or_create_master_key(key_path, create=True)
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    enc_key, mac_key = _posix_derive_keys(master_key, salt)
    ciphertext = _ctr_xor(enc_key, nonce, payload)
    tag = hmac.new(mac_key, _POSIX_ENC_DOMAIN + salt + nonce + ciphertext, hashlib.sha256).digest()
    blob = salt + nonce + tag + ciphertext
    return _POSIX_ENC_PREFIX + base64.b64encode(blob).decode('ascii')


def decrypt_local_secret(token: str, *, key_path=None, allow_legacy: bool = True) -> bytes:
    """Decrypt enc-v1: authenticated secret or (when allowed) legacy b64:/bare base64 data."""
    if not isinstance(token, str) or not token.strip():
        raise LoginRequired('保存的登录文件无效，请点击“更新登录”。')
    raw = token.strip()
    if raw.startswith(_POSIX_ENC_PREFIX):
        try:
            blob = base64.b64decode(raw[len(_POSIX_ENC_PREFIX):], validate=True)
        except Exception as exc:
            raise LoginRequired('保存的登录密文格式损坏，请点击“更新登录”。') from exc
        if len(blob) < 64:
            raise LoginRequired('保存的登录密文长度异常，请点击“更新登录”。')
        salt = blob[:16]
        nonce = blob[16:32]
        tag = blob[32:64]
        ciphertext = blob[64:]
        master_key = _load_or_create_master_key(key_path, create=False)
        enc_key, mac_key = _posix_derive_keys(master_key, salt)
        expected = hmac.new(mac_key, _POSIX_ENC_DOMAIN + salt + nonce + ciphertext, hashlib.sha256).digest()
        if not hmac.compare_digest(tag, expected):
            raise LoginRequired('保存的登录凭据验签失败或已被篡改，请点击“更新登录”。')
        return _ctr_xor(enc_key, nonce, ciphertext)

    if not allow_legacy:
        raise LoginRequired('保存的登录文件缺少加密版本前缀，请点击“更新登录”。')

    b64_part = raw[len(_POSIX_LEGACY_B64_PREFIX):] if raw.startswith(_POSIX_LEGACY_B64_PREFIX) else raw
    try:
        return base64.b64decode(b64_part, validate=True)
    except Exception as exc:
        raise LoginRequired('保存的旧版登录文件无法解析，请点击“更新登录”。') from exc


class LoginStore:
    def __init__(self, root=ROOT, *, key_path=None):
        self.path = Path(root) / 'private/modelscope-login.dpapi.json'
        self.key_path = key_path

    def save(self, cookies):
        payload = json.dumps(cookies).encode('utf8')
        if _use_dpapi():
            atomic_json(self.path, {'format': 'Windows-DPAPI-current-user-v1',
                                    'saved_at': timestamp(),
                                    'encrypted': base64.b64encode(_dpapi(payload, True)).decode()})
        else:
            encrypted = encrypt_local_secret(payload, key_path=self.key_path)
            atomic_json(
                self.path,
                {
                    'format': 'posix-enc-v1',
                    'saved_at': timestamp(),
                    'encrypted': encrypted,
                },
                private_mode=True,
            )

    def load(self):
        if not self.path.exists():
            raise LoginRequired('尚未保存魔搭登录，请先点击“更新登录”。')
        try:
            envelope = json.loads(self.path.read_text(encoding='utf8'))
            if not isinstance(envelope, dict):
                raise ValueError('invalid login envelope')
            fmt = envelope.get('format') or 'Windows-DPAPI-current-user-v1'
            if fmt == 'posix-enc-v1':
                plain = decrypt_local_secret(envelope['encrypted'], key_path=self.key_path, allow_legacy=False)
                return json.loads(plain.decode('utf8'))
            if fmt == 'posix-file-0600-v1':
                raw_field = envelope.get('encoded') if 'encoded' in envelope else envelope.get('encrypted')
                plain = decrypt_local_secret(raw_field, key_path=self.key_path, allow_legacy=True)
                return json.loads(plain.decode('utf8'))
            if not _use_dpapi():
                raw_field = envelope.get('encrypted') if 'encrypted' in envelope else envelope.get('encoded')
                if isinstance(raw_field, str) and (
                    raw_field.startswith(_POSIX_ENC_PREFIX) or raw_field.startswith(_POSIX_LEGACY_B64_PREFIX)
                ):
                    plain = decrypt_local_secret(raw_field, key_path=self.key_path, allow_legacy=True)
                    return json.loads(plain.decode('utf8'))
            return json.loads(_dpapi(base64.b64decode(envelope['encrypted']), False))
        except LoginRequired:
            raise
        except (KeyError, ValueError, TypeError, OSError) as error:
            raise LoginRequired('保存的登录文件无效，请点击“更新登录”。') from error


def import_chrome_cookies():
    """Read only ModelScope cookies from the user's already logged-in Chrome."""
    connection = None
    attached = None
    created = None
    counter = 0
    try:
        connection = websocket.create_connection(
            'ws://127.0.0.1:9222/devtools/browser', timeout=15,
            suppress_origin=True, http_no_proxy=['127.0.0.1', 'localhost'])

        def call(method, params=None, session_id=None):
            nonlocal counter
            counter += 1
            packet = {'id': counter, 'method': method, 'params': params or {}}
            if session_id:
                packet['sessionId'] = session_id
            connection.send(json.dumps(packet))
            while True:
                message = json.loads(connection.recv())
                if message.get('id') == counter:
                    if 'error' in message:
                        raise LoginRequired('Chrome 未授权读取登录状态，请检查浏览器调试授权。')
                    return message['result']

        targets = call('Target.getTargets')['targetInfos']
        target = next((item['targetId'] for item in targets
                       if item.get('type') == 'page' and
                       urlsplit(item.get('url', '')).hostname in
                       {'modelscope.cn', 'www.modelscope.cn'}), None)
        if not target:
            created = call('Target.createTarget', {'url': SITE + '/my/mynotebook',
                                                   'background': True})['targetId']
            target = created
        attached = call('Target.attachToTarget', {'targetId': target, 'flatten': True})['sessionId']
        cookies = call('Network.getCookies', {'urls': [SITE + '/', 'https://modelscope.cn/']},
                       attached)['cookies']
        selected = [cookie for cookie in cookies
                    if cookie.get('domain', '').lstrip('.') in
                    {'modelscope.cn', 'www.modelscope.cn'}]
        if not any(cookie['name'] == 'm_session_id' for cookie in selected):
            raise LoginRequired('Chrome 中尚未登录魔搭，请登录后重新点击“更新登录”。')
        return selected
    except (websocket.WebSocketException, OSError, KeyError, ValueError) as error:
        raise LoginRequired('请用 Chrome 登录魔搭，并允许浏览器远程调试，然后点击“更新登录”。') from error
    finally:
        if connection:
            try:
                if attached:
                    call('Target.detachFromTarget', {'sessionId': attached})
                if created:
                    call('Target.closeTarget', {'targetId': created})
            except Exception:
                pass
            connection.close()


class ModelScopeClient:
    def __init__(self, root=ROOT, cookies=None, session=None):
        self.root = Path(root)
        self.store = LoginStore(root)
        self.session = session or http_session()
        for cookie in self.store.load() if cookies is None else cookies:
            expiry = cookie.get('expires')
            self.session.cookies.set(cookie['name'], cookie['value'],
                                     domain=cookie['domain'], path=cookie.get('path', '/'),
                                     secure=cookie.get('secure', True),
                                     expires=int(expiry) if expiry and expiry > 0 else None)
        self.session.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': SITE + '/my/mynotebook'})

    def _get(self, path, params=None):
        try:
            response = self.session.get(SITE + path, params=params, timeout=25)
        except requests.RequestException as error:
            raise UserError('魔搭接口暂时不可达，请检查网络后重试。') from error
        if response.status_code in {401, 403}:
            raise LoginRequired('魔搭登录已过期或需要验证，请登录后点击“更新登录”。')
        try:
            data = response.json()
        except ValueError as error:
            raise LoginRequired('魔搭返回了登录或验证页面，请在 Chrome 登录后更新登录。') from error
        if response.status_code != 200 or not data.get('Success'):
            if data.get('Code') in {401, 403, '401', '403'}:
                raise LoginRequired('魔搭登录已失效，请更新登录。')
            raise UserError('魔搭接口未返回成功结果，请在后台检查实例。')
        return data

    def notebooks(self):
        data = self._get('/api/v1/notebooks/all',
                         {'PageNumber': 1, 'PageSize': 20, 'Channel': 'dsw'})
        try:
            return data['Data']['Notebooks']['NotebookList']
        except (KeyError, TypeError) as error:
            raise UserError('魔搭实例列表格式发生变化，需要检查连接程序。') from error

    def token(self, instance):
        data = self._get('/api/v1/notebooks/token', {'InstanceId': instance})
        try:
            return data['Data']['Result']['Token']
        except (KeyError, TypeError) as error:
            raise LoginRequired('无法取得 Notebook 授权，请在魔搭打开一次该实例。') from error

    def save_login(self):
        cookies = [{'name': c.name, 'value': c.value, 'domain': c.domain,
                    'path': c.path, 'secure': c.secure, 'expires': c.expires}
                   for c in self.session.cookies
                   if c.domain.lstrip('.') in {'modelscope.cn', 'www.modelscope.cn'}]
        self.store.save(cookies)

    def gateway(self, notebook):
        token = self.token(notebook['InstanceId'])
        try:
            url = urlsplit(notebook['Url']['WebIDEUrl'])
            if url.scheme != 'https' or not url.hostname or not url.hostname.endswith('.aliyun.com'):
                raise UserError('Notebook 地址不在预期的阿里云域名内，已停止连接。')
            base = url.scheme + '://' + url.netloc + url.path.split('/ide/')[0].rstrip('/') + '/'
            session = http_session()
            response = session.get(base + 'gateway-login', params={'token': token}, timeout=25)
            if response.status_code != 204:
                raise UserError('Notebook 网关尚未就绪，请稍后再次恢复。')
            response = session.get(base + 'lab/', timeout=25)
            response.raise_for_status()
            match = re.search(r'<script[^>]+id="jupyter-config-data"[^>]*>(.*?)</script>',
                              response.text, re.S)
            if not match:
                raise UserError('Notebook 页面尚未准备完成，请稍后再试。')
            path = json.loads(match.group(1))['baseUrl']
            if not path.startswith('/') or path.startswith('//') or '..' in path.split('/'):
                raise UserError('Notebook 网关路径无效。')
            state = {'api': url.scheme + '://' + url.netloc + path,
                     'cookies': requests.utils.dict_from_cookiejar(session.cookies),
                     'instance': notebook['InstanceId']}
            gateway = NotebookGateway(state)
            gateway.request('GET', 'api/terminals')
            atomic_json(self.root / 'private/private-token-entry.json', {
                'notebook': notebook, 'tokenResponse': {'Data': {'Result': {'Token': token}}}})
            atomic_json(self.root / 'private/gateway-session.json', state)
            self.save_login()
            return gateway
        except (KeyError, ValueError, requests.RequestException) as error:
            raise UserError('Notebook 网关连接失败，实例可能仍在准备中。') from error


def choose_gpu(notebooks):
    matches = [n for n in notebooks if n.get('AcceleratorType') == 'GPU'
               and n.get('ResourceType') == 'free']
    if not matches:
        raise UserError('未找到免费的 NVIDIA GPU Notebook，请先在魔搭后台启动。')
    if len(matches) != 1:
        raise UserError('检测到多个 NVIDIA GPU Notebook，请先确认要使用的实例。')
    return matches[0]


class NotebookGateway:
    def __init__(self, state, session=None):
        self.state = state
        self.session = session or http_session()
        self.session.cookies.update(state['cookies'])
        if state['cookies'].get('_xsrf'):
            self.session.headers['X-XSRFToken'] = state['cookies']['_xsrf']

    def request(self, method, path, **kwargs):
        try:
            response = self.session.request(method, self.state['api'] + path,
                                            timeout=kwargs.pop('timeout', 25), **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException as error:
            raise UserError('Notebook 连接中断，请点击“一键恢复”刷新授权。') from error

    def source_json(self, source, timeout=60):
        # Upload via Jupyter instead of sending kilobytes through the PTY's
        # canonical input buffer, which silently truncates long commands.
        script_name = 'recovery-' + uuid.uuid4().hex + '.py'
        script_api = 'api/contents/qwen-image-21/run/' + script_name
        self.request('PUT', script_api, json={'type': 'file', 'format': 'text', 'content': source})
        terminal = None
        connection = None
        marker = '__QWEN_END_' + uuid.uuid4().hex + '__'
        chunks = []
        try:
            terminal = self.request('POST', 'api/terminals', json={}).json()['name']
            parsed = urlsplit(self.state['api'])
            address = self.state['api'].replace('https://', 'wss://', 1) + 'terminals/websocket/' + terminal
            connection = websocket.create_connection(
                address, origin=parsed.scheme + '://' + parsed.netloc,
                cookie='; '.join(k + '=' + v for k, v in self.state['cookies'].items()),
                timeout=2, http_no_proxy=[parsed.hostname])
            connection.send(json.dumps(['stdin', 'stty -echo\n']))
            try:
                connection.recv()
            except websocket.WebSocketTimeoutException:
                pass
            command = 'python3 ' + shlex.quote(REMOTE_ROOT + '/run/' + script_name)
            connection.send(json.dumps(['stdin', command +
                                        "; qwen_recovery_exit=$?; printf '\\n" + marker +
                                        ":%s\\n' \"$qwen_recovery_exit\"\n"]))
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                try:
                    event = json.loads(connection.recv())
                except websocket.WebSocketTimeoutException:
                    continue
                if event and event[0] == 'stdout':
                    chunks.append(event[1])
                    output = ''.join(chunks)
                    match = re.search(re.escape(marker) + r':(\d+)', output)
                    if match:
                        if int(match.group(1)) != 0:
                            raise UserError('云端恢复步骤执行失败，请检查云端环境和模型文件。')
                        records = re.findall(re.escape(MARKER) + r'(\{[^\r\n]*\})',
                                             output[:match.start()])
                        if not records:
                            raise UserError('云端未返回可识别的状态结果。')
                        return json.loads(records[-1])
            raise UserError('云端操作超时，已停止重试；请重新检查状态。')
        except (requests.RequestException, websocket.WebSocketException, KeyError, ValueError) as error:
            raise UserError('Notebook 终端连接失败，请稍后重新恢复。') from error
        finally:
            if connection:
                connection.close()
            try:
                if terminal:
                    self.request('DELETE', 'api/terminals/' + terminal, timeout=10)
            except UserError:
                pass
            try:
                self.request('DELETE', script_api, timeout=10)
            except UserError:
                pass


class RecoveryLock:
    def __init__(self, path):
        self.path = Path(path)
        self.stream = None

    def __enter__(self):
        import msvcrt
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.stream = self.path.open('a+b')
        self.stream.seek(0)
        try:
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            self.stream.close()
            raise UserError('另一个恢复程序正在操作，请等待它结束。') from error
        if os.fstat(self.stream.fileno()).st_size == 0:
            self.stream.write(b'0')
            self.stream.flush()
        return self

    def __exit__(self, *args):
        import msvcrt
        self.stream.seek(0)
        msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        self.stream.close()


class RecoveryManager:
    def __init__(self, root=ROOT, emit=None, cancel=None, allow_browser=True):
        self.root = Path(root)
        self.emit = emit or (lambda message: None)
        self.cancel = cancel or threading.Event()
        self.allow_browser = allow_browser
        self.http = http_session()
        self.gateway = None
        self.manifest = json.loads((self.root / 'deployment-manifest.json').read_text(encoding='utf8'))
        self.config = json.loads((self.root / 'private/connection.json').read_text(encoding='utf8'))
        self.base = 'http://127.0.0.1:' + str(self.config['local_port'])

    def check_cancel(self):
        if self.cancel.is_set():
            raise Cancelled('已停止等待；已运行的云端服务保持原状。')

    def wait(self, seconds):
        self.check_cancel()
        if self.cancel.wait(seconds):
            self.check_cancel()

    def update_login(self):
        self.emit('正在从已登录的 Chrome 导入魔搭会话（只需首次或登录过期时）。')
        client = ModelScopeClient(self.root, cookies=import_chrome_cookies())
        notebooks = client.notebooks()
        client.save_login()
        self.emit(
            '登录验证成功，已使用当前 Windows 账户加密保存。'
            if _use_dpapi()
            else '登录验证成功，已使用本机主密钥认证加密（0600）保存。'
        )
        return client, notebooks

    def client_and_notebooks(self):
        try:
            client = ModelScopeClient(self.root)
            return client, client.notebooks()
        except LoginRequired:
            if not self.allow_browser:
                raise
            return self.update_login()

    def connect(self, timeout=300):
        client, notebooks = self.client_and_notebooks()
        deadline = time.monotonic() + timeout
        previous_status = None
        waiting_gateway = False
        while True:
            self.check_cancel()
            notebook = choose_gpu(notebooks)
            state = notebook['Status']
            if state != previous_status:
                self.emit('魔搭 GPU 状态：' + {'Running': '运行中', 'Starting': '启动中',
                                             'Stopped': '已停止', 'Failed': '启动失败'}.get(state, state))
                previous_status = state
            if state == 'Running':
                try:
                    self.gateway = client.gateway(notebook)
                    self.emit('Notebook 授权已刷新。')
                    return notebook
                except LoginRequired:
                    raise
                except UserError:
                    if time.monotonic() >= deadline:
                        raise
                    if not waiting_gateway:
                        self.emit('GPU 已运行，等待 Notebook 网关准备完成……')
                        waiting_gateway = True
            if state in {'Stopped', 'Failed', 'Stopping', 'Deleted'}:
                raise UserError('GPU 尚未运行，请在魔搭启动 GPU 并完成人机验证，再点击“一键恢复”。')
            if time.monotonic() >= deadline:
                raise UserError('等待 GPU 启动超时。请检查魔搭后台，然后再次恢复。')
            self.wait(5)
            notebooks = client.notebooks()

    def cloud(self, action, argument=None):
        source = (self.root / 'cloud_recovery.py').read_text(encoding='utf8')
        if action in {'inspect', 'start_comfy'}:
            source += '\nresult = ' + action + '(' + repr(self.manifest) + ')\n'
        elif action == 'periodic' and argument in {'start', 'status', 'pause', 'resume', 'stop'}:
            source += '\nresult = periodic(' + repr(argument) + ')\n'
        else:
            raise ValueError('Unknown recovery operation')
        source += 'print(' + repr(MARKER) + '+json.dumps(result))\n'
        self.check_cancel()
        return self.gateway.source_json(source, timeout=70)

    def ensure_worker_files(self):
        # Preserve existing cloud workflows and scripts, including user edits.
        payload = {name: base64.b64encode((self.root / name).read_bytes()).decode()
                   for name in ['periodic-image.py', 'workflow-api.json', 'workflow-ui.json']}
        source = 'from pathlib import Path\nimport base64,json\nroot=Path(' + repr(REMOTE_ROOT) + ')\n'
        source += 'files=' + repr(payload) + '\ncreated=[]\n'
        source += "for name,data in files.items():\n p=root/name\n if not p.exists():\n  p.write_bytes(base64.b64decode(data));created.append(name)\n"
        source += 'print(' + repr(MARKER) + "+json.dumps({'created':created}))\n"
        return self.gateway.source_json(source)

    def _bridge_is_ours(self):
        try:
            response = self.http.get(self.base + '/__bridge/workflow.json', timeout=5)
            return response.status_code == 200 and response.json() == json.loads(
                (self.root / 'workflow-ui.json').read_text(encoding='utf8'))
        except (requests.RequestException, ValueError):
            return False

    def ensure_bridge(self):
        port = int(self.config['local_port'])
        with socket.socket() as sock:
            listening = sock.connect_ex(('127.0.0.1', port)) == 0
        if listening:
            if not self._bridge_is_ours():
                raise UserError('本机端口 ' + str(port) + ' 被其他程序占用，未停止该程序。')
            self.emit('本机连接代理已运行，复用原进程。')
            return
        logs = self.root / 'logs'
        logs.mkdir(exist_ok=True)
        python = Path(sys.executable)
        if python.name.lower() == 'pythonw.exe':
            python = python.with_name('python.exe')
        with (logs / 'bridge.log').open('a') as stdout, (logs / 'bridge-error.log').open('a') as stderr:
            process = subprocess.Popen([str(python), '-B', str(self.root / 'bridge.py')],
                                       cwd=self.root, stdin=subprocess.DEVNULL,
                                       stdout=stdout, stderr=stderr,
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) |
                                       getattr(subprocess, 'DETACHED_PROCESS', 0))
        (logs / 'bridge.pid').write_text(str(process.pid), encoding='ascii')
        for _ in range(25):
            if self._bridge_is_ours():
                self.emit('本机连接代理已启动。')
                return
            if process.poll() is not None:
                raise UserError('本机连接代理启动失败，请检查 logs/bridge-error.log。')
            self.wait(.3)
        raise UserError('本机代理未能及时启动，请检查端口。')

    def wait_comfy(self, timeout=150):
        deadline = time.monotonic() + timeout
        self.emit('等待 ComfyUI 完成启动……')
        while time.monotonic() < deadline:
            self.check_cancel()
            try:
                response = self.http.get(self.base + '/system_stats', timeout=10)
                response.raise_for_status()
                stats = response.json()
                if stats.get('devices'):
                    self.emit('ComfyUI 已就绪：' + stats['devices'][0]['name'])
                    return stats
            except (requests.RequestException, ValueError):
                pass
            self.wait(3)
        raise UserError('ComfyUI 启动超时，请查看云端 logs/comfy.log。')

    def websocket_check(self):
        connection = None
        try:
            connection = websocket.create_connection(
                self.base.replace('http://', 'ws://', 1) + '/ws?clientId=recovery-' + uuid.uuid4().hex,
                origin=self.base, timeout=15, http_no_proxy=['127.0.0.1', 'localhost'])
            return json.loads(connection.recv()).get('type') == 'status'
        except (websocket.WebSocketException, OSError, ValueError) as error:
            raise UserError('HTTP 已连通，但 WebSocket 未通过，请再次恢复连接。') from error
        finally:
            if connection:
                connection.close()

    def periodic(self, action):
        result = self.cloud('periodic', action)
        if not result.get('ok'):
            raise UserError('云端定时脚本缺失，尚未恢复定时任务。')
        return result['worker']

    def verify_image(self, periodic, timeout=180):
        from PIL import Image, ImageStat
        deadline = time.monotonic() + timeout
        submitted = False
        cutoff = time.time() - 90
        self.emit('检查最近一次真实出图，必要时等待新一轮生成……')
        while time.monotonic() < deadline:
            self.check_cancel()
            response = self.http.get(self.base + '/history', params={'max_items': 10}, timeout=20)
            response.raise_for_status()
            for identity, history in reversed(list(response.json().items())):
                if history.get('status', {}).get('status_str') != 'success':
                    continue
                times = {kind: details['timestamp'] for kind, details in
                         history['status']['messages'] if kind in {'execution_start', 'execution_success'}}
                if times.get('execution_success', 0) / 1000 < cutoff:
                    continue
                graph = history.get('prompt', [None, None, {}])[2]
                if not isinstance(graph, dict) or not any(
                    node.get('class_type') == 'UNETLoader' and
                    node.get('inputs', {}).get('unet_name') ==
                    'qwen_image_2.1_turbo_int8_convrot.safetensors' for node in graph.values()):
                    continue
                images = [item for output in history.get('outputs', {}).values()
                          for item in output.get('images', []) if item.get('type') == 'output']
                if not images:
                    continue
                image = images[0]
                response = self.http.get(self.base + '/view', params={
                    key: image.get(key, '') for key in ['filename', 'subfolder', 'type']}, timeout=30)
                response.raise_for_status()
                with Image.open(io.BytesIO(response.content)) as picture:
                    rgb = picture.convert('RGB')
                    size = picture.size
                    nonblank = max(ImageStat.Stat(rgb).stddev) > 5
                    digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                if min(size) <= 0 or not nonblank:
                    raise UserError('生成结果异常：图片为空白或尺寸无效。')
                directory = self.root / 'results'
                directory.mkdir(exist_ok=True, parents=True)
                file = directory / 'qwen-image-recovery-check.png'
                file.write_bytes(response.content)
                return {'prompt_id': identity, 'image': image, 'dimensions': size,
                        'server_seconds': (times['execution_success'] - times['execution_start']) / 1000,
                        'completed_at': datetime.fromtimestamp(times['execution_success'] / 1000,
                                                               timezone.utc).isoformat(),
                        'pixel_sha256': digest, 'local_file': str(file)}
            if not periodic and not submitted:
                response = self.http.get(self.base + '/queue', timeout=20)
                response.raise_for_status()
                if not any(response.json().values()):
                    prompt = json.loads((self.root / 'workflow-api.json').read_text(encoding='utf8'))
                    prompt['488']['inputs']['noise_seed'] = secrets.randbelow(2**53)
                    prompt['491']['inputs']['filename_prefix'] = 'recovery-check/Qwen_Image_21'
                    # A POST is issued once only; a network error is surfaced without retrying it.
                    submitted = True
                    response = self.http.post(self.base + '/prompt', json={'prompt': prompt}, timeout=25)
                    response.raise_for_status()
            self.wait(3)
        raise UserError('连接已恢复，但等待实际出图超时；请查看 ComfyUI 队列。')

    def recover(self, periodic=True, timeout=300):
        with RecoveryLock(self.root / 'logs/recovery.lock'):
            report = {'started_at': timestamp(), 'model': self.manifest['selection'],
                      'local_url': self.base, 'downloaded_models': False, 'passed': False}
            try:
                notebook = self.connect(timeout)
                report['instance'] = notebook['InstanceId']
                result = self.cloud('start_comfy')
                report['cloud'] = result
                if not result.get('ok'):
                    reason = result.get('reason')
                    if reason == 'model_files_missing_or_wrong_size':
                        names = [item['path'] for item in result['inspection']['models'] if not item['ok']]
                        raise UserError('云端模型文件缺失或大小不符：' + '、'.join(names) +
                                        '。已停止恢复，未自动下载或覆盖。')
                    raise UserError('云端运行环境或 GPU 未就绪；原文件已保留。')
                self.emit('原有模型和环境检查通过，已复用；未下载模型。')
                self.ensure_bridge()
                report['system'] = self.wait_comfy()
                if not self.websocket_check():
                    raise UserError('WebSocket 未返回正常状态。')
                report['websocket'] = True
                if periodic:
                    self.ensure_worker_files()
                    worker = self.periodic('start')
                    if worker.get('stop_requested'):
                        raise UserError('旧定时任务正在停止，请稍后再次恢复。')
                    if worker.get('paused'):
                        worker = self.periodic('resume')
                    report['worker'] = worker
                    self.emit('每分钟出图任务已运行（重复点击不会重复启动）。')
                report['generation'] = self.verify_image(periodic)
                if periodic:
                    report['worker'] = self.periodic('status')
                report['passed'] = True
                self.emit('恢复成功，实际出图通过：' +
                          str(report['generation']['dimensions'][0]) + '×' +
                          str(report['generation']['dimensions'][1]) + '，' +
                          str(round(report['generation']['server_seconds'], 2)) + ' 秒。')
                return report
            except Exception as error:
                report['error'] = str(error) if isinstance(error, UserError) else type(error).__name__
                raise
            finally:
                report['finished_at'] = timestamp()
                atomic_json(self.root / 'logs/one-click-last-result.json', report)

    def status(self):
        result = {'checked_at': timestamp(), 'local_url': self.base}
        try:
            response = self.http.get(self.base + '/system_stats', timeout=10)
            response.raise_for_status()
            stats = response.json()
            result['connected'] = bool(stats.get('devices'))
            result['devices'] = stats.get('devices', [])
            response = self.http.get(self.base + '/queue', timeout=10)
            response.raise_for_status()
            result['queue'] = {key: len(value) for key, value in response.json().items()}
        except (requests.RequestException, ValueError):
            result['connected'] = False
        client, notebooks = self.client_and_notebooks()
        notebook = choose_gpu(notebooks)
        result['instance'] = notebook['InstanceId']
        result['gpu_status'] = notebook['Status']
        if notebook['Status'] == 'Running':
            self.gateway = client.gateway(notebook)
            result['worker'] = self.periodic('status')
        return result

    def control(self, action):
        with RecoveryLock(self.root / 'logs/recovery.lock'):
            self.connect(timeout=10)
            return self.periodic(action)
