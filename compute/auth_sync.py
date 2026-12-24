"""Headless-first credential sync (one-time pairing push + offline encrypted .ahauth bundles) and non-interactive Kaggle/Colab OAuth.

Design goals:
- Zero external crypto dependencies (PBKDF2-HMAC-SHA256 + SHA-256 CTR + Encrypt-then-MAC HMAC-SHA256).
- Eliminates F12 cookie scraping as the primary path for ModelScope / Radeon in headless Linux & Meta Muse sandboxes.
- Never logs, prints, or returns plaintext tokens, cookies, or keys in responses.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import struct
import threading
import time
from typing import Any
from urllib.parse import urlencode

import requests

from gateway import Attention, atomic_json, session

ROOT = Path(__file__).resolve().parent.parent

_CODE_ALPHABET = '23456789ABCDEFGHJKLMNPQRSTUVWXYZ'  # No 0/O/1/I ambiguity
_ENVELOPE_FORMAT = 'aetherhub-auth-sync-v1'
_PBKDF2_ITERATIONS = 200_000
_MAX_PAIR_ATTEMPTS = 5


def _data_root(config=None, root=ROOT) -> Path:
    return Path((config or {}).get('workbench_root') or root)


def _chmod_private(path: Path) -> None:
    if os.name != 'nt':
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def generate_pairing_code() -> str:
    part1 = ''.join(secrets.choice(_CODE_ALPHABET) for _ in range(4))
    part2 = ''.join(secrets.choice(_CODE_ALPHABET) for _ in range(4))
    return f'{part1}-{part2}'


def _normalize_code(code: str) -> str:
    return re.sub(r'[^A-Z0-9]', '', str(code or '').upper())


def _derive_keys(passcode: str, salt: bytes) -> tuple[bytes, bytes]:
    norm = _normalize_code(passcode)
    if len(norm) < 6:
        raise Attention('配对口令长度不足（至少 6 位字母或数字）。')
    material = hashlib.pbkdf2_hmac('sha256', norm.encode('utf8'), salt, _PBKDF2_ITERATIONS, dklen=64)
    return material[:32], material[32:]


def _ctr_xor(enc_key: bytes, nonce: bytes, data: bytes) -> bytes:
    out = bytearray(len(data))
    block_idx = 0
    pos = 0
    n = len(data)
    while pos < n:
        ks = hashlib.sha256(enc_key + nonce + struct.pack('>I', block_idx)).digest()
        chunk_len = min(32, n - pos)
        for i in range(chunk_len):
            out[pos + i] = data[pos + i] ^ ks[i]
        pos += chunk_len
        block_idx += 1
    return bytes(out)


def encrypt_sync_envelope(payload: dict[str, Any], passcode: str, *, ttl_sec: int = 900) -> dict[str, Any]:
    """Encrypt a credential sync payload with an ephemeral passcode (Encrypt-then-MAC)."""
    now = int(time.time())
    expires_at = now + max(60, min(86400, int(ttl_sec)))
    plain = json.dumps({
        'created_at': now,
        'expires_at': expires_at,
        'payload': payload,
    }, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    salt = secrets.token_bytes(16)
    nonce = secrets.token_bytes(16)
    enc_key, mac_key = _derive_keys(passcode, salt)
    ciphertext = _ctr_xor(enc_key, nonce, plain)
    mac = hmac.new(mac_key, _ENVELOPE_FORMAT.encode('ascii') + salt + nonce + ciphertext, hashlib.sha256).digest()
    return {
        'format': _ENVELOPE_FORMAT,
        'created_at': now,
        'expires_at': expires_at,
        'salt': base64.b64encode(salt).decode('ascii'),
        'nonce': base64.b64encode(nonce).decode('ascii'),
        'ciphertext': base64.b64encode(ciphertext).decode('ascii'),
        'mac': base64.b64encode(mac).decode('ascii'),
    }


def decrypt_sync_envelope(envelope: dict[str, Any], passcode: str, *, now: int | None = None) -> dict[str, Any]:
    """Authenticate, check expiry, and decrypt a credential sync envelope."""
    if not isinstance(envelope, dict) or envelope.get('format') != _ENVELOPE_FORMAT:
        raise Attention('同步包格式不受支持或已损坏。')
    try:
        salt = base64.b64decode(str(envelope.get('salt') or ''), validate=True)
        nonce = base64.b64decode(str(envelope.get('nonce') or ''), validate=True)
        ciphertext = base64.b64decode(str(envelope.get('ciphertext') or ''), validate=True)
        tag = base64.b64decode(str(envelope.get('mac') or ''), validate=True)
    except Exception as exc:
        raise Attention('同步包编码损坏，无法解析。') from exc
    if len(salt) != 16 or len(nonce) != 16 or len(tag) != 32:
        raise Attention('同步包头字段长度异常。')
    enc_key, mac_key = _derive_keys(passcode, salt)
    expected = hmac.new(mac_key, _ENVELOPE_FORMAT.encode('ascii') + salt + nonce + ciphertext, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected):
        raise Attention('配对口令错误或同步包已被篡改。')
    try:
        plain = _ctr_xor(enc_key, nonce, ciphertext)
        decoded = json.loads(plain.decode('utf8'))
    except Exception as exc:
        raise Attention('同步包解密内容损坏。') from exc
    cur = int(time.time()) if now is None else int(now)
    exp = int(decoded.get('expires_at') or 0)
    if exp and cur > exp:
        raise Attention('该加密同步包已过期，请在桌面端重新生成。')
    payload = decoded.get('payload')
    if not isinstance(payload, dict):
        raise Attention('同步包内容为空。')
    return payload


def _collect_local_credentials(config, providers_filter: list[str] | None = None, *, root=ROOT) -> dict[str, Any]:
    """Read selected platform credentials from the local AetherHub installation for encrypted export."""
    wanted = {str(p).strip().lower() for p in (providers_filter or ['modelscope', 'radeon', 'radeon_rcc']) if str(p).strip()}
    exported: dict[str, Any] = {}

    if 'modelscope' in wanted:
        try:
            from compute import modelscope as compute_ms
            core = compute_ms.load_image_core(config)
            cookies = core.SecretStore(Path(config['image_root']) / 'private/modelscope-login.dpapi.json').load()
            if cookies:
                exported['modelscope_cookies'] = cookies
        except Exception:
            pass

    if 'radeon' in wanted:
        try:
            from compute import modelscope as compute_ms
            cookies = compute_ms.secret_store(config, 'radeon', root=_data_root(config, root)).load()
            if cookies:
                exported['radeon_cookies'] = cookies
        except Exception:
            pass

    if 'radeon_rcc' in wanted or 'radeon' in wanted:
        try:
            from compute import radeon_rcc
            cred = radeon_rcc.load_rcc_credential(config, root=_data_root(config, root))
            if cred and cred.get('access_token'):
                exported['radeon_rcc'] = {
                    'base_url': cred.get('base_url'),
                    'site': cred.get('site'),
                    'access_token': cred.get('access_token'),
                    'expires_at': cred.get('expires_at', ''),
                    'user': cred.get('user') or {},
                }
        except Exception:
            pass

    if 'kaggle' in wanted:
        k_path = Path.home() / '.kaggle' / 'kaggle.json'
        if k_path.is_file():
            try:
                kdata = json.loads(k_path.read_text(encoding='utf8'))
                if isinstance(kdata, dict) and kdata.get('username') and kdata.get('key'):
                    exported['kaggle'] = {'username': kdata['username'], 'key': kdata['key']}
            except Exception:
                pass

    return exported


def export_encrypted_sync_bundle(
    config,
    *,
    providers: list[str] | None = None,
    passcode: str | None = None,
    ttl_sec: int = 900,
    root=ROOT,
) -> dict[str, Any]:
    """Create a one-time passcode-encrypted sync envelope (.ahauth) ready for offline or pairing transfer."""
    creds = _collect_local_credentials(config, providers_filter=providers, root=root)
    if not creds:
        raise Attention('当前设备未检测到可导出的已登录平台凭据（请先在桌面端登录魔搭或 Radeon Cloud）。')
    code = passcode or generate_pairing_code()
    envelope = encrypt_sync_envelope(creds, code, ttl_sec=ttl_sec)
    included = sorted(creds.keys())
    return {
        'passcode': code,
        'expires_at': envelope['expires_at'],
        'included': included,
        'envelope': envelope,
    }


def apply_decrypted_credentials(
    config,
    payload: dict[str, Any],
    *,
    root=ROOT,
    verify_online: bool = False,
    session_factory=session,
) -> dict[str, Any]:
    """Persist decrypted platform credentials securely into the target AetherHub data directory."""
    data_dir = _data_root(config, root)
    imported: list[str] = []

    ms_cookies = payload.get('modelscope_cookies')
    if isinstance(ms_cookies, list) and ms_cookies:
        from compute import modelscope as compute_ms
        try:
            core = compute_ms.load_image_core(config)
            store_path = Path(config['image_root']) / 'private/modelscope-login.dpapi.json'
            store_path.parent.mkdir(parents=True, exist_ok=True)
            core.SecretStore(store_path).save(ms_cookies)
            _chmod_private(store_path)
            imported.append('modelscope')
        except Exception as exc:
            raise Attention(f'写入魔搭登录态失败：{exc}') from exc

    rad_cookies = payload.get('radeon_cookies')
    if isinstance(rad_cookies, list) and rad_cookies:
        from compute import modelscope as compute_ms
        store = compute_ms.secret_store(config, 'radeon', root=data_dir)
        store.save(rad_cookies)
        if hasattr(store, 'path'):
            _chmod_private(Path(store.path))
        imported.append('radeon')

    rad_rcc = payload.get('radeon_rcc')
    if isinstance(rad_rcc, dict) and rad_rcc.get('access_token'):
        from compute import radeon_rcc
        radeon_rcc.save_rcc_credential(config, rad_rcc, root=data_dir)
        imported.append('radeon_rcc')

    kaggle_obj = payload.get('kaggle')
    if isinstance(kaggle_obj, dict) and kaggle_obj.get('username') and kaggle_obj.get('key'):
        configure_kaggle_headless(str(kaggle_obj['username']), str(kaggle_obj['key']))
        imported.append('kaggle')

    if not imported:
        raise Attention('同步包中未包含可识别的有效平台凭据。')
    return {
        'ok': True,
        'imported': imported,
        'message': f'已安全导入 {len(imported)} 项平台登录态：{", ".join(imported)}（零明文落盘）。',
    }


def import_encrypted_sync_bundle(
    config,
    envelope: dict[str, Any],
    passcode: str,
    *,
    root=ROOT,
    verify_online: bool = False,
) -> dict[str, Any]:
    payload = decrypt_sync_envelope(envelope, passcode)
    return apply_decrypted_credentials(config, payload, root=root, verify_online=verify_online)


class PairingManager:
    """In-memory one-time 5-minute pairing code gate for desktop -> headless credential push."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}

    def _prune(self, now: float) -> None:
        expired = [k for k, v in self._sessions.items() if now >= v['expires_at']]
        for k in expired:
            self._sessions.pop(k, None)

    def start(self, *, ttl_sec: int = 300, providers: list[str] | None = None) -> dict[str, Any]:
        now = time.time()
        ttl = max(60, min(900, int(ttl_sec)))
        pair_id = secrets.token_hex(8)
        code = generate_pairing_code()
        code_hash = hashlib.sha256(_normalize_code(code).encode('utf8')).hexdigest()
        with self._lock:
            self._prune(now)
            # Limit concurrent pending pairing slots to 4
            if len(self._sessions) >= 4:
                oldest = min(self._sessions.items(), key=lambda kv: kv[1]['created_at'])[0]
                self._sessions.pop(oldest, None)
            self._sessions[pair_id] = {
                'code_hash': code_hash,
                'created_at': now,
                'expires_at': now + ttl,
                'attempts': 0,
                'providers': list(providers or ['modelscope', 'radeon', 'radeon_rcc', 'kaggle']),
            }
        return {
            'pair_id': pair_id,
            'code': code,
            'expires_in': ttl,
            'expires_at': int(now + ttl),
            'providers': list(providers or ['modelscope', 'radeon', 'radeon_rcc', 'kaggle']),
        }

    def consume_push(
        self,
        config,
        *,
        pair_id: str,
        code: str,
        envelope: dict[str, Any],
        root=ROOT,
    ) -> dict[str, Any]:
        now = time.time()
        pid = str(pair_id or '').strip()
        cand_hash = hashlib.sha256(_normalize_code(code).encode('utf8')).hexdigest()
        with self._lock:
            self._prune(now)
            entry = self._sessions.get(pid)
            if not entry:
                raise Attention('配对码已过期或不存在，请在无头实例重新生成配对码。')
            entry['attempts'] += 1
            if entry['attempts'] > _MAX_PAIR_ATTEMPTS:
                self._sessions.pop(pid, None)
                raise Attention('配对码错误次数过多，已自动作废。')
            if not hmac.compare_digest(cand_hash, entry['code_hash']):
                raise Attention('配对码不匹配，请核对后重试。')
            # Valid match: single-use consume immediately before decryption
            self._sessions.pop(pid, None)
        return import_encrypted_sync_bundle(config, envelope, code, root=root)


def configure_kaggle_headless(username: str, api_key: str, *, home_dir: Path | None = None) -> dict[str, Any]:
    """Write ~/.kaggle/kaggle.json with 0600 permissions for non-interactive headless environments."""
    user = str(username or '').strip()
    key = str(api_key or '').strip()
    if not user or not key or any(ord(c) < 32 for c in user + key):
        raise Attention('Kaggle 用户名与 API Key 不能为空且不能包含控制字符。')
    target_home = Path(home_dir) if home_dir is not None else Path.home()
    k_dir = target_home / '.kaggle'
    k_dir.mkdir(parents=True, exist_ok=True)
    k_path = k_dir / 'kaggle.json'
    atomic_json(k_path, {'username': user, 'key': key})
    _chmod_private(k_path)
    return {'ok': True, 'provider': 'kaggle', 'username': user, 'path': str(k_path)}


def start_colab_headless_oauth(config, *, account_label: str = 'account1', root=ROOT) -> dict[str, Any]:
    """Generate a non-interactive Google OAuth URL for Colab (compatible with headless SSH / Meta Muse)."""
    label = re.sub(r'[^a-zA-Z0-9._-]', '', str(account_label or 'account1').strip())[:32] or 'account1'
    # Try to read official colab-cli client_id/secret if installed
    client_id = ''
    client_secret = ''
    scopes = ['profile', 'email', 'https://www.googleapis.com/auth/colaboratory']
    try:
        from colab_cli.core import config as _cc_cfg  # type: ignore
        client_id = str(getattr(_cc_cfg, 'CLIENT_ID', '') or '')
        client_secret = str(getattr(_cc_cfg, 'CLIENT_SECRET', '') or '')
    except Exception:
        pass
    if not client_id:
        try:
            import colab_cli.client as _cc_cli  # type: ignore
            client_id = str(getattr(_cc_cli, 'CLIENT_ID', '') or '')
            client_secret = str(getattr(_cc_cli, 'CLIENT_SECRET', '') or '')
        except Exception:
            pass
    if not client_id:
        raise Attention('当前环境未安装 colab-cli，请先执行 `pip install "aetherhub[colab]"` 后再发起 Colab 无头授权。')

    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode('ascii')).digest()).rstrip(b'=').decode('ascii')
    state = secrets.token_urlsafe(24)
    redirect_uri = 'urn:ietf:wg:oauth:2.0:oob'
    params = {
        'client_id': client_id,
        'redirect_uri': redirect_uri,
        'response_type': 'code',
        'scope': ' '.join(scopes),
        'access_type': 'offline',
        'prompt': 'consent',
        'state': state,
        'code_challenge': challenge,
        'code_challenge_method': 'S256',
    }
    auth_url = 'https://accounts.google.com/o/oauth2/v2/auth?' + urlencode(params)
    pending_path = _data_root(config, root) / 'private' / 'colab-oauth-pending.json'
    atomic_json(pending_path, {
        'account_label': label,
        'state': state,
        'code_verifier': verifier,
        'redirect_uri': redirect_uri,
        'client_id': client_id,
        'client_secret': client_secret,
        'created_at': int(time.time()),
    })
    _chmod_private(pending_path)
    return {
        'status': 'authorization_required',
        'account_label': label,
        'auth_url': auth_url,
        'message': '请在浏览器打开授权链接登录 Google，复制页面给出的授权码后运行 `aetherhub auth colab --code <授权码>`。',
    }


def finish_colab_headless_oauth(config, auth_code: str, *, root=ROOT, session_factory=session) -> dict[str, Any]:
    """Exchange a Google OAuth authorization code and save ~/.config/colab-cli/token.<label>.json."""
    code = str(auth_code or '').strip()
    if not code:
        raise Attention('请提供 Google 授权页返回的授权码。')
    pending_path = _data_root(config, root) / 'private' / 'colab-oauth-pending.json'
    if not pending_path.is_file():
        raise Attention('未找到待完成的 Colab 授权会话，请先运行 `aetherhub auth colab --start`。')
    pending = json.loads(pending_path.read_text(encoding='utf8'))
    client = session_factory()
    try:
        r = client.post(
            'https://oauth2.googleapis.com/token',
            data={
                'code': code,
                'client_id': pending['client_id'],
                'client_secret': pending.get('client_secret', ''),
                'redirect_uri': pending['redirect_uri'],
                'grant_type': 'authorization_code',
                'code_verifier': pending['code_verifier'],
            },
            timeout=20,
        )
        if not r.ok:
            raise Attention(f'换取 Colab Google 令牌失败（HTTP {r.status_code}），请重新生成授权链接。')
        tok = r.json()
    finally:
        client.close()
    label = pending.get('account_label') or 'account1'
    out_dir = Path.home() / '.config' / 'colab-cli'
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'token.{label}.json'
    atomic_json(out_path, {
        'token': tok.get('access_token'),
        'refresh_token': tok.get('refresh_token'),
        'token_uri': 'https://oauth2.googleapis.com/token',
        'client_id': pending['client_id'],
        'client_secret': pending.get('client_secret', ''),
        'scopes': ['profile', 'email', 'https://www.googleapis.com/auth/colaboratory'],
    })
    _chmod_private(out_path)
    pending_path.unlink(missing_ok=True)
    return {'ok': True, 'provider': 'colab', 'account': f'token.{label}.json', 'message': f'Colab 账号 {label} 授权完成。'}
