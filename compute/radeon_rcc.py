"""Official AMD Radeon Cloud CLI (RCC) device-link auth & /api/cli/* client (zero cookies, headless-native)."""
from __future__ import annotations

from datetime import datetime, timezone
import ipaddress
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
import uuid
import webbrowser
from urllib.parse import urlsplit

import requests

from gateway import Attention, atomic_json, session

ROOT = Path(__file__).resolve().parent.parent

RCC_SITES = {
    'china': 'https://developer.amd.com.cn/radeon',
    'global': 'https://cloud.amd.com/radeon',
}
DEFAULT_RCC_SITE = 'china'
_OFFICIAL_RCC_HOSTS = frozenset(
    (urlsplit(u).hostname or '').lower().rstrip('.')
    for u in RCC_SITES.values()
    if urlsplit(u).hostname
)
_BLOCKED_METADATA_HOSTS = frozenset({'169.254.169.254', '0.0.0.0', '::'})


def _data_root(config=None, root=ROOT) -> Path:
    return Path((config or {}).get('workbench_root') or root)


def rcc_token_path(config=None, root=ROOT) -> Path:
    return _data_root(config, root) / 'private' / 'radeon-rcc.json'


def rcc_pending_path(config=None, root=ROOT) -> Path:
    return _data_root(config, root) / 'private' / 'radeon-rcc-pending.json'


def _chmod_private(path: Path) -> None:
    if os.name != 'nt':
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _extra_allowed_rcc_hosts() -> tuple[set[str], set[str]]:
    """Parse optional operator-only AETHERHUB_RCC_ALLOWED_HOSTS (comma-separated host or host:port)."""
    raw = str(os.environ.get('AETHERHUB_RCC_ALLOWED_HOSTS') or '').strip()
    hosts: set[str] = set()
    host_ports: set[str] = set()
    if not raw:
        return hosts, host_ports
    for entry in raw.split(','):
        item = entry.strip().lower()
        if not item or '*' in item or any(c in item for c in ('/', '\\', '@', '?', '#', ' ', '\t', '\r', '\n')):
            continue
        if item.startswith('['):
            parsed = urlsplit(f'https://{item}')
            h = (parsed.hostname or '').lower().rstrip('.')
            try:
                p = parsed.port
            except ValueError:
                continue
        elif ':' in item:
            h_part, p_part = item.rsplit(':', 1)
            h = h_part.strip().lower().rstrip('.')
            if not p_part.isdigit():
                continue
            p = int(p_part)
            if not (1 <= p <= 65535):
                continue
        else:
            h = item.rstrip('.')
            p = None
        if not h or h in _BLOCKED_METADATA_HOSTS:
            continue
        try:
            ip_obj = ipaddress.ip_address(h)
            if ip_obj.is_link_local or ip_obj.is_unspecified:
                continue
        except ValueError:
            pass
        if p is not None:
            host_ports.add(f'{h}:{p}')
        else:
            hosts.add(h)
    return hosts, host_ports


def validate_rcc_base_url(raw_url: str | None) -> str:
    """Strictly validate an RCC base URL against official RCC_SITES hosts (or explicit AETHERHUB_RCC_ALLOWED_HOSTS)."""
    cleaned = str(raw_url or '').strip().rstrip('/')
    if not cleaned or any(ord(c) <= 32 for c in cleaned):
        raise Attention('Radeon Cloud RCC 地址必须为合法的官方 HTTPS URL。')
    parsed = urlsplit(cleaned)
    if parsed.scheme != 'https' or not parsed.hostname:
        raise Attention('Radeon Cloud RCC 地址必须为合法的官方 HTTPS URL。')
    if parsed.username or parsed.password:
        raise Attention('Radeon Cloud RCC 地址不允许包含认证凭据信息。')
    if parsed.query or parsed.fragment:
        raise Attention('Radeon Cloud RCC 地址不允许包含查询参数或锚点。')
    if '..' in (parsed.path or '').split('/'):
        raise Attention('Radeon Cloud RCC 地址路径无效。')
    host = parsed.hostname.lower().rstrip('.')
    try:
        port = parsed.port
    except ValueError as exc:
        raise Attention('Radeon Cloud RCC 地址端口无效。') from exc

    if host in _OFFICIAL_RCC_HOSTS:
        if port not in (None, 443):
            raise Attention('官方 Radeon Cloud RCC 地址仅允许标准 HTTPS（443）端口。')
        return cleaned

    extra_hosts, extra_host_ports = _extra_allowed_rcc_hosts()
    if host in extra_hosts and port in (None, 443):
        return cleaned
    if port is not None and f'{host}:{port}' in extra_host_ports:
        return cleaned

    allowed_str = ', '.join(sorted(_OFFICIAL_RCC_HOSTS))
    raise Attention(
        f'已拒绝非官方 Radeon Cloud RCC 域名（{host}）：仅允许官方 HTTPS 域名 {allowed_str}'
        '（企业/测试环境可通过本机环境变量 AETHERHUB_RCC_ALLOWED_HOSTS 显式加白）。'
    )


def _resolve_base_url(site: str | None = None, base_url: str | None = None) -> tuple[str, str]:
    raw_url = str(base_url or os.environ.get('RCC_URL') or os.environ.get('RCC_DEFAULT_URL') or '').strip().rstrip('/')
    site_key = str(site or DEFAULT_RCC_SITE).strip().lower()
    if raw_url:
        validated = validate_rcc_base_url(raw_url)
        return site_key or 'custom', validated
    if site_key not in RCC_SITES:
        site_key = DEFAULT_RCC_SITE
    return site_key, validate_rcc_base_url(RCC_SITES[site_key])


def _load_external_rcc_cli_token() -> dict | None:
    """Optionally reuse a token already authorized via standalone `rcc auth login`."""
    env_tok = str(os.environ.get('RCC_TOKEN') or '').strip()
    if env_tok and not env_tok.startswith('rc-'):
        try:
            _, url = _resolve_base_url(base_url=os.environ.get('RCC_URL') or os.environ.get('RCC_DEFAULT_URL'))
        except Attention:
            return None
        return {'access_token': env_tok, 'base_url': url, 'site': 'env', 'source': 'env'}
    candidates = [
        Path.home() / '.config' / 'rcc' / 'config.json',
        Path(os.environ.get('APPDATA', '')) / 'rcc' / 'config.json' if os.environ.get('APPDATA') else None,
        Path(os.environ.get('LOCALAPPDATA', '')) / 'rcc' / 'config.json' if os.environ.get('LOCALAPPDATA') else None,
    ]
    for path in candidates:
        if not path or not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        profiles = data.get('profiles') or data.get('accounts') or {}
        active = data.get('active_profile') or data.get('default_profile') or data.get('current_profile')
        entry = None
        if isinstance(profiles, dict) and active and isinstance(profiles.get(active), dict):
            entry = profiles[active]
        elif isinstance(profiles, dict):
            entry = next((v for v in profiles.values() if isinstance(v, dict) and (v.get('token') or v.get('access_token'))), None)
        elif data.get('token') or data.get('access_token'):
            entry = data
        if isinstance(entry, dict):
            tok = str(entry.get('access_token') or entry.get('token') or '').strip()
            if tok and not tok.startswith('rc-'):
                raw_url = str(entry.get('base_url') or entry.get('url') or RCC_SITES[DEFAULT_RCC_SITE]).rstrip('/')
                try:
                    url = validate_rcc_base_url(raw_url)
                except Attention:
                    continue
                return {
                    'access_token': tok,
                    'base_url': url,
                    'site': str(entry.get('site') or DEFAULT_RCC_SITE),
                    'user': entry.get('user') if isinstance(entry.get('user'), dict) else {},
                    'expires_at': str(entry.get('expires_at') or ''),
                    'source': 'external_rcc_cli',
                }
    return None


def _parse_expiry_timestamp(raw) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        if val <= 0:
            return None
        return val / 1000.0 if val > 1e12 else val
    text = str(raw).strip()
    if not text:
        return None
    try:
        num = float(text)
        if num <= 0:
            return None
        return num / 1000.0 if num > 1e12 else num
    except ValueError:
        pass
    try:
        iso = text[:-1] + '+00:00' if text.endswith(('Z', 'z')) else text
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def is_rcc_credential_expired(cred: dict | None, *, now: float | None = None, leeway_sec: float = 0.0) -> bool:
    """Return True if an RCC credential record is missing, explicitly invalidated, or past expires_at."""
    if not isinstance(cred, dict):
        return True
    tok = str(cred.get('access_token') or '').strip()
    if not tok or tok.startswith('rc-'):
        return True
    if cred.get('expired') is True:
        return True
    status = str(cred.get('status') or '').strip().lower()
    if status in {'expired', 'revoked', 'invalid', 'denied'}:
        return True
    exp_ts = _parse_expiry_timestamp(cred.get('expires_at'))
    if exp_ts is not None:
        cur = time.time() if now is None else float(now)
        if exp_ts <= cur + float(leeway_sec):
            return True
    return False


def _mark_local_rcc_expired(config, token: str, *, root=ROOT, reason: str = 'token_expired') -> None:
    path = rcc_token_path(config, root)
    if not path.is_file():
        return
    try:
        data = json.loads(path.read_text(encoding='utf8'))
        if not isinstance(data, dict):
            return
        if str(data.get('access_token') or '').strip() != str(token or '').strip():
            return
        if data.get('expired') is True and data.get('status') == 'expired':
            return
        data['expired'] = True
        data['status'] = 'expired'
        data['expired_reason'] = str(reason or 'token_expired')
        data['expired_at'] = int(time.time())
        atomic_json(path, data)
        _chmod_private(path)
    except Exception:
        pass


def load_rcc_credential(
    config=None,
    root=ROOT,
    *,
    include_expired: bool = False,
    now: float | None = None,
) -> dict | None:
    path = rcc_token_path(config, root)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding='utf8'))
            if isinstance(data, dict):
                tok = str(data.get('access_token') or '').strip()
                if tok and not tok.startswith('rc-'):
                    raw_base = data.get('base_url') or RCC_SITES[DEFAULT_RCC_SITE]
                    try:
                        data['base_url'] = validate_rcc_base_url(raw_base)
                    except Attention:
                        data = None
                    if data is not None:
                        data.setdefault('site', DEFAULT_RCC_SITE)
                        data.setdefault('source', 'aetherhub_rcc')
                        if include_expired or not is_rcc_credential_expired(data, now=now):
                            return data
        except (OSError, ValueError):
            pass
    ext = _load_external_rcc_cli_token()
    if ext is not None and (include_expired or not is_rcc_credential_expired(ext, now=now)):
        return ext
    return None


def has_rcc_credential(config=None, root=ROOT, *, now: float | None = None) -> bool:
    return load_rcc_credential(config, root, include_expired=False, now=now) is not None


def save_rcc_credential(config, record: dict, *, root=ROOT) -> Path:
    tok = str(record.get('access_token') or '').strip()
    if not tok or tok.startswith('rc-'):
        raise Attention('无效的 Radeon Cloud RCC 令牌（仅接受官方 rcc_ 设备授权令牌，不接受模型转发 rc- Key）。')
    safe_base = validate_rcc_base_url(record.get('base_url') or RCC_SITES[DEFAULT_RCC_SITE])
    path = rcc_token_path(config, root)
    atomic_json(path, {
        'base_url': safe_base,
        'site': str(record.get('site') or DEFAULT_RCC_SITE),
        'access_token': tok,
        'expires_at': str(record.get('expires_at') or ''),
        'user': record.get('user') if isinstance(record.get('user'), dict) else {},
        'saved_at': int(time.time()),
    })
    _chmod_private(path)
    return path


def _validate_handoff_url(url: str, base_url: str) -> str:
    raw = str(url or '').strip()
    safe_base = validate_rcc_base_url(base_url)
    parsed = urlsplit(raw)
    base = urlsplit(safe_base)
    if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password:
        raise Attention('Radeon Cloud 返回的授权链接格式异常。')
    if parsed.hostname.lower().rstrip('.') != (base.hostname or '').lower().rstrip('.'):
        raise Attention('Radeon Cloud 授权链接域名与当前站点不匹配，已拒绝跳转。')
    if parsed.port != base.port:
        raise Attention('Radeon Cloud 授权链接端口与当前站点不匹配，已拒绝跳转。')
    return raw


def start_rcc_auth(
    config,
    *,
    site: str = DEFAULT_RCC_SITE,
    base_url: str | None = None,
    device_name: str | None = None,
    root=ROOT,
    session_factory=session,
) -> dict:
    """Start AMD Radeon Cloud official one-time browser-link authorization (works headless & cross-device)."""
    site_key, url = _resolve_base_url(site, base_url)
    dev = str(device_name or f'AetherHub ({socket.gethostname()})')[:64]
    client = session_factory()
    try:
        r = client.post(
            f'{url}/api/cli/auth/start',
            json={'device_name': dev},
            headers={'Accept': 'application/json', 'User-Agent': 'AetherHub/0.2.0'},
            timeout=20,
        )
        if r.status_code == 404:
            raise Attention('当前 Radeon Cloud 站点尚未开启官方 RCC 设备授权接口，请改用内置窗口或同步导入。')
        if not r.ok:
            detail = ''
            try:
                body = r.json()
                detail = str(body.get('detail') or body.get('message') or '')
            except ValueError:
                detail = r.text[:160]
            raise Attention(f'发起 Radeon Cloud 官方链接授权失败（HTTP {r.status_code}）：{detail or "请稍后重试"}')
        data = r.json()
    except requests.RequestException as exc:
        raise Attention(f'无法连接 Radeon Cloud 授权接口：{exc}') from exc
    finally:
        client.close()

    tx_id = str(data.get('transaction_id') or '').strip()
    secret = str(data.get('secret') or '').strip()
    ver_url = _validate_handoff_url(str(data.get('verification_uri_complete') or ''), url)
    if not tx_id or not secret:
        raise Attention('Radeon Cloud 未返回有效的设备授权事务编号。')

    pending = {
        'transaction_id': tx_id,
        'secret': secret,
        'base_url': url,
        'site': site_key,
        'verification_url': ver_url,
        'expires_at': str(data.get('expires_at') or ''),
        'interval': max(1.0, float(data.get('interval') or 2.0)),
        'created_at': int(time.time()),
    }
    p_path = rcc_pending_path(config, root)
    atomic_json(p_path, pending)
    _chmod_private(p_path)
    return {
        'status': 'authorization_required',
        'site': site_key,
        'base_url': url,
        'transaction_id': tx_id,
        'verification_url': ver_url,
        'expires_at': pending['expires_at'],
        'interval': pending['interval'],
        'message': '请在任意设备浏览器打开该一次性链接并确认授权，完成后 AetherHub 将自动获取官方 RCC 令牌（无需 Cookie）。',
    }


def poll_rcc_auth(
    config,
    *,
    transaction_id: str | None = None,
    root=ROOT,
    session_factory=session,
) -> dict:
    """Poll a pending AMD Radeon Cloud RCC authorization transaction and persist the scoped token once approved."""
    p_path = rcc_pending_path(config, root)
    if not p_path.is_file():
        raise Attention('当前没有待确认的 Radeon Cloud 授权请求，请先重新生成授权链接。')
    try:
        pending = json.loads(p_path.read_text(encoding='utf8'))
    except (OSError, ValueError) as exc:
        raise Attention('Radeon Cloud 授权状态文件损坏，请重新发起授权。') from exc

    tx_id = str(transaction_id or pending.get('transaction_id') or '').strip()
    if tx_id != str(pending.get('transaction_id') or ''):
        raise Attention('授权事务编号不匹配，请使用最新生成的授权链接。')
    secret = str(pending.get('secret') or '')
    url = validate_rcc_base_url(pending.get('base_url') or RCC_SITES[DEFAULT_RCC_SITE])

    client = session_factory()
    try:
        r = client.post(
            f'{url}/api/cli/auth/poll',
            json={'transaction_id': tx_id, 'secret': secret},
            headers={'Accept': 'application/json', 'User-Agent': 'AetherHub/0.2.0'},
            timeout=20,
        )
        if r.status_code in {409, 410}:
            p_path.unlink(missing_ok=True)
            return {'status': 'expired', 'authenticated': False, 'message': '授权链接已过期或已被使用，请重新生成。'}
        if r.status_code == 403:
            p_path.unlink(missing_ok=True)
            return {'status': 'denied', 'authenticated': False, 'message': '账号已拒绝本次设备授权。'}
        if not r.ok:
            return {'status': 'error', 'authenticated': False, 'message': f'轮询授权状态失败（HTTP {r.status_code}）。'}
        data = r.json()
    except requests.RequestException as exc:
        return {'status': 'error', 'authenticated': False, 'message': f'网络暂时不可达：{exc}'}
    finally:
        client.close()

    status = str(data.get('status') or 'pending').strip().lower()
    if status == 'authorized':
        access_token = str(data.get('access_token') or '').strip()
        user = data.get('user') if isinstance(data.get('user'), dict) else {}
        expires_at = str(data.get('expires_at') or '')
        save_rcc_credential(config, {
            'base_url': url,
            'site': pending.get('site') or DEFAULT_RCC_SITE,
            'access_token': access_token,
            'expires_at': expires_at,
            'user': user,
        }, root=root)
        p_path.unlink(missing_ok=True)
        return {
            'status': 'authorized',
            'authenticated': True,
            'via': 'rcc_device_auth',
            'user': user,
            'expires_at': expires_at,
            'message': 'Radeon Cloud 官方设备授权已完成（已保存隔离 RCC 令牌，免 Cookie）。',
        }
    if status in {'denied', 'rejected', 'expired', 'consumed', 'revoked'}:
        p_path.unlink(missing_ok=True)
        return {'status': status, 'authenticated': False, 'message': f'Radeon Cloud 授权状态：{status}，请重新生成链接。'}
    return {
        'status': 'pending',
        'authenticated': False,
        'interval': max(1.0, float(data.get('interval') or pending.get('interval') or 2.0)),
        'verification_url': pending.get('verification_url') or '',
        'message': '等待你在浏览器中点击确认授权…',
    }


def authenticate_rcc_blocking(
    config,
    *,
    site: str = DEFAULT_RCC_SITE,
    base_url: str | None = None,
    open_browser: bool = False,
    timeout: float = 300.0,
    on_url=None,
    root=ROOT,
    session_factory=session,
) -> dict:
    """Interactive/headless one-command RCC device-link authorization."""
    started = start_rcc_auth(config, site=site, base_url=base_url, root=root, session_factory=session_factory)
    ver_url = started['verification_url']
    if callable(on_url):
        on_url(ver_url, started)
    if open_browser:
        try:
            webbrowser.open(ver_url)
        except Exception:
            pass
    deadline = time.monotonic() + max(5.0, float(timeout))
    interval = float(started.get('interval') or 2.0)
    while time.monotonic() < deadline:
        res = poll_rcc_auth(config, transaction_id=started['transaction_id'], root=root, session_factory=session_factory)
        if res.get('authenticated'):
            return res
        if res.get('status') in {'denied', 'rejected', 'expired', 'consumed', 'revoked'}:
            raise Attention(res.get('message') or 'Radeon Cloud 授权未完成。')
        time.sleep(min(float(res.get('interval') or interval), max(0.5, deadline - time.monotonic())))
    raise Attention('Radeon Cloud 设备授权超时（5 分钟内未确认），请重试。')


def _rcc_headers(token: str) -> dict[str, str]:
    return {
        'Authorization': f'Bearer {token}',
        'Accept': 'application/json',
        'User-Agent': 'AetherHub/0.2.0',
    }


def extract_rcc_queue_info(payload: dict | None) -> dict:
    """Extract normalized queue/allocation telemetry from an RCC instance or create response."""
    if not isinstance(payload, dict):
        return {}
    sources = [payload]
    for nested_key in ('instance', 'queue', 'launch_job', 'allocation', 'data'):
        sub = payload.get(nested_key)
        if isinstance(sub, dict):
            sources.append(sub)

    def _first(*keys):
        for src in sources:
            for k in keys:
                val = src.get(k)
                if val is not None and val != '':
                    return val
        return None

    status = str(_first('status', 'state') or '').strip().lower()
    phase = str(_first('phase', 'stage', 'queue_phase', 'allocation_phase') or '').strip().lower()
    raw_pos = _first('queue_position', 'position', 'queue_rank', 'rank')
    raw_size = _first('queue_size', 'queue_limit', 'queue_total', 'total_in_queue', 'max_queue_size')
    qpos = int(raw_pos) if isinstance(raw_pos, (int, float)) and not isinstance(raw_pos, bool) and int(raw_pos) > 0 else None
    qsize = int(raw_size) if isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool) and int(raw_size) > 0 else None
    gpu_allocated = _first('gpu_allocated', 'has_gpu')
    status_url = str(_first('status_url', 'job_url') or '').strip()
    instance_id = str(_first('instance_id', 'id') or '').strip()
    out: dict = {}
    if status:
        out['status'] = status
    if phase:
        out['phase'] = phase
    if qpos is not None:
        out['queue_position'] = qpos
    if qsize is not None:
        out['queue_size'] = qsize
    if isinstance(gpu_allocated, bool):
        out['gpu_allocated'] = gpu_allocated
    if status_url:
        out['status_url'] = status_url
    if instance_id:
        out['instance_id'] = instance_id
    return out


def _find_or_create_ssh_public_key(config=None, *, root=ROOT) -> str | None:
    """Return an existing local SSH public key, or generate a dedicated Ed25519 key under private/ssh."""
    ssh_dir = Path.home() / '.ssh'
    candidates = [
        ssh_dir / 'id_ed25519.pub',
        ssh_dir / 'id_rsa.pub',
        ssh_dir / 'id_ecdsa.pub',
        _data_root(config, root) / 'private' / 'ssh' / 'aetherhub_ed25519.pub',
    ]
    for path in candidates:
        try:
            if path.is_file():
                text = path.read_text(encoding='utf8', errors='replace').strip()
                if text.startswith(('ssh-', 'ecdsa-', 'sk-')):
                    return text
        except OSError:
            continue

    key_dir = _data_root(config, root) / 'private' / 'ssh'
    priv_path = key_dir / 'aetherhub_ed25519'
    pub_path = key_dir / 'aetherhub_ed25519.pub'
    keygen = shutil.which('ssh-keygen')
    if not keygen:
        return None
    try:
        key_dir.mkdir(parents=True, exist_ok=True)
        if not pub_path.is_file():
            subprocess.run(
                [keygen, '-t', 'ed25519', '-N', '', '-C', 'aetherhub@local', '-f', str(priv_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            if os.name != 'nt' and priv_path.is_file():
                os.chmod(priv_path, 0o600)
        if pub_path.is_file():
            text = pub_path.read_text(encoding='utf8', errors='replace').strip()
            if text.startswith(('ssh-', 'ecdsa-', 'sk-')):
                return text
    except Exception:
        return None
    return None


def rcc_ensure_ssh_key(
    config,
    *,
    client=None,
    base_url: str | None = None,
    headers: dict | None = None,
    root=ROOT,
    session_factory=session,
) -> dict:
    """Register a local SSH public key via official /api/cli/ssh-key so first-time RCC launches succeed."""
    pub_key = _find_or_create_ssh_public_key(config, root=root)
    if not pub_key:
        return {'configured': False, 'reason': 'no_local_ssh_key'}
    own_client = client is None
    if own_client:
        cred = load_rcc_credential(config, root=root)
        if not cred:
            return {'configured': False, 'reason': 'no_token'}
        base_url = validate_rcc_base_url(cred['base_url'])
        headers = _rcc_headers(cred['access_token'])
        client = session_factory()
    else:
        base_url = validate_rcc_base_url(base_url)
    try:
        r = client.post(
            f'{base_url}/api/cli/ssh-key',
            json={'public_key': pub_key, 'ssh_public_key': pub_key, 'name': 'aetherhub'},
            headers=headers,
            timeout=15,
        )
        if r.status_code in {200, 201, 204, 409}:
            return {'configured': True, 'http_status': r.status_code}
        return {'configured': False, 'http_status': r.status_code, 'reason': r.text[:200]}
    except requests.RequestException as exc:
        return {'configured': False, 'reason': str(exc)}
    finally:
        if own_client and hasattr(client, 'close'):
            client.close()


def rcc_probe_account_and_instance(config, *, root=ROOT, session_factory=session) -> dict:
    """Query /api/cli/account and /api/cli/instances/current using the saved RCC token."""
    cred = load_rcc_credential(config, root=root)
    if not cred:
        return {'authenticated': False, 'via': 'rcc', 'reason': 'no_token'}
    base = validate_rcc_base_url(cred['base_url'])
    hdr = _rcc_headers(cred['access_token'])
    client = session_factory()
    try:
        r_acc = client.get(f'{base}/api/cli/account', headers=hdr, timeout=(4, 8))
        if r_acc.status_code in {401, 403}:
            if cred.get('source') == 'aetherhub_rcc':
                _mark_local_rcc_expired(config, cred['access_token'], root=root, reason=f'http_{r_acc.status_code}')
            return {'authenticated': False, 'via': 'rcc', 'reason': 'token_expired'}
        if not r_acc.ok:
            return {'authenticated': False, 'via': 'rcc', 'reason': f'http_{r_acc.status_code}'}
        acc = r_acc.json() if r_acc.content else {}
        credits = acc.get('credits')
        if credits is None and isinstance(acc.get('account'), dict):
            credits = acc['account'].get('credits')
        unlimited = bool(acc.get('unlimited_credits') or (isinstance(acc.get('account'), dict) and acc['account'].get('unlimited_credits')))

        inst = {}
        r_inst = client.get(f'{base}/api/cli/instances/current', headers=hdr, timeout=(4, 8))
        if r_inst.ok and r_inst.content:
            inst = r_inst.json()
        elif r_inst.status_code == 404:
            inst = {'status': 'not_found'}

        caps = {}
        try:
            r_cap = client.get(f'{base}/api/cli/capabilities', headers=hdr, timeout=(3, 5))
            if r_cap.ok and r_cap.content:
                caps = r_cap.json()
        except requests.RequestException:
            pass

        inst_dict = inst if isinstance(inst, dict) else {}
        return {
            'authenticated': True,
            'via': 'rcc',
            'source': cred.get('source') or 'aetherhub_rcc',
            'site': cred.get('site') or DEFAULT_RCC_SITE,
            'base_url': base,
            'user': acc.get('user') if isinstance(acc.get('user'), dict) else acc,
            'credits': float(credits) if isinstance(credits, (int, float)) else None,
            'unlimited_credits': unlimited,
            'instance': inst_dict,
            'queue': extract_rcc_queue_info(inst_dict),
            'capabilities': caps if isinstance(caps, dict) else {},
        }
    except requests.RequestException as exc:
        return {'authenticated': False, 'via': 'rcc', 'reason': f'network_error:{exc}'}
    finally:
        client.close()


def rcc_create_instance(
    config,
    *,
    ssh_enabled: bool = True,
    root=ROOT,
    session_factory=session,
) -> dict:
    """Create/queue a Radeon Cloud Jupyter (+SSH) instance via official /api/cli/instances."""
    cred = load_rcc_credential(config, root=root)
    if not cred:
        raise Attention('尚未完成 Radeon Cloud 官方 RCC 授权。')
    base = validate_rcc_base_url(cred['base_url'])
    hdr = _rcc_headers(cred['access_token'])
    client = session_factory()
    try:
        # Resolve default approved pod_type & resource_template from catalog
        pod_type = 'one-click'
        resource_template = 'resource-16c55g1u'
        environment = None
        ssh_configured = None
        try:
            r_cat = client.get(f'{base}/api/cli/catalog', headers=hdr, timeout=15)
            if r_cat.ok:
                cat = r_cat.json()
                if isinstance(cat, dict) and 'ssh_configured' in cat:
                    ssh_configured = bool(cat.get('ssh_configured'))
                pools = cat.get('resource_pools') or cat.get('pools') or []
                if isinstance(pools, list) and pools:
                    first_pool = pools[0] if isinstance(pools[0], dict) else {}
                    pod_type = str(first_pool.get('pod_type') or first_pool.get('id') or pod_type)
                templates = cat.get('resource_templates') or cat.get('templates') or []
                if isinstance(templates, list) and templates:
                    first_tpl = templates[0] if isinstance(templates[0], dict) else {}
                    resource_template = str(first_tpl.get('name') or first_tpl.get('id') or resource_template)
                envs = cat.get('environments') or cat.get('images') or []
                if isinstance(envs, list) and envs:
                    first_env = envs[0] if isinstance(envs[0], dict) else {}
                    environment = str(first_env.get('name') or first_env.get('id') or '') or None
        except Exception:
            pass

        effective_ssh = bool(ssh_enabled)
        ssh_key_uploaded = False
        if effective_ssh and ssh_configured is False:
            key_res = rcc_ensure_ssh_key(config, client=client, base_url=base, headers=hdr, root=root)
            if key_res.get('configured'):
                ssh_key_uploaded = True
            else:
                # AetherHub operates via Jupyter Terminal WebSocket; degrade cleanly if SSH key unavailable.
                effective_ssh = False

        def _submit_create(use_ssh: bool):
            body = {
                'pod_type': pod_type,
                'resource_template': resource_template,
                'instance_type': 'jupyter',
                'ssh_enabled': bool(use_ssh),
            }
            if environment:
                body['environment'] = environment
            resp = client.post(
                f'{base}/api/cli/instances',
                json=body,
                headers={**hdr, 'Idempotency-Key': str(uuid.uuid4())},
                timeout=30,
            )
            pl = {}
            try:
                pl = resp.json() if resp.content else {}
            except ValueError:
                pl = {'detail': resp.text[:240]}
            det = pl.get('detail') if isinstance(pl, dict) else {}
            cd = str((det.get('code') if isinstance(det, dict) else '') or pl.get('code') or '').lower()
            ms = str((det.get('message') if isinstance(det, dict) else det) or pl.get('message') or '')
            return resp, pl, cd, ms

        r, payload, code, msg = _submit_create(effective_ssh)
        # Auto-heal if the platform rejects first-time launch due to missing SSH key.
        if (
            effective_ssh
            and r.status_code in {400, 422}
            and ('ssh' in code or 'ssh' in msg.lower() or 'public key' in msg.lower() or 'add-key' in msg.lower())
        ):
            if not ssh_key_uploaded:
                key_res = rcc_ensure_ssh_key(config, client=client, base_url=base, headers=hdr, root=root)
                if key_res.get('configured'):
                    ssh_key_uploaded = True
                    r, payload, code, msg = _submit_create(True)
            if r.status_code in {400, 422}:
                r, payload, code, msg = _submit_create(False)

        if r.status_code in {200, 201, 202}:
            return {
                'status': 'queued' if r.status_code == 202 else 'ready',
                'via': 'rcc',
                'instance': payload,
                'queue': extract_rcc_queue_info(payload),
                'ssh_key_uploaded': ssh_key_uploaded,
                'message': msg or '已通过官方 RCC API 提交 Radeon Cloud 开机请求。',
            }
        if r.status_code == 409 and code in {'pool_wait_full', 'launch_queue_full', 'pool_wait_expired', 'pool_full'}:
            return {
                'status': 'queue_full',
                'via': 'rcc',
                'code': code,
                'message': msg or 'Radeon Cloud 排队席位暂满，将自动重试排队。',
            }
        if r.status_code == 409 and ('already' in msg.lower() or code == 'instance_already_exists'):
            return {'status': 'already_active', 'via': 'rcc', 'message': msg or '已有运行中的 Radeon Cloud 实例。'}
        if r.status_code in {401, 403}:
            if cred.get('source') == 'aetherhub_rcc':
                _mark_local_rcc_expired(config, cred['access_token'], root=root, reason=f'http_{r.status_code}')
            return {'status': 'auth_required', 'via': 'rcc', 'message': msg or 'Radeon Cloud RCC 令牌已失效，请重新授权。'}
        return {'status': 'error', 'via': 'rcc', 'http_status': r.status_code, 'code': code, 'message': msg or f'HTTP {r.status_code}'}
    except requests.RequestException as exc:
        return {'status': 'error', 'via': 'rcc', 'message': str(exc)}
    finally:
        client.close()


def rcc_open_current_instance(config, *, root=ROOT, session_factory=session) -> dict:
    """Obtain the official Jupyter handoff URL for the current Radeon instance via /api/cli/instances/current/open."""
    cred = load_rcc_credential(config, root=root)
    if not cred:
        raise Attention('尚未完成 Radeon Cloud 官方 RCC 授权。')
    base = validate_rcc_base_url(cred['base_url'])
    hdr = _rcc_headers(cred['access_token'])
    client = session_factory()
    try:
        r = client.post(f'{base}/api/cli/instances/current/open', json={}, headers=hdr, timeout=25, allow_redirects=False)
        if r.status_code == 405:
            r = client.get(f'{base}/api/cli/instances/current/open', headers=hdr, timeout=25, allow_redirects=False)
        if r.status_code in {301, 302, 303, 307, 308} and r.headers.get('Location'):
            return {'url': str(r.headers['Location']).strip(), 'via': 'rcc'}
        if r.status_code in {401, 403}:
            if cred.get('source') == 'aetherhub_rcc':
                _mark_local_rcc_expired(config, cred['access_token'], root=root, reason=f'http_{r.status_code}')
            raise Attention('Radeon Cloud RCC 令牌已失效，请重新运行官方链接授权。')
        if not r.ok:
            raise Attention(f'通过 RCC 获取 Radeon Notebook 地址失败（HTTP {r.status_code}）。')
        data = r.json() if r.content else {}
        url = str(data.get('url') or data.get('open_url') or data.get('notebook_url') or '').strip()
        if not url:
            raise Attention('Radeon Cloud RCC 接口未返回有效的 Notebook 跳转地址。')
        return {
            'url': url,
            'instance_id': str(data.get('instance_id') or data.get('id') or '').strip(),
            'via': 'rcc',
        }
    except requests.RequestException as exc:
        raise Attention(f'通过 RCC 连接 Radeon Notebook 失败：{exc}') from exc
    finally:
        client.close()


def rcc_delete_instance(config, *, root=ROOT, session_factory=session) -> dict:
    """Destroy the current Radeon Cloud instance via official DELETE /api/cli/instances/current."""
    cred = load_rcc_credential(config, root=root)
    if not cred:
        return {'destroyed': False, 'reason': 'no_token'}
    base = validate_rcc_base_url(cred['base_url'])
    client = session_factory()
    try:
        r = client.delete(
            f'{base}/api/cli/instances/current',
            json={'confirm': True},
            headers=_rcc_headers(cred['access_token']),
            timeout=20,
        )
        if r.status_code in {200, 202, 204, 404}:
            return {'destroyed': True, 'via': 'rcc', 'status_code': r.status_code}
        return {'destroyed': False, 'via': 'rcc', 'status_code': r.status_code, 'message': r.text[:200]}
    except requests.RequestException as exc:
        return {'destroyed': False, 'via': 'rcc', 'message': str(exc)}
    finally:
        client.close()


def rcc_logout(config, *, root=ROOT, session_factory=session) -> dict:
    """Revoke and delete the locally saved AetherHub RCC token."""
    path = rcc_token_path(config, root)
    cred = load_rcc_credential(config, root=root, include_expired=True)
    if cred and cred.get('source') == 'aetherhub_rcc':
        try:
            safe_base = validate_rcc_base_url(cred['base_url'])
        except Attention:
            safe_base = None
        if safe_base:
            client = session_factory()
            try:
                client.post(f"{safe_base}/api/cli/auth/logout", json={}, headers=_rcc_headers(cred['access_token']), timeout=10)
            except Exception:
                pass
            finally:
                client.close()
    path.unlink(missing_ok=True)
    rcc_pending_path(config, root).unlink(missing_ok=True)
    return {'logged_out': True}
