"""Official AMD Radeon Cloud CLI (RCC) device-link auth & /api/cli/* client (zero cookies, headless-native)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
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


def _resolve_base_url(site: str | None = None, base_url: str | None = None) -> tuple[str, str]:
    raw_url = str(base_url or os.environ.get('RCC_URL') or os.environ.get('RCC_DEFAULT_URL') or '').strip().rstrip('/')
    site_key = str(site or DEFAULT_RCC_SITE).strip().lower()
    if raw_url:
        parsed = urlsplit(raw_url)
        if parsed.scheme != 'https' or not parsed.hostname:
            raise Attention('Radeon Cloud RCC 地址必须为合法的 HTTPS URL。')
        return site_key or 'custom', raw_url
    if site_key not in RCC_SITES:
        site_key = DEFAULT_RCC_SITE
    return site_key, RCC_SITES[site_key]


def _load_external_rcc_cli_token() -> dict | None:
    """Optionally reuse a token already authorized via standalone `rcc auth login`."""
    env_tok = str(os.environ.get('RCC_TOKEN') or '').strip()
    if env_tok and not env_tok.startswith('rc-'):
        _, url = _resolve_base_url(base_url=os.environ.get('RCC_URL') or os.environ.get('RCC_DEFAULT_URL'))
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
                url = str(entry.get('base_url') or entry.get('url') or RCC_SITES[DEFAULT_RCC_SITE]).rstrip('/')
                return {
                    'access_token': tok,
                    'base_url': url,
                    'site': str(entry.get('site') or DEFAULT_RCC_SITE),
                    'user': entry.get('user') if isinstance(entry.get('user'), dict) else {},
                    'expires_at': str(entry.get('expires_at') or ''),
                    'source': 'external_rcc_cli',
                }
    return None


def load_rcc_credential(config=None, root=ROOT) -> dict | None:
    path = rcc_token_path(config, root)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding='utf8'))
            tok = str((data or {}).get('access_token') or '').strip()
            if tok and not tok.startswith('rc-'):
                data.setdefault('base_url', RCC_SITES[DEFAULT_RCC_SITE])
                data.setdefault('site', DEFAULT_RCC_SITE)
                data.setdefault('source', 'aetherhub_rcc')
                return data
        except (OSError, ValueError):
            pass
    return _load_external_rcc_cli_token()


def has_rcc_credential(config=None, root=ROOT) -> bool:
    return load_rcc_credential(config, root) is not None


def save_rcc_credential(config, record: dict, *, root=ROOT) -> Path:
    tok = str(record.get('access_token') or '').strip()
    if not tok or tok.startswith('rc-'):
        raise Attention('无效的 Radeon Cloud RCC 令牌（仅接受官方 rcc_ 设备授权令牌，不接受模型转发 rc- Key）。')
    path = rcc_token_path(config, root)
    atomic_json(path, {
        'base_url': str(record.get('base_url') or RCC_SITES[DEFAULT_RCC_SITE]).rstrip('/'),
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
    parsed = urlsplit(raw)
    base = urlsplit(base_url)
    if parsed.scheme != 'https' or not parsed.hostname:
        raise Attention('Radeon Cloud 返回的授权链接格式异常。')
    if parsed.hostname.lower() != (base.hostname or '').lower():
        raise Attention('Radeon Cloud 授权链接域名与当前站点不匹配，已拒绝跳转。')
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
    url = str(pending.get('base_url') or RCC_SITES[DEFAULT_RCC_SITE]).rstrip('/')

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


def rcc_probe_account_and_instance(config, *, root=ROOT, session_factory=session) -> dict:
    """Query /api/cli/account and /api/cli/instances/current using the saved RCC token."""
    cred = load_rcc_credential(config, root=root)
    if not cred:
        return {'authenticated': False, 'via': 'rcc', 'reason': 'no_token'}
    base = cred['base_url'].rstrip('/')
    hdr = _rcc_headers(cred['access_token'])
    client = session_factory()
    try:
        r_acc = client.get(f'{base}/api/cli/account', headers=hdr, timeout=15)
        if r_acc.status_code in {401, 403}:
            return {'authenticated': False, 'via': 'rcc', 'reason': 'token_expired'}
        if not r_acc.ok:
            return {'authenticated': False, 'via': 'rcc', 'reason': f'http_{r_acc.status_code}'}
        acc = r_acc.json() if r_acc.content else {}
        credits = acc.get('credits')
        if credits is None and isinstance(acc.get('account'), dict):
            credits = acc['account'].get('credits')
        unlimited = bool(acc.get('unlimited_credits') or (isinstance(acc.get('account'), dict) and acc['account'].get('unlimited_credits')))

        inst = {}
        r_inst = client.get(f'{base}/api/cli/instances/current', headers=hdr, timeout=15)
        if r_inst.ok and r_inst.content:
            inst = r_inst.json()
        elif r_inst.status_code == 404:
            inst = {'status': 'not_found'}

        caps = {}
        try:
            r_cap = client.get(f'{base}/api/cli/capabilities', headers=hdr, timeout=10)
            if r_cap.ok and r_cap.content:
                caps = r_cap.json()
        except requests.RequestException:
            pass

        return {
            'authenticated': True,
            'via': 'rcc',
            'source': cred.get('source') or 'aetherhub_rcc',
            'site': cred.get('site') or DEFAULT_RCC_SITE,
            'base_url': base,
            'user': acc.get('user') if isinstance(acc.get('user'), dict) else acc,
            'credits': float(credits) if isinstance(credits, (int, float)) else None,
            'unlimited_credits': unlimited,
            'instance': inst if isinstance(inst, dict) else {},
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
    base = cred['base_url'].rstrip('/')
    hdr = _rcc_headers(cred['access_token'])
    client = session_factory()
    try:
        # Resolve default approved pod_type & resource_template from catalog
        pod_type = 'one-click'
        resource_template = 'resource-16c55g1u'
        environment = None
        try:
            r_cat = client.get(f'{base}/api/cli/catalog', headers=hdr, timeout=15)
            if r_cat.ok:
                cat = r_cat.json()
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

        body = {
            'pod_type': pod_type,
            'resource_template': resource_template,
            'instance_type': 'jupyter',
            'ssh_enabled': bool(ssh_enabled),
        }
        if environment:
            body['environment'] = environment

        r = client.post(
            f'{base}/api/cli/instances',
            json=body,
            headers={**hdr, 'Idempotency-Key': str(uuid.uuid4())},
            timeout=30,
        )
        payload = {}
        try:
            payload = r.json() if r.content else {}
        except ValueError:
            payload = {'detail': r.text[:240]}
        detail = payload.get('detail') if isinstance(payload, dict) else {}
        code = str((detail.get('code') if isinstance(detail, dict) else '') or payload.get('code') or '').lower()
        msg = str((detail.get('message') if isinstance(detail, dict) else detail) or payload.get('message') or '')
        if r.status_code in {200, 201, 202}:
            return {
                'status': 'queued' if r.status_code == 202 else 'ready',
                'via': 'rcc',
                'instance': payload,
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
    base = cred['base_url'].rstrip('/')
    hdr = _rcc_headers(cred['access_token'])
    client = session_factory()
    try:
        r = client.post(f'{base}/api/cli/instances/current/open', json={}, headers=hdr, timeout=25, allow_redirects=False)
        if r.status_code == 405:
            r = client.get(f'{base}/api/cli/instances/current/open', headers=hdr, timeout=25, allow_redirects=False)
        if r.status_code in {301, 302, 303, 307, 308} and r.headers.get('Location'):
            return {'url': str(r.headers['Location']).strip(), 'via': 'rcc'}
        if r.status_code in {401, 403}:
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
    base = cred['base_url'].rstrip('/')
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
    cred = load_rcc_credential(config, root=root)
    if cred and cred.get('source') == 'aetherhub_rcc':
        client = session_factory()
        try:
            client.post(f"{cred['base_url'].rstrip('/')}/api/cli/auth/logout", json={}, headers=_rcc_headers(cred['access_token']), timeout=10)
        except Exception:
            pass
        finally:
            client.close()
    path.unlink(missing_ok=True)
    rcc_pending_path(config, root).unlink(missing_ok=True)
    return {'logged_out': True}
