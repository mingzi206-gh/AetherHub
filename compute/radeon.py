"""Radeon Cloud platform integration: auth, Notebook session refresh, and language recovery."""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import parse_qs, quote, urlsplit

import requests

from gateway import Attention, Notebook, atomic_json, browser_cookies, session

ROOT = Path(__file__).resolve().parent.parent
RADEON_ORIGIN = 'https://developer.amd.com.cn'
RADEON_DOMAINS = {'developer.amd.com.cn', 'amd.com.cn'}
RADEON_STATUS_URL = 'https://developer.amd.com.cn/radeon/api/notebook/status'
RADEON_HOME_URL = 'https://developer.amd.com.cn/radeon/'
RADEON_POOLS_STATUS_URL = 'https://developer.amd.com.cn/radeon/api/pools/status'
RADEON_ME_CREDITS_URL = 'https://developer.amd.com.cn/radeon/api/me?fields=credits,unlimited_credits'
RADEON_RESOURCE_LABELS_URL = 'https://developer.amd.com.cn/radeon/api/me/resource-labels'
RADEON_NOTEBOOK_REQUEST_URL = 'https://developer.amd.com.cn/radeon/api/notebook/request'
RADEON_NOTEBOOK_CURRENT_URL = 'https://developer.amd.com.cn/radeon/api/notebook/current'
RADEON_SSO_LOGIN_URL = 'https://developer.amd.com.cn/login?returnUrl=' + quote(RADEON_HOME_URL, safe='')
RADEON_RETRYABLE_LAUNCH_CODES = frozenset({
    'capacity_insufficient',
    'resource_capacity_insufficient',
    'launch_queue_full',
    'pool_wait_full',
    'pool_wait_expired',
    'pool_full',
})
RADEON_MANUAL_VERIFICATION_CODES = frozenset({
    'captcha_required',
    'captcha_failed',
    'email_verification_required',
    'launch_verification_required',
    'email_bind_required',
})


def _cookie_expired(cookie, now=None):
    exp = cookie.get('expires')
    if isinstance(exp, (int, float)) and exp > 0:
        return exp <= (time.time() if now is None else now) + 30
    return False


def _apply_cookies(client, cookies, *, drop_expired=True):
    now = time.time()
    for cookie in cookies or ():
        if drop_expired and _cookie_expired(cookie, now):
            continue
        kwargs = {'domain': cookie.get('domain', ''), 'path': cookie.get('path', '/')}
        if cookie.get('secure') is not None:
            kwargs['secure'] = bool(cookie['secure'])
        exp = cookie.get('expires')
        if isinstance(exp, (int, float)) and exp > 0:
            kwargs['expires'] = exp
        client.cookies.set(cookie['name'], cookie['value'], **kwargs)


def _extract_portal_cookies(client):
    items = []
    for c in getattr(client, 'cookies', ()):
        domain = getattr(c, 'domain', None)
        if isinstance(domain, str) and domain.lstrip('.') in RADEON_DOMAINS:
            items.append({
                'name': c.name,
                'value': c.value,
                'domain': domain,
                'path': getattr(c, 'path', None) or '/',
                'secure': bool(getattr(c, 'secure', False)),
                'expires': getattr(c, 'expires', None),
            })
    return items


def _merge_cookies(existing, incoming):
    merged = {}
    for src in (existing or ()):
        key = (src.get('name'), (src.get('domain') or '').lstrip('.'), src.get('path') or '/')
        merged[key] = dict(src)
    changed = False
    for item in (incoming or ()):
        key = (item.get('name'), (item.get('domain') or '').lstrip('.'), item.get('path') or '/')
        prev = merged.get(key)
        if not prev or prev.get('value') != item.get('value') or prev.get('expires') != item.get('expires'):
            changed = True
        merged[key] = dict(item)
    return list(merged.values()), changed


@contextmanager
def _radeon_refresh_lock(config, root=ROOT):
    base = Path((config or {}).get('workbench_root') or root)
    lock_path = base / 'private/radeon-refresh.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open('a+b')
    locked = False
    try:
        if os.name == 'nt':
            import msvcrt
            deadline = time.monotonic() + 12
            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.15)
        else:
            import fcntl
            deadline = time.monotonic() + 12
            while True:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    locked = True
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.15)
        yield locked
    finally:
        if locked:
            if os.name == 'nt':
                import msvcrt
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                except OSError:
                    pass
            else:
                import fcntl
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
        handle.close()


def _terminate_process_tree(proc):
    """Terminate a spawned browser process and its entire child tree on Windows/POSIX."""
    if proc is None:
        return
    pid = getattr(proc, 'pid', None)
    if os.name == 'nt' and isinstance(pid, int) and pid > 1:
        try:
            subprocess.run(
                ['taskkill', '/PID', str(pid), '/T', '/F'],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                timeout=5,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            )
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
            return
        except Exception:
            pass
    try:
        proc.terminate()
        proc.wait(timeout=3)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _find_chromium_browser():
    import shutil
    if os.name == 'nt':
        for env in ('PROGRAMFILES(X86)', 'PROGRAMFILES', 'LOCALAPPDATA'):
            for exe in ('Microsoft/Edge/Application/msedge.exe', 'Google/Chrome/Application/chrome.exe'):
                browser = Path(os.environ.get(env, '')) / exe
                if browser.is_file():
                    return browser
    else:
        for name in ('chromium', 'chromium-browser', 'google-chrome', 'google-chrome-stable', 'microsoft-edge'):
            found = shutil.which(name)
            if found:
                return Path(found)
        for mac_path in (
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
            '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
            '/Applications/Chromium.app/Contents/MacOS/Chromium',
        ):
            if Path(mac_path).is_file():
                return Path(mac_path)
    return None


def parse_cookie_input(cookie_input, default_domain, allowed_domains=None):
    """Parse either a Cookie header string ('a=1; b=2') or a JSON list of cookie dicts."""
    if isinstance(cookie_input, list):
        items = cookie_input
    else:
        raw = str(cookie_input or '').strip()
        if not raw:
            return []
        if raw.lower().startswith('cookie:'):
            raw = raw.split(':', 1)[1].strip()
        items = None
        if raw.startswith('['):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    items = parsed
            except ValueError:
                items = None
        if items is None:
            items = []
            for seg in raw.split(';'):
                part = seg.strip()
                if not part or '=' not in part:
                    continue
                name, val = part.split('=', 1)
                name = name.strip()
                val = val.strip()
                if not name:
                    continue
                dom = default_domain
                if name.startswith('sso_') and default_domain == 'developer.amd.com.cn':
                    dom = '.amd.com.cn'
                items.append({
                    'name': name,
                    'value': val,
                    'domain': dom,
                    'path': '/',
                    'secure': True,
                })
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get('name') or '').strip()
        value = str(item.get('value') or '').strip()
        domain = str(item.get('domain') or default_domain).strip()
        if not name or not value:
            continue
        if allowed_domains and domain.lstrip('.').lower() not in allowed_domains:
            continue
        out.append({
            'name': name,
            'value': value,
            'domain': domain,
            'path': str(item.get('path') or '/'),
            'secure': bool(item.get('secure', True)),
            'expires': item.get('expires'),
        })
    return out


def import_radeon_cookie_header(config, cookie_input, *, root=ROOT, secret_store_fn=None, session_fn=None):
    """Headless Linux/Muse login import for Radeon Cloud via Cookie header or JSON array."""
    if secret_store_fn is None:
        from compute.modelscope import secret_store as secret_store_fn
    session_factory = session_fn or session
    cookies = parse_cookie_input(cookie_input, 'developer.amd.com.cn', RADEON_DOMAINS)
    if not cookies:
        raise Attention('未解析到有效的 Radeon Cloud Cookie，请粘贴浏览器中的 Cookie 请求头或 Cookie JSON。')
    client = session_factory()
    try:
        client.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': RADEON_HOME_URL})
        _apply_cookies(client, cookies, drop_expired=False)
        response = client.get(RADEON_STATUS_URL, timeout=20, allow_redirects=False)
        if response.status_code != 200 or not isinstance(response.json(), dict) or 'status' not in response.json():
            raise Attention('Radeon Cookie 校验未通过（可能已过期或缺少 __Host-oneclick-china-production），请重新复制。')
    except Attention:
        raise
    except Exception as exc:
        raise Attention(f'无法校验 Radeon Cookie：{type(exc).__name__}') from None
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass
    secret_store_fn(config, 'radeon', root=root).save(cookies)
    return {
        'saved': True,
        'authenticated': True,
        'via': 'cookie_import',
        'provider': 'radeon',
        'storage': 'Windows DPAPI' if os.name == 'nt' else 'POSIX 0600',
        'message': '已验证并安全保存 Radeon Cloud 登录会话。',
    }


def _cookies_from_active_profile(profile, session_factory=session, browser_cookies_fn=browser_cookies):
    marker = Path(profile) / 'DevToolsActivePort'
    if not marker.is_file():
        return None
    try:
        port, path = marker.read_text(encoding='utf8').splitlines()[:2]
        if not (port.isdigit() and re.fullmatch(r'/devtools/browser/[\w-]+', path)):
            return None
        with session_factory() as client:
            version = client.get(f'http://127.0.0.1:{port}/json/version', timeout=2).json()
        if not version.get('webSocketDebuggerUrl', '').endswith(path):
            return None
        return browser_cookies_fn('ws://127.0.0.1:' + port + path, [RADEON_HOME_URL], RADEON_DOMAINS)
    except Exception:
        return None


def _headless_refresh_from_profile(profile, session_factory=session, browser_cookies_fn=browser_cookies):
    profile = Path(profile)
    if not profile.is_dir():
        return None
    browser = _find_chromium_browser()
    if browser is None:
        return None
    marker = profile / 'DevToolsActivePort'
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    proc = subprocess.Popen(
        [
            str(browser),
            '--headless=new',
            '--disable-gpu',
            '--user-data-dir=' + str(profile),
            '--remote-debugging-port=0',
            '--no-first-run',
            RADEON_HOME_URL,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    try:
        deadline = time.monotonic() + 5.5
        ws_url = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return None
            if marker.is_file():
                try:
                    lines = marker.read_text(encoding='utf8').splitlines()
                    if len(lines) >= 2 and lines[0].isdigit() and re.fullmatch(r'/devtools/browser/[\w-]+', lines[1]):
                        ws_url = f'ws://127.0.0.1:{lines[0]}{lines[1]}'
                        break
                except OSError:
                    pass
            time.sleep(0.25)
        if not ws_url:
            return None
        # Give the page a short window to finish JS SSO refresh before reading cookies.
        time.sleep(2.0)
        return browser_cookies_fn(ws_url, [RADEON_HOME_URL], RADEON_DOMAINS)
    except Exception:
        return None
    finally:
        _terminate_process_tree(proc)


def _has_rcc_cred_safe(config) -> bool:
    try:
        from compute import radeon_rcc
        return bool(radeon_rcc.has_rcc_credential(config))
    except Exception:
        return False


def _probe_status_once(cookies, session_factory=session):
    client = session_factory()
    try:
        client.headers.update({'Referer': RADEON_HOME_URL, 'User-Agent': 'Mozilla/5.0'})
        _apply_cookies(client, cookies, drop_expired=True)
        response = client.get(RADEON_STATUS_URL, timeout=(5, 12), allow_redirects=False)
        updated = _extract_portal_cookies(client) if getattr(response, 'cookies', None) else []
        if response.status_code != 200:
            return response.status_code, None, updated
        try:
            data = response.json()
        except ValueError:
            return response.status_code, None, updated
        if not isinstance(data, dict) or 'status' not in data:
            return response.status_code, None, updated
        return 200, data, updated
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass


def radeon_status_with_refresh(
    config,
    *,
    secret_store_fn=None,
    session_fn=None,
    browser_cookies_fn=None,
    allow_browser_fallback=True,
    root=ROOT,
):
    """Query Radeon status; on 401/403 or expired access token, auto-refresh and persist updated cookies."""
    if secret_store_fn is None:
        from compute.modelscope import secret_store as secret_store_fn
    session_factory = session_fn or session
    cookies_fn = browser_cookies_fn or browser_cookies
    store = secret_store_fn(config, 'radeon')
    if not store.path.is_file():
        return 'unconfigured', None, None
    try:
        cookies = store.load()
    except Exception:
        return 'expired', None, None
    if not cookies:
        return 'expired', None, None

    try:
        code, data, updated = _probe_status_once(cookies, session_factory)
    except requests.RequestException:
        return 'unknown', None, cookies
    if code == 200 and data is not None:
        if updated:
            merged, changed = _merge_cookies(cookies, updated)
            if changed:
                try:
                    store.save(merged)
                except Exception:
                    pass
                cookies = merged
        return 'ready', data, cookies

    if code not in {401, 403}:
        return 'unknown', None, cookies

    # Serialized refresh across processes to avoid racing single-use SSO refresh tokens.
    with _radeon_refresh_lock(config, root=root):
        try:
            reloaded = store.load()
        except Exception:
            reloaded = cookies
        if reloaded != cookies:
            code, data, updated = _probe_status_once(reloaded, session_factory)
            if code == 200 and data is not None:
                return 'ready', data, reloaded
            cookies = reloaded

        # Tier 1: Pure HTTP SSO handoff using long-lived refresh/session cookies.
        client = None
        try:
            client = session_factory()
            client.headers.update({'Referer': RADEON_HOME_URL, 'User-Agent': 'Mozilla/5.0'})
            _apply_cookies(client, cookies, drop_expired=True)
            client.get(RADEON_SSO_LOGIN_URL, timeout=(5, 12), allow_redirects=True)
            client.get(RADEON_HOME_URL, timeout=(5, 12), allow_redirects=True)
            resp = client.get(RADEON_STATUS_URL, timeout=(5, 12), allow_redirects=False)
            if resp.status_code == 200:
                body = resp.json()
                if isinstance(body, dict) and 'status' in body:
                    fresh = _extract_portal_cookies(client)
                    merged, _ = _merge_cookies(cookies, fresh)
                    store.save(merged)
                    return 'ready', body, merged
        except Exception:
            pass
        finally:
            if client is not None and hasattr(client, 'close'):
                try:
                    client.close()
                except Exception:
                    pass

        if not allow_browser_fallback:
            return 'expired', None, cookies

        # Tier 2: Silent sync from open built-in WebView2 window, dedicated Radeon browser, or logged-in Chrome.
        base = Path((config or {}).get('workbench_root') or root)
        profile = base / 'private/radeon-browser'
        candidates = []
        try:
            from compute import builtin_browser
            if builtin_browser.has_open_window('radeon'):
                wv_cookies = builtin_browser.extract_window_cookies('radeon', RADEON_DOMAINS)
                if wv_cookies:
                    candidates.append(wv_cookies)
        except Exception:
            pass
        active_cookies = _cookies_from_active_profile(profile, session_factory, cookies_fn)
        if active_cookies:
            candidates.append(active_cookies)
        elif config.get('browser_discovery'):
            try:
                chrome_cookies = cookies_fn(config['browser_discovery'], [RADEON_HOME_URL], RADEON_DOMAINS)
                if chrome_cookies:
                    candidates.append(chrome_cookies)
            except Exception:
                pass

        for cand in candidates:
            c_code, c_data, c_upd = _probe_status_once(cand, session_factory)
            if c_code == 200 and c_data is not None:
                merged, _ = _merge_cookies(cand, c_upd)
                store.save(merged)
                return 'ready', c_data, merged

        # Tier 3: Headless Chromium refresh reusing private/radeon-browser profile (only if no visible window holds it).
        if not active_cookies and profile.is_dir():
            hl_cookies = _headless_refresh_from_profile(profile, session_factory, cookies_fn)
            if hl_cookies:
                h_code, h_data, h_upd = _probe_status_once(hl_cookies, session_factory)
                if h_code == 200 and h_data is not None:
                    merged, _ = _merge_cookies(hl_cookies, h_upd)
                    store.save(merged)
                    return 'ready', h_data, merged

    return 'expired', None, cookies


def import_radeon_login(config, *, secret_store_fn=None, browser_cookies_fn=None, session_fn=None):
    if secret_store_fn is None:
        from compute.modelscope import secret_store as secret_store_fn
    cookies_fn = browser_cookies_fn or browser_cookies
    session_factory = session_fn or session
    cookies = cookies_fn(
        config['browser_discovery'],
        ['https://developer.amd.com.cn/radeon/'],
        {'developer.amd.com.cn', 'amd.com.cn'},
    )
    client = session_factory()
    client.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': 'https://developer.amd.com.cn/radeon/'})
    for cookie in cookies:
        client.cookies.set(cookie['name'], cookie['value'], domain=cookie['domain'], path=cookie.get('path', '/'))
    response = client.get('https://developer.amd.com.cn/radeon/api/notebook/status', timeout=20)
    if response.status_code != 200 or 'status' not in response.json():
        raise Attention('Radeon 登录尚未完成，请在平台登录后再次更新。')
    secret_store_fn(config, 'radeon').save(cookies)
    return {'saved': True, 'authenticated': True, 'provider': 'radeon', 'storage': 'Windows DPAPI', 'message': '已导入并加密保存 Radeon 登录。'}


def interactive_radeon_login(root, config, *, on_authenticated=None):
    """Import Radeon login via built-in WebView2 window (desktop) or fallback external Chrome/Edge."""
    import os
    import subprocess
    from compute import builtin_browser

    def _verify_and_save(cookies):
        if not cookies:
            return False
        client = session()
        client.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': 'https://developer.amd.com.cn/radeon/'})
        for cookie in cookies:
            client.cookies.set(cookie['name'], cookie['value'], domain=cookie['domain'], path=cookie.get('path', '/'))
        response = client.get('https://developer.amd.com.cn/radeon/api/notebook/status', timeout=20, allow_redirects=False)
        if response.status_code != 200:
            return False
        try:
            data = response.json()
        except ValueError:
            return False
        if not isinstance(data, dict) or 'status' not in data:
            return False
        from compute.modelscope import secret_store
        secret_store(config, 'radeon', root=root).save(cookies)
        return True

    # 0) Prefer built-in WebView2 subwindow when running inside AetherHub Desktop.
    if builtin_browser.is_available():
        if builtin_browser.has_open_window('radeon'):
            cookies = builtin_browser.extract_window_cookies('radeon', RADEON_DOMAINS)
            if _verify_and_save(cookies):
                builtin_browser.close_window('radeon')
                if callable(on_authenticated):
                    try:
                        on_authenticated()
                    except Exception:
                        pass
                return {
                    'authenticated': True,
                    'via': 'builtin_webview',
                    'message': '已通过内置窗口验证并加密保存 Radeon 登录，正在刷新节点状态。',
                }
            builtin_browser.open_platform_window(
                'radeon',
                RADEON_HOME_URL,
                config=config,
                use_saved_cookies=False,
            )
            raise Attention('请在已打开的内置 Radeon 窗口完成登录（登录成功后会自动同步，也可完成后再点一次确认）。')
        if builtin_browser.open_platform_window(
            'radeon',
            RADEON_HOME_URL,
            config=config,
            use_saved_cookies=False,
        ):
            builtin_browser.start_login_watcher(
                'radeon',
                RADEON_DOMAINS,
                _verify_and_save,
                on_success=on_authenticated,
            )
            return {
                'authenticated': False,
                'via': 'builtin_webview',
                'message': '已在应用内置窗口打开 Radeon Cloud 登录页；完成登录后会自动同步并关闭窗口。',
            }

    # 1) Check dedicated login window if user already opened one.
    profile = Path(root) / 'private/radeon-browser'
    marker = profile / 'DevToolsActivePort'
    if marker.is_file():
        try:
            port, path = marker.read_text().splitlines()[:2]
            if port.isdigit() and re.fullmatch(r'/devtools/browser/[\w-]+', path):
                with session() as client:
                    version = client.get(f'http://127.0.0.1:{port}/json/version', timeout=2).json()
                if version.get('webSocketDebuggerUrl', '').endswith(path):
                    cookies = browser_cookies(
                        'ws://127.0.0.1:' + port + path,
                        ['https://developer.amd.com.cn/radeon/'],
                        {'developer.amd.com.cn', 'amd.com.cn'},
                    )
                    if _verify_and_save(cookies):
                        return {'authenticated': True, 'message': '已验证并加密保存 Radeon 登录，正在刷新节点状态。'}
                    raise Attention('请在已打开的 Radeon 窗口完成登录后，再点一次「导入登录」。')
        except Attention:
            raise
        except (OSError, ValueError, requests.RequestException):
            pass

    # 2) One-click import from user's logged-in Chrome if browser_discovery is configured.
    if config.get('browser_discovery'):
        try:
            return import_radeon_login(config)
        except (Attention, OSError, ValueError, requests.RequestException):
            pass

    # 3) Otherwise launch dedicated Radeon login window when a GUI display is available.
    browser = _find_chromium_browser()
    if browser is not None and (os.name == 'nt' or os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY') or sys.platform == 'darwin'):
        profile.mkdir(parents=True, exist_ok=True)
        subprocess.Popen([
            str(browser),
            '--user-data-dir=' + str(profile),
            '--remote-debugging-port=0',
            '--no-first-run',
            'https://developer.amd.com.cn/radeon/',
        ])
        return {
            'authenticated': False,
            'message': '已打开专用 Radeon 登录窗口。请在窗口内完成登录，然后回到这里再点一次「导入登录」。',
        }
    raise Attention('当前为无图形界面 Linux/容器环境，请使用「粘贴 Cookie 登录」或运行 `aetherhub login radeon --cookie-stdin` 导入 Radeon 会话。')


def radeon_notebook(
    config,
    emit,
    *,
    remote_name='radeon-qwen38',
    remote_dir=None,
    secret_store_fn=None,
    session_fn=None,
):
    if secret_store_fn is None:
        from compute.modelscope import secret_store as secret_store_fn
    session_factory = session_fn or session
    target_remote_dir = remote_dir or f'/workspace/{remote_name}'
    auth_path = Path(config.get('radeon_auth') or (Path(config.get('workbench_root', ROOT)) / 'private/radeon/connection.json'))

    cookies = None
    live_instance_id = None
    try:
        cookies = secret_store_fn(config, 'radeon').load()
    except Exception:
        cookies = None

    if auth_path.exists():
        try:
            meta = json.loads(auth_path.read_text(encoding='utf8'))
        except (OSError, ValueError):
            meta = None
        if isinstance(meta, dict) and meta.get('origin') and meta.get('base') and meta.get('cookies'):
            # Verify cached Notebook URL still belongs to the currently running Radeon instance.
            instance_matches = True
            if cookies is not None:
                try:
                    probe_client = session_factory()
                    probe_client.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': RADEON_HOME_URL})
                    _apply_cookies(probe_client, cookies, drop_expired=True)
                    st_resp = probe_client.get(RADEON_STATUS_URL, timeout=8)
                    if st_resp.status_code == 200:
                        st_data = st_resp.json()
                        live_instance_id = st_data.get('instance_id')
                        if live_instance_id and live_instance_id not in meta.get('base', ''):
                            instance_matches = False
                            emit('检测到 Radeon 云端实例已切换，正在刷新 Notebook 授权。')
                except (requests.RequestException, ValueError):
                    pass
            if instance_matches:
                gateway = Notebook(
                    meta['origin'] + meta['base'],
                    meta['cookies'],
                    remote_name,
                    target_remote_dir,
                    meta.get('user_agent', 'Mozilla/5.0'),
                    {'Origin': meta['origin']},
                )
                try:
                    gateway.request('GET', 'api/terminals', timeout=10)
                    emit('复用有效的 Radeon Notebook 授权。')
                    return gateway
                except (Attention, requests.RequestException):
                    pass

    used_rcc = False
    use_cookie_path = bool(cookies)
    state = None
    client = None
    response = None

    if use_cookie_path:
        login_state, state, refreshed_cookies = radeon_status_with_refresh(
            config,
            secret_store_fn=secret_store_fn,
            session_fn=session_factory,
            allow_browser_fallback=not _has_rcc_cred_safe(config),
        )
        if login_state == 'ready' and isinstance(state, dict):
            cookies = refreshed_cookies or cookies
            client = session_factory()
            client.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': RADEON_HOME_URL})
            _apply_cookies(client, cookies, drop_expired=True)
            if not state.get('ready'):
                raise Attention('Radeon 实例尚未就绪，请在平台启动 Notebook 并完成验证，然后重新恢复。')
            response = client.get('https://developer.amd.com.cn/radeon/api/notebook/open', timeout=35)
        else:
            use_cookie_path = False

    if not use_cookie_path:
        from compute import radeon_rcc
        if radeon_rcc.has_rcc_credential(config):
            used_rcc = True
            probe = radeon_rcc.rcc_probe_account_and_instance(config, session_factory=session_factory)
            if not probe.get('authenticated'):
                reason = str(probe.get('reason') or '')
                if reason.startswith('network_error:'):
                    raise Attention('连接 Radeon Cloud 官方 RCC 接口网络异常，请稍后重试。')
                raise Attention('Radeon Cloud 官方 RCC 令牌已失效，请重新授权。')
            inst = probe.get('instance') or {}
            inst_status = str(inst.get('status') or '').strip().lower()
            inst_id = str(inst.get('instance_id') or inst.get('id') or '').strip()
            if not (inst.get('ready') or inst_status in {'running', 'ready'}) or not inst_id:
                raise Attention('Radeon 实例尚未就绪，请等待开机后重试。')
            opened = radeon_rcc.rcc_open_current_instance(config, session_factory=session_factory)
            open_url = opened['url']
            state = {'ready': True, 'instance_id': opened.get('instance_id') or inst_id}
            client = session_factory()
            client.headers.update({'User-Agent': 'Mozilla/5.0', 'Referer': RADEON_HOME_URL})
            response = client.get(open_url, timeout=35)
        elif cookies:
            raise Attention('Radeon 登录已失效，请更新登录。')
        else:
            raise Attention('请先在连接设置中更新 Radeon 登录；日常恢复将复用加密保存的会话。')
    if urlsplit(response.url).hostname != 'jupyter.anruicloud.com':
        raise Attention('未进入预期的 Radeon Notebook，请在平台确认实例。')
    # The platform hands a one-use ticket to its own auth page in the URL fragment.
    # Match that page's ordinary form submission; no ticket is written to job logs.
    target = urlsplit(response.url)
    if target.path == '/_auth/start':
        fields = parse_qs(target.fragment)
        if len(fields) != 1 or not set(fields) <= {'ticket', 'request'} or any(len(v) != 1 for v in fields.values()):
            raise Attention('Notebook 登录交接格式已变化，请在平台打开一次 Notebook。')
        response = client.post(
            'https://jupyter.anruicloud.com/_auth/start',
            data={k: v[0] for k, v in fields.items()},
            headers={'Origin': 'https://jupyter.anruicloud.com', 'Referer': 'https://jupyter.anruicloud.com/_auth/start'},
            timeout=35,
        )
        redirect = re.search(r'window\.location\.replace\(("(?:[^"\\]|\\.)*")\)', response.text)
        if redirect:
            destination = json.loads(redirect.group(1))
            parsed = urlsplit(destination)
            if parsed.scheme != 'https' or parsed.hostname != 'jupyter.anruicloud.com' or state['instance_id'] not in parsed.path:
                raise Attention('Notebook 登录交接目标与当前实例不符。')
            response = client.get(destination, timeout=35)
    match = re.search(r'<script[^>]+id="jupyter-config-data"[^>]*>(.*?)</script>', response.text, re.S)
    if not match:
        raise Attention('Notebook 页面未准备好，请在平台打开一次 Notebook 后重试。')
    base = json.loads(match.group(1))['baseUrl']
    instance = state.get('instance_id')
    if not instance or instance not in base:
        raise Attention('Notebook 与平台当前实例不一致，已停止连接。')
    selected = [
        {
            'name': c.name,
            'value': c.value,
            'domain': c.domain,
            'path': c.path,
            'secure': c.secure,
            'expires': c.expires,
        }
        for c in client.cookies
        if c.domain.lstrip('.') == 'jupyter.anruicloud.com'
    ]
    meta = {
        'url': response.url,
        'origin': 'https://jupyter.anruicloud.com',
        'base': base,
        'instance_id': instance,
        'user_agent': client.headers['User-Agent'],
        'cookies': selected,
    }
    gateway = Notebook(
        meta['origin'] + base,
        selected,
        remote_name,
        target_remote_dir,
        meta['user_agent'],
        {'Origin': meta['origin']},
    )
    gateway.request('GET', 'api/terminals')
    atomic_json(auth_path, meta)
    if not used_rcc:
        portal = _extract_portal_cookies(client)
        merged_portal, _ = _merge_cookies(cookies, portal)
        if merged_portal:
            secret_store_fn(config, 'radeon').save(merged_portal)
    emit('Radeon Notebook 授权已刷新。')
    return gateway


def recover_radeon_language(
    config,
    emit,
    cancel,
    *,
    radeon_notebook_fn=None,
    ensure_cache_fn=None,
    command_fn=None,
    poll_fn=None,
):
    if ensure_cache_fn is None or command_fn is None or poll_fn is None:
        import providers
        ensure_cache_fn = ensure_cache_fn or providers.ensure_cache
        command_fn = command_fn or providers.command
        poll_fn = poll_fn or providers.poll
    notebook_fn = radeon_notebook_fn or radeon_notebook

    raw_root = config.get('language_root')
    if not raw_root:
        raise Attention(
            '该旧版模型依赖桌面外部目录 config.json -> language_root 及历史脚本，无头/PyPI 安装不含该资产。'
            '请改选内置 GGUF/Strata 预设（如 deepseek9-q4、qwen4-heresy-q4、muse-glimmer-15-q4），或直接通过 Hugging Face 导入 GGUF。'
        )
    root = Path(raw_root)
    missing_legacy = [
        name for name in ('manifest.json', 'download-worker.py', 'build-worker.py', 'start-server.py', 'terminal-relay.py', 'start-model.py')
        if not (root / name).is_file()
    ]
    if missing_legacy:
        raise Attention(
            f'Radeon 旧版外部目录 {root} 缺少必需脚本（{", ".join(missing_legacy)}）；'
            '请改用内置 GGUF/Strata 预设或直接从 Hugging Face 导入 GGUF 模型。'
        )
    gateway = notebook_fn(config, emit)
    gateway.ensure_dirs()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    inspection = gateway.run("""import pathlib,json,subprocess,requests
root=pathlib.Path('/workspace/radeon-qwen38');s=requests.Session();s.trust_env=False
p=subprocess.run(['/opt/rocm/bin/rocminfo'],capture_output=True,text=True,timeout=12)
result={'gpu_ok':'gfx1100' in p.stdout,'binary':(root/'runtime/llama-server').exists()}
try:result['healthy']=s.get('http://127.0.0.1:18081/health',timeout=3).status_code==200
except requests.RequestException:result['healthy']=False
""")
    if not inspection['gpu_ok']:
        raise Attention('当前实例不是已验证的 gfx1100 环境，已停止安装以免使用错误运行库。')
    if not inspection['healthy']:
        for name in ['manifest.json', 'download-worker.py', 'build-worker.py', 'start-server.py', 'terminal-relay.py']:
            gateway.put(name, (root / name).read_text(encoding='utf8'), missing_only=True)
        if not inspection['binary']:
            import runtime_versions
            archive = ensure_cache_fn(
                str(runtime_versions.cache_path('llama.cpp-8954f1948/llama.cpp-8954f1948.tar.gz', config)),
                'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/8954f1948',
                '7d644b7ad3f9138435d82ae1b2b3d7f39879999dbacc51b4cdd79b40b221231b',
                emit,
            )
            gateway.put('llama.cpp-8954f1948.tar.gz', archive.read_bytes(), binary=True, missing_only=True)
        if gateway.read('api-key') is None:
            connection = json.loads((root / 'private/connection.json').read_text(encoding='utf8'))
            gateway.put('api-key', connection['api_key'])
        gateway.run("""import pathlib,sys,subprocess,json
root=pathlib.Path('/workspace/radeon-qwen38');(root/'api-key').chmod(0o600)
legacy=pathlib.Path('/workspace/qwen-image-21/venv')
if not legacy.exists():legacy.parent.mkdir(exist_ok=True);legacy.symlink_to('/opt/venv',target_is_directory=True)
result={'workers':{}}
for name in ['download','build']:
 p=root/(name+'.pid');active=False
 if p.exists():
  proc=pathlib.Path('/proc')/p.read_text().strip()/'cmdline'
  active=proc.exists() and str(root/(name+'-worker.py')).encode() in proc.read_bytes()
 if not active:
  state=root/('run/progress.json' if name=='download' else 'build-status.json')
  state.write_text(json.dumps({'phase':'starting'} if name=='download' else {'stage':'starting'}))
  with (root/(name+'.log')).open('ab') as log:
   child=subprocess.Popen([sys.executable,'-u',str(root/(name+'-worker.py'))],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
  p.write_text(str(child.pid))
 result['workers'][name]='reused' if active else 'started'
""")
        poll_fn(gateway, {'权重': 'run/progress.json', 'AMD 编译': 'build-status.json'}, emit, cancel)
    command_fn([sys.executable, '-B', '-X', 'utf8', root / 'start-model.py'], emit, cancel, timeout=300)
    import managed_services
    import model_catalog
    managed_services.register(config, managed_services.language_record(config, model_catalog.DEFAULT))
    return {'model': manifest['model'], 'context': manifest['context_length'], 'connected': True}


LLAMACPP_COMMIT = '19bc41dbb41e858eebc269b49ccdec1f0d28880c'
LLAMACPP_SHORT = '19bc41dbb'
LLAMACPP_URL = f'https://codeload.github.com/ggml-org/llama.cpp/tar.gz/{LLAMACPP_COMMIT}'
LLAMACPP_SHA256 = 'c38d7f0b21c20fb1562ebd1ccf795c671f76b9a52241dc45cb78ed7aac4b116b'
LLAMACPP_CACHE_REL = f'llama.cpp-{LLAMACPP_SHORT}/llama.cpp-{LLAMACPP_SHORT}.tar.gz'


def _select_download_proxy(url):
    import urllib.request
    if requests.utils.should_bypass_proxies(url, no_proxy=None):
        return None
    proxy = requests.utils.select_proxy(url, urllib.request.getproxies_environment())
    if proxy:
        return proxy
    system_proxies = getattr(urllib.request, 'getproxies_registry', urllib.request.getproxies)
    return requests.utils.select_proxy(url, system_proxies())


def _radeon_remote_processes_for_engine(engine_id):
    eng = str(engine_id or 'llama.cpp').strip().lower()
    if eng == 'llama.cpp':
        return [['server.pid', 'runtime/llama-server'], ['worker.pid', 'radeon-amd-worker.py']]
    if eng == 'strata':
        return [['server.pid', 'runtime/terminal/serve/server.py'], ['worker.pid', 'radeon-amd-worker.py']]
    if eng == 'vllm':
        return [['server.pid', 'module:vllm.entrypoints.openai.api_server'], ['worker.pid', 'radeon-amd-worker.py']]
    return [['server.pid', 'radeon-amd-worker.py'], ['worker.pid', 'radeon-amd-worker.py']]


def prepare_radeon_language(
    config,
    emit,
    cancel,
    *,
    radeon_notebook_fn=None,
    ensure_cache_fn=None,
    ensure_bridge_fn=None,
):
    """Deploy any curated or custom Hugging Face GGUF language model onto Radeon Cloud 48GB."""
    import time
    from compute import radeon_apps, radeon_env, radeon_tasks
    import deployment_progress
    from gateway import Stopped
    import language_options
    import model_catalog as catalog
    import providers
    import runtime_versions
    from engines import audio as audio_engine
    from engines import media as media_engine
    from engines import strata as strata_engine
    from engines import vllm as vllm_engine

    ensure_cache_fn = ensure_cache_fn or providers.ensure_cache
    ensure_bridge_fn = ensure_bridge_fn or radeon_apps.ensure_local_bridge
    selection, _, model = catalog.details(config['language_selection'], config=config)
    spec = catalog.deployment(selection, config=config)
    artifact = catalog.manifest(selection, config=config)
    engine_id = str(model.get('engine') or artifact.get('engine') or 'llama.cpp').strip().lower()
    llama_tag = runtime_versions.llama_tag(config)
    hub_tokens = runtime_versions.load_hub_tokens(config)

    remote_name = spec['relative']
    remote_root = '/workspace/' + remote_name
    nb_fn = radeon_notebook_fn or (
        lambda cfg, log_emit: radeon_notebook(cfg, log_emit, remote_name=remote_name, remote_dir=remote_root)
    )
    gateway = nb_fn(config, emit)
    gateway.remote = remote_root
    gateway.relative = remote_name
    gateway.ensure_dirs()

    emit('探测 Radeon 容器环境（GPU / cgroup 内存 / 磁盘空间）…')
    env = radeon_env.probe_remote_environment(gateway)
    if not env.get('is_gfx1100'):
        raise Attention(f"当前 Radeon 实例不是 gfx1100 环境（检测到 {env.get('gpu_arch')}），已停止部署。")
    weight_dir = radeon_env.choose_weight_storage_dir(env, remote_name)
    emit(f"Radeon 环境就绪：gfx1100，真实内存上限 {env.get('effective_ram_gib')} GiB，权重目录 {weight_dir}")

    request_payload = {
        **spec,
        'artifact': artifact,
        'alias': model['alias'],
        'context': selection['context'],
        'min_vram_gib': model['min_vram_gib'],
        'weight_dir': weight_dir,
        'llama_tag': llama_tag,
        'engine': engine_id,
        'task': model.get('task', artifact.get('task', 'chat')),
    }
    if engine_id == 'strata':
        request_payload['strata_release'] = strata_engine.resolve_strata_release(config)
        request_payload['strata_arch'] = strata_engine.detect_strata_arch(
            artifact.get('repository', ''), artifact.get('filename', ''),
        )
    elif engine_id == 'vllm' and artifact.get('quantization'):
        request_payload['quantization'] = artifact['quantization']
    gateway.put('deployment.json', json.dumps(request_payload, ensure_ascii=False, indent=2))
    if hub_tokens.get('hf_token') or hub_tokens.get('modelscope_token'):
        gateway.put('.hub-tokens.json', json.dumps(hub_tokens))
        gateway.run(
            f'import pathlib\np = pathlib.Path({repr(remote_root)}) / ".hub-tokens.json"\n'
            'if p.is_file(): p.chmod(0o600)\nresult = {"secured": True}',
            timeout=15,
        )
    gateway.put('model_artifacts.py', (ROOT / 'model_artifacts.py').read_text(encoding='utf8'))
    if engine_id == 'strata':
        strata_rel = request_payload['strata_release']
        worker_source = strata_engine.build_strata_worker_source(
            release=strata_rel, backend='rocm', arch=request_payload['strata_arch'],
        )
        # Preflight Strata runtime reachability inside container; if egress is blocked, relay from local host cache.
        bin_urls, _ = strata_engine.strata_artifact_urls(strata_rel, 'rocm')
        preflight_code = (
            f'ROOT_DIR = {repr(remote_root)}\n'
            f'RELEASE = {repr(strata_rel)}\n'
            f'URLS = {repr(bin_urls)}\n'
            + r"""
import pathlib, requests
root = pathlib.Path(ROOT_DIR)
cache_root = root.parent / 'ai-workbench-cache' / f'strata-rocm-{RELEASE}'
cached = (
    ((root / 'runtime/strata-q4-lite').is_file() and (root / 'runtime/terminal/serve/server.py').is_file())
    or ((cache_root / 'strata-q4-lite').is_file() and (cache_root / 'terminal/serve/server.py').is_file())
    or ((root / 'strata-rocm.tar.gz').is_file() and (root / 'strata-src.tar.gz').is_file())
)
reachable = cached
if not cached:
    s = requests.Session()
    s.trust_env = False
    for u in URLS:
        try:
            with s.get(u, headers={'Range': 'bytes=0-1023'}, stream=True, timeout=(5, 8), allow_redirects=True) as r:
                if r.status_code in (200, 206):
                    reachable = True
                    break
        except Exception:
            pass
result = {'probe_done': True, 'cached': cached, 'reachable': reachable}
"""
        )
        try:
            probe_res = gateway.run(preflight_code, timeout=45)
        except Exception:
            probe_res = {}
        if isinstance(probe_res, dict) and probe_res.get('probe_done') and not probe_res.get('reachable'):
            emit('检测到 Radeon 容器无法直连 Strata GitHub/镜像源，自动切换本机中转缓存并上传…')
            cache_dir = Path(config.get('workbench_root', ROOT)) / 'private/cache/strata'
            try:
                bin_local, src_local = strata_engine.stage_strata_tarballs_locally(
                    cache_dir, strata_rel, 'rocm', emit=emit,
                )
                emit(f'正在上传 strata-rocm.tar.gz（{bin_local.stat().st_size // (1024 * 1024)} MiB）至 Radeon 容器…')
                gateway.put('strata-rocm.tar.gz', bin_local.read_bytes(), binary=True)
                emit(f'正在上传 strata-src.tar.gz（{src_local.stat().st_size // 1024} KiB）至 Radeon 容器…')
                gateway.put('strata-src.tar.gz', src_local.read_bytes(), binary=True)
            except Exception as relay_err:
                raise Attention(f'Radeon 容器无法连通 Strata 下载源，且本机中转上传失败：{relay_err}') from None
    elif engine_id == 'vllm':
        worker_source = vllm_engine.build_vllm_worker_source()
    elif engine_id == 'audio':
        worker_source = audio_engine.build_audio_worker_source()
    elif engine_id == 'media':
        worker_source = media_engine.build_media_worker_source()
    else:
        import aetherhub_paths
        worker_source = aetherhub_paths.asset_path('radeon-amd-worker.py', code_root=ROOT).read_text(encoding='utf8')
    gateway.put('radeon-amd-worker.py', worker_source)
    gateway.put('terminal-relay.py', (ROOT / 'compute/radeon_relay.py').read_text(encoding='utf8'))

    launch_code = (
        f'ROOT_DIR = {repr(remote_root)}\n'
        + r"""
import json, pathlib, subprocess, sys
root = pathlib.Path(ROOT_DIR)
pidfile = root / 'worker.pid'
active = False
if pidfile.exists():
    cmd = pathlib.Path('/proc') / pidfile.read_text().strip() / 'cmdline'
    active = cmd.exists() and str(root / 'radeon-amd-worker.py').encode() in cmd.read_bytes()
if not active:
    (root / 'status.json').write_text(json.dumps({'stage': 'starting'}), encoding='utf8')
    with (root / 'worker.log').open('ab') as log:
        p = subprocess.Popen(
            [sys.executable, '-u', str(root / 'radeon-amd-worker.py')],
            stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True,
        )
    pidfile.write_text(str(p.pid), encoding='utf8')
result = {'submitted': True, 'reused_worker': active}
"""
    )
    gateway.run(launch_code, timeout=30)

    radeon_tasks.poll_detached_worker(
        gateway,
        remote_root=remote_root,
        status_file='status.json',
        pid_file='worker.pid',
        script_name='radeon-amd-worker.py',
        log_file='worker.log',
        emit=emit,
        cancel=cancel,
        prefix='Radeon 模型：',
        error_prefix='Radeon 云端部署未完成',
        timeout=3600,
        poll_interval=5,
        liveness_check_every=4,
        stall_timeout=900,
        max_consecutive_errors=12,
    )

    api_key = (gateway.read('api-key') or '').strip()
    if not api_key:
        raise Attention('Radeon 模型已启动，但未能读取远端 API Key。')

    bridge_spec = {
        'slug': remote_name,
        'local_port': spec['local_port'],
        'remote_port': spec['remote_port'],
        'remote_script': remote_root + '/terminal-relay.py',
        'bridge_base': f"http://127.0.0.1:{spec['local_port']}",
    }
    bridge_info = ensure_bridge_fn(config, bridge_spec, emit, cancel=cancel)
    conn_file = language_options.connection_path(config, selection)
    auth_path = Path(config.get('radeon_auth') or (Path(config.get('workbench_root', ROOT)) / 'private/radeon/connection.json'))
    instance_id = ''
    if auth_path.is_file():
        try:
            auth_meta = json.loads(auth_path.read_text(encoding='utf8'))
            if isinstance(auth_meta, dict):
                instance_id = str(auth_meta.get('instance_id') or '').strip()
        except (OSError, ValueError):
            instance_id = ''
    connection_data = {
        'base_url': f"http://127.0.0.1:{spec['local_port']}/v1",
        'api_key': api_key,
        'model': model['alias'],
        'engine': engine_id,
        'remote_port': spec['remote_port'],
        'local_port': spec['local_port'],
        'remote_root': remote_root,
        'remote_script': bridge_spec['remote_script'],
        'slug': remote_name,
        'remote_processes': _radeon_remote_processes_for_engine(engine_id),
        'local_process': {
            'pid_file': bridge_info['bridge_pid_file'],
            'script': str(ROOT / 'compute/radeon_webapp_bridge.py'),
            'required_args': [bridge_info['bridge_log']],
        },
    }
    if instance_id:
        connection_data['instance_id'] = instance_id
    atomic_json(conn_file, connection_data)
    emit(f"Radeon 模型隧道已建立：http://127.0.0.1:{spec['local_port']}/v1")
    return connection_data


def _parse_radeon_pool_status(payload, preferred_pool='one-click'):
    """Extract normalized 1-GPU pool capacity snapshot from /radeon/api/pools/status."""
    if not isinstance(payload, dict):
        return None
    pools = payload.get('pools')
    if not isinstance(pools, list) or not pools:
        return None
    chosen = next(
        (p for p in pools if isinstance(p, dict) and str(p.get('pool_id') or '') == preferred_pool),
        None,
    )
    if chosen is None:
        chosen = next((p for p in pools if isinstance(p, dict)), None)
    if not isinstance(chosen, dict):
        return None
    options = [o for o in (chosen.get('options') or []) if isinstance(o, dict)]
    opt = next((o for o in options if o.get('gpu_count') == 1), None) or (options[0] if options else None)
    if not isinstance(opt, dict):
        return None
    state = str(opt.get('state') or 'unknown').strip().lower()
    if state not in {'available', 'tight', 'full'}:
        state = 'unknown'
    fit_raw = opt.get('fit_count')
    fit_count = int(fit_raw) if isinstance(fit_raw, (int, float)) and not isinstance(fit_raw, bool) else None
    age_raw = payload.get('age_seconds')
    age_seconds = int(age_raw) if isinstance(age_raw, (int, float)) and not isinstance(age_raw, bool) else None
    return {
        'pool_id': str(chosen.get('pool_id') or preferred_pool),
        'display_name': str(chosen.get('display_name') or chosen.get('pool_id') or preferred_pool),
        'resource_template': str(opt.get('resource_template') or ''),
        'gpu_count': int(opt.get('gpu_count') or 1),
        'state': state,
        'fit_count': fit_count,
        'age_seconds': age_seconds,
        'stale': bool(payload.get('stale', False)),
    }


def probe_radeon_pool_and_credits(cookies, *, session_factory=session, preferred_pool='one-click'):
    """Read-only probe of Radeon GPU pool availability (/api/pools/status) and account credits (/api/me)."""
    result = {'pool_status': None, 'credits': None, 'unlimited_credits': False}
    if not cookies:
        return result
    client = session_factory()
    try:
        client.headers.update({'Referer': RADEON_HOME_URL, 'User-Agent': 'Mozilla/5.0'})
        _apply_cookies(client, cookies, drop_expired=True)
        try:
            p_resp = client.get(RADEON_POOLS_STATUS_URL, timeout=(4, 8), allow_redirects=False)
            if p_resp.status_code == 200:
                parsed = _parse_radeon_pool_status(p_resp.json(), preferred_pool=preferred_pool)
                if parsed is not None:
                    result['pool_status'] = parsed
        except Exception:
            pass
        try:
            c_resp = client.get(RADEON_ME_CREDITS_URL, timeout=(4, 8), allow_redirects=False)
            if c_resp.status_code == 200:
                cdata = c_resp.json()
                if isinstance(cdata, dict):
                    raw_credits = cdata.get('credits')
                    if isinstance(raw_credits, (int, float)) and not isinstance(raw_credits, bool):
                        result['credits'] = round(float(raw_credits), 2)
                    result['unlimited_credits'] = bool(cdata.get('unlimited_credits', False))
        except Exception:
            pass
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass
    return result


def _parse_radeon_page_launch_meta(html_text):
    """Parse window.__CAPTCHA__, window.__PAGE__, and window.__INSTANCE_LIFETIME__ from /radeon/ HTML."""
    meta = {
        'captcha_required': False,
        'email_state': 'allow',
        'default_image': '',
        'pool_id': 'one-click',
        'pool_choice_hours': [],
        'pool_default_hours': None,
        'pvc_option_enabled': False,
    }
    text = str(html_text or '')
    if not text:
        return meta

    m_cap = re.search(r'window\.__CAPTCHA__\s*=\s*\{([\s\S]*?)\};', text)
    if m_cap:
        block = m_cap.group(1)
        launch_enabled = bool(re.search(r'\blaunchEnabled\s*:\s*true\b', block))
        fresh_verify = bool(re.search(r'\bfreshLaunchVerification\s*:\s*true\b', block))
        m_email = re.search(r'\bemailState\s*:\s*["\']([^"\']+)["\']', block)
        email_state = (m_email.group(1).strip().lower() if m_email else 'allow')
        meta['email_state'] = email_state
        meta['captcha_required'] = bool(launch_enabled or fresh_verify or (email_state not in {'allow', ''}))

    m_pool = re.search(r'\bdefaultResourcePoolId\s*:\s*["\']([^"\']+)["\']', text)
    if m_pool:
        meta['pool_id'] = m_pool.group(1).strip() or 'one-click'

    meta['pvc_option_enabled'] = bool(re.search(r'\bpvcOptionEnabled\s*:\s*true\b', text))

    m_def_img = re.search(r'\bdefaultImage\s*:\s*["\']([^"\']+)["\']', text)
    if m_def_img and m_def_img.group(1).strip():
        meta['default_image'] = m_def_img.group(1).strip()

    if not meta['default_image']:
        m_cat = re.search(r'\bimageCatalog\s*:\s*(\[[\s\S]*?\])(?:\s*,|\s*\n)', text)
        if m_cat:
            try:
                catalog_rows = json.loads(m_cat.group(1))
                if isinstance(catalog_rows, list):
                    enabled_rows = [
                        r for r in catalog_rows
                        if isinstance(r, dict) and r.get('image') and r.get('enabled', True)
                    ]
                    preferred = next(
                        (r for r in enabled_rows if str(r.get('name') or '').strip().lower() == 'base'),
                        enabled_rows[0] if enabled_rows else None,
                    )
                    if preferred:
                        meta['default_image'] = str(preferred['image']).strip()
            except ValueError:
                pass

    m_life = re.search(r'window\.__INSTANCE_LIFETIME__\s*=\s*\{([\s\S]*?)\};', text)
    if m_life:
        lblock = m_life.group(1)
        m_choices = re.search(r'\bpoolChoiceHours\s*:\s*(\{[^\n]*\})', lblock)
        if m_choices:
            try:
                choices_map = json.loads(m_choices.group(1))
                vals = choices_map.get(meta['pool_id']) if isinstance(choices_map, dict) else None
                if isinstance(vals, list):
                    meta['pool_choice_hours'] = [float(v) for v in vals if isinstance(v, (int, float)) and v > 0]
            except ValueError:
                pass
        m_defs = re.search(r'\bpoolDefaultHours\s*:\s*(\{[^\n]*\})', lblock)
        if m_defs:
            try:
                defs_map = json.loads(m_defs.group(1))
                dval = defs_map.get(meta['pool_id']) if isinstance(defs_map, dict) else None
                if isinstance(dval, (int, float)) and dval > 0:
                    meta['pool_default_hours'] = float(dval)
            except ValueError:
                pass

    return meta


def fetch_radeon_launch_defaults(cookies, *, session_factory=session, preferred_hours=8.0):
    """Fetch official Radeon Cloud launch parameters (image, pool, 1-GPU template, captcha gate)."""
    defaults = {
        'captcha_required': False,
        'email_state': 'allow',
        'default_image': '',
        'pool_id': 'one-click',
        'resource_template': '',
        'max_runtime_hours': None,
        'use_pvc': False,
    }
    if not cookies:
        return defaults
    client = session_factory()
    try:
        client.headers.update({'Referer': RADEON_HOME_URL, 'User-Agent': 'Mozilla/5.0'})
        _apply_cookies(client, cookies, drop_expired=True)
        try:
            home_resp = client.get(RADEON_HOME_URL, timeout=(5, 12), allow_redirects=True)
            if home_resp.status_code == 200:
                parsed = _parse_radeon_page_launch_meta(home_resp.text)
                defaults.update({
                    'captcha_required': parsed['captcha_required'],
                    'email_state': parsed['email_state'],
                    'default_image': parsed['default_image'],
                    'pool_id': parsed['pool_id'],
                })
                choices = parsed.get('pool_choice_hours') or []
                if choices:
                    # Prefer a balanced 8h auto-reclaim ceiling (long enough for a workday, avoids 48-credit leaks).
                    if preferred_hours in choices:
                        defaults['max_runtime_hours'] = float(preferred_hours)
                    else:
                        under = [h for h in choices if h <= float(preferred_hours)]
                        defaults['max_runtime_hours'] = max(under) if under else min(choices)
                elif parsed.get('pool_default_hours'):
                    defaults['max_runtime_hours'] = float(parsed['pool_default_hours'])
        except Exception:
            pass

        try:
            lbl_resp = client.get(RADEON_RESOURCE_LABELS_URL, timeout=(4, 8), allow_redirects=False)
            if lbl_resp.status_code == 200:
                ldata = lbl_resp.json()
                labels = ldata.get('labels') if isinstance(ldata, dict) else None
                if isinstance(labels, list):
                    templates = [
                        row for row in labels
                        if isinstance(row, dict) and row.get('category') == 'resource-template' and row.get('id')
                    ]
                    gpu1 = next(
                        (
                            row for row in templates
                            if str(((row.get('resources') or {}).get('limits') or {}).get('amd.com/gpu', '')) == '1'
                        ),
                        templates[0] if templates else None,
                    )
                    if gpu1:
                        defaults['resource_template'] = str(gpu1['id']).strip()
        except Exception:
            pass
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass
    return defaults


def _extract_radeon_error_detail(resp):
    code = ''
    message = ''
    queue_size = None
    queue_limit = None
    try:
        payload = resp.json()
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        detail = payload.get('detail')
        if isinstance(detail, dict):
            code = str(detail.get('code') or payload.get('code') or '').strip().lower()
            message = str(detail.get('message') or detail.get('detail') or payload.get('message') or '').strip()
            queue_size = detail.get('queue_size')
            queue_limit = detail.get('queue_limit')
        else:
            code = str(payload.get('code') or payload.get('error_code') or '').strip().lower()
            message = str(detail or payload.get('message') or payload.get('error') or '').strip()
            queue_size = payload.get('queue_size')
            queue_limit = payload.get('queue_limit')
    if not message:
        message = (getattr(resp, 'text', '') or '').strip()[:200]
    return code, message, queue_size, queue_limit


def request_radeon_notebook_launch(cookies, *, config=None, session_factory=session, defaults=None):
    """Submit an official Radeon Cloud Notebook launch request when CAPTCHA is disabled.

    Never bypasses CAPTCHA or email verification: if the platform requires human verification,
    returns outcome='manual_required' so callers fall back to opening the built-in browser window.
    """
    if not cookies:
        return {'outcome': 'auth_expired', 'code': 'missing_cookies', 'message': '缺少 Radeon 登录会话。'}

    preferred_hours = float((config or {}).get('radeon_max_runtime_hours', 8.0))
    cfg_defaults = dict(defaults) if isinstance(defaults, dict) else fetch_radeon_launch_defaults(
        cookies, session_factory=session_factory, preferred_hours=preferred_hours,
    )
    if cfg_defaults.get('captcha_required'):
        return {
            'outcome': 'manual_required',
            'code': 'captcha_required',
            'message': 'AMD Radeon Cloud 当前开启了开机验证，将在内置窗口打开控制台供人工完成。',
            'defaults': cfg_defaults,
        }
    if not cfg_defaults.get('default_image'):
        return {
            'outcome': 'error',
            'code': 'missing_image_catalog',
            'message': '未能读取 Radeon 默认镜像信息。',
            'defaults': cfg_defaults,
        }

    body = {
        'image': cfg_defaults['default_image'],
        'instance_type': 'jupyter',
        'pod_type': cfg_defaults.get('pool_id') or 'one-click',
        'compute_kind': 'gpu',
        'use_pvc': bool(cfg_defaults.get('use_pvc', False)),
        'pvc_size': '25GB',
        'ssh_enabled': True,
    }
    if cfg_defaults.get('resource_template'):
        body['resource_template'] = cfg_defaults['resource_template']
    else:
        body['gpu_count'] = 1
    if cfg_defaults.get('max_runtime_hours') is not None:
        body['max_runtime_hours'] = cfg_defaults['max_runtime_hours']

    client = session_factory()
    try:
        client.headers.update({
            'Origin': RADEON_ORIGIN,
            'Referer': RADEON_HOME_URL,
            'User-Agent': 'Mozilla/5.0',
            'Content-Type': 'application/json',
        })
        _apply_cookies(client, cookies, drop_expired=True)
        resp = client.post(RADEON_NOTEBOOK_REQUEST_URL, json=body, timeout=(8, 25), allow_redirects=False)
    except requests.RequestException as exc:
        return {'outcome': 'error', 'code': 'network_error', 'message': str(exc)[:180], 'defaults': cfg_defaults}
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass

    status = int(getattr(resp, 'status_code', 0) or 0)
    if status in {200, 201, 202}:
        try:
            data = resp.json()
        except ValueError:
            data = {}
        data = data if isinstance(data, dict) else {}
        status_url = str(data.get('status_url') or '').strip()
        job_id = str(data.get('job_id') or data.get('launch_job_id') or '').strip()
        if not status_url and job_id:
            status_url = f'/radeon/api/launch-jobs/{quote(job_id, safe="")}'
        return {
            'outcome': 'started',
            'status_url': status_url,
            'job_id': job_id,
            'queue_position': data.get('queue_position'),
            'queue_size': data.get('queue_size'),
            'data': data,
            'defaults': cfg_defaults,
        }

    if status == 401:
        return {'outcome': 'auth_expired', 'code': 'unauthorized', 'message': 'Radeon 登录已失效。', 'defaults': cfg_defaults}

    code, message, queue_size, queue_limit = _extract_radeon_error_detail(resp)
    low_msg = message.lower()
    if code == 'insufficient_credits' or 'insufficient credit' in low_msg or '积分不足' in message:
        return {'outcome': 'insufficient_credits', 'code': code or 'insufficient_credits', 'message': message, 'defaults': cfg_defaults}
    if code in RADEON_MANUAL_VERIFICATION_CODES or any(k in low_msg for k in ('captcha', 'verify', 'verification', '验证码')):
        return {'outcome': 'manual_required', 'code': code or 'captcha_required', 'message': message, 'defaults': cfg_defaults}
    if (
        code in RADEON_RETRYABLE_LAUNCH_CODES
        or status in {429, 503}
        or (status == 409 and any(k in low_msg for k in ('capacity', 'full', 'queue', 'waiting', 'busy', 'no free gpu', '已满')))
    ):
        return {
            'outcome': 'pool_full',
            'code': code or f'http_{status}',
            'message': message,
            'queue_size': queue_size,
            'queue_limit': queue_limit,
            'defaults': cfg_defaults,
        }
    if status == 409 and any(k in low_msg for k in ('already have', 'already has an instance', 'existing instance', 'active instance', 'already running')):
        return {'outcome': 'already_active', 'code': code or 'already_active', 'message': message, 'defaults': cfg_defaults}
    return {
        'outcome': 'error',
        'status_code': status,
        'code': code or f'http_{status}',
        'message': message or f'HTTP {status}',
        'defaults': cfg_defaults,
    }


def _normalize_radeon_api_url(raw_url):
    text = str(raw_url or '').strip()
    if not text:
        return None
    if text.startswith('/radeon/api/'):
        return RADEON_ORIGIN + text
    if text.startswith('/api/'):
        return RADEON_ORIGIN + '/radeon' + text
    parts = urlsplit(text)
    if parts.scheme == 'https' and (parts.hostname or '').lower() == 'developer.amd.com.cn' and parts.path.startswith('/radeon/api/'):
        return text
    return None


def poll_radeon_launch_job(cookies, status_url, *, session_factory=session):
    """Poll an official Radeon launch job URL for queue position, allocation progress, or failure code."""
    target = _normalize_radeon_api_url(status_url)
    if not target or not cookies:
        return None
    client = session_factory()
    try:
        client.headers.update({'Referer': RADEON_HOME_URL, 'User-Agent': 'Mozilla/5.0'})
        _apply_cookies(client, cookies, drop_expired=True)
        resp = client.get(target, timeout=(5, 10), allow_redirects=False)
        if resp.status_code == 404:
            return {'status': 'not_found'}
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass


def destroy_radeon_notebook(config, *, secret_store_fn=None, session_fn=None):
    """Release the active Radeon Cloud Notebook instance via DELETE /radeon/api/notebook/current."""
    if secret_store_fn is None:
        from compute.modelscope import secret_store as secret_store_fn
    session_factory = session_fn or session
    login_state, state, cookies = radeon_status_with_refresh(
        config,
        secret_store_fn=secret_store_fn,
        session_fn=session_factory,
        allow_browser_fallback=False,
    )
    if login_state != 'ready' or not cookies:
        from compute import radeon_rcc
        if radeon_rcc.has_rcc_credential(config):
            rcc_res = radeon_rcc.rcc_delete_instance(config, session_factory=session_factory)
            if rcc_res.get('destroyed'):
                return {'state': 'already_stopped' if rcc_res.get('status_code') == 404 else 'released', 'via': 'rcc'}
        raise Attention('Radeon 登录未就绪，无法自动释放实例。')
    if isinstance(state, dict) and not state.get('ready'):
        raw_status = str(state.get('status') or '').strip().lower()
        if raw_status in {'', 'not_found', 'stopped', 'idle', 'none', 'deleted'}:
            return {'state': 'already_stopped'}
    client = session_factory()
    try:
        client.headers.update({
            'Origin': RADEON_ORIGIN,
            'Referer': RADEON_HOME_URL,
            'User-Agent': 'Mozilla/5.0',
        })
        _apply_cookies(client, cookies, drop_expired=True)
        resp = client.delete(RADEON_NOTEBOOK_CURRENT_URL, timeout=(8, 25), allow_redirects=False)
    except requests.RequestException as exc:
        raise Attention(f'请求释放 Radeon 实例失败：{exc}') from None
    finally:
        if hasattr(client, 'close'):
            try:
                client.close()
            except Exception:
                pass
    if resp.status_code in {200, 202, 204}:
        return {'state': 'released'}
    if resp.status_code == 404:
        return {'state': 'already_stopped'}
    _, message, _, _ = _extract_radeon_error_detail(resp)
    raise Attention(f'Radeon 平台拒绝释放实例（HTTP {resp.status_code}）：{message or "请在平台手动检查"}')


def _radeon_instance_confirmed_gone(config) -> bool:
    """Return True only when RCC or portal status explicitly confirms the Radeon instance is stopped/reclaimed."""
    try:
        from compute import radeon_rcc
        probe = radeon_rcc.rcc_probe_account_and_instance(config)
        if isinstance(probe, dict) and probe.get('authenticated'):
            inst = probe.get('instance') or {}
            st = str(inst.get('status') or '').strip().lower()
            if inst.get('ready') is not True and st in {'not_found', 'stopped', 'deleted', 'terminated', 'idle', 'none'}:
                return True
    except Exception:
        pass
    try:
        login_state, state, _ = radeon_status_with_refresh(config, allow_browser_fallback=False)
        if login_state == 'ready' and isinstance(state, dict) and not state.get('ready'):
            st = str(state.get('status') or '').strip().lower()
            if st in {'', 'not_found', 'stopped', 'deleted', 'terminated', 'idle', 'none'}:
                return True
    except Exception:
        pass
    return False


def stop_radeon_service(config, record, emit, cancel, *, radeon_notebook_fn=None, remote_stop_code_fn=None):
    from compute.modelscope import remote_stop_code as default_remote_stop_code

    notebook_fn = radeon_notebook_fn or radeon_notebook
    stop_code_fn = remote_stop_code_fn or default_remote_stop_code
    try:
        gateway = notebook_fn(config, emit)
    except (Attention, requests.RequestException):
        if _radeon_instance_confirmed_gone(config):
            if emit:
                emit('检测到 Radeon 云端实例已回收或关机，跳过远端进程停止并继续清理本机桥接。')
            return {'state': 'already_stopped', 'reason': 'remote_instance_gone'}
        raise
    if record.get('remote_root'):
        remote = record['remote_root']
        if not remote.startswith('/workspace/') or '..' in remote.split('/'):
            raise Attention('该服务未登记有效部署目录。')
        gateway.remote = remote
        gateway.relative = remote.removeprefix('/workspace/')
    connection = {}
    if record.get('connection_file'):
        try:
            connection = json.loads(Path(record['connection_file']).read_text(encoding='utf8'))
        except (OSError, ValueError):
            connection = {}
    processes = (
        record.get('remote_processes')
        or connection.get('remote_processes')
        or _radeon_remote_processes_for_engine(connection.get('engine') or record.get('engine') or 'llama.cpp')
    )
    port = record.get('remote_port')
    if port is None and connection:
        port = connection.get('remote_port', 18081 if record['kind'] == 'language' else None)
    try:
        result = gateway.run(stop_code_fn(gateway.remote, record['kind'], processes, port), timeout=55)
    except (Attention, requests.RequestException):
        if _radeon_instance_confirmed_gone(config):
            if emit:
                emit('检测到 Radeon 云端实例已回收或关机，跳过远端进程停止并继续清理本机桥接。')
            return {'state': 'already_stopped', 'reason': 'remote_instance_gone'}
        raise
    result['state'] = 'stopped'
    return result
