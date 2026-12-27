"""Zero-bloat built-in WebView2 child window controller for AetherHub Desktop.

Reuses the native OS WebView2 runtime already hosted by pywebview (0 MB bundle overhead,
0 idle RAM when closed) so platform login & GPU boot pages stay inside AetherHub and
share the persistent private/webview2-data session without external Chrome/Edge CDP.
"""
from __future__ import annotations

from email.utils import parsedate_to_datetime
from http.cookies import BaseCookie
import os
import threading
import time
from urllib.parse import urlsplit, urlunsplit

_LOCK = threading.RLock()
_HOST = None
_HOST_PID: int | None = None
_CONFIG: dict | None = None
_WATCHERS: dict[str, threading.Event] = {}
_REQUIRED_HOST_METHODS = ('open_window', 'has_window', 'get_cookies', 'close_window')

DEFAULT_WINDOW_WIDTH = 1320
DEFAULT_WINDOW_HEIGHT = 840

PLATFORM_WINDOWS = {
    'modelscope': {
        'title': 'AetherHub · 魔搭 ModelScope',
        'url': 'https://www.modelscope.cn/my/mynotebook',
        'domains': {'modelscope.cn', 'www.modelscope.cn'},
    },
    'radeon': {
        'title': 'AetherHub · Radeon Cloud',
        'url': 'https://developer.amd.com.cn/radeon/',
        'domains': {'developer.amd.com.cn', 'amd.com.cn'},
    },
}


def _host_is_usable_locked() -> bool:
    """Check that the registered host exists, belongs to this process, and is alive."""
    global _HOST, _HOST_PID, _CONFIG
    if _HOST is None:
        return False
    cur_pid = os.getpid()
    if _HOST_PID != cur_pid:
        # Never reuse a host handle inherited across fork or stale foreign-PID state.
        for ev in list(_WATCHERS.values()):
            ev.set()
        _WATCHERS.clear()
        _HOST = None
        _HOST_PID = None
        _CONFIG = None
        return False
    for method_name in _REQUIRED_HOST_METHODS:
        if not callable(getattr(_HOST, method_name, None)):
            return False
    alive_fn = getattr(_HOST, 'is_alive', None)
    if callable(alive_fn):
        try:
            if not bool(alive_fn()):
                return False
        except Exception:
            return False
    return True


def _active_host():
    with _LOCK:
        if not _host_is_usable_locked():
            return None
        return _HOST


def register_host(host, config: dict | None = None, *, pid: int | None = None) -> None:
    """Register the active pywebview desktop subwindow host (scoped strictly to the current PID)."""
    global _HOST, _HOST_PID, _CONFIG
    if host is None:
        unregister_host()
        return
    for method_name in _REQUIRED_HOST_METHODS:
        if not callable(getattr(host, method_name, None)):
            raise TypeError(f'builtin_browser host missing required callable {method_name!r}')
    with _LOCK:
        _HOST = host
        _HOST_PID = os.getpid() if pid is None else int(pid)
        if config is not None:
            _CONFIG = config


def unregister_host() -> None:
    """Unregister host and stop any active login watchers."""
    global _HOST, _HOST_PID, _CONFIG
    with _LOCK:
        for ev in list(_WATCHERS.values()):
            ev.set()
        _WATCHERS.clear()
        _HOST = None
        _HOST_PID = None
        _CONFIG = None


def host_diagnostics() -> dict:
    """Return process-isolation diagnostics for the built-in WebView2 host."""
    with _LOCK:
        cur_pid = os.getpid()
        owner_pid = _HOST_PID
        available = _host_is_usable_locked()
        return {
            'available': available,
            'host_pid': owner_pid if available else None,
            'current_pid': cur_pid,
            'same_process': bool(available and owner_pid == cur_pid),
        }


def is_available() -> bool:
    """Return True only when this exact process hosts an active native desktop WebView2 shell."""
    with _LOCK:
        return _host_is_usable_locked()


if hasattr(os, 'register_at_fork'):
    try:
        os.register_at_fork(after_in_child=unregister_host)
    except Exception:
        pass


def is_builtin_platform_url(url: str) -> tuple[str, str] | None:
    """Return (window_key, title) if a URL belongs to a platform best opened in-app.

    Explicitly excludes Google OAuth (accounts.google.com blocks embedded WebViews)
    and local/external general links.
    """
    if not isinstance(url, str) or not url.strip():
        return None
    parts = urlsplit(url.strip())
    if parts.scheme not in {'http', 'https'}:
        return None
    host = (parts.hostname or '').lower()
    if host in {'modelscope.cn', 'www.modelscope.cn'}:
        return 'modelscope', PLATFORM_WINDOWS['modelscope']['title']
    if host == 'developer.amd.com.cn' and parts.path.startswith('/radeon'):
        return 'radeon', PLATFORM_WINDOWS['radeon']['title']
    return None


def _domain_matches(cookie_domain: str, allowed_domains: set[str] | None) -> bool:
    if not allowed_domains:
        return True
    dom = str(cookie_domain or '').lstrip('.').lower()
    if not dom:
        return False
    for allowed in allowed_domains:
        a = str(allowed).lstrip('.').lower()
        if dom == a or dom.endswith('.' + a) or a.endswith('.' + dom):
            return True
    return False


def parse_pywebview_cookies(raw_cookies, allowed_domains: set[str] | None = None) -> list[dict]:
    """Convert pywebview SimpleCookie items into standard AetherHub cookie dicts."""
    if not raw_cookies:
        return []
    out: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    for item in raw_cookies:
        if isinstance(item, dict) and not isinstance(item, BaseCookie):
            name = str(item.get('name') or '')
            domain = str(item.get('domain') or '')
            path = str(item.get('path') or '/')
            if not name or not _domain_matches(domain, allowed_domains):
                continue
            key = (name, domain.lower(), path)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                'name': name,
                'value': str(item.get('value') or ''),
                'domain': domain,
                'path': path,
                'expires': item.get('expires'),
                'secure': bool(item.get('secure')),
                'httpOnly': bool(item.get('httpOnly', item.get('httponly', False))),
            })
            continue
        if not hasattr(item, 'items'):
            continue
        for name, morsel in item.items():
            domain = str(morsel['domain'] or '')
            path = str(morsel['path'] or '/')
            if not name or not _domain_matches(domain, allowed_domains):
                continue
            expires_ts = None
            raw_exp = morsel['expires']
            if isinstance(raw_exp, str) and raw_exp.strip():
                try:
                    dt = parsedate_to_datetime(raw_exp)
                    ts = dt.timestamp()
                    if ts > 0:
                        expires_ts = ts
                except (TypeError, ValueError, OverflowError):
                    expires_ts = None
            key = (str(name), domain.lower(), path)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                'name': str(name),
                'value': str(morsel.value or ''),
                'domain': domain,
                'path': path,
                'expires': expires_ts,
                'secure': bool(morsel['secure']),
                'httpOnly': bool(morsel['httponly']),
            })
    return out


def normalize_platform_url(key: str, url: str) -> str:
    """Normalize known platform URLs to their canonical desktop web origin."""
    raw = str(url or '').strip()
    if not raw:
        return (PLATFORM_WINDOWS.get(key) or {}).get('url', '')
    parts = urlsplit(raw)
    host = (parts.hostname or '').lower()
    if key == 'modelscope' and host == 'modelscope.cn':
        netloc = 'www.modelscope.cn' + (f':{parts.port}' if parts.port else '')
        return urlunsplit((parts.scheme or 'https', netloc, parts.path or '/', parts.query, parts.fragment))
    if key == 'radeon' and host == 'developer.amd.com.cn' and parts.path == '/radeon':
        return urlunsplit((parts.scheme or 'https', parts.netloc, '/radeon/', parts.query, parts.fragment))
    return raw


def _cookie_not_expired(cookie: dict, now: float) -> bool:
    exp = cookie.get('expires')
    if isinstance(exp, (int, float)) and exp > 0:
        return exp > now + 30
    return True


def load_saved_platform_cookies(
    key: str,
    config: dict | None = None,
    *,
    include_session: bool = True,
    include_locale_defaults: bool = True,
) -> list[dict]:
    """Load already-saved platform cookies for WebView2 pre-seeding (never raises, never logs values)."""
    cfg = config if isinstance(config, dict) else None
    if cfg is None:
        with _LOCK:
            cfg = _CONFIG
    now = time.time()
    cookies: list[dict] = []

    if include_session and isinstance(cfg, dict):
        try:
            if key == 'radeon':
                from compute import modelscope as compute_modelscope
                raw = compute_modelscope.secret_store(cfg, 'radeon').load()
                if isinstance(raw, list):
                    cookies.extend(
                        dict(c) for c in raw
                        if isinstance(c, dict) and c.get('name') and c.get('domain') and _cookie_not_expired(c, now)
                    )
            elif key == 'modelscope' and cfg.get('image_root'):
                from compute import modelscope as compute_modelscope
                core = compute_modelscope.load_image_core(cfg)
                raw = core.LoginStore(cfg['image_root']).load()
                if isinstance(raw, list):
                    cookies.extend(
                        dict(c) for c in raw
                        if isinstance(c, dict) and c.get('name') and c.get('domain') and _cookie_not_expired(c, now)
                    )
        except Exception:
            cookies = []

    if include_locale_defaults and key == 'modelscope':
        # Ensure ModelScope renders Simplified Chinese instead of drifting to English homepage.
        cookies = [c for c in cookies if str(c.get('name') or '') != 'modelscope-locale']
        cookies.append({
            'name': 'modelscope-locale',
            'value': 'zh_CN',
            'domain': '.modelscope.cn',
            'path': '/',
            'secure': True,
            'httpOnly': False,
        })
    return cookies


def open_platform_window(
    key: str,
    url: str,
    title: str | None = None,
    *,
    width: int = DEFAULT_WINDOW_WIDTH,
    height: int = DEFAULT_WINDOW_HEIGHT,
    seed_cookies: list[dict] | None = None,
    use_saved_cookies: bool = True,
    config: dict | None = None,
) -> bool:
    """Open or focus a built-in WebView2 child window for the given platform key."""
    host = _active_host()
    if host is None:
        return False
    meta = PLATFORM_WINDOWS.get(key) or {}
    final_title = title or meta.get('title') or f'AetherHub · {key}'
    final_url = normalize_platform_url(key, url)
    cookies_to_seed = (
        list(seed_cookies)
        if seed_cookies is not None
        else load_saved_platform_cookies(
            key,
            config,
            include_session=use_saved_cookies,
            include_locale_defaults=True,
        )
    )
    try:
        try:
            return bool(
                host.open_window(
                    key,
                    final_url,
                    final_title,
                    width=width,
                    height=height,
                    seed_cookies=cookies_to_seed,
                )
            )
        except TypeError:
            # Backward-compatible with test stubs / hosts not accepting seed_cookies.
            return bool(host.open_window(key, final_url, final_title, width=width, height=height))
    except Exception:
        return False


def has_open_window(key: str) -> bool:
    host = _active_host()
    if host is None:
        return False
    try:
        return bool(host.has_window(key))
    except Exception:
        return False


def extract_window_cookies(key: str, allowed_domains: set[str] | None = None) -> list[dict] | None:
    """Extract cookies (including HttpOnly) from an open built-in platform child window."""
    host = _active_host()
    if host is None:
        return None
    try:
        raw = host.get_cookies(key)
    except Exception:
        return None
    if raw is None:
        return None
    return parse_pywebview_cookies(raw, allowed_domains)


def close_window(key: str) -> bool:
    """Close an open built-in child window and stop its watcher if any."""
    with _LOCK:
        ev = _WATCHERS.pop(key, None)
        if ev is not None:
            ev.set()
        host = _HOST if _host_is_usable_locked() else None
    if host is None:
        return False
    try:
        return bool(host.close_window(key))
    except Exception:
        return False


def start_login_watcher(
    key: str,
    allowed_domains: set[str],
    verify_and_save_fn,
    *,
    on_success=None,
    timeout_sec: float = 300.0,
    poll_interval: float = 2.5,
) -> bool:
    """Poll the open built-in window in the background and auto-complete login once authenticated."""
    if not is_available():
        return False
    cancel = threading.Event()
    with _LOCK:
        prev = _WATCHERS.get(key)
        if prev is not None:
            prev.set()
        _WATCHERS[key] = cancel

    def _run():
        deadline = time.monotonic() + float(timeout_sec)
        try:
            while not cancel.is_set() and time.monotonic() < deadline:
                if cancel.wait(poll_interval):
                    return
                if not has_open_window(key):
                    return
                cookies = extract_window_cookies(key, allowed_domains)
                if not cookies:
                    continue
                try:
                    if verify_and_save_fn(cookies):
                        close_window(key)
                        if callable(on_success):
                            try:
                                on_success()
                            except Exception:
                                pass
                        return
                except Exception:
                    continue
        finally:
            with _LOCK:
                if _WATCHERS.get(key) is cancel:
                    _WATCHERS.pop(key, None)

    t = threading.Thread(target=_run, name=f'aetherhub-login-watch-{key}', daemon=True)
    t.start()
    return True
