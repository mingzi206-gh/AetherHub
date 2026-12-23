"""Shared proxy-liveness sanitizer for external replica/cloud clients."""
import os
import socket
import urllib.request
from urllib.parse import urlsplit


def is_proxy_alive(url: str) -> bool:
    """Return True when url is non-empty and any loopback proxy port actually accepts TCP."""
    if not isinstance(url, str) or not url.strip():
        return False
    parsed = urlsplit(url if '://' in url else 'http://' + url)
    host, port = parsed.hostname or '', parsed.port
    if host in {'127.0.0.1', 'localhost'} and port:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            return False
    return True


def fix_replica_proxy(settings_mod) -> None:
    """Drop dead loopback proxies from replica settings and process env, refreshing from OS proxy."""
    proxies = getattr(settings_mod, 'PROXIES', None)
    if isinstance(proxies, dict) and proxies:
        sample = next(iter(proxies.values()), '')
        if not is_proxy_alive(sample):
            proxies.clear()
            sys_p = urllib.request.getproxies()
            active = sys_p.get('https') or sys_p.get('http')
            if is_proxy_alive(active):
                proxies['http'] = active
                proxies['https'] = active
    for env_k in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'http_proxy', 'https_proxy', 'all_proxy'):
        val = os.environ.get(env_k, '')
        if val and not is_proxy_alive(val):
            os.environ.pop(env_k, None)
