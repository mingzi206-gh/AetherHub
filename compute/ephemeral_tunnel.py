"""Reusable self-destructing ephemeral HTTPS tunnel for headless auth & pairing (zero external Python deps).

Provider failover order (browser-friendly first):
1. Installed `cloudflared` (PATH or `<data_root>/bin/cloudflared`) — zero interstitial, WebSocket native.
2. `localhost.run` via `/usr/bin/ssh` — zero binary download, zero interstitial, WebSocket native.
3. `pinggy.io` via `/usr/bin/ssh` (port 443) — works even when port 22 is blocked, WebSocket native.
4. Optional on-demand `cloudflared` download to `<data_root>/bin/cloudflared` if SSH tunnels fail.
"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import time
import urllib.request
from urllib.parse import urlsplit

import requests

from gateway import Attention, has_explicit_env_proxy, session as gateway_session

CF_RE = re.compile(r'https://[a-z0-9-]+\.trycloudflare\.com')
LHR_RE = re.compile(r'https://[a-z0-9-]+\.lhr\.life')
PINGGY_RE = re.compile(r'https://[a-z0-9-]+\.[a-z0-9.-]*pinggy(?:-free)?\.link')

_CF_RELEASE_URLS = {
    ('linux', 'x86_64'): 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64',
    ('linux', 'aarch64'): 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64',
    ('windows', 'amd64'): 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe',
    ('darwin', 'arm64'): 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-darwin-arm64.tgz',
}


def find_cloudflared(data_root: Path | None = None) -> Path | None:
    found = shutil.which('cloudflared')
    if found:
        return Path(found)
    if data_root is not None:
        name = 'cloudflared.exe' if os.name == 'nt' else 'cloudflared'
        cand = Path(data_root) / 'bin' / name
        if cand.is_file():
            return cand
    return None


def download_cloudflared(data_root: Path) -> Path | None:
    """Best-effort rootless download of single-binary cloudflared into <data_root>/bin/."""
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    if arch in {'x64', 'amd64', 'x86_64'}:
        arch = 'amd64' if sys_name == 'windows' else 'x86_64'
    elif arch in {'arm64', 'aarch64'}:
        arch = 'arm64' if sys_name == 'darwin' else 'aarch64'
    url = _CF_RELEASE_URLS.get((sys_name, arch))
    if not url or url.endswith('.tgz'):
        return None
    bin_dir = Path(data_root) / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / ('cloudflared.exe' if sys_name == 'windows' else 'cloudflared')
    part = target.with_suffix(target.suffix + '.part')
    try:
        s = gateway_session()
        with s.get(url, stream=True, timeout=(15, 90), allow_redirects=True) as r:
            if not r.ok:
                return None
            with part.open('wb') as out:
                for chunk in r.iter_content(256 * 1024):
                    if chunk:
                        out.write(chunk)
        part.replace(target)
        if os.name != 'nt':
            target.chmod(0o755)
        return target
    except Exception:
        part.unlink(missing_ok=True)
        return None


def _is_url_reachable(url: str, probe_path: str = '/healthz', wait_sec: float = 12.0) -> bool:
    host = urlsplit(url).hostname or ''
    if not host:
        return False
    deadline = time.monotonic() + max(3.0, wait_sec)
    target = url.rstrip('/') + probe_path
    use_env_proxy = has_explicit_env_proxy()
    sess = gateway_session()
    try:
        while time.monotonic() < deadline:
            try:
                if not use_env_proxy:
                    socket.getaddrinfo(host, 443)
                resp = sess.get(target, headers={'User-Agent': 'AetherHub/0.2.6'}, timeout=4.0, allow_redirects=False)
                if resp.status_code == 200:
                    if probe_path == '/healthz':
                        try:
                            payload = resp.json()
                            if isinstance(payload, dict) and payload.get('ok') is True:
                                return True
                        except ValueError:
                            pass
                    else:
                        return True
            except Exception:
                pass
            time.sleep(1.2)
    finally:
        sess.close()
    return False


def _stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=4)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


class EphemeralTunnel:
    """Manages a single short-lived HTTPS tunnel forwarding to 127.0.0.1:<local_port>."""

    def __init__(
        self,
        local_port: int,
        *,
        data_root: Path,
        log_path: Path | None = None,
        probe_path: str = '/healthz',
        allow_download_cf: bool = True,
    ):
        self.local_port = int(local_port)
        self.data_root = Path(data_root)
        self.log_path = Path(log_path) if log_path else (self.data_root / 'logs' / 'ephemeral-tunnel.log')
        self.probe_path = probe_path
        self.allow_download_cf = allow_download_cf
        self.proc: subprocess.Popen | None = None
        self.public_url: str = ''
        self.provider: str = ''

    def _try_spawn(self, provider: str, cmd: list[str], pattern: re.Pattern[str], *, start_wait: float = 18.0, verify_wait: float = 12.0) -> str:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict = {'stdin': subprocess.DEVNULL}
        if os.name == 'nt':
            kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        with self.log_path.open('wb') as log_fh:
            log_fh.write(f'[ephemeral-tunnel] trying {provider} -> 127.0.0.1:{self.local_port}\n'.encode('utf8'))
            log_fh.flush()
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=log_fh, **kwargs)
        candidate = ''
        deadline = time.monotonic() + start_wait
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return ''
            try:
                text = self.log_path.read_text(encoding='utf8', errors='replace')
                m = pattern.search(text)
                if m:
                    candidate = m.group(0)
                    break
            except OSError:
                pass
            time.sleep(0.5)
        if not candidate:
            _stop_proc(proc)
            return ''
        if not _is_url_reachable(candidate, probe_path=self.probe_path, wait_sec=verify_wait):
            _stop_proc(proc)
            return ''
        self.proc = proc
        self.public_url = candidate
        self.provider = provider
        return candidate

    def start(self) -> tuple[str, str]:
        """Start the first healthy HTTPS tunnel and return `(public_url, provider_name)`."""
        base = f'http://127.0.0.1:{self.local_port}'
        cf_bin = find_cloudflared(self.data_root)
        if cf_bin is not None:
            url = self._try_spawn(
                'cloudflared',
                [str(cf_bin), 'tunnel', '--protocol', 'http2', '--no-autoupdate', '--url', base],
                CF_RE,
                start_wait=20.0,
                verify_wait=14.0,
            )
            if url:
                return url, 'cloudflared'

        ssh_bin = shutil.which('ssh')
        if ssh_bin:
            null_known = 'NUL' if os.name == 'nt' else '/dev/null'
            # 1) localhost.run: zero binary download, zero browser interstitial
            url = self._try_spawn(
                'localhost.run',
                [
                    ssh_bin, '-T',
                    '-o', 'StrictHostKeyChecking=no',
                    '-o', f'UserKnownHostsFile={null_known}',
                    '-o', 'ServerAliveInterval=25',
                    '-o', 'ConnectTimeout=10',
                    '-R', f'80:127.0.0.1:{self.local_port}',
                    'nokey@localhost.run',
                ],
                LHR_RE,
                start_wait=16.0,
                verify_wait=12.0,
            )
            if url:
                return url, 'localhost.run'

            # 2) pinggy.io on TCP 443: works even when outbound port 22 is blocked
            url = self._try_spawn(
                'pinggy',
                [
                    ssh_bin, '-p', '443', '-T',
                    '-o', 'StrictHostKeyChecking=no',
                    '-o', f'UserKnownHostsFile={null_known}',
                    '-o', 'ServerAliveInterval=25',
                    '-o', 'ConnectTimeout=10',
                    f'-R0:127.0.0.1:{self.local_port}',
                    'a.pinggy.io',
                ],
                PINGGY_RE,
                start_wait=16.0,
                verify_wait=12.0,
            )
            if url:
                return url, 'pinggy'

        # 3) Last resort: auto-download rootless cloudflared into <data_root>/bin
        if cf_bin is None and self.allow_download_cf:
            cf_bin = download_cloudflared(self.data_root)
            if cf_bin is not None:
                url = self._try_spawn(
                    'cloudflared',
                    [str(cf_bin), 'tunnel', '--protocol', 'http2', '--no-autoupdate', '--url', base],
                    CF_RE,
                    start_wait=22.0,
                    verify_wait=14.0,
                )
                if url:
                    return url, 'cloudflared'

        raise Attention('无法建立临时公网 HTTPS 隧道（cloudflared / localhost.run / pinggy 均未连通），请改用本地端口转发或离线 .ahauth 加密同步包。')

    def stop(self) -> None:
        _stop_proc(self.proc)
        self.proc = None
