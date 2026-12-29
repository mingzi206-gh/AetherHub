"""Reusable self-destructing ephemeral HTTPS tunnel for headless auth & pairing (zero external Python deps).

Provider failover order (browser-friendly first):
1. Installed `cloudflared` (PATH or `<data_root>/bin/cloudflared`) — zero interstitial, WebSocket native.
2. `localhost.run` via `/usr/bin/ssh` — zero binary download, zero interstitial, WebSocket native.
3. `pinggy.io` via `/usr/bin/ssh` (port 443) — works even when port 22 is blocked, WebSocket native.
4. Optional on-demand `cloudflared` download to `<data_root>/bin/cloudflared` if SSH tunnels fail.
"""
from __future__ import annotations

import hashlib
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

DEFAULT_CLOUDFLARED_VERSION = '2026.12.2'
_CF_ASSET_NAMES = {
    ('linux', 'x86_64'): 'cloudflared-linux-amd64',
    ('linux', 'aarch64'): 'cloudflared-linux-arm64',
    ('windows', 'amd64'): 'cloudflared-windows-amd64.exe',
    ('darwin', 'arm64'): 'cloudflared-darwin-arm64.tgz',
}
# Verified official SHA256 digests from GitHub Releases (cloudflare/cloudflared).
CLOUDFLARED_RELEASE_SHA256 = {
    (DEFAULT_CLOUDFLARED_VERSION, 'cloudflared-linux-amd64'): '758796d8fdea3c095a6899865e50a7a80b99d12d63a6e0e881ac14dcb1da51c2',
    (DEFAULT_CLOUDFLARED_VERSION, 'cloudflared-linux-arm64'): '4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947',
    (DEFAULT_CLOUDFLARED_VERSION, 'cloudflared-windows-amd64.exe'): '6957105acaf646bd45a85f651057bde93738a7124dc41d6324f8abfe530a7264',
    (DEFAULT_CLOUDFLARED_VERSION, 'cloudflared-darwin-arm64.tgz'): '9a01239dc2fbdb1af4b7ea7230db612069ae2e6a2ca4466ee70e18b04b7156e3',
}
_SHA256_RE = re.compile(r'^[0-9a-fA-F]{64}$')
_VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{1,39}$')
_SSH_HOST_KEY_MODES = {'yes', 'accept-new', 'no'}
_TRUE_ENV_VALUES = {'1', 'true', 'yes', 'on'}


def _format_ssh_path_option(key: str, path: Path) -> str:
    raw = str(path)
    if any(ch.isspace() for ch in raw):
        return f'{key}="{raw}"'
    return f'{key}={raw}'


def _ensure_private_known_hosts(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.touch(mode=0o600, exist_ok=True)
    if os.name != 'nt':
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    return path


def resolve_ssh_host_key_options(data_root: Path) -> list[str]:
    """Build hardened OpenSSH host-key verification options for ephemeral SSH fallback tunnels.

    Defaults to `StrictHostKeyChecking=accept-new` with a private `known_hosts` file under
    `<data_root>/private/tunnel_known_hosts` (0600 on POSIX). When `AETHERHUB_TUNNEL_KNOWN_HOSTS`
    points to a pinned host-key file, defaults to `StrictHostKeyChecking=yes`.
    Explicit override via `AETHERHUB_TUNNEL_HOST_KEY_CHECKING` (`yes`/`accept-new`/`no`) or
    `AETHERHUB_TUNNEL_INSECURE_SSH=1`.
    """
    custom_kh = (os.environ.get('AETHERHUB_TUNNEL_KNOWN_HOSTS') or '').strip()
    if custom_kh:
        kh_path = Path(custom_kh).expanduser()
        default_mode = 'yes'
    else:
        kh_path = _ensure_private_known_hosts(Path(data_root) / 'private' / 'tunnel_known_hosts')
        default_mode = 'accept-new'

    raw_mode = (os.environ.get('AETHERHUB_TUNNEL_HOST_KEY_CHECKING') or '').strip().lower()
    if raw_mode in _SSH_HOST_KEY_MODES:
        mode = raw_mode
    elif (os.environ.get('AETHERHUB_TUNNEL_INSECURE_SSH') or '').strip().lower() in _TRUE_ENV_VALUES:
        mode = 'no'
    else:
        mode = default_mode

    if mode == 'no' and not custom_kh:
        known_opt = f'UserKnownHostsFile={"NUL" if os.name == "nt" else "/dev/null"}'
    else:
        known_opt = _format_ssh_path_option('UserKnownHostsFile', kh_path)

    return [
        '-o', f'StrictHostKeyChecking={mode}',
        '-o', known_opt,
    ]


def _normalize_platform(sys_name: str | None = None, arch: str | None = None) -> tuple[str, str]:
    sys_n = (sys_name or platform.system()).lower()
    arch_n = (arch or platform.machine()).lower()
    if arch_n in {'x64', 'amd64', 'x86_64'}:
        arch_n = 'amd64' if sys_n == 'windows' else 'x86_64'
    elif arch_n in {'arm64', 'aarch64'}:
        arch_n = 'arm64' if sys_n == 'darwin' else 'aarch64'
    return sys_n, arch_n


def resolve_cloudflared_release(sys_name: str | None = None, arch: str | None = None) -> tuple[str, str, str, str] | None:
    """Resolve pinned (version, asset_name, download_url, expected_sha256) with optional env override.

    Returns None (fail-closed) if the platform is unsupported, env format is invalid, or a custom
    version is requested without a valid 64-hex AETHERHUB_CLOUDFLARED_SHA256.
    """
    sys_n, arch_n = _normalize_platform(sys_name, arch)
    asset = _CF_ASSET_NAMES.get((sys_n, arch_n))
    if not asset or asset.endswith('.tgz'):
        return None
    env_ver = (os.environ.get('AETHERHUB_CLOUDFLARED_VERSION') or '').strip()
    version = env_ver or DEFAULT_CLOUDFLARED_VERSION
    if not _VERSION_RE.fullmatch(version):
        return None
    env_sha = (os.environ.get('AETHERHUB_CLOUDFLARED_SHA256') or '').strip()
    if env_sha:
        if not _SHA256_RE.fullmatch(env_sha):
            return None
        expected_sha = env_sha.lower()
    else:
        expected_sha = CLOUDFLARED_RELEASE_SHA256.get((version, asset))
        if not expected_sha:
            return None
    url = f'https://github.com/cloudflare/cloudflared/releases/download/{version}/{asset}'
    return version, asset, url, expected_sha


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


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
    """Pinned, SHA256-verified rootless download of cloudflared into <data_root>/bin/."""
    resolved = resolve_cloudflared_release()
    if resolved is None:
        return None
    _version, asset, url, expected_sha = resolved
    bin_dir = Path(data_root) / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    target = bin_dir / ('cloudflared.exe' if asset.endswith('.exe') else 'cloudflared')
    if target.is_file():
        try:
            if _file_sha256(target).lower() == expected_sha:
                if os.name != 'nt':
                    target.chmod(0o755)
                return target
            target.unlink(missing_ok=True)
        except OSError:
            return None
    part = target.with_suffix(target.suffix + '.part')
    s = gateway_session()
    try:
        hasher = hashlib.sha256()
        with s.get(url, stream=True, timeout=(15, 90), allow_redirects=True) as r:
            if not r.ok:
                part.unlink(missing_ok=True)
                return None
            with part.open('wb') as out:
                for chunk in r.iter_content(256 * 1024):
                    if chunk:
                        out.write(chunk)
                        hasher.update(chunk)
        if hasher.hexdigest().lower() != expected_sha:
            part.unlink(missing_ok=True)
            return None
        part.replace(target)
        if os.name != 'nt':
            target.chmod(0o755)
        return target
    except Exception:
        part.unlink(missing_ok=True)
        return None
    finally:
        try:
            s.close()
        except Exception:
            pass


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
                resp = sess.get(target, headers={'User-Agent': 'AetherHub/0.5.4'}, timeout=4.0, allow_redirects=False)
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
            ssh_host_opts = resolve_ssh_host_key_options(self.data_root)
            # 1) localhost.run: zero binary download, zero browser interstitial
            url = self._try_spawn(
                'localhost.run',
                [
                    ssh_bin, '-T',
                    *ssh_host_opts,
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
                    *ssh_host_opts,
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
