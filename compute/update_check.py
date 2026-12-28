"""Non-blocking release update checker and explicit CLI upgrade helper for AetherHub.

Design principles:
- Never silently auto-updates or restarts a running gateway behind the user's back.
- 24-hour disk cache under `<data_dir>/private/update-check.json`; `/api/state` only reads cache (zero network I/O).
- Opt-out via `AETHERHUB_DISABLE_UPDATE_CHECK=1` or `config['disable_update_check'] = True`.
- Dual-source check (PyPI JSON primary -> GitHub Releases API fallback) with strict 3s timeout and offline silence.
- Install-mode aware upgrade guidance (`uv_tool`, `uvx`, `pip`, `git_checkout`, `portable_zip`) plus safe explicit `aetherhub upgrade`.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

import aetherhub_paths
import agent_bridge
import gateway

PYPI_JSON_URL = 'https://pypi.org/pypi/aetherhub/json'
GITHUB_LATEST_RELEASE_URL = 'https://api.github.com/repos/mingzi206-gh/AetherHub/releases/latest'
RELEASES_PAGE_URL = 'https://github.com/mingzi206-gh/AetherHub/releases'
DEFAULT_CACHE_TTL_SEC = 86400  # 24 hours
DEFAULT_FETCH_TIMEOUT_SEC = 3.0

_SEMVER_RE = re.compile(r'^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:([a-zA-Z]+)(\d*))?$')
_CACHE_LOCK = threading.Lock()
_MEM_CACHE: dict[str, dict] = {}


def is_update_check_disabled(config: dict | None = None, *, env: dict | None = None) -> bool:
    env_map = os.environ if env is None else env
    raw_env = str(env_map.get('AETHERHUB_DISABLE_UPDATE_CHECK', '')).strip().lower()
    if raw_env in {'1', 'true', 'yes', 'on'}:
        return True
    if isinstance(config, dict) and bool(config.get('disable_update_check')):
        return True
    return False


def parse_version(raw: str) -> tuple[int, int, int, int, int] | None:
    """Parse version into comparable tuple (major, minor, patch, is_final, pre_num).

    Stable releases have `is_final=1`, pre-releases (`a`/`b`/`rc`/`dev`) have `is_final=0`.
    """
    text = str(raw or '').strip()
    m = _SEMVER_RE.match(text)
    if not m:
        return None
    major = int(m.group(1))
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    pre_tag = (m.group(4) or '').lower()
    pre_num = int(m.group(5) or 0) if m.group(5) else 0
    is_final = 0 if pre_tag else 1
    return (major, minor, patch, is_final, pre_num)


def is_newer_version(latest: str, current: str) -> bool:
    """Return True if `latest` is strictly newer than `current` (ignoring prereleases for stable installs)."""
    p_latest = parse_version(latest)
    p_current = parse_version(current)
    if p_latest is None or p_current is None:
        return False
    # Do not prompt stable users to upgrade to pre-releases
    if p_current[3] == 1 and p_latest[3] == 0:
        return False
    return p_latest > p_current


def detect_install_mode(
    code_root: Path | None = None,
    executable: str | None = None,
    *,
    env: dict | None = None,
) -> str:
    """Classify how AetherHub is installed: uvx | uv_tool | pip | git_checkout | portable_zip."""
    exe = str(executable or sys.executable or '').strip()
    root = Path(code_root or aetherhub_paths.CODE_ROOT).resolve()

    if exe and agent_bridge._is_transient_uvx_env(exe, env=env):
        return 'uvx'

    norm_exe = exe.replace('\\', '/').lower()
    if '/uv/tools/' in norm_exe or '/.local/share/uv/tools/' in norm_exe:
        return 'uv_tool'

    if aetherhub_paths.is_site_packages_install(root):
        return 'pip'

    if (root / '.git').exists():
        return 'git_checkout'

    return 'portable_zip'


def upgrade_guidance(install_mode: str, latest_version: str = '') -> tuple[str, bool, str]:
    """Return `(upgrade_command, can_auto_upgrade, note)` tailored to the installation mode."""
    ver_tag = f'v{latest_version}' if latest_version else 'latest'
    if install_mode == 'uv_tool':
        return ('uv tool upgrade aetherhub', True, 'Run `uv tool upgrade aetherhub` (or `aetherhub upgrade`) to update cleanly.')
    if install_mode == 'uvx':
        return (
            'uvx --refresh aetherhub',
            False,
            'Transient uvx run: re-launch with `uvx --refresh aetherhub` or switch to `uv tool install --upgrade aetherhub`.',
        )
    if install_mode == 'pip':
        return ('pip install -U aetherhub', True, 'Run `pip install -U aetherhub` (or `aetherhub upgrade`) in your Python environment.')
    if install_mode == 'git_checkout':
        return (
            'git pull && pip install -e .',
            False,
            'Source checkout detected: pull the latest commit with `git pull` and rebuild frontend if needed.',
        )
    return (
        '',
        False,
        f'Portable package: download {ver_tag} from GitHub Releases and extract while keeping your existing `private/` and `config.json`.',
    )


def _cache_file(data_dir: Path) -> Path:
    return Path(data_dir) / 'private' / 'update-check.json'


def _read_disk_cache(data_dir: Path) -> dict | None:
    path = _cache_file(data_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_disk_cache(data_dir: Path, payload: dict, *, cancel_event: threading.Event | None = None) -> None:
    try:
        if cancel_event is not None and cancel_event.is_set():
            return
        root = Path(data_dir)
        if not root.is_dir():
            return
        path = _cache_file(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        if cancel_event is not None and cancel_event.is_set():
            return
        gateway.atomic_json(path, payload)
    except Exception:
        pass


def _safe_release_url(candidate: str, latest_version: str) -> str:
    url = str(candidate or '').strip()
    if url.startswith('https://github.com/mingzi206-gh/AetherHub/releases'):
        return url
    if latest_version:
        return f'{RELEASES_PAGE_URL}/tag/v{latest_version.lstrip("v")}'
    return RELEASES_PAGE_URL


def fetch_latest_version(*, timeout: float = DEFAULT_FETCH_TIMEOUT_SEC) -> tuple[str, str, str]:
    """Fetch `(latest_version, release_url, source)` from PyPI (primary) or GitHub Releases (fallback).

    Raises RuntimeError if both sources fail.
    """
    headers = {'User-Agent': f'AetherHub/{aetherhub_paths.APP_VERSION}'}
    errors: list[str] = []

    with gateway.session() as client:
        # 1. PyPI JSON API (primary)
        try:
            resp = client.get(PYPI_JSON_URL, headers=headers, timeout=timeout)
            if resp.status_code == 200:
                body = resp.json()
                ver = str(((body or {}).get('info') or {}).get('version') or '').strip().lstrip('v')
                if parse_version(ver) is not None:
                    return ver, _safe_release_url('', ver), 'pypi'
                errors.append('pypi:invalid_version')
            else:
                errors.append(f'pypi:http_{resp.status_code}')
        except Exception as exc:
            errors.append(f'pypi:{type(exc).__name__}')

        # 2. GitHub Releases API (fallback)
        try:
            gh_headers = {**headers, 'Accept': 'application/vnd.github+json'}
            resp = client.get(GITHUB_LATEST_RELEASE_URL, headers=gh_headers, timeout=timeout)
            if resp.status_code == 200:
                body = resp.json()
                tag = str((body or {}).get('tag_name') or '').strip().lstrip('v')
                html_url = str((body or {}).get('html_url') or '').strip()
                if parse_version(tag) is not None:
                    return tag, _safe_release_url(html_url, tag), 'github'
                errors.append('github:invalid_tag')
            else:
                errors.append(f'github:http_{resp.status_code}')
        except Exception as exc:
            errors.append(f'github:{type(exc).__name__}')

    raise RuntimeError('; '.join(errors) or 'update_fetch_failed')


def _format_status(
    *,
    current_version: str,
    latest_version: str = '',
    release_url: str = '',
    source: str = '',
    checked_at: float = 0.0,
    disabled: bool = False,
    error: str = '',
    install_mode: str = 'portable_zip',
) -> dict:
    clean_latest = str(latest_version or '').strip().lstrip('v')
    update_available = bool(not disabled and clean_latest and is_newer_version(clean_latest, current_version))
    cmd, can_auto, note = upgrade_guidance(install_mode, clean_latest)
    return {
        'current_version': current_version,
        'latest_version': clean_latest,
        'update_available': update_available,
        'release_url': _safe_release_url(release_url, clean_latest),
        'releases_page': RELEASES_PAGE_URL,
        'install_mode': install_mode,
        'upgrade_command': cmd,
        'can_auto_upgrade': can_auto,
        'upgrade_note': note,
        'source': source,
        'checked_at': float(checked_at or 0.0),
        'disabled': bool(disabled),
        'error': str(error or ''),
    }


def cached_update_status(
    data_dir: Path | str,
    *,
    config: dict | None = None,
    code_root: Path | None = None,
    executable: str | None = None,
    current_version: str | None = None,
    env: dict | None = None,
) -> dict:
    """Return cached update status with ZERO network I/O (safe for `/api/state`)."""
    data_path = Path(data_dir)
    key = str(data_path.resolve())
    cur = str(current_version or aetherhub_paths.APP_VERSION).strip().lstrip('v')
    disabled = is_update_check_disabled(config, env=env)
    mode = detect_install_mode(code_root=code_root, executable=executable, env=env)

    if disabled:
        return _format_status(current_version=cur, disabled=True, install_mode=mode)

    with _CACHE_LOCK:
        entry = _MEM_CACHE.get(key)
    if entry is None:
        disk = _read_disk_cache(data_path)
        if disk is not None:
            entry = disk
            with _CACHE_LOCK:
                _MEM_CACHE[key] = disk

    if not isinstance(entry, dict):
        return _format_status(current_version=cur, install_mode=mode)

    return _format_status(
        current_version=cur,
        latest_version=str(entry.get('latest_version') or ''),
        release_url=str(entry.get('release_url') or ''),
        source=str(entry.get('source') or ''),
        checked_at=float(entry.get('checked_at') or 0.0),
        disabled=False,
        error=str(entry.get('error') or ''),
        install_mode=mode,
    )


def check_for_updates(
    data_dir: Path | str,
    *,
    config: dict | None = None,
    force: bool = False,
    ttl_sec: float = DEFAULT_CACHE_TTL_SEC,
    timeout: float = DEFAULT_FETCH_TIMEOUT_SEC,
    fetch_fn: Callable[[], tuple[str, str, str]] | None = None,
    code_root: Path | None = None,
    executable: str | None = None,
    current_version: str | None = None,
    now: float | None = None,
    env: dict | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """Check for a newer release (24h cached unless `force=True`); never raises on network failure."""
    data_path = Path(data_dir)
    key = str(data_path.resolve())
    ts = time.time() if now is None else float(now)
    cur = str(current_version or aetherhub_paths.APP_VERSION).strip().lstrip('v')
    disabled = is_update_check_disabled(config, env=env)
    mode = detect_install_mode(code_root=code_root, executable=executable, env=env)

    if disabled:
        return _format_status(current_version=cur, disabled=True, install_mode=mode)

    existing = cached_update_status(
        data_path,
        config=config,
        code_root=code_root,
        executable=executable,
        current_version=cur,
        env=env,
    )
    if (
        not force
        and existing.get('checked_at', 0.0) > 0
        and existing.get('latest_version')
        and (ts - float(existing['checked_at']) < float(ttl_sec))
    ):
        return existing

    fetcher = fetch_fn or (lambda: fetch_latest_version(timeout=timeout))
    try:
        latest_ver, rel_url, src = fetcher()
        record = {
            'latest_version': str(latest_ver).strip().lstrip('v'),
            'release_url': _safe_release_url(rel_url, latest_ver),
            'source': str(src or ''),
            'checked_at': ts,
            'error': '',
        }
        if cancel_event is not None and cancel_event.is_set():
            return _format_status(current_version=cur, install_mode=mode)
        with _CACHE_LOCK:
            _MEM_CACHE[key] = record
        _write_disk_cache(data_path, record, cancel_event=cancel_event)
        return _format_status(
            current_version=cur,
            latest_version=record['latest_version'],
            release_url=record['release_url'],
            source=record['source'],
            checked_at=ts,
            install_mode=mode,
        )
    except Exception as exc:
        # Preserve prior known latest_version if available; never crash offline startups
        return _format_status(
            current_version=cur,
            latest_version=str(existing.get('latest_version') or ''),
            release_url=str(existing.get('release_url') or ''),
            source=str(existing.get('source') or ''),
            checked_at=float(existing.get('checked_at') or 0.0),
            error=str(exc),
            install_mode=mode,
        )


def start_background_update_check(
    data_dir: Path | str,
    *,
    config: dict | None = None,
    ttl_sec: float = DEFAULT_CACHE_TTL_SEC,
    on_complete: Callable[[dict], None] | None = None,
    code_root: Path | None = None,
    executable: str | None = None,
    env: dict | None = None,
    cancel_event: threading.Event | None = None,
) -> threading.Thread | None:
    """Spawn a single daemon thread to refresh update cache if stale (>24h). Returns None if skipped."""
    if is_update_check_disabled(config, env=env):
        return None
    if cancel_event is not None and cancel_event.is_set():
        return None
    cached = cached_update_status(
        data_dir,
        config=config,
        code_root=code_root,
        executable=executable,
        env=env,
    )
    if cached.get('checked_at', 0.0) > 0 and cached.get('latest_version') and (time.time() - cached['checked_at'] < ttl_sec):
        return None

    def _worker():
        if cancel_event is not None and cancel_event.is_set():
            return
        res = check_for_updates(
            data_dir,
            config=config,
            force=False,
            ttl_sec=ttl_sec,
            code_root=code_root,
            executable=executable,
            env=env,
            cancel_event=cancel_event,
        )
        if cancel_event is not None and cancel_event.is_set():
            return
        if on_complete is not None:
            try:
                on_complete(res)
            except Exception:
                pass

    t = threading.Thread(target=_worker, name='aetherhub-update-check', daemon=True)
    t.start()
    return t


def run_explicit_upgrade(
    data_dir: Path | str,
    *,
    config: dict | None = None,
    check_only: bool = False,
    force: bool = False,
    active_work: list[str] | None = None,
    runner: Callable[[list[str]], subprocess.CompletedProcess] | None = None,
    fetch_fn: Callable[[], tuple[str, str, str]] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    code_root: Path | None = None,
    executable: str | None = None,
    current_version: str | None = None,
    env: dict | None = None,
) -> dict:
    """Explicit user-triggered upgrade handler for `aetherhub upgrade`."""
    status = check_for_updates(
        data_dir,
        config=config,
        force=True,
        fetch_fn=fetch_fn,
        code_root=code_root,
        executable=executable,
        current_version=current_version,
        env=env,
    )

    if status.get('disabled'):
        return {
            'ok': True,
            'status': 'disabled',
            'message': 'Update check is disabled (AETHERHUB_DISABLE_UPDATE_CHECK=1).',
            'update': status,
        }

    if status.get('error') and not status.get('latest_version'):
        return {
            'ok': False,
            'status': 'check_failed',
            'message': f"Unable to check for updates: {status['error']}",
            'update': status,
        }

    if not status.get('update_available') and not force:
        return {
            'ok': True,
            'status': 'up_to_date',
            'message': f"AetherHub v{status['current_version']} is already up to date.",
            'update': status,
        }

    if check_only:
        return {
            'ok': True,
            'status': 'update_available' if status.get('update_available') else 'up_to_date',
            'message': (
                f"Update available: v{status['current_version']} -> v{status['latest_version']}. "
                f"{status['upgrade_note']}"
            ),
            'update': status,
        }

    busy = [str(item) for item in (active_work or []) if str(item).strip()]
    if busy and not force:
        return {
            'ok': False,
            'status': 'busy',
            'active_work': busy,
            'message': (
                'Refusing to upgrade while active workloads are running: '
                + ', '.join(busy[:5])
                + '. Stop them first or pass --force.'
            ),
            'update': status,
        }

    mode = status['install_mode']
    if mode not in {'uv_tool', 'pip'}:
        return {
            'ok': True,
            'status': 'manual_required',
            'message': status['upgrade_note'],
            'command': status['upgrade_command'],
            'release_url': status['release_url'],
            'update': status,
        }

    which = which_fn or shutil.which
    if mode == 'uv_tool':
        uv_bin = which('uv')
        if not uv_bin:
            return {
                'ok': False,
                'status': 'manual_required',
                'message': 'uv executable not found on PATH. Run `uv tool upgrade aetherhub` manually.',
                'command': 'uv tool upgrade aetherhub',
                'update': status,
            }
        cmd = [uv_bin, 'tool', 'upgrade', 'aetherhub']
    else:
        py = str(executable or sys.executable)
        cmd = [py, '-m', 'pip', 'install', '-U', 'aetherhub']

    exec_fn = runner or (
        lambda argv: subprocess.run(
            argv,
            capture_output=True,
            text=True,
            encoding='utf8',
            errors='replace',
            timeout=300,
            check=False,
        )
    )
    proc = exec_fn(cmd)
    stdout_tail = '\n'.join((proc.stdout or '').splitlines()[-15:]).strip()
    stderr_tail = '\n'.join((proc.stderr or '').splitlines()[-15:]).strip()
    if proc.returncode != 0:
        return {
            'ok': False,
            'status': 'upgrade_failed',
            'returncode': proc.returncode,
            'command': ' '.join(cmd),
            'stdout': stdout_tail,
            'stderr': stderr_tail,
            'message': f"Upgrade command failed (exit {proc.returncode}): {stderr_tail or stdout_tail}",
            'update': status,
        }

    return {
        'ok': True,
        'status': 'upgraded',
        'command': ' '.join(cmd),
        'stdout': stdout_tail,
        'message': f"Upgraded AetherHub to v{status['latest_version'] or 'latest'}. Restart AetherHub to load the new version.",
        'update': status,
    }


def clear_memory_cache() -> None:
    """Clear in-process memory cache (primarily for unit tests)."""
    with _CACHE_LOCK:
        _MEM_CACHE.clear()
