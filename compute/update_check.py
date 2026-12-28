"""Non-blocking release update checker and explicit CLI upgrade helper for AetherHub.

Design principles:
- Never silently auto-updates or restarts a running gateway behind the user's back.
- 24-hour disk cache under `<data_dir>/private/update-check.json`; `/api/state` only reads cache (zero network I/O).
- Opt-out via `AETHERHUB_DISABLE_UPDATE_CHECK=1` or `config['disable_update_check'] = True`.
- Dual-source check (PyPI JSON primary -> GitHub Releases API fallback) with strict 3s timeout and offline silence.
- Install-mode aware upgrade guidance (`uv_tool`, `uvx`, `pip`, `git_checkout`, `portable_zip`) plus safe explicit `aetherhub upgrade`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
from typing import Callable
import zipfile

import aetherhub_paths
import agent_bridge
import gateway

PYPI_JSON_URL = 'https://pypi.org/pypi/aetherhub/json'
GITHUB_LATEST_RELEASE_URL = 'https://api.github.com/repos/mingzi206-gh/AetherHub/releases/latest'
GITHUB_RELEASE_DOWNLOAD_BASE = 'https://github.com/mingzi206-gh/AetherHub/releases/download'
RELEASES_PAGE_URL = 'https://github.com/mingzi206-gh/AetherHub/releases'
DEFAULT_CACHE_TTL_SEC = 86400  # 24 hours
DEFAULT_FETCH_TIMEOUT_SEC = 3.0
MAX_PORTABLE_ARCHIVE_BYTES = 150 * 1024 * 1024  # 150 MB safety cap for Lite/Headless overlay

PORTABLE_PRESERVE_TOP_NAMES = frozenset({
    'private',
    'config.json',
    'logs',
    'runtime',
    '.venv',
    '.git',
    'models',
    'cache',
    'launch_aetherhub.pyw',
})

_SEMVER_RE = re.compile(r'^v?(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:([a-zA-Z]+)(\d*))?$')
_PEP503_SEP_RE = re.compile(r'[-_.]+')
_REQ_NAME_RE = re.compile(r'^\s*([A-Za-z0-9][A-Za-z0-9._-]*)')
_SHA256_LINE_RE = re.compile(r'^\s*([0-9a-fA-F]{64})\s+[* ]?(.+?)\s*$')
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
        'can_one_click_update': bool(not disabled),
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


def _is_git_worktree_dirty(code_root: Path) -> tuple[bool, str]:
    """Check whether a Git checkout has uncommitted or untracked changes (fail-closed)."""
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0
    try:
        proc = subprocess.run(
            ['git', '-C', str(code_root), 'status', '--porcelain'],
            capture_output=True,
            text=True,
            encoding='utf8',
            errors='replace',
            timeout=10,
            check=False,
            creationflags=flags,
        )
    except Exception as exc:
        return True, f'git status error: {exc}'
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or '').strip()
        return True, detail or f'git status exited {proc.returncode}'
    dirty_text = (proc.stdout or '').strip()
    if dirty_text:
        return True, dirty_text
    return False, ''


def _parse_sha256sums(text: str) -> dict[str, str]:
    """Parse standard sha256sum output into `{basename: lowercase_hex_digest}`."""
    result: dict[str, str] = {}
    for line in str(text or '').splitlines():
        m = _SHA256_LINE_RE.match(line)
        if not m:
            continue
        digest = m.group(1).lower()
        raw_name = m.group(2).strip().replace('\\', '/')
        base = raw_name.rsplit('/', 1)[-1]
        if base:
            result[base] = digest
    return result


def _extract_pyproject_dep_names(raw: bytes) -> set[str]:
    """Extract normalized PEP 503 base dependency names from pyproject.toml bytes."""
    data = tomllib.loads(raw.decode('utf-8'))
    deps = (data.get('project') or {}).get('dependencies') or []
    names: set[str] = set()
    for item in deps:
        if not isinstance(item, str):
            continue
        m = _REQ_NAME_RE.match(item)
        if m:
            names.add(_PEP503_SEP_RE.sub('-', m.group(1).lower()))
    return names


def _normalize_archive_relpath(raw_name: str) -> list[str]:
    """Validate and split an archive member path, rejecting absolute paths, drive letters, and traversal."""
    if not isinstance(raw_name, str) or '\x00' in raw_name:
        raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: invalid path {raw_name!r}')
    cleaned = raw_name.replace('\\', '/')
    if cleaned.startswith('/'):
        raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: absolute path {raw_name!r}')
    while cleaned.startswith('./'):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip('/')
    if not cleaned or cleaned == '.':
        return []
    if PureWindowsPath(cleaned).drive:
        raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: drive path {raw_name!r}')
    parts = [p for p in cleaned.split('/') if p != '']
    if parts and ':' in parts[0]:
        raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: drive-like prefix {raw_name!r}')
    for part in parts:
        if part in {'.', '..'}:
            raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: path traversal {raw_name!r}')
    return parts


def _detect_common_top_dir(file_parts: list[list[str]]) -> str | None:
    """Return shared single wrapper directory if every file resides under `<top>/...`."""
    if not file_parts:
        return None
    if any(len(parts) < 2 for parts in file_parts):
        return None
    first = file_parts[0][0]
    if all(parts[0] == first for parts in file_parts):
        return first
    return None


def _validate_archive_and_deps(archive_path: Path, kind: str, current_code_root: Path) -> str | None:
    """Verify every archive member against ZipSlip/symlinks and check pyproject.toml dependency compatibility."""
    file_parts: list[list[str]] = []
    entries_by_parts: dict[tuple[str, ...], object] = {}

    if kind == 'zip':
        with zipfile.ZipFile(archive_path, 'r') as zf:
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: symlink not allowed ({info.filename})')
                parts = _normalize_archive_relpath(info.filename)
                if info.is_dir() or not parts:
                    continue
                file_parts.append(parts)
                entries_by_parts[tuple(parts)] = info
            strip_prefix = _detect_common_top_dir(file_parts)
            target_key = (strip_prefix, 'pyproject.toml') if strip_prefix else ('pyproject.toml',)
            new_pyproject = zf.read(entries_by_parts[target_key]) if target_key in entries_by_parts else None
    elif kind == 'tar.gz':
        with tarfile.open(archive_path, 'r:gz') as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: special file not allowed ({member.name})')
                parts = _normalize_archive_relpath(member.name)
                if member.isdir() or not parts:
                    continue
                if not member.isfile():
                    raise RuntimeError(f'UNSAFE_ARCHIVE_ENTRY: unsupported member type ({member.name})')
                file_parts.append(parts)
                entries_by_parts[tuple(parts)] = member
            strip_prefix = _detect_common_top_dir(file_parts)
            target_key = (strip_prefix, 'pyproject.toml') if strip_prefix else ('pyproject.toml',)
            new_pyproject = None
            if target_key in entries_by_parts:
                extracted = tf.extractfile(entries_by_parts[target_key])
                if extracted is not None:
                    new_pyproject = extracted.read()
    else:
        raise RuntimeError(f'UNSUPPORTED_ARCHIVE_KIND: {kind}')

    if not file_parts:
        raise RuntimeError('EMPTY_ARCHIVE: release archive contains no files')

    cur_pyproject_path = Path(current_code_root) / 'pyproject.toml'
    if new_pyproject is not None and cur_pyproject_path.is_file():
        cur_deps = _extract_pyproject_dep_names(cur_pyproject_path.read_bytes())
        new_deps = _extract_pyproject_dep_names(new_pyproject)
        added = sorted(new_deps - cur_deps)
        if added:
            raise RuntimeError(f'NEW_DEPENDENCIES_REQUIRED: {", ".join(added)}')

    return strip_prefix


def _default_download_file(url: str, dest: Path, *, timeout: float = 45.0) -> None:
    """Download a pinned official GitHub Release file safely with HTTPS enforcement and size cap."""
    if not str(url).startswith(GITHUB_RELEASE_DOWNLOAD_BASE + '/'):
        raise RuntimeError(f'UNTRUSTED_DOWNLOAD_URL: {url}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + '.part')
    headers = {'User-Agent': f'AetherHub/{aetherhub_paths.APP_VERSION}'}
    total = 0
    try:
        with gateway.session() as client:
            with client.get(url, headers=headers, timeout=timeout, stream=True, allow_redirects=True) as resp:
                if resp.status_code != 200:
                    raise RuntimeError(f'DOWNLOAD_HTTP_{resp.status_code}: {url}')
                final_url = str(getattr(resp, 'url', '') or url)
                if not final_url.startswith('https://'):
                    raise RuntimeError(f'INSECURE_REDIRECT_URL: {final_url}')
                with part_path.open('wb') as fh:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > MAX_PORTABLE_ARCHIVE_BYTES:
                            raise RuntimeError('DOWNLOAD_TOO_LARGE')
                        fh.write(chunk)
        os.replace(part_path, dest)
    finally:
        if part_path.exists():
            try:
                part_path.unlink()
            except OSError:
                pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        while True:
            buf = fh.read(131072)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _stage_portable_archive(
    data_dir: Path,
    latest_version: str,
    *,
    code_root: Path,
    platform_name: str | None = None,
    timeout: float = 45.0,
    download_fn: Callable[[str, Path], None] | None = None,
) -> tuple[Path, str, str | None]:
    """Download, SHA256-verify, and validate the official Lite/Headless archive before shutdown."""
    ver = str(latest_version or '').strip().lstrip('v')
    if parse_version(ver) is None:
        raise RuntimeError(f'INVALID_TARGET_VERSION: {latest_version!r}')
    plat = platform_name or sys.platform
    if plat == 'win32':
        asset_name = f'AetherHub-v{ver}-Windows-Lite.zip'
        kind = 'zip'
    else:
        asset_name = f'AetherHub-v{ver}-Linux-Headless.tar.gz'
        kind = 'tar.gz'

    staging_dir = Path(data_dir) / 'private' / 'staging_update' / f'v{ver}'
    staging_dir.mkdir(parents=True, exist_ok=True)
    sums_path = staging_dir / 'SHA256SUMS.txt'
    archive_path = staging_dir / asset_name

    downloader = download_fn or (lambda u, p: _default_download_file(u, p, timeout=timeout))
    sums_url = f'{GITHUB_RELEASE_DOWNLOAD_BASE}/v{ver}/SHA256SUMS.txt'
    asset_url = f'{GITHUB_RELEASE_DOWNLOAD_BASE}/v{ver}/{asset_name}'

    downloader(sums_url, sums_path)
    sums = _parse_sha256sums(sums_path.read_text(encoding='utf-8', errors='replace'))
    expected_sha = sums.get(asset_name)
    if not expected_sha:
        raise RuntimeError(f'SHA256_MISSING: {asset_name} not listed in SHA256SUMS.txt')

    downloader(asset_url, archive_path)
    actual_sha = _sha256_file(archive_path)
    if not hmac.compare_digest(actual_sha, expected_sha):
        try:
            archive_path.unlink()
        except OSError:
            pass
        raise RuntimeError(f'SHA256_MISMATCH: expected {expected_sha[:12]}..., got {actual_sha[:12]}...')

    strip_prefix = _validate_archive_and_deps(archive_path, kind, code_root)
    return archive_path, kind, strip_prefix


def _is_current_process_headless(argv: list[str] | None = None, *, platform_name: str | None = None, env: dict | None = None) -> bool:
    tokens = list(sys.argv[1:] if argv is None else argv)
    for tok in tokens:
        if tok in {'serve', '--headless', '--no-open'}:
            return True
    plat = platform_name or sys.platform
    env_map = os.environ if env is None else env
    if plat not in {'win32', 'darwin'} and not (env_map.get('DISPLAY') or env_map.get('WAYLAND_DISPLAY')):
        return True
    return False


def _console_python_exe(executable: str) -> str:
    exe_path = Path(executable)
    if exe_path.name.lower() == 'pythonw.exe':
        sib = exe_path.with_name('python.exe')
        if sib.is_file():
            return str(sib)
    return str(executable)


def _gui_python_exe(executable: str, *, headless: bool, platform_name: str | None = None) -> str:
    plat = platform_name or sys.platform
    if plat == 'win32' and not headless:
        exe_path = Path(executable)
        sib = exe_path.with_name('pythonw.exe')
        if sib.is_file():
            return str(sib)
    return str(executable)


def _build_relaunch_spec(
    install_mode: str,
    *,
    data_dir: Path,
    code_root: Path,
    executable: str,
    config: dict | None,
    which_fn: Callable[[str], str | None],
    headless: bool,
    platform_name: str | None = None,
) -> tuple[list[str], str, str]:
    """Return `(relaunch_argv, relaunch_cwd, fallback_bin_name)` preserving mode, home, and port."""
    plat = platform_name or sys.platform
    subcmd = 'serve' if headless else 'up'
    port = int((config or {}).get('port') or 18090)
    host = str((config or {}).get('host') or '127.0.0.1').strip() or '127.0.0.1'
    common_flags = [subcmd, '--home', str(data_dir), '--port', str(port)]
    if headless and host != '127.0.0.1':
        common_flags.extend(['--host', host])

    gui_py = _gui_python_exe(executable, headless=headless, platform_name=plat)
    if install_mode == 'uvx':
        uvx_bin = which_fn('uvx') or 'uvx'
        return ([uvx_bin, '--refresh', 'aetherhub', *common_flags], str(data_dir), '')
    if install_mode == 'uv_tool':
        return ([gui_py, '-m', 'desktop', *common_flags], str(data_dir), 'aetherhub')
    if install_mode == 'pip':
        return ([gui_py, '-m', 'desktop', *common_flags], str(data_dir), '')
    if install_mode == 'git_checkout':
        return ([gui_py, str(Path(code_root) / 'desktop.py'), *common_flags], str(code_root), '')
    # portable_zip
    portable_pyw = Path(code_root) / 'runtime' / 'pythonw.exe'
    portable_launch = Path(code_root) / 'launch.py'
    if plat == 'win32' and not headless and portable_pyw.is_file() and portable_launch.is_file():
        return ([str(portable_pyw), '-B', '-X', 'utf8', str(portable_launch), *common_flags], str(code_root), '')
    entry = portable_launch if portable_launch.is_file() else (Path(code_root) / 'desktop.py')
    return ([gui_py, '-B', '-X', 'utf8', str(entry), *common_flags], str(code_root), '')


def _write_detached_updater_script(
    data_dir: Path,
    payload: dict,
) -> Path:
    """Write a self-deleting pure-stdlib detached updater script to `<data_dir>/logs/`."""
    log_dir = Path(data_dir) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    parent_pid = int(payload.get('parent_pid') or 0)
    stamp = int(time.time() * 1000)
    script_path = log_dir / f'aetherhub_updater_{parent_pid}_{stamp}.py'
    cfg_json = json.dumps(payload, ensure_ascii=False)

    script_body = f'''"""Detached self-deleting AetherHub updater helper."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import zipfile

CFG = json.loads({cfg_json!r})
_FLAGS = (
    getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
    | getattr(subprocess, 'DETACHED_PROCESS', 0)
    | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
) if os.name == 'nt' else 0
_NO_WIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0


def _log(msg: str) -> None:
    try:
        lp = Path(CFG['log_path'])
        lp.parent.mkdir(parents=True, exist_ok=True)
        ts = time.strftime('%Y-%m-%d %H:%M:%S')
        with lp.open('a', encoding='utf-8') as fh:
            fh.write(f'[{{ts}}] {{msg}}\\n')
    except Exception:
        pass


def _wait_for_parent(pid: int, timeout_sec: float = 20.0) -> None:
    if pid <= 0 or pid == os.getpid():
        return
    if os.name == 'nt':
        try:
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            k32.WaitForSingleObject.restype = ctypes.c_uint32
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.c_int
            handle = k32.OpenProcess(0x00100000, False, pid)
            if handle:
                try:
                    k32.WaitForSingleObject(handle, int(timeout_sec * 1000))
                finally:
                    k32.CloseHandle(handle)
        except Exception:
            time.sleep(1.5)
    else:
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            try:
                os.kill(pid, 0)
            except OSError:
                break
            time.sleep(0.2)
    time.sleep(0.4)


def _normalize_parts(raw_name: str) -> list[str]:
    cleaned = str(raw_name or '').replace('\\\\', '/')
    if '\\x00' in cleaned or cleaned.startswith('/'):
        raise RuntimeError(f'Unsafe archive path: {{raw_name!r}}')
    while cleaned.startswith('./'):
        cleaned = cleaned[2:]
    cleaned = cleaned.rstrip('/')
    if not cleaned or cleaned == '.':
        return []
    if PureWindowsPath(cleaned).drive:
        raise RuntimeError(f'Unsafe archive drive path: {{raw_name!r}}')
    parts = [p for p in cleaned.split('/') if p != '']
    if parts and ':' in parts[0]:
        raise RuntimeError(f'Unsafe archive prefix: {{raw_name!r}}')
    for p in parts:
        if p in {{'.', '..'}}:
            raise RuntimeError(f'Unsafe archive traversal: {{raw_name!r}}')
    return parts


def _apply_portable_overlay() -> None:
    archive = Path(CFG['portable_archive'])
    kind = str(CFG.get('portable_kind') or 'zip')
    strip_prefix = CFG.get('portable_strip_prefix') or None
    preserve = {{str(x).lower() for x in (CFG.get('preserve_top_names') or [])}}
    target_root = Path(CFG['code_root']).resolve()
    extracted_count = 0

    def _safe_write_bytes(rel_parts: list[str], data: bytes) -> None:
        nonlocal extracted_count
        if strip_prefix and rel_parts and rel_parts[0] == strip_prefix:
            rel_parts = rel_parts[1:]
        if not rel_parts:
            return
        if rel_parts[0].lower() in preserve:
            return
        dest = (target_root.joinpath(*rel_parts)).resolve()
        try:
            dest.relative_to(target_root)
        except ValueError:
            raise RuntimeError(f'Archive path escaped root: {{rel_parts!r}}')
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + '.upd_tmp')
        with tmp.open('wb') as out:
            out.write(data)
        os.replace(tmp, dest)
        extracted_count += 1

    if kind == 'zip':
        with zipfile.ZipFile(archive, 'r') as zf:
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise RuntimeError(f'Symlink rejected: {{info.filename}}')
                if info.is_dir():
                    continue
                parts = _normalize_parts(info.filename)
                if not parts:
                    continue
                _safe_write_bytes(parts, zf.read(info))
    elif kind == 'tar.gz':
        with tarfile.open(archive, 'r:gz') as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise RuntimeError(f'Special entry rejected: {{member.name}}')
                if member.isdir() or not member.isfile():
                    continue
                parts = _normalize_parts(member.name)
                if not parts:
                    continue
                fh = tf.extractfile(member)
                if fh is not None:
                    _safe_write_bytes(parts, fh.read())
    else:
        raise RuntimeError(f'Unsupported portable archive kind: {{kind}}')

    _log(f'Portable overlay extracted {{extracted_count}} files into {{target_root}}')
    staging_dir = CFG.get('staging_dir')
    if staging_dir:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _spawn_relaunch(argv: list[str]) -> None:
    if not argv:
        return
    final_argv = list(argv)
    fallback_bin = str(CFG.get('relaunch_fallback_bin') or '').strip()
    if final_argv and not Path(final_argv[0]).is_file() and not shutil.which(final_argv[0]):
        alt = shutil.which(fallback_bin) if fallback_bin else None
        if alt:
            sub_idx = 3 if len(final_argv) >= 3 and final_argv[1:3] == ['-m', 'desktop'] else 1
            final_argv = [alt, *final_argv[sub_idx:]]
    env = os.environ.copy()
    if CFG.get('data_dir'):
        env['AETHERHUB_HOME'] = str(CFG['data_dir'])
    kwargs = {{
        'cwd': CFG.get('relaunch_cwd') or CFG.get('data_dir') or None,
        'env': env,
        'stdin': subprocess.DEVNULL,
        'stdout': subprocess.DEVNULL,
        'stderr': subprocess.DEVNULL,
    }}
    if os.name == 'nt':
        kwargs['creationflags'] = _FLAGS
    else:
        kwargs['start_new_session'] = True
    _log(f'Relaunching: {{final_argv}}')
    subprocess.Popen(final_argv, **kwargs)


def _show_error_dialog(message: str) -> None:
    if sys.platform != 'win32':
        return
    if CFG.get('headless') or os.environ.get('AETHERHUB_UPDATER_NO_DIALOG') == '1':
        return
    try:
        ctypes.windll.user32.MessageBoxW(
            None,
            f"AetherHub 自动更新失败，已尝试恢复启动旧版本。\\n\\n{{message}}\\n\\n日志：{{CFG['log_path']}}",
            'AetherHub · 更新失败',
            16,
        )
    except Exception:
        pass


def main() -> int:
    _log(
        f"Updater started: mode={{CFG.get('install_mode')}} target=v{{CFG.get('target_version')}} "
        f"parent_pid={{CFG.get('parent_pid')}}"
    )
    _wait_for_parent(int(CFG.get('parent_pid') or 0))
    try:
        mode = str(CFG.get('install_mode') or '')
        if mode == 'portable_zip':
            _apply_portable_overlay()
        else:
            upg_argv = list(CFG.get('upgrade_argv') or [])
            if upg_argv:
                _log(f'Running upgrade command: {{upg_argv}}')
                proc = subprocess.run(
                    upg_argv,
                    cwd=CFG.get('upgrade_cwd') or None,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    errors='replace',
                    timeout=300,
                    check=False,
                    creationflags=_NO_WIN,
                )
                if proc.stdout:
                    _log('STDOUT: ' + '\\n'.join(proc.stdout.splitlines()[-20:]))
                if proc.stderr:
                    _log('STDERR: ' + '\\n'.join(proc.stderr.splitlines()[-20:]))
                if proc.returncode != 0:
                    tail = (proc.stderr or proc.stdout or '').strip().splitlines()
                    summary = tail[-1] if tail else f'exit code {{proc.returncode}}'
                    raise RuntimeError(f'Upgrade command failed ({{proc.returncode}}): {{summary}}')
        _log('Upgrade step succeeded.')
        _spawn_relaunch(list(CFG.get('relaunch_argv') or []))
        return 0
    except Exception as exc:
        _log('UPDATE FAILED: ' + str(exc))
        _log(traceback.format_exc())
        _show_error_dialog(str(exc))
        try:
            _spawn_relaunch(list(CFG.get('fallback_relaunch_argv') or []))
        except Exception as relaunch_exc:
            _log('FALLBACK RELAUNCH FAILED: ' + str(relaunch_exc))
        return 1
    finally:
        try:
            os.unlink(__file__)
        except OSError:
            pass


if __name__ == '__main__':
    raise SystemExit(main())
'''
    script_path.write_text(script_body, encoding='utf-8')
    return script_path


def start_in_app_update(
    data_dir: Path | str,
    *,
    config: dict | None = None,
    force: bool = False,
    active_work: list[str] | None = None,
    parent_pid: int | None = None,
    fetch_fn: Callable[[], tuple[str, str, str]] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    spawn_fn: Callable[[list[str]], object] | None = None,
    git_dirty_fn: Callable[[Path], tuple[bool, str]] | None = None,
    stage_portable_fn: Callable[[Path, str, Path], tuple[Path, str, str | None]] | None = None,
    code_root: Path | None = None,
    executable: str | None = None,
    current_version: str | None = None,
    platform_name: str | None = None,
    headless: bool | None = None,
    env: dict | None = None,
) -> dict:
    """Pre-flight, stage, and spawn a detached updater script for safe one-click in-app update & restart."""
    data_path = Path(data_dir).resolve()
    resolved_code = Path(code_root or aetherhub_paths.CODE_ROOT).resolve()
    exe = str(executable or sys.executable or '').strip()
    plat = platform_name or sys.platform
    which = which_fn or shutil.which

    status = check_for_updates(
        data_path,
        config=config,
        force=True,
        fetch_fn=fetch_fn,
        code_root=resolved_code,
        executable=exe,
        current_version=current_version,
        env=env,
    )

    if status.get('disabled'):
        msg = '已配置关闭更新检查（AETHERHUB_DISABLE_UPDATE_CHECK=1）。'
        return {'ok': False, 'status': 'disabled', 'message': msg, 'error': msg, 'update': status}

    if status.get('error') and not status.get('latest_version'):
        msg = f"无法检查最新版本：{status['error']}"
        return {'ok': False, 'status': 'check_failed', 'message': msg, 'error': msg, 'update': status}

    if not status.get('update_available'):
        msg = f"当前 v{status['current_version']} 已是最新版本，无需更新。"
        return {'ok': True, 'status': 'up_to_date', 'will_restart': False, 'message': msg, 'update': status}

    busy = [str(item) for item in (active_work or []) if str(item).strip()]
    if busy and not force:
        msg = '当前有正在运行的服务或云算力任务，为避免中断显存与对话，请先停止它们，或确认强制更新。'
        return {
            'ok': False,
            'status': 'busy',
            'active_work': busy,
            'message': msg,
            'error': msg,
            'update': status,
        }

    mode = status['install_mode']
    target_version = status['latest_version']
    is_headless = _is_current_process_headless(platform_name=plat, env=env) if headless is None else bool(headless)

    upgrade_argv: list[str] = []
    upgrade_cwd = str(data_path)
    portable_archive = ''
    portable_kind = ''
    portable_strip_prefix: str | None = None
    staging_dir = ''

    if mode == 'uv_tool':
        uv_bin = which('uv')
        if not uv_bin:
            msg = '未在 PATH 中找到 uv，请手动执行 `uv tool upgrade aetherhub`。'
            return {'ok': False, 'status': 'missing_tool', 'message': msg, 'error': msg, 'update': status}
        upgrade_argv = [uv_bin, 'tool', 'upgrade', 'aetherhub']
    elif mode == 'uvx':
        uvx_bin = which('uvx')
        if not uvx_bin:
            msg = '未在 PATH 中找到 uvx，请手动执行 `uvx --refresh aetherhub`。'
            return {'ok': False, 'status': 'missing_tool', 'message': msg, 'error': msg, 'update': status}
    elif mode == 'pip':
        if not exe:
            msg = '无法定位当前 Python 解释器路径，请手动执行 `pip install -U aetherhub`。'
            return {'ok': False, 'status': 'missing_tool', 'message': msg, 'error': msg, 'update': status}
        upgrade_argv = [_console_python_exe(exe), '-m', 'pip', 'install', '-U', 'aetherhub']
    elif mode == 'git_checkout':
        git_bin = which('git')
        if not git_bin:
            msg = '未在 PATH 中找到 git，请手动执行 `git pull`。'
            return {'ok': False, 'status': 'missing_tool', 'message': msg, 'error': msg, 'update': status}
        dirty_checker = git_dirty_fn or _is_git_worktree_dirty
        is_dirty, dirty_detail = dirty_checker(resolved_code)
        if is_dirty:
            msg = '检测到当前源码目录存在未提交修改，为保护你的本地改动已中止一键更新。请先提交或暂存后再试。'
            return {
                'ok': False,
                'status': 'dirty_git_worktree',
                'detail': dirty_detail,
                'message': msg,
                'error': msg,
                'update': status,
            }
        upgrade_argv = [git_bin, '-C', str(resolved_code), 'pull', '--ff-only']
        upgrade_cwd = str(resolved_code)
    else:
        # portable_zip: download + SHA256 verify + dependency diff check BEFORE exiting
        try:
            if stage_portable_fn is not None:
                arc_path, arc_kind, strip_pref = stage_portable_fn(data_path, target_version, resolved_code)
            else:
                arc_path, arc_kind, strip_pref = _stage_portable_archive(
                    data_path,
                    target_version,
                    code_root=resolved_code,
                    platform_name=plat,
                )
            portable_archive = str(arc_path)
            portable_kind = arc_kind
            portable_strip_prefix = strip_pref
            staging_dir = str(Path(arc_path).parent)
        except Exception as exc:
            err_text = str(exc)
            if err_text.startswith('NEW_DEPENDENCIES_REQUIRED:'):
                added_deps = err_text.split(':', 1)[1].strip()
                msg = (
                    f'v{target_version} 新增了底层依赖（{added_deps}），便携轻量覆写无法自动安装新依赖。'
                    '请前往 GitHub Releases 下载完整版 Standalone 压缩包并保留 private/ 与 config.json。'
                )
                return {
                    'ok': False,
                    'status': 'deps_changed',
                    'added_dependencies': [x.strip() for x in added_deps.split(',') if x.strip()],
                    'release_url': status['release_url'],
                    'message': msg,
                    'error': msg,
                    'update': status,
                }
            msg = f'便携包更新包预检失败（当前运行未受影响）：{err_text}'
            return {
                'ok': False,
                'status': 'staging_failed',
                'release_url': status['release_url'],
                'message': msg,
                'error': msg,
                'update': status,
            }

    relaunch_argv, relaunch_cwd, fallback_bin = _build_relaunch_spec(
        mode,
        data_dir=data_path,
        code_root=resolved_code,
        executable=exe,
        config=config,
        which_fn=which,
        headless=is_headless,
        platform_name=plat,
    )
    fallback_relaunch_argv = list(relaunch_argv)
    if mode == 'uvx':
        # On uvx failure, fallback to launching without --refresh
        fallback_relaunch_argv = [a for a in relaunch_argv if a != '--refresh']

    log_path = data_path / 'logs' / 'updater.log'
    pid = os.getpid() if parent_pid is None else int(parent_pid)
    script_payload = {
        'parent_pid': pid,
        'install_mode': mode,
        'target_version': target_version,
        'data_dir': str(data_path),
        'code_root': str(resolved_code),
        'upgrade_argv': upgrade_argv,
        'upgrade_cwd': upgrade_cwd,
        'portable_archive': portable_archive,
        'portable_kind': portable_kind,
        'portable_strip_prefix': portable_strip_prefix,
        'preserve_top_names': sorted(PORTABLE_PRESERVE_TOP_NAMES),
        'relaunch_argv': relaunch_argv,
        'fallback_relaunch_argv': fallback_relaunch_argv,
        'relaunch_cwd': relaunch_cwd,
        'relaunch_fallback_bin': fallback_bin,
        'headless': is_headless,
        'log_path': str(log_path),
        'staging_dir': staging_dir,
    }
    script_path = _write_detached_updater_script(data_path, script_payload)
    updater_cmd = [_console_python_exe(exe), '-B', '-X', 'utf8', str(script_path)]

    try:
        if spawn_fn is not None:
            spawn_fn(updater_cmd)
        else:
            spawn_kwargs: dict = {
                'cwd': str(data_path),
                'stdin': subprocess.DEVNULL,
                'stdout': subprocess.DEVNULL,
                'stderr': subprocess.DEVNULL,
            }
            if os.name == 'nt':
                spawn_kwargs['creationflags'] = (
                    getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
                    | getattr(subprocess, 'DETACHED_PROCESS', 0)
                    | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
                )
            else:
                spawn_kwargs['start_new_session'] = True
            subprocess.Popen(updater_cmd, **spawn_kwargs)
    except Exception as exc:
        try:
            script_path.unlink()
        except OSError:
            pass
        msg = f'无法启动后台更新器（当前运行未受影响）：{exc}'
        return {'ok': False, 'status': 'spawn_failed', 'message': msg, 'error': msg, 'update': status}

    return {
        'ok': True,
        'status': 'updating',
        'current_version': status['current_version'],
        'target_version': target_version,
        'install_mode': mode,
        'updater_script': str(script_path),
        'updater_log': str(log_path),
        'will_restart': True,
        'message': f'正在更新至 v{target_version} 并自动重启 AetherHub，请稍候…',
        'update': status,
    }


def clear_memory_cache() -> None:
    """Clear in-process memory cache (primarily for unit tests)."""
    with _CACHE_LOCK:
        _MEM_CACHE.clear()
