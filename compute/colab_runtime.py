"""Self-contained Google Colab runtime helper (eliminates mandatory external colab-replica repo).

If a legacy ``colab-replica`` directory or mocked ``settings``/``_colab_persist_drive`` modules
exist (e.g. during tests or existing local installs), they remain honored for compatibility.
Otherwise AetherHub uses this built-in portable implementation backed by ``~/.config/colab-cli``.
"""
import contextlib
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import types

import requests

ROOT = Path(__file__).resolve().parent.parent
_execution_lock = threading.RLock()


class RuntimeBusyError(RuntimeError):
    pass


class RemoteExecutionError(RuntimeError):
    """Execution was submitted; never retry it on another account automatically."""


def _default_config_dir():
    raw = os.environ.get('AETHERHUB_COLAB_CONFIG_DIR', '').strip()
    return Path(raw).expanduser() if raw else (Path.home() / '.config/colab-cli')


def _build_builtin_settings(lock_root=None):
    cfg_dir = _default_config_dir()
    discovered = []
    if cfg_dir.is_dir():
        discovered = sorted(p.name for p in cfg_dir.glob('token*.json') if p.is_file())
    if not discovered:
        discovered = ['token.account1.json']
    ns = types.SimpleNamespace(
        ROOT=Path(lock_root) if lock_root else (ROOT / 'private/colab'),
        CONFIG_DIR=cfg_dir,
        ACCOUNTS=discovered,
        DRIVE_OWNER_TOKEN=discovered[0],
        DRIVE_QUOTA_PROJECT='',
        PROXIES={},
    )
    return ns


def make_credentials_fn(settings_mod):
    def credentials(name):
        from google.auth.transport.requests import AuthorizedSession, Request
        from google.oauth2.credentials import Credentials

        proxies = dict(getattr(settings_mod, 'PROXIES', None) or {})
        transport = requests.Session()
        transport.trust_env = not bool(proxies)
        transport.proxies = dict(proxies)
        token_path = Path(settings_mod.CONFIG_DIR) / name
        creds = Credentials.from_authorized_user_file(str(token_path))
        if not creds.valid:
            creds.refresh(Request(session=transport))
        authed = AuthorizedSession(creds, auth_request=Request(session=transport))
        authed.trust_env = not bool(proxies)
        authed.proxies = dict(proxies)
        return creds, authed

    return credentials


@contextlib.contextmanager
def runtime_lock(url, lock_root=None):
    digest = hashlib.sha256(url.rstrip('/').encode()).hexdigest()[:24]
    lock_dir = (Path(lock_root) if lock_root else (ROOT / 'private/colab')) / '.runtime-locks'
    lock_dir.mkdir(parents=True, exist_ok=True)
    with _execution_lock, (lock_dir / (digest + '.lock')).open('a+b') as handle:
        handle.seek(0)
        if handle.read(1) == b'':
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeBusyError('Another local process is using this runtime') from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def idle_kernel(sess, url, token):
    response = sess.get(
        url.rstrip('/') + '/api/kernels',
        params={'colab-runtime-proxy-token': token},
        headers={'X-Colab-Runtime-Proxy-Token': token},
        timeout=30,
    )
    response.raise_for_status()
    kernels = response.json()
    if not isinstance(kernels, list):
        raise RuntimeError('Invalid kernel listing')
    if any(k.get('execution_state') != 'idle' for k in kernels):
        raise RuntimeBusyError('Existing runtime is busy; retry later')
    return kernels[0]['id'] if kernels else None


def script_code(source, filename='<remote-script>'):
    return (
        'def __colab_run_script():\n'
        '    namespace = {"__name__": "__main__", "__file__": ' + repr(filename) + '}\n'
        '    try:\n'
        '        exec(compile(' + repr(source) + ', ' + repr(filename) + ', "exec"), namespace)\n'
        '    finally:\n'
        '        namespace.clear()\n'
        'try:\n'
        '    __colab_run_script()\n'
        'finally:\n'
        '    del __colab_run_script\n'
    )


def execute_script(sess, url, token, source, timeout=1800, filename='<remote-script>', *, lock_root=None):
    from colab_cli.runtime import ColabRuntime

    with runtime_lock(url, lock_root=lock_root):
        kernel_id = idle_kernel(sess, url, token)
        runtime = ColabRuntime(url, token, kernel_id=kernel_id)
        try:
            kernel_client = runtime.kernel_client
            kernel_client.execute_interactive = functools.partial(
                kernel_client.execute_interactive, store_history=False,
            )
            outputs = runtime.execute_code(
                script_code(source, filename),
                timeout=timeout,
                output_hook=lambda out: print(out.get('text', ''), end='', flush=True)
                if out.get('output_type') == 'stream' else None,
            )
            errors = [out for out in outputs if out.get('output_type') == 'error']
            if errors:
                raise RemoteExecutionError(
                    'Remote script failed: ' + ', '.join(out.get('ename', 'Error') for out in errors)
                )
            return '\n'.join(
                ''.join(out['text']) if isinstance(out['text'], list) else out['text']
                for out in outputs if 'text' in out
            )
        except RemoteExecutionError:
            raise
        except Exception as exc:
            raise RemoteExecutionError(
                'Remote execution did not complete (' + type(exc).__name__ + '); the kernel may still be running'
            ) from exc
        finally:
            runtime.stop(shutdown_kernel=False)


def is_owned_runtime(sess, assignment):
    """Verify runtime ownership across all Colab accelerators (T4 / L4 / A100 / H100 / G4)."""
    proxy = getattr(assignment, 'runtime_proxy_info', None)
    if proxy is None or not getattr(proxy, 'url', None):
        return False
    for filename in ('ai-workbench-owner.json', 'colab-replica-owner.json', 'colab-runtime.json'):
        response = sess.get(
            proxy.url.rstrip('/') + '/api/contents/content/' + filename,
            params={'colab-runtime-proxy-token': proxy.token},
            headers={'X-Colab-Runtime-Proxy-Token': proxy.token},
            timeout=30,
        )
        try:
            if response.status_code == 200:
                data = response.json()
                content = data.get('content')
                if data.get('format') == 'base64':
                    import base64
                    content = base64.b64decode(content).decode('utf-8')
                try:
                    marker = json.loads(content) if isinstance(content, str) else content
                except (ValueError, TypeError):
                    continue
                if filename == 'ai-workbench-owner.json':
                    if isinstance(marker, dict) and marker.get('project') == 'ai-workbench':
                        return True
                elif isinstance(marker, dict) and marker.get('project') in {'ai-workbench', 'colab-replica'}:
                    return True
                elif filename == 'colab-runtime.json' and isinstance(marker, list) and marker and all(
                    isinstance(r, dict) and isinstance(r.get('pid'), int) and isinstance(r.get('starttime'), str)
                    for r in marker
                ):
                    return True
        finally:
            if hasattr(response, 'close'):
                response.close()
    return False


def resolve_colab_helpers(replica_root=None):
    """Return (settings_mod, credentials_fn, execute_script_fn, is_owned_runtime_fn).

    Uses legacy ``settings`` / ``_colab_persist_drive`` when present or mocked,
    otherwise falls back seamlessly to AetherHub's built-in portable implementation.
    """
    from compute.proxy import fix_replica_proxy

    root_path = Path(replica_root).resolve() if replica_root else None
    has_mocked = 'settings' in sys.modules and '_colab_persist_drive' in sys.modules
    has_legacy = bool(
        root_path
        and (root_path / 'settings.py').is_file()
        and (root_path / '_colab_persist_drive.py').is_file()
    )
    if has_mocked or has_legacy:
        if has_legacy and str(root_path) not in sys.path:
            sys.path.insert(0, str(root_path))
        import settings as legacy_settings
        fix_replica_proxy(legacy_settings)
        import _colab_persist_drive as legacy_drive
        legacy_owned_fn = getattr(legacy_drive, 'is_owned_runtime', None)
        if has_mocked and callable(legacy_owned_fn):
            owned_fn = legacy_owned_fn
        elif callable(legacy_owned_fn):
            def owned_fn(sess, assignment):
                return is_owned_runtime(sess, assignment) or bool(legacy_owned_fn(sess, assignment))
        else:
            owned_fn = is_owned_runtime
        return (
            legacy_settings,
            legacy_drive.credentials,
            getattr(legacy_drive, 'execute_script', execute_script),
            owned_fn,
        )

    settings_mod = _build_builtin_settings(lock_root=root_path)
    fix_replica_proxy(settings_mod)
    creds_fn = make_credentials_fn(settings_mod)

    def _exec(sess, url, token, source, timeout=1800, filename='<remote-script>'):
        return execute_script(sess, url, token, source, timeout=timeout, filename=filename, lock_root=settings_mod.ROOT)

    return settings_mod, creds_fn, _exec, is_owned_runtime
