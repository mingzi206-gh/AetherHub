"""Dedicated-loop in-process Radeon bridge manager and ModelScope bridge supervisor."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit

from aiohttp import web
import requests

from compute import radeon_apps
from compute import radeon_webapp_bridge
from gateway import Attention, Stopped, session

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger('aetherhub-bridge-manager')

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_MANAGER: BridgeManager | None = None
_BRIDGE_SCRIPT_NAMES = frozenset({'radeon_webapp_bridge.py', 'notebook_model_bridge.py'})
_HEAL_COOLDOWN_SEC = 30.0


def get_active_bridge_manager() -> BridgeManager | None:
    with _ACTIVE_LOCK:
        return _ACTIVE_MANAGER


def set_active_bridge_manager(mgr: BridgeManager | None) -> None:
    global _ACTIVE_MANAGER
    with _ACTIVE_LOCK:
        _ACTIVE_MANAGER = mgr


def _port_open(port: int, timeout: float = 0.35) -> bool:
    try:
        with socket.socket() as sock:
            sock.settimeout(timeout)
            return sock.connect_ex(('127.0.0.1', int(port))) == 0
    except OSError:
        return False


def _probe_bridge_health(local_port: int, timeout: float = 1.5) -> dict | None:
    url = f'http://127.0.0.1:{int(local_port)}/_bridge_health'
    with session() as client:
        try:
            resp = client.get(url, timeout=timeout, allow_redirects=False)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get('status') == 'ok':
                    return data
        except (requests.RequestException, ValueError):
            pass
    return None


def _parse_url_port(url: str | None) -> int | None:
    if not url or not isinstance(url, str):
        return None
    try:
        parsed = urlsplit(url.strip())
        if parsed.port:
            return int(parsed.port)
    except ValueError:
        return None
    return None


def _read_json_safe(path_val) -> dict:
    if not path_val:
        return {}
    try:
        p = Path(str(path_val))
        if p.is_file():
            data = json.loads(p.read_text(encoding='utf8'))
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    return {}


@dataclass
class _ManagedRadeonBridge:
    local_port: int
    remote_port: int
    remote_script: str
    slug: str
    app: web.Application
    runner: web.AppRunner
    site: web.TCPSite
    service_ids: set[str] = field(default_factory=set)


class BridgeManager:
    """Hosts in-process Radeon Relay TCPSites on a dedicated asyncio thread & supervises ModelScope bridges."""

    def __init__(self, config: dict, *, root: Path | None = None):
        self.config = dict(config or {})
        self.root = Path(root or self.config.get('workbench_root') or ROOT)
        self.config.setdefault('workbench_root', str(self.root))
        self._lock = threading.RLock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._radeon_entries: dict[int, _ManagedRadeonBridge] = {}
        self._service_port_map: dict[str, int] = {}
        self._modelscope_procs: dict[int, subprocess.Popen] = {}
        self._heal_cooldowns: dict[int, float] = {}
        self._keepalive_ts: dict[int, float] = {}

    def start(self) -> None:
        """Start the dedicated bridge asyncio event-loop thread (idempotent)."""
        with self._lock:
            if (
                self._thread is not None
                and self._thread.is_alive()
                and self._loop is not None
                and not self._loop.is_closed()
            ):
                return
            self._started.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name='aetherhub-bridge-manager',
                daemon=True,
            )
            self._thread.start()
        if not self._started.wait(timeout=10.0):
            raise RuntimeError('BridgeManager background event loop failed to start.')

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._started.set()
        try:
            loop.run_forever()
        finally:
            try:
                pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            finally:
                loop.close()

    def _submit(self, coro, timeout: float = 20.0):
        self.start()
        with self._lock:
            loop = self._loop
        if loop is None or loop.is_closed():
            coro.close()
            raise RuntimeError('BridgeManager event loop is not running.')
        fut = asyncio.run_coroutine_threadsafe(coro, loop)
        return fut.result(timeout=timeout)

    async def _close_entry(self, entry: _ManagedRadeonBridge, shutdown_timeout: float = 3.0) -> None:
        relay = entry.app.get(radeon_webapp_bridge.RELAY_KEY)
        if relay is not None and hasattr(relay, 'close'):
            try:
                await asyncio.wait_for(relay.close(), timeout=min(shutdown_timeout, 3.0))
            except Exception:
                pass
        try:
            await asyncio.wait_for(entry.site.stop(), timeout=min(shutdown_timeout, 3.0))
        except Exception:
            pass
        try:
            await asyncio.wait_for(entry.runner.cleanup(), timeout=max(shutdown_timeout, 1.0))
        except Exception:
            pass

    def stop_all(self, shutdown_timeout: float = 3.0) -> None:
        """Close all managed in-process Radeon bridges, stop supervised ModelScope bridges, and halt the loop."""
        with self._lock:
            entries = list(self._radeon_entries.values())
            self._radeon_entries.clear()
            self._service_port_map.clear()
            self._heal_cooldowns.clear()
            self._keepalive_ts.clear()
            ms_procs = list(self._modelscope_procs.values())
            self._modelscope_procs.clear()
            loop = self._loop
            thread = self._thread

        for proc in ms_procs:
            self._terminate_proc(proc, timeout=min(shutdown_timeout, 2.0))

        if loop is not None and not loop.is_closed():
            async def _shutdown_all():
                if entries:
                    await asyncio.gather(
                        *(self._close_entry(e, shutdown_timeout=shutdown_timeout) for e in entries),
                        return_exceptions=True,
                    )

            try:
                fut = asyncio.run_coroutine_threadsafe(_shutdown_all(), loop)
                fut.result(timeout=max(shutdown_timeout + 2.0, 5.0))
            except Exception:
                pass
            try:
                loop.call_soon_threadsafe(loop.stop)
            except RuntimeError:
                pass

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=max(shutdown_timeout + 1.0, 4.0))

        with self._lock:
            self._loop = None
            self._thread = None

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen | None, timeout: float = 2.0) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is not None:
                return
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
        except Exception:
            pass

    def cleanup_stale_pid_files(self) -> int:
        """Remove stale bridge.pid files whose process is dead, is self, or runs an unrelated program."""
        import psutil

        removed = 0
        candidates: list[Path] = []
        webapps_dir = self.root / 'private' / 'webapps'
        if webapps_dir.is_dir():
            candidates.extend(webapps_dir.glob('*/bridge.pid'))
        lang_dir = self.root / 'private' / 'language-options'
        if lang_dir.is_dir():
            candidates.extend(lang_dir.rglob('bridge.pid'))

        my_pid = os.getpid()
        seen: set[Path] = set()
        for pid_file in candidates:
            try:
                resolved = pid_file.resolve()
            except OSError:
                resolved = pid_file
            if resolved in seen or not pid_file.is_file():
                continue
            seen.add(resolved)
            stale = False
            try:
                raw = pid_file.read_text(encoding='utf8').strip()
                pid = int(raw)
                if pid <= 1 or pid == my_pid:
                    stale = True
                else:
                    proc = psutil.Process(pid)
                    cmd = proc.cmdline()
                    matches_bridge = any(
                        Path(arg).name.lower() in _BRIDGE_SCRIPT_NAMES
                        for arg in cmd[1:]
                        if arg and not arg.startswith('-')
                    )
                    if not matches_bridge:
                        stale = True
            except (ValueError, psutil.NoSuchProcess):
                stale = True
            except (OSError, psutil.AccessDenied):
                stale = False
            if stale:
                try:
                    pid_file.unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    pass
        return removed

    def _try_stop_legacy_bridge_on_port(self, local_port: int, pid_file: Path, log_file: Path) -> bool:
        """Cleanly terminate an older standalone radeon_webapp_bridge.py occupying local_port."""
        legacy_pid = radeon_apps.find_running_bridge_pid(local_port)
        if not legacy_pid or legacy_pid == os.getpid():
            return False
        import service_lifecycle

        temp_pid_file = pid_file
        wrote_temp = False
        if not temp_pid_file.is_file():
            try:
                temp_pid_file.parent.mkdir(parents=True, exist_ok=True)
                temp_pid_file.write_text(str(legacy_pid), encoding='utf8')
                wrote_temp = True
            except OSError:
                return False
        try:
            res = service_lifecycle.stop_local(temp_pid_file, radeon_apps.BRIDGE_SCRIPT)
            if res.get('state') in {'stopped', 'already_stopped'}:
                temp_pid_file.unlink(missing_ok=True)
                return True
        except Exception:
            if wrote_temp:
                temp_pid_file.unlink(missing_ok=True)
        return False

    def ensure_radeon_bridge(
        self,
        config: dict,
        spec: dict,
        emit=None,
        cancel=None,
        *,
        relay_factory=None,
    ) -> dict:
        """Start or reuse an in-process Radeon Relay + TCPSite on the dedicated BridgeManager event loop."""
        if cancel is not None and cancel.is_set():
            raise Stopped('已取消等待本机桥接启动。')

        cfg = dict(self.config)
        if isinstance(config, dict):
            cfg.update(config)
        cfg.setdefault('workbench_root', str(self.root))

        local_port = int(spec['local_port'])
        remote_port = int(spec['remote_port'])
        remote_script = str(spec['remote_script'])
        slug = str(spec.get('slug') or f'radeon-port-{local_port}')
        service_id = str(spec.get('service_id') or spec.get('managed_id') or '').strip() or None

        paths = radeon_apps.bridge_paths(cfg, slug)
        auth_path = Path(cfg.get('radeon_auth') or (Path(cfg['workbench_root']) / 'private/radeon/connection.json'))
        cfg_file = Path(cfg['workbench_root']) / 'config.json'
        if not cfg_file.is_file():
            cfg_file = ROOT / 'config.json'

        with self._lock:
            existing = self._radeon_entries.get(local_port)
            if (
                existing is not None
                and existing.remote_port == remote_port
                and existing.remote_script == remote_script
            ):
                if service_id:
                    existing.service_ids.add(service_id)
                    self._service_port_map[service_id] = local_port
                if emit:
                    emit(f'复用已运行的内嵌本机桥接（127.0.0.1:{local_port}）。')
                return {
                    'bridge_pid': os.getpid(),
                    'bridge_pid_file': str(paths['pid_file']),
                    'bridge_log': str(paths['log_file']),
                    'adopted': True,
                    'in_process': True,
                }
        if existing is not None:
            self.stop_bridge(local_port=local_port)

        async def _bind_site():
            bridge_app = radeon_webapp_bridge.create_bridge_app(
                auth_path,
                cfg_file,
                remote_script,
                remote_port,
                local_port,
                relay_factory=relay_factory,
                config=cfg,
                in_process=True,
            )
            runner = web.AppRunner(bridge_app, access_log=None, shutdown_timeout=3.0)
            await runner.setup()
            site = web.TCPSite(runner, '127.0.0.1', local_port)
            try:
                await site.start()
            except BaseException:
                await runner.cleanup()
                raise
            return _ManagedRadeonBridge(
                local_port=local_port,
                remote_port=remote_port,
                remote_script=remote_script,
                slug=slug,
                app=bridge_app,
                runner=runner,
                site=site,
                service_ids={service_id} if service_id else set(),
            )

        self.start()
        try:
            entry = self._submit(_bind_site(), timeout=15.0)
        except OSError as bind_err:
            health = _probe_bridge_health(local_port, timeout=2.0)
            if health is not None:
                if health.get('mode') == 'in_process':
                    if emit:
                        emit(f'复用已运行的内嵌本机桥接（127.0.0.1:{local_port}）。')
                    return {
                        'bridge_pid': int(health.get('pid') or os.getpid()),
                        'bridge_pid_file': str(paths['pid_file']),
                        'bridge_log': str(paths['log_file']),
                        'adopted': True,
                        'in_process': True,
                    }
                # Legacy standalone radeon_webapp_bridge.py holding the port: stop cleanly and replace, or adopt.
                if self._try_stop_legacy_bridge_on_port(local_port, paths['pid_file'], paths['log_file']):
                    entry = self._submit(_bind_site(), timeout=15.0)
                elif int(health.get('remote_port') or 0) == remote_port:
                    if emit:
                        emit(f'复用已运行的外部 Radeon 桥接（127.0.0.1:{local_port}）。')
                    return {
                        'bridge_pid': health.get('pid'),
                        'bridge_pid_file': str(paths['pid_file']),
                        'bridge_log': str(paths['log_file']),
                        'adopted': True,
                        'in_process': False,
                    }
                else:
                    raise Attention(f'本机桥接端口 127.0.0.1:{local_port} 已被旧桥接占用且无法替换。') from bind_err
            else:
                raise Attention(f'本机桥接端口 127.0.0.1:{local_port} 已被其他程序占用。') from bind_err

        # Never write app.py's own PID into bridge.pid; clear any stale file so stop_local never collides.
        try:
            if paths['pid_file'].is_file():
                raw_pid = paths['pid_file'].read_text(encoding='utf8').strip()
                if not raw_pid.isdigit() or int(raw_pid) == os.getpid():
                    paths['pid_file'].unlink(missing_ok=True)
        except OSError:
            pass

        with self._lock:
            self._radeon_entries[local_port] = entry
            if service_id:
                self._service_port_map[service_id] = local_port

        if emit:
            emit(f'本机内嵌 Radeon 桥接已就绪（127.0.0.1:{local_port}）。')
        return {
            'bridge_pid': os.getpid(),
            'bridge_pid_file': str(paths['pid_file']),
            'bridge_log': str(paths['log_file']),
            'adopted': False,
            'in_process': True,
        }

    def stop_bridge(self, *, service_id: str | None = None, local_port: int | None = None) -> bool:
        """Stop and unbind the managed bridge associated with service_id or local_port."""
        with self._lock:
            port = int(local_port) if local_port is not None else None
            if port is None and service_id:
                port = self._service_port_map.get(service_id)
            if service_id:
                self._service_port_map.pop(service_id, None)
            if port is None:
                return False
            for sid, mapped_port in list(self._service_port_map.items()):
                if mapped_port == port:
                    self._service_port_map.pop(sid, None)
            entry = self._radeon_entries.pop(port, None)
            ms_proc = self._modelscope_procs.pop(port, None)
            self._heal_cooldowns.pop(port, None)
            self._keepalive_ts.pop(port, None)
            loop = self._loop

        stopped = False
        if entry is not None and loop is not None and not loop.is_closed():
            try:
                fut = asyncio.run_coroutine_threadsafe(self._close_entry(entry, shutdown_timeout=3.0), loop)
                fut.result(timeout=6.0)
            except Exception:
                pass
            stopped = True
        if ms_proc is not None:
            self._terminate_proc(ms_proc, timeout=3.0)
            stopped = True
        return stopped

    def is_in_process_port(self, local_port: int) -> bool:
        with self._lock:
            return int(local_port) in self._radeon_entries

    def get_bridge_status(self, local_port: int) -> dict:
        port = int(local_port)
        with self._lock:
            entry = self._radeon_entries.get(port)
        if entry is not None:
            relay = entry.app.get(radeon_webapp_bridge.RELAY_KEY)
            connected = bool(relay and getattr(relay, 'ws', None) and not relay.ws.closed)
            return {
                'alive': True,
                'mode': 'in_process',
                'connected': connected,
                'last_activity': float(getattr(relay, 'last_activity', 0.0) or 0.0),
                'last_error': str(getattr(relay, 'last_error', '') or ''),
            }
        if _port_open(port):
            health = _probe_bridge_health(port, timeout=1.0)
            if health is not None:
                return {
                    'alive': True,
                    'mode': str(health.get('mode') or 'external'),
                    'connected': bool(health.get('connected', False)),
                    'last_activity': float(health.get('last_activity', 0.0) or 0.0),
                    'last_error': str(health.get('last_error', '') or ''),
                }
            return {
                'alive': True,
                'mode': 'external',
                'connected': True,
                'last_activity': 0.0,
                'last_error': '',
            }
        return {
            'alive': False,
            'mode': 'stopped',
            'connected': False,
            'last_activity': 0.0,
            'last_error': '',
        }

    def _resolve_radeon_bridge_spec(self, sid: str, svc: dict) -> dict | None:
        conn_data = _read_json_safe(svc.get('connection_file'))
        local_port = (
            svc.get('local_port')
            or conn_data.get('local_port')
            or _parse_url_port(svc.get('bridge_base'))
            or _parse_url_port(svc.get('ui_url'))
            or _parse_url_port(svc.get('base_url'))
            or _parse_url_port(conn_data.get('base_url'))
        )
        remote_root = str(svc.get('remote_root') or conn_data.get('remote_root') or '').strip()
        remote_port = svc.get('remote_port') or conn_data.get('remote_port')
        if remote_port is None and svc.get('kind') == 'language' and remote_root == '/workspace/radeon-qwen38':
            remote_port = 18081
        remote_script = str(
            svc.get('remote_script')
            or conn_data.get('remote_script')
            or (f"{remote_root.rstrip('/')}/terminal-relay.py" if remote_root else '')
        ).strip()
        if not local_port or not remote_port or not remote_script:
            return None
        slug = str(
            svc.get('slug')
            or conn_data.get('slug')
            or (Path(remote_root).name if remote_root else f'radeon-{local_port}')
        )
        return {
            'service_id': sid,
            'slug': slug,
            'local_port': int(local_port),
            'remote_port': int(remote_port),
            'remote_script': remote_script,
            'bridge_base': f'http://127.0.0.1:{int(local_port)}',
        }

    def _respawn_modelscope_bridge(self, sid: str, svc: dict) -> tuple[int, str, str]:
        """Respawn notebook_model_bridge.py for a ready ModelScope language service after sandbox rebuild."""
        conn_file = svc.get('connection_file')
        if not conn_file or not Path(str(conn_file)).is_file():
            sel = svc.get('selection')
            if isinstance(sel, dict):
                try:
                    import language_options
                    cand = language_options.connection_path(self.config, sel)
                    if cand.is_file():
                        conn_file = str(cand)
                except Exception:
                    pass
        if not conn_file or not Path(str(conn_file)).is_file():
            return 0, 'skipped', 'missing_connection_file'

        conn_path = Path(str(conn_file))
        conn_data = _read_json_safe(conn_path)
        local_port = int(conn_data.get('local_port') or _parse_url_port(svc.get('base_url')) or 0)
        if local_port <= 0:
            return 0, 'skipped', 'missing_local_port'

        if _port_open(local_port):
            with self._lock:
                self._service_port_map[sid] = local_port
            return local_port, 'alive', ''

        now_mono = time.monotonic()
        with self._lock:
            last_try = self._heal_cooldowns.get(local_port)
            if last_try is not None and (now_mono - last_try) < _HEAL_COOLDOWN_SEC:
                return local_port, 'skipped', 'cooldown'
            self._heal_cooldowns[local_port] = now_mono

        gw_session = Path(str(conn_data.get('gateway_session') or ''))
        if not gw_session.is_file():
            try:
                from compute import modelscope as compute_ms
                if compute_ms.has_modelscope_access_token(self.config, root=self.root):
                    compute_ms.refresh_modelscope_session_from_token(self.config, root=self.root)
            except Exception:
                pass
            if not gw_session.is_file():
                return local_port, 'skipped', 'missing_gateway_session'

        script = ROOT / 'notebook_model_bridge.py'
        folder = Path(str(conn_data.get('bridge_folder') or conn_path.parent))
        folder.mkdir(parents=True, exist_ok=True)
        log_path = folder / 'bridge.log'
        pid_path = folder / 'bridge.pid'
        kwargs = {
            'stdin': subprocess.DEVNULL,
            'cwd': str(ROOT),
        }
        if os.name == 'nt':
            kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        else:
            kwargs['start_new_session'] = True
        try:
            with log_path.open('ab') as log_f:
                proc = subprocess.Popen(
                    [sys.executable, '-B', '-X', 'utf8', str(script), str(conn_path)],
                    stdout=log_f,
                    stderr=log_f,
                    **kwargs,
                )
            pid_path.write_text(str(proc.pid), encoding='utf8')
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    return local_port, 'failed', f'bridge exited with code {proc.returncode}'
                if _port_open(local_port):
                    with self._lock:
                        self._modelscope_procs[local_port] = proc
                        self._service_port_map[sid] = local_port
                    return local_port, 'healed', ''
                time.sleep(0.15)
            self._terminate_proc(proc, timeout=1.0)
            return local_port, 'failed', 'bridge startup timeout'
        except Exception as exc:
            return local_port, 'failed', f'{type(exc).__name__}: {exc}'[:200]

    def reconcile_bridges(self, services: dict, *, emit=None) -> dict[str, dict]:
        """Ensure every ready Radeon & ModelScope service has a live local bridge (heals after sandbox rebuild)."""
        if not isinstance(services, dict) or not services:
            return {}
        results: dict[str, dict] = {}
        now_mono = time.monotonic()
        for sid, svc in list(services.items()):
            if not isinstance(svc, dict) or svc.get('status') != 'ready':
                continue
            if svc.get('remote_status') == 'reclaimed':
                results[sid] = {
                    'action': 'skipped',
                    'local_port': int(svc.get('local_port') or _parse_url_port(svc.get('base_url')) or 0),
                }
                continue
            machine = str(svc.get('machine') or '')
            kind = str(svc.get('kind') or '')

            if machine == 'radeon' and kind in {'language', 'webapp'}:
                spec = self._resolve_radeon_bridge_spec(sid, svc)
                if spec is None:
                    results[sid] = {
                        'action': 'skipped',
                        'local_port': int(svc.get('local_port') or _parse_url_port(svc.get('base_url')) or 0),
                        'error': 'missing_bridge_metadata',
                    }
                    continue
                port = spec['local_port']
                if self.is_in_process_port(port):
                    with self._lock:
                        self._service_port_map[sid] = port
                        entry = self._radeon_entries.get(port)
                        if entry is not None:
                            entry.service_ids.add(sid)
                    results[sid] = {'action': 'alive', 'local_port': port}
                    continue
                if _probe_bridge_health(port, timeout=1.5) is not None:
                    with self._lock:
                        self._service_port_map[sid] = port
                    results[sid] = {'action': 'alive', 'local_port': port}
                    continue
                with self._lock:
                    last_try = self._heal_cooldowns.get(port)
                    if last_try is not None and (now_mono - last_try) < _HEAL_COOLDOWN_SEC:
                        results[sid] = {'action': 'skipped', 'local_port': port}
                        continue
                    self._heal_cooldowns[port] = now_mono
                try:
                    self.ensure_radeon_bridge(self.config, spec, emit=emit)
                    results[sid] = {'action': 'healed', 'local_port': port}
                except Exception as exc:
                    results[sid] = {
                        'action': 'failed',
                        'local_port': port,
                        'error': f'{type(exc).__name__}: {exc}'[:200],
                    }

            elif machine in {'modelscope-nvidia', 'modelscope-amd'} and kind == 'language':
                port, action, err = self._respawn_modelscope_bridge(sid, svc)
                entry_res: dict = {'action': action, 'local_port': port}
                if err:
                    entry_res['error'] = err
                results[sid] = entry_res

        return results

    def ping_active_radeon_keepalive(self, *, interval_sec: float = 240.0) -> dict[int, bool]:
        """Run throttled Jupyter HTTP keepalive pings across active in-process Radeon Relay instances."""
        with self._lock:
            entries = list(self._radeon_entries.items())
            loop = self._loop
        if not entries or loop is None or loop.is_closed():
            return {}
        now_mono = time.monotonic()
        results: dict[int, bool] = {}
        for port, entry in entries:
            with self._lock:
                last = self._keepalive_ts.get(port)
                if last is not None and interval_sec > 0 and (now_mono - last) < interval_sec:
                    continue
                self._keepalive_ts[port] = now_mono
            relay = entry.app.get(radeon_webapp_bridge.RELAY_KEY)
            if relay is None or not hasattr(relay, 'ping_jupyter_http'):
                continue
            try:
                fut = asyncio.run_coroutine_threadsafe(relay.ping_jupyter_http(), loop)
                results[port] = bool(fut.result(timeout=25.0))
            except Exception:
                results[port] = False
        return results
