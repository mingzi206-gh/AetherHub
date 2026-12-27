"""Comprehensive hermetic regression tests for AetherHub v0.2.7 reconciliation loop,
in-process BridgeManager, hardened Radeon Relay, 5-gate auto-requeue, stop/dismiss cleanup,
and additive MCP status alerts.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer
import requests

import app as web_app
from compute import bridge_manager
from compute import radeon as compute_radeon
from compute import radeon_apps
from compute import radeon_reconciler
from compute import radeon_webapp_bridge as bridge_mod
from gateway import Attention
from jobs import JobManager
import lifecycle_guardian
import mcp_server
import release as release_mod
import routes.context_guard as context_guard
import service_lifecycle


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def _port_open(port: int) -> bool:
    try:
        with socket.socket() as sock:
            sock.settimeout(0.25)
            return sock.connect_ex(('127.0.0.1', int(port))) == 0
    except OSError:
        return False


def _make_config(root: Path, port: int | None = None) -> dict:
    p = port or _free_port()
    cfg = {
        'host': '127.0.0.1',
        'port': p,
        'workbench_root': str(root),
        'local_ollama_url': 'http://127.0.0.1:11434',
        'local_llama_url': '',
        'local_llama_server_path': '',
        'local_engine': 'auto',
        'server': {'host': '127.0.0.1', 'port': p},
        'gateway': {'port': p},
        'radeon_auth': str(root / 'private' / 'radeon' / 'connection.json'),
    }
    (root / 'private').mkdir(parents=True, exist_ok=True)
    (root / 'config.json').write_text(
        json.dumps({'host': '127.0.0.1', 'port': p, 'server': cfg['server'], 'gateway': cfg['gateway']}, ensure_ascii=False),
        encoding='utf8',
    )
    return cfg


class _FakeClock:
    def __init__(self, start: float = 1000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += float(delta)
        return self.now


class _FakeWS:
    def __init__(self, messages=None):
        self.closed = False
        self.sent = []
        self._messages = list(messages or [])

    async def send_json(self, payload):
        self.sent.append(payload)

    async def receive(self):
        if self._messages:
            return self._messages.pop(0)
        await asyncio.sleep(3600)

    async def close(self):
        self.closed = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._messages:
            raise StopAsyncIteration
        return self._messages.pop(0)


class _FakeAioResp:
    def __init__(self, status: int = 200, json_data=None):
        self.status = status
        self._json = json_data or {}

    async def json(self):
        return self._json

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeAioSession:
    def __init__(self, *, post_resp=None, get_resps=None, ws=None):
        self.post_resp = post_resp or _FakeAioResp(200, {'name': 'term-1'})
        self.get_resps = list(get_resps or [])
        self.ws = ws or _FakeWS()
        self.ws_connect_kwargs = None
        self.get_urls = []
        self.closed = False

    def post(self, url, **kwargs):
        return self.post_resp

    def get(self, url, **kwargs):
        self.get_urls.append(url)
        if self.get_resps:
            return self.get_resps.pop(0)
        return _FakeAioResp(404)

    def delete(self, url, **kwargs):
        return _FakeAioResp(204)

    async def ws_connect(self, url, **kwargs):
        self.ws_connect_kwargs = {'url': url, **kwargs}
        return self.ws

    async def close(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close()
        return False


class _FakeReqResp:
    def __init__(self, status_code: int = 200, json_data=None):
        self.status_code = status_code
        self._json = json_data
        self.ok = 200 <= status_code < 300
        self.content = json.dumps(json_data).encode('utf8') if json_data is not None else b''

    def json(self):
        return self._json


class _FakeDelivery:
    def __init__(self, *, settings=None, services=None, last_manual_stop_at: float = 0.0):
        self.lock = threading.RLock()
        self._settings = context_guard.normalize_gateway_settings(settings or {})
        self.data = {
            'services': dict(services or {}),
            'batches': {},
            'aliases': {},
            'gateway_settings': dict(self._settings),
        }
        self.last_manual_stop_at = float(last_manual_stop_at)
        self.events: list[tuple] = []

    def gateway_settings_snapshot(self) -> dict:
        return dict(self._settings)

    def set_settings(self, patch_dict: dict) -> None:
        self._settings = context_guard.normalize_gateway_settings({**self._settings, **patch_dict})
        self.data['gateway_settings'] = dict(self._settings)

    def find_service_row(self, sid: str):
        svc = self.data['services'].get(sid) or {}
        if svc.get('kind') == 'webapp':
            return {'machine': 'radeon', 'model': svc.get('preset_id', 'radeon-pih3')}
        sel = svc.get('selection') or {}
        return {'machine': 'radeon', 'model': sel.get('model') or svc.get('model'), 'context': sel.get('context', 32768)}

    def dismiss_service(self, sid: str, *, manual: bool = True):
        self.events.append(('dismiss', sid, manual))
        if sid in self.data['services']:
            self.data['services'][sid]['status'] = 'stopped'
        if manual:
            self.last_manual_stop_at = time.time()
        return {'dismissed': True}

    def submit(self, payload: dict):
        self.events.append(('submit', payload))
        return {'batch_id': 'b-requeue-1'}


class _FakeManager:
    def __init__(self, *, blocked: bool = False, recent_jobs=None):
        self._blocked = blocked
        self._recent = list(recent_jobs or [])

    def recent(self):
        return list(self._recent)

    def blocks(self, resources):
        return self._blocked


class _FakeMetrics:
    def __init__(self, services_map=None):
        self._map = dict(services_map or {})

    def snapshot(self):
        return {'services': dict(self._map)}


class BridgeManagerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = _make_config(self.root)
        self.mgr = bridge_manager.BridgeManager(self.cfg, root=self.root)
        self._prev_active = bridge_manager.get_active_bridge_manager()

    def tearDown(self):
        bridge_manager.set_active_bridge_manager(self._prev_active)
        self.mgr.stop_all(shutdown_timeout=2.0)
        self._tmp.cleanup()

    def test_in_process_tcpsite_health_and_clean_stop_without_killing_self(self):
        port = _free_port()
        spec = {
            'service_id': 'svc-radeon-lang-1',
            'slug': 'radeon-qwen38',
            'local_port': port,
            'remote_port': 18081,
            'remote_script': '/workspace/radeon-qwen38/terminal-relay.py',
            'bridge_base': f'http://127.0.0.1:{port}',
        }
        info = self.mgr.ensure_radeon_bridge(self.cfg, spec)
        self.assertTrue(info['in_process'])
        self.assertFalse(info['adopted'])
        self.assertEqual(info['bridge_pid'], os.getpid())
        self.assertTrue(self.mgr.is_in_process_port(port))

        # Must NEVER write app.py's own PID into bridge.pid
        pid_file = Path(info['bridge_pid_file'])
        self.assertFalse(pid_file.exists())

        # Health endpoint exposes mode == 'in_process' alongside backward-compat keys
        resp = requests.get(f'http://127.0.0.1:{port}/_bridge_health', timeout=3)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data['status'], 'ok')
        self.assertEqual(data['mode'], 'in_process')
        self.assertEqual(data['local_port'], port)
        self.assertEqual(data['remote_port'], 18081)
        self.assertEqual(data['pid'], os.getpid())
        self.assertIn('connected', data)
        self.assertIn('last_activity', data)
        self.assertIn('last_error', data)

        st = self.mgr.get_bridge_status(port)
        self.assertTrue(st['alive'])
        self.assertEqual(st['mode'], 'in_process')

        # Re-ensuring same spec adopts cleanly
        adopted = self.mgr.ensure_radeon_bridge(self.cfg, spec)
        self.assertTrue(adopted['adopted'])
        self.assertTrue(adopted['in_process'])

        # Stopping via service_lifecycle.stop_bridges must stop in-process bridge without killing self
        bridge_manager.set_active_bridge_manager(self.mgr)
        stop_res = service_lifecycle.stop_bridges(self.cfg, {
            'id': 'svc-radeon-lang-1',
            'kind': 'language',
            'provider': 'radeon',
            'local_port': port,
        })
        self.assertEqual(stop_res['state'], 'stopped')
        self.assertEqual(stop_res['mode'], 'in_process')
        self.assertFalse(self.mgr.is_in_process_port(port))
        self.assertFalse(_port_open(port))
        self.assertEqual(self.mgr.get_bridge_status(port)['mode'], 'stopped')

        # Even if a stale bridge.pid accidentally contains os.getpid(), _safe_stop_local never kills self
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(os.getpid()), encoding='utf8')
        safe_res = service_lifecycle._safe_stop_local(pid_file, radeon_apps.BRIDGE_SCRIPT)
        self.assertEqual(safe_res['state'], 'already_stopped')

    def test_reconcile_bridges_heals_radeon_language_and_webapp_from_disk_state(self):
        lang_port = _free_port()
        app_port = _free_port()
        conn_dir = self.root / 'private' / 'language-options'
        conn_dir.mkdir(parents=True, exist_ok=True)
        conn_file = conn_dir / 'radeon-qwen-32k.json'
        conn_file.write_text(json.dumps({
            'base_url': f'http://127.0.0.1:{lang_port}/v1',
            'remote_port': 18081,
            'local_port': lang_port,
            'remote_root': '/workspace/radeon-qwen',
            'remote_script': '/workspace/radeon-qwen/terminal-relay.py',
            'slug': 'radeon-qwen',
        }), encoding='utf8')

        services = {
            'svc-lang': {
                'id': 'svc-lang',
                'kind': 'language',
                'machine': 'radeon',
                'status': 'ready',
                'base_url': f'http://127.0.0.1:{lang_port}/v1',
                'remote_root': '/workspace/radeon-qwen',
                'remote_port': 18081,
                'connection_file': str(conn_file),
            },
            'svc-webapp': {
                'id': 'svc-webapp',
                'kind': 'webapp',
                'machine': 'radeon',
                'status': 'ready',
                'local_port': app_port,
                'remote_port': 7860,
                'remote_root': '/workspace/radeon-pih3',
                'bridge_base': f'http://127.0.0.1:{app_port}',
                'ui_url': f'http://127.0.0.1:{app_port}',
            },
            'svc-reclaimed': {
                'id': 'svc-reclaimed',
                'kind': 'language',
                'machine': 'radeon',
                'status': 'ready',
                'remote_status': 'reclaimed',
                'local_port': _free_port(),
                'remote_port': 18081,
                'remote_root': '/workspace/radeon-dead',
            },
        }

        # Simulate freshly booted container where time.monotonic() < 30s
        with patch.object(bridge_manager.time, 'monotonic', return_value=5.0):
            res = self.mgr.reconcile_bridges(services)

        self.assertEqual(res['svc-lang']['action'], 'healed')
        self.assertEqual(res['svc-lang']['local_port'], lang_port)
        self.assertEqual(res['svc-webapp']['action'], 'healed')
        self.assertEqual(res['svc-webapp']['local_port'], app_port)
        self.assertEqual(res['svc-reclaimed']['action'], 'skipped')

        for p in (lang_port, app_port):
            r = requests.get(f'http://127.0.0.1:{p}/_bridge_health', timeout=3)
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.json()['mode'], 'in_process')

        # Second pass reports 'alive'
        res2 = self.mgr.reconcile_bridges(services)
        self.assertEqual(res2['svc-lang']['action'], 'alive')
        self.assertEqual(res2['svc-webapp']['action'], 'alive')

    def test_cleanup_stale_pid_files(self):
        wb_dead = self.root / 'private' / 'webapps' / 'dead-app' / 'bridge.pid'
        wb_self = self.root / 'private' / 'webapps' / 'self-app' / 'bridge.pid'
        wb_junk = self.root / 'private' / 'webapps' / 'junk-app' / 'bridge.pid'
        lang_other = self.root / 'private' / 'language-options' / 'radeon' / 'bridge.pid'
        lang_live = self.root / 'private' / 'language-options' / 'modelscope' / 'bridge.pid'
        for p in (wb_dead, wb_self, wb_junk, lang_other, lang_live):
            p.parent.mkdir(parents=True, exist_ok=True)

        wb_dead.write_text('99999991', encoding='utf8')
        wb_self.write_text(str(os.getpid()), encoding='utf8')
        wb_junk.write_text('not-a-pid', encoding='utf8')
        lang_other.write_text('424242', encoding='utf8')
        lang_live.write_text('515151', encoding='utf8')

        import psutil

        def _fake_process(pid):
            if pid == 99999991:
                raise psutil.NoSuchProcess(pid)
            proc = MagicMock()
            if pid == 424242:
                proc.cmdline.return_value = ['python', 'unrelated_daemon.py']
            elif pid == 515151:
                proc.cmdline.return_value = ['python', '/opt/aetherhub/radeon_webapp_bridge.py', '--local-port', '18081']
            return proc

        with patch('psutil.Process', side_effect=_fake_process):
            removed = self.mgr.cleanup_stale_pid_files()

        self.assertEqual(removed, 4)
        self.assertFalse(wb_dead.exists())
        self.assertFalse(wb_self.exists())
        self.assertFalse(wb_junk.exists())
        self.assertFalse(lang_other.exists())
        self.assertTrue(lang_live.exists())

    def test_ping_active_radeon_keepalive_dispatches_and_throttles_even_at_low_monotonic(self):
        port = _free_port()
        ping_calls = []

        class _FakeRelay:
            remote_port = 18081
            ws = None
            last_activity = 0.0
            last_error = ''

            async def ping_jupyter_http(self):
                ping_calls.append(1)
                return True

            async def close(self):
                return None

        spec = {
            'service_id': 'svc-ka',
            'slug': 'radeon-ka',
            'local_port': port,
            'remote_port': 18081,
            'remote_script': '/workspace/radeon-ka/terminal-relay.py',
            'bridge_base': f'http://127.0.0.1:{port}',
        }
        self.mgr.ensure_radeon_bridge(self.cfg, spec, relay_factory=_FakeRelay)

        with patch.object(bridge_manager.time, 'monotonic', return_value=12.0):
            r1 = self.mgr.ping_active_radeon_keepalive(interval_sec=240.0)
        self.assertEqual(r1, {port: True})
        self.assertEqual(len(ping_calls), 1)

        # Within 240s interval -> throttled
        with patch.object(bridge_manager.time, 'monotonic', return_value=100.0):
            r2 = self.mgr.ping_active_radeon_keepalive(interval_sec=240.0)
        self.assertEqual(r2, {})
        self.assertEqual(len(ping_calls), 1)

        # Past 240s interval -> fires again
        with patch.object(bridge_manager.time, 'monotonic', return_value=260.0):
            r3 = self.mgr.ping_active_radeon_keepalive(interval_sec=240.0)
        self.assertEqual(r3, {port: True})
        self.assertEqual(len(ping_calls), 2)


class HardenedRelayTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg_path = self.root / 'config.json'
        # Intentionally omit workbench_root from disk config.json (matching PyPI/uvx/Muse layout)
        self.cfg_path.write_text(json.dumps({'server': {'port': 18090}}), encoding='utf8')
        self.auth_path = self.root / 'private' / 'radeon' / 'connection.json'
        self.auth_path.parent.mkdir(parents=True, exist_ok=True)
        self.auth_path.write_text(json.dumps({
            'origin': 'https://jupyter.anruicloud.com',
            'base': '/user/u1/',
            'cookies': [{'name': '_xsrf', 'value': 'tok123'}, {'name': 'session', 'value': 'abc'}],
            'user_agent': 'TestUA/1.0',
        }), encoding='utf8')

    def tearDown(self):
        self._tmp.cleanup()

    def test_workbench_root_preserved_in_refresh_auth_if_needed(self):
        seen_cfgs = []

        def _fake_radeon_notebook(cfg, emit):
            seen_cfgs.append(dict(cfg))
            return MagicMock()

        with patch('compute.radeon.radeon_notebook', side_effect=_fake_radeon_notebook):
            # Case 1: reloaded from disk config.json (no workbench_root on disk)
            bridge_mod._refresh_auth_if_needed(self.cfg_path)
            # Case 2: live config dict with custom workbench_root
            custom_root = str(self.root / 'custom-data-dir')
            bridge_mod._refresh_auth_if_needed(self.cfg_path, {'workbench_root': custom_root})

        self.assertEqual(seen_cfgs[0]['workbench_root'], str(self.cfg_path.resolve().parent))
        self.assertEqual(seen_cfgs[1]['workbench_root'], custom_root)

    async def test_ws_connect_uses_heartbeat_20_and_proxy_helper_bypasses_loopback(self):
        ready_msg = MagicMock(
            type=WSMsgType.TEXT,
            data=json.dumps(['stdout', bridge_mod.PREFIX + json.dumps({'event': 'ready'}) + '\n']),
        )
        prompt_msg = MagicMock(type=WSMsgType.TEXT, data=json.dumps(['stdout', 'root@gpu:~# ']))
        fake_ws = _FakeWS([prompt_msg, ready_msg])
        fake_sess = _FakeAioSession(ws=fake_ws)

        relay = bridge_mod.Relay(
            self.auth_path,
            self.cfg_path,
            '/workspace/radeon-qwen/terminal-relay.py',
            18081,
            config={'workbench_root': str(self.root)},
        )
        with patch.object(bridge_mod, '_build_remote_client_session', return_value=fake_sess):
            await relay.connect()
            self.assertIsNotNone(fake_sess.ws_connect_kwargs)
            self.assertEqual(fake_sess.ws_connect_kwargs.get('heartbeat'), 20.0)
            await relay.close()

        # Verify proxy helper sets trust_env=True for remote hosts when proxy env set, False for loopback
        with patch.dict(os.environ, {'HTTPS_PROXY': 'http://127.0.0.1:7890'}, clear=False):
            s_remote = bridge_mod._build_remote_client_session('https://jupyter.anruicloud.com/user/u1/')
            s_local = bridge_mod._build_remote_client_session('http://127.0.0.1:18081/')
            try:
                self.assertTrue(s_remote._trust_env)
                self.assertFalse(s_local._trust_env)
            finally:
                await s_remote.close()
                await s_local.close()

    async def test_zombie_ws_closes_on_two_consecutive_timeouts_and_bounded_queue_aborts_slow_consumer(self):
        port = _free_port()
        relay = bridge_mod.Relay(
            self.auth_path,
            self.cfg_path,
            '/workspace/radeon-qwen/terminal-relay.py',
            18081,
            first_header_timeout=0.05,
            queue_maxsize=2,
        )
        fake_ws = _FakeWS()
        relay.ws = fake_ws

        async def _noop_connect():
            if relay.ws is None:
                relay.ws = _FakeWS()

        relay.connect = _noop_connect
        close_count = 0
        orig_close = relay.close

        async def _counted_close():
            nonlocal close_count
            close_count += 1
            await orig_close()

        relay.close = _counted_close

        app = bridge_mod.create_bridge_app(
            self.auth_path,
            self.cfg_path,
            '/workspace/radeon-qwen/terminal-relay.py',
            18081,
            port,
            relay_factory=lambda: relay,
            in_process=True,
        )
        server = TestServer(app, host='127.0.0.1', port=port)
        client = TestClient(server)
        await client.start_server()
        try:
            # 1st timeout -> 502, WS NOT closed yet
            r1 = await client.get('/v1/models', headers={'Host': f'127.0.0.1:{port}'})
            self.assertEqual(r1.status, 502)
            self.assertEqual(close_count, 0)
            self.assertFalse(fake_ws.closed)

            # 2nd consecutive timeout -> 502, zombie WS closed for reconnect!
            r2 = await client.get('/v1/models', headers={'Host': f'127.0.0.1:{port}'})
            self.assertEqual(r2.status, 502)
            self.assertEqual(close_count, 1)
            self.assertTrue(fake_ws.closed)

            # Bounded queue overflow aborts slow consumer cleanly with queue_overflow error packet
            q = asyncio.Queue(maxsize=2)
            relay.queues['slow-1'] = q
            overflow_lines = [
                MagicMock(
                    type=WSMsgType.TEXT,
                    data=json.dumps(['stdout', bridge_mod.PREFIX + json.dumps({'id': 'slow-1', 'event': 'data', 'data': ''}) + '\n']),
                )
                for _ in range(3)
            ]
            relay.ws = _FakeWS(overflow_lines)
            relay.buffer = ''
            await relay.read_packets()
            self.assertNotIn('slow-1', relay.queues)
            pkt = q.get_nowait()
            self.assertEqual(pkt.get('event'), 'error')
            self.assertEqual(pkt.get('reason'), 'queue_overflow')
        finally:
            await client.close()

    async def test_ping_jupyter_http_success_refresh_and_status_fallback(self):
        relay = bridge_mod.Relay(
            self.auth_path,
            self.cfg_path,
            '/workspace/radeon-qwen/terminal-relay.py',
            18081,
            config={'workbench_root': str(self.root)},
        )

        # 1) Direct 200 on api/terminals
        sess1 = _FakeAioSession(get_resps=[_FakeAioResp(200, [])])
        with patch.object(bridge_mod, '_build_remote_client_session', return_value=sess1):
            ok = await relay.ping_jupyter_http()
        self.assertTrue(ok)
        self.assertTrue(sess1.get_urls[0].endswith('/api/terminals'))
        self.assertGreater(relay.last_activity, 0.0)

        # 2) 401 on attempt 0 -> calls _refresh_auth_if_needed -> 200 on retry
        sess2a = _FakeAioSession(get_resps=[_FakeAioResp(401)])
        sess2b = _FakeAioSession(get_resps=[_FakeAioResp(200, [])])
        refresh_calls = []
        with patch.object(bridge_mod, '_build_remote_client_session', side_effect=[sess2a, sess2b]), \
                patch.object(bridge_mod, '_refresh_auth_if_needed', side_effect=lambda p, c=None: refresh_calls.append((p, c))):
            ok2 = await relay.ping_jupyter_http()
        self.assertTrue(ok2)
        self.assertEqual(len(refresh_calls), 1)

        # 3) 404 on api/terminals -> falls back to api/status -> 200
        sess3 = _FakeAioSession(get_resps=[_FakeAioResp(404), _FakeAioResp(200, {'started': 'now'})])
        with patch.object(bridge_mod, '_build_remote_client_session', return_value=sess3):
            ok3 = await relay.ping_jupyter_http()
        self.assertTrue(ok3)
        self.assertTrue(sess3.get_urls[0].endswith('/api/terminals'))
        self.assertTrue(sess3.get_urls[1].endswith('/api/status'))


class RadeonReconcilerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = _make_config(self.root)
        self.mono = _FakeClock(500.0)
        self.wall = _FakeClock(1_700_000_000.0)
        self.broadcasts: list[tuple] = []
        self.fake_bm = MagicMock()
        self.fake_bm.reconcile_bridges.return_value = {}
        self.fake_bm.ping_active_radeon_keepalive.return_value = {}
        self.fake_bm.get_bridge_status.return_value = {'alive': True, 'mode': 'in_process', 'connected': False}
        self.fake_bm.stop_bridge.return_value = True

    def tearDown(self):
        self._tmp.cleanup()

    def _radeon_service(self, sid='svc-rad-1', *, started_at='2026-01-01T00:00:00Z'):
        return {
            sid: {
                'id': sid,
                'kind': 'language',
                'title': 'Qwen3 32B',
                'machine': 'radeon',
                'status': 'ready',
                'local_port': 18081,
                'base_url': 'http://127.0.0.1:18081/v1',
                'selection': {'model': 'qwen3-32b', 'context': 32768},
                'started_at': started_at,
                'verified_at': started_at,
            }
        }

    def _failing_health(self, sid='svc-rad-1', *, failures=2, status_code=502):
        return {
            sid: {
                'ready': False,
                'label': '远端已失联 (HTTP 502)',
                'status_code': status_code,
                'consecutive_failures': failures,
                'unreachable': True,
            }
        }

    def test_60s_throttle_never_bypassed_and_strict_reclaimed_classification(self):
        probe_results = [
            {'authenticated': False, 'reason': 'network_error:ConnectTimeout', 'credits': None, 'unlimited_credits': False, 'instance': {}},
            {'authenticated': False, 'reason': 'http_500', 'credits': None, 'unlimited_credits': False, 'instance': {}},
            {'authenticated': True, 'credits': 42.5, 'unlimited_credits': False, 'instance': {'status': 'not_found', 'ready': False}},
        ]
        probe_calls = []

        def _probe(cfg):
            probe_calls.append(self.mono())
            return probe_results.pop(0)

        delivery = _FakeDelivery(services=self._radeon_service())
        reconciler = radeon_reconciler.RadeonReconciler(
            self.cfg,
            delivery,
            _FakeManager(),
            _FakeMetrics(),
            bridge_manager=self.fake_bm,
            broadcast=lambda kind, payload=None: self.broadcasts.append((kind, payload)),
            rcc_probe_fn=_probe,
            clock_mono=self.mono,
            clock_wall=self.wall,
            reconcile_interval_sec=60.0,
        )
        self.addCleanup(reconciler.shutdown)

        svcs = self._radeon_service()

        # Tick 1: network_error -> remote_status='unknown', NOT reclaimed, bridge NOT stopped
        h1 = self._failing_health()
        reconciler.tick(svcs, h1)
        self.assertEqual(len(probe_calls), 1)
        self.assertEqual(h1['svc-rad-1']['remote_status'], 'unknown')
        self.fake_bm.stop_bridge.assert_not_called()
        self.assertEqual(reconciler.alerts_snapshot(), [])

        # Repeated failing ticks within throttle/backoff window NEVER bypass throttle
        for _ in range(5):
            self.mono.advance(10.0)
            h_mid = self._failing_health(failures=5)
            reconciler.tick(svcs, h_mid)
            self.assertEqual(h_mid['svc-rad-1']['remote_status'], 'unknown')
        self.assertEqual(len(probe_calls), 1)

        # After backoff (120s for streak=1), tick probes -> http_500 -> still ignored (NOT reclaimed)
        self.mono.advance(80.0)  # total delta 130s > 120s
        h2 = self._failing_health(failures=6)
        reconciler.tick(svcs, h2)
        self.assertEqual(len(probe_calls), 2)
        self.assertEqual(h2['svc-rad-1']['remote_status'], 'unknown')
        self.fake_bm.stop_bridge.assert_not_called()
        self.assertEqual(reconciler.alerts_snapshot(), [])

        # After backoff (240s for streak=2), tick probes -> authenticated=True + status='not_found' -> RECLAIMED!
        self.mono.advance(250.0)
        h3 = self._failing_health(failures=7)
        reconciler.tick(svcs, h3)
        self.assertEqual(len(probe_calls), 3)
        self.assertEqual(h3['svc-rad-1']['remote_status'], 'reclaimed')
        self.assertFalse(h3['svc-rad-1']['bridge_alive'])
        self.assertEqual(h3['svc-rad-1']['credits_remaining'], 42.5)
        self.assertEqual(h3['svc-rad-1']['reclaim_reason'], 'not_found')
        self.assertIn('reconciled_at', h3['svc-rad-1'])

        # Local bridge stopped immediately on reclaim
        self.fake_bm.stop_bridge.assert_called_once_with(service_id='svc-rad-1', local_port=18081)

        # Alert emitted and broadcast via SSE
        alerts = reconciler.alerts_snapshot()
        self.assertEqual(len(alerts), 1)
        self.assertEqual(alerts[0]['kind'], 'radeon_reclaimed')
        self.assertEqual(alerts[0]['credits_remaining'], 42.5)
        self.assertFalse(alerts[0]['auto_requeued'])
        self.assertTrue(any(k == 'alert' and p['kind'] == 'radeon_reclaimed' for k, p in self.broadcasts))

        # Next tick 8s later: MUST NOT re-open the stopped bridge via reconcile_bridges, and preserves cached health!
        self.fake_bm.reconcile_bridges.reset_mock()
        self.mono.advance(8.0)
        h4 = self._failing_health(failures=8)
        reconciler.tick(svcs, h4)
        self.fake_bm.reconcile_bridges.assert_not_called()
        self.assertEqual(h4['svc-rad-1']['remote_status'], 'reclaimed')
        self.assertFalse(h4['svc-rad-1']['bridge_alive'])

        # LifecycleGuardian keeps state='unreachable', attaches remote_status='reclaimed', and excludes from busy_machines
        lg_info = lifecycle_guardian.service_lifecycle_info(svcs['svc-rad-1'], now=self.wall(), health_services=h4)
        self.assertEqual(lg_info['state'], 'unreachable')
        self.assertEqual(lg_info['remote_status'], 'reclaimed')

        guardian = lifecycle_guardian.LifecycleGuardian(delivery, _FakeManager(), _FakeMetrics())
        chosen = guardian._choose_available_standby([{'machine': 'radeon', 'model': 'qwen3-32b'}], h4)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen['machine'], 'radeon')

        # Re-deploying the same service_id with a new started_at clears stale reclaimed state & alerts
        self.fake_bm.reconcile_bridges.reset_mock()
        svcs_redeployed = self._radeon_service(started_at='2026-01-01T02:00:00Z')
        h5 = {'svc-rad-1': {'ready': False, 'consecutive_failures': 1, 'unreachable': False}}
        reconciler.tick(svcs_redeployed, h5)
        self.assertEqual(reconciler.alerts_snapshot(), [])
        self.fake_bm.reconcile_bridges.assert_called_once()

    def test_auto_requeue_all_five_hard_gates(self):
        reclaimed_probe = lambda _cfg: {
            'authenticated': True,
            'credits': 12.0,
            'unlimited_credits': False,
            'instance': {'status': 'not_found', 'ready': False},
        }
        svcs = self._radeon_service()

        def _run_case(*, settings=None, credits=12.0, unlimited=False, last_used_ago=60.0,
                      manual_stop_ago=None, blocked=False, recent_jobs=None):
            mono = _FakeClock(1000.0)
            wall = _FakeClock(1_700_000_000.0)
            delivery = _FakeDelivery(
                settings=settings,
                services=self._radeon_service(),
                last_manual_stop_at=(wall() - manual_stop_ago) if manual_stop_ago is not None else 0.0,
            )
            metrics_map = {} if last_used_ago is None else {'svc-rad-1': {'last_used_at': wall() - last_used_ago}}
            probe_fn = lambda _cfg: {
                'authenticated': True,
                'credits': credits,
                'unlimited_credits': unlimited,
                'instance': {'status': 'stopped', 'ready': False},
            }
            rec = radeon_reconciler.RadeonReconciler(
                self.cfg,
                delivery,
                _FakeManager(blocked=blocked, recent_jobs=recent_jobs),
                _FakeMetrics(metrics_map),
                bridge_manager=self.fake_bm,
                broadcast=lambda *a, **kw: None,
                rcc_probe_fn=probe_fn,
                clock_mono=mono,
                clock_wall=wall,
                reconcile_interval_sec=60.0,
            )
            try:
                out = rec.tick(self._radeon_service(), self._failing_health())
                return out['reconciled']['svc-rad-1'], delivery, rec
            finally:
                rec.shutdown()

        # Default: auto_requeue_radeon is False
        self.assertFalse(context_guard.DEFAULT_GATEWAY_SETTINGS['auto_requeue_radeon'])
        res_off, del_off, _ = _run_case(settings={})
        self.assertFalse(res_off['auto_requeued'])
        self.assertEqual(res_off['requeue_gate'], 'disabled')
        self.assertEqual(del_off.events, [])

        # Gate 1: blocked below credits floor (3.0 < 5.0)
        res_cred, del_cred, _ = _run_case(settings={'auto_requeue_radeon': True, 'radeon_min_credits_floor': 5.0}, credits=3.0)
        self.assertFalse(res_cred['auto_requeued'])
        self.assertEqual(res_cred['requeue_gate'], 'below_credits_floor')
        self.assertEqual(del_cred.events, [])

        # Gate 2: blocked when idle / no recent traffic (> 3600s or never used)
        res_idle1, _, _ = _run_case(settings={'auto_requeue_radeon': True}, last_used_ago=None)
        self.assertEqual(res_idle1['requeue_gate'], 'idle_no_recent_traffic')
        res_idle2, _, _ = _run_case(settings={'auto_requeue_radeon': True}, last_used_ago=4000.0)
        self.assertEqual(res_idle2['requeue_gate'], 'idle_no_recent_traffic')

        # Gate 4: blocked after recent manual stop (<= 120s) OR active stop job
        res_manual, _, _ = _run_case(settings={'auto_requeue_radeon': True}, manual_stop_ago=30.0)
        self.assertEqual(res_manual['requeue_gate'], 'suppressed_recent_manual_stop')
        res_job, _, _ = _run_case(
            settings={'auto_requeue_radeon': True},
            recent_jobs=[{'action': 'release_stop', 'state': 'running'}],
        )
        self.assertEqual(res_job['requeue_gate'], 'suppressed_active_job')

        # Gate 5 + Gate 3 (all 5 gates pass -> dismiss BEFORE submit; then cooldown & 2/6h window enforced)
        mono = _FakeClock(2000.0)
        wall = _FakeClock(1_700_000_000.0)
        delivery = _FakeDelivery(
            settings={'auto_requeue_radeon': True, 'radeon_min_credits_floor': 5.0},
            services=self._radeon_service(),
            last_manual_stop_at=wall() - 500.0,
        )
        metrics = _FakeMetrics({'svc-rad-1': {'last_used_at': wall() - 120.0}})
        rec = radeon_reconciler.RadeonReconciler(
            self.cfg,
            delivery,
            _FakeManager(),
            metrics,
            bridge_manager=self.fake_bm,
            rcc_probe_fn=reclaimed_probe,
            clock_mono=mono,
            clock_wall=wall,
            reconcile_interval_sec=60.0,
        )
        self.addCleanup(rec.shutdown)

        # 1st requeue succeeds: dismiss(manual=False) MUST precede submit!
        r1 = rec.tick(self._radeon_service(), self._failing_health())['reconciled']['svc-rad-1']
        self.assertTrue(r1['auto_requeued'])
        self.assertEqual(r1['requeue_gate'], 'requeued')
        self.assertEqual(delivery.events[0], ('dismiss', 'svc-rad-1', False))
        self.assertEqual(delivery.events[1][0], 'submit')
        self.assertEqual(delivery.events[1][1]['rows'][0]['machine'], 'radeon')
        self.assertTrue(any(a['kind'] == 'radeon_requeued' for a in rec.alerts_snapshot()))

        # 2nd attempt 120s later (< 600s cooldown) -> blocked by cooldown
        mono.advance(120.0)
        wall.advance(120.0)
        metrics._map['svc-rad-2'] = {'last_used_at': wall() - 30.0}
        r2 = rec.tick(self._radeon_service('svc-rad-2'), self._failing_health('svc-rad-2'))['reconciled']['svc-rad-2']
        self.assertFalse(r2['auto_requeued'])
        self.assertEqual(r2['requeue_gate'], 'rate_limit_cooldown')

        # 2nd requeue after >= 600s cooldown succeeds
        mono.advance(650.0)
        wall.advance(650.0)
        metrics._map['svc-rad-3'] = {'last_used_at': wall() - 30.0}
        r3 = rec.tick(self._radeon_service('svc-rad-3'), self._failing_health('svc-rad-3'))['reconciled']['svc-rad-3']
        self.assertTrue(r3['auto_requeued'])

        # 3rd attempt within 6h window (even after 700s cooldown) -> blocked by max 2/6h window
        mono.advance(700.0)
        wall.advance(700.0)
        metrics._map['svc-rad-4'] = {'last_used_at': wall() - 30.0}
        r4 = rec.tick(self._radeon_service('svc-rad-4'), self._failing_health('svc-rad-4'))['reconciled']['svc-rad-4']
        self.assertFalse(r4['auto_requeued'])
        self.assertEqual(r4['requeue_gate'], 'rate_limit_window')

    def test_lightweight_rcc_probe_hits_only_instance_and_account(self):
        called_urls = []

        class _Client:
            def get(self, url, **kwargs):
                called_urls.append(url)
                if url.endswith('/api/cli/instances/current'):
                    return _FakeReqResp(404)
                if url.endswith('/api/cli/account'):
                    return _FakeReqResp(200, {'credits': 19.5, 'unlimited_credits': False})
                raise AssertionError(f'Unexpected RCC URL: {url}')

            def close(self):
                return None

        with patch('compute.radeon_rcc.load_rcc_credential', return_value={'base_url': 'https://rcc.test', 'access_token': 'tok'}):
            res = radeon_reconciler._lightweight_rcc_probe(self.cfg, session_factory=_Client)

        self.assertTrue(res['authenticated'])
        self.assertEqual(res['credits'], 19.5)
        self.assertEqual(res['instance']['status'], 'not_found')
        self.assertEqual(len(called_urls), 2)
        self.assertTrue(all('/capabilities' not in u for u in called_urls))

    def test_auth_expired_and_server_down_classification(self):
        probes = [
            {'authenticated': False, 'reason': 'token_expired', 'credits': None, 'unlimited_credits': False, 'instance': {}},
            {'authenticated': True, 'credits': 22.0, 'unlimited_credits': False, 'instance': {'status': 'running', 'ready': True}},
        ]
        self.fake_bm.get_bridge_status.return_value = {'alive': True, 'mode': 'in_process', 'connected': True}
        rec = radeon_reconciler.RadeonReconciler(
            self.cfg,
            _FakeDelivery(services=self._radeon_service()),
            _FakeManager(),
            _FakeMetrics(),
            bridge_manager=self.fake_bm,
            broadcast=lambda kind, payload=None: self.broadcasts.append((kind, payload)),
            rcc_probe_fn=lambda _cfg: probes.pop(0),
            clock_mono=self.mono,
            clock_wall=self.wall,
            reconcile_interval_sec=60.0,
        )
        self.addCleanup(rec.shutdown)

        svcs = self._radeon_service()
        h1 = self._failing_health()
        rec.tick(svcs, h1)
        self.assertEqual(h1['svc-rad-1']['remote_status'], 'auth_expired')
        self.assertTrue(any(a['kind'] == 'radeon_auth_expired' for a in rec.alerts_snapshot()))

        self.mono.advance(65.0)
        h2 = self._failing_health(failures=3)
        rec.tick(svcs, h2)
        self.assertEqual(h2['svc-rad-1']['remote_status'], 'server_down')
        self.assertEqual(h2['svc-rad-1']['credits_remaining'], 22.0)

        # Recovery clears alerts & resets remote_status to alive
        h3 = {'svc-rad-1': {'ready': True, 'label': '在线', 'consecutive_failures': 0, 'unreachable': False}}
        rec.tick(svcs, h3)
        self.assertEqual(h3['svc-rad-1']['remote_status'], 'alive')
        self.assertEqual(rec.alerts_snapshot(), [])


class StopAndDismissIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.cfg = _make_config(self.root)
        self.mgr = bridge_manager.BridgeManager(self.cfg, root=self.root)
        self._prev_active = bridge_manager.get_active_bridge_manager()
        bridge_manager.set_active_bridge_manager(self.mgr)

    def tearDown(self):
        bridge_manager.set_active_bridge_manager(self._prev_active)
        self.mgr.stop_all(shutdown_timeout=2.0)
        self._tmp.cleanup()

    def test_stop_radeon_service_returns_already_stopped_when_remote_gpu_gone_and_cleans_bridge(self):
        port = _free_port()
        spec = {
            'service_id': 'webapp-1',
            'slug': 'radeon-pih3',
            'local_port': port,
            'remote_port': 7860,
            'remote_script': '/workspace/radeon-pih3/terminal-relay.py',
            'bridge_base': f'http://127.0.0.1:{port}',
        }
        self.mgr.ensure_radeon_bridge(self.cfg, spec)
        self.assertTrue(self.mgr.is_in_process_port(port))

        def _failing_notebook(_cfg, _emit):
            raise Attention('云端实例未运行')

        # 1) When RCC confirms not_found, stop_radeon_service returns already_stopped and stop_radeon_webapp cleans bridge
        with patch('compute.radeon_rcc.rcc_probe_account_and_instance', return_value={
            'authenticated': True,
            'instance': {'status': 'not_found', 'ready': False},
        }):
            res = radeon_apps.stop_radeon_webapp(
                self.cfg,
                {
                    'id': 'webapp-1',
                    'title': 'pi-H3',
                    'local_port': port,
                    'remote_port': 7860,
                    'remote_root': '/workspace/radeon-pih3',
                    'bridge_base': f'http://127.0.0.1:{port}',
                },
                emit=lambda _m: None,
                cancel=threading.Event(),
                radeon_notebook_fn=_failing_notebook,
            )

        self.assertEqual(res['remote']['state'], 'already_stopped')
        self.assertEqual(res['local']['state'], 'stopped')
        self.assertEqual(res['local']['mode'], 'in_process')
        self.assertFalse(self.mgr.is_in_process_port(port))
        self.assertFalse(_port_open(port))

        # 2) When RCC has a transient network error (not confirmed gone), stop_radeon_service must still raise
        with patch('compute.radeon_rcc.rcc_probe_account_and_instance', return_value={'authenticated': False, 'reason': 'network_error:Timeout'}), \
                patch.object(compute_radeon, 'radeon_status_with_refresh', side_effect=requests.ConnectionError('offline')):
            with self.assertRaises(Attention):
                compute_radeon.stop_radeon_service(
                    self.cfg,
                    {'kind': 'language', 'remote_root': '/workspace/radeon-qwen', 'remote_port': 18081},
                    emit=lambda _m: None,
                    cancel=threading.Event(),
                    radeon_notebook_fn=_failing_notebook,
                )

    def test_dismiss_service_closes_in_process_bridge_cleanly(self):
        port = _free_port()
        spec = {
            'service_id': 'svc-dismiss-1',
            'slug': 'radeon-dismiss',
            'local_port': port,
            'remote_port': 18081,
            'remote_script': '/workspace/radeon-dismiss/terminal-relay.py',
            'bridge_base': f'http://127.0.0.1:{port}',
        }
        self.mgr.ensure_radeon_bridge(self.cfg, spec)
        self.assertTrue(_port_open(port))

        jm = JobManager(self.root, self.cfg)
        delivery = release_mod.Release(jm)
        with delivery.lock:
            delivery.data['services']['svc-dismiss-1'] = {
                'id': 'svc-dismiss-1',
                'kind': 'language',
                'title': 'Qwen3',
                'machine': 'radeon',
                'status': 'ready',
                'local_port': port,
                'base_url': f'http://127.0.0.1:{port}/v1',
            }
            delivery.save()

        self.assertEqual(delivery.last_manual_stop_at, 0.0)
        delivery.dismiss_service('svc-dismiss-1', manual=True)
        self.assertGreater(delivery.last_manual_stop_at, 0.0)
        self.assertEqual(delivery.data['services']['svc-dismiss-1']['status'], 'stopped')
        self.assertFalse(self.mgr.is_in_process_port(port))
        self.assertFalse(_port_open(port))

        # manual=False dismiss (used by auto-requeue) must close bridge without updating last_manual_stop_at
        port2 = _free_port()
        self.mgr.ensure_radeon_bridge(self.cfg, {
            'service_id': 'svc-dismiss-2',
            'slug': 'radeon-dismiss-2',
            'local_port': port2,
            'remote_port': 18081,
            'remote_script': '/workspace/radeon-dismiss-2/terminal-relay.py',
            'bridge_base': f'http://127.0.0.1:{port2}',
        })
        prev_ts = delivery.last_manual_stop_at
        with delivery.lock:
            delivery.data['services']['svc-dismiss-2'] = {
                'id': 'svc-dismiss-2',
                'kind': 'language',
                'title': 'Qwen3',
                'machine': 'radeon',
                'status': 'ready',
                'local_port': port2,
                'base_url': f'http://127.0.0.1:{port2}/v1',
            }
            delivery.save()
        delivery.dismiss_service('svc-dismiss-2', manual=False)
        self.assertEqual(delivery.last_manual_stop_at, prev_ts)
        self.assertFalse(self.mgr.is_in_process_port(port2))


class McpStatusAdditiveAlertsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.port = _free_port()
        self.cfg = _make_config(self.root, self.port)

        self._svc_secret = 'sk-ah-' + 'secret-must-not-leak'
        self._gw_secret = 'sk-ah-' + 'gw-secret-must-not-leak'
        dep_path = self.root / 'private' / 'deployments.json'
        dep_path.write_text(json.dumps({
            'machines': {},
            'batches': {},
            'services': {
                'svc-rad-reclaimed': {
                    'id': 'svc-rad-reclaimed',
                    'kind': 'language',
                    'title': 'Qwen3 32B',
                    'machine': 'radeon',
                    'status': 'ready',
                    'key': 'qwen3-32b',
                    'client_model_id': 'qwen3-32b',
                    'base_url': 'http://127.0.0.1:18081/v1',
                    'api_key': self._svc_secret,
                },
            },
            'aliases': {},
            'handover_policies': {},
            'gateway_settings': {},
            'gateway_key': self._gw_secret,
        }), encoding='utf8')

        self._prev_pause = os.environ.get('AETHERHUB_PAUSE_STATUS_PROBES')
        os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = '1'
        self._ready = threading.Event()
        self._stop_event = None
        self._bg_loop = None
        self._app = None

        def _serve_thread():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._bg_loop = loop
            self._stop_event = asyncio.Event()

            async def _run():
                jm = JobManager(self.root, self.cfg)
                app = web_app.create_app(self.cfg, jm)
                self._app = app
                runner = web.AppRunner(app)
                await runner.setup()
                site = web.TCPSite(runner, '127.0.0.1', self.port)
                await site.start()
                # Inject a reclaimed alert & unhealthy status directly on the app's reconciler/state
                rec = app[web_app.RECONCILER_KEY]
                rec._emit_alert({
                    'ts': 1700000100.0,
                    'kind': 'radeon_reclaimed',
                    'service_id': 'svc-rad-reclaimed',
                    'machine': 'radeon',
                    'title': 'Qwen3 32B',
                    'message': '云端实例已消失/被回收（剩余积分 15.0）',
                    'credits_remaining': 15.0,
                    'reclaim_reason': 'not_found',
                    'auto_requeued': False,
                })
                self._ready.set()
                await self._stop_event.wait()
                await runner.cleanup()

            loop.run_until_complete(_run())
            loop.close()

        self._thread = threading.Thread(target=_serve_thread, daemon=True)
        self._thread.start()
        self.assertTrue(self._ready.wait(timeout=10))
        self.client = mcp_server.AetherHubClient(f'http://127.0.0.1:{self.port}', timeout=10.0)
        self.server = mcp_server.AetherHubMcpServer(self.client)

    async def asyncTearDown(self):
        if self._bg_loop and self._stop_event:
            self._bg_loop.call_soon_threadsafe(self._stop_event.set)
        self._thread.join(timeout=8)
        if self._prev_pause is None:
            os.environ.pop('AETHERHUB_PAUSE_STATUS_PROBES', None)
        else:
            os.environ['AETHERHUB_PAUSE_STATUS_PROBES'] = self._prev_pause
        self._tmp.cleanup()

    async def test_mcp_keeps_core_tools_and_exposes_additive_alerts_and_unhealthy_services(self):
        list_resp = await asyncio.to_thread(
            self.server.handle_message,
            {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'},
        )
        tools = list_resp['result']['tools']
        tool_names = {t['name'] for t in tools}
        self.assertEqual(len(tools), 13)
        for core_tool in (
            'aetherhub_status',
            'aetherhub_compute_status',
            'aetherhub_list_models',
            'aetherhub_inspect_and_plan',
            'aetherhub_deploy',
            'aetherhub_job_status',
            'aetherhub_stop_service',
            'aetherhub_test_tools',
            'aetherhub_infer',
            'aetherhub_auth_flow',
            'aetherhub_colab_runtimes',
            'aetherhub_cloud_task',
            'aetherhub_compute_acquire',
        ):
            self.assertIn(core_tool, tool_names)

        # Call aetherhub_status against real /api/state
        status_resp = await asyncio.to_thread(
            self.server.handle_message,
            {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/call', 'params': {'name': 'aetherhub_status', 'arguments': {}}},
        )
        raw_text = status_resp['result']['content'][0]['text']
        self.assertNotIn(self._svc_secret, raw_text)
        self.assertNotIn(self._gw_secret, raw_text)
        data = json.loads(raw_text)

        # All 9 existing top-level keys remain intact + 2 new additive keys
        for expected_key in (
            'gateway_base_url', 'active_count', 'healthy_count', 'models',
            'visual_models', 'aliases', 'gateway_settings', 'active_deployments',
            'status_probes_paused', 'alerts', 'unhealthy_services',
        ):
            self.assertIn(expected_key, data)

        self.assertEqual(len(data['alerts']), 1)
        self.assertEqual(data['alerts'][0]['kind'], 'radeon_reclaimed')
        self.assertEqual(data['alerts'][0]['credits_remaining'], 15.0)
        self.assertIsInstance(data['unhealthy_services'], dict)

        # Verify unhealthy_services extraction directly when health reports reclaimed service
        fake_client = MagicMock()
        fake_client.get.return_value = {
            'gateway': {'base_url': 'http://127.0.0.1:18090/v1', 'active_count': 1, 'healthy_count': 0},
            'release': {'batches': []},
            'health': {
                'services': {
                    'image': {'ready': False, 'label': '未连接'},
                    'svc-rad-reclaimed': {
                        'ready': False,
                        'label': '云端实例已消失/被回收（剩余积分 15.0）',
                        'remote_status': 'reclaimed',
                        'bridge_alive': False,
                        'credits_remaining': 15.0,
                        'reconciled_at': 1700000100.0,
                        'reclaim_reason': 'not_found',
                    },
                }
            },
            'alerts': [{'id': 'a1', 'kind': 'radeon_reclaimed', 'service_id': 'svc-rad-reclaimed'}],
            'status_probes_paused': False,
        }
        srv = mcp_server.AetherHubMcpServer(fake_client)
        out = srv._tool_status({})
        self.assertNotIn('image', out['unhealthy_services'])
        self.assertIn('svc-rad-reclaimed', out['unhealthy_services'])
        u = out['unhealthy_services']['svc-rad-reclaimed']
        self.assertEqual(u['remote_status'], 'reclaimed')
        self.assertFalse(u['bridge_alive'])
        self.assertEqual(u['credits_remaining'], 15.0)
        self.assertEqual(u['reclaim_reason'], 'not_found')


if __name__ == '__main__':
    unittest.main()
