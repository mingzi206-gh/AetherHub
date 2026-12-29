"""Wave 1 tests for C1 (Colab paid circuit-breaker & lease fixes) and C2 (no personal Notebook hijacking & warm redeploy cleanup)."""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import colab_adapter
import colab_llama_worker
import colab_shutdown
from compute import colab as compute_colab
from compute import colab_apps
from compute import colab_runtime
from compute import colab_runtimes


class _FakeResponse:
    def __init__(self, status_code: int, payload=None):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f'HTTP {self.status_code}')

    def close(self):
        pass


class _FakeClock:
    def __init__(self, start: float = 1_750_000_000.0):
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += float(seconds)
        return self.now


class C1ColabKeepalivePortableAndDecoupledTests(unittest.TestCase):
    def setUp(self):
        compute_colab._LAST_KEEPALIVE_TS.clear()
        compute_colab._LAST_KERNEL_PING_TS.clear()

    def tearDown(self):
        compute_colab._LAST_KEEPALIVE_TS.clear()
        compute_colab._LAST_KERNEL_PING_TS.clear()

    def _run_snippet_with_fake_colab(
        self,
        tmp_dir: Path,
        *,
        mode: str,
        send_ka: str,
        min_ccu: float = 2.0,
        ccu_balance: float = 10.0,
        remote_root: str = '/content/ai-workbench-test',
        cf_url_content: str = '',
        assignments_present: bool = True,
    ) -> tuple[dict, dict]:
        """Run compute_colab._KEEPALIVE_SNIPPET in an isolated subprocess with fake colab_cli (no legacy colab-replica)."""
        fake_pkg_dir = tmp_dir / 'fake_site'
        colab_cli_dir = fake_pkg_dir / 'colab_cli'
        colab_cli_dir.mkdir(parents=True, exist_ok=True)
        record_file = tmp_dir / 'calls.json'
        config_dir = tmp_dir / 'colab_cfg'
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / 'token.account2.json').write_text('{}', encoding='utf8')

        # Fake colab_cli + fake google.auth/oauth2 modules so portable resolve_colab_helpers runs end-to-end
        # WITHOUT any _colab_persist_drive.py or settings.py on disk!
        (colab_cli_dir / '__init__.py').write_text('', encoding='utf8')
        (colab_cli_dir / 'client.py').write_text(
            f"""import json
from pathlib import Path
import types

RECORD_FILE = Path({str(record_file)!r})

def _record(kind, value):
    data = json.loads(RECORD_FILE.read_text(encoding='utf8')) if RECORD_FILE.exists() else {{'gets': [], 'unassigns': [], 'ccu_checks': 0}}
    if kind == 'ccu':
        data['ccu_checks'] += 1
    else:
        data[kind].append(value)
    RECORD_FILE.write_text(json.dumps(data), encoding='utf8')

class Prod:
    pass

class Client:
    def __init__(self, prod, sess):
        self.sess = sess

    def list_assignments(self):
        if not {bool(assignments_present)!r}:
            return []
        return [
            types.SimpleNamespace(
                endpoint='m-s-paid-1',
                runtime_proxy_info=types.SimpleNamespace(url='https://proxy.example/rt1', token='tok-proxy'),
            )
        ]

    def get_consumption_user_info(self):
        _record('ccu', True)
        return types.SimpleNamespace(paid_compute_units_balance={float(ccu_balance)!r})

    def unassign(self, ep):
        _record('unassigns', ep)
""",
            encoding='utf8',
        )

        # Fake google.oauth2.credentials & google.auth.transport.requests so portable make_credentials_fn works offline
        for sub in ('google', 'google/oauth2', 'google/auth', 'google/auth/transport'):
            d = fake_pkg_dir / sub
            d.mkdir(parents=True, exist_ok=True)
            (d / '__init__.py').write_text('', encoding='utf8')
        (fake_pkg_dir / 'google/oauth2/credentials.py').write_text(
            """class Credentials:
    valid = True
    @classmethod
    def from_authorized_user_file(cls, path):
        return cls()
""",
            encoding='utf8',
        )
        (fake_pkg_dir / 'google/auth/transport/requests.py').write_text(
            f"""import json
from pathlib import Path

RECORD_FILE = Path({str(record_file)!r})
CF_URL_VAL = {cf_url_content!r}

def _record_get(url):
    data = json.loads(RECORD_FILE.read_text(encoding='utf8')) if RECORD_FILE.exists() else {{'gets': [], 'unassigns': [], 'ccu_checks': 0}}
    data['gets'].append(url)
    RECORD_FILE.write_text(json.dumps(data), encoding='utf8')

class Request:
    def __init__(self, session=None):
        self.session = session

class _Resp:
    def __init__(self, code, payload=None):
        self.status_code = code
        self.ok = 200 <= code < 300
        self._payload = payload or {{}}
    def json(self):
        return self._payload

class AuthorizedSession:
    def __init__(self, creds, auth_request=None):
        self.trust_env = False
        self.proxies = {{}}
    def get(self, url, **kwargs):
        _record_get(url)
        if url.endswith('/cf_url.txt') and CF_URL_VAL:
            return _Resp(200, {{'content': CF_URL_VAL}})
        if url.endswith('/cf_url.txt'):
            return _Resp(404)
        return _Resp(200, {{'ok': True}})
""",
            encoding='utf8',
        )

        env = os.environ.copy()
        env['PYTHONPATH'] = str(fake_pkg_dir) + os.pathsep + env.get('PYTHONPATH', '')
        env['AETHERHUB_COLAB_CONFIG_DIR'] = str(config_dir)
        nonexistent_replica = tmp_dir / 'no-legacy-colab-replica'

        proc = subprocess.run(
            [
                sys.executable, '-B', '-X', 'utf8', '-c', compute_colab._KEEPALIVE_SNIPPET,
                str(nonexistent_replica), str(ROOT.resolve()),
                'token.account2.json', 'm-s-paid-1', '', mode, remote_root, str(min_ccu), send_ka,
            ],
            capture_output=True,
            text=True,
            timeout=20,
            env=env,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        out = json.loads(proc.stdout.strip().splitlines()[-1])
        calls = (
            json.loads(record_file.read_text(encoding='utf8'))
            if record_file.exists()
            else {'gets': [], 'unassigns': [], 'ccu_checks': 0}
        )
        return out, calls

    def test_portable_install_without_colab_persist_drive_runs_keepalive_and_safety_valves(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # No colab-replica directory and no _colab_persist_drive.py anywhere!
            cfg = {
                'workbench_root': str(tmp_path),
                'colab_replica_root': str(tmp_path / 'missing-colab-replica'),
                'colab_settings': {'keepalive_enabled': True, 'idle_release_sec': 3600, 'min_ccu_floor': 2.0},
            }
            services = {
                'svc-a100': {
                    'status': 'ready',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-paid-1',
                    'started_at': time.time() - 60,
                }
            }
            captured_cmds = []

            def fake_run(cmd, **kwargs):
                captured_cmds.append(list(cmd))
                return types.SimpleNamespace(returncode=0, stdout=json.dumps({'ok': True, 'endpoint': 'm-s-paid-1'}))

            with (
                mock.patch('importlib.util.find_spec', return_value=object()),
                mock.patch.object(compute_colab.subprocess, 'run', side_effect=fake_run),
            ):
                results = compute_colab.ping_paid_colab_keepalive(cfg, services, root=tmp_path)

            self.assertEqual(len(results), 1)
            self.assertTrue(results[0]['ok'])
            self.assertEqual(captured_cmds[0][0], sys.executable)
            self.assertEqual(captured_cmds[0][-1], '1')

    def test_keepalive_disabled_decouples_idle_release_ccu_floor_and_530_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            conn_file = tmp_path / 'conn.json'
            conn_file.write_text(json.dumps({'base_url': 'https://old.trycloudflare.com/v1'}), encoding='utf8')
            cfg = {
                'workbench_root': str(tmp_path),
                'colab_replica_root': str(tmp_path / 'missing-colab-replica'),
                'colab_settings': {
                    'keepalive_enabled': False,
                    'idle_release_sec': 1800,
                    'min_ccu_floor': 5.0,
                },
            }

            class _FakeDelivery:
                def __init__(self):
                    self.updated = []
                    self.dismissed = []

                def update_service_endpoint(self, sid, new_base):
                    self.updated.append((sid, new_base))
                    return True

                def dismiss_service(self, sid):
                    self.dismissed.append(sid)

            delivery = _FakeDelivery()
            now = time.time()
            services = {
                'svc-idle': {
                    'status': 'ready',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-idle',
                    'started_at': now - 3600,
                },
                'svc-530': {
                    'status': 'ready',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-530',
                    'remote_root': '/content/ai-workbench-test',
                    'connection_file': str(conn_file),
                    'started_at': now - 120,
                },
                'svc-ccu': {
                    'status': 'ready',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-ccu',
                    'started_at': now - 120,
                },
                'svc-free-t4': {
                    'status': 'ready',
                    'machine': 'colab-t4',
                    'colab_account': 'token.account1.json',
                    'colab_endpoint': 'm-s-t4',
                    'started_at': now - 7200,
                },
            }
            health = {
                'svc-530': {'ready': False, 'status_code': 530},
                'svc-free-t4': {'ready': True, 'status_code': 200},
            }
            seen_modes = {}

            def fake_run(cmd, **kwargs):
                ep = cmd[9]
                mode = cmd[11]
                send_ka = cmd[14]
                seen_modes[ep] = (mode, send_ka)
                if mode == 'unassign':
                    return types.SimpleNamespace(returncode=0, stdout=json.dumps({'ok': True, 'released': True, 'endpoint': ep}))
                if mode == 'recover_url':
                    return types.SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps({'ok': True, 'endpoint': ep, 'cf_url': 'https://healed-530.trycloudflare.com'}),
                    )
                if mode == 'ccu_check':
                    return types.SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps({'ok': True, 'released': True, 'reason': 'ccu_floor_reached', 'ccu_balance': 1.2, 'endpoint': ep}),
                    )
                raise AssertionError(f'Unexpected mode: {mode}')

            with (
                mock.patch('importlib.util.find_spec', return_value=object()),
                mock.patch.object(compute_colab.subprocess, 'run', side_effect=fake_run),
            ):
                results = compute_colab.ping_paid_colab_keepalive(
                    cfg,
                    services,
                    health_services=health,
                    delivery=delivery,
                    root=tmp_path,
                )

            self.assertEqual(seen_modes['m-s-idle'], ('unassign', '0'))
            self.assertEqual(seen_modes['m-s-530'], ('recover_url', '0'))
            self.assertEqual(seen_modes['m-s-ccu'], ('ccu_check', '0'))
            self.assertNotIn('m-s-t4', seen_modes)
            self.assertEqual(len(results), 3)
            self.assertEqual(delivery.updated, [('svc-530', 'https://healed-530.trycloudflare.com/v1')])
            self.assertEqual(
                json.loads(conn_file.read_text(encoding='utf8'))['base_url'],
                'https://healed-530.trycloudflare.com/v1',
            )
            self.assertEqual(set(delivery.dismissed), {'svc-idle', 'svc-ccu'})

    def test_unreachable_pinggy_tunnel_rotation_triggers_recover_url_without_status_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            conn_file = tmp_path / 'conn-pinggy.json'
            conn_file.write_text(
                json.dumps({'base_url': 'https://expired.run.pinggy-free.link/v1'}),
                encoding='utf8',
            )
            cfg = {
                'workbench_root': str(tmp_path),
                'colab_replica_root': str(tmp_path / 'missing-colab-replica'),
                'colab_settings': {
                    'keepalive_enabled': True,
                    'idle_release_sec': 3600,
                    'min_ccu_floor': 2.0,
                },
            }

            class _FakeDelivery:
                def __init__(self):
                    self.updated = []

                def update_service_endpoint(self, sid, new_base):
                    self.updated.append((sid, new_base))
                    return True

            delivery = _FakeDelivery()
            services = {
                'svc-pinggy': {
                    'status': 'ready',
                    'machine': 'colab-a100',
                    'colab_account': 'token.account2.json',
                    'colab_endpoint': 'm-s-pinggy',
                    'remote_root': '/content/ai-workbench-pinggy',
                    'connection_file': str(conn_file),
                    'started_at': time.time() - 120,
                },
            }
            # When Pinggy drops TCP/DNS on 60m rotation, health probe has unreachable=True and no status_code
            health = {
                'svc-pinggy': {'ready': False, 'label': '无法连接', 'consecutive_failures': 3, 'unreachable': True},
            }
            compute_colab._LAST_KEEPALIVE_TS.clear()
            compute_colab._LAST_KERNEL_PING_TS.clear()
            compute_colab._LAST_TUNNEL_HEAL_TS.clear()

            def fake_run(cmd, **kwargs):
                self.assertEqual(cmd[11], 'recover_url')
                return types.SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({
                        'ok': True,
                        'endpoint': 'm-s-pinggy',
                        'cf_url': 'https://rotated-fresh.run.pinggy-free.link',
                    }),
                )

            with (
                mock.patch('importlib.util.find_spec', return_value=object()),
                mock.patch.object(compute_colab.subprocess, 'run', side_effect=fake_run),
            ):
                results = compute_colab.ping_paid_colab_keepalive(
                    cfg,
                    services,
                    health_services=health,
                    delivery=delivery,
                    root=tmp_path,
                )

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]['mode'], 'recover_url')
            self.assertEqual(delivery.updated, [('svc-pinggy', 'https://rotated-fresh.run.pinggy-free.link/v1')])
            self.assertEqual(
                json.loads(conn_file.read_text(encoding='utf8'))['base_url'],
                'https://rotated-fresh.run.pinggy-free.link/v1',
            )

    def test_keepalive_snippet_end_to_end_skips_keepalive_when_disabled_but_enforces_ccu_and_530(self):
        # 1. ccu_check above floor with send_ka='0': checks CCU, NEVER calls keep-alive or kernels
        with tempfile.TemporaryDirectory() as tmp:
            out, calls = self._run_snippet_with_fake_colab(
                Path(tmp), mode='ccu_check', send_ka='0', min_ccu=2.0, ccu_balance=12.5
            )
            self.assertTrue(out['ok'])
            self.assertEqual(out['ccu_balance'], 12.5)
            self.assertEqual(calls['ccu_checks'], 1)
            self.assertEqual(calls['gets'], [])
            self.assertEqual(calls['unassigns'], [])

        # 2. ccu_check below floor with send_ka='0': unassigns immediately, zero keep-alive calls
        with tempfile.TemporaryDirectory() as tmp:
            out, calls = self._run_snippet_with_fake_colab(
                Path(tmp), mode='ccu_check', send_ka='0', min_ccu=5.0, ccu_balance=1.8
            )
            self.assertTrue(out['ok'])
            self.assertTrue(out['released'])
            self.assertEqual(out['reason'], 'ccu_floor_reached')
            self.assertEqual(calls['unassigns'], ['m-s-paid-1'])
            self.assertEqual(calls['gets'], [])

        # 3. recover_url with send_ka='0': reads cf_url.txt, NEVER sends /keep-alive/ or /api/kernels
        with tempfile.TemporaryDirectory() as tmp:
            out, calls = self._run_snippet_with_fake_colab(
                Path(tmp),
                mode='recover_url',
                send_ka='0',
                min_ccu=2.0,
                ccu_balance=20.0,
                cf_url_content='https://fresh-heal.trycloudflare.com',
            )
            self.assertTrue(out['ok'])
            self.assertEqual(out['cf_url'], 'https://fresh-heal.trycloudflare.com')
            self.assertEqual(len(calls['gets']), 1)
            self.assertTrue(calls['gets'][0].endswith('/cf_url.txt'))
            self.assertFalse(any('/keep-alive/' in u or '/api/kernels' in u for u in calls['gets']))


class C1ColabLeasesAndAppsTests(unittest.TestCase):
    def _make_registry(self, tmp_dir: Path, clock: _FakeClock, runtimes: list[dict], *, runner_override=None, delivery=None):
        calls = []

        def default_runner(mode, payload):
            calls.append((mode, dict(payload)))
            if runner_override is not None:
                res = runner_override(mode, payload)
                if res is not None:
                    return res
            if mode == 'scan':
                return {
                    'ok': True,
                    'accounts_scanned': sorted({r['account'] for r in runtimes}),
                    'runtimes': list(runtimes),
                    'errors': [],
                }
            if mode == 'keepalive':
                return {'ok': True, 'status': 200, 'gone': False, 'endpoint': payload.get('endpoint')}
            if mode == 'unassign':
                return {'ok': True, 'released': True, 'endpoint': payload.get('endpoint')}
            raise AssertionError(mode)

        cfg = {'workbench_root': str(tmp_dir), 'colab_settings': {'idle_release_sec': 3600}}
        reg = colab_runtimes.ColabRuntimeRegistry(
            cfg,
            root=tmp_dir,
            delivery=delivery,
            runner_fn=default_runner,
            clock_fn=clock,
        )
        return reg, calls

    def test_paid_card_gets_default_120m_hard_ttl_and_respects_explicit_value_while_t4_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            runtimes = [
                {'account': 'token.account2.json', 'endpoint': 'm-s-a100-def', 'runtime_id': 'r1', 'accelerator': 'A100', 'ccu_balance': 90.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-h100-exp', 'runtime_id': 'r2', 'accelerator': 'H100', 'ccu_balance': 90.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-g4-long', 'runtime_id': 'r3', 'accelerator': 'G4', 'ccu_balance': 90.0},
                {'account': 'token.account1.json', 'endpoint': 'm-s-free-t4', 'runtime_id': 'r4', 'accelerator': 'T4', 'ccu_balance': 0.0},
            ]
            reg, _ = self._make_registry(root, clock, runtimes)

            # 1. Paid A100 without hard_ttl_minutes gets safe default ceiling (240m)
            a1 = reg.adopt_runtime(account='account2', endpoint='m-s-a100-def')
            self.assertAlmostEqual(
                a1['lease']['hard_remaining_sec'],
                colab_runtimes.DEFAULT_PAID_HARD_TTL_MINUTES * 60.0,
                delta=2.0,
            )

            # 2. Explicit positive hard_ttl_minutes is respected
            a2 = reg.adopt_runtime(account='account2', endpoint='m-s-h100-exp', hard_ttl_minutes=45)
            self.assertAlmostEqual(a2['lease']['hard_remaining_sec'], 45 * 60.0, delta=2.0)

            # 3. Long explicit reservation (>default hard TTL) extends default hard TTL to match reservation
            a3 = reg.adopt_runtime(account='account2', endpoint='m-s-g4-long', reserve_minutes=300)
            self.assertAlmostEqual(a3['lease']['hard_remaining_sec'], 300 * 60.0, delta=2.0)

            # 4. Free T4 without hard_ttl_minutes stays uncapped by paid default
            a4 = reg.adopt_runtime(account='account1', endpoint='m-s-free-t4')
            self.assertIsNone(a4['lease']['hard_ttl_at'])

            # 5. Advancing past default hard TTL forces teardown of A100 even if a hung task stays in active_task_endpoints
            clock.advance((colab_runtimes.DEFAULT_PAID_HARD_TTL_MINUTES + 1) * 60.0)
            acts = reg.tick_leases(
                active_task_endpoints={'m-s-a100-def', 'm-s-free-t4'},
                min_tick_interval_sec=0,
            )
            self.assertTrue(
                any(a['endpoint'] == 'm-s-a100-def' and a['action'] == 'auto_unassign_hard_ttl_expired' for a in acts)
            )
            remaining_eps = {x['endpoint'] for x in reg.leases_snapshot()}
            self.assertNotIn('m-s-a100-def', remaining_eps)
            self.assertNotIn('m-s-h100-exp', remaining_eps)
            self.assertIn('m-s-free-t4', remaining_eps)

    def test_unassign_runtime_404_and_active_task_gone_atomically_prune_dead_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            runtimes = [
                {'account': 'token.account2.json', 'endpoint': 'm-s-dead-404', 'runtime_id': 'rd1', 'accelerator': 'A100', 'ccu_balance': 50.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-active-gone', 'runtime_id': 'rd2', 'accelerator': 'A100', 'ccu_balance': 50.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-net-err', 'runtime_id': 'rd3', 'accelerator': 'A100', 'ccu_balance': 50.0},
            ]

            def custom_runner(mode, payload):
                ep = payload.get('endpoint')
                if mode == 'unassign' and ep == 'm-s-dead-404':
                    return {'ok': False, 'released': False, 'status': 404, 'reason': 'HTTP 404 Not Found', 'endpoint': ep}
                if mode == 'unassign' and ep == 'm-s-net-err':
                    return {'ok': False, 'released': False, 'reason': 'Timeout', 'endpoint': ep}
                if mode == 'keepalive' and ep == 'm-s-active-gone' and clock.now > 1_750_000_100.0:
                    return {'ok': False, 'status': 404, 'gone': True, 'endpoint': ep}
                return None

            reg, calls = self._make_registry(root, clock, runtimes, runner_override=custom_runner)
            reg.adopt_runtime(account='account2', endpoint='m-s-dead-404')
            reg.adopt_runtime(account='account2', endpoint='m-s-active-gone')
            reg.adopt_runtime(account='account2', endpoint='m-s-net-err')

            # 1. Remote 404 during unassign_runtime atomically prunes dead lease (no churn penalty, no retry loop)
            res404 = reg.unassign_runtime(account='account2', endpoint='m-s-dead-404', reason='idle_timeout')
            self.assertTrue(res404['ok'])
            self.assertTrue(res404['gone'])
            self.assertTrue(res404['pruned'])
            self.assertFalse(res404['released'])
            self.assertEqual(reg.account_churn_status('account2')['cycles_30m'], 0)
            self.assertNotIn('m-s-dead-404', {x['endpoint'] for x in reg.leases_snapshot()})

            # Verify persisted file on disk also dropped m-s-dead-404
            persisted = json.loads((root / 'private/colab-runtime-leases.json').read_text(encoding='utf8'))
            self.assertNotIn('m-s-dead-404', persisted['leases'])

            # 2. Transient timeout during unassign MUST preserve the lease for retry
            res_err = reg.unassign_runtime(account='account2', endpoint='m-s-net-err', reason='manual')
            self.assertFalse(res_err['ok'])
            self.assertFalse(res_err['pruned'])
            self.assertIn('m-s-net-err', {x['endpoint'] for x in reg.leases_snapshot()})

            # 3. Active task branch receiving ka.get('gone') atomically prunes dead lease and stops polling it
            clock.advance(300.0)
            acts = reg.tick_leases(active_task_endpoints={'m-s-active-gone'}, min_tick_interval_sec=0)
            self.assertTrue(any(a['endpoint'] == 'm-s-active-gone' and a['action'] == 'pruned_gone' for a in acts))
            self.assertNotIn('m-s-active-gone', {x['endpoint'] for x in reg.leases_snapshot()})
            persisted2 = json.loads((root / 'private/colab-runtime-leases.json').read_text(encoding='utf8'))
            self.assertNotIn('m-s-active-gone', persisted2['leases'])

            # Next tick MUST NOT touch either dead lease again
            calls_before = len(calls)
            clock.advance(300.0)
            reg.tick_leases(active_task_endpoints={'m-s-active-gone'}, min_tick_interval_sec=0)
            new_eps = [p.get('endpoint') for _, p in calls[calls_before:]]
            self.assertNotIn('m-s-dead-404', new_eps)
            self.assertNotIn('m-s-active-gone', new_eps)

    def test_colab_apps_saves_and_forwards_colab_account_on_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            wb_root = Path(tmp)
            cfg = {
                'workbench_root': str(wb_root),
                'colab_a100_account': 'token.default_a100.json',
                'colab_account': 'token.default_t4.json',
            }
            spec = {
                'provider': 'colab-a100',
                'id': 'colab-h3-comfy',
                'slug': 'h3-comfy',
                'worker_script': 'recipes/h3-comfy-colab/setup_worker.py',
                'health_path': '/system_stats',
                'space_id': 'colab-a100',
            }
            deploy_controls = []
            stop_controls = []

            def fake_deploy_cmd(args, emit, cancel, timeout=None):
                ctrl = json.loads(Path(args[-1]).read_text(encoding='utf8'))
                deploy_controls.append(ctrl)
                Path(ctrl['result_file']).write_text(
                    json.dumps({
                        'ok': True,
                        'ui_url': 'https://comfy.trycloudflare.com',
                        'endpoint': 'm-s-pro3',
                        'runtime_id': 'rid-pro3',
                        'accelerator': 'A100',
                    }),
                    encoding='utf8',
                )

            def fake_stop_cmd(args, emit, cancel, timeout=None):
                ctrl = json.loads(Path(args[-1]).read_text(encoding='utf8'))
                stop_controls.append(ctrl)
                Path(ctrl['result_file']).write_text(json.dumps({'ok': True, 'released': ['m-s-pro3']}), encoding='utf8')

            out = colab_apps.deploy_colab_webapp(
                cfg,
                'svc-comfy',
                {'colab_account': 'token.pro3.json'},
                spec,
                lambda _m: None,
                None,
                command_fn=fake_deploy_cmd,
            )
            self.assertEqual(deploy_controls[0]['account'], 'token.pro3.json')
            self.assertEqual(out['colab_account'], 'token.pro3.json')

            service_record = dict(out, id='svc-comfy')
            colab_apps.stop_colab_webapp(cfg, service_record, lambda _m: None, None, command_fn=fake_stop_cmd)
            self.assertEqual(stop_controls[0]['account'], 'token.pro3.json')

    def test_tick_leases_isolates_per_lease_unassign_exception_across_all_triggers(self):
        from gateway import Attention

        for trigger, adopt_kwargs, advance_sec, expected_action, exc_obj in (
            (
                'hard_ttl_expired',
                {'hard_ttl_minutes': 30, 'idle_release_sec': 7200},
                35 * 60.0,
                'auto_unassign_hard_ttl_expired',
                RuntimeError('proxy boom'),
            ),
            (
                'reservation_expired',
                {'reserve_minutes': 15, 'idle_release_sec': 7200, 'hard_ttl_minutes': 120},
                20 * 60.0,
                'auto_unassign_reservation_expired',
                Attention('helper failed'),
            ),
            (
                'idle_timeout',
                {'reserve_minutes': 0, 'idle_release_sec': 600, 'hard_ttl_minutes': 120},
                650.0,
                'auto_unassign_idle_timeout',
                subprocess.TimeoutExpired(cmd=['python'], timeout=25),
            ),
        ):
            with self.subTest(trigger=trigger), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                clock = _FakeClock()
                runtimes = [
                    {'account': 'token.account2.json', 'endpoint': 'm-s-broken-1', 'runtime_id': 'rb1', 'accelerator': 'A100', 'ccu_balance': 80.0},
                    {'account': 'token.account3.json', 'endpoint': 'm-s-paid-2', 'runtime_id': 'rb2', 'accelerator': 'H100', 'ccu_balance': 80.0},
                ]

                def flaky_runner(mode, payload):
                    if mode == 'unassign' and payload.get('endpoint') == 'm-s-broken-1':
                        raise exc_obj
                    return None

                reg, _ = self._make_registry(root, clock, runtimes, runner_override=flaky_runner)
                reg.adopt_runtime(account='account2', endpoint='m-s-broken-1', **adopt_kwargs)
                reg.adopt_runtime(account='account3', endpoint='m-s-paid-2', **adopt_kwargs)

                clock.advance(advance_sec)
                acts = reg.tick_leases(active_task_endpoints=set(), min_tick_interval_sec=0)

                err_act = next((a for a in acts if a['endpoint'] == 'm-s-broken-1'), None)
                ok_act = next((a for a in acts if a['endpoint'] == 'm-s-paid-2'), None)
                self.assertIsNotNone(err_act, acts)
                self.assertEqual(err_act['action'], 'auto_unassign_error')
                self.assertEqual(err_act['trigger'], trigger)
                self.assertFalse(err_act['ok'])
                self.assertEqual(err_act['reason'], type(exc_obj).__name__)

                self.assertIsNotNone(ok_act, acts)
                self.assertEqual(ok_act['action'], expected_action)
                self.assertTrue(ok_act['released'])

                remaining_eps = {x['endpoint'] for x in reg.leases_snapshot()}
                self.assertNotIn('m-s-paid-2', remaining_eps)
                self.assertIn('m-s-broken-1', remaining_eps)

    def test_reservation_and_idle_defer_when_comfyui_or_deploy_active_and_lock_disables_teardown(self):
        compile(colab_runtimes._ACTION_SNIPPET, '<colab_runtimes_action>', 'exec')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clock = _FakeClock()
            runtimes = [
                {'account': 'token.account2.json', 'endpoint': 'm-s-comfy-a100', 'runtime_id': 'rc1', 'accelerator': 'A100', 'ccu_balance': 500.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-deploy-a100', 'runtime_id': 'rc2', 'accelerator': 'A100', 'ccu_balance': 500.0},
                {'account': 'token.account2.json', 'endpoint': 'm-s-locked-a100', 'runtime_id': 'rc3', 'accelerator': 'A100', 'ccu_balance': 500.0},
            ]
            workload_flags = {'m-s-comfy-a100': {'gpu_busy': False, 'worker_busy': True}}

            def workload_runner(mode, payload):
                if mode == 'keepalive':
                    ep = payload.get('endpoint')
                    if payload.get('probe_workload') and ep in workload_flags:
                        return {'ok': True, **workload_flags[ep]}
                    return {'ok': True}
                return None

            reg, calls = self._make_registry(root, clock, runtimes, runner_override=workload_runner)
            reg.adopt_runtime(account='account2', endpoint='m-s-comfy-a100', reserve_minutes=45, idle_release_sec=1800)
            reg.adopt_runtime(account='account2', endpoint='m-s-deploy-a100', reserve_minutes=45, idle_release_sec=1800)
            reg.adopt_runtime(account='account2', endpoint='m-s-locked-a100', reserve_minutes=45, hard_ttl_minutes=60)
            locked = reg.update_lease('m-s-locked-a100', auto_unassign=False)
            self.assertFalse(locked['lease']['auto_unassign'])

            # Advance past 45m initial reservation (simulating ComfyUI booting right at minute 45!)
            clock.advance(46 * 60.0)
            acts = reg.tick_leases(
                active_deploy_endpoints={'m-s-deploy-a100'},
                min_tick_interval_sec=0,
            )
            unassigned = [c for c in calls if c[0] == 'unassign']
            self.assertEqual(unassigned, [])
            self.assertTrue(
                any(a['endpoint'] == 'm-s-comfy-a100' and a['action'] == 'reservation_deferred_active' for a in acts),
                acts,
            )
            # ComfyUI reservation automatically extended by +30m
            comfy_lease = next(x for x in reg.leases_snapshot() if x['endpoint'] == 'm-s-comfy-a100')
            self.assertGreaterEqual(comfy_lease['remaining_sec'], 29 * 60.0)

            # Advance past 60m hard TTL on locked runtime -> still MUST NOT unassign while locked!
            clock.advance(20 * 60.0)
            reg.tick_leases(active_deploy_endpoints={'m-s-deploy-a100'}, min_tick_interval_sec=0)
            self.assertEqual([c for c in calls if c[0] == 'unassign'], [])
            self.assertIn('m-s-locked-a100', {x['endpoint'] for x in reg.leases_snapshot()})

            # Once ComfyUI finishes & GPU/workers become truly idle past the extended reservation, it cleanly unassigns
            workload_flags['m-s-comfy-a100'] = {'gpu_busy': False, 'worker_busy': False}
            clock.advance(35 * 60.0)
            acts2 = reg.tick_leases(active_deploy_endpoints={'m-s-deploy-a100'}, min_tick_interval_sec=0)
            self.assertTrue(
                any(a['endpoint'] == 'm-s-comfy-a100' and a['action'] == 'auto_unassign_reservation_expired' for a in acts2),
                acts2,
            )


class C2NoPersonalHijackAndWarmRedeployTests(unittest.TestCase):
    def _build_fake_colab_env(self, tmp_path: Path, accounts: dict[str, dict]):
        """Build isolated sys.modules fakes for colab_adapter.main without touching network or private/."""
        cfg_dir = tmp_path / 'colab_cfg'
        cfg_dir.mkdir(parents=True, exist_ok=True)
        for acc_name in accounts:
            (cfg_dir / acc_name).write_text('{}', encoding='utf8')

        fake_settings = types.ModuleType('settings')
        fake_settings.CONFIG_DIR = str(cfg_dir)
        fake_settings.ACCOUNTS = list(accounts.keys())
        fake_settings.PROXIES = {}

        executed_scripts = []
        put_calls = []
        assigned_accounts = []

        class FakeSession:
            def __init__(self, acc_name, files_by_url):
                self.acc_name = acc_name
                self.files_by_url = files_by_url

            def request(self, method, url, **kwargs):
                if method == 'GET':
                    if url in self.files_by_url:
                        val = self.files_by_url[url]
                        if isinstance(val, _FakeResponse):
                            return val
                        return _FakeResponse(200, {'content': val if isinstance(val, str) else json.dumps(val)})
                    return _FakeResponse(404)
                if method == 'PUT':
                    payload = kwargs.get('json') or {}
                    put_calls.append((self.acc_name, url, payload))
                    self.files_by_url[url] = payload.get('content')
                    return _FakeResponse(200, {'content': payload.get('content')})
                raise AssertionError(f'Unexpected method {method} {url}')

            def get(self, url, **kwargs):
                return self.request('GET', url, **kwargs)

        sessions = {name: FakeSession(name, info.setdefault('files', {})) for name, info in accounts.items()}

        class FakeClient:
            def __init__(self, prod, sess):
                self.sess = sess
                self.info = accounts[sess.acc_name]
                self.colab_domain = None
                self.session = None

            def list_assignments(self):
                return list(self.info.get('assignments') or [])

            def get_consumption_user_info(self):
                return types.SimpleNamespace(paid_compute_units_balance=self.info.get('ccu', 50.0))

            def assign(self, uid, variant=None, accelerator=None, shape=None):
                assigned_accounts.append((self.sess.acc_name, accelerator))
                proxy_url = f'https://new-{self.sess.acc_name}.invalid'
                a = types.SimpleNamespace(
                    accelerator=accelerator,
                    endpoint=f'm-s-new-{self.sess.acc_name}',
                    runtime_proxy_info=types.SimpleNamespace(url=proxy_url, token='tok-new'),
                )
                # Pre-populate ready status & cf_url so polling finishes immediately after execute_script
                rel = self.info.get('ready_rel')
                if rel:
                    self.sess.files_by_url[f'{proxy_url}/api/contents/content/{rel}/status.json'] = {'stage': 'ready'}
                    self.sess.files_by_url[f'{proxy_url}/api/contents/content/{rel}/cf_url.txt'] = 'https://new-gpu.trycloudflare.com'
                return a

        def fake_execute(sess, url, token, source, timeout=1800, filename='<remote-script>'):
            executed_scripts.append((sess.acc_name, url, source))
            return 'WORKBENCH_SETUP_SUBMITTED'

        fake_persist = types.ModuleType('_colab_persist_drive')
        fake_persist.credentials = lambda acc: (None, sessions[acc])
        fake_persist.execute_script = fake_execute
        fake_persist.is_owned_runtime = colab_runtime.is_owned_runtime

        fake_cli_pkg = types.ModuleType('colab_cli')
        fake_cli_pkg.__path__ = []
        fake_cli_client = types.ModuleType('colab_cli.client')
        fake_cli_client.Accelerator = types.SimpleNamespace(G4='G4', A100='A100', H100='H100', L4='L4', T4='T4')
        fake_cli_client.Client = FakeClient
        fake_cli_client.Prod = lambda: None
        fake_cli_client.Shape = types.SimpleNamespace(HIGH_RAM='HIGH_RAM', STANDARD='STANDARD')
        fake_cli_client.Variant = types.SimpleNamespace(GPU='GPU')

        modules = {
            'settings': fake_settings,
            '_colab_persist_drive': fake_persist,
            'colab_cli': fake_cli_pkg,
            'colab_cli.client': fake_cli_client,
        }
        return modules, executed_scripts, put_calls, assigned_accounts

    def _write_adapter_control(self, tmp_path: Path, model_id: str, *, context: int = 32768):
        import model_catalog as catalog
        wb_cfg = {'workbench_root': str(tmp_path)}
        sel = catalog.validate({'provider': 'colab-a100', 'model': model_id, 'context': context}, config=wb_cfg)
        dep = catalog.deployment(sel, config=wb_cfg)
        _, _, model = catalog.details(sel, config=wb_cfg)
        conn_file = tmp_path / f'conn-{model_id}.json'
        conn_file.write_text(json.dumps({'model': model['alias'], 'api_key': 'sk-' + 'test_dummy_key_01'}), encoding='utf8')
        ctrl_file = tmp_path / f'ctrl-{model_id}.json'
        ctrl_file.write_text(
            json.dumps({
                'replica_root': str(tmp_path / 'no-replica'),
                'workbench_root': str(tmp_path),
                'context': sel['context'],
                'connection_file': str(conn_file),
                'selection': sel,
                'gpu_order': ['A100', 'G4', 'H100', 'L4'],
            }),
            encoding='utf8',
        )
        return ctrl_file, conn_file, sel, dep['relative']

    def test_is_owned_runtime_works_across_all_high_vram_accelerators(self):
        for accel in ('G4', 'H100', 'A100', 'L4', 'T4'):
            assignment = types.SimpleNamespace(
                accelerator=accel,
                runtime_proxy_info=types.SimpleNamespace(url='https://rt.invalid', token='tok'),
            )
            owned_sess = mock.Mock()
            owned_sess.get.side_effect = [
                _FakeResponse(200, {'content': json.dumps({'project': 'ai-workbench', 'deployment_id': 'colab-a100:m1:32768'})})
            ]
            self.assertTrue(colab_runtime.is_owned_runtime(owned_sess, assignment), f'{accel} should be owned')

            foreign_sess = mock.Mock()
            foreign_sess.get.return_value = _FakeResponse(200, {'content': json.dumps({'project': 'personal-exp'})})
            self.assertFalse(colab_runtime.is_owned_runtime(foreign_sess, assignment), f'{accel} foreign marker must be False')

            unmarked_sess = mock.Mock()
            unmarked_sess.get.return_value = _FakeResponse(404)
            self.assertFalse(colab_runtime.is_owned_runtime(unmarked_sess, assignment), f'{accel} unmarked must be False')

    def _pick_colab_a100_models(self):
        import model_catalog as catalog
        chosen = []
        for m in catalog.MODELS:
            if m.get('kind') != 'language':
                continue
            mid = m['id']
            ctx = int(m.get('default_context') or 8192)
            try:
                sel = catalog.validate({'provider': 'colab-a100', 'model': mid, 'context': ctx})
                if catalog.is_new(sel) and float(m.get('min_vram_gib') or 0) <= 40:
                    chosen.append((mid, ctx))
            except Exception:
                continue
            if len(chosen) >= 2:
                break
        self.assertTrue(len(chosen) >= 2, 'Expected at least 2 colab-a100 language models in catalog.MODELS')
        return chosen

    def test_colab_adapter_never_hijacks_unmarked_personal_a100_notebook(self):
        (model_id, ctx), _ = self._pick_colab_a100_models()

        # Case 1: Only account has an unmarked personal A100 notebook -> MUST refuse without PUT or execute
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl_file, _, _, rel = self._write_adapter_control(tmp_path, model_id, context=ctx)
            personal_url = 'https://personal-a100.invalid'
            personal_rt = types.SimpleNamespace(
                accelerator='A100',
                endpoint='m-s-personal-a100',
                runtime_proxy_info=types.SimpleNamespace(url=personal_url, token='tok-p'),
            )
            modules, executed, puts, assigned = self._build_fake_colab_env(
                tmp_path,
                {'token.personal.json': {'assignments': [personal_rt], 'ccu': 120.0, 'files': {}}},
            )
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, '所有已授权 Colab 账号均有其他运行中实例'):
                    colab_adapter.main(ctrl_file)
            self.assertEqual(puts, [])
            self.assertEqual(executed, [])
            self.assertEqual(assigned, [])

        # Case 2: Account 1 has personal A100, Account 2 is idle -> skips personal A100, assigns on Account 2
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl_file, conn_file, _, rel = self._write_adapter_control(tmp_path, model_id, context=ctx)
            personal_rt = types.SimpleNamespace(
                accelerator='A100',
                endpoint='m-s-personal-a100',
                runtime_proxy_info=types.SimpleNamespace(url='https://personal-a100.invalid', token='tok-p'),
            )
            modules, executed, puts, assigned = self._build_fake_colab_env(
                tmp_path,
                {
                    'token.personal.json': {'assignments': [personal_rt], 'ccu': 200.0, 'files': {}},
                    'token.idle.json': {'assignments': [], 'ccu': 80.0, 'files': {}, 'ready_rel': rel},
                },
            )
            with mock.patch.dict(sys.modules, modules):
                colab_adapter.main(ctrl_file)
            self.assertEqual(assigned, [('token.idle.json', 'A100')])
            self.assertFalse(any(acc == 'token.personal.json' for acc, _, _ in puts))
            self.assertFalse(any(acc == 'token.personal.json' for acc, _, _ in executed))
            conn_data = json.loads(conn_file.read_text(encoding='utf8'))
            self.assertEqual(conn_data['colab_account'], 'token.idle.json')

    def test_colab_adapter_reuses_explicitly_adopted_runtime_and_warm_cross_model_runtime(self):
        (model_a, ctx_a), (model_b, ctx_b) = self._pick_colab_a100_models()

        # 1. Explicitly adopted external A100 (recorded in private/colab-runtime-leases.json) IS allowed to be reused
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl_file, conn_file, _, rel = self._write_adapter_control(tmp_path, model_a, context=ctx_a)
            adopted_url = 'https://adopted-a100.invalid'
            adopted_rid = hashlib.sha256(adopted_url.rstrip('/').encode()).hexdigest()
            lease_path = tmp_path / 'private' / 'colab-runtime-leases.json'
            lease_path.parent.mkdir(parents=True, exist_ok=True)
            lease_path.write_text(
                json.dumps({
                    'version': 1,
                    'leases': {
                        'm-s-adopted-a100': {
                            'account': 'token.pro.json',
                            'endpoint': 'm-s-adopted-a100',
                            'runtime_id': adopted_rid,
                            'accelerator': 'A100',
                        }
                    },
                }),
                encoding='utf8',
            )
            adopted_rt = types.SimpleNamespace(
                accelerator='A100',
                endpoint='m-s-adopted-a100',
                runtime_proxy_info=types.SimpleNamespace(url=adopted_url, token='tok-a'),
            )
            modules, executed, puts, assigned = self._build_fake_colab_env(
                tmp_path,
                {
                    'token.pro.json': {
                        'assignments': [adopted_rt],
                        'ccu': 90.0,
                        'files': {
                            f'{adopted_url}/api/contents/content/{rel}/status.json': {'stage': 'ready'},
                            f'{adopted_url}/api/contents/content/{rel}/cf_url.txt': 'https://adopted-ready.trycloudflare.com',
                        },
                    }
                },
            )
            with mock.patch.dict(sys.modules, modules):
                colab_adapter.main(ctrl_file)
            self.assertEqual(assigned, [])
            self.assertEqual(len(puts), 1)
            self.assertEqual(len(executed), 1)
            self.assertEqual(json.loads(conn_file.read_text(encoding='utf8'))['colab_endpoint'], 'm-s-adopted-a100')

        # 2. Cross-model warm reuse: A100 owned by stopped Model A -> deploying Model B reuses warm A100!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl_file, conn_file, sel_b, rel_b = self._write_adapter_control(tmp_path, model_b, context=ctx_b)
            warm_url = 'https://warm-a100.invalid'
            warm_rid = hashlib.sha256(warm_url.rstrip('/').encode()).hexdigest()
            prev_dep_id = f'colab-a100:{model_a}:{ctx_a}'
            prev_remote = '/content/ai-workbench-prev-model-a'
            warm_rt = types.SimpleNamespace(
                accelerator='A100',
                endpoint='m-s-warm-a100',
                runtime_proxy_info=types.SimpleNamespace(url=warm_url, token='tok-w'),
            )
            modules, executed, puts, assigned = self._build_fake_colab_env(
                tmp_path,
                {
                    'token.pro.json': {
                        'assignments': [warm_rt],
                        'ccu': 90.0,
                        'files': {
                            f'{warm_url}/api/contents/content/ai-workbench-owner.json': {
                                'project': 'ai-workbench',
                                'deployment_id': prev_dep_id,
                                'runtime_id': warm_rid,
                                'remote_root': prev_remote,
                            },
                            f'{warm_url}/api/contents/content/ai-workbench-prev-model-a/workbench-stop-receipt.json': {
                                'deployment_id': prev_dep_id,
                                'model_stopped': True,
                            },
                            f'{warm_url}/api/contents/content/ai-workbench-prev-model-a/status.json': {'stage': 'ready'},
                            f'{warm_url}/api/contents/content/{rel_b}/status.json': {'stage': 'ready'},
                            f'{warm_url}/api/contents/content/{rel_b}/cf_url.txt': 'https://model-b-warm.trycloudflare.com',
                        },
                    }
                },
            )
            with mock.patch.dict(sys.modules, modules):
                colab_adapter.main(ctrl_file)
            self.assertEqual(assigned, [])
            self.assertEqual(len(puts), 1)
            new_owner = json.loads(puts[0][2]['content'])
            self.assertEqual(new_owner['project'], 'ai-workbench')
            self.assertEqual(new_owner['deployment_id'], f"colab-a100:{model_b}:{sel_b['context']}")
            self.assertEqual(len(executed), 1)

        # 3. Active Model A (no stop receipt, stage='ready') MUST NOT be clobbered by Model B
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ctrl_file, _, _, _ = self._write_adapter_control(tmp_path, model_b, context=ctx_b)
            warm_url = 'https://busy-a100.invalid'
            warm_rid = hashlib.sha256(warm_url.rstrip('/').encode()).hexdigest()
            prev_dep_id = f'colab-a100:{model_a}:{ctx_a}'
            busy_rt = types.SimpleNamespace(
                accelerator='A100',
                endpoint='m-s-busy-a100',
                runtime_proxy_info=types.SimpleNamespace(url=warm_url, token='tok-b'),
            )
            modules, executed, puts, assigned = self._build_fake_colab_env(
                tmp_path,
                {
                    'token.pro.json': {
                        'assignments': [busy_rt],
                        'ccu': 90.0,
                        'files': {
                            f'{warm_url}/api/contents/content/ai-workbench-owner.json': {
                                'project': 'ai-workbench',
                                'deployment_id': prev_dep_id,
                                'runtime_id': warm_rid,
                                'remote_root': '/content/ai-workbench-prev-model-a',
                            },
                            f'{warm_url}/api/contents/content/ai-workbench-prev-model-a/status.json': {'stage': 'ready'},
                        },
                    }
                },
            )
            with mock.patch.dict(sys.modules, modules):
                with self.assertRaisesRegex(RuntimeError, '所有已授权 Colab 账号均有其他运行中实例'):
                    colab_adapter.main(ctrl_file)
            self.assertEqual(puts, [])
            self.assertEqual(executed, [])

    def test_launch_script_clears_stale_receipt_cf_url_and_status_before_starting_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote = Path(tmp) / 'remote_deploy'
            remote.mkdir(parents=True)
            (remote / 'workbench-stop-receipt.json').write_text(
                json.dumps({'deployment_id': 'old', 'model_stopped': True}), encoding='utf8'
            )
            (remote / 'cf_url.txt').write_text('https://dead-old.trycloudflare.com', encoding='utf8')
            (remote / 'status.json').write_text(json.dumps({'stage': 'failed', 'error': 'old error'}), encoding='utf8')

            with socket.socket() as reserve:
                reserve.bind(('127.0.0.1', 0))
                free_port = reserve.getsockname()[1]

            marker_out = remote / 'setup_observed.json'
            setup_src = (
                'import json\n'
                'from pathlib import Path\n'
                f'r = Path({str(remote)!r})\n'
                'observed = {\n'
                '    "receipt_exists": (r / "workbench-stop-receipt.json").exists(),\n'
                '    "cf_url_exists": (r / "cf_url.txt").exists(),\n'
                '    "status_exists": (r / "status.json").exists(),\n'
                '}\n'
                f'Path({str(marker_out)!r}).write_text(json.dumps(observed), encoding="utf8")\n'
            )
            launch_src = colab_adapter._build_launch_script(
                str(remote),
                setup_src,
                None,
                '',
                free_port,
                'sk-' + 'dummy_launch_key',
                'test-alias',
                1000,
            )
            # Replace nvidia-smi call with stubbed high free VRAM and remove POSIX-only start_new_session issue on Windows if any
            patched_launch = launch_src.replace(
                "check=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)",
                "check=type('R',(),{'stdout':'40000\\n'})()",
            )
            if os.name == 'nt':
                patched_launch = patched_launch.replace(',start_new_session=True', '')

            proc = subprocess.run(
                [sys.executable, '-B', '-X', 'utf8', '-c', patched_launch],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
            self.assertIn('WORKBENCH_SETUP_SUBMITTED', proc.stdout)

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not marker_out.is_file():
                time.sleep(0.05)
            self.assertTrue(marker_out.is_file(), 'setup.py did not run')
            observed = json.loads(marker_out.read_text(encoding='utf8'))
            self.assertEqual(
                observed,
                {'receipt_exists': False, 'cf_url_exists': False, 'status_exists': False},
            )
            # Wait briefly on Windows for the short-lived setup.py child to release setup.log before rmtree
            log_file = remote / 'setup.log'
            release_deadline = time.monotonic() + 3.0
            while time.monotonic() < release_deadline and log_file.exists():
                try:
                    log_file.unlink()
                    break
                except PermissionError:
                    time.sleep(0.05)

    def test_colab_shutdown_terminates_tunnel_watchdog_pid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / 'remote_wd'
            remote.mkdir()
            with socket.socket() as reserve:
                reserve.bind(('127.0.0.1', 0))
                free_port = reserve.getsockname()[1]

            watchdog_path = remote / 'tunnel_watchdog.py'
            watchdog_path.write_text('import time; time.sleep(60)\n', encoding='utf8')
            wd_proc = subprocess.Popen(
                [sys.executable, '-u', str(watchdog_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                (remote / 'tunnel_watchdog.pid').write_text(str(wd_proc.pid), encoding='utf8')
                fake_proc = root / 'proc' / str(wd_proc.pid)
                fake_proc.mkdir(parents=True)
                (fake_proc / 'cmdline').write_bytes(str(watchdog_path).encode('utf8') + b'\x00')

                script = colab_shutdown.stop_script(str(remote), free_port, 'colab-a100:test:32768')
                script = script.replace("Path('/proc')", 'Path(' + repr(str(root / 'proc')) + ')')
                res = subprocess.run(
                    [sys.executable, '-B', '-X', 'utf8', '-c', script],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 0, msg=res.stderr or res.stdout)
                self.assertIn('WORKBENCH_MODEL_STOPPED', res.stdout)
                wd_proc.wait(timeout=4)
                self.assertIsNotNone(wd_proc.poll())
                receipt = json.loads((remote / 'workbench-stop-receipt.json').read_text(encoding='utf8'))
                self.assertTrue(receipt['model_stopped'])
            finally:
                if wd_proc.poll() is None:
                    wd_proc.terminate()
                    wd_proc.wait(timeout=3)

    def test_colab_llama_worker_clears_leftover_receipt_and_watchdog_syntax_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / 'worker_root'
            fake_root.mkdir()
            (fake_root / 'workbench-stop-receipt.json').write_text('{"model_stopped": true}', encoding='utf8')
            (fake_root / 'cf_url.txt').write_text('https://stale.trycloudflare.com', encoding='utf8')

            with mock.patch.object(colab_llama_worker, 'ROOT', fake_root):
                colab_llama_worker._clear_stale_startup_files()

            self.assertFalse((fake_root / 'workbench-stop-receipt.json').exists())
            self.assertFalse((fake_root / 'cf_url.txt').exists())

            # Verify _start_tunnel_watchdog generates valid Python with SIGTERM handler and stop-receipt check
            with (
                mock.patch.object(colab_llama_worker, 'ROOT', fake_root),
                mock.patch.object(
                    colab_llama_worker.subprocess,
                    'Popen',
                    return_value=types.SimpleNamespace(pid=99999),
                ),
            ):
                colab_llama_worker._start_tunnel_watchdog(
                    None,
                    'http://127.0.0.1:18500',
                    fake_root / 'cloudflared.log',
                    fake_root / 'cf_url.txt',
                )
            wd_src = (fake_root / 'tunnel_watchdog.py').read_text(encoding='utf8')
            ast.parse(wd_src)
            self.assertIn('signal.SIGTERM', wd_src)
            self.assertIn("workbench-stop-receipt.json", wd_src)


if __name__ == '__main__':
    unittest.main()
