"""Unit and integration tests for multi-GPU racing deployments, large-VRAM co-hosting, and warm-card hot model swap."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from aiohttp.test_utils import TestClient, TestServer

import app as backend_app
from bootstrap import configuration
import colab_adapter
import colab_shutdown
from compute import deploy_scheduler
from gateway import Attention, Stopped
from jobs import JobManager
import model_catalog as catalog
import release as release_mod


def _pick_two_colab_models(config: dict) -> tuple[str, int, str, int]:
    pub = catalog.public(config)
    prov = next(p for p in pub['providers'] if p['id'] == 'colab-a100')
    models = [
        m for m in pub['models']
        if m['id'] in prov['models']
        and not m.get('deployment_issue')
        and catalog.is_new({'provider': 'colab-a100', 'model': m['id'], 'context': m['default_context']})
    ]
    assert len(models) >= 2
    a, b = models[0], models[1]
    return a['id'], int(a['default_context']), b['id'], int(b['default_context'])


class TestVramLedgerAndPlacementDecisions(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = configuration(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_large_vram_card_auto_cohosts_while_tight_card_refuses_silent_kill_and_allows_explicit_swap(self):
        # 1. ModelScope AMD 192GB running one ~10G model -> adding second ~10G model auto-cohosts
        services_big = {
            'wb-existing-amd': {
                'id': 'wb-existing-amd',
                'kind': 'language',
                'title': 'Model A (9B)',
                'machine': 'modelscope-amd',
                'status': 'ready',
                'estimated_vram_gib': 10.0,
            }
        }
        row_b = {
            'model': 'deepseek9-q4',
            'machine': 'modelscope-amd',
            'context': 8192,
            'devices': [],
            'min_mib': 8192,
            'kind': 'language',
        }
        assess_big = deploy_scheduler.assess_node_placement(
            row_b,
            services=services_big,
            batches={},
            machines={},
            config=self.config,
        )
        self.assertEqual(assess_big['total_vram_gib'], 192.0)
        self.assertEqual(assess_big['used_vram_gib'], 10.0)
        self.assertTrue(assess_big['can_cohost'])
        self.assertEqual(assess_big['recommendation'], 'cohost')
        plan_auto = deploy_scheduler.resolve_placement_action('auto', assess_big)
        self.assertEqual(plan_auto['action'], 'cohost')
        self.assertTrue(plan_auto['allow_cohost'])
        self.assertEqual(plan_auto['stop_service_ids'], [])

        # 2. Tight 24GB NVIDIA card with 18G occupied -> auto refuses silent kill; explicit swap succeeds keep_runtime=True
        services_tight = {
            'wb-existing-nv': {
                'id': 'wb-existing-nv',
                'kind': 'language',
                'title': 'Big 27B Model',
                'machine': 'modelscope-nvidia',
                'status': 'ready',
                'estimated_vram_gib': 18.5,
            }
        }
        row_nv = {
            'model': 'deepseek9-q4',
            'machine': 'modelscope-nvidia',
            'context': 8192,
            'devices': [],
            'min_mib': 10240,
            'kind': 'language',
        }
        assess_tight = deploy_scheduler.assess_node_placement(
            row_nv,
            services=services_tight,
            batches={},
            machines={},
            config=self.config,
        )
        self.assertFalse(assess_tight['can_cohost'])
        self.assertTrue(assess_tight['can_swap'])
        self.assertEqual(assess_tight['recommendation'], 'swap')
        with self.assertRaises(Attention):
            deploy_scheduler.resolve_placement_action('auto', assess_tight)
        plan_swap = deploy_scheduler.resolve_placement_action('swap', assess_tight)
        self.assertEqual(plan_swap['action'], 'swap')
        self.assertTrue(plan_swap['keep_runtime'])
        self.assertEqual(plan_swap['stop_service_ids'], ['wb-existing-nv'])

        # 3. Partial swap on 96GB Colab G4 running two models: replace ONLY Model A, keep Model B alive!
        services_g4 = {
            'wb-g4-a': {
                'id': 'wb-g4-a',
                'kind': 'language',
                'title': 'Model A',
                'machine': 'colab-a100',
                'status': 'ready',
                'estimated_vram_gib': 40.0,
                'colab_accelerator': 'G4',
                'colab_account': 'token.account2.json',
                'colab_endpoint': 'm-s-g4-live',
            },
            'wb-g4-b': {
                'id': 'wb-g4-b',
                'kind': 'language',
                'title': 'Model B',
                'machine': 'colab-a100',
                'status': 'ready',
                'estimated_vram_gib': 20.0,
                'colab_accelerator': 'G4',
                'colab_account': 'token.account2.json',
                'colab_endpoint': 'm-s-g4-live',
            },
        }
        row_g4_c = {
            'model': 'deepseek9-q4',
            'machine': 'colab-a100',
            'context': 16384,
            'devices': [],
            'min_mib': 12288,
            'kind': 'language',
            'colab_account': 'token.account2.json',
        }
        assess_g4 = deploy_scheduler.assess_node_placement(
            row_g4_c,
            services=services_g4,
            batches={},
            machines={},
            config=self.config,
        )
        self.assertEqual(assess_g4['total_vram_gib'], 96.0)
        partial_plan = deploy_scheduler.resolve_placement_action('swap', assess_g4, replace_services=['wb-g4-a'])
        self.assertEqual(partial_plan['action'], 'swap')
        self.assertEqual(partial_plan['stop_service_ids'], ['wb-g4-a'])
        self.assertTrue(partial_plan['keep_runtime'])
        self.assertTrue(partial_plan['allow_cohost'])
        self.assertEqual(partial_plan['target_colab_endpoint'], 'm-s-g4-live')

        # 4. Single-model platform (kaggle) rejects cohost cleanly
        services_kag = {
            'wb-kag': {
                'id': 'wb-kag',
                'kind': 'language',
                'title': 'Kaggle Model',
                'machine': 'kaggle',
                'status': 'ready',
                'estimated_vram_gib': 8.0,
            }
        }
        assess_kag = deploy_scheduler.assess_node_placement(
            {'model': 'deepseek9-q4', 'machine': 'kaggle', 'context': 8192, 'devices': [], 'min_mib': 8192, 'kind': 'language'},
            services=services_kag,
            batches={},
            machines={},
            config=self.config,
        )
        self.assertFalse(assess_kag['supports_cohost'])
        self.assertFalse(assess_kag['can_cohost'])
        self.assertTrue(assess_kag['can_swap'])


class TestColabCohostAndSiblingShutdown(unittest.TestCase):
    def test_colab_cohost_additive_marker_and_sibling_protected_shutdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            model_a, ctx_a, model_b, ctx_b = _pick_two_colab_models(cfg)
            sel_b = {'provider': 'colab-a100', 'model': model_b, 'context': ctx_b}
            rel_b = catalog.deployment(sel_b, config=cfg)['relative']
            dep_a = f'colab-a100:{model_a}:{ctx_a}'
            dep_b = f'colab-a100:{model_b}:{ctx_b}'
            remote_a = f'/content/ai-workbench-{model_a}-{ctx_a}'
            remote_b = f'/content/{rel_b}'
            port_b = catalog.deployment(sel_b, config=cfg)['remote_port']

            warm_url = 'https://warm-g4-cohost.invalid'
            warm_rid = hashlib.sha256(warm_url.rstrip('/').encode()).hexdigest()
            owner_store = {
                'content': {
                    'project': 'ai-workbench',
                    'deployment_id': dep_a,
                    'runtime_id': warm_rid,
                    'remote_root': remote_a,
                }
            }
            unassign_calls: list[str] = []
            executed_scripts: list[str] = []

            class _Resp:
                def __init__(self, status_code, payload=None):
                    self.status_code = status_code
                    self._payload = payload or {}

                def json(self):
                    return self._payload

                def raise_for_status(self):
                    if self.status_code >= 400:
                        raise RuntimeError(f'HTTP {self.status_code}')

            class _Session:
                def request(self, method, url, **kwargs):
                    if url.endswith('/ai-workbench-owner.json'):
                        if method == 'GET':
                            return _Resp(200, {'content': json.dumps(owner_store['content'])})
                        if method == 'PUT':
                            owner_store['content'] = json.loads(kwargs['json']['content'])
                            return _Resp(200, {})
                    if url.endswith(f'/{remote_a.removeprefix("/content/")}/status.json'):
                        return _Resp(200, {'content': json.dumps({'stage': 'ready'})})
                    if url.endswith(f'/{rel_b}/status.json'):
                        return _Resp(200, {'content': json.dumps({'stage': 'ready'})})
                    if url.endswith(f'/{rel_b}/cf_url.txt'):
                        return _Resp(200, {'content': 'https://model-b-cohost.trycloudflare.com'})
                    return _Resp(404, {})

                def get(self, url, **kwargs):
                    return self.request('GET', url, **kwargs)

            warm_rt = types.SimpleNamespace(
                accelerator='G4',
                endpoint='m-s-g4-cohost',
                runtime_proxy_info=types.SimpleNamespace(url=warm_url, token='tok-g4'),
            )

            class _FakeClient:
                def __init__(self, _prod, _sess):
                    pass

                def list_assignments(self):
                    return [warm_rt]

                def get_user_info(self):
                    return types.SimpleNamespace(paid_compute_units_balance=120.0, eligible_gpus=['G4', 'A100'])

                def unassign(self, ep):
                    unassign_calls.append(ep)

            fake_settings = types.SimpleNamespace(ACCOUNTS=['token.account2.json'], CONFIG_DIR=root)
            (root / 'token.account2.json').write_text('{}', encoding='utf8')
            fake_cli_mod = types.SimpleNamespace(
                Accelerator=types.SimpleNamespace(G4='G4', H100='H100', A100='A100', L4='L4', T4='T4'),
                Client=_FakeClient,
                Prod=lambda: None,
                Shape=types.SimpleNamespace(HIGH_RAM='hm', STANDARD='std'),
                Variant=types.SimpleNamespace(GPU='gpu'),
            )
            fake_colab_cli_pkg = types.ModuleType('colab_cli')
            fake_colab_cli_pkg.client = fake_cli_mod

            def _exec_script(_sess, _url, _tok, script, timeout=60):
                executed_scripts.append(script)
                if 'WORKBENCH_MODEL_STOPPED' in script:
                    return 'WORKBENCH_MODEL_STOPPED'
                return 'WORKBENCH_SETUP_SUBMITTED'

            # 1. Co-host Model B onto active G4 running Model A
            conn_b = root / 'conn_b.json'
            conn_b.write_text(json.dumps({'model': catalog.details(sel_b, config=cfg)[2]['alias'], 'api_key': 'sk-test-cohost'}), encoding='utf8')
            ctrl_b = root / 'ctrl_b.json'
            ctrl_b.write_text(json.dumps({
                'replica_root': str(root),
                'workbench_root': str(root),
                'context': ctx_b,
                'connection_file': str(conn_b),
                'account': 'token.account2.json',
                'force_account': 'token.account2.json',
                'selection': sel_b,
                'gpu_order': ['G4', 'A100'],
                'allow_cohost': True,
                'target_colab_endpoint': 'm-s-g4-cohost',
            }), encoding='utf8')

            with mock.patch.dict(sys.modules, {'colab_cli': fake_colab_cli_pkg, 'colab_cli.client': fake_cli_mod}), \
                 mock.patch('compute.colab_runtime.resolve_colab_helpers', return_value=(fake_settings, lambda _a: (None, _Session()), _exec_script, lambda *_: True)):
                colab_adapter.main(str(ctrl_b))

            # Owner marker now tracks BOTH deployments!
            deps_map = owner_store['content'].get('deployments') or {}
            self.assertIn(dep_a, deps_map)
            self.assertIn(dep_b, deps_map)
            conn_after = json.loads(conn_b.read_text(encoding='utf8'))
            self.assertEqual(conn_after.get('colab_accelerator'), 'G4')
            self.assertEqual(conn_after.get('colab_endpoint'), 'm-s-g4-cohost')

            # 2. Stop Model A with release_gpu=True -> MUST NOT unassign GPU because Model B is still co-hosted!
            shut_a = root / 'shut_a.json'
            shut_a.write_text(json.dumps({
                'replica_root': str(root),
                'provider': 'colab-a100',
                'account': 'token.account2.json',
                'remote_root': remote_a,
                'deployment_id': dep_a,
                'runtime_id': warm_rid,
                'remote_port': 22011,
                'release_gpu': True,
            }), encoding='utf8')
            with mock.patch.dict(sys.modules, {'colab_cli': fake_colab_cli_pkg, 'colab_cli.client': fake_cli_mod}), \
                 mock.patch('compute.colab_runtime.resolve_colab_helpers', return_value=(fake_settings, lambda _a: (None, _Session()), _exec_script, lambda *_: True)):
                colab_shutdown.main(str(shut_a))

            res_a = json.loads(shut_a.with_suffix('.result.json').read_text(encoding='utf8'))
            self.assertEqual(res_a['state'], 'stopped')
            self.assertTrue(res_a['gpu_running'])
            self.assertEqual(res_a['cohosted_remaining'], 1)
            self.assertEqual(unassign_calls, [])
            self.assertNotIn(dep_a, owner_store['content']['deployments'])
            self.assertIn(dep_b, owner_store['content']['deployments'])

            # 3. Now stop last remaining Model B with release_gpu=True -> safely unassigns GPU!
            shut_b = root / 'shut_b.json'
            shut_b.write_text(json.dumps({
                'replica_root': str(root),
                'provider': 'colab-a100',
                'account': 'token.account2.json',
                'remote_root': remote_b,
                'deployment_id': dep_b,
                'runtime_id': warm_rid,
                'remote_port': port_b,
                'release_gpu': True,
            }), encoding='utf8')
            with mock.patch.dict(sys.modules, {'colab_cli': fake_colab_cli_pkg, 'colab_cli.client': fake_cli_mod}), \
                 mock.patch('compute.colab_runtime.resolve_colab_helpers', return_value=(fake_settings, lambda _a: (None, _Session()), _exec_script, lambda *_: True)):
                colab_shutdown.main(str(shut_b))

            res_b = json.loads(shut_b.with_suffix('.result.json').read_text(encoding='utf8'))
            self.assertEqual(res_b['state'], 'stopped')
            self.assertFalse(res_b['gpu_running'])
            self.assertEqual(res_b['cohosted_remaining'], 0)
            self.assertEqual(unassign_calls, ['m-s-g4-cohost'])


class TestMultiGpuRacingAndHttpRoutes(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.config = configuration(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_race_coordinator_gpu_acquired_cancels_losers_and_auto_falls_back(self):
        coord = deploy_scheduler.RaceCoordinator()
        snap = coord.register_race('batch-1', win_on='gpu_acquired', auto_fallback=True, candidate_indices=[0, 1, 2])
        self.assertEqual(snap['state'], 'racing')

        # Candidate 0 grabs GPU first -> wins & cancels 1 and 2
        c0 = coord.claim_gpu_acquired('batch-1', 0, machine='radeon')
        self.assertTrue(c0['won'])
        self.assertEqual(c0['cancel_indices'], [1, 2])

        # Late Candidate 1 reports GPU acquired -> must roll back
        c1 = coord.claim_gpu_acquired('batch-1', 1, machine='colab-a100')
        self.assertFalse(c1['won'])
        self.assertTrue(c1['should_rollback'])

        # Winner Candidate 0 fails weight download -> auto-fallback promotes Candidate 1!
        fb = coord.report_candidate_terminal('batch-1', 0, failed=True, cancelled=False)
        self.assertEqual(fb['fallback_index'], 1)
        self.assertEqual(fb['race']['state'], 'racing')

        # Candidate 1 wins and finishes service_ready
        c1_win = coord.claim_gpu_acquired('batch-1', 1, machine='colab-a100')
        self.assertTrue(c1_win['won'])
        r1 = coord.claim_service_ready('batch-1', 1, service_id='wb-colab', machine='colab-a100')
        self.assertTrue(r1['won'])
        self.assertEqual(r1['race']['state'], 'won')
        self.assertEqual(r1['race']['winner_service'], 'wb-colab')

    def test_release_submit_race_cancels_slower_candidate_and_rolls_back_late_colab(self):
        mgr = JobManager(self.root, self.config)
        rel = release_mod.Release(mgr)
        unassigned: list[tuple[str | None, str]] = []
        rel._colab_registry = types.SimpleNamespace(
            unassign_runtime=lambda acc, ep: unassigned.append((acc, ep))
        )

        slow_entered = threading.Event()
        slow_release = threading.Event()
        winner_done = threading.Event()

        def fake_wait_radeon(cfg, emit, cancel):
            # Wait until slow Colab candidate has entered racing before Radeon wins GPU!
            slow_entered.wait(timeout=3.0)
            return

        def fake_prepare(cfg, emit, cancel):
            prov = cfg['language_selection']['provider']
            if prov == 'colab-a100':
                slow_entered.set()
                # Simulate late Colab allocation arriving AFTER radeon already won
                slow_release.wait(timeout=3.0)
                cb = cfg.get('_on_gpu_acquired')
                if callable(cb):
                    cb({
                        'provider': 'colab-a100',
                        'account': 'token.account2.json',
                        'endpoint': 'm-s-late-loser',
                        'accelerator': 'A100',
                        'reused': False,
                    })
                if cancel.is_set():
                    raise Stopped('cancelled')
                return {'prepared': True}
            return {'prepared': True}

        def fake_verify(identity, row, endpoint, cancel):
            with rel.lock:
                rel.data['services'][identity] = {
                    'id': identity,
                    'kind': 'language',
                    'title': row['title'],
                    'machine': row['machine'],
                    'status': 'ready',
                }
                row.update(state='success', service=identity, message='服务已就绪')
                rel.save()
            if row['machine'] == 'radeon':
                winner_done.set()

        pub = catalog.public(self.config)
        rad_models = set(next(p['models'] for p in pub['providers'] if p['id'] == 'radeon'))
        col_models = set(next(p['models'] for p in pub['providers'] if p['id'] == 'colab-a100'))
        shared_model = next(
            m for m in pub['models']
            if m['id'] in rad_models and m['id'] in col_models and not m.get('deployment_issue')
        )

        with mock.patch.object(rel, 'wait_radeon', side_effect=fake_wait_radeon), \
             mock.patch('language_options.prepare', side_effect=fake_prepare), \
             mock.patch('language_options.check_candidate', return_value={'passed': True, 'context': shared_model['default_context']}), \
             mock.patch('language_options.connection', return_value={'base_url': 'http://127.0.0.1:28123/v1', 'model': shared_model['alias'], 'api_key': 'sk-x'}), \
             mock.patch.object(rel, 'verify', side_effect=fake_verify):
            res = rel.submit_race({
                'model': shared_model['id'],
                'context': shared_model['default_context'],
                'candidates': [
                    {'machine': 'radeon'},
                    {'machine': 'colab-a100'},
                ],
                'win_on': 'gpu_acquired',
            })
            self.assertTrue(winner_done.wait(timeout=5.0))
            slow_release.set()
            # Wait for loser rollback daemon thread & job threads to settle
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not unassigned:
                time.sleep(0.03)
            for run in list(mgr.runs.values()):
                if run.thread and run.thread.is_alive():
                    run.thread.join(timeout=3.0)

        self.assertEqual(unassigned, [('token.account2.json', 'm-s-late-loser')])
        batch = rel.data['batches'][res['id']]
        self.assertEqual(batch['race']['state'], 'won')
        self.assertEqual(batch['race']['winner_machine'], 'radeon')
        self.assertEqual(batch['rows'][0]['state'], 'success')
        self.assertEqual(batch['rows'][1]['state'], 'cancelled')

    def test_http_placement_check_race_and_swap_routes(self):
        async def _run():
            with mock.patch.dict('os.environ', {'AETHERHUB_PAUSE_STATUS_PROBES': '1'}, clear=False):
                app = backend_app.create_app(self.config)
                host_hdr = f"127.0.0.1:{self.config['port']}"
                async with TestClient(TestServer(app)) as client:
                    st = await client.get('/api/state', headers={'Host': host_hdr})
                    self.assertEqual(st.status, 200)
                    csrf = (await st.json())['csrf']
                    headers = {'Host': host_hdr, 'Origin': f'http://{host_hdr}', 'X-Workbench-Token': csrf}

                    # Seed one ready service on modelscope-amd (192GB)
                    rel = app.router  # access via delivery on JobManager? Let's call placement-check on idle first
                    r_idle = await client.post(
                        '/api/deployments/placement-check',
                        headers=headers,
                        json={'model': 'deepseek9-q4', 'machine': 'modelscope-amd', 'context': 8192},
                    )
                    self.assertEqual(r_idle.status, 200)
                    idle_body = await r_idle.json()
                    self.assertEqual(idle_body['recommendation'], 'fresh')
                    self.assertEqual(idle_body['total_vram_gib'], 192.0)

                    # Invalid race (<2 candidates) returns 409 Attention
                    r_bad_race = await client.post(
                        '/api/deployments/race',
                        headers=headers,
                        json={'model': 'deepseek9-q4', 'candidates': [{'machine': 'radeon'}]},
                    )
                    self.assertEqual(r_bad_race.status, 409)

                    # Missing target service on /api/services/swap returns 409 Attention
                    r_bad_swap = await client.post(
                        '/api/services/swap',
                        headers=headers,
                        json={'service_id': 'wb-nonexistent', 'model': 'deepseek9-q4'},
                    )
                    self.assertEqual(r_bad_swap.status, 409)

        asyncio.run(_run())


if __name__ == '__main__':
    unittest.main()
