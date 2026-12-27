"""Tests for AetherHub v0.4 cold-start fixes & M2 (Warm Lease v2, anti-churn, artifacts pull, token injection)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

from bootstrap import configuration
from compute import cloud_tasks, colab_runtimes, kaggle as compute_kaggle
from gateway import Attention
import mcp_server

ROOT = Path(__file__).resolve().parent.parent


class ColdStartPackagingAndDeployTests(unittest.TestCase):
    def test_pyproject_bundles_kaggle_and_colab_by_default(self):
        pyp = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf8'))
        deps = pyp['project']['dependencies']
        self.assertTrue(any(d.startswith('kaggle') for d in deps), deps)
        self.assertTrue(any(d.startswith('google-colab-cli') and '3.12' in d for d in deps), deps)

    def test_kaggle_module_imports_requests_for_read_timeout(self):
        import requests
        self.assertTrue(hasattr(compute_kaggle, 'requests'))
        self.assertIs(compute_kaggle.requests, requests)
        self.assertIs(compute_kaggle.requests.exceptions.ReadTimeout, requests.exceptions.ReadTimeout)

    def test_kaggle_api_distinguishes_missing_sdk_from_not_logged_in(self):
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name.startswith('kaggle'):
                raise ModuleNotFoundError("No module named 'kaggle'")
            return real_import(name, *args, **kwargs)

        with mock.patch('builtins.__import__', side_effect=fake_import):
            with self.assertRaises(Attention) as ctx:
                compute_kaggle.kaggle_api({})
        self.assertIn('未安装 kaggle SDK', str(ctx.exception))
        self.assertNotIn('尚未登录', str(ctx.exception))

    def test_mcp_deploy_returns_structured_auth_required_when_unconfigured(self):
        class StubClient:
            def get(self, path):
                if path == '/api/compute/status':
                    return {
                        'platforms': {
                            'radeon': {'login': 'unconfigured', 'runtime': 'stopped'},
                        }
                    }
                return {}

            def post(self, path, body):
                raise AssertionError(f'Should not call POST {path} when target provider is unconfigured')

        srv = mcp_server.AetherHubMcpServer(StubClient())  # type: ignore[arg-type]
        out, is_err = srv.dispatch_tool('aetherhub_deploy', {
            'model': 'qwen35-9b',
            'machine': 'radeon',
        })
        self.assertFalse(is_err)
        self.assertFalse(out['submitted'])
        self.assertTrue(out['auth_required'])
        self.assertEqual(out['provider'], 'radeon')
        self.assertIn('aetherhub_auth_flow', out['next_step'])


class WarmLeaseV2AndAntiChurnTests(unittest.TestCase):
    def _make_registry(self, tmp_dir: Path, clock_box: list[float]):
        events: list[tuple[str, dict]] = []

        def fake_runner(mode: str, payload: dict) -> dict:
            events.append((mode, dict(payload)))
            if mode == 'scan':
                return {
                    'ok': True,
                    'accounts_scanned': ['token.account2.json'],
                    'errors': [],
                    'runtimes': [{
                        'account': 'token.account2.json',
                        'endpoint': 'm-s-a100test',
                        'runtime_id': 'rt-001',
                        'accelerator': 'A100',
                        'ccu_balance': 80.0,
                    }],
                }
            if mode == 'keepalive':
                return {'ok': True, 'gone': False}
            if mode == 'unassign':
                return {'ok': True, 'released': True}
            return {'ok': True}

        cfg = configuration(tmp_dir)
        reg = colab_runtimes.ColabRuntimeRegistry(
            cfg,
            root=tmp_dir,
            runner_fn=fake_runner,
            clock_fn=lambda: clock_box[0],
        )
        return reg, events

    def test_sliding_warm_lease_survives_active_work_and_reaps_after_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = [1_000_000.0]
            reg, _ = self._make_registry(Path(tmp), t)
            adopted = reg.adopt_runtime(
                account='account2',
                endpoint='m-s-a100test',
                owner_project='video-studio',
                sliding_idle_minutes=20,
                hard_ttl_minutes=105,
                auto_unassign=True,
            )
            self.assertEqual(adopted['lease']['lease_policy'], 'sliding_warm')
            self.assertEqual(adopted['lease']['idle_release_sec'], 1200)
            self.assertAlmostEqual(adopted['lease']['hard_remaining_sec'], 6300.0, delta=2.0)

            # At +40 min while batch task is actively running -> sliding clock resets, still alive!
            t[0] += 2400.0
            acts = reg.tick_leases(active_task_endpoints={'m-s-a100test'}, min_tick_interval_sec=0)
            self.assertTrue(any(a['action'] == 'keepalive_active_task' for a in acts))
            self.assertEqual(len(reg.leases_snapshot()), 1)

            # Batch completes; at +10 min idle (within 20m QA warm window) -> stays alive for fast re-roll!
            t[0] += 600.0
            acts2 = reg.tick_leases(active_task_endpoints=set(), min_tick_interval_sec=0)
            self.assertTrue(any(a['action'] == 'keepalive_reserved' for a in acts2))
            self.assertEqual(len(reg.leases_snapshot()), 1)

            # At +21 min idle -> automatically unassigned!
            t[0] += 660.0
            acts3 = reg.tick_leases(active_task_endpoints=set(), min_tick_interval_sec=0)
            self.assertTrue(any(a['action'] == 'auto_unassign_idle_timeout' and a['released'] for a in acts3))
            self.assertEqual(len(reg.leases_snapshot()), 0)

    def test_hard_ttl_dead_man_switch_overrides_hung_active_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = [2_000_000.0]
            reg, _ = self._make_registry(Path(tmp), t)
            reg.adopt_runtime(
                account='account2',
                endpoint='m-s-a100test',
                sliding_idle_minutes=20,
                hard_ttl_minutes=90,
                auto_unassign=True,
            )
            # Even if a hung task remains in active_task_endpoints past 90 minutes, hard TTL forces unassign!
            t[0] += 91 * 60.0
            acts = reg.tick_leases(active_task_endpoints={'m-s-a100test'}, min_tick_interval_sec=0)
            self.assertTrue(any(a['action'] == 'auto_unassign_hard_ttl_expired' and a['released'] for a in acts))
            self.assertEqual(len(reg.leases_snapshot()), 0)

    def test_anti_churn_circuit_breaker_persists_and_decays(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t = [3_000_000.0]
            reg, _ = self._make_registry(root, t)

            s1 = reg.record_churn_event('account2', 'unassign', 'A100')
            self.assertEqual(s1['risk'], 'normal')
            t[0] += 180.0
            s2 = reg.record_churn_event('account2', 'unassign', 'A100')
            self.assertEqual(s2['risk'], 'elevated')
            self.assertIn('滑动空闲租约', s2['warning'])
            t[0] += 180.0
            s3 = reg.record_churn_event('account2', 'unassign', 'A100')
            self.assertEqual(s3['risk'], 'cooldown')
            self.assertGreater(s3['cooldown_remaining_sec'], 1000.0)

            # Reload fresh registry instance from disk -> cooldown persists!
            reg2, _ = self._make_registry(root, t)
            snap = reg2.list_runtimes(force=True)
            self.assertEqual(snap['account_churn']['token.account2.json']['risk'], 'cooldown')

            # Advance past 30-minute sliding window -> risk returns to normal
            t[0] += 2000.0
            self.assertEqual(reg2.account_churn_status('account2')['risk'], 'normal')


class CloudTaskTokenInjectionAndArtifactPullTests(unittest.TestCase):
    def test_server_side_token_injection_never_persists_plaintext_in_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            captured_payloads: list[dict] = []
            synth_hf = 'hf_' + 'v04_server_injected_secret_token'

            class FakeReg:
                def resolve_target_runtime(self, acc='', ep='', force_scan=False):
                    return {'account': 'token.account2.json', 'endpoint': 'm-s-test', 'accelerator': 'A100'}

                def touch_activity(self, ep, **kw):
                    return None

            def fake_colab_io(op, acc, ep, req):
                if op == 'submit':
                    captured_payloads.append(json.loads(req['payload_json']))
                    return {'ok': True, 'pid': 4242}
                return {'ok': True}

            mgr = cloud_tasks.CloudTaskManager(
                cfg,
                root=root,
                colab_registry=FakeReg(),
                colab_io_fn=fake_colab_io,
            )
            with mock.patch('runtime_versions.load_hub_tokens', return_value={'hf_token': synth_hf, 'modelscope_token': ''}):
                res = mgr.submit_task(
                    target='colab',
                    command='echo hi',
                    downloads=[
                        {'url': 'https://huggingface.co/org/repo/resolve/main/model.gguf', 'filename': 'model.gguf'},
                        {'url': 'https://example.com/public.bin', 'filename': 'public.bin'},
                    ],
                    inject_tokens=['hf'],
                    artifact_dir='/content/out',
                    artifact_glob='*.mp4',
                )
            self.assertTrue(res['submitted'])
            self.assertEqual(res['task']['injected_tokens'], ['hf'])
            # Remote payload got HF_TOKEN + Authorization header ONLY for huggingface.co
            self.assertEqual(captured_payloads[0]['env']['HF_TOKEN'], synth_hf)
            self.assertEqual(
                captured_payloads[0]['downloads'][0]['headers']['Authorization'],
                f'Bearer {synth_hf}',
            )
            self.assertNotIn('headers', captured_payloads[0]['downloads'][1])
            # Local persisted ledger & public API output contain ZERO plaintext secret
            ledger_raw = (root / 'private' / 'cloud-tasks.json').read_text(encoding='utf8')
            self.assertNotIn(synth_hf, ledger_raw)
            self.assertNotIn(synth_hf, json.dumps(res))

            # Unknown token name must be rejected
            with self.assertRaises(Attention):
                mgr.submit_task(target='colab', command='echo x', inject_tokens=['aws_secret'])

    def test_remote_runner_scrubs_payload_injects_hardware_env_and_scans_atomic_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            task_dir = root / 'task_run'
            work_dir = root / 'work'
            art_dir = work_dir / 'out'
            task_dir.mkdir()
            work_dir.mkdir()

            import hashlib
            synth_secret = 'hf_' + 'scrub_me_after_boot_999'
            expected_sha = hashlib.sha256(synth_secret.encode('utf8')).hexdigest()
            child_script = (
                'import hashlib, json, os, pathlib\n'
                'out = pathlib.Path(os.environ["AETHERHUB_ARTIFACT_DIR"])\n'
                '(out / "clip_01.mp4").write_bytes(b"MP4_DATA_ONE")\n'
                '(out / "clip_02.mp4.part").write_bytes(b"INCOMPLETE_PART")\n'
                '(out / "note.txt").write_text("ignored by glob", encoding="utf8")\n'
                'pathlib.Path(os.environ["AETHERHUB_PROGRESS_FILE"]).write_text(\n'
                '    json.dumps({"completed": 1, "total": 2, "current": "clip_01"}), encoding="utf8"\n'
                ')\n'
                'print("TIER=" + os.environ["AETHERHUB_PRECISION_TIER"])\n'
                'got_sha = hashlib.sha256(os.environ.get("HF_TOKEN", "").encode("utf8")).hexdigest()\n'
                'print("HAS_HF=" + str(got_sha == ' + repr(expected_sha) + '))\n'
            )
            payload = {
                'task_id': 't_local_runner_1',
                'command': '',
                'script': child_script,
                'downloads': [],
                'workdir': str(work_dir),
                'use_drive_cache': False,
                'artifact_dir': str(art_dir),
                'artifact_glob': '*.mp4',
                'env': {'HF_TOKEN': synth_secret},
            }
            (task_dir / 'payload.json').write_text(json.dumps(payload), encoding='utf8')
            (task_dir / 'runner.py').write_text(cloud_tasks.REMOTE_TASK_RUNNER_PY, encoding='utf8')

            proc = subprocess.run(
                [sys.executable, '-u', str(task_dir / 'runner.py')],
                cwd=str(task_dir),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # 1. Sensitive env scrubbed from payload.json on disk
            scrubbed = (task_dir / 'payload.json').read_text(encoding='utf8')
            self.assertNotIn(synth_secret, scrubbed)
            self.assertIn('[REDACTED]', scrubbed)

            # 2. Child script received HF_TOKEN & hardware precision tier
            log_text = (task_dir / 'task.log').read_text(encoding='utf8')
            self.assertIn('HAS_HF=True', log_text)
            self.assertIn('TIER=', log_text)

            # 3. status.json includes progress, hardware, and ONLY finalized *.mp4 (skipping .part and .txt)
            st = json.loads((task_dir / 'status.json').read_text(encoding='utf8'))
            self.assertEqual(st['stage'], 'completed')
            self.assertEqual(st['progress']['completed'], 1)
            self.assertIn('precision_tier', st['hardware'])
            rel_paths = [a['rel_path'] for a in st['artifacts']]
            self.assertEqual(rel_paths, ['clip_01.mp4'])

    def test_incremental_artifact_pull_skips_existing_and_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            dest = root / 'local_out'
            remote_artifacts = [
                {'rel_path': 'S01.mp4', 'remote_path': '/content/out/S01.mp4', 'size_bytes': 10, 'ready': True},
                {'rel_path': '../evil.mp4', 'remote_path': '/content/evil.mp4', 'size_bytes': 10, 'ready': True},
            ]
            fetched_calls: list[str] = []

            class FakeReg:
                def __init__(self):
                    self.touches = 0

                def resolve_target_runtime(self, acc='', ep='', force_scan=False):
                    return {'account': 'token.account2.json', 'endpoint': 'm-s-pull', 'accelerator': 'A100'}

                def touch_activity(self, ep, **kw):
                    self.touches += 1

            fake_reg = FakeReg()

            def fake_colab_io(op, acc, ep, req):
                if op == 'submit':
                    return {'ok': True, 'pid': 100}
                if op == 'poll':
                    return {'ok': True, 'status': {'stage': 'running', 'artifacts': list(remote_artifacts)}, 'log_tail': ''}
                if op == 'fetch_file':
                    fetched_calls.append(req['remote_path'])
                    p = Path(req['local_dest'])
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b'0123456789')
                    return {'ok': True, 'bytes': 10, 'local_dest': str(p)}
                return {'ok': True}

            mgr = cloud_tasks.CloudTaskManager(
                cfg,
                root=root,
                colab_registry=fake_reg,
                colab_io_fn=fake_colab_io,
            )
            with mock.patch.dict(os.environ, {'AETHERHUB_ARTIFACT_EXPORT_ROOTS': str(dest)}):
                sub = mgr.submit_task(target='colab', command='run', artifact_dir='/content/out', local_pull_dir=str(dest))
                tid = sub['task']['task_id']

                # First pull downloads S01.mp4 and ignores ../evil.mp4
                p1 = mgr.pull_artifacts(tid)
                self.assertTrue(p1['ok'])
                self.assertEqual(p1['pulled_now_count'], 1)
                self.assertEqual(p1['skipped_existing'], 0)
                self.assertTrue((dest / 'S01.mp4').is_file())
                self.assertFalse((root / 'evil.mp4').exists())

                # Second pull with no new artifacts skips S01.mp4 completely
                p2 = mgr.pull_artifacts(tid)
                self.assertEqual(p2['pulled_now_count'], 0)
                self.assertEqual(p2['skipped_existing'], 1)

                # New artifact S02.mp4 finishes -> pulls ONLY S02.mp4 incrementally!
                remote_artifacts.append(
                    {'rel_path': 'S02.mp4', 'remote_path': '/content/out/S02.mp4', 'size_bytes': 10, 'ready': True}
                )
                p3 = mgr.pull_artifacts(tid)
                self.assertEqual(p3['pulled_now_count'], 1)
                self.assertEqual(p3['skipped_existing'], 1)
                self.assertEqual(p3['total_pulled'], 2)
                self.assertEqual(fetched_calls, ['/content/out/S01.mp4', '/content/out/S02.mp4'])


if __name__ == '__main__':
    unittest.main()
