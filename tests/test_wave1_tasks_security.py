"""Wave 1 non-mock contract & security regression tests for C3 and C7.

Covers:
- C3-1: Official HF_TOKEN never leaks to hf-mirror.com or non-official hosts across
        model_artifacts.py, hf_hub.py (including redirects), compute/radeon_apps.py, and compute/cloud_tasks.py.
- C3-2: pull_artifacts local export whitelist sandbox, symlink escape blocking, non-task overwrite protection,
        remote _scan_artifacts symlink skipping, and remote_path containment enforcement.
- C7:   CloudTaskManager SSH end-to-end contract through REAL ssh_compute.remote() &
        ssh_compute.stream_remote_file() (submit / poll / pull_artifacts / cancel_task),
        Colab _colab_io tiered timeouts (fetch_file >= 600s), and remote _run_downloads
        .aria2 incomplete partial rejection + atomic .part -> os.replace promotion.
"""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import requests

from bootstrap import configuration
from compute import cloud_tasks, radeon_apps
from gateway import Attention
import hf_hub
import model_artifacts
import ssh_compute

ROOT = Path(__file__).resolve().parent.parent


def _synth_hf_token(tag: str = 'wave1') -> str:
    """Build a synthetic HF token at runtime so no literal secret prefix+body exists in source."""
    return '_'.join(['hf', 'synth', tag, 'token0001'])


def _can_create_symlinks(base_dir: Path) -> bool:
    probe_src = base_dir / '.sym_src_probe'
    probe_lnk = base_dir / '.sym_lnk_probe'
    try:
        probe_src.write_text('ok', encoding='utf8')
        os.symlink(probe_src, probe_lnk)
        return probe_lnk.is_symlink()
    except OSError:
        return False
    finally:
        probe_lnk.unlink(missing_ok=True)
        probe_src.unlink(missing_ok=True)


class C3HfTokenIsolationTests(unittest.TestCase):
    def test_model_artifacts_auth_hosts_exclude_hf_mirror_and_plain_http(self):
        tok = _synth_hf_token('ma')
        art = {'_hf_token': tok, 'repository': 'org/repo', 'revision': 'a' * 40, 'filename': 'm.gguf'}

        self.assertEqual(model_artifacts._HF_AUTH_HOSTS, {'huggingface.co', 'www.huggingface.co'})
        self.assertNotIn('hf-mirror.com', model_artifacts._HF_AUTH_HOSTS)

        self.assertEqual(
            model_artifacts._auth_token_for_url('https://huggingface.co/org/repo/resolve/main/m.gguf', art),
            tok,
        )
        self.assertEqual(
            model_artifacts._auth_token_for_url('https://www.huggingface.co/org/repo/resolve/main/m.gguf', art),
            tok,
        )
        self.assertEqual(
            model_artifacts._auth_token_for_url('https://hf-mirror.com/org/repo/resolve/main/m.gguf', art),
            '',
        )
        self.assertEqual(
            model_artifacts._auth_headers('https://hf-mirror.com/org/repo/resolve/main/m.gguf', art),
            {},
        )
        self.assertEqual(
            model_artifacts._auth_token_for_url('http://huggingface.co/org/repo/resolve/main/m.gguf', art),
            '',
        )
        self.assertEqual(
            model_artifacts._auth_token_for_url('https://evil.example.com/huggingface.co/m.gguf', art),
            '',
        )

    def test_model_artifacts_ensure_artifact_failover_strips_auth_on_mirror(self):
        tok = _synth_hf_token('failover')
        payload = b'GGUF-MIRROR-FALLBACK-OK'
        art = {
            'repository': 'org/repo',
            'revision': 'a' * 40,
            'filename': 'm.gguf',
            'bytes': len(payload),
            'sha256': hashlib.sha256(payload).hexdigest(),
            '_hf_token': tok,
        }
        seen_calls: list[tuple[str, dict]] = []

        class _Resp:
            def __init__(self, status_code: int, body: bytes = b''):
                self.status_code = status_code
                self.headers = {}
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise requests.HTTPError(f'HTTP {self.status_code}')

            def iter_content(self, _chunk_size):
                yield self._body

        class _Client:
            def get(self, url, headers=None, **_kw):
                seen_calls.append((url, dict(headers or {})))
                if 'huggingface.co' in url:
                    return _Resp(503)
                return _Resp(200, payload)

        with tempfile.TemporaryDirectory() as tmp, mock.patch('model_artifacts.time.sleep'):
            dst = Path(tmp) / 'm.gguf'
            out = model_artifacts.ensure_artifact(_Client(), art, dst, parallel=False)
            self.assertEqual(out.read_bytes(), payload)

        self.assertEqual(len(seen_calls), 2)
        hf_url, hf_hdrs = seen_calls[0]
        mirror_url, mirror_hdrs = seen_calls[1]
        self.assertIn('huggingface.co', hf_url)
        self.assertEqual(hf_hdrs.get('Authorization'), f'Bearer {tok}')
        self.assertIn('hf-mirror.com', mirror_url)
        self.assertNotIn('Authorization', mirror_hdrs)

    def test_model_artifacts_hf_hub_download_disables_token_when_hf_endpoint_is_mirror(self):
        tok = _synth_hf_token('hubdl')
        captured_tokens: list[object] = []

        class _FakeHfHubMod:
            @staticmethod
            def hf_hub_download(**kwargs):
                captured_tokens.append(kwargs.get('token'))
                dst = Path(kwargs['local_dir']) / kwargs['filename']
                dst.write_bytes(b'12345')
                return str(dst)

        art = {'repository': 'org/repo', 'revision': 'a' * 40, 'filename': 'm.gguf', '_hf_token': tok}
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / 'm1.gguf.part'
            with mock.patch.dict(sys.modules, {'huggingface_hub': _FakeHfHubMod}), \
                    mock.patch.dict(os.environ, {'HF_ENDPOINT': 'https://hf-mirror.com', 'HF_TOKEN': tok}):
                ok1 = model_artifacts._download_with_hf_hub(art, p1, 5, lambda *a, **k: None)
            self.assertTrue(ok1)
            self.assertIs(captured_tokens[-1], False)

            p2 = Path(tmp) / 'm2.gguf.part'
            with mock.patch.dict(sys.modules, {'huggingface_hub': _FakeHfHubMod}), \
                    mock.patch.dict(os.environ, {'HF_ENDPOINT': 'https://huggingface.co', 'HF_TOKEN': tok}):
                ok2 = model_artifacts._download_with_hf_hub(art, p2, 5, lambda *a, **k: None)
            self.assertTrue(ok2)
            self.assertEqual(captured_tokens[-1], tok)

    def test_hf_hub_never_sends_hf_token_to_mirror_on_inspect_space_search_or_redirect(self):
        tok = _synth_hf_token('hfhub')
        recorded: list[tuple[str, str | None]] = []

        sample_repo_payload = {
            'id': 'Org/Demo-GGUF',
            'sha': 'a' * 40,
            'tags': ['gguf'],
            'siblings': [
                {'rfilename': 'Demo-Q4_K_M.gguf', 'lfs': {'sha256': '1' * 64, 'size': 4 * 1024**3}},
            ],
        }
        sample_space_payload = {
            'id': 'Org/Demo-Space',
            'sdk': 'gradio',
            'sha': 'b' * 40,
            'cardData': {'title': 'Demo', 'license': 'mit'},
        }

        class _FakeResp:
            def __init__(self, status_code=200, data=None, headers=None):
                self.status_code = status_code
                self._data = data or {}
                self.headers = headers or {}

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise requests.HTTPError(f'HTTP {self.status_code}')

            def json(self):
                return self._data

            def close(self):
                pass

        # 1) Mirror preference & failover across inspect_hf_repo, inspect_hf_space, and companion search
        class _RecorderClient:
            def __init__(self, fail_official=False, fail_mirror_403=False, mode='repo'):
                self.fail_official = fail_official
                self.fail_mirror_403 = fail_mirror_403
                self.mode = mode

            def get(self, url, headers=None, **_kw):
                auth = (headers or {}).get('Authorization')
                recorded.append((url, auth))
                if 'hf-mirror.com' in url:
                    if self.fail_mirror_403:
                        return _FakeResp(403)
                    if self.mode == 'space':
                        return _FakeResp(200, sample_space_payload)
                    if self.mode == 'search':
                        return _FakeResp(200, [{'id': 'bartowski/Demo-GGUF'}])
                    return _FakeResp(200, sample_repo_payload)
                if self.fail_official:
                    return _FakeResp(503)
                if self.mode == 'space':
                    return _FakeResp(200, sample_space_payload)
                if self.mode == 'search':
                    return _FakeResp(200, [{'id': 'bartowski/Demo-GGUF'}])
                return _FakeResp(200, sample_repo_payload)

        with mock.patch('hf_hub._resolve_hub_tokens', return_value={'hf_token': tok, 'modelscope_token': ''}):
            # Failover from huggingface.co -> hf-mirror.com
            recorded.clear()
            res = hf_hub.inspect_hf_repo('Org/Demo-GGUF', mirror_preference='auto', http_client=_RecorderClient(fail_official=True))
            self.assertEqual(res['metadata_source'], 'hf-mirror.com')
            self.assertEqual(recorded[0][1], f'Bearer {tok}')
            self.assertIn('hf-mirror.com', recorded[1][0])
            self.assertIsNone(recorded[1][1])

            # Gated repo with mirror_preference='mirror': mirror gets NO token -> 403 -> falls back to official WITH token
            recorded.clear()
            res2 = hf_hub.inspect_hf_repo('Org/Demo-GGUF', mirror_preference='mirror', http_client=_RecorderClient(fail_mirror_403=True))
            self.assertEqual(res2['metadata_source'], 'huggingface.co')
            self.assertIn('hf-mirror.com', recorded[0][0])
            self.assertIsNone(recorded[0][1])
            self.assertIn('huggingface.co', recorded[1][0])
            self.assertEqual(recorded[1][1], f'Bearer {tok}')

            # Space inspection failover
            recorded.clear()
            sp = hf_hub.inspect_hf_space('space:Org/Demo-Space', mirror_preference='auto', http_client=_RecorderClient(fail_official=True, mode='space'))
            self.assertEqual(sp['metadata_source'], 'hf-mirror.com')
            self.assertEqual(recorded[0][1], f'Bearer {tok}')
            self.assertIsNone(recorded[1][1])

            # Companion repo search on mirror
            recorded.clear()
            hits = hf_hub._search_hf_companion_repos('Demo', mirror_preference='mirror', http_client=_RecorderClient(mode='search'))
            self.assertEqual(hits, ['bartowski/Demo-GGUF'])
            self.assertIn('hf-mirror.com', recorded[0][0])
            self.assertIsNone(recorded[0][1])

            # Direct _metadata_response call with mirror URL strips token even if caller accidentally passed one
            recorded.clear()
            hf_hub._metadata_response(_RecorderClient(), 'https://hf-mirror.com/api/models/Org/Demo', False, auth_token=tok)
            self.assertIsNone(recorded[0][1])

        # 2) Redirect guard on genuine requests.Session: strips Authorization on cross-host or HTTP downgrade redirects
        redirect_hops: list[tuple[str, str | None]] = []

        def fake_send(prepared_req, **_kwargs):
            redirect_hops.append((prepared_req.url, prepared_req.headers.get('Authorization')))
            if prepared_req.url.startswith('https://huggingface.co/hop-to-mirror'):
                return _FakeResp(302, headers={'Location': 'https://hf-mirror.com/api/models/Org/Demo'})
            if prepared_req.url.startswith('https://huggingface.co/hop-to-http'):
                return _FakeResp(302, headers={'Location': 'http://huggingface.co/api/models/Org/Demo'})
            if prepared_req.url.startswith('https://huggingface.co/hop-to-www'):
                return _FakeResp(302, headers={'Location': 'https://www.huggingface.co/api/models/Org/Demo'})
            return _FakeResp(200, sample_repo_payload)

        with requests.Session() as sess, mock.patch.object(requests.Session, 'send', side_effect=fake_send):
            redirect_hops.clear()
            hf_hub._metadata_response(sess, 'https://huggingface.co/hop-to-mirror', False, auth_token=tok)
            self.assertEqual(redirect_hops[0][1], f'Bearer {tok}')
            self.assertEqual(redirect_hops[1][0], 'https://hf-mirror.com/api/models/Org/Demo')
            self.assertIsNone(redirect_hops[1][1])

            redirect_hops.clear()
            hf_hub._metadata_response(sess, 'https://huggingface.co/hop-to-http', False, auth_token=tok)
            self.assertEqual(redirect_hops[0][1], f'Bearer {tok}')
            self.assertEqual(redirect_hops[1][0], 'http://huggingface.co/api/models/Org/Demo')
            self.assertIsNone(redirect_hops[1][1])

            redirect_hops.clear()
            hf_hub._metadata_response(sess, 'https://huggingface.co/hop-to-www', False, auth_token=tok)
            self.assertEqual(redirect_hops[0][1], f'Bearer {tok}')
            self.assertEqual(redirect_hops[1][0], 'https://www.huggingface.co/api/models/Org/Demo')
            self.assertEqual(redirect_hops[1][1], f'Bearer {tok}')

    def test_radeon_apps_runners_strip_hf_token_on_default_mirror_and_preserve_on_official(self):
        tok = _synth_hf_token('radeon')

        # Pure helper check
        cleaned_default = radeon_apps.sanitize_hf_mirror_env({'HF_TOKEN': tok, 'HUGGING_FACE_HUB_TOKEN': tok})
        self.assertEqual(cleaned_default['HF_ENDPOINT'], 'https://hf-mirror.com')
        self.assertNotIn('HF_TOKEN', cleaned_default)
        self.assertNotIn('HUGGING_FACE_HUB_TOKEN', cleaned_default)
        self.assertEqual(cleaned_default['HF_HUB_DISABLE_IMPLICIT_TOKEN'], '1')

        cleaned_official = radeon_apps.sanitize_hf_mirror_env({
            'HF_ENDPOINT': 'https://huggingface.co',
            'HF_TOKEN': tok,
        })
        self.assertEqual(cleaned_official['HF_TOKEN'], tok)
        self.assertNotIn('HF_HUB_DISABLE_IMPLICIT_TOKEN', cleaned_official)

        # Real execution of generated _generic_space_runner_code
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            space_dir = root / 'space'
            space_dir.mkdir()
            weight_dir = root / 'weights'
            dump_file = root / 'captured_env.json'
            (space_dir / 'app.py').write_text(
                'import json, os, pathlib\n'
                f'pathlib.Path({repr(str(dump_file))}).write_text(json.dumps(dict(os.environ)), encoding="utf8")\n',
                encoding='utf8',
            )
            spec = {'remote_root': str(root), 'remote_port': 18610}
            runner_path = root / 'webapp-runner.py'
            runner_path.write_text(radeon_apps._generic_space_runner_code(spec, str(weight_dir)), encoding='utf8')

            # Case A: default HF_ENDPOINT (hf-mirror.com) -> HF_TOKEN stripped!
            env_mirror = dict(os.environ)
            env_mirror.pop('HF_ENDPOINT', None)
            env_mirror['HF_TOKEN'] = tok
            env_mirror['HUGGING_FACE_HUB_TOKEN'] = tok
            proc_a = subprocess.run([sys.executable, str(runner_path)], env=env_mirror, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc_a.returncode, 0, msg=proc_a.stderr)
            got_a = json.loads(dump_file.read_text(encoding='utf8'))
            self.assertEqual(got_a['HF_ENDPOINT'], 'https://hf-mirror.com')
            self.assertNotIn('HF_TOKEN', got_a)
            self.assertNotIn('HUGGING_FACE_HUB_TOKEN', got_a)
            self.assertEqual(got_a.get('HF_HUB_DISABLE_IMPLICIT_TOKEN'), '1')

            # Case B: explicit official https://huggingface.co -> HF_TOKEN preserved!
            dump_file.unlink()
            env_official = dict(os.environ)
            env_official['HF_ENDPOINT'] = 'https://huggingface.co'
            env_official['HF_TOKEN'] = tok
            proc_b = subprocess.run([sys.executable, str(runner_path)], env=env_official, capture_output=True, text=True, timeout=20)
            self.assertEqual(proc_b.returncode, 0, msg=proc_b.stderr)
            got_b = json.loads(dump_file.read_text(encoding='utf8'))
            self.assertEqual(got_b['HF_ENDPOINT'], 'https://huggingface.co')
            self.assertEqual(got_b.get('HF_TOKEN'), tok)

        # Real execution of generated _diffusers_image_runner_code with lightweight stub packages
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stub_pkgs = root / 'stubs'
            stub_pkgs.mkdir()
            report_file = root / 'diffusers_report.json'
            (stub_pkgs / 'torch.py').write_text(
                'bfloat16 = "bf16"\nfloat32 = "fp32"\n'
                'class cuda:\n'
                '    @staticmethod\n'
                '    def is_available(): return False\n',
                encoding='utf8',
            )
            (stub_pkgs / 'diffusers.py').write_text(
                'import json, os, pathlib\n'
                'class _Pipe:\n'
                '    def to(self, _d): return self\n'
                'class AutoPipelineForText2Image:\n'
                '    @staticmethod\n'
                '    def from_pretrained(repo_id, **kwargs):\n'
                f'        pathlib.Path({repr(str(report_file))}).write_text(json.dumps({{\n'
                '            "repo_id": repo_id,\n'
                '            "token_arg": kwargs.get("token"),\n'
                '            "hf_endpoint": os.environ.get("HF_ENDPOINT"),\n'
                '            "hf_token_env": os.environ.get("HF_TOKEN"),\n'
                '            "disable_implicit": os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN"),\n'
                '        }), encoding="utf8")\n'
                '        return _Pipe()\n'
                'DiffusionPipeline = AutoPipelineForText2Image\n',
                encoding='utf8',
            )
            (stub_pkgs / 'gradio.py').write_text(
                'class _Dummy:\n'
                '    def __enter__(self): return self\n'
                '    def __exit__(self, *a): return False\n'
                '    def click(self, *a, **k): pass\n'
                '    def launch(self, *a, **k): pass\n'
                'Blocks = Row = Column = Markdown = Textbox = Slider = Number = Button = Image = lambda *a, **k: _Dummy()\n',
                encoding='utf8',
            )
            diff_runner = root / 'diffusers-runner.py'
            diff_runner.write_text(
                radeon_apps._diffusers_image_runner_code({'space_id': 'org/img-model', 'remote_port': 18611}, str(root / 'w')),
                encoding='utf8',
            )

            env_m = dict(os.environ)
            env_m.pop('HF_ENDPOINT', None)
            env_m['HF_TOKEN'] = tok
            env_m['PYTHONPATH'] = str(stub_pkgs) + (os.pathsep + env_m['PYTHONPATH'] if env_m.get('PYTHONPATH') else '')
            p_m = subprocess.run([sys.executable, str(diff_runner)], env=env_m, capture_output=True, text=True, timeout=20)
            self.assertEqual(p_m.returncode, 0, msg=p_m.stderr)
            rep_m = json.loads(report_file.read_text(encoding='utf8'))
            self.assertEqual(rep_m['hf_endpoint'], 'https://hf-mirror.com')
            self.assertIsNone(rep_m['hf_token_env'])
            self.assertIs(rep_m['token_arg'], False)
            self.assertEqual(rep_m['disable_implicit'], '1')

            env_o = dict(env_m)
            env_o['HF_ENDPOINT'] = 'https://huggingface.co'
            env_o['HF_TOKEN'] = tok
            p_o = subprocess.run([sys.executable, str(diff_runner)], env=env_o, capture_output=True, text=True, timeout=20)
            self.assertEqual(p_o.returncode, 0, msg=p_o.stderr)
            rep_o = json.loads(report_file.read_text(encoding='utf8'))
            self.assertEqual(rep_o['hf_endpoint'], 'https://huggingface.co')
            self.assertEqual(rep_o['hf_token_env'], tok)
            self.assertIsNone(rep_o['token_arg'])

    def test_cloud_tasks_auto_hf_header_excludes_hf_mirror_and_plain_http(self):
        tok = _synth_hf_token('ctdl')
        captured: list[dict] = []

        class _Reg:
            def resolve_target_runtime(self, *_a, **_kw):
                return {'account': 'token.account1.json', 'endpoint': 'm-s-ep', 'accelerator': 'A100'}

            def touch_activity(self, *_a, **_kw):
                return None

        def fake_io(op, _acc, _ep, req):
            if op == 'submit':
                captured.append(json.loads(req['payload_json']))
                return {'ok': True, 'pid': 99}
            return {'ok': True}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = cloud_tasks.CloudTaskManager(configuration(root), root=root, colab_registry=_Reg(), colab_io_fn=fake_io)
            with mock.patch('runtime_versions.load_hub_tokens', return_value={'hf_token': tok, 'modelscope_token': ''}):
                mgr.submit_task(
                    target='colab',
                    command='true',
                    inject_tokens=['hf'],
                    downloads=[
                        {'url': 'https://huggingface.co/org/repo/resolve/main/a.gguf', 'filename': 'a.gguf'},
                        {'url': 'https://hf-mirror.com/org/repo/resolve/main/b.gguf', 'filename': 'b.gguf'},
                        {'url': 'http://huggingface.co/org/repo/resolve/main/c.gguf', 'filename': 'c.gguf'},
                    ],
                )
        dls = captured[0]['downloads']
        self.assertEqual(dls[0].get('headers', {}).get('Authorization'), f'Bearer {tok}')
        self.assertNotIn('headers', dls[1])
        self.assertNotIn('headers', dls[2])


class C3ArtifactPullSandboxAndSymlinkTests(unittest.TestCase):
    def _make_colab_mgr(self, root: Path, remote_artifacts: list[dict], fetched_calls: list[dict]):
        class _Reg:
            def resolve_target_runtime(self, *_a, **_kw):
                return {'account': 'token.account1.json', 'endpoint': 'm-s-sandbox', 'accelerator': 'A100'}

            def touch_activity(self, *_a, **_kw):
                return None

        def fake_io(op, _acc, _ep, req):
            if op == 'submit':
                return {'ok': True, 'pid': 200}
            if op == 'poll':
                return {'ok': True, 'status': {'stage': 'completed', 'artifacts': list(remote_artifacts)}, 'log_tail': ''}
            if op == 'fetch_file':
                fetched_calls.append(dict(req))
                p = Path(req['local_dest'])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b'NEW_ARTIFACT_BYTES')
                return {'ok': True, 'bytes': 18, 'local_dest': str(p)}
            return {'ok': True}

        return cloud_tasks.CloudTaskManager(configuration(root), root=root, colab_registry=_Reg(), colab_io_fn=fake_io)

    def test_pull_artifacts_default_sandbox_whitelist_traversal_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / 'outside_forbidden'
            outside.mkdir()
            whitelisted = root / 'approved_exports'
            whitelisted.mkdir()
            (whitelisted / 'existing.mp4').write_bytes(b'PRECIOUS_USER_FILE')

            fetched: list[dict] = []
            artifacts = [
                {'rel_path': 'clip.mp4', 'remote_path': '/content/out/clip.mp4', 'size_bytes': 18, 'ready': True},
                {'rel_path': 'existing.mp4', 'remote_path': '/content/out/existing.mp4', 'size_bytes': 18, 'ready': True},
            ]
            mgr = self._make_colab_mgr(root, artifacts, fetched)

            # 1) Unapproved local_pull_dir rejected at submit_task
            with self.assertRaises(Attention):
                mgr.submit_task(target='colab', command='run', artifact_dir='/content/out', local_pull_dir=str(outside))

            # 2) Parent traversal rejected at submit_task
            with self.assertRaises(Attention):
                mgr.submit_task(
                    target='colab',
                    command='run',
                    artifact_dir='/content/out',
                    local_pull_dir=str(root / 'private' / 'task-artifacts' / '..' / 'escape'),
                )

            # 3) Repo source root rejected even if someone tries to whitelist it
            with mock.patch.dict(os.environ, {'AETHERHUB_ARTIFACT_EXPORT_ROOTS': str(ROOT)}):
                with self.assertRaises(Attention):
                    mgr.submit_task(target='colab', command='run', artifact_dir='/content/out', local_pull_dir=str(ROOT))

            # 4) Default pull locks into <root>/private/task-artifacts/<task_id> and overwrites within dedicated dir
            sub = mgr.submit_task(target='colab', command='run', artifact_dir='/content/out')
            tid = sub['task']['task_id']
            default_dir = (root / 'private' / 'task-artifacts' / tid).resolve()
            default_dir.mkdir(parents=True, exist_ok=True)
            (default_dir / 'existing.mp4').write_bytes(b'OLD_TASK_VERSION')

            res_def = mgr.pull_artifacts(tid)
            self.assertTrue(res_def['ok'], res_def)
            self.assertEqual(Path(res_def['dest_dir']).resolve(), default_dir)
            self.assertEqual((default_dir / 'clip.mp4').read_bytes(), b'NEW_ARTIFACT_BYTES')
            self.assertEqual((default_dir / 'existing.mp4').read_bytes(), b'NEW_ARTIFACT_BYTES')

            # 5) Unapproved dest_dir rejected on pull_artifacts
            with self.assertRaises(Attention):
                mgr.pull_artifacts(tid, dest_dir=str(outside), refresh=False)

            # 6) Whitelisted shared export root refuses silent overwrite of pre-existing non-task files
            sub2 = mgr.submit_task(target='colab', command='run', artifact_dir='/content/out')
            tid2 = sub2['task']['task_id']
            with mock.patch.dict(os.environ, {'AETHERHUB_ARTIFACT_EXPORT_ROOTS': str(whitelisted)}):
                res_shared = mgr.pull_artifacts(tid2, dest_dir=str(whitelisted))
            self.assertFalse(res_shared['ok'])
            self.assertEqual(res_shared['pulled_now_count'], 1)
            self.assertEqual((whitelisted / 'clip.mp4').read_bytes(), b'NEW_ARTIFACT_BYTES')
            self.assertEqual((whitelisted / 'existing.mp4').read_bytes(), b'PRECIOUS_USER_FILE')
            self.assertTrue(any('refused_overwrite_existing_file' in e['error'] for e in res_shared['errors']))

    def test_pull_artifacts_blocks_local_symlink_escape_and_remote_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / 'outside_target'
            outside.mkdir()
            fetched: list[dict] = []
            forged_artifacts = [
                {'rel_path': 'steal.txt', 'remote_path': '/etc/passwd', 'size_bytes': 100, 'ready': True},
                {'rel_path': 'dotdot.txt', 'remote_path': '/content/out/../../etc/shadow', 'size_bytes': 100, 'ready': True},
                {'rel_path': 'alias.mp4', 'remote_path': '/content/out/other_secret.bin', 'size_bytes': 100, 'ready': True},
                {'rel_path': 'legit.mp4', 'remote_path': '/content/out/legit.mp4', 'size_bytes': 18, 'ready': True},
            ]
            mgr = self._make_colab_mgr(root, forged_artifacts, fetched)
            sub = mgr.submit_task(target='colab', command='run', artifact_dir='/content/out')
            tid = sub['task']['task_id']

            res = mgr.pull_artifacts(tid)
            self.assertFalse(res['ok'])
            self.assertEqual(res['pulled_now_count'], 1)
            self.assertEqual([c['remote_path'] for c in fetched], ['/content/out/legit.mp4'])
            self.assertEqual(len(res['errors']), 3)

            # Local symlink escape inside allowed export root MUST be rejected
            if _can_create_symlinks(root):
                allowed = root / 'private' / 'task-artifacts'
                allowed.mkdir(parents=True, exist_ok=True)
                sym_dir = allowed / 'escape_link'
                os.symlink(outside, sym_dir, target_is_directory=True)
                with self.assertRaises(Attention):
                    mgr.pull_artifacts(tid, dest_dir=str(sym_dir), refresh=False)

                # File symlink placed inside task's dedicated dir pointing outside MUST be rejected
                sub2 = mgr.submit_task(target='colab', command='run', artifact_dir='/content/out')
                tid2 = sub2['task']['task_id']
                task_dir = root / 'private' / 'task-artifacts' / tid2
                task_dir.mkdir(parents=True, exist_ok=True)
                victim = outside / 'victim.txt'
                victim.write_bytes(b'ORIGINAL')
                os.symlink(victim, task_dir / 'legit.mp4')
                fetched.clear()
                res2 = mgr.pull_artifacts(tid2)
                self.assertEqual(victim.read_bytes(), b'ORIGINAL')
                self.assertTrue(any('local_symlink_rejected' in e['error'] for e in res2['errors']))

    def test_remote_scan_artifacts_skips_file_and_directory_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            if not _can_create_symlinks(root):
                self.skipTest('OS disallows creating symlinks without elevated privileges')

            task_dir = root / 'task'
            work_dir = root / 'work'
            art_dir = work_dir / 'out'
            outside_dir = root / 'secret_dir'
            task_dir.mkdir()
            art_dir.mkdir(parents=True)
            outside_dir.mkdir()

            secret_file = outside_dir / 'secret.mp4'
            secret_file.write_bytes(b'TOP_SECRET_DATA')
            (art_dir / 'real.mp4').write_bytes(b'LEGIT_CLIP_DATA')
            os.symlink(secret_file, art_dir / 'file_link.mp4')
            os.symlink(outside_dir, art_dir / 'dir_link', target_is_directory=True)

            payload = {
                'task_id': 't_sym_scan_01',
                'command': '',
                'script': 'print("scan done")',
                'downloads': [],
                'workdir': str(work_dir),
                'use_drive_cache': False,
                'artifact_dir': str(art_dir),
                'artifact_glob': '*.mp4',
                'env': {},
            }
            (task_dir / 'payload.json').write_text(json.dumps(payload), encoding='utf8')
            (task_dir / 'runner.py').write_text(cloud_tasks.REMOTE_TASK_RUNNER_PY, encoding='utf8')

            proc = subprocess.run([sys.executable, '-u', str(task_dir / 'runner.py')], cwd=str(task_dir), capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            st = json.loads((task_dir / 'status.json').read_text(encoding='utf8'))
            self.assertEqual([a['rel_path'] for a in st['artifacts']], ['real.mp4'])


class C7SshRealContractTimeoutAndAria2Tests(unittest.TestCase):
    def _local_ssh_sim_command(self, _alias: str) -> list[str]:
        """Run the exact stdin Python payload in a real child process via ssh_compute.remote / stream_remote_file."""
        return [
            sys.executable,
            '-c',
            "import sys; exec(compile(sys.stdin.read(), '<ssh-sim>', 'exec'), {'__name__': '__main__'})",
        ]

    def test_ssh_full_lifecycle_through_real_ssh_compute_remote_and_streaming_pull(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / 'remote_home'
            fake_home.mkdir()
            remote_work = fake_home / 'work'
            remote_art = remote_work / 'out'
            outside_secret = fake_home / 'secret.bin'
            outside_secret.write_bytes(b'DO_NOT_EXFILTRATE')

            # Binary payload > 2 MiB with NUL, CR, LF, high bytes to prove multi-chunk raw streaming fidelity
            binary_blob = (b'\x00\x0a\x0d\xffBINARY_CHUNK_' * 150_000)
            expected_sha = hashlib.sha256(binary_blob).hexdigest()

            env_patch = {'HOME': str(fake_home), 'USERPROFILE': str(fake_home)}
            with mock.patch.dict(os.environ, env_patch), \
                    mock.patch.object(ssh_compute, 'command', side_effect=self._local_ssh_sim_command):
                mgr = cloud_tasks.CloudTaskManager(configuration(root), root=root)

                # 1) submit_task -> real ssh_compute.remote() -> returns dict, no AttributeError!
                script = (
                    'import os, pathlib\n'
                    'out = pathlib.Path(os.environ["AETHERHUB_ARTIFACT_DIR"])\n'
                    'chunk = b"\\x00\\x0a\\x0d\\xffBINARY_CHUNK_" * 150000\n'
                    '(out / "model.bin").write_bytes(chunk)\n'
                    'print("SSH_CONTRACT_OK", len(chunk))\n'
                )
                sub = mgr.submit_task(
                    target='ssh:gpu-node-01',
                    workdir=str(remote_work),
                    artifact_dir=str(remote_art),
                    artifact_glob='*.bin',
                    script=script,
                )
                self.assertTrue(sub['submitted'])
                tid = sub['task']['task_id']
                self.assertIsInstance(sub['task']['pid'], int)

                # 2) poll_task (both tail_lines=10 and gateway-loop-fixer's tail_lines=1) -> real ssh_compute.remote()!
                polled = None
                deadline = time.monotonic() + 25.0
                while time.monotonic() < deadline:
                    polled = mgr.poll_task(tid, tail_lines=1)
                    if polled['task']['stage'] in {'completed', 'failed'}:
                        break
                    time.sleep(0.25)
                self.assertIsNotNone(polled)
                self.assertEqual(polled['task']['stage'], 'completed', polled)
                self.assertEqual(polled['task']['exit_code'], 0)
                full_poll = mgr.poll_task(tid, tail_lines=20, refresh=False)
                self.assertEqual(len(full_poll['task']['artifacts']), 1)

                # 3) pull_artifacts -> real ssh_compute.stream_remote_file() -> zero JSONDecodeError, exact SHA256!
                pulled = mgr.pull_artifacts(tid, refresh=False)
                self.assertTrue(pulled['ok'], pulled)
                self.assertEqual(pulled['pulled_now_count'], 1)
                local_file = Path(pulled['dest_dir']) / 'model.bin'
                self.assertTrue(local_file.is_file())
                self.assertFalse(local_file.with_name('model.bin.part').exists())
                self.assertEqual(hashlib.sha256(local_file.read_bytes()).hexdigest(), expected_sha)

                # 4) Remote streaming realpath & symlink rejection directly via ssh_compute.stream_remote_file()
                bad_dest = root / 'private' / 'task-artifacts' / tid / 'bad.bin'
                with self.assertRaises(Attention):
                    ssh_compute.stream_remote_file('gpu-node-01', str(outside_secret), bad_dest, allowed_root=str(remote_art), timeout=30)
                self.assertFalse(bad_dest.exists())
                self.assertFalse(bad_dest.with_name('bad.bin.part').exists())

                if _can_create_symlinks(root):
                    sym_art = remote_art / 'sym_secret.bin'
                    os.symlink(outside_secret, sym_art)
                    with self.assertRaises(Attention):
                        ssh_compute.stream_remote_file('gpu-node-01', str(sym_art), bad_dest, allowed_root=str(remote_art), timeout=30)
                    self.assertFalse(bad_dest.exists())

                # 5) cancel_task on running SSH task -> real ssh_compute.remote() -> valid JSON, zero JSONDecodeError!
                sub_long = mgr.submit_task(
                    target='ssh:gpu-node-01',
                    workdir=str(remote_work),
                    script='import time\ntime.sleep(30)\n',
                )
                long_tid = sub_long['task']['task_id']
                time.sleep(0.4)
                cancelled = mgr.cancel_task(long_tid)
                self.assertTrue(cancelled['ok'])
                self.assertTrue(cancelled['cancelled'])
                self.assertEqual(cancelled['task']['stage'], 'cancelled')

    def test_colab_io_uses_tiered_timeouts_with_fetch_file_at_least_600s(self):
        self.assertGreaterEqual(cloud_tasks.COLAB_IO_TIMEOUTS['fetch_file'], 600)
        self.assertLess(cloud_tasks.COLAB_IO_TIMEOUTS['poll'], cloud_tasks.COLAB_IO_TIMEOUTS['fetch_file'])

        seen_timeouts: dict[str, int] = {}

        def fake_subproc_run(cmd, **kwargs):
            # cmd: [py, -B, -X, utf8, -c, snippet, replica_root, wb_root, op, account, endpoint, req_b64]
            op_name = cmd[8]
            seen_timeouts[op_name] = kwargs.get('timeout')
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({'ok': True, 'bytes': 123}), stderr='')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mgr = cloud_tasks.CloudTaskManager(configuration(root), root=root)
            with mock.patch('compute.colab._replica_venv_python', return_value=(Path(sys.executable), root)), \
                    mock.patch('compute.cloud_tasks.subprocess.run', side_effect=fake_subproc_run):
                mgr._colab_io('poll', 'acc', 'ep', {'rel_dir': 'aetherhub-tasks/t1'})
                mgr._colab_io('submit', 'acc', 'ep', {'rel_dir': 'aetherhub-tasks/t1', 'payload_json': '{}', 'runner_py': ''})
                mgr._colab_io('fetch_file', 'acc', 'ep', {'remote_path': '/content/out/a.bin', 'local_dest': str(root / 'a.bin')})

        self.assertEqual(seen_timeouts['poll'], 45)
        self.assertGreaterEqual(seen_timeouts['submit'], 45)
        self.assertGreaterEqual(seen_timeouts['fetch_file'], 600)

    def test_remote_runner_rejects_aria2_partial_reuse_and_promotes_atomically(self):
        full_payload = b'COMPLETE_WEIGHT_SHARD_' * 512
        hits = {'count': 0}

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                hits['count'] += 1
                self.send_response(200)
                self.send_header('Content-Length', str(len(full_payload)))
                self.end_headers()
                self.wfile.write(full_payload)

            def log_message(self, *_args):
                pass

        httpd = HTTPServer(('127.0.0.1', 0), _Handler)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                work_dir = root / 'work'
                work_dir.mkdir()
                target_file = work_dir / 'weights.bin'
                ctrl_file = work_dir / 'weights.bin.aria2'

                # Seed a truncated file WITH companion .aria2 control file
                target_file.write_bytes(b'TRUNCATED_GARBAGE')
                ctrl_file.write_bytes(b'aria2-ctrl-state')

                # Run 1 (urllib path by hiding aria2c via minimal PATH): MUST refuse reuse and fetch full payload!
                task_dir1 = root / 't1'
                task_dir1.mkdir()
                payload1 = {
                    'task_id': 't_aria2_check_1',
                    'command': '',
                    'script': '',
                    'downloads': [{'url': f'http://127.0.0.1:{port}/weights.bin', 'filename': 'weights.bin'}],
                    'workdir': str(work_dir),
                    'use_drive_cache': False,
                    'env': {},
                }
                (task_dir1 / 'payload.json').write_text(json.dumps(payload1), encoding='utf8')
                (task_dir1 / 'runner.py').write_text(cloud_tasks.REMOTE_TASK_RUNNER_PY, encoding='utf8')

                clean_env = dict(os.environ)
                clean_env['PATH'] = str(Path(sys.executable).parent)
                p1 = subprocess.run([sys.executable, '-u', str(task_dir1 / 'runner.py')], cwd=str(task_dir1), env=clean_env, capture_output=True, text=True, timeout=30)
                self.assertEqual(p1.returncode, 0, msg=p1.stderr)
                st1 = json.loads((task_dir1 / 'status.json').read_text(encoding='utf8'))
                self.assertEqual(st1['stage'], 'completed', st1)
                self.assertEqual(hits['count'], 1)
                self.assertFalse(st1['downloads'][0]['cached'])
                self.assertEqual(target_file.read_bytes(), full_payload)
                self.assertFalse(ctrl_file.exists())
                self.assertFalse(work_dir.joinpath('weights.bin.part').exists())

                # Run 2 (complete file without .aria2): SHOULD reuse without network call!
                task_dir2 = root / 't2'
                task_dir2.mkdir()
                (task_dir2 / 'payload.json').write_text(json.dumps({**payload1, 'task_id': 't_aria2_check_2'}), encoding='utf8')
                (task_dir2 / 'runner.py').write_text(cloud_tasks.REMOTE_TASK_RUNNER_PY, encoding='utf8')
                p2 = subprocess.run([sys.executable, '-u', str(task_dir2 / 'runner.py')], cwd=str(task_dir2), env=clean_env, capture_output=True, text=True, timeout=30)
                self.assertEqual(p2.returncode, 0, msg=p2.stderr)
                st2 = json.loads((task_dir2 / 'status.json').read_text(encoding='utf8'))
                self.assertEqual(st2['stage'], 'completed', st2)
                self.assertTrue(st2['downloads'][0]['cached'])
                self.assertEqual(hits['count'], 1)

                # Run 3: Verify aria2c branch downloads into .part and refuses promotion when .part.aria2 lingers
                fake_bin = root / 'fake_bin'
                fake_bin.mkdir()
                helper_py = fake_bin / 'fake_aria2_impl.py'
                helper_py.write_text(
                    'import json, os, pathlib, sys\n'
                    'args = sys.argv[1:]\n'
                    'd = args[args.index("-d") + 1]\n'
                    'o = args[args.index("-o") + 1]\n'
                    'pathlib.Path(d, "aria2_invocation.json").write_text(json.dumps({"out": o, "args": args}), encoding="utf8")\n'
                    'mode = os.environ.get("FAKE_ARIA2_MODE", "ok")\n'
                    'out_p = pathlib.Path(d) / o\n'
                    'out_p.write_bytes(b"ARIA2_ATOMIC_DATA")\n'
                    'if mode == "leave_ctrl":\n'
                    '    pathlib.Path(d, o + ".aria2").write_bytes(b"incomplete")\n'
                    '    raise SystemExit(0)\n'
                    'raise SystemExit(0)\n',
                    encoding='utf8',
                )
                if os.name == 'nt':
                    (fake_bin / 'aria2c.cmd').write_text(
                        f'@echo off\r\n"{sys.executable}" "{helper_py}" %*\r\n',
                        encoding='utf8',
                    )
                else:
                    sh = fake_bin / 'aria2c'
                    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{helper_py}" "$@"\n', encoding='utf8')
                    os.chmod(sh, 0o755)

                work_aria = root / 'work_aria'
                work_aria.mkdir()
                aria_env = dict(os.environ)
                aria_env['PATH'] = str(fake_bin) + os.pathsep + str(Path(sys.executable).parent)

                # 3a: aria2c leaves .part.aria2 -> runner MUST fail and NOT create final dest file!
                t3 = root / 't3'
                t3.mkdir()
                (t3 / 'payload.json').write_text(json.dumps({
                    'task_id': 't_aria2_fail',
                    'command': '',
                    'script': '',
                    'downloads': [{'url': f'http://127.0.0.1:{port}/a.bin', 'filename': 'a.bin'}],
                    'workdir': str(work_aria),
                    'use_drive_cache': False,
                    'env': {},
                }), encoding='utf8')
                (t3 / 'runner.py').write_text(cloud_tasks.REMOTE_TASK_RUNNER_PY, encoding='utf8')
                p3 = subprocess.run([sys.executable, '-u', str(t3 / 'runner.py')], cwd=str(t3), env={**aria_env, 'FAKE_ARIA2_MODE': 'leave_ctrl'}, capture_output=True, text=True, timeout=30)
                self.assertEqual(p3.returncode, 0, msg=p3.stderr)
                st3 = json.loads((t3 / 'status.json').read_text(encoding='utf8'))
                self.assertEqual(st3['stage'], 'failed', st3)
                self.assertFalse((work_aria / 'a.bin').exists())
                inv = json.loads((work_aria / 'aria2_invocation.json').read_text(encoding='utf8'))
                self.assertEqual(inv['out'], 'a.bin.part')

                # 3b: aria2c completes cleanly (no .part.aria2) -> atomically replaces into final dest file!
                (work_aria / 'a.bin.part.aria2').unlink(missing_ok=True)
                t4 = root / 't4'
                t4.mkdir()
                (t4 / 'payload.json').write_text(json.dumps({
                    'task_id': 't_aria2_ok',
                    'command': '',
                    'script': '',
                    'downloads': [{'url': f'http://127.0.0.1:{port}/a.bin', 'filename': 'a.bin'}],
                    'workdir': str(work_aria),
                    'use_drive_cache': False,
                    'env': {},
                }), encoding='utf8')
                (t4 / 'runner.py').write_text(cloud_tasks.REMOTE_TASK_RUNNER_PY, encoding='utf8')
                p4 = subprocess.run([sys.executable, '-u', str(t4 / 'runner.py')], cwd=str(t4), env={**aria_env, 'FAKE_ARIA2_MODE': 'ok'}, capture_output=True, text=True, timeout=30)
                self.assertEqual(p4.returncode, 0, msg=p4.stderr)
                st4 = json.loads((t4 / 'status.json').read_text(encoding='utf8'))
                self.assertEqual(st4['stage'], 'completed', st4)
                self.assertEqual((work_aria / 'a.bin').read_bytes(), b'ARIA2_ATOMIC_DATA')
                self.assertFalse((work_aria / 'a.bin.part').exists())
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == '__main__':
    unittest.main()
