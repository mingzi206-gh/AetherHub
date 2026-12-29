"""Tests for Radeon 55 GiB cgroup MiniMax-H3 pre-flight OOM guard (local bridge + in-container custom node)."""
from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
import tempfile
import unittest

from aiohttp.test_utils import TestClient, TestServer

from compute import radeon_h3_guard
from compute import radeon_webapp_bridge as bridge_mod

ROOT = Path(__file__).resolve().parent.parent


def _h3_prompt(width: int, height: int, length: int = 73, *, node_type: str = 'MiniMaxH3ImageToVideo', extra_inputs=None, extra_data=None):
    inputs = {'prompt': 'test shot', 'width': width, 'height': height, 'length': length}
    if extra_inputs:
        inputs.update(extra_inputs)
    payload = {'prompt': {'6': {'class_type': node_type, 'inputs': inputs}}}
    if extra_data is not None:
        payload['extra_data'] = extra_data
    return payload


class RadeonH3OomGuardUnitTests(unittest.TestCase):
    def test_allows_480x832_and_832x480_within_safe_bounds(self):
        for w, h, length in [(480, 832, 73), (832, 480, 73), (480, 832, 124), (832, 480, 141), (512, 512, 73)]:
            res = radeon_h3_guard.inspect_h3_prompt(_h3_prompt(w, h, length), env={})
            self.assertEqual(res['action'], 'allow', f'expected allow for {w}x{h}x{length}')

    def test_blocks_576x1024_and_larger_resolutions_before_oom(self):
        for w, h in [(576, 1024), (1024, 576), (768, 1344), (1344, 768), (720, 1280), (544, 960)]:
            res = radeon_h3_guard.inspect_h3_prompt(_h3_prompt(w, h, 73), env={})
            self.assertEqual(res['action'], 'block', f'expected block for {w}x{h}')
            self.assertEqual(res['status'], 400)
            self.assertEqual(res['body']['error']['type'], 'aetherhub_radeon_oom_guard')
            self.assertIn('6', res['body']['node_errors'])

    def test_blocks_excessive_frames_ref_max_and_latent_upscaler(self):
        res_len = radeon_h3_guard.inspect_h3_prompt(_h3_prompt(480, 832, 243), env={})
        self.assertEqual(res_len['action'], 'block')

        res_ref = radeon_h3_guard.inspect_h3_prompt(
            _h3_prompt(480, 832, 73, node_type='MiniMaxH3ReferenceToVideo', extra_inputs={'ref_image_size': 'max'}),
            env={},
        )
        self.assertEqual(res_ref['action'], 'block')

        res_up = radeon_h3_guard.inspect_h3_prompt(
            {'prompt': {'20': {'class_type': 'MiniMaxH3LatentUpscaleWithModel', 'inputs': {'width': 2560, 'height': 1440}}}},
            env={},
        )
        self.assertEqual(res_up['action'], 'block')

    def test_resolves_one_hop_primitive_links(self):
        payload = {
            'prompt': {
                '1': {'class_type': 'PrimitiveInt', 'inputs': {'value': 576}},
                '2': {'class_type': 'PrimitiveInt', 'inputs': {'value': 1024}},
                '6': {'class_type': 'EmptyMiniMaxH3LatentAV', 'inputs': {'width': ['1', 0], 'height': ['2', 0], 'length': 73}},
            }
        }
        res = radeon_h3_guard.inspect_h3_prompt(payload, env={})
        self.assertEqual(res['action'], 'block')
        self.assertIn('6', res['body']['node_errors'])

    def test_clamp_mode_scales_to_exact_480x832_or_832x480(self):
        res_v = radeon_h3_guard.inspect_h3_prompt(
            _h3_prompt(576, 1024, 200, extra_data={'aetherhub_oom_guard': 'clamp'}),
            env={},
        )
        self.assertEqual(res_v['action'], 'clamp')
        inp_v = res_v['payload']['prompt']['6']['inputs']
        self.assertEqual((inp_v['width'], inp_v['height'], inp_v['length']), (480, 832, 141))

        res_h = radeon_h3_guard.inspect_h3_prompt(
            _h3_prompt(1344, 768, 73, extra_data={'aetherhub_oom_guard': 'clamp'}),
            env={},
        )
        self.assertEqual(res_h['action'], 'clamp')
        inp_h = res_h['payload']['prompt']['6']['inputs']
        self.assertEqual((inp_h['width'], inp_h['height']), (832, 480))

    def test_explicit_override_and_non_h3_workflows_pass_untouched(self):
        res_override = radeon_h3_guard.inspect_h3_prompt(
            _h3_prompt(576, 1024, 73, extra_data={'aetherhub_allow_unsafe_oom': True}),
            env={},
        )
        self.assertEqual(res_override['action'], 'allow')

        # Normal Flux / SDXL 1024x1024x4 and 2048x2048x1 pass; utility ImageScale passes untouched!
        for payload in [
            {'prompt': {'5': {'class_type': 'EmptyLatentImage', 'inputs': {'width': 1024, 'height': 1024, 'batch_size': 4}}}},
            {'prompt': {'5': {'class_type': 'EmptySD3LatentImage', 'inputs': {'width': 2048, 'height': 2048, 'batch_size': 1}}}},
            {'prompt': {'9': {'class_type': 'ImageScale', 'inputs': {'width': 3840, 'height': 2160}}}},
        ]:
            res = radeon_h3_guard.inspect_h3_prompt(payload, env={})
            self.assertEqual(res['action'], 'allow')

    def test_model_agnostic_comfy_video_and_image_nodes_are_guarded(self):
        # Tier 2: Wan / Hunyuan / LTX / unknown future video nodes (detected structurally by width+height+frames)
        self.assertEqual(
            radeon_h3_guard.inspect_h3_prompt(
                {'prompt': {'7': {'class_type': 'WanImageToVideo', 'inputs': {'width': 720, 'height': 1280, 'length': 81}}}},
                env={},
            )['action'],
            'allow',
        )
        # 1080x1920 video on Wan / Hunyuan / unknown future node -> blocked before cgroup OOM!
        for cls_name, fkey in [
            ('WanImageToVideo', 'length'),
            ('EmptyHunyuanLatentVideo', 'length'),
            ('EmptyLTXVLatentVideo', 'length'),
            ('FutureSuperVideo3T2V', 'num_frames'),
        ]:
            res = radeon_h3_guard.inspect_h3_prompt(
                {'prompt': {'7': {'class_type': cls_name, 'inputs': {'width': 1080, 'height': 1920, fkey: 81}}}},
                env={},
            )
            self.assertEqual(res['action'], 'block', f'expected block for {cls_name} 1080x1920')

        # Excessive video pixel-frames (720x1280 x 241 frames) -> blocked; clamp mode shrinks frames cleanly!
        res_pf = radeon_h3_guard.inspect_h3_prompt(
            {'prompt': {'7': {'class_type': 'WanImageToVideo', 'inputs': {'width': 720, 'height': 1280, 'length': 241}}}},
            env={},
        )
        self.assertEqual(res_pf['action'], 'block')
        res_pf_clamp = radeon_h3_guard.inspect_h3_prompt(
            {
                'prompt': {'7': {'class_type': 'WanImageToVideo', 'inputs': {'width': 1080, 'height': 1920, 'length': 200}}},
                'extra_data': {'aetherhub_oom_guard': 'clamp'},
            },
            env={},
        )
        self.assertEqual(res_pf_clamp['action'], 'clamp')
        inp = res_pf_clamp['payload']['prompt']['7']['inputs']
        self.assertLessEqual(inp['width'] * inp['height'], 720 * 1280)
        self.assertLessEqual(inp['width'] * inp['height'] * inp['length'], 720 * 1280 * 121)

        # Tier 3: Oversized image batch / 4K image latent -> blocked!
        self.assertEqual(
            radeon_h3_guard.inspect_h3_prompt(
                {'prompt': {'5': {'class_type': 'EmptyLatentImage', 'inputs': {'width': 4096, 'height': 4096, 'batch_size': 1}}}},
                env={},
            )['action'],
            'block',
        )
        self.assertEqual(
            radeon_h3_guard.inspect_h3_prompt(
                {'prompt': {'5': {'class_type': 'EmptySD3LatentImage', 'inputs': {'width': 2048, 'height': 2048, 'batch_size': 4}}}},
                env={},
            )['action'],
            'block',
        )

    def test_all_radeon_engines_include_cgroup_oom_hardening_and_compile_cleanly(self):
        from compute import radeon_apps
        from engines import media as media_engine
        from engines import strata as strata_engine
        from engines import vllm as vllm_engine

        llama_src = (ROOT / 'radeon-amd-worker.py').read_text(encoding='utf8')
        ast.parse(llama_src)
        self.assertIn('--no-mmap', llama_src)
        self.assertIn('rc in (-9, 137)', llama_src)
        self.assertIn('oom_score_adj', llama_src)
        self.assertIn('MALLOC_ARENA_MAX', llama_src)

        media_src = media_engine.build_media_worker_source()
        ast.parse(media_src)
        self.assertIn('AetherHub OOM Guard', media_src)
        self.assertIn('MALLOC_ARENA_MAX', media_src)
        self.assertIn('oom_score_adj', media_src)

        vllm_src = vllm_engine.build_vllm_worker_source()
        ast.parse(vllm_src)
        self.assertIn('default_util = 0.85', vllm_src)
        self.assertIn('oom_score_adj', vllm_src)
        self.assertIn('MALLOC_ARENA_MAX', vllm_src)

        strata_src = strata_engine.build_strata_worker_source(release='v0.2.29', backend='rocm', arch='qwen4exp_q4_lite')
        ast.parse(strata_src)
        self.assertIn('oom_score_adj', strata_src)
        self.assertIn('MALLOC_ARENA_MAX', strata_src)

        diffusers_code = radeon_apps._diffusers_image_runner_code(
            {'space_id': 'demo/flux', 'remote_port': 18210},
            '/workspace/weights',
            stream_offload=True,
        )
        ast.parse(diffusers_code)
        self.assertIn('AetherHub Radeon OOM Guard', diffusers_code)
        self.assertIn('MALLOC_ARENA_MAX', diffusers_code)

        ideo_src = (ROOT / 'recipes' / 'ideogram46' / 'webui.py').read_text(encoding='utf8')
        ast.parse(ideo_src)
        self.assertIn('AetherHub Radeon OOM Guard', ideo_src)
        self.assertIn('MALLOC_ARENA_MAX', ideo_src)


class RadeonBridgeAndRecipeIntegrationTests(unittest.TestCase):
    def test_bridge_blocks_576x1024_before_relay_and_forwards_480x832(self):
        forwarded = []

        class _FakeRelay:
            remote_port = 18196
            ws = None
            last_activity = 0.0
            last_error = ''
            first_header_timeout = 10.0
            stream_timeout = 10.0

            async def open(self, kind, **kwargs):
                forwarded.append(kwargs)
                q = asyncio.Queue()
                await q.put({'event': 'headers', 'status': 200, 'headers': {'Content-Type': 'application/json'}})
                import base64
                await q.put({'event': 'data', 'data': base64.b64encode(b'{"prompt_id":"ok-1"}').decode()})
                await q.put({'event': 'end'})
                return 'req-1', q

            async def release(self, _id, _reason):
                return None

            async def close(self):
                return None

        async def _run():
            with tempfile.TemporaryDirectory() as tmp:
                app = bridge_mod.create_bridge_app(
                    Path(tmp) / 'auth.json',
                    Path(tmp) / 'cfg.json',
                    '/workspace/relay.py',
                    18196,
                    18196,
                    relay_factory=_FakeRelay,
                )
                async with TestServer(app) as server:
                    app[bridge_mod.PORT_KEY] = server.port
                    async with TestClient(server) as client:
                        # 1) 576x1024 -> intercepted locally with HTTP 400; remote relay NEVER touched!
                        resp_bad = await client.post('/prompt', json=_h3_prompt(576, 1024, 73))
                        self.assertEqual(resp_bad.status, 400)
                        body_bad = await resp_bad.json()
                        self.assertEqual(body_bad['error']['type'], 'aetherhub_radeon_oom_guard')
                        self.assertEqual(len(forwarded), 0)

                        # 2) clamp mode -> rewrites 576x1024 to 480x832 and forwards cleanly!
                        resp_clamp = await client.post(
                            '/prompt',
                            json=_h3_prompt(576, 1024, 73, extra_data={'aetherhub_oom_guard': 'clamp'}),
                        )
                        self.assertEqual(resp_clamp.status, 200)
                        self.assertEqual(len(forwarded), 1)
                        import base64
                        clamped_sent = json.loads(base64.b64decode(forwarded[0]['body']).decode('utf-8'))
                        self.assertEqual(clamped_sent['prompt']['6']['inputs']['width'], 480)
                        self.assertEqual(clamped_sent['prompt']['6']['inputs']['height'], 832)

                        # 3) 480x832 -> allowed & forwarded cleanly to remote ComfyUI!
                        resp_ok = await client.post('/prompt', json=_h3_prompt(480, 832, 73))
                        self.assertEqual(resp_ok.status, 200)
                        body_ok = await resp_ok.json()
                        self.assertEqual(body_ok['prompt_id'], 'ok-1')
                        self.assertEqual(len(forwarded), 2)

        asyncio.run(_run())

    def test_setup_worker_guard_node_syntax_middleware_and_dual_workflows(self):
        import importlib.util
        import sys
        import types
        from unittest import mock
        from aiohttp import web

        spec = importlib.util.spec_from_file_location(
            'h3_comfy_setup_worker',
            ROOT / 'recipes' / 'h3-comfy' / 'setup_worker.py',
        )
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {'fcntl': types.SimpleNamespace(flock=lambda *_a: None, LOCK_EX=2, LOCK_NB=4)}):
            spec.loader.exec_module(mod)

        # Embedded custom node Python source must parse cleanly without syntax errors.
        ast.parse(mod.RADEON_OOM_GUARD_NODE_SOURCE)

        # Verify both horizontal (832x480) and vertical (480x832) workflows respect safe ceiling.
        vert = mod._build_vertical_workflow_ui()
        h_node = next(n for n in mod.DEFAULT_T2VA_WORKFLOW_UI['nodes'] if n['type'] == 'MiniMaxH3ImageToVideo')
        v_node = next(n for n in vert['nodes'] if n['type'] == 'MiniMaxH3ImageToVideo')
        self.assertEqual(h_node['widgets_values'][1:4], [832, 480, 73])
        self.assertEqual(v_node['widgets_values'][1:4], [480, 832, 73])

        # Execute the embedded in-container ComfyUI middleware end-to-end against a real aiohttp app!
        async def _run_comfy_middleware():
            app = web.Application()
            received_prompts = []
            prompt_handlers = []

            fake_srv = types.SimpleNamespace(
                app=app,
                add_on_prompt_handler=lambda fn: prompt_handlers.append(fn),
            )
            fake_server_mod = types.ModuleType('server')
            fake_server_mod.PromptServer = types.SimpleNamespace(instance=fake_srv)

            ns = {'__name__': 'aetherhub_radeon_oom_guard'}
            with mock.patch.dict(sys.modules, {'server': fake_server_mod}), mock.patch.dict('os.environ', {'AETHERHUB_RADEON_H3_GUARD': 'block'}):
                exec(compile(mod.RADEON_OOM_GUARD_NODE_SOURCE, '<aetherhub_radeon_oom_guard>', 'exec'), ns)

            async def _post_prompt(request):
                data = await request.json()
                for fn in prompt_handlers:
                    data = fn(data)
                received_prompts.append(data)
                return web.json_response({'prompt_id': 'comfy-ok'})

            app.router.add_post('/prompt', _post_prompt)

            async with TestClient(TestServer(app)) as client:
                # 576x1024 blocked inside ComfyUI server before handler runs!
                r_bad = await client.post('/prompt', json=_h3_prompt(576, 1024, 73))
                self.assertEqual(r_bad.status, 400)
                self.assertEqual(len(received_prompts), 0)

                # 480x832 passes middleware and request.json() remains readable in post_prompt!
                r_ok = await client.post('/prompt', json=_h3_prompt(480, 832, 73))
                self.assertEqual(r_ok.status, 200)
                self.assertEqual(len(received_prompts), 1)
                self.assertEqual(received_prompts[0]['prompt']['6']['inputs']['width'], 480)

                # clamp mode rewrites 576x1024 -> 480x832 via on_prompt_handler!
                r_clamp = await client.post(
                    '/prompt',
                    json=_h3_prompt(576, 1024, 73, extra_data={'aetherhub_oom_guard': 'clamp'}),
                )
                self.assertEqual(r_clamp.status, 200)
                self.assertEqual(len(received_prompts), 2)
                self.assertEqual(received_prompts[1]['prompt']['6']['inputs']['width'], 480)
                self.assertEqual(received_prompts[1]['prompt']['6']['inputs']['height'], 832)

        asyncio.run(_run_comfy_middleware())
