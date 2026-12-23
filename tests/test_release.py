import asyncio
import copy
import io
import json
from pathlib import Path
import shutil
import socket
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from app import create_app
import bootstrap
from gateway import Attention, Stopped
from jobs import JobManager
from release import IMAGE, ROOT, Release


class ReleaseTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.config = {"host": "127.0.0.1", "port": port, "modules": []}
        self.manager = JobManager(root, self.config)
        self.probe = patch("providers.probe", return_value={})
        self.probe.start()
        self.addCleanup(self.probe.stop)
        self.client = TestClient(
            TestServer(create_app(self.config, self.manager), host="127.0.0.1", port=port)
        )
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        state = await (await self.client.get("/api/state")).json()
        self.headers = {"Origin": f"http://127.0.0.1:{port}", "X-Workbench-Token": state["csrf"]}
        self.release = self.manager.release

    async def test_normal_batch_post_partial_failure_auth_and_restart(self):
        async def upstream(request):
            self.assertEqual(request.headers["Authorization"], "Bearer upstream-private")
            data = await request.json()
            self.assertEqual(data["model"], "internal-model")
            return web.json_response({"choices": [{"message": {"content": "323"}}]})

        up = web.Application()
        up.router.add_post("/v1/chat/completions", upstream)
        server = TestServer(up)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        model = "qwen4-heresy-q4"
        raw = {
            "request_id": "a" * 32,
            "rows": [{"machine": "kaggle", "model": model}, {"machine": "missing", "model": IMAGE}],
        }
        conn = dict(base_url=str(server.make_url("/v1")), model="internal-model", api_key="upstream-private")
        with (
            patch("language_options.prepare"),
            patch("language_options.check_candidate"),
            patch("language_options.connection", return_value=conn),
        ):
            for _ in range(2):
                resp = await self.client.post("/api/deployments", json=raw, headers=self.headers)
                self.assertEqual(resp.status, 200)
            await asyncio.to_thread(self.manager.thread.join, 5)
        data = self.release.snapshot()
        row, bad = data["batches"][0]["rows"]
        self.assertEqual((row["state"], bad["state"]), ("success", "invalid"))
        self.assertEqual(len(self.manager.runs), 1)
        refused = await self.client.post('/api/deployments/withdraw',json={'id':raw['request_id'],'index':0},headers=self.headers)
        self.assertEqual(refused.status,409)
        self.assertEqual(
            (await self.client.post("/api/services/connection", json={"id": row["service"]})).status, 403
        )
        creds = await (
            await self.client.post(
                "/api/services/connection", json={"id": row["service"]}, headers=self.headers
            )
        ).json()
        headers = {"Authorization": "Bearer " + creds["api_key"]}
        self.assertRegex(creds["model"], r"^qwen3\.5-4b-q4-k-m-[a-f0-9]{8}$")
        self.assertTrue(row["service"].startswith("wb-"))
        revised = dict(row, title="Renamed for display", client_model_stem="renamed")
        await asyncio.to_thread(self.release.verify, row["service"], revised, conn, threading.Event())
        self.assertEqual(self.release.credentials(row["service"]), creds)
        self.assertEqual((await self.client.get("/v1/models")).status, 401)
        self.assertEqual(
            (await (await self.client.get("/v1/models", headers=headers)).json())["data"][0]["id"],
            creds["model"],
        )
        self.assertEqual(
            (await self.client.post("/v1/chat/completions", json={"model": "other"}, headers=headers)).status,
            404,
        )
        visible = await (await self.client.get("/api/state")).text()
        self.assertNotIn(creds["api_key"], visible)
        self.assertNotIn("upstream-private", visible)
        reopened = Release(self.manager)
        self.assertEqual(reopened.credentials(row["service"]), creds)
        changed = copy.deepcopy(raw)
        changed["rows"].reverse()
        self.assertEqual(
            (await self.client.post("/api/deployments", json=changed, headers=self.headers)).status, 409
        )

    async def test_history_exact_deployment_id_ignores_same_minute_and_recent_limit(self):
        def fail(config, emit, cancel):
            raise Attention('隔离部署失败：' + config['release_task']['batch'][0])

        self.manager.handlers['release_deploy'] = fail
        rows = [{'machine': 'kaggle', 'model': 'qwen4-heresy-q4'}, {'machine': 'modelscope-nvidia', 'model': IMAGE}]
        with patch('jobs.now', return_value='2026-11-20T12:27:16+00:00'):
            for token, row in zip(('a' * 32, 'b' * 32), rows):
                response = await self.client.post('/api/deployments', json={'request_id': token, 'rows': [row]}, headers=self.headers)
                self.assertEqual(response.status, 200)
                await asyncio.to_thread(self.manager.thread.join, 5)
        batches = {b['id']: b['rows'][0] for b in (await (await self.client.get('/api/state')).json())['release']['batches']}
        first, second = batches['a' * 32], batches['b' * 32]
        self.assertNotEqual(first['job'], second['job'])
        for i in range(45):
            self.manager.save(dict(id=f'{i:032x}', action='release_deploy', state='success', started_at='2026-11-21T12:00:00+00:00', stages=[], logs=[]))
        recent = await (await self.client.get('/api/history')).json()
        self.assertNotIn(first['job'], {j['id'] for j in recent['jobs']})
        response = await self.client.get('/api/history', params={'job': first['job']})
        self.assertEqual(response.status, 200)
        jobs = (await response.json())['jobs']
        self.assertEqual([j['id'] for j in jobs], [first['job']])
        self.assertEqual(jobs[0]['deployment'], {'model': first['title'], 'platform': first['machine_name']})
        self.assertEqual(jobs[0]['stages'][0]['message'], '隔离部署失败：a')
        missing = await self.client.get('/api/history', params={'job': 'f' * 32})
        self.assertEqual((await missing.json())['jobs'], [])
        malformed = await self.client.get('/api/history', params={'job': '../not-an-id'})
        self.assertEqual(malformed.status, 400)

    async def test_image_endpoint_checks_ui_workflow_and_generated_pixels(self):
        recipe = ROOT / "recipes/qwen-image"
        graph = json.loads((recipe / "workflow-ui.json").read_text("utf8"))
        image = Image.new("RGB", (1024, 1024), "white")
        image.paste("blue", (0, 0, 512, 512))
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        up = web.Application()

        async def fixture(request):
            if request.path == "/":
                return web.Response(text="<html>ComfyUI</html>", content_type="text/html")
            if request.path.startswith("/userdata/"):
                return web.json_response(graph)
            if request.path == "/prompt":
                data = await request.json()
                self.assertIn("451", data["prompt"])
                return web.json_response({"prompt_id": "sample"})
            if request.path == "/history/sample":
                return web.json_response(
                    {"sample": {"outputs": {"491": {"images": [{"filename": "result.png"}]}}}}
                )
            if request.path == "/view":
                return web.Response(body=buf.getvalue(), content_type="image/png")
            raise web.HTTPNotFound()

        up.router.add_route("*", "/{tail:.*}", fixture)
        server = TestServer(up)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        endpoint = {"ui_url": str(server.make_url("/")).rstrip("/")}
        await asyncio.to_thread(self.release.verify_image, endpoint, threading.Event())
        graph["nodes"] = []
        with self.assertRaises(Attention):
            await asyncio.to_thread(self.release.verify_image, endpoint, threading.Event())

    async def test_withdraw_only_selected_task_and_preserve_batch_across_restart(self):
        token = 'd' * 32
        started = threading.Event()
        def wait_on_gpu(cfg, emit, cancel):
            started.set()
            cancel.wait(10)
            raise Stopped('结束等待')

        raw = {'request_id':token, 'rows':[
            {'machine':'kaggle','model':'qwen4-heresy-q4'},
            {'machine':'other','model':IMAGE},
        ]}
        async def post(endpoint, body):
            mapping = {'batch': '/api/deployments', 'withdraw': '/api/deployments/withdraw', 'retry': '/api/deployments/retry'}
            return await self.client.post(mapping[endpoint], json=body, headers=self.headers)

        with patch('language_options.prepare', side_effect=wait_on_gpu):
            self.assertEqual((await post('batch',raw)).status,200)
            self.assertTrue(await asyncio.to_thread(started.wait,2))
            for _ in range(2):
                self.assertEqual((await (await post('withdraw',{'id':token,'index':1})).json())['state'],'withdrawn')
            self.assertEqual(self.release.snapshot()['batches'][0]['rows'][0]['state'],'running')
            self.assertEqual((await post('withdraw',{'id':token,'index':0})).status,200)
            await asyncio.to_thread(self.manager.thread.join,5)
        self.assertEqual((await post('batch',raw)).status,200)
        self.assertEqual(len(self.manager.runs),1)
        reopened=Release(self.manager)
        self.assertEqual([r['state'] for r in reopened.snapshot()['batches'][0]['rows']],['withdrawn','withdrawn'])
        self.assertEqual((await post('withdraw',{'id':token,'index':-1})).status,409)
        self.assertEqual((await post('retry',{'id':token,'index':1})).status,409)

    def test_first_open_and_machine_capacity(self):
        root = Path(self.tmp.name) / "new computer"
        root.mkdir()
        shutil.copytree(ROOT / "recipes", root / "recipes")
        cfg = bootstrap.configuration(root)
        self.assertEqual(bootstrap.configuration(root), cfg)
        self.assertTrue(Path(cfg["image_root"], "workflow-ui.json").exists())
        self.assertNotIn("D:/AI", json.dumps(cfg))
        self.release.data["machines"]["ssh-a"] = {
            "alias": "a",
            "devices": [{"uuid": "GPU-a", "total": 8192}, {"uuid": "GPU-b", "total": 8192}],
        }
        row = self.release.spec(
            {"model": "qwen4-heresy-q4", "machine": "ssh-a", "devices": ["GPU-b", "GPU-a"]}
        )
        self.assertEqual(row["devices"], ["GPU-a", "GPU-b"])
        with self.assertRaises(Attention):
            self.release.spec({"model": IMAGE, "machine": "ssh-a", "devices": ["GPU-a", "GPU-b"]})

    def test_wait_modelscope_continues_when_instance_is_stopped_before_start(self):
        config = {"image_root": str(Path(self.tmp.name) / "image")}
        instance = {"AcceleratorType": "GPU", "ResourceType": "free",
                    "InstanceId": "chosen", "Status": "Stopped"}
        client = Mock()
        client.notebooks.side_effect = [[instance], [dict(instance, Status="Running")]]
        core = Mock()
        core.ModelScopeClient.return_value = client
        core.UserError = type("UserError", (Exception,), {})
        with patch("providers.load_image_core", return_value=core):
            self.release.wait_modelscope(config, lambda _: None, threading.Event())
        self.assertEqual(client.notebooks.call_count, 2)
