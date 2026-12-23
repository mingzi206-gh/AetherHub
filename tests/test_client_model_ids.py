import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from app import create_app
import client_model_ids as ids
from jobs import JobManager


class ClientIdMigrationTests(unittest.TestCase):
    def test_order_and_existing_id_collision(self):
        a, b = 'wb-a', 'wb-b'
        name = 'Llama 3.2 3B · Instruct · Q4_K_M'
        stem = 'llama-3.2-3b-instruct-q4-k-m'
        digest = hashlib.sha256(a.encode()).hexdigest()
        occupied = stem + '-' + digest[:8]
        old = {identity: dict(id=identity, title=name, kind='language') for identity in [a, b]}
        old['wb-c'] = dict(id='wb-c', title='Other', kind='language', client_model_id=occupied)
        old['wb-d'] = dict(id='wb-d', title='Other', kind='language', client_model_id=occupied)
        old['wb-e'] = dict(id='wb-e', title='Other', kind='language', client_model_id=a)
        forward, reverse = copy.deepcopy(old), dict(reversed(copy.deepcopy(list(old.items()))))
        for data in (forward, reverse):
            self.assertTrue(ids.migrate(data, {}, dict))
            self.assertEqual(data['wb-c'][ids.FIELD], occupied)
            self.assertEqual(data[a][ids.FIELD], stem+'-'+digest[:12])
            self.assertEqual(len({s[ids.FIELD] for s in data.values()}), len(data))
            self.assertFalse(ids.migrate(data, {}, lambda: self.fail('Catalog read not needed')))
        self.assertEqual(forward, reverse)

    def test_hf_uses_repository_variant_and_preserves_quantization_with_long_name(self):
        model = {'id':'hf-synthetic-1', 'source':'local/Model-27B-Distill-'+('long-'*25)+'GGUF', 'quant':'IQ4_XS'}
        stem = ids.model_stem('改标题', model)
        self.assertTrue(stem.startswith('model-27b-distill-'))
        self.assertTrue(stem.endswith('-iq4-xs'))
        self.assertEqual(stem, ids.model_stem('another name', model))
        self.assertLessEqual(len(stem), 80)
        self.assertEqual(ids.model_stem('中文'), 'model')
        self.assertEqual(ids.model_stem('wb-foo'), 'model-wb-foo')


class ClientIdWireTests(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_migration_two_keys_wire_and_restart(self):
        with tempfile.TemporaryDirectory(prefix='synthetic-model-id-') as directory, patch('providers.probe', return_value={}):
            root = Path(directory)
            calls = []

            def upstream(label):
                async def handle(request):
                    payload = await request.json()
                    self.assertEqual(payload['model'], 'internal-'+label)
                    self.assertEqual(request.headers.get('Authorization'), 'Bearer upstream-'+label)
                    calls.append(label)
                    if payload.get('stream'):
                        event = {'model':'internal-'+label, 'choices':[{'delta':{'content':label}}]}
                        return web.Response(text='data: '+json.dumps(event)+'\n\ndata: [DONE]\n\n',
                                            content_type='text/event-stream')
                    return web.json_response({'model':'internal-'+label, 'choices':[{'message':{'content':label}}]})
                return handle

            upstream_app = web.Application()
            for label in ['a', 'b']:
                upstream_app.router.add_post('/'+label+'/chat/completions', upstream(label))
            async with TestServer(upstream_app) as up:
                legacy = {'machines':{}, 'batches':{}, 'services':{}}
                name = 'Llama 3.2 3B · Instruct · Q4_K_M'
                for label in ['a','b']:
                    sid = 'wb-'+label
                    legacy['services'][sid] = dict(id=sid, kind='language', title=name, machine='synthetic-'+label,
                        status='ready', key='fake-'+label, model='internal-'+label, api_key='upstream-'+label,
                        base_url=str(up.make_url('/'+label)))
                    legacy['batches'][label] = dict(created='2025-01-01', rows=[dict(service=sid, title=name, state='success')])
                registry = root/'private/deployments.json'
                registry.parent.mkdir()
                registry.write_text(json.dumps(legacy), encoding='utf8')

                async def exercise(port, expected=None):
                    origin = f'http://127.0.0.1:{port}'
                    config = {'host':'127.0.0.1', 'port':port, 'modules':[]}
                    manager = JobManager(root, config)
                    async with TestClient(TestServer(create_app(config, manager), host='127.0.0.1', port=port)) as client:
                        state = await (await client.get('/api/state')).json()
                        ui_headers = {'Origin':origin, 'X-Workbench-Token':state['csrf']}
                        secrets = {}
                        for label in ['a','b']:
                            r = await client.post('/api/services/connection', json={'id':'wb-'+label}, headers=ui_headers)
                            self.assertEqual(r.status, 200)
                            secrets[label] = await r.json()
                        aliases = {k:v['model'] for k,v in secrets.items()}
                        self.assertNotEqual(aliases['a'], aliases['b'])
                        if expected is not None:
                            self.assertEqual(aliases, expected)
                        for label, creds in secrets.items():
                            self.assertEqual(creds['api_key'], 'fake-'+label)
                            self.assertRegex(creds['model'], r'^llama-3\.2-3b-instruct-q4-k-m-[0-9a-f]{8}$')
                            headers = {'Authorization':'Bearer '+creds['api_key']}
                            models = await (await client.get('/v1/models', headers=headers)).json()
                            self.assertEqual([m['id'] for m in models['data']], [aliases[label]])
                            for model in [aliases[label], 'wb-'+label]:
                                r = await client.post('/v1/chat/completions', json={'model':model}, headers=headers)
                                self.assertEqual(r.status, 200)
                                data = await r.json()
                                self.assertEqual(data['model'], model)
                                self.assertEqual(data['choices'][0]['message']['content'], label)
                                r = await client.post('/v1/chat/completions', json={'model':model, 'stream':True}, headers=headers)
                                self.assertEqual(r.status, 200)
                                text = await r.text()
                                self.assertEqual(json.loads(text.splitlines()[0][5:])['model'], model)
                                self.assertIn('data: [DONE]', text)
                            other = 'a' if label=='b' else 'b'
                            before = len(calls)
                            for forbidden in [aliases[other], 'wb-'+other, 'internal-'+label, {}, None]:
                                r = await client.post('/v1/chat/completions', json={'model':forbidden}, headers=headers)
                                self.assertEqual(r.status, 404)
                            self.assertEqual(len(calls), before)
                        self.assertEqual((await client.get('/v1/models', headers={'Authorization':'Bearer not-a-key'})).status,401)
                        if expected is not None:
                            # Malformed/duplicated credentials fail closed rather than acquiring two service scopes.
                            manager.release.data['services']['wb-b']['key'] = 'fake-a'
                            self.assertEqual((await client.get('/v1/models', headers={'Authorization':'Bearer fake-a'})).status,401)
                        return aliases

                def free_port():
                    import socket
                    with socket.socket() as sock:
                        sock.bind(('127.0.0.1',0))
                        return sock.getsockname()[1]

                aliases = await exercise(free_port())
                now = json.loads(registry.read_text('utf8'))
                self.assertEqual(now['batches'], legacy['batches'])
                self.assertEqual(now['services'], {k: dict(v, client_model_id=aliases[k[-1]]) for k,v in legacy['services'].items()})
                now['services'] = dict(reversed(list(now['services'].items())))
                for s in now['services'].values():
                    s['title'] = '显示名后来修改'
                registry.write_text(json.dumps(now), encoding='utf8')
                await exercise(free_port(), aliases)
                self.assertEqual(calls, ['a']*4+['b']*4+['a']*4+['b']*4)
