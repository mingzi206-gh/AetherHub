import asyncio
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compute_status


class ComputeStatusTests(unittest.IsolatedAsyncioTestCase):
    async def test_cache_coalesces_retries_retains_prior_snapshot_and_preserves_zero(self):
        results = {'kaggle': compute_status.snapshot('ready', 'running', {'unit': 'hours', 'remaining': 0})}
        calls = []

        async def probe(group, config):
            calls.append(group)
            if group == 'kaggle' and calls.count(group) == 2:
                raise TimeoutError
            return {group: results[group]} if group in results else {}

        service = compute_status.ComputeStatus({})
        with patch.object(compute_status, 'probe_child', probe):
            self.assertTrue(service.read()['refreshing'])
            self.assertTrue(service.read(force=True)['refreshing'])
            await service.task
            kaggle = service.read()['platforms']['kaggle']
            self.assertEqual(kaggle['quota']['remaining'], 0)
            self.assertFalse(service.read(force=True)['refreshing'])
            self.assertEqual(len(calls), len(compute_status.GROUPS))
            service.started -= 16
            self.assertFalse(service.read()['refreshing'])
            self.assertTrue(service.read(force=True)['refreshing'])
            await service.task
            stale = service.read()['platforms']['kaggle']
            self.assertTrue(stale['stale'])
            self.assertEqual(stale['checked_at'], kaggle['checked_at'])
            results['kaggle'] = compute_status.snapshot('expired')
            service.started -= 61
            service.read()
            await service.task
            expired = service.read()['platforms']['kaggle']
            self.assertFalse(expired['stale'])
            self.assertIsNone(expired['quota'])
            self.assertEqual(expired['login'], 'expired')
            await service.close()

    async def test_one_platform_can_finish_before_other_probes(self):
        blocked = asyncio.Event()

        async def probe(group, config):
            if group == 'radeon':
                await blocked.wait()
            return {key: compute_status.snapshot('ready') for key in compute_status.GROUPS[group]}

        service = compute_status.ComputeStatus({})
        with patch.object(compute_status, 'probe_child', probe):
            service.read()
            await asyncio.sleep(.01)
            data = service.read()
            self.assertTrue(data['refreshing'])
            self.assertEqual(data['platforms']['kaggle']['login'], 'ready')
            self.assertNotIn('radeon', data['platforms'])
            await service.close()

    async def test_modelscope_lists_once_and_honors_selected_instance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'private'
            path.mkdir()
            (path / 'modelscope-login.dpapi.json').touch()
            entries = [{'AcceleratorType': 'GPU', 'ResourceType': 'free', 'InstanceId': 'configured', 'Status': 'Stopped'},
                       {'AcceleratorType': 'GPU', 'ResourceType': 'free', 'InstanceId': 'other', 'Status': 'Running'},
                       {'AcceleratorType': 'AMD', 'ResourceType': 'free', 'InstanceId': 'amd', 'Status': 'Running', 'cookie': 'private'}]
            with patch('providers.load_image_core') as load:
                notebooks = load.return_value.ModelScopeClient.return_value.notebooks
                notebooks.return_value = entries
                data = compute_status.modelscope({'image_root': directory, 'modelscope_instances': {'modelscope-nvidia': 'configured'}})
                notebooks.assert_called_once_with()
            self.assertEqual(data['modelscope-nvidia']['runtime'], 'stopped')
            self.assertEqual(data['modelscope-amd']['runtime'], 'running')
            self.assertNotIn('private', str(data))
