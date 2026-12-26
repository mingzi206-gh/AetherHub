"""Unit tests for cross-agent integration bridge (Antigravity, Claude Code, Codex CLI, Cursor, and zero-config launchers)."""
import json
from pathlib import Path
import tempfile
import tomllib
import unittest

import agent_bridge


class FakeClient:
    def __init__(self, *, tool_supported: bool = True, models=None):
        self._tool_supported = tool_supported
        self._models = models if models is not None else [
            {
                'id': 'svc-1',
                'model': 'muse-30b-main',
                'healthy': True,
            }
        ]
        self.probed_service_ids = []

    def get(self, path: str) -> dict:
        if path == '/api/state':
            return {
                'gateway': {
                    'models': self._models,
                    'aliases': {'agent-main': 'muse-30b-main'},
                    'settings': {'fallback_fast': 'qwen-4b-fast'},
                }
            }
        raise AssertionError(f'Unexpected GET {path}')

    def post(self, path: str, body=None) -> dict:
        if path == '/api/gateway/key':
            return {'api_key': 'sk-ah-' + 'bridge-test-secret-001'}
        if path == '/api/services/test-tools':
            self.probed_service_ids.append((body or {}).get('service_id'))
            return {'supported': self._tool_supported, 'tool_name': 'get_weather'}
        raise AssertionError(f'Unexpected POST {path}')


class AgentInstallerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.home = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_install_antigravity_creates_valid_plugin_bundle_and_uninstalls_cleanly(self):
        (self.home / '.gemini' / 'config').mkdir(parents=True)
        res = agent_bridge.install_agent('antigravity', url='http://127.0.0.1:18090', home=self.home)
        self.assertTrue(res['ok'])

        plugin_dir = self.home / '.gemini' / 'config' / 'plugins' / 'aetherhub'
        manifest = json.loads((plugin_dir / 'plugin.json').read_text(encoding='utf8'))
        mcp_cfg = json.loads((plugin_dir / 'mcp_config.json').read_text(encoding='utf8'))
        self.assertEqual(manifest['name'], 'aetherhub')
        self.assertEqual(manifest['logo'], 'assets/logo.svg')
        self.assertEqual(len(manifest['suggestedPrompts']), 3)
        self.assertIn('aetherhub', mcp_cfg['mcpServers'])
        self.assertTrue((plugin_dir / 'assets' / 'logo.svg').is_file())
        self.assertTrue((plugin_dir / 'skills' / 'aetherhub' / 'SKILL.md').is_file())
        self.assertTrue((self.home / '.agents' / 'skills' / 'aetherhub' / 'SKILL.md').is_file())

        st = agent_bridge.agent_status(home=self.home)
        self.assertTrue(st['antigravity']['plugin_installed'])
        self.assertTrue(st['antigravity']['skill_installed'])

        un = agent_bridge.uninstall_agent('antigravity', home=self.home)
        self.assertTrue(un['targets']['antigravity']['removed'])
        self.assertFalse(plugin_dir.exists())

    def test_install_claude_and_cursor_preserves_existing_json_entries_and_creates_backup(self):
        claude_cfg = self.home / '.claude.json'
        claude_cfg.write_text(json.dumps({
            'theme': 'dark',
            'mcpServers': {'existing': {'command': 'npx', 'args': ['foo']}},
        }, indent=2), encoding='utf8')
        cursor_dir = self.home / '.cursor'
        cursor_dir.mkdir(parents=True)
        (cursor_dir / 'mcp.json').write_text(json.dumps({'mcpServers': {'other': {'command': 'echo'}}}), encoding='utf8')

        agent_bridge.install_agent('claude', home=self.home)
        agent_bridge.install_agent('cursor', home=self.home)

        parsed_claude = json.loads(claude_cfg.read_text(encoding='utf8'))
        self.assertEqual(parsed_claude['theme'], 'dark')
        self.assertIn('existing', parsed_claude['mcpServers'])
        self.assertIn('aetherhub', parsed_claude['mcpServers'])
        self.assertTrue((self.home / '.claude.json.aetherhub.bak').is_file())
        self.assertTrue((self.home / '.claude' / 'skills' / 'aetherhub' / 'SKILL.md').is_file())

        parsed_cursor = json.loads((cursor_dir / 'mcp.json').read_text(encoding='utf8'))
        self.assertIn('other', parsed_cursor['mcpServers'])
        self.assertIn('aetherhub', parsed_cursor['mcpServers'])

        # Idempotent re-install reports changed=False
        second = agent_bridge.install_agent('claude', home=self.home)
        self.assertFalse(second['targets']['claude']['mcp']['changed'])

        # Uninstall only removes aetherhub
        agent_bridge.uninstall_agent('claude', home=self.home)
        after_un = json.loads(claude_cfg.read_text(encoding='utf8'))
        self.assertIn('existing', after_un['mcpServers'])
        self.assertNotIn('aetherhub', after_un['mcpServers'])

    def test_install_codex_merges_valid_toml_preserving_comments_and_other_sections(self):
        codex_dir = self.home / '.codex'
        codex_dir.mkdir(parents=True)
        toml_path = codex_dir / 'config.toml'
        toml_path.write_text(
            '# User Codex config\n'
            'model = "gpt-5"\n\n'
            '[mcp_servers.other]\n'
            'command = "other-mcp"\n'
            'args = ["--flag"]\n',
            encoding='utf8',
        )

        agent_bridge.install_agent('codex', url='http://127.0.0.1:18090', home=self.home)
        raw = toml_path.read_text(encoding='utf8')
        self.assertIn('# User Codex config', raw)
        parsed = tomllib.loads(raw)
        self.assertEqual(parsed['model'], 'gpt-5')
        self.assertIn('other', parsed['mcp_servers'])
        self.assertIn('aetherhub', parsed['mcp_servers'])
        self.assertIn('http://127.0.0.1:18090', parsed['mcp_servers']['aetherhub']['args'])
        self.assertTrue((codex_dir / 'skills' / 'aetherhub' / 'SKILL.md').is_file())

        # Re-install with different port replaces cleanly without duplicate sections
        agent_bridge.install_agent('codex', url='http://127.0.0.1:18199', home=self.home)
        parsed2 = tomllib.loads(toml_path.read_text(encoding='utf8'))
        self.assertIn('http://127.0.0.1:18199', parsed2['mcp_servers']['aetherhub']['args'])

        # Uninstall preserves user sections and parses cleanly
        agent_bridge.uninstall_agent('codex', home=self.home)
        parsed3 = tomllib.loads(toml_path.read_text(encoding='utf8'))
        self.assertIn('other', parsed3['mcp_servers'])
        self.assertNotIn('aetherhub', parsed3['mcp_servers'])

    def test_install_all_detects_present_agents_only(self):
        (self.home / '.gemini' / 'config').mkdir(parents=True)
        (self.home / '.codex').mkdir(parents=True)
        res = agent_bridge.install_agent('all', home=self.home)
        self.assertIn('antigravity', res['targets'])
        self.assertIn('codex', res['targets'])
        self.assertIn('skills', res['targets'])
        self.assertNotIn('cursor', res['targets'])

    def test_resolve_mcp_command_handles_transient_uvx_cache_and_source_checkout(self):
        fake_uvx_py = self.home / 'uv' / 'cache' / 'archive-v0' / 'abc123' / 'Scripts' / 'python.exe'
        cmd, args = agent_bridge.resolve_mcp_command(
            'http://127.0.0.1:18090',
            executable=fake_uvx_py,
            which_fn=lambda name: '/usr/local/bin/uvx' if name == 'uvx' else None,
        )
        self.assertEqual(cmd, '/usr/local/bin/uvx')
        self.assertEqual(args, ['--from', 'aetherhub', 'aetherhub-mcp', '--url', 'http://127.0.0.1:18090'])

        cmd_src, args_src = agent_bridge.resolve_mcp_command(
            'http://127.0.0.1:18090',
            which_fn=lambda name: '/stale/bin/aetherhub-mcp' if name == 'aetherhub-mcp' else None,
        )
        self.assertIn('mcp_server.py', ' '.join(args_src))
        self.assertNotEqual(cmd_src, '/stale/bin/aetherhub-mcp')


class CodingCliLauncherTests(unittest.TestCase):
    def test_build_claude_launch_spec_injects_anthropic_env_and_runs_tool_probe(self):
        fake = FakeClient(tool_supported=True)
        spec = agent_bridge.build_agent_launch_spec(
            'claude',
            url='http://127.0.0.1:18090',
            extra_args=['-p', 'hello'],
            client=fake,
            which_fn=lambda name: '/usr/local/bin/' + name,
        )
        self.assertEqual(spec['model'], 'muse-30b-main')
        self.assertEqual(fake.probed_service_ids, ['svc-1'])
        self.assertEqual(spec['env_overrides']['ANTHROPIC_BASE_URL'], 'http://127.0.0.1:18090')
        self.assertEqual(spec['env_overrides']['ANTHROPIC_MODEL'], 'muse-30b-main')
        self.assertEqual(spec['env_overrides']['ANTHROPIC_SMALL_FAST_MODEL'], 'qwen-4b-fast')
        self.assertTrue(spec['env_overrides']['ANTHROPIC_AUTH_TOKEN'].startswith('sk-ah-'))
        self.assertEqual(spec['argv'], ['/usr/local/bin/claude', '-p', 'hello'])

    def test_build_codex_launch_spec_uses_inline_config_overrides_without_touching_disk(self):
        fake = FakeClient(tool_supported=True)
        spec = agent_bridge.build_agent_launch_spec(
            'codex',
            url='http://127.0.0.1:18090',
            model='agent-main',
            skip_tool_check=True,
            client=fake,
            which_fn=lambda name: '/usr/local/bin/' + name,
        )
        self.assertEqual(fake.probed_service_ids, [])
        self.assertEqual(spec['model'], 'agent-main')
        self.assertTrue(spec['env_overrides']['AETHERHUB_API_KEY'].startswith('sk-ah-'))
        self.assertIn('model_providers.aetherhub.wire_api="responses"', spec['argv'])
        self.assertIn('model_providers.aetherhub.base_url="http://127.0.0.1:18090/v1"', spec['argv'])


if __name__ == '__main__':
    unittest.main()
