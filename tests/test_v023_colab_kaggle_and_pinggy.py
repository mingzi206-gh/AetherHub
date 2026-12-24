"""Tests for AetherHub v0.2.3: Pinggy banner URL regex fix, google-colab-cli package fix, and two-step Kaggle/Colab OAuth."""
import io
import json
from pathlib import Path
import re
import tempfile
import tomllib
import unittest
from unittest import mock

from bootstrap import configuration
from compute import auth_sync, ephemeral_tunnel
import desktop
from gateway import Attention

ROOT = Path(__file__).resolve().parent.parent


class TestPinggyRegexAndColabPackaging(unittest.TestCase):
    def test_pinggy_regex_ignores_dashboard_and_matches_free_link_variants(self):
        banner = (
            "You are not authenticated.\n"
            "Your tunnel will expire in 60 minutes.\n"
            "Dashboard: https://dashboard.pinggy.io\n"
            "http://mcrkb-2a04-4e41-28-137a--cd30-137a.run.pinggy-free.link\n"
            "https://mcrkb-2a04-4e41-28-137a--cd30-137a.run.pinggy-free.link\n"
        )
        m1 = ephemeral_tunnel.PINGGY_RE.search(banner)
        self.assertIsNotNone(m1)
        self.assertEqual(m1.group(0), 'https://mcrkb-2a04-4e41-28-137a--cd30-137a.run.pinggy-free.link')
        self.assertIsNone(ephemeral_tunnel.PINGGY_RE.search('https://dashboard.pinggy.io'))

        m2 = ephemeral_tunnel.PINGGY_RE.search('https://demo-123.a.free.pinggy.link')
        self.assertIsNotNone(m2)
        self.assertEqual(m2.group(0), 'https://demo-123.a.free.pinggy.link')

        worker_src = (ROOT / 'colab_llama_worker.py').read_text(encoding='utf8')
        self.assertIn('pinggy(?:-free)?', worker_src)
        self.assertNotIn('pinggy\\.(?:link|io)', worker_src)

    def test_pyproject_uses_official_google_colab_cli(self):
        pyp = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf8'))
        colab_deps = pyp['project']['optional-dependencies']['colab']
        self.assertTrue(any(d.startswith('google-colab-cli') for d in colab_deps), colab_deps)
        self.assertFalse(any(re.fullmatch(r'colab-cli([<>=!~].*)?', d.strip()) for d in colab_deps), colab_deps)


class TestHeadlessColabAndKaggleOAuth(unittest.TestCase):
    def test_colab_headless_oauth_reads_google_colab_cli_config_and_exchanges_token(self):
        fake_cfg = {
            'installed': {
                'client_id': 'test-colab-client-id.apps.googleusercontent.com',
                'client_secret': 'test-colab-' + 'secret',
                'auth_uri': 'https://accounts.google.com/o/oauth2/v2/auth',
                'token_uri': 'https://oauth2.googleapis.com/token',
            }
        }
        fake_scopes = ['profile', 'email', 'https://www.googleapis.com/auth/colaboratory']
        fake_redirect = 'https://colab.research.google.com/tun/m/auth-callback'

        class _FakeResp:
            ok = True
            status_code = 200
            def json(self):
                return {'access_token': 'ya29.' + 'fake_access', 'refresh_token': '1//' + 'fake_refresh'}

        class _FakeSess:
            def __init__(self):
                self.posts = []
            def post(self, url, data=None, timeout=None):
                self.posts.append((url, data))
                return _FakeResp()
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            cfg = configuration(tmp_root)
            fake_sess = _FakeSess()
            with (
                mock.patch.object(auth_sync, '_load_google_colab_oauth_config', return_value=(fake_cfg, fake_scopes, fake_redirect)),
                mock.patch('pathlib.Path.home', return_value=tmp_root),
            ):
                started = auth_sync.start_colab_headless_oauth(cfg, account_label='muse1', root=tmp_root)
                self.assertEqual(started['status'], 'authorization_required')
                self.assertIn('accounts.google.com', started['auth_url'])
                self.assertIn('colab.research.google.com', started['auth_url'])

                finished = auth_sync.finish_colab_headless_oauth(cfg, '4/0A_fake_code', root=tmp_root, session_factory=lambda: fake_sess)
                self.assertTrue(finished['ok'])
                self.assertEqual(finished['account'], 'token.muse1.json')
                saved = json.loads((tmp_root / '.config' / 'colab-cli' / 'token.muse1.json').read_text(encoding='utf8'))
                self.assertEqual(saved['refresh_token'], '1//' + 'fake_refresh')
                self.assertEqual(fake_sess.posts[0][1]['redirect_uri'], fake_redirect)

    def test_kaggle_cli_two_step_oauth_and_kaggle_json_file_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            # 1) --start triggers two-step OAuth
            out1 = io.StringIO()
            with mock.patch.object(
                auth_sync,
                'start_kaggle_headless_oauth',
                return_value={'status': 'authorization_required', 'provider': 'kaggle', 'auth_url': 'https://www.kaggle.com/oauth/authorize?demo=1'},
            ) as m_start:
                with mock.patch('sys.stdout', out1):
                    rc1 = desktop.main(['auth', 'kaggle', '--start', '--home', str(tmp_root)])
            self.assertEqual(rc1, 0)
            self.assertEqual(m_start.call_count, 1)
            self.assertIn('kaggle.com/oauth', json.loads(out1.getvalue())['auth_url'])

            # 2) --code finishes OAuth
            out2 = io.StringIO()
            with mock.patch.object(
                auth_sync,
                'finish_kaggle_headless_oauth',
                return_value={'ok': True, 'provider': 'kaggle', 'username': 'alice', 'via': 'kaggle_oauth'},
            ) as m_fin:
                with mock.patch('sys.stdout', out2):
                    rc2 = desktop.main(['auth', 'kaggle', '--code', 'verify-123', '--home', str(tmp_root)])
            self.assertEqual(rc2, 0)
            self.assertEqual(m_fin.call_args.args[1], 'verify-123')

            # 3) --key-file kaggle.json parses both username and key automatically
            kj = tmp_root / 'kaggle.json'
            kj.write_text(json.dumps({'username': 'bob', 'key': 'kg_' + 'key_999'}), encoding='utf8')
            out3 = io.StringIO()
            with mock.patch.object(auth_sync, 'configure_kaggle_headless', return_value={'ok': True, 'username': 'bob'}) as m_cfg:
                with mock.patch('sys.stdout', out3):
                    rc3 = desktop.main(['auth', 'kaggle', '--key-file', str(kj), '--home', str(tmp_root)])
            self.assertEqual(rc3, 0)
            self.assertEqual(m_cfg.call_args.kwargs['username'], 'bob')
            self.assertEqual(m_cfg.call_args.kwargs['api_key'], 'kg_' + 'key_999')


if __name__ == '__main__':
    unittest.main()
