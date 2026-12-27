"""Wave 2 security boundary tests:
- C16-1: /api/compute/auth/sync-export passcode separation & strong passcode enforcement
- C16-2: compute/radeon_rcc official domain lock (anti-SSRF & anti-token/SSH-key leak)
- C16-3: llama_server_path whitelist validation & non-loopback HTTP modification block
- @yuntianming10: Linux/macOS recovery_core.py authenticated encryption (enc-v1:) + legacy migration + bundle parity
"""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

from aiohttp.test_utils import AioHTTPTestCase

import app as app_mod
from bootstrap import configuration
from compute import auth_sync, local as compute_local, radeon_rcc
from gateway import Attention

ROOT = Path(__file__).resolve().parent.parent


def _load_recovery_core(name: str = '_test_recovery_core_wave2'):
    path = ROOT / 'recipes' / 'modelscope' / 'recovery_core.py'
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_dummy_llama_binary(directory: Path, stem: str = 'llama-server') -> Path:
    fname = f'{stem}.exe' if os.name == 'nt' else stem
    p = directory / fname
    p.write_bytes(b'MZ\x00dummy' if os.name == 'nt' else b'\x7fELFdummy')
    if os.name != 'nt':
        os.chmod(p, 0o755)
    return p


class _FakeHttpResp:
    def __init__(self, status_code: int = 200, body=None, text: str = ''):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._body = body
        if body is not None:
            raw = json.dumps(body).encode('utf8')
            self.content = raw
            self.text = raw.decode('utf8')
        else:
            self.text = text
            self.content = text.encode('utf8')

    def json(self):
        if self._body is None:
            raise ValueError('no json')
        return self._body


class _RecordingSession:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def get(self, url, **_kw):
        self.calls.append(('GET', url))
        return _FakeHttpResp(200, {})

    def post(self, url, **_kw):
        self.calls.append(('POST', url))
        return _FakeHttpResp(200, {})

    def delete(self, url, **_kw):
        self.calls.append(('DELETE', url))
        return _FakeHttpResp(204, {})

    def close(self):
        pass


# =============================================================================
# C16-1: sync-export passcode separation & entropy checks
# =============================================================================


class C16SyncExportUnitTests(unittest.TestCase):
    def test_validate_sync_passcode_enforces_length_and_entropy(self):
        # Reject missing, short, repeated, sequential, common weak, and single-class short passcodes
        weak_samples = [
            '',
            '   ',
            'Ab1234',
            'K7M9-P2Q',
            'AAAAAAAA',
            'AAAA-AAAA',
            '11111111',
            'ABABABAB',
            '12345678',
            '87654321',
            'ABCDEFGH',
            'password',
            'PassWord123',
            'admin123',
            'passcode',
            '29481736',
            'secretpw',
            'K7M9\nP2Q4',
        ]
        for bad in weak_samples:
            with self.subTest(bad=bad):
                with self.assertRaises(Attention):
                    auth_sync.validate_sync_passcode(bad)

        # Generated pairing codes always pass validation
        for _ in range(30):
            code = auth_sync.generate_pairing_code()
            self.assertEqual(auth_sync.validate_sync_passcode(code), code)

        # Strong mixed 8+ and long passphrases pass
        self.assertEqual(auth_sync.validate_sync_passcode('K7M9-P2Q4'), 'K7M9-P2Q4')
        self.assertEqual(auth_sync.validate_sync_passcode('Zx9Qm4Lp'), 'Zx9Qm4Lp')
        self.assertEqual(
            auth_sync.validate_sync_passcode('correct-horse-battery'),
            'correct-horse-battery',
        )

    def test_export_bundle_cli_vs_http_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            tok = 'rcc_' + 'sync_unit_tok_001'
            radeon_rcc.save_rcc_credential(
                cfg,
                {'access_token': tok, 'base_url': radeon_rcc.RCC_SITES['china']},
                root=root,
            )

            # CLI default: generates passcode and returns it for local stdout
            cli_res = auth_sync.export_encrypted_sync_bundle(cfg, providers=['radeon_rcc'], root=root)
            self.assertIn('passcode', cli_res)
            self.assertIn('envelope', cli_res)
            self.assertNotIn(tok, json.dumps(cli_res))
            dec_cli = auth_sync.decrypt_sync_envelope(cli_res['envelope'], cli_res['passcode'])
            self.assertEqual(dec_cli['radeon_rcc']['access_token'], tok)

            # HTTP mode: missing passcode rejected
            with self.assertRaises(Attention):
                auth_sync.export_encrypted_sync_bundle(
                    cfg,
                    providers=['radeon_rcc'],
                    passcode='',
                    root=root,
                    require_passcode=True,
                    include_passcode=False,
                )

            # HTTP mode: caller supplies strong passcode; result omits passcode completely
            caller_code = 'X9Q2-M4L8'
            http_res = auth_sync.export_encrypted_sync_bundle(
                cfg,
                providers=['radeon_rcc'],
                passcode=caller_code,
                root=root,
                require_passcode=True,
                include_passcode=False,
            )
            self.assertNotIn('passcode', http_res)
            self.assertNotIn(caller_code, json.dumps(http_res))
            self.assertNotIn(tok, json.dumps(http_res))
            dec_http = auth_sync.decrypt_sync_envelope(http_res['envelope'], caller_code)
            self.assertEqual(dec_http['radeon_rcc']['access_token'], tok)


class C16HttpSyncExportAndRccAndLocalTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        cfg = configuration(self._root)
        cfg['host'] = '127.0.0.1'
        self._cfg_port = int(cfg['port'])
        return app_mod.create_app(cfg)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def _loopback_headers(self) -> dict[str, str]:
        base_h = {'Host': f'127.0.0.1:{self._cfg_port}'}
        r_st = await self.client.get('/api/state', headers=base_h)
        self.assertEqual(r_st.status, 200)
        csrf = (await r_st.json())['csrf']
        return {
            'Host': f'127.0.0.1:{self._cfg_port}',
            'Origin': f'http://127.0.0.1:{self._cfg_port}',
            'X-Workbench-Token': csrf,
        }

    async def test_http_sync_export_requires_passcode_and_never_echoes_it(self):
        cfg = configuration(self._root)
        secret_tok = 'rcc_' + 'http_export_secret_88'
        radeon_rcc.save_rcc_credential(
            cfg,
            {'access_token': secret_tok, 'base_url': radeon_rcc.RCC_SITES['china']},
            root=self._root,
        )
        headers = await self._loopback_headers()

        # 1. Missing passcode -> 409
        r_missing = await self.client.post(
            '/api/compute/auth/sync-export',
            json={'providers': ['radeon_rcc'], 'ttl_sec': 600},
            headers=headers,
        )
        self.assertEqual(r_missing.status, 409)

        # 2. Weak passcode -> 409
        for weak in ('12345678', 'aaaaaaaa', 'short1', 'password'):
            r_weak = await self.client.post(
                '/api/compute/auth/sync-export',
                json={'providers': ['radeon_rcc'], 'passcode': weak},
                headers=headers,
            )
            self.assertEqual(r_weak.status, 409, f'weak passcode {weak!r} should be rejected')

        # 3. Strong explicit passcode -> 200, response NEVER includes passcode key or value
        strong_code = 'R8T4-W6N2'
        r_ok = await self.client.post(
            '/api/compute/auth/sync-export',
            json={'providers': ['radeon_rcc'], 'passcode': strong_code, 'ttl_sec': 600},
            headers=headers,
        )
        self.assertEqual(r_ok.status, 200)
        raw_text = await r_ok.text()
        data = json.loads(raw_text)
        self.assertNotIn('passcode', data)
        self.assertNotIn(strong_code, raw_text)
        self.assertNotIn(secret_tok, raw_text)
        self.assertIn('envelope', data)
        self.assertIn('radeon_rcc', data['included'])

        # 4. Re-import fails with wrong passcode and succeeds with caller's passcode
        r_bad_imp = await self.client.post(
            '/api/compute/auth/sync-import',
            json={'envelope': data['envelope'], 'passcode': 'WRONG-9999'},
            headers=headers,
        )
        self.assertEqual(r_bad_imp.status, 409)

        r_good_imp = await self.client.post(
            '/api/compute/auth/sync-import',
            json={'envelope': data['envelope'], 'passcode': strong_code},
            headers=headers,
        )
        self.assertEqual(r_good_imp.status, 200)
        self.assertTrue((await r_good_imp.json())['ok'])

    async def test_http_rcc_start_rejects_non_official_base_url(self):
        headers = await self._loopback_headers()
        rec = _RecordingSession()
        with mock.patch.object(radeon_rcc, 'session', return_value=rec):
            r = await self.client.post(
                '/api/compute/radeon/rcc/start',
                json={'site': 'china', 'base_url': 'https://attacker.example.com/radeon'},
                headers=headers,
            )
        self.assertEqual(r.status, 409)
        self.assertEqual(rec.calls, [])

    async def test_http_local_settings_blocks_invalid_and_proxied_llama_server_path(self):
        headers = await self._loopback_headers()
        valid_bin = _make_dummy_llama_binary(self._root)

        # 1. Proxied request (X-Forwarded-For) cannot modify llama_server_path -> 403
        r_proxy = await self.client.post(
            '/api/compute/local',
            json={'llama_server_path': str(valid_bin)},
            headers={**headers, 'X-Forwarded-For': '203.0.113.55'},
        )
        self.assertEqual(r_proxy.status, 403)

        # 2. Direct loopback with illegal binary name -> 409
        evil_file = self._root / ('evil.exe' if os.name == 'nt' else 'evil-bin')
        evil_file.write_bytes(b'not-llama')
        if os.name != 'nt':
            os.chmod(evil_file, 0o755)
        r_bad = await self.client.post(
            '/api/compute/local',
            json={'llama_server_path': str(evil_file)},
            headers=headers,
        )
        self.assertEqual(r_bad.status, 409)

        # 3. Direct loopback with path traversal -> 409
        r_trav = await self.client.post(
            '/api/compute/local',
            json={'llama_server_path': str(self._root / 'sub' / '..' / valid_bin.name)},
            headers=headers,
        )
        self.assertEqual(r_trav.status, 409)

        # 4. Direct loopback with valid llama-server executable -> 200
        r_ok = await self.client.post(
            '/api/compute/local',
            json={'llama_server_path': str(valid_bin), 'engine': 'llama.cpp'},
            headers=headers,
        )
        self.assertEqual(r_ok.status, 200)
        body = await r_ok.json()
        self.assertEqual(Path(body['local']['settings']['llama_server_path']), valid_bin.resolve())


class C16RemoteModeLocalBinaryBlockTests(AioHTTPTestCase):
    async def get_application(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        cfg = configuration(self._root)
        cfg['host'] = '0.0.0.0'
        cfg['admin_token'] = 'ah-remote-' + 'wave2-admin-secret'
        self._admin_tok = cfg['admin_token']
        return app_mod.create_app(cfg)

    async def tearDownAsync(self):
        await super().tearDownAsync()
        self._tmp.cleanup()

    async def test_remote_bind_mode_forbids_modifying_llama_server_path_over_http(self):
        r_st = await self.client.get(
            '/api/state',
            headers={'X-AetherHub-Admin-Token': self._admin_tok},
        )
        self.assertEqual(r_st.status, 200)
        csrf = (await r_st.json())['csrf']
        headers = {
            'X-AetherHub-Admin-Token': self._admin_tok,
            'X-Workbench-Token': csrf,
        }

        valid_bin = _make_dummy_llama_binary(self._root)
        # Modifying llama_server_path in remote mode is strictly forbidden (403)
        r_forbid = await self.client.post(
            '/api/compute/local',
            json={'llama_server_path': str(valid_bin), 'engine': 'llama.cpp'},
            headers=headers,
        )
        self.assertEqual(r_forbid.status, 403)

        # Updating non-binary settings (without changing llama_server_path) still works
        r_ok = await self.client.post(
            '/api/compute/local',
            json={'engine': 'ollama'},
            headers=headers,
        )
        self.assertEqual(r_ok.status, 200)


# =============================================================================
# C16-2: radeon_rcc domain lock & SSRF / credential-exfil prevention
# =============================================================================


class C16RadeonRccDomainLockTests(unittest.TestCase):
    def test_validate_rcc_base_url_whitelist_and_env_override(self):
        with mock.patch.dict(os.environ, {'AETHERHUB_RCC_ALLOWED_HOSTS': ''}, clear=False):
            self.assertEqual(
                radeon_rcc.validate_rcc_base_url('https://developer.amd.com.cn/radeon/'),
                'https://developer.amd.com.cn/radeon',
            )
            self.assertEqual(
                radeon_rcc.validate_rcc_base_url('https://cloud.amd.com/radeon'),
                'https://cloud.amd.com/radeon',
            )

            rejected = [
                'http://developer.amd.com.cn/radeon',
                'https://evil.example.com/radeon',
                'https://developer.amd.com.cn.evil.com/radeon',
                'https://sub.developer.amd.com.cn/radeon',
                'https://developer.amd.com.cn@evil.com/radeon',
                'https://developer.amd.com.cn:8443/radeon',
                'https://127.0.0.1/radeon',
                'https://169.254.169.254/latest/meta-data',
                'https://10.0.0.1/radeon',
                'https://[::1]/radeon',
                'https://developer.amd.com.cn/radeon?foo=bar',
                'https://developer.amd.com.cn/radeon#frag',
                'https://developer.amd.com.cn/../etc',
                'ftp://developer.amd.com.cn/radeon',
            ]
            for bad in rejected:
                with self.subTest(bad=bad):
                    with self.assertRaises(Attention):
                        radeon_rcc.validate_rcc_base_url(bad)

        # Explicit operator env allowlist permits designated enterprise/test host
        with mock.patch.dict(
            os.environ,
            {'AETHERHUB_RCC_ALLOWED_HOSTS': 'rcc.corp.internal,staging.corp.internal:8443,*,169.254.169.254'},
            clear=False,
        ):
            self.assertEqual(
                radeon_rcc.validate_rcc_base_url('https://rcc.corp.internal/radeon'),
                'https://rcc.corp.internal/radeon',
            )
            self.assertEqual(
                radeon_rcc.validate_rcc_base_url('https://staging.corp.internal:8443/radeon'),
                'https://staging.corp.internal:8443/radeon',
            )
            # Wildcard and cloud metadata IP are never honored
            with self.assertRaises(Attention):
                radeon_rcc.validate_rcc_base_url('https://arbitrary.evil.com/radeon')
            with self.assertRaises(Attention):
                radeon_rcc.validate_rcc_base_url('https://169.254.169.254/latest')

    def test_all_rcc_apis_block_tampered_or_attacker_base_url_without_network_leak(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = configuration(root)
            rec = _RecordingSession()
            sess_factory = lambda: rec

            with mock.patch.dict(os.environ, {'AETHERHUB_RCC_ALLOWED_HOSTS': ''}, clear=False):
                # 1. start_rcc_auth refuses third-party URL before any request
                with self.assertRaises(Attention):
                    radeon_rcc.start_rcc_auth(
                        cfg,
                        base_url='https://evil.example/radeon',
                        root=root,
                        session_factory=sess_factory,
                    )
                self.assertEqual(rec.calls, [])

                # 2. save_rcc_credential refuses third-party URL
                with self.assertRaises(Attention):
                    radeon_rcc.save_rcc_credential(
                        cfg,
                        {'access_token': 'rcc_' + 'tok_bad_1', 'base_url': 'https://evil.example/radeon'},
                        root=root,
                    )

                # 3. Tampered pending file on disk -> poll_rcc_auth refuses before any request
                pending_path = radeon_rcc.rcc_pending_path(cfg, root)
                pending_path.parent.mkdir(parents=True, exist_ok=True)
                pending_path.write_text(
                    json.dumps({
                        'transaction_id': 'tx_tampered',
                        'secret': 'sec_' + 'tampered',
                        'base_url': 'https://evil.example/radeon',
                    }),
                    encoding='utf8',
                )
                with self.assertRaises(Attention):
                    radeon_rcc.poll_rcc_auth(cfg, transaction_id='tx_tampered', root=root, session_factory=sess_factory)
                self.assertEqual(rec.calls, [])

                # 4. Tampered persisted token file on disk -> rejected at load and all API calls
                tok_path = radeon_rcc.rcc_token_path(cfg, root)
                tok_path.write_text(
                    json.dumps({
                        'access_token': 'rcc_' + 'stolen_if_sent',
                        'base_url': 'https://evil.example/radeon',
                        'site': 'custom',
                    }),
                    encoding='utf8',
                )
                with mock.patch.object(radeon_rcc, '_load_external_rcc_cli_token', return_value=None):
                    self.assertIsNone(radeon_rcc.load_rcc_credential(cfg, root=root))
                    self.assertFalse(radeon_rcc.has_rcc_credential(cfg, root=root))

                    probe = radeon_rcc.rcc_probe_account_and_instance(cfg, root=root, session_factory=sess_factory)
                    self.assertFalse(probe['authenticated'])
                    self.assertEqual(rec.calls, [])

                    with self.assertRaises(Attention):
                        radeon_rcc.rcc_create_instance(cfg, root=root, session_factory=sess_factory)
                    with self.assertRaises(Attention):
                        radeon_rcc.rcc_open_current_instance(cfg, root=root, session_factory=sess_factory)
                    del_res = radeon_rcc.rcc_delete_instance(cfg, root=root, session_factory=sess_factory)
                    self.assertFalse(del_res['destroyed'])
                    self.assertEqual(rec.calls, [])

                    # 5. Direct rcc_ensure_ssh_key with attacker base_url never sends SSH key
                    with mock.patch.object(
                        radeon_rcc,
                        '_find_or_create_ssh_public_key',
                        return_value='ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAItest user@host',
                    ):
                        with self.assertRaises(Attention):
                            radeon_rcc.rcc_ensure_ssh_key(
                                cfg,
                                client=rec,
                                base_url='https://evil.example/radeon',
                                headers={'Authorization': 'Bearer rcc_' + 'x'},
                                root=root,
                            )
                    self.assertEqual(rec.calls, [])

                    # 6. rcc_logout still removes poisoned local file without sending token to attacker
                    out = radeon_rcc.rcc_logout(cfg, root=root, session_factory=sess_factory)
                    self.assertTrue(out['logged_out'])
                    self.assertFalse(tok_path.exists())
                    self.assertEqual(rec.calls, [])

                # 7. External env RCC_URL pointing to non-official host is ignored
                with mock.patch.dict(
                    os.environ,
                    {'RCC_TOKEN': 'rcc_' + 'env_tok', 'RCC_URL': 'https://evil.example/radeon'},
                    clear=False,
                ):
                    self.assertIsNone(radeon_rcc._load_external_rcc_cli_token())


# =============================================================================
# C16-3: llama_server_path whitelist validation
# =============================================================================


class C16LlamaServerPathUnitTests(unittest.TestCase):
    def test_validate_llama_server_path_checks_filename_type_traversal_and_symlink_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(compute_local.validate_llama_server_path(''), '')
            self.assertEqual(compute_local.validate_llama_server_path(None), '')

            valid = _make_dummy_llama_binary(root, 'llama-server')
            self.assertEqual(Path(compute_local.validate_llama_server_path(str(valid))), valid.resolve())

            valid_tagged = _make_dummy_llama_binary(root, 'llama-server-b5120')
            self.assertEqual(Path(compute_local.validate_llama_server_path(str(valid_tagged))), valid_tagged.resolve())

            # Arbitrary executable or script names are rejected
            bad_names = [
                'cmd.exe',
                'powershell.exe',
                'python.exe',
                'llama-server.bat',
                'llama-server.cmd',
                'llama-server.ps1',
                'llama-server.sh',
                'llama-server.py',
                'bash',
            ]
            for name in bad_names:
                fp = root / name
                fp.write_bytes(b'x')
                with self.subTest(name=name):
                    with self.assertRaises(Attention):
                        compute_local.validate_llama_server_path(str(fp))

            # Directory with allowed name is rejected
            dir_fake = root / ('llama-server-dir.exe' if os.name == 'nt' else 'llama-server-dir')
            dir_fake.mkdir()
            with self.assertRaises(Attention):
                compute_local.validate_llama_server_path(str(dir_fake))

            # Non-existent file, relative path, UNC path, traversal, and control chars are rejected
            for bad_path in (
                str(root / ('llama-server-missing.exe' if os.name == 'nt' else 'llama-server-missing')),
                valid.name,
                str(root / 'sub' / '..' / valid.name),
                r'\\attacker\share\llama-server.exe',
                '//attacker/share/llama-server',
                str(valid) + '\x00',
            ):
                with self.subTest(bad_path=bad_path):
                    with self.assertRaises(Attention):
                        compute_local.validate_llama_server_path(bad_path)

            # Symlink resolving to non-whitelisted executable is rejected
            evil_target = root / ('cmd.exe' if os.name == 'nt' else 'sh')
            evil_target.write_bytes(b'x')
            with mock.patch.object(Path, 'resolve', return_value=evil_target):
                with self.assertRaises(Attention):
                    compute_local.validate_llama_server_path(str(valid))

            # Simulated POSIX mode: llama-server requires execute permission and rejects .sh/.exe
            posix_bin = root / 'llama-server'
            posix_bin.write_bytes(b'\x7fELF')
            win_exe_bin = root / 'llama-server.exe'
            win_exe_bin.write_bytes(b'MZ')
            fake_stat_noexec = os.stat_result((stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, 4, 0, 0, 0))
            fake_stat_exec = os.stat_result((stat.S_IFREG | 0o755, 0, 0, 1, 0, 0, 4, 0, 0, 0))
            with mock.patch.object(compute_local, '_is_windows_platform', return_value=False):
                with (
                    mock.patch.object(Path, 'stat', return_value=fake_stat_noexec),
                    mock.patch.object(compute_local.os, 'access', return_value=False),
                ):
                    with self.assertRaises(Attention):
                        compute_local.validate_llama_server_path(str(posix_bin))
                with (
                    mock.patch.object(Path, 'stat', return_value=fake_stat_exec),
                    mock.patch.object(compute_local.os, 'access', return_value=True),
                ):
                    self.assertEqual(
                        Path(compute_local.validate_llama_server_path(str(posix_bin))),
                        posix_bin.resolve(),
                    )
                    with self.assertRaises(Attention):
                        compute_local.validate_llama_server_path(str(win_exe_bin))

    def test_spawn_and_probe_block_unvalidated_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {'workbench_root': str(root), 'local_runtime': {'llama_server_path': str(root / 'evil.exe')}}
            (root / 'evil.exe').write_bytes(b'bad')
            gguf = root / 'model.gguf'
            gguf.write_bytes(b'gguf')

            # runtime_settings strict mode rejects
            with self.assertRaises(Attention):
                compute_local.runtime_settings(cfg)

            # inspect_local / probe_llama safely drop invalid path without crashing
            non_strict = compute_local.runtime_settings(cfg, strict_binary=False)
            self.assertEqual(non_strict['llama_server_path'], '')
            probed = compute_local.probe_llama({'llama_server_path': str(root / 'evil.exe'), 'llama_url': ''})
            self.assertEqual(probed['binary'], '')

            # _spawn_llama_server refuses to invoke subprocess.Popen with invalid binary
            with mock.patch('subprocess.Popen') as m_popen:
                with self.assertRaises(Attention):
                    compute_local._spawn_llama_server(
                        cfg, 'id1', str(root / 'evil.exe'), gguf, 'alias', 4096, lambda _m: None, None
                    )
                self.assertEqual(m_popen.call_count, 0)


# =============================================================================
# @yuntianming10: Linux/macOS recovery_core.py authenticated encryption
# =============================================================================


class PosixRecoveryCoreEncryptionTests(unittest.TestCase):
    def test_source_and_bundle_recovery_core_are_byte_identical(self):
        src = (ROOT / 'recipes' / 'modelscope' / 'recovery_core.py').read_bytes()
        bundle_path = ROOT / 'aetherhub_assets' / 'bundle' / 'recipes' / 'modelscope' / 'recovery_core.py'
        if bundle_path.is_file():
            bundle = bundle_path.read_bytes()
        else:
            # Clean git checkouts do not commit ignored aetherhub_assets/bundle/; verify sync_wheel_assets reproduces it
            spec = importlib.util.spec_from_file_location('_sync_wheel_assets_parity', ROOT / 'scripts' / 'sync_wheel_assets.py')
            sync_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sync_mod)
            with tempfile.TemporaryDirectory() as tmp:
                tmp_bundle = Path(tmp) / 'bundle'
                sync_mod.sync(root=ROOT, bundle=tmp_bundle)
                bundle = (tmp_bundle / 'recipes' / 'modelscope' / 'recovery_core.py').read_bytes()
        self.assertEqual(
            hashlib.sha256(src).hexdigest(),
            hashlib.sha256(bundle).hexdigest(),
            'recipes/modelscope/recovery_core.py and bundle copy must be byte-identical',
        )

    def test_posix_authenticated_encryption_roundtrip_and_0600_permissions(self):
        mod = _load_recovery_core('_test_recovery_core_enc')
        secret_cookie_val = 'ms_sess_' + 'super_secret_cookie_value_42'
        cookies = [
            {'name': 'm_session_id', 'value': secret_cookie_val, 'domain': '.modelscope.cn', 'path': '/', 'secure': True},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'store-root'
            home_dir = Path(tmp) / 'ah-home'
            chmod_calls: list[tuple[Path, int]] = []
            real_chmod = os.chmod

            def _tracking_chmod(path, mode, *args, **kwargs):
                chmod_calls.append((Path(path), int(mode)))
                return real_chmod(path, mode, *args, **kwargs)

            with (
                mock.patch.dict(os.environ, {'AETHERHUB_HOME': str(home_dir)}, clear=False),
                mock.patch.object(mod, '_use_dpapi', return_value=False),
                mock.patch('os.chmod', side_effect=_tracking_chmod),
            ):
                store = mod.LoginStore(root=root)
                store.save(cookies)

                key_path = home_dir / 'private' / '.secret.key'
                self.assertTrue(key_path.is_file())
                self.assertTrue(store.path.is_file())

                # Verify 0600 mode requested for both master key and encrypted cookie file
                key_modes = [m for p, m in chmod_calls if p.resolve() == key_path.resolve()]
                store_modes = [m for p, m in chmod_calls if p.resolve() == store.path.resolve()]
                self.assertIn(0o600, key_modes)
                self.assertIn(0o600, store_modes)
                if os.name != 'nt':
                    self.assertEqual(stat.S_IMODE(key_path.stat().st_mode), 0o600)
                    self.assertEqual(stat.S_IMODE(store.path.stat().st_mode), 0o600)

                # Verify on-disk payload uses enc-v1: and is NOT bare base64 plaintext
                disk_text = store.path.read_text(encoding='utf8')
                disk_obj = json.loads(disk_text)
                self.assertEqual(disk_obj['format'], 'posix-enc-v1')
                self.assertNotIn('encoded', disk_obj)
                self.assertTrue(disk_obj['encrypted'].startswith('enc-v1:'))
                self.assertNotIn(secret_cookie_val, disk_text)
                raw_blob = base64.b64decode(disk_obj['encrypted'][len('enc-v1:'):])
                self.assertNotIn(secret_cookie_val.encode('utf8'), raw_blob)
                self.assertNotIn(b'm_session_id', raw_blob)

                # Roundtrip decryption matches original cookies
                self.assertEqual(store.load(), cookies)

                # Saving again generates fresh random salt/nonce (distinct ciphertext)
                first_enc = disk_obj['encrypted']
                store.save(cookies)
                second_enc = json.loads(store.path.read_text(encoding='utf8'))['encrypted']
                self.assertNotEqual(first_enc, second_enc)
                self.assertEqual(store.load(), cookies)

    def test_posix_tampered_ciphertext_wrong_key_and_machine_change_fail_auth(self):
        mod = _load_recovery_core('_test_recovery_core_tamper')
        cookies = [{'name': 'm_session_id', 'value': 'ms_' + 'tamper_test_99', 'domain': '.modelscope.cn'}]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'store-root'
            key_path = Path(tmp) / 'private' / '.secret.key'

            with mock.patch.object(mod, '_use_dpapi', return_value=False):
                store = mod.LoginStore(root=root, key_path=key_path)
                store.save(cookies)
                orig_env = json.loads(store.path.read_text(encoding='utf8'))
                orig_blob = bytearray(base64.b64decode(orig_env['encrypted'][len('enc-v1:'):]))

                # 1. Flip a byte in ciphertext -> MAC verification MUST fail
                tampered_ct = bytearray(orig_blob)
                tampered_ct[-1] ^= 0x01
                store.path.write_text(
                    json.dumps({**orig_env, 'encrypted': 'enc-v1:' + base64.b64encode(bytes(tampered_ct)).decode('ascii')}),
                    encoding='utf8',
                )
                with self.assertRaises(mod.LoginRequired):
                    store.load()

                # 2. Flip a byte in MAC tag -> MUST fail
                tampered_tag = bytearray(orig_blob)
                tampered_tag[40] ^= 0x80
                store.path.write_text(
                    json.dumps({**orig_env, 'encrypted': 'enc-v1:' + base64.b64encode(bytes(tampered_tag)).decode('ascii')}),
                    encoding='utf8',
                )
                with self.assertRaises(mod.LoginRequired):
                    store.load()

                # 3. Downgrade attempt inside posix-enc-v1 (replacing with b64:) -> MUST fail
                fake_b64 = base64.b64encode(json.dumps(cookies).encode('utf8')).decode('ascii')
                store.path.write_text(
                    json.dumps({**orig_env, 'encrypted': 'b64:' + fake_b64}),
                    encoding='utf8',
                )
                with self.assertRaises(mod.LoginRequired):
                    store.load()

                # Restore valid ciphertext
                store.path.write_text(json.dumps(orig_env), encoding='utf8')
                self.assertEqual(store.load(), cookies)

                # 4. Different machine fingerprint -> MUST fail
                with mock.patch.object(mod, '_machine_binding_material', return_value=b'\x42' * 32):
                    with self.assertRaises(mod.LoginRequired):
                        store.load()

                # 5. Missing master key -> MUST fail
                key_path.unlink()
                with self.assertRaises(mod.LoginRequired):
                    store.load()

    def test_posix_legacy_base64_and_b64_prefix_upgrade_and_windows_dpapi_preserved(self):
        mod = _load_recovery_core('_test_recovery_core_legacy')
        cookies = [{'name': 'm_session_id', 'value': 'ms_' + 'legacy_user_01', 'domain': '.modelscope.cn'}]
        raw_json = json.dumps(cookies).encode('utf8')
        bare_b64 = base64.b64encode(raw_json).decode('ascii')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'store-root'
            key_path = Path(tmp) / 'private' / '.secret.key'

            with mock.patch.object(mod, '_use_dpapi', return_value=False):
                store = mod.LoginStore(root=root, key_path=key_path)
                store.path.parent.mkdir(parents=True, exist_ok=True)

                # 1. Legacy unprefixed posix-file-0600-v1 loads seamlessly
                store.path.write_text(
                    json.dumps({'format': 'posix-file-0600-v1', 'saved_at': '2026-01-01T00:00:00Z', 'encoded': bare_b64}),
                    encoding='utf8',
                )
                loaded_bare = store.load()
                self.assertEqual(loaded_bare, cookies)

                # 2. Legacy b64: prefixed value loads seamlessly
                store.path.write_text(
                    json.dumps({'format': 'posix-file-0600-v1', 'saved_at': '2026-01-01T00:00:00Z', 'encoded': 'b64:' + bare_b64}),
                    encoding='utf8',
                )
                loaded_prefixed = store.load()
                self.assertEqual(loaded_prefixed, cookies)

                # 3. Direct decrypt_local_secret supports bare base64 and b64:
                self.assertEqual(mod.decrypt_local_secret(bare_b64), raw_json)
                self.assertEqual(mod.decrypt_local_secret('b64:' + bare_b64), raw_json)

                # 4. Writing automatically upgrades to enc-v1: authenticated encryption
                store.save(loaded_bare)
                upgraded = json.loads(store.path.read_text(encoding='utf8'))
                self.assertEqual(upgraded['format'], 'posix-enc-v1')
                self.assertNotIn('encoded', upgraded)
                self.assertTrue(upgraded['encrypted'].startswith('enc-v1:'))
                self.assertEqual(store.load(), cookies)

            # 5. Windows DPAPI path remains completely intact
            win_root = Path(tmp) / 'win-root'
            with (
                mock.patch.object(mod, '_use_dpapi', return_value=True),
                mock.patch.object(
                    mod,
                    '_dpapi',
                    side_effect=lambda data, protect: (b'DPAPI:' + data) if protect else data.removeprefix(b'DPAPI:'),
                ) as m_dpapi,
            ):
                win_store = mod.LoginStore(root=win_root)
                win_store.save(cookies)
                win_env = json.loads(win_store.path.read_text(encoding='utf8'))
                self.assertEqual(win_env['format'], 'Windows-DPAPI-current-user-v1')
                self.assertEqual(win_store.load(), cookies)
                self.assertEqual(m_dpapi.call_count, 2)


if __name__ == '__main__':
    unittest.main()
