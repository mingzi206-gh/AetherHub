"""Wave 3 P2 hardening tests for C18 (remote browser auth TLS & SSH tunnel hardening)
and C19 (Windows proxy loopback bypass, aria2c system proxy, multi-shard GGUF routing,
local llama-server -ngl 999 / --fit on / OOM fallback, and deployment planner alignment).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import socket
import stat
import tempfile
import threading
import unittest
from unittest import mock

import requests

import colab_llama_worker
from compute import ephemeral_tunnel
from compute import local as compute_local
from compute import remote_browser_auth
import deployment_planner
import gateway
import model_artifacts

ROOT = Path(__file__).resolve().parent.parent


def _make_dummy_llama_binary(directory: Path, stem: str = 'llama-server') -> Path:
    fname = f'{stem}.exe' if os.name == 'nt' else stem
    p = directory / fname
    p.write_bytes(b'MZ\x00dummy' if os.name == 'nt' else b'\x7fELFdummy')
    if os.name != 'nt':
        os.chmod(p, 0o755)
    return p


class TestC18RemoteAuthTlsAndSshHardening(unittest.TestCase):
    def test_should_ignore_https_errors_defaults_false_even_with_proxy_and_custom_ca(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k.upper() not in {
                'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
                'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'NODE_EXTRA_CA_CERTS',
                'AETHERHUB_REMOTE_AUTH_INSECURE_TLS', 'AETHERHUB_IGNORE_HTTPS_ERRORS',
            }
        }
        with mock.patch.dict(os.environ, clean_env, clear=True):
            self.assertFalse(remote_browser_auth.should_ignore_https_errors())

        # Regular proxies and custom CA bundles must NEVER silently disable TLS verification
        for extra in (
            {'HTTP_PROXY': 'http://127.0.0.1:7897'},
            {'HTTPS_PROXY': 'http://127.0.0.1:7897'},
            {'ALL_PROXY': 'http://10.0.0.2:8080'},
            {'SSL_CERT_FILE': '/tmp/custom-ca.pem'},
            {'REQUESTS_CA_BUNDLE': '/tmp/custom-ca.pem'},
            {'NODE_EXTRA_CA_CERTS': '/tmp/custom-ca.pem'},
            {'HTTPS_PROXY': 'http://127.0.0.1:7897', 'SSL_CERT_FILE': '/tmp/custom-ca.pem'},
        ):
            with mock.patch.dict(os.environ, {**clean_env, **extra}, clear=True):
                self.assertFalse(
                    remote_browser_auth.should_ignore_https_errors(),
                    f'TLS verification must stay enabled for {extra}',
                )

        # Explicit opt-in via canonical switch enables insecure TLS
        for truthy in ('1', 'true', 'YES', 'on'):
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'AETHERHUB_REMOTE_AUTH_INSECURE_TLS': truthy},
                clear=True,
            ):
                self.assertTrue(remote_browser_auth.should_ignore_https_errors())

        # Canonical switch=0 overrides legacy switch=1
        with mock.patch.dict(
            os.environ,
            {
                **clean_env,
                'AETHERHUB_REMOTE_AUTH_INSECURE_TLS': '0',
                'AETHERHUB_IGNORE_HTTPS_ERRORS': '1',
            },
            clear=True,
        ):
            self.assertFalse(remote_browser_auth.should_ignore_https_errors())

        # Legacy explicit switch still works when canonical switch is unset
        with mock.patch.dict(
            os.environ,
            {**clean_env, 'AETHERHUB_IGNORE_HTTPS_ERRORS': '1'},
            clear=True,
        ):
            self.assertTrue(remote_browser_auth.should_ignore_https_errors())

    def test_is_url_allowed_strictly_requires_https_and_rejects_plaintext_http(self):
        # Plaintext http:// MUST be rejected even on allowlisted provider domains
        for blocked in (
            '',
            'http://www.modelscope.cn/login',
            'http://modelscope.cn/',
            'http://account.aliyun.com/login/login.htm',
            'http://auth.alipay.com/login/index.htm',
            'http://open.weixin.qq.com/connect/qrconnect',
            'blob:http://www.modelscope.cn/1234',
            'blob:https://evil.example.com/1234',
            'ws://www.modelscope.cn/socket',
            'ftp://www.modelscope.cn/file',
            'javascript:alert(1)',
        ):
            self.assertFalse(
                remote_browser_auth.is_url_allowed('modelscope', blocked),
                f'Expected blocked URL: {blocked!r}',
            )

        self.assertFalse(remote_browser_auth.is_url_allowed('radeon', 'http://developer.amd.com.cn/radeon/'))
        self.assertTrue(remote_browser_auth.is_url_allowed('radeon', 'https://developer.amd.com.cn/radeon/'))

        # HTTPS allowlisted URLs, about:blank, data:, and HTTPS allowlisted blob: remain allowed
        for allowed in (
            'about:blank',
            'data:image/png;base64,AAAA',
            'https://www.modelscope.cn/login',
            'https://account.aliyun.com/login/login.htm',
            'blob:https://www.modelscope.cn/uuid-99',
        ):
            self.assertTrue(
                remote_browser_auth.is_url_allowed('modelscope', allowed),
                f'Expected allowed URL: {allowed!r}',
            )

    def test_ephemeral_tunnel_ssh_uses_accept_new_private_known_hosts_and_keeps_cf_sha256(self):
        # No hardcoded StrictHostKeyChecking=no in either tunnel source file
        for rel in ('compute/ephemeral_tunnel.py', 'colab_llama_worker.py'):
            src = (ROOT / rel).read_text(encoding='utf8')
            self.assertNotIn('StrictHostKeyChecking=no', src, f'{rel} must not hardcode StrictHostKeyChecking=no')

        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in {
                'AETHERHUB_TUNNEL_KNOWN_HOSTS',
                'AETHERHUB_TUNNEL_HOST_KEY_CHECKING',
                'AETHERHUB_TUNNEL_INSECURE_SSH',
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'data with spaces'
            with mock.patch.dict(os.environ, clean_env, clear=True):
                opts = ephemeral_tunnel.resolve_ssh_host_key_options(root)
            self.assertIn('StrictHostKeyChecking=accept-new', opts)
            kh = root / 'private' / 'tunnel_known_hosts'
            self.assertTrue(kh.is_file())
            if os.name != 'nt':
                self.assertEqual(stat.S_IMODE(kh.stat().st_mode), 0o600)
            self.assertIn(f'UserKnownHostsFile="{kh}"', opts)

            # Pinned AETHERHUB_TUNNEL_KNOWN_HOSTS automatically tightens default check to yes
            pinned = Path(tmp) / 'pinned_hosts'
            pinned.write_text('localhost.run ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAItest\n', encoding='utf8')
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'AETHERHUB_TUNNEL_KNOWN_HOSTS': str(pinned)},
                clear=True,
            ):
                opts_pin = ephemeral_tunnel.resolve_ssh_host_key_options(root)
            self.assertIn('StrictHostKeyChecking=yes', opts_pin)
            self.assertIn(f'UserKnownHostsFile={pinned}', opts_pin)

            # Invalid mode env falls back safely to default accept-new
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'AETHERHUB_TUNNEL_HOST_KEY_CHECKING': 'invalid-mode'},
                clear=True,
            ):
                opts_inv = ephemeral_tunnel.resolve_ssh_host_key_options(root)
            self.assertIn('StrictHostKeyChecking=accept-new', opts_inv)

            # Explicit escape hatch opt-in works only when user requests it
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'AETHERHUB_TUNNEL_INSECURE_SSH': '1'},
                clear=True,
            ):
                opts_insec = ephemeral_tunnel.resolve_ssh_host_key_options(root)
            self.assertIn('StrictHostKeyChecking=no', opts_insec)

            # Verify EphemeralTunnel.start passes accept-new & private known_hosts to both SSH providers
            seen_cmds: list[tuple[str, list[str]]] = []
            tun = ephemeral_tunnel.EphemeralTunnel(19876, data_root=root, allow_download_cf=False)

            def _fake_spawn(provider, cmd, pattern, **kw):
                seen_cmds.append((provider, list(cmd)))
                if provider == 'pinggy':
                    return 'https://demo-hardened.run.pinggy-free.link'
                return ''

            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(ephemeral_tunnel, 'find_cloudflared', return_value=None),
                mock.patch('shutil.which', return_value='/usr/bin/ssh'),
                mock.patch.object(tun, '_try_spawn', side_effect=_fake_spawn),
            ):
                url, prov = tun.start()
            self.assertEqual(prov, 'pinggy')
            self.assertEqual(url, 'https://demo-hardened.run.pinggy-free.link')
            self.assertEqual([p for p, _ in seen_cmds], ['localhost.run', 'pinggy'])
            for _prov, cmd in seen_cmds:
                self.assertIn('StrictHostKeyChecking=accept-new', cmd)
                self.assertNotIn('StrictHostKeyChecking=no', cmd)
                self.assertTrue(any('tunnel_known_hosts' in arg for arg in cmd))

        # Wave 2 cloudflared SHA256 release pin must remain intact
        rel_info = ephemeral_tunnel.resolve_cloudflared_release('linux', 'x86_64')
        self.assertIsNotNone(rel_info)
        self.assertEqual(len(rel_info[3]), 64)

    def test_colab_worker_tunnel_watchdog_hardened_ssh_options_and_valid_ast(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k not in {
                'AETHERHUB_TUNNEL_KNOWN_HOSTS',
                'AETHERHUB_TUNNEL_HOST_KEY_CHECKING',
                'AETHERHUB_TUNNEL_INSECURE_SSH',
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            fake_proc = mock.Mock(pid=4242)
            with (
                mock.patch.object(colab_llama_worker, 'ROOT', tmp_root),
                mock.patch.object(colab_llama_worker.subprocess, 'Popen', return_value=fake_proc),
            ):
                colab_llama_worker._start_tunnel_watchdog(
                    None,
                    'http://127.0.0.1:18500',
                    tmp_root / 'cloudflared.log',
                    tmp_root / 'cf_url.txt',
                )
            wd_path = tmp_root / 'tunnel_watchdog.py'
            self.assertTrue(wd_path.is_file())
            wd_src = wd_path.read_text(encoding='utf8')
            ast.parse(wd_src)
            self.assertNotIn('StrictHostKeyChecking=no', wd_src)
            self.assertIn('_ssh_host_key_options()', wd_src)

            # Execute just the helper definitions from generated tunnel_watchdog.py (strip the infinite loop)
            helper_src = wd_src.split('\nwhile True:\n', 1)[0]
            ns: dict = {}
            with mock.patch('signal.signal'):
                exec(compile(helper_src, str(wd_path), 'exec'), ns)

            with mock.patch.dict(os.environ, clean_env, clear=True):
                opts = ns['_ssh_host_key_options']()
            self.assertIn('StrictHostKeyChecking=accept-new', opts)
            self.assertTrue((tmp_root / 'tunnel_known_hosts').is_file())
            self.assertTrue(any('tunnel_known_hosts' in arg for arg in opts))

            pinned = tmp_root / 'custom_known_hosts'
            pinned.write_text('', encoding='utf8')
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'AETHERHUB_TUNNEL_KNOWN_HOSTS': str(pinned)},
                clear=True,
            ):
                opts_pinned = ns['_ssh_host_key_options']()
            self.assertIn('StrictHostKeyChecking=yes', opts_pinned)
            self.assertIn(f'UserKnownHostsFile={pinned}', opts_pinned)

            # Wave 2 cloudflared SHA256 spec remains intact
            ver, url, sha = colab_llama_worker._resolve_cloudflared_spec()
            self.assertEqual(ver, colab_llama_worker.CLOUDFLARED_VERSION)
            self.assertIn(ver, url)
            self.assertEqual(sha, colab_llama_worker.CLOUDFLARED_LINUX_AMD64_SHA256)


class TestC19WindowsProxyLocalEngineAndPlanner(unittest.TestCase):
    def test_gateway_session_always_loopback_bypass_even_with_windows_system_proxy(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k.upper() not in {
                'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
                'SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE',
            }
        }
        fake_sys_proxies = {'http': 'http://127.0.0.1:7897', 'https': 'http://127.0.0.1:7897'}
        with (
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch('requests.utils.getproxies', return_value=fake_sys_proxies),
            mock.patch('requests.utils.proxy_bypass', return_value=False),
        ):
            s = gateway.session()
            self.assertIsInstance(s, gateway._LoopbackBypassSession)
            self.assertFalse(s.trust_env)

            # Even if a caller flips trust_env=True and Windows ProxyOverride is empty,
            # loopback targets stay strictly direct while remote targets use the system proxy.
            s.trust_env = True
            for loopback_url in (
                'http://127.0.0.1:11434/api/blobs/sha256:abc',
                'http://localhost:11434/api/create',
                'http://[::1]:18090/api/state',
                'http://127.0.0.2:8080/health',
            ):
                merged = s.merge_environment_settings(loopback_url, {}, None, True, None)
                self.assertEqual(merged['proxies'], {'http': None, 'https': None, 'all': None})

            remote = s.merge_environment_settings('https://huggingface.co/org/repo/resolve/main/m.gguf', {}, None, True, None)
            self.assertEqual(remote['proxies'].get('https'), 'http://127.0.0.1:7897')
            s.close()

    def test_local_ollama_upload_does_not_force_trust_env_true(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k.upper() not in {'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY'}
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf = root / 'model.gguf'
            gguf.write_bytes(b'GGUF')
            cfg = {'workbench_root': str(root), 'local_runtime': {'engine': 'ollama'}}
            fake_catalog = mock.Mock()
            fake_catalog._runtime_catalog.return_value = (
                [{'id': 'm1', 'alias': 'demo:q4', 'task': 'chat'}],
                {},
                {'m1': {'filename': 'model.gguf', 'bytes': 4, 'sha256': 'a' * 64}},
                {},
            )
            seen_upload_client = {}

            def _fake_import(client, base, alias, path, sha, cb):
                seen_upload_client['client'] = client
                seen_upload_client['trust_env'] = client.trust_env

            fake_resp = mock.Mock(status_code=200)
            fake_resp.raise_for_status = mock.Mock()

            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch.object(compute_local, 'probe_ollama', return_value={'url': 'http://127.0.0.1:11434', 'running': True, 'models': []}),
                mock.patch.object(compute_local, 'probe_llama', return_value={'binary': '', 'url': '', 'running': False, 'models': []}),
                mock.patch.object(compute_local, '_download_local_gguf', return_value=gguf),
                mock.patch.object(model_artifacts, 'import_local_gguf_to_ollama', side_effect=_fake_import),
                mock.patch.object(requests.Session, 'post', return_value=fake_resp),
            ):
                res = compute_local.deploy_local(
                    cfg, 'id-1', {'kind': 'language', 'model': 'm1', 'context': 8192},
                    lambda _m: None, threading.Event(), catalog_module=fake_catalog,
                )

            self.assertEqual(res['engine'], 'ollama')
            self.assertIsInstance(seen_upload_client['client'], gateway._LoopbackBypassSession)
            self.assertFalse(seen_upload_client['trust_env'])

    def test_aria2c_forwards_live_windows_or_env_proxy_and_keeps_wave2_protections(self):
        clean_env = {
            k: v for k, v in os.environ.items()
            if k.upper() not in {'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY'}
        }
        # Start a tiny real loopback listener to represent a live local proxy (e.g. Clash 127.0.0.1:<port>)
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(('127.0.0.1', 0))
        listener.listen(5)
        live_port = listener.getsockname()[1]
        self.addCleanup(listener.close)

        # Find an unused dead port
        dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        dead_sock.bind(('127.0.0.1', 0))
        dead_port = dead_sock.getsockname()[1]
        dead_sock.close()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _run_aria2(url, *, artifact=None):
                partial = root / 'm.gguf.part'
                partial.unlink(missing_ok=True)
                captured = {}

                class FakeProc:
                    def poll(self):
                        return 0

                    def wait(self, timeout=None):
                        return 0

                def fake_popen(cmd, **kw):
                    captured['cmd'] = list(cmd)
                    if '--input-file' in cmd:
                        in_p = Path(cmd[cmd.index('--input-file') + 1])
                        captured['input_path'] = in_p
                        captured['input_text'] = in_p.read_text(encoding='utf8')
                    partial.write_bytes(b'0123456789')
                    return FakeProc()

                with (
                    mock.patch.object(model_artifacts.shutil, 'which', return_value='/usr/bin/aria2c'),
                    mock.patch.object(model_artifacts.subprocess, 'Popen', side_effect=fake_popen),
                ):
                    ok = model_artifacts._download_with_aria2c(
                        [url], partial, 10, lambda *a, **k: None, artifact=artifact,
                    )
                self.assertTrue(ok)
                return captured

            # 1) Live Windows system proxy (urllib.request.getproxies) forwarded via --all-proxy
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch('urllib.request.proxy_bypass', return_value=False),
                mock.patch('urllib.request.getproxies', return_value={'https': f'http://127.0.0.1:{live_port}'}),
            ):
                cap_sys = _run_aria2('https://huggingface.co/org/repo/resolve/main/m.gguf')
            self.assertIn('--all-proxy', cap_sys['cmd'])
            self.assertEqual(cap_sys['cmd'][cap_sys['cmd'].index('--all-proxy') + 1], f'http://127.0.0.1:{live_port}')
            self.assertNotIn('--input-file', cap_sys['cmd'])

            # 2) Live system proxy + HF auth token: token stays inside 0600 --input-file, proxy passed via --all-proxy
            fake_tok = 'hf_' + 'wave3_aria2_' + 'tok123'
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch('urllib.request.proxy_bypass', return_value=False),
                mock.patch('urllib.request.getproxies', return_value={'https': f'http://127.0.0.1:{live_port}'}),
            ):
                cap_tok = _run_aria2(
                    'https://huggingface.co/org/repo/resolve/main/m.gguf',
                    artifact={'_hf_token': fake_tok},
                )
            self.assertIn('--all-proxy', cap_tok['cmd'])
            self.assertIn('--input-file', cap_tok['cmd'])
            self.assertNotIn(fake_tok, ' '.join(cap_tok['cmd']))
            self.assertIn(f'header=Authorization: Bearer {fake_tok}', cap_tok['input_text'])
            self.assertFalse(cap_tok['input_path'].exists())

            # 3) Authenticated env proxy keeps password out of CLI argv (uses 0600 --input-file)
            proxy_pw = 'p@ss_' + 'secret_99'
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'HTTPS_PROXY': f'http://alice:{proxy_pw}@127.0.0.1:{live_port}'},
                clear=True,
            ):
                cap_auth_proxy = _run_aria2('https://huggingface.co/org/repo/resolve/main/m.gguf')
            self.assertNotIn(proxy_pw, ' '.join(cap_auth_proxy['cmd']))
            self.assertIn('--input-file', cap_auth_proxy['cmd'])
            self.assertIn(f'all-proxy=http://127.0.0.1:{live_port}', cap_auth_proxy['input_text'])
            self.assertIn('all-proxy-user=alice', cap_auth_proxy['input_text'])
            self.assertIn(f'all-proxy-passwd={proxy_pw}', cap_auth_proxy['input_text'])
            self.assertFalse(cap_auth_proxy['input_path'].exists())

            # 4) Dead proxy port is NOT passed to aria2c
            with (
                mock.patch.dict(os.environ, clean_env, clear=True),
                mock.patch('urllib.request.proxy_bypass', return_value=False),
                mock.patch('urllib.request.getproxies', return_value={'https': f'http://127.0.0.1:{dead_port}'}),
            ):
                cap_dead = _run_aria2('https://huggingface.co/org/repo/resolve/main/m.gguf')
            self.assertNotIn('--all-proxy', cap_dead['cmd'])

            # 5) Unsupported socks5 proxy is NOT passed to aria2c
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'ALL_PROXY': f'socks5://127.0.0.1:{live_port}'},
                clear=True,
            ):
                with mock.patch('urllib.request.getproxies', return_value={}):
                    cap_socks = _run_aria2('https://huggingface.co/org/repo/resolve/main/m.gguf')
            self.assertNotIn('--all-proxy', cap_socks['cmd'])

            # 6) Loopback download URL never receives --all-proxy
            with mock.patch.dict(
                os.environ,
                {**clean_env, 'HTTP_PROXY': f'http://127.0.0.1:{live_port}'},
                clear=True,
            ):
                cap_loop = _run_aria2('http://127.0.0.1:18888/model.gguf')
            self.assertNotIn('--all-proxy', cap_loop['cmd'])

    def test_local_multi_shard_gguf_auto_routes_to_llama_server_and_blocks_ollama_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llama_bin = _make_dummy_llama_binary(root)
            shard1 = root / 'model-00001-of-00002.gguf'
            shard1.write_bytes(b'GGUF')

            sharded_artifact = {
                'repository': 'org/big-gguf',
                'revision': 'a' * 40,
                'filename': 'model-00001-of-00002.gguf',
                'bytes': 8 * 1024**3,
                'sha256': '1' * 64,
                'shards': [
                    {'filename': 'model-00001-of-00002.gguf', 'bytes': 4 * 1024**3, 'sha256': '1' * 64},
                    {'filename': 'model-00002-of-00002.gguf', 'bytes': 4 * 1024**3, 'sha256': '2' * 64},
                ],
            }
            fake_catalog = mock.Mock()
            fake_catalog._runtime_catalog.return_value = (
                [{'id': 'big-sharded', 'alias': 'hf/big:q4', 'task': 'chat', 'shard_count': 2}],
                {},
                {'big-sharded': sharded_artifact},
                {},
            )

            # Case 1: Ollama running + llama-server configured (even if engine='ollama') -> routes to llama-server
            for pref in ('auto', 'ollama'):
                cfg = {'workbench_root': str(root), 'local_runtime': {'engine': pref, 'llama_server_path': str(llama_bin)}}
                msgs = []
                with (
                    mock.patch.object(compute_local, 'probe_ollama', return_value={'url': 'http://127.0.0.1:11434', 'running': True, 'models': []}),
                    mock.patch.object(compute_local, 'probe_llama', return_value={'binary': str(llama_bin), 'url': '', 'running': False, 'models': []}),
                    mock.patch.object(compute_local, '_download_local_gguf', return_value=shard1),
                    mock.patch.object(model_artifacts, 'import_local_gguf_to_ollama') as m_ollama_imp,
                    mock.patch.object(compute_local, '_spawn_llama_server', return_value={'engine': 'llama.cpp', 'local_mode': 'llama-server'}) as m_spawn,
                ):
                    res = compute_local.deploy_local(
                        cfg, 'id-sharded', {'kind': 'language', 'model': 'big-sharded', 'context': 8192},
                        msgs.append, threading.Event(), catalog_module=fake_catalog,
                    )
                self.assertEqual(res['engine'], 'llama.cpp')
                m_ollama_imp.assert_not_called()
                m_spawn.assert_called_once()
                self.assertEqual(m_spawn.call_args.args[3], shard1)
                self.assertTrue(any('多分片' in str(m) for m in msgs))

            # Case 2: Ollama running WITHOUT llama-server -> raises clear Attention (never imports shard 1/N!)
            cfg_no_llama = {'workbench_root': str(root), 'local_runtime': {'engine': 'auto'}}
            with (
                mock.patch.object(compute_local, 'probe_ollama', return_value={'url': 'http://127.0.0.1:11434', 'running': True, 'models': []}),
                mock.patch.object(compute_local, 'probe_llama', return_value={'binary': '', 'url': '', 'running': False, 'models': []}),
                mock.patch.object(model_artifacts, 'import_local_gguf_to_ollama') as m_ollama_imp,
            ):
                with self.assertRaisesRegex(gateway.Attention, '多分片.*llama-server'):
                    compute_local.deploy_local(
                        cfg_no_llama, 'id-sharded-fail', {'kind': 'language', 'model': 'big-sharded', 'context': 8192},
                        lambda _m: None, threading.Event(), catalog_module=fake_catalog,
                    )
                m_ollama_imp.assert_not_called()

    def test_spawn_llama_server_uses_ngl_999_fit_on_and_recovers_via_oom_fallback_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llama_bin = _make_dummy_llama_binary(root)
            gguf = root / 'm.gguf'
            gguf.write_bytes(b'GGUF')
            cfg = {'workbench_root': str(root)}

            spawned_args: list[list[str]] = []
            attempt_idx = {'n': 0}

            class FakeChild:
                def __init__(self, idx, log_fh):
                    self.pid = 7000 + idx
                    self._idx = idx
                    if idx == 0:
                        log_fh.write(b'CUDA error: out of memory allocating KV cache\n')
                        log_fh.flush()
                        self.returncode = 1
                    elif idx == 1:
                        log_fh.write(b'ggml_cuda: failed to allocate 2048 MiB\n')
                        log_fh.flush()
                        self.returncode = 1
                    else:
                        self.returncode = None

                def poll(self):
                    return self.returncode

            def fake_popen(args, stdout=None, **kw):
                idx = attempt_idx['n']
                attempt_idx['n'] += 1
                spawned_args.append(list(args))
                return FakeChild(idx, stdout)

            ok_health = mock.Mock(status_code=200)
            ok_health.json.return_value = {'status': 'ok'}
            emitted = []

            with (
                mock.patch.object(compute_local, '_probe_llama_help', return_value='--fit [on|off] --fit-ctx N -ctk -ctv'),
                mock.patch.object(compute_local, '_free_local_port', return_value=24567),
                mock.patch.object(compute_local.subprocess, 'Popen', side_effect=fake_popen),
                mock.patch.object(requests.Session, 'get', return_value=ok_health),
                mock.patch.object(compute_local.time, 'sleep'),
            ):
                res = compute_local._spawn_llama_server(
                    cfg, 'oom-test', str(llama_bin), gguf, 'demo-alias', 16384, emitted.append, threading.Event(),
                )

            self.assertEqual(len(spawned_args), 3)
            # Tier 0: -ngl 999 + --fit on + KV q8_0 (never hardcoded -ngl 99)
            self.assertIn('-ngl', spawned_args[0])
            self.assertEqual(spawned_args[0][spawned_args[0].index('-ngl') + 1], '999')
            self.assertIn('--fit', spawned_args[0])
            self.assertEqual(spawned_args[0][spawned_args[0].index('--fit') + 1], 'on')
            self.assertEqual(spawned_args[0][spawned_args[0].index('-ctk') + 1], 'q8_0')
            # Tier 1: OOM fallback switches KV to q4_0 keeping context 16384
            self.assertEqual(spawned_args[1][spawned_args[1].index('-ctk') + 1], 'q4_0')
            self.assertEqual(spawned_args[1][spawned_args[1].index('-ctv') + 1], 'q4_0')
            self.assertEqual(spawned_args[1][spawned_args[1].index('-c') + 1], '16384')
            # Tier 2: Second OOM halves context to 8192 + KV q4_0 + --fit-ctx 8192
            self.assertEqual(spawned_args[2][spawned_args[2].index('-c') + 1], '8192')
            self.assertEqual(spawned_args[2][spawned_args[2].index('--fit-ctx') + 1], '8192')
            self.assertEqual(spawned_args[2][spawned_args[2].index('-ctk') + 1], 'q4_0')
            self.assertEqual(res['actual_context'], 8192)
            self.assertIn('fallback_note', res)
            self.assertTrue(any('OOM 自动降级' in str(m) for m in emitted))

            # Non-OOM exit must fail fast on attempt 0 without retrying
            non_oom_calls = []

            class NonOomChild:
                pid = 8888
                returncode = 1

                def poll(self):
                    return 1

            def fake_non_oom_popen(args, stdout=None, **kw):
                non_oom_calls.append(args)
                stdout.write(b'error: invalid GGUF magic header\n')
                stdout.flush()
                return NonOomChild()

            with (
                mock.patch.object(compute_local, '_probe_llama_help', return_value='--fit'),
                mock.patch.object(compute_local, '_free_local_port', return_value=24568),
                mock.patch.object(compute_local.subprocess, 'Popen', side_effect=fake_non_oom_popen),
            ):
                with self.assertRaises(gateway.Attention):
                    compute_local._spawn_llama_server(
                        cfg, 'bad-gguf', str(llama_bin), gguf, 'demo-alias', 16384, lambda _m: None, threading.Event(),
                    )
            self.assertEqual(len(non_oom_calls), 1)

    def test_deployment_planner_prefers_colab_probed_max_vram_and_aligns_local_hybrid_and_shards(self):
        providers = [
            {'id': 'colab-a100', 'name': 'Colab · 高显存 Pro (96GB)', 'vram_gib': 96},
        ]
        # Account only eligible for L4 (24 GiB) via probed snap['max_vram_gib']
        snaps_l4_only = {
            'colab-a100': {'login': 'ready', 'runtime': 'not_running', 'max_vram_gib': 24},
        }
        # 58 GiB model fits static 96G but MUST NOT fit full GPU on probed 24G
        plan_58g = deployment_planner.plan_deployment(
            files=[{'filename': 'm-70b-Q6.gguf', 'quant': 'Q6_K', 'download_gib': 58.0, 'params': 70.0, 'min_vram_gib': 66.0}],
            providers_catalog=providers,
            platform_snapshots=snaps_l4_only,
        )
        if plan_58g['best'] is not None:
            self.assertEqual(plan_58g['best']['vram_gib'], 24.0)
            self.assertNotIn(plan_58g['best']['fit_grade'], {'ideal', 'good', 'tight'})

        # 16 GiB model fits probed 24G and reports real probed vram_gib=24.0 (not static 96.0)
        plan_16g = deployment_planner.plan_deployment(
            files=[{'filename': 'm-24b-Q4.gguf', 'quant': 'Q4_K_M', 'download_gib': 16.0, 'params': 24.0, 'min_vram_gib': 20.0}],
            providers_catalog=providers,
            platform_snapshots=snaps_l4_only,
        )
        self.assertIsNotNone(plan_16g['best'])
        self.assertEqual(plan_16g['best']['machine'], 'colab-a100')
        self.assertEqual(plan_16g['best']['vram_gib'], 24.0)

        # local-gpu alignment: Ollama-only must NOT recommend multi-shard GGUF or --fit on hybrid offload
        local_prov = [{'id': 'local-gpu', 'name': '本机 GPU', 'vram_gib': 0}]
        snap_ollama_only = {
            'vram_gib': 8.0,
            'system_ram_gib': 32.0,
            'unified_memory': False,
            'ollama': {'running': True},
            'llama': {'running': False, 'binary': ''},
        }
        sharded_file = [{
            'filename': 'm-00001-of-00002.gguf', 'quant': 'Q4_K_M',
            'download_gib': 4.5, 'params': 8.0, 'min_vram_gib': 6.0, 'shard_count': 2,
        }]
        plan_shard_ollama = deployment_planner.plan_deployment(
            files=sharded_file, providers_catalog=local_prov, local_snapshot=snap_ollama_only,
        )
        self.assertIsNone(plan_shard_ollama['best'])

        oversized_for_8g = [{
            'filename': 'm-20b-Q4.gguf', 'quant': 'Q4_K_M',
            'download_gib': 13.0, 'params': 20.0, 'min_vram_gib': 16.0, 'shard_count': 1,
        }]
        plan_hybrid_ollama = deployment_planner.plan_deployment(
            files=oversized_for_8g, providers_catalog=local_prov, local_snapshot=snap_ollama_only,
        )
        self.assertIsNone(plan_hybrid_ollama['best'])

        # With managed llama-server configured, BOTH multi-shard and hybrid (--fit on) plan cleanly on local-gpu
        snap_with_llama = {
            'vram_gib': 8.0,
            'system_ram_gib': 32.0,
            'unified_memory': False,
            'ollama': {'running': True},
            'llama': {'running': False, 'binary': '/usr/bin/llama-server'},
            'settings': {'engine': 'auto'},
        }
        plan_shard_llama = deployment_planner.plan_deployment(
            files=sharded_file, providers_catalog=local_prov, local_snapshot=snap_with_llama,
        )
        self.assertIsNotNone(plan_shard_llama['best'])
        self.assertEqual(plan_shard_llama['best']['machine'], 'local-gpu')

        plan_hybrid_llama = deployment_planner.plan_deployment(
            files=oversized_for_8g, providers_catalog=local_prov, local_snapshot=snap_with_llama,
        )
        self.assertIsNotNone(plan_hybrid_llama['best'])
        self.assertEqual(plan_hybrid_llama['best']['machine'], 'local-gpu')
        self.assertEqual(plan_hybrid_llama['best']['fit_grade'], 'hybrid')
        self.assertEqual(plan_hybrid_llama['best']['offload_mode'], 'moe_cpu')
        self.assertTrue(any('llama-server --fit on' in r for r in plan_hybrid_llama['best']['reasons']))


if __name__ == '__main__':
    unittest.main()
