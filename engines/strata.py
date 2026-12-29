"""Multi-platform Strata inference engine (CUDA & ROCm/HIP; Local / ModelScope / Radeon / Colab / Kaggle)."""
import hashlib
import json
import os
from pathlib import Path
import re

DEFAULT_STRATA_RELEASE = 'v0.2.29'
DEFAULT_STRATA_CUDA_ASSET = 'strata-q4-lite-0.1.77-linux-x86_64-cuda-cuda12.tar.gz'
DEFAULT_STRATA_ROCM_ASSET = 'strata-q4-lite-0.1.77-linux-x86_64-rocm.tar.gz'
# Fallback third-party GitHub reverse proxies used ONLY after official GitHub fails;
# every downloaded payload is strictly verified against pinned/override SHA256 before extraction.
STRATA_FALLBACK_MIRROR_PREFIXES = (
    'https://gh-proxy.org/',
    'https://cdn.gh-proxy.org/',
    'https://gh-proxy.com/',
    'https://ghfast.top/',
)
STRATA_MIRROR_PREFIXES = STRATA_FALLBACK_MIRROR_PREFIXES

# Verified official SHA256 digests from GitHub Releases (Niko1221/Strata).
STRATA_RELEASE_SHA256 = {
    (DEFAULT_STRATA_RELEASE, DEFAULT_STRATA_CUDA_ASSET): 'e6e77574c29c99a69d4c3997058c7fbc15a4db94b6bdb4de3403d03264f9104c',
    (DEFAULT_STRATA_RELEASE, 'src'): 'ae410010d8eec6157e40fc097fb0c8194c828f21da46466521b3e0cdcf845cf8',
}
_SHA256_RE = re.compile(r'^[0-9a-fA-F]{64}$')


def _strata_asset_name(backend: str) -> str:
    return DEFAULT_STRATA_ROCM_ASSET if backend == 'rocm' else DEFAULT_STRATA_CUDA_ASSET


def _validate_sha256_env(env_name: str) -> str | None:
    raw = (os.environ.get(env_name) or '').strip()
    if not raw:
        return None
    if not _SHA256_RE.fullmatch(raw):
        raise ValueError(f'Invalid {env_name}: expected 64-char hex SHA256')
    return raw.lower()


def resolve_strata_sha256(release_tag: str, backend: str) -> tuple[str | None, str | None]:
    """Resolve pinned (binary_sha256, source_sha256) with explicit env override support."""
    asset = _strata_asset_name(backend)
    backend_env = 'AETHERHUB_STRATA_ROCM_SHA256' if backend == 'rocm' else 'AETHERHUB_STRATA_CUDA_SHA256'
    bin_sha = (
        _validate_sha256_env(backend_env)
        or _validate_sha256_env('AETHERHUB_STRATA_BIN_SHA256')
        or STRATA_RELEASE_SHA256.get((release_tag, asset))
    )
    src_sha = (
        _validate_sha256_env('AETHERHUB_STRATA_SRC_SHA256')
        or STRATA_RELEASE_SHA256.get((release_tag, 'src'))
    )
    return bin_sha, src_sha


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def strata_artifact_urls(release_tag: str, backend: str, *, mirror_base: str = '') -> tuple[list[str], list[str]]:
    """Build candidate URL lists (binary tarball, source tarball).

    Order: explicit user mirror_base (if configured) -> official GitHub release/codeload ->
    labeled third-party fallback mirrors (all verified by SHA256 before extraction).
    """
    asset = _strata_asset_name(backend)
    gh_bin = f'https://github.com/Niko1221/Strata/releases/download/{release_tag}/{asset}'
    gh_src = f'https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/{release_tag}'
    bin_urls: list[str] = []
    src_urls: list[str] = []
    custom = (mirror_base or '').strip().rstrip('/')
    if custom:
        bin_urls.append(f'{custom}/{asset}')
        src_urls.append(f'{custom}/strata-src-{release_tag}.tar.gz')
    # Official GitHub sources first by default.
    bin_urls.append(gh_bin)
    src_urls.append(gh_src)
    # Fallback mirrors (protected by mandatory SHA256 verification).
    for prefix in STRATA_FALLBACK_MIRROR_PREFIXES:
        bin_urls.append(prefix + gh_bin)
        src_urls.append(prefix + gh_src)
    return bin_urls, src_urls


def stage_strata_tarballs_locally(
    cache_dir: Path,
    release_tag: str,
    backend: str,
    *,
    mirror_base: str = '',
    emit=None,
    expected_bin_sha256: str | None = None,
    expected_src_sha256: str | None = None,
) -> tuple[Path, Path]:
    """Download, SHA256-verify, and cache Strata binary/source tarballs locally for relay upload."""
    import requests
    import urllib.request

    resolved_bin_sha, resolved_src_sha = resolve_strata_sha256(release_tag, backend)
    bin_sha = (expected_bin_sha256 or resolved_bin_sha or '').strip().lower()
    src_sha = (expected_src_sha256 or resolved_src_sha or '').strip().lower()
    if not _SHA256_RE.fullmatch(bin_sha):
        backend_env = 'AETHERHUB_STRATA_ROCM_SHA256' if backend == 'rocm' else 'AETHERHUB_STRATA_CUDA_SHA256'
        raise RuntimeError(
            f'未找到 Strata {release_tag} ({backend}) 二进制包的固定 SHA256，已拒绝未校验下载；'
            f'请设置环境变量 {backend_env} 或 AETHERHUB_STRATA_BIN_SHA256。'
        )
    if not _SHA256_RE.fullmatch(src_sha):
        raise RuntimeError(
            f'未找到 Strata {release_tag} 源码包的固定 SHA256，已拒绝未校验下载；'
            '请设置环境变量 AETHERHUB_STRATA_SRC_SHA256。'
        )

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    bin_urls, src_urls = strata_artifact_urls(release_tag, backend, mirror_base=mirror_base)
    bin_dest = cache_dir / f'strata-{backend}-{release_tag}.tar.gz'
    src_dest = cache_dir / f'strata-src-{release_tag}.tar.gz'

    def _download_one(urls: list[str], dest: Path, label: str, expected_sha: str) -> Path:
        if dest.is_file() and dest.stat().st_size > 0:
            if _file_sha256(dest).lower() == expected_sha:
                return dest
            dest.unlink(missing_ok=True)
        part = dest.with_suffix('.tar.gz.part')
        last_err: Exception | None = None
        sess = requests.Session()
        try:
            for url in urls:
                try:
                    proxies = None
                    if not requests.utils.should_bypass_proxies(url, no_proxy=None):
                        p = requests.utils.select_proxy(url, urllib.request.getproxies_environment())
                        if not p:
                            reg = getattr(urllib.request, 'getproxies_registry', urllib.request.getproxies)
                            p = requests.utils.select_proxy(url, reg())
                        if p:
                            proxies = {'http': p, 'https': p}
                    is_fallback = any(url.startswith(pref) for pref in STRATA_FALLBACK_MIRROR_PREFIXES)
                    if emit:
                        host = url.split('/')[2] if '://' in url else url
                        tag = '回退镜像' if is_fallback else '官方源'
                        emit(f'本机中转拉取 {label}（{tag}：{host}）…')
                    hasher = hashlib.sha256()
                    with sess.get(url, stream=True, timeout=(10, 90), allow_redirects=True, proxies=proxies) as r:
                        r.raise_for_status()
                        with part.open('wb') as out:
                            for chunk in r.iter_content(1024 * 1024):
                                if chunk:
                                    out.write(chunk)
                                    hasher.update(chunk)
                    actual_sha = hasher.hexdigest().lower()
                    if actual_sha != expected_sha:
                        part.unlink(missing_ok=True)
                        raise RuntimeError(f'{label} SHA256 mismatch: expected {expected_sha}, got {actual_sha}')
                    part.replace(dest)
                    return dest
                except Exception as exc:
                    last_err = exc
                    part.unlink(missing_ok=True)
        finally:
            sess.close()
        raise RuntimeError(f'本机中转拉取 {label} 失败（已尝试 {len(urls)} 个源）：{last_err}')

    return (
        _download_one(bin_urls, bin_dest, f'strata-{backend}.tar.gz', bin_sha),
        _download_one(src_urls, src_dest, 'strata-src.tar.gz', src_sha),
    )

# Known Frontier MoE defaults when a curated or custom .strata repository is deployed.
STRATA_ARCH_RULES = (
    ('qwen4', 'qwen4exp_q4_lite'),
    ('qwen3.8-flash', 'qwen38_flash'),
    ('qwen38-flash', 'qwen38_flash'),
    ('deepseek-v4.1', 'deepseek_v41_flash'),
    ('hy4-flash', 'hy4_flash'),
)


def detect_strata_arch(repository: str = '', filename: str = '', explicit_arch: str = '') -> str:
    if explicit_arch and re.fullmatch(r'[A-Za-z0-9_.-]{2,64}', explicit_arch.strip()):
        return explicit_arch.strip()
    hay = f'{repository} {filename}'.lower()
    for token, arch in STRATA_ARCH_RULES:
        if token in hay:
            return arch
    return 'auto'


def resolve_strata_release(config=None) -> str:
    env_rel = (os.environ.get('AETHERHUB_STRATA_RELEASE') or '').strip()
    if env_rel and re.fullmatch(r'v?[A-Za-z0-9._-]{2,40}', env_rel):
        return env_rel
    cfg = config if isinstance(config, dict) else {}
    rv = cfg.get('runtime_versions') if isinstance(cfg.get('runtime_versions'), dict) else {}
    raw = str(rv.get('strata_release') or '').strip()
    if raw and re.fullmatch(r'v?[A-Za-z0-9._-]{2,40}', raw):
        return raw
    return DEFAULT_STRATA_RELEASE


_REMOTE_STRATA_WORKER = r'''"""Self-contained multi-platform Strata inference worker (CUDA / ROCm HIP; OpenAI /v1 server)."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time

import requests
from model_artifacts import ensure_artifact_bundle, warmup_openai_endpoint

ROOT = Path(__file__).resolve().parent
STRATA_RELEASE = '__STRATA_RELEASE__'
BACKEND = '__BACKEND__'
ARCH = '__ARCH__'
STRATA_SHA256_TABLE = json.loads('__STRATA_SHA256_JSON__')
_SHA256_RE = re.compile(r'^[0-9a-fA-F]{64}$')


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_expected_sha256(release_tag, key_name, env_keys):
    for env_key in env_keys:
        val = (os.environ.get(env_key) or '').strip()
        if val:
            if not _SHA256_RE.fullmatch(val):
                raise RuntimeError(f'Invalid {env_key}: expected 64-char hex SHA256')
            return val.lower()
    pinned = STRATA_SHA256_TABLE.get(f'{release_tag}:{key_name}')
    if pinned and _SHA256_RE.fullmatch(pinned):
        return pinned.lower()
    raise RuntimeError(
        f'Missing pinned SHA256 for Strata {release_tag} ({key_name}); '
        f'refusing unverified download (set {" or ".join(env_keys)})'
    )


def _load_hub_tokens():
    token_file = ROOT / '.hub-tokens.json'
    if not token_file.is_file():
        return {}
    try:
        data = json.loads(token_file.read_text(encoding='utf8'))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _attach_hub_tokens(artifact, tokens):
    if not isinstance(artifact, dict) or not tokens:
        return artifact
    out = dict(artifact)
    if tokens.get('hf_token'):
        out['_hf_token'] = tokens['hf_token']
    if tokens.get('modelscope_token'):
        out['_modelscope_token'] = tokens['modelscope_token']
    return out


def _probe_urls(client, urls):
    """Quickly test which candidate URLs are reachable before committing to a long download."""
    reachable = []
    errors = []
    for url in urls:
        host = url.split('/')[2] if '://' in url else url
        try:
            with client.get(
                url,
                headers={'Range': 'bytes=0-65535'},
                stream=True,
                timeout=(6, 10),
                allow_redirects=True,
            ) as r:
                if r.status_code in {200, 206}:
                    # Read one tiny chunk to confirm data actually flows
                    for chunk in r.iter_content(4096):
                        if chunk:
                            break
                    reachable.append(url)
                    break
                errors.append(f'{host}:HTTP {r.status_code}')
        except Exception as exc:
            errors.append(f'{host}:{exc.__class__.__name__}')
    return reachable, errors


def _download_urls(client, urls, dest, save, stage='downloading_strata_runtime', expected_sha256=''):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = str(expected_sha256 or '').strip().lower()
    if not _SHA256_RE.fullmatch(expected):
        raise RuntimeError(f'Refusing to download {dest.name} without a valid 64-hex expected SHA256')
    if dest.is_file() and dest.stat().st_size > 0:
        if _file_sha256(dest).lower() == expected:
            return dest
        dest.unlink(missing_ok=True)
    part = dest.with_suffix(dest.suffix + '.part')

    save(stage, detail=f'探测 {len(urls)} 个下载源连通性…')
    reachable, probe_errors = _probe_urls(client, urls)
    if not reachable:
        summary = '; '.join(probe_errors[:5])
        raise RuntimeError(
            f'实例侧无法连通 {dest.name} 的任何下载源（{summary}）。'
            '请检查实例外网/GitHub 连通性，或在配置中设置 strata_mirror_base / 通过本机中转上传。'
        )
    ordered = reachable + [u for u in urls if u not in reachable]
    last_err = None
    for url in ordered:
        host = url.split('/')[2] if '://' in url else url
        try:
            offset = part.stat().st_size if part.is_file() else 0
            headers = {'Range': f'bytes={offset}-'} if offset > 0 else {}
            save(stage, source=host, detail=f'源：{host}')
            with client.get(url, headers=headers, stream=True, timeout=(12, 90), allow_redirects=True) as r:
                r.raise_for_status()
                resuming = offset > 0 and r.status_code == 206
                mode = 'ab' if resuming else 'wb'
                received = offset if resuming else 0
                clen = r.headers.get('Content-Length', '')
                total = (received + int(clen)) if clen.isdecimal() and not r.headers.get('Content-Encoding') else None
                last_save = time.monotonic()
                with part.open(mode) as out:
                    for chunk in r.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        out.write(chunk)
                        received += len(chunk)
                        now = time.monotonic()
                        if now - last_save >= 5.0:
                            save(stage, written_bytes=received, total_bytes=total, source=host, detail=f'源：{host}')
                            last_save = now
            actual = _file_sha256(part).lower()
            if actual != expected:
                part.unlink(missing_ok=True)
                raise RuntimeError(f'{dest.name} SHA256 mismatch from {host}: expected {expected}, got {actual}')
            part.replace(dest)
            return dest
        except Exception as exc:
            last_err = exc
            part.unlink(missing_ok=True)
    raise RuntimeError(f'Failed to download {dest.name}: {last_err}')


def _detect_backend():
    if BACKEND in {'cuda', 'rocm'}:
        return BACKEND
    if Path('/opt/rocm/bin/rocminfo').is_file():
        return 'rocm'
    return 'cuda'


def ensure_strata_runtime(client, save, release_tag, backend, mirror_base=''):
    cache_root = ROOT.parent / 'ai-workbench-cache' / f'strata-{backend}-{release_tag}'
    runtime = ROOT / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    binary = runtime / 'strata-q4-lite'
    serve_py = runtime / 'terminal/serve/server.py'
    if binary.is_file() and serve_py.is_file():
        return binary, serve_py
    if (cache_root / 'strata-q4-lite').is_file() and (cache_root / 'terminal/serve/server.py').is_file():
        shutil.copytree(cache_root, runtime, dirs_exist_ok=True)
        binary.chmod(0o755)
        return binary, serve_py

    asset = '__ROCM_ASSET__' if backend == 'rocm' else '__CUDA_ASSET__'
    gh_bin = f'https://github.com/Niko1221/Strata/releases/download/{release_tag}/{asset}'
    gh_src = f'https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/{release_tag}'
    custom = (mirror_base or os.environ.get('AETHERHUB_STRATA_MIRROR_BASE') or '').strip().rstrip('/')
    # Fallback mirrors tried only after official GitHub; every archive is SHA256-verified before extract.
    fallback_prefixes = ('https://gh-proxy.org/', 'https://cdn.gh-proxy.org/', 'https://gh-proxy.com/', 'https://ghfast.top/')
    bin_urls = ([f'{custom}/{asset}'] if custom else []) + [gh_bin] + [p + gh_bin for p in fallback_prefixes]
    src_urls = ([f'{custom}/strata-src-{release_tag}.tar.gz'] if custom else []) + [gh_src] + [p + gh_src for p in fallback_prefixes]

    backend_env = 'AETHERHUB_STRATA_ROCM_SHA256' if backend == 'rocm' else 'AETHERHUB_STRATA_CUDA_SHA256'
    expected_bin_sha = _resolve_expected_sha256(release_tag, asset, (backend_env, 'AETHERHUB_STRATA_BIN_SHA256'))
    expected_src_sha = _resolve_expected_sha256(release_tag, 'src', ('AETHERHUB_STRATA_SRC_SHA256',))

    bin_tar = _download_urls(client, bin_urls, ROOT / f'strata-{backend}.tar.gz', save, expected_sha256=expected_bin_sha)
    stage = ROOT / '_strata_stage'
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bin_tar) as tar:
        tar.extractall(stage, filter='data')
    for item in stage.rglob('*'):
        if item.is_file() and (item.name in {'strata-q4-lite', 'strata'} or '.so' in item.name):
            dst = runtime / item.name
            shutil.copy2(item, dst)
            if item.name in {'strata-q4-lite', 'strata'}:
                dst.chmod(0o755)
                if item.name == 'strata' and not binary.exists():
                    shutil.copy2(dst, binary)
                    binary.chmod(0o755)
    shutil.rmtree(stage, ignore_errors=True)
    bin_tar.unlink(missing_ok=True)

    src_tar = _download_urls(client, src_urls, ROOT / 'strata-src.tar.gz', save, expected_sha256=expected_src_sha)
    term_root = (runtime / 'terminal').resolve()
    term_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(src_tar) as tar:
        for m in tar.getmembers():
            if '/terminal/' not in m.name:
                continue
            if m.issym() or m.islnk() or m.isdev():
                continue
            rel = m.name.split('/terminal/', 1)[1]
            if not rel or '..' in rel.split('/'):
                continue
            target = (term_root / rel).resolve()
            if not target.is_relative_to(term_root):
                continue
            if m.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(m) as src_f, target.open('wb') as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
    src_tar.unlink(missing_ok=True)

    if not binary.is_file() or not serve_py.is_file():
        raise RuntimeError(f'Strata {backend} runtime or terminal/serve/server.py missing after extract')
    try:
        cache_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(runtime, cache_root, dirs_exist_ok=True)
    except OSError:
        pass
    return binary, serve_py


def _ensure_companions(client, cfg, weight_dir, hub_tokens, save):
    """Download declared companion files (PLE, MTP, tokenizer) from the model repository."""
    companions = cfg.get('companions') or (cfg.get('artifact') or {}).get('companions') or []
    resolved = {}
    repo = cfg['artifact']['repository']
    rev = cfg['artifact']['revision']
    plat = cfg['artifact'].get('source_platform')
    for item in companions:
        if not isinstance(item, dict) or not item.get('filename'):
            continue
        art = {
            'repository': item.get('repository') or repo,
            'revision': item.get('revision') or rev,
            'filename': item['filename'],
            'bytes': int(item['bytes']),
            'sha256': item['sha256'],
        }
        if plat:
            art['source_platform'] = plat
        resolved[item['filename']] = ensure_artifact_bundle(
            client, _attach_hub_tokens(art, hub_tokens), weight_dir, save,
        )
    return resolved


def main():
    cfg = json.loads((ROOT / 'deployment.json').read_text(encoding='utf8'))
    lock = (ROOT / 'worker.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return

    client = requests.Session()
    client.trust_env = False
    ext_client = requests.Session()
    process = None

    def save(stage, **kwargs):
        p = ROOT / 'status.tmp'
        p.write_text(json.dumps(dict(stage=stage, model=cfg['alias'], engine='strata', **kwargs), ensure_ascii=False), encoding='utf8')
        p.replace(ROOT / 'status.json')
        print(stage, flush=True)

    try:
        save('checking')
        backend = _detect_backend()
        release_tag = str(cfg.get('strata_release') or STRATA_RELEASE)
        port = int(cfg['remote_port'])
        with socket.socket() as probe:
            occupied = probe.connect_ex(('127.0.0.1', port)) == 0
        if occupied:
            key = (ROOT / 'api-key').read_text(encoding='utf8').strip() if (ROOT / 'api-key').is_file() else ''
            r = client.get(f'http://127.0.0.1:{port}/v1/models', headers={'Authorization': 'Bearer ' + key} if key else {}, timeout=10)
            if r.ok and cfg['alias'] in [x.get('id') for x in r.json().get('data', [])]:
                save('ready', backend=backend)
                return
            raise RuntimeError('Selected port belongs to another process; it was preserved')

        weight_dir = Path(cfg.get('weight_dir') or (ROOT / 'weights'))
        weight_dir.mkdir(parents=True, exist_ok=True)
        hub_tokens = _load_hub_tokens()
        binary, serve_py = ensure_strata_runtime(ext_client, save, release_tag, backend)
        save('downloading_model')
        model_path = ensure_artifact_bundle(ext_client, _attach_hub_tokens(cfg['artifact'], hub_tokens), weight_dir, save)
        companions = _ensure_companions(ext_client, cfg, weight_dir, hub_tokens, save)

        ple_path = next((p for name, p in companions.items() if 'ple' in name.lower()), None)
        mtp_path = next((p for name, p in companions.items() if 'mtp' in name.lower()), None)
        tok_file = next((p for name, p in companions.items() if name.endswith('tokenizer.json')), None)
        tok_dir = tok_file.parent if tok_file else weight_dir

        keyfile = ROOT / 'api-key'
        if not keyfile.exists():
            keyfile.write_text('sk-' + secrets.token_urlsafe(32), encoding='utf8')
        keyfile.chmod(0o600)
        api_key = keyfile.read_text(encoding='utf8').strip()

        engine_args = ['--model', str(model_path), '--max-ctx', str(cfg['context']), '--kv', 'int8', '--chunk', '1024']
        if ple_path:
            engine_args.extend(['--ple-gguf', str(ple_path), '--ple-io', 'ram'])
        if mtp_path:
            engine_args.extend(['--mtp', str(mtp_path), '--spec', '2'])

        run_cfg = {
            'arch': str(cfg.get('strata_arch') or ARCH),
            'backend': backend,
            'model_name': cfg['alias'],
            'exe': str(binary),
            'tokenizer': str(tok_dir),
            'host': '127.0.0.1',
            'port': port,
            'api_key': api_key,
            'args': engine_args,
            'env': {'HIP_VISIBLE_DEVICES': '0'} if backend == 'rocm' else {},
        }
        cfg_path = ROOT / 'strata-runtime.json'
        cfg_path.write_text(json.dumps(run_cfg, indent=2), encoding='utf8')

        env = os.environ.copy()
        ld_parts = [str(binary.parent)]
        if backend == 'rocm':
            ld_parts.extend(['/opt/rocm/lib', '/opt/rocm/lib64'])
            env['HIP_VISIBLE_DEVICES'] = '0'
        else:
            ld_parts.extend(['/usr/local/cuda/lib64', '/usr/local/cuda/targets/x86_64-linux/lib'])
        if env.get('LD_LIBRARY_PATH'):
            ld_parts.append(env['LD_LIBRARY_PATH'])
        env['LD_LIBRARY_PATH'] = ':'.join(ld_parts)
        env.setdefault('MALLOC_ARENA_MAX', '2')

        save('loading_model', backend=backend, context_length=cfg['context'])
        log_path = ROOT / 'server.log'
        with log_path.open('ab') as log:
            process = subprocess.Popen(
                [sys.executable, str(serve_py), '--engine', 'strata', '--config', str(cfg_path), '--port', str(port)],
                cwd=str(serve_py.parents[1]),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
        try:
            Path(f'/proc/{process.pid}/oom_score_adj').write_text('500', encoding='utf8')
        except OSError:
            pass
        (ROOT / 'server.pid').write_text(str(process.pid), encoding='utf8')
        (ROOT / 'server.meta.json').write_text(
            json.dumps(
                {
                    'pid': process.pid,
                    'engine': 'strata',
                    'entrypoint': 'runtime/terminal/serve/server.py',
                    'port': port,
                    'model': cfg['alias'],
                    'config': str(cfg_path),
                },
                ensure_ascii=False,
            ),
            encoding='utf8',
        )

        base = f'http://127.0.0.1:{port}'
        for _ in range(240):
            if process.poll() is not None:
                tail = log_path.read_text(errors='replace')[-800:] if log_path.exists() else ''
                raise RuntimeError('Strata server exited early: ' + tail.strip()[-180:])
            try:
                r = client.get(base + '/v1/models', headers={'Authorization': 'Bearer ' + api_key}, timeout=3)
                if r.ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(2)
        else:
            raise RuntimeError('Strata server startup timeout')

        warmup = warmup_openai_endpoint(client, base, api_key, cfg['alias'], timeout=45)
        save('ready', backend=backend, actual_context=cfg['context'], warmup=warmup)
    except Exception as exc:
        if process is not None and process.poll() is None:
            process.terminate()
        save('failed', error=str(exc)[:250])
        raise SystemExit(1)
    finally:
        client.close()
        ext_client.close()


if __name__ == '__main__':
    main()
'''


def build_strata_worker_source(*, release: str = DEFAULT_STRATA_RELEASE, backend: str = 'auto', arch: str = 'auto') -> str:
    """Render a self-contained multi-platform Strata worker script."""
    sha_map = {f'{rel}:{key}': digest for (rel, key), digest in STRATA_RELEASE_SHA256.items()}
    src = _REMOTE_STRATA_WORKER
    src = src.replace('__STRATA_RELEASE__', release)
    src = src.replace('__BACKEND__', backend)
    src = src.replace('__ARCH__', arch)
    src = src.replace('__CUDA_ASSET__', DEFAULT_STRATA_CUDA_ASSET)
    src = src.replace('__ROCM_ASSET__', DEFAULT_STRATA_ROCM_ASSET)
    src = src.replace('__STRATA_SHA256_JSON__', json.dumps(sha_map, sort_keys=True))
    return src
