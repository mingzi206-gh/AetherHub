"""Small standalone artifact downloader & CAS cache helper also shipped to owned GPU workers.

Zero third-party dependencies beyond ``requests`` so it can be uploaded or embedded
verbatim into isolated remote GPU runtimes (Radeon, ModelScope, Colab, Kaggle).
"""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from urllib.parse import quote, unquote, urlsplit
import urllib.request
import uuid

import requests
from requests.exceptions import RequestException

try:
    from gateway import Stopped as _GatewayStopped
except ImportError:
    _GatewayStopped = None

PARALLEL_MIN_BYTES = 32 * 1024 * 1024  # 32 MiB threshold for high-speed / parallel transfer
RANGE_BLOCK_BYTES = 16 * 1024 * 1024   # 16 MiB per range block (cuts TLS/HTTP overhead 4x)
RANGE_MAX_WORKERS = 8
PROBE_BYTES = 128 * 1024
STALL_WINDOW_SEC = 15.0
STALL_MIN_BPS = 150 * 1024             # 150 KiB/s minimum sustained speed before kicking connection
STALE_BAD_PART_AGE_SEC = 24 * 3600
MAX_QUARANTINE_BYTES = 2 * 1024 ** 3   # 2 GiB ceiling for retaining corrupted .part.bad-* files
MIN_QUARANTINE_FREE_BYTES = 4 * 1024 ** 3  # 4 GiB minimum free disk required to keep .bad-* files


def _is_stopped_error(exc):
    """Detect cancellation Stopped exceptions without requiring gateway.py on isolated GPU workers."""
    if _GatewayStopped is not None and isinstance(exc, _GatewayStopped):
        return True
    return any(cls.__name__ == 'Stopped' for cls in type(exc).__mro__)


def _artifact_urls(artifact):
    quoted = quote(artifact['filename'], safe='/')
    repo_rev = artifact['repository'] + '/resolve/' + artifact['revision'] + '/' + quoted
    hf_official = 'https://huggingface.co/' + repo_rev
    hf_mirror = 'https://hf-mirror.com/' + repo_rev
    if artifact.get('source_platform') == 'modelscope':
        ms_direct = 'https://www.modelscope.cn/models/' + repo_rev
        return (ms_direct, hf_mirror, ms_direct, hf_official)
    return (hf_official, hf_mirror, hf_official, hf_mirror)


_HF_AUTH_HOSTS = {'huggingface.co', 'www.huggingface.co'}
_MS_AUTH_HOSTS = {'modelscope.cn', 'www.modelscope.cn', 'modelscope.ai', 'www.modelscope.ai'}


def _is_official_hf_url(url):
    parsed = urlsplit(str(url or ''))
    return parsed.scheme.lower() == 'https' and (parsed.hostname or '').lower() in _HF_AUTH_HOSTS


def _auth_token_for_url(url, artifact=None):
    """Return Bearer token only when URL uses HTTPS on the token's official platform host."""
    parsed = urlsplit(str(url or ''))
    if parsed.scheme.lower() != 'https':
        return ''
    host = (parsed.hostname or '').lower()
    art = artifact if isinstance(artifact, dict) else {}
    if host in _HF_AUTH_HOSTS:
        tok = (
            art.get('_hf_token')
            or (art.get('_auth_token') if art.get('source_platform') != 'modelscope' else '')
            or os.environ.get('HF_TOKEN')
            or os.environ.get('HUGGING_FACE_HUB_TOKEN')
            or ''
        )
        return str(tok).strip()
    if host in _MS_AUTH_HOSTS:
        tok = (
            art.get('_modelscope_token')
            or (art.get('_auth_token') if art.get('source_platform') == 'modelscope' else '')
            or os.environ.get('MODELSCOPE_API_TOKEN')
            or os.environ.get('MODELSCOPE_TOKEN')
            or ''
        )
        return str(tok).strip()
    return ''


def _auth_headers(url, artifact=None):
    tok = _auth_token_for_url(url, artifact)
    return {'Authorization': 'Bearer ' + tok} if tok else {}


def _unique_urls(urls):
    seen = set()
    out = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def _clone_session(parent):
    """Create a thread-local Session inheriting proxy/TLS/loopback-bypass behavior from parent client."""
    s = None
    if isinstance(parent, requests.Session):
        try:
            s = type(parent)()
        except TypeError:
            s = None
    if s is None:
        s = requests.Session()
    s.trust_env = getattr(parent, 'trust_env', True)
    proxies = getattr(parent, 'proxies', None)
    if proxies:
        s.proxies.update(proxies)
    verify = getattr(parent, 'verify', True)
    if verify is not None:
        s.verify = verify
    headers = getattr(parent, 'headers', None)
    if headers:
        for k, v in headers.items():
            if k.lower() != 'authorization':
                s.headers[k] = v
    return s


def _retry_after_delay(response, default_delay=2.0):
    if response is None:
        return default_delay
    raw = response.headers.get('Retry-After') if hasattr(response, 'headers') else None
    if raw and str(raw).strip().isdigit():
        return max(1.0, min(30.0, float(int(str(raw).strip()))))
    return default_delay


def cleanup_stale_partials(directory, max_age_seconds=STALE_BAD_PART_AGE_SEC):
    """Remove quarantined *.part.bad-* files older than max_age_seconds; returns count removed."""
    directory = Path(directory)
    if not directory.is_dir():
        return 0
    cutoff = time.time() - max(0, max_age_seconds)
    removed = 0
    for item in directory.rglob('*.part.bad-*'):
        try:
            if item.is_file() and item.stat().st_mtime < cutoff:
                item.unlink()
                removed += 1
        except OSError:
            pass
    return removed


def _file_verified(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == digest


def _try_link_from_cache(cache_dir, destination, size, digest):
    if not cache_dir:
        return False
    blob = Path(cache_dir) / f'{digest}.gguf'
    if not _file_verified(blob, size, digest):
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(blob, destination)
        return True
    except OSError:
        try:
            os.symlink(blob, destination)
            return True
        except OSError:
            return False


def _publish_to_cache(cache_dir, source, size, digest, *, allow_cross_device_copy=True, report=None):
    if not cache_dir:
        return False
    cache_dir = Path(cache_dir)
    source = Path(source)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        blob = cache_dir / f'{digest}.gguf'
        if _file_verified(blob, size, digest):
            return True
        if blob.exists():
            try:
                blob.unlink()
            except OSError:
                return False
        src_stat = os.stat(source)
        dst_stat = os.stat(cache_dir)
        # Prefer zero-copy hardlink when cache resides on the same filesystem.
        if src_stat.st_dev == dst_stat.st_dev:
            os.link(source, blob)
            return True
        if not allow_cross_device_copy:
            return False
        # Cross-device persistent cache (e.g., Colab overlayfs -> Google Drive FUSE):
        # preflight free space and copy atomically via .tmp -> os.replace.
        need_bytes = int(size or src_stat.st_size)
        reserve = min(2 * 1024**3, max(64 * 1024**2, need_bytes // 10))
        if shutil.disk_usage(cache_dir).free < need_bytes + reserve:
            return False
        if report is not None:
            report('caching_model', path=str(blob), total=need_bytes)
        tmp = cache_dir / f'.{digest}.{uuid.uuid4().hex[:8]}.tmp'
        try:
            with source.open('rb') as src_fh, tmp.open('wb') as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh, 4 * 1024 * 1024)
                dst_fh.flush()
                try:
                    os.fsync(dst_fh.fileno())
                except OSError:
                    pass
            os.replace(tmp, blob)
            return True
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False
    except OSError:
        return False


def _discard_aria2_sparse_partial(partial):
    """Remove an incomplete aria2c sparse partial and its .aria2 control file before sequential fallback."""
    partial = Path(partial)
    ctrl = partial.parent / (partial.name + '.aria2')
    if not ctrl.exists():
        return False
    for path in (partial, ctrl):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    return True


def _should_discard_bad_partial(partial, size):
    """Return True when keeping a corrupted .part.bad-* risks exhausting disk space (ENOSPC)."""
    try:
        partial_size = partial.stat().st_size if partial.exists() else 0
    except OSError:
        partial_size = 0
    effective_size = max(int(size or 0), partial_size)
    if effective_size > MAX_QUARANTINE_BYTES:
        return True
    try:
        free_bytes = shutil.disk_usage(partial.parent).free
    except OSError:
        return False
    return free_bytes < max(MIN_QUARANTINE_FREE_BYTES, effective_size * 2 + 1024 ** 3)


def _probe_and_rank_sources(parent_client, urls, size, offset=0, artifact=None):
    """Concurrently probe candidate mirrors with a 128 KiB Range request and sort by real throughput."""
    probe_end = min(size, offset + PROBE_BYTES) - 1
    expected_len = probe_end - offset + 1
    if expected_len <= 0:
        return []

    def _probe(url):
        started = time.monotonic()
        with _clone_session(parent_client) as sess:
            try:
                headers = {'Range': f'bytes={offset}-{probe_end}', 'Accept-Encoding': 'identity'}
                headers.update(_auth_headers(url, artifact))
                with sess.get(url, headers=headers, stream=True, timeout=(6, 10), allow_redirects=True) as r:
                    if r.status_code != 206:
                        return None
                    cr = r.headers.get('Content-Range', '')
                    if cr != f'bytes {offset}-{probe_end}/{size}':
                        return None
                    got = 0
                    for chunk in r.iter_content(32768):
                        if chunk:
                            got += len(chunk)
                        if got > expected_len or time.monotonic() - started > 10:
                            return None
                    if got != expected_len:
                        return None
                    elapsed = max(0.001, time.monotonic() - started)
                    speed = got / elapsed
                    label = urlsplit(url).hostname or 'mirror'
                    # Keep resolved final URL (signed CDN URL) when still on HTTPS, else original URL
                    final_url = r.url if str(r.url).startswith('https://') else url
                    return (speed, label, url, final_url)
            except RequestException:
                return None

    candidates = _unique_urls(urls)
    if not candidates:
        return []
    with ThreadPoolExecutor(max_workers=min(4, len(candidates))) as pool:
        results = [item for item in pool.map(_probe, candidates) if item]
    results.sort(key=lambda x: x[0], reverse=True)
    return results


_LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}


def _is_loopback_host(host):
    h = (host or '').strip().lower().rstrip('.')
    if not h:
        return False
    if h in _LOOPBACK_HOSTS or h.startswith('127.'):
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _normalize_http_proxy_url(raw):
    text = str(raw or '').strip()
    if not text or '\r' in text or '\n' in text:
        return None
    if '://' not in text:
        text = 'http://' + text
    parsed = urlsplit(text)
    scheme = (parsed.scheme or '').lower()
    if scheme not in ('http', 'https') or not parsed.hostname:
        return None
    return text


def _is_proxy_alive(proxy_url, timeout=0.5):
    parsed = urlsplit(str(proxy_url or ''))
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme.lower() == 'https' else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _resolve_aria2_proxy(url):
    """Detect a live env or OS/Windows system HTTP(S) proxy for aria2c --all-proxy."""
    parsed_url = urlsplit(str(url or ''))
    host = (parsed_url.hostname or '').strip().lower()
    scheme = (parsed_url.scheme or 'https').lower()
    if not host or _is_loopback_host(host):
        return None

    env_keys = (
        ('HTTPS_PROXY', 'https_proxy', 'ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy')
        if scheme == 'https'
        else ('HTTP_PROXY', 'http_proxy', 'ALL_PROXY', 'all_proxy')
    )
    candidates = []
    has_env = False
    for key in env_keys:
        val = (os.environ.get(key) or '').strip()
        if val:
            has_env = True
            norm = _normalize_http_proxy_url(val)
            if norm and norm not in candidates:
                candidates.append(norm)

    if has_env:
        try:
            if urllib.request.proxy_bypass_environment(host):
                return None
        except Exception:
            pass

    if not candidates:
        try:
            if urllib.request.proxy_bypass(host):
                return None
        except Exception:
            pass
        try:
            sys_proxies = urllib.request.getproxies() or {}
        except Exception:
            sys_proxies = {}
        for key in (scheme, 'https', 'http', 'all'):
            val = sys_proxies.get(key)
            if val:
                norm = _normalize_http_proxy_url(val)
                if norm and norm not in candidates:
                    candidates.append(norm)

    for cand in candidates:
        if _is_proxy_alive(cand):
            return cand
    return None


def _download_with_aria2c(urls, partial, size, report, artifact=None):
    """High-speed native 16-connection transfer via aria2c (200-600 MB/s on cloud GPUs)."""
    aria2 = shutil.which('aria2c')
    if not aria2:
        return False
    ctrl = partial.parent / (partial.name + '.aria2')
    # Only use aria2c on fresh downloads or existing aria2c-managed partials.
    if partial.exists() and partial.stat().st_size > 0 and not ctrl.exists():
        return False
    candidates = _unique_urls(urls)
    if not candidates:
        return False
    for url in candidates:
        host = urlsplit(url).hostname or 'aria2c'
        label = f'aria2c:{host}'
        started = time.monotonic()
        initial = partial.stat().st_size if partial.exists() else 0
        cmd = [
            aria2,
            '-c',
            '-x', '16',
            '-s', '16',
            '-k', '16M',
            '--min-split-size=16M',
            '--max-connection-per-server=16',
            '--file-allocation=none',
            '--auto-file-renaming=false',
            '--allow-overwrite=true',
            '--max-tries=5',
            '--retry-wait=2',
            '--connect-timeout=15',
            '--timeout=60',
            '--summary-interval=0',
            '--console-log-level=warn',
        ]
        proxy_url = _resolve_aria2_proxy(url)
        proxy_has_auth = False
        proxy_clean = ''
        proxy_user = ''
        proxy_pass = ''
        if proxy_url:
            pp = urlsplit(proxy_url)
            if pp.username or pp.password:
                proxy_has_auth = True
                port_part = f':{pp.port}' if pp.port else ''
                host_part = f'[{pp.hostname}]' if ':' in (pp.hostname or '') else (pp.hostname or '')
                proxy_clean = f'{pp.scheme.lower()}://{host_part}{port_part}'
                proxy_user = unquote(pp.username or '').replace('\r', '').replace('\n', '')
                proxy_pass = unquote(pp.password or '').replace('\r', '').replace('\n', '')
            else:
                cmd.extend(['--all-proxy', proxy_url])
        tok = _auth_token_for_url(url, artifact)
        input_file_path = None
        proc = None
        try:
            if tok or proxy_has_auth:
                # Pass Authorization and/or proxy credentials via a 0600 temporary --input-file
                # so secrets never appear in process argv.
                clean_dir = str(partial.parent).replace('\r', '').replace('\n', '')
                clean_out = str(partial.name).replace('\r', '').replace('\n', '')
                fd, tmp_name = tempfile.mkstemp(prefix='.aria2-in-', suffix='.txt', dir=str(partial.parent))
                input_file_path = Path(tmp_name)
                try:
                    os.chmod(str(input_file_path), 0o600)
                except OSError:
                    pass
                lines = [
                    url,
                    f'  dir={clean_dir}',
                    f'  out={clean_out}',
                ]
                if tok:
                    clean_tok = str(tok).replace('\r', '').replace('\n', '')
                    lines.append(f'  header=Authorization: Bearer {clean_tok}')
                if proxy_has_auth:
                    lines.append(f'  all-proxy={proxy_clean}')
                    if proxy_user:
                        lines.append(f'  all-proxy-user={proxy_user}')
                    if proxy_pass:
                        lines.append(f'  all-proxy-passwd={proxy_pass}')
                with os.fdopen(fd, 'w', encoding='utf8') as ifh:
                    ifh.write('\n'.join(lines) + '\n')
                cmd.extend(['--input-file', str(input_file_path)])
            else:
                cmd.extend(['-d', str(partial.parent), '-o', partial.name, url])
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                return False
            report('downloading_model', completed=initial, total=size, source=label)
            last_report = 0.0
            while proc.poll() is None:
                time.sleep(2.0)
                now = time.monotonic()
                if now - last_report >= 3.0:
                    cur = initial
                    if partial.exists():
                        try:
                            st = partial.stat()
                            blocks = getattr(st, 'st_blocks', None)
                            allocated = blocks * 512 if isinstance(blocks, int) and blocks > 0 else st.st_size
                            cur = min(st.st_size, allocated) if allocated > 0 else st.st_size
                        except OSError:
                            cur = initial
                    elapsed = max(0.001, now - started)
                    bps = int(max(0, cur - initial) / elapsed) if cur > initial else None
                    report('downloading_model', completed=min(cur, size), total=size,
                           bytes_per_second=bps, source=label)
                    last_report = now
            rc = proc.wait(timeout=10)
        except BaseException as exc:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            if isinstance(exc, (KeyboardInterrupt, SystemExit)) or _is_stopped_error(exc):
                raise
            continue
        finally:
            if input_file_path is not None:
                try:
                    input_file_path.unlink(missing_ok=True)
                except OSError:
                    pass
        if rc == 0 and not ctrl.exists() and partial.exists() and partial.stat().st_size == size:
            elapsed = max(0.001, time.monotonic() - started)
            bps = int(max(0, size - initial) / elapsed)
            report('downloading_model', completed=size, total=size, bytes_per_second=bps, source=label)
            return True
    # Clean sparse aria2c partial + control file so sequential Range fallback never appends onto holes.
    _discard_aria2_sparse_partial(partial)
    return False


def _download_with_hf_hub(artifact, partial, size, report):
    """Fast native Rust/Xet/hf_transfer download via huggingface_hub when available."""
    if artifact.get('source_platform') == 'modelscope':
        return False
    if partial.exists() and partial.stat().st_size > 0:
        return False
    try:
        os.environ.setdefault('HF_XET_HIGH_PERFORMANCE', '1')
        from huggingface_hub import hf_hub_download
    except Exception:
        return False
    stage_dir = partial.parent / ('.hf-stage-' + uuid.uuid4().hex[:8])
    stage_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    try:
        report('downloading_model', completed=0, total=size, source='hf_hub')
        hf_endpoint = (os.environ.get('HF_ENDPOINT') or 'https://huggingface.co/').strip()
        if _is_official_hf_url(hf_endpoint):
            hf_tok = _auth_token_for_url(hf_endpoint, artifact) or None
        else:
            # Explicitly disable implicit HF token lookup when HF_ENDPOINT points to a third-party mirror.
            hf_tok = False
        downloaded = Path(hf_hub_download(
            repo_id=artifact['repository'],
            revision=artifact['revision'],
            filename=artifact['filename'],
            local_dir=str(stage_dir),
            force_download=False,
            token=hf_tok,
        ))
        if downloaded.is_file() and downloaded.stat().st_size == size:
            elapsed = max(0.001, time.monotonic() - started)
            shutil.move(str(downloaded), str(partial))
            report('downloading_model', completed=size, total=size,
                   bytes_per_second=int(size / elapsed), source='hf_hub')
            return True
    except Exception as exc:
        if _is_stopped_error(exc):
            raise
        return False
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
    return False


def _download_windowed_range(parent_client, ranked_sources, partial, size, report,
                             block_size=RANGE_BLOCK_BYTES, max_workers=RANGE_MAX_WORKERS, artifact=None):
    """Download remaining bytes using a pipelined sliding window with Keep-Alive connection reuse."""
    offset = partial.stat().st_size if partial.exists() else 0
    if offset >= size:
        return True

    started = time.monotonic()
    initial_offset = offset
    workers = max(1, min(max_workers, max(1, (size - offset + block_size - 1) // block_size)))
    rate_lock = threading.Lock()
    rate_limit_hits = {'count': 0}

    # Maintain mutable route list: [label, orig_url, resolved_url]
    routes = [[label, orig, resolved] for _, label, orig, resolved in ranked_sources]
    tls = threading.local()
    sessions = []
    sessions_lock = threading.Lock()

    def _get_session():
        s = getattr(tls, 'session', None)
        if s is None:
            s = _clone_session(parent_client)
            tls.session = s
            with sessions_lock:
                sessions.append(s)
        return s

    def _fetch_block(start, end):
        expected = end - start + 1
        last_err = None
        sess = _get_session()
        for attempt in range(4):
            route_idx = attempt % len(routes)
            label, orig_url, resolved_url = routes[route_idx]
            target_url = resolved_url if (attempt == 0 and resolved_url) else orig_url
            headers = {'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'}
            headers.update(_auth_headers(target_url, artifact))
            t0 = time.monotonic()
            stall_t = t0
            stall_bytes = 0
            try:
                with sess.get(target_url, headers=headers, stream=True, timeout=(10, 30), allow_redirects=True) as r:
                    if r.status_code == 429:
                        with rate_lock:
                            rate_limit_hits['count'] += 1
                        time.sleep(_retry_after_delay(r, 2.0 * (attempt + 1)))
                        last_err = RuntimeError('HTTP 429 rate limited')
                        continue
                    if r.status_code in (401, 403) and target_url == resolved_url and resolved_url != orig_url:
                        # Signed CDN URL expired; clear cached signed URL immediately.
                        routes[route_idx][2] = orig_url
                        last_err = RuntimeError(f'HTTP {r.status_code} signed URL expired')
                        continue
                    if r.status_code != 206:
                        last_err = RuntimeError(f'HTTP {r.status_code}')
                        continue
                    if r.headers.get('Content-Range', '') != f'bytes {start}-{end}/{size}':
                        last_err = RuntimeError('Unexpected block Content-Range')
                        continue
                    # Refresh signed CDN URL when redirected so subsequent blocks stay fast.
                    if str(r.url).startswith('https://') and r.url != orig_url:
                        routes[route_idx][2] = r.url
                    buf = bytearray()
                    for chunk in r.iter_content(256 * 1024):
                        if not chunk:
                            continue
                        buf.extend(chunk)
                        stall_bytes += len(chunk)
                        now = time.monotonic()
                        if len(buf) > expected:
                            raise RuntimeError('Block exceeded expected length')
                        if now - t0 > 90.0:
                            raise RuntimeError('Block exceeded time limit')
                        if now - stall_t >= STALL_WINDOW_SEC:
                            if stall_bytes / max(0.001, now - stall_t) < STALL_MIN_BPS:
                                raise RuntimeError('Block transfer stalled')
                            stall_t = now
                            stall_bytes = 0
                    if len(buf) != expected:
                        raise RuntimeError('Incomplete block payload')
                    return start, bytes(buf), label
            except (RequestException, RuntimeError) as exc:
                last_err = exc
                if attempt < 3:
                    time.sleep(min(4.0, 0.8 * (attempt + 1)))
        raise RuntimeError(f'Range block {start}-{end} failed across sources: {last_err}')

    last_report = 0.0
    report('downloading_model', completed=offset, total=size, source=routes[0][0])
    next_submit = offset
    ready_buf = {}
    in_flight = {}
    max_queue = workers * 2
    try:
        with partial.open('ab' if offset else 'wb') as output, ThreadPoolExecutor(max_workers=workers) as pool:
            while offset < size:
                with rate_lock:
                    hits = rate_limit_hits['count']
                target_inflight = max(2, workers // 2) if hits >= 4 else workers
                while next_submit < size and len(in_flight) < target_inflight and (len(ready_buf) + len(in_flight)) < max_queue:
                    blk_end = min(size, next_submit + block_size) - 1
                    fut = pool.submit(_fetch_block, next_submit, blk_end)
                    in_flight[fut] = next_submit
                    next_submit = blk_end + 1
                done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    in_flight.pop(fut, None)
                    blk_start, blk_data, label = fut.result()
                    ready_buf[blk_start] = (blk_data, label)
                while offset in ready_buf:
                    blk_data, label = ready_buf.pop(offset)
                    output.write(blk_data)
                    offset += len(blk_data)
                    now = time.monotonic()
                    if now - last_report >= 3.0 or offset >= size:
                        output.flush()
                        elapsed = max(0.001, now - started)
                        bps = int((offset - initial_offset) / elapsed) if offset > initial_offset else None
                        report('downloading_model', completed=offset, total=size,
                               bytes_per_second=bps, source=label)
                        last_report = now
            output.flush()
    finally:
        for s in sessions:
            try:
                s.close()
            except Exception:
                pass
    return offset == size


def ensure_artifact(client, artifact, destination, report=lambda *a, **k: None, *,
                    cache_dir=None, parallel=True, check_disk=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    size, digest = artifact['bytes'], artifact['sha256']

    def verified(path):
        return _file_verified(path, size, digest)

    if verified(destination):
        _publish_to_cache(cache_dir, destination, size, digest, report=report)
        return destination
    if destination.exists():
        raise RuntimeError('Existing model failed SHA256; preserved for inspection')

    if _try_link_from_cache(cache_dir, destination, size, digest):
        report('reused_cached_model', path=str(destination), total=size)
        return destination

    partial = destination.with_suffix(destination.suffix + '.part')
    urls = _artifact_urls(artifact)

    class DownloadError(RuntimeError):
        pass

    def network(call, *args, **kwargs):
        # Only transport operations are eligible for retries. In particular,
        # filesystem and report callback errors must escape immediately.
        try:
            return call(*args, **kwargs)
        except RequestException as error:
            raise DownloadError('Model download transport failed') from error

    def quarantine(reason):
        ctrl = partial.parent / (partial.name + '.aria2')
        try:
            ctrl.unlink(missing_ok=True)
        except OSError:
            pass
        if _should_discard_bad_partial(partial, size):
            partial.unlink(missing_ok=True)
            report('invalid_model_partial', reason=reason, path=str(partial), deleted=True)
            return ('deleted', reason)
        rejected = partial.with_name(partial.name + '.bad-' + uuid.uuid4().hex)
        partial.rename(rejected)
        report('invalid_model_partial', reason=reason, path=str(rejected))
        return rejected

    def complete(precomputed_digest=None):
        ctrl = partial.parent / (partial.name + '.aria2')
        if ctrl.exists():
            return False
        if not partial.exists() or partial.stat().st_size < size:
            return False
        report('verifying_model')
        is_valid = (precomputed_digest == digest) if precomputed_digest is not None else verified(partial)
        if partial.stat().st_size == size and is_valid:
            if destination.exists():
                raise RuntimeError('Model destination appeared during download; preserved for inspection')
            partial.replace(destination)
            _publish_to_cache(cache_dir, destination, size, digest, report=report)
            return True
        reason = 'size' if partial.stat().st_size > size else 'sha256'
        rejected = quarantine(reason)
        return rejected

    if check_disk:
        have = partial.stat().st_size if partial.exists() else 0
        rem = max(0, size - have)
        reserve = min(2 * 1024**3, max(64 * 1024**2, rem // 10))
        if shutil.disk_usage(destination.parent).free < rem + reserve:
            raise RuntimeError(
                f'Insufficient disk space in {destination.parent}: need {round((rem + reserve) / 1024**3, 2)} GiB free'
            )

    # Fast path for large real downloads (>= 32 MiB on a genuine requests.Session):
    # 1) native aria2c (16-conn, 200-600 MB/s) -> 2) huggingface_hub (Xet/hf_transfer) ->
    # 3) Keep-Alive pipelined sliding-window Range fallback.
    if parallel and isinstance(client, requests.Session) and size >= PARALLEL_MIN_BYTES:
        if complete() is True:
            return destination
        if _download_with_aria2c(urls, partial, size, report, artifact=artifact):
            if complete() is True:
                return destination
        _discard_aria2_sparse_partial(partial)
        if _download_with_hf_hub(artifact, partial, size, report):
            if complete() is True:
                return destination
        offset = partial.stat().st_size if partial.exists() else 0
        ranked = _probe_and_rank_sources(client, urls, size, offset=offset, artifact=artifact)
        if ranked:
            try:
                _download_windowed_range(client, ranked, partial, size, report, artifact=artifact)
                result = complete()
                if result is True:
                    return destination
            except RuntimeError as exc:
                if _is_stopped_error(exc):
                    raise
                # Fall through seamlessly to single-stream resilient resume below.
                pass

    # Never let sequential Range resume onto a sparse aria2c partial left behind by a prior run.
    _discard_aria2_sparse_partial(partial)

    stall_check_enabled = isinstance(client, requests.Session) and size >= PARALLEL_MIN_BYTES
    for attempt in range(4):
        # Also check bytes retained by a transport failure before asking for Range.
        if complete() is True:
            return destination
        offset = partial.stat().st_size if partial.exists() else 0
        url = urls[attempt % len(urls)]
        retry_delay = 2.0
        stream_hasher = None
        req_headers = {'Range': f'bytes={offset}-'}
        req_headers.update(_auth_headers(url, artifact))
        try:
            with network(client.get, url, headers=req_headers, stream=True, timeout=(30, 180)) as r:
                if getattr(r, 'status_code', None) == 429:
                    retry_delay = _retry_after_delay(r, 2.0 * (attempt + 1))
                network(r.raise_for_status)
                end = size - 1
                if r.status_code == 206:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
                    if not match:
                        raise DownloadError('Unexpected model download Content-Range')
                    start, end, total = map(int, match.groups())
                    if start != offset or total != size or not start <= end < size:
                        raise DownloadError('Unexpected model download Content-Range')
                elif r.status_code == 200:
                    # The server ignored Range: replace the partial, never append.
                    offset = 0
                else:
                    raise DownloadError('Unexpected model download response')
                if offset == 0:
                    stream_hasher = hashlib.sha256()
                with partial.open('ab' if offset else 'wb') as output:
                    report('downloading_model', completed=offset, total=size)
                    last = 0.0
                    stall_t = time.monotonic()
                    stall_bytes = 0
                    chunks = iter(network(r.iter_content, 1024 * 1024))
                    while True:
                        chunk = network(next, chunks, None)
                        if chunk is None:
                            break
                        if offset + len(chunk) > end + 1:
                            raise DownloadError('Download exceeds the declared model range')
                        output.write(chunk)
                        if stream_hasher is not None:
                            stream_hasher.update(chunk)
                        offset += len(chunk)
                        stall_bytes += len(chunk)
                        now = time.monotonic()
                        if stall_check_enabled and now - stall_t >= STALL_WINDOW_SEC:
                            if stall_bytes / max(0.001, now - stall_t) < STALL_MIN_BPS:
                                raise DownloadError('Model download stalled below minimum throughput')
                            stall_t = now
                            stall_bytes = 0
                        if now - last > 5:
                            report('downloading_model', completed=offset, total=size)
                            last = now
                if offset != end + 1:
                    raise DownloadError('Model download ended before the declared range')
        except DownloadError:
            if attempt == 3:
                raise
            time.sleep(retry_delay)
            continue
        digest_hint = stream_hasher.hexdigest() if (stream_hasher is not None and offset == size) else None
        result = complete(precomputed_digest=digest_hint)
        if result is True:
            return destination
        if attempt == 3:
            if isinstance(result, tuple) and len(result) >= 2 and result[0] == 'deleted':
                raise RuntimeError(
                    f'Pinned model {result[1]} mismatch; corrupted partial deleted to protect disk space'
                )
            if result:
                raise RuntimeError('Pinned model SHA256 mismatch; partial file preserved at ' + str(result))
            raise RuntimeError('Model download incomplete; partial file preserved at ' + str(partial))
        time.sleep(retry_delay)


def ensure_artifact_bundle(client, artifact, weights_root, report=lambda *a, **k: None, *,
                           cache_dir=None, parallel=True, check_disk=True):
    """Ensure a single-file or multi-shard GGUF artifact under weights_root; returns shard-1 Path."""
    weights_root = Path(weights_root)
    weights_root.mkdir(parents=True, exist_ok=True)
    cleanup_stale_partials(weights_root)
    if cache_dir is None:
        cache_dir = weights_root.parent / '.aetherhub-cas'

    shards = artifact.get('shards')
    if not isinstance(shards, list) or len(shards) < 2:
        return ensure_artifact(
            client, artifact, weights_root / artifact['filename'], report,
            cache_dir=cache_dir, parallel=parallel, check_disk=check_disk,
        )

    total_bytes = sum(int(s['bytes']) for s in shards)
    if check_disk:
        have = 0
        for s in shards:
            p = weights_root / s['filename']
            part = p.with_suffix(p.suffix + '.part')
            if p.is_file():
                have += p.stat().st_size
            elif part.is_file():
                have += part.stat().st_size
        rem = max(0, total_bytes - have)
        reserve = min(2 * 1024**3, max(64 * 1024**2, rem // 10))
        if shutil.disk_usage(weights_root).free < rem + reserve:
            raise RuntimeError(
                f'Insufficient disk space in {weights_root}: need {round((rem + reserve) / 1024**3, 2)} GiB free'
            )

    completed_before = 0
    paths = []
    shard_count = len(shards)
    for idx, shard in enumerate(shards, 1):
        shard_artifact = {
            'repository': artifact['repository'],
            'revision': artifact['revision'],
            'filename': shard['filename'],
            'bytes': int(shard['bytes']),
            'sha256': shard['sha256'],
        }
        if artifact.get('source_platform'):
            shard_artifact['source_platform'] = artifact['source_platform']
        for tok_k in ('_hf_token', '_modelscope_token', '_auth_token'):
            if artifact.get(tok_k):
                shard_artifact[tok_k] = artifact[tok_k]

        def shard_report(stage, *args, _done=completed_before, _idx=idx, **kwargs):
            if stage == 'downloading_model':
                cur = kwargs.get('completed')
                if isinstance(cur, int):
                    kwargs = dict(kwargs, completed=_done + cur, total=total_bytes,
                                  shard_index=_idx, shard_count=shard_count)
            report(stage, *args, **kwargs)

        path = ensure_artifact(
            client, shard_artifact, weights_root / shard['filename'], shard_report,
            cache_dir=cache_dir, parallel=parallel, check_disk=False,
        )
        paths.append(path)
        completed_before += int(shard['bytes'])
    return paths[0]


def import_local_gguf_to_ollama(client, base, alias, model_path, sha256_digest, report=lambda *a, **k: None):
    """Upload an already-downloaded verified GGUF file directly to Ollama without re-downloading."""
    model = Path(model_path)
    digest = 'sha256:' + str(sha256_digest)
    report('importing_model')
    with model.open('rb') as stream:
        r = client.post(base + '/api/blobs/' + digest, data=stream, timeout=(30, 1200))
        r.raise_for_status()
    with client.post(base + '/api/create', json={'model': alias, 'files': {'model.gguf': digest}, 'stream': True},
                     stream=True, timeout=(30, 1200)) as response:
        response.raise_for_status()
        final_success = False
        events = 0
        for line_number, line in enumerate(response.iter_lines(), 1):
            if not line.strip():
                continue
            location = f'Ollama /api/create event at line {line_number}'
            try:
                item = json.loads(line)
            except (ValueError, UnicodeError) as error:
                raise RuntimeError(location + ': invalid JSON') from error
            if not isinstance(item, dict):
                raise RuntimeError(location + ': expected an object, got ' + type(item).__name__)
            if 'error' in item:
                raise RuntimeError(location + ': reported error; inspect the worker log')
            events += 1
            final_success = item.get('status') == 'success'
        if not final_success:
            raise RuntimeError(f'Ollama /api/create ended without final success ({events} events)')


def import_ollama(client, base, alias, artifact, root, report=lambda *a, **k: None):
    """Create from the pinned local GGUF; never pull a mutable Hub main tag."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'weights' / artifact['filename']
    cached = target.stat().st_size if target.exists() else 0
    # GGUF import can temporarily retain both the source and Ollama's blob.
    if shutil.disk_usage(root).free < max(0, artifact['bytes'] * 2 - cached) + 1024**3:
        raise RuntimeError('Insufficient disk space for the pinned GGUF and Ollama import')
    model = ensure_artifact(client, artifact, target, report)
    import_local_gguf_to_ollama(client, base, alias, model, artifact['sha256'], report)


_OOM_PATTERN = re.compile(
    r'out of memory|failed to allocate|hipErrorOutOfMemory|CUDA error:.*memory|'
    r'not enough memory|unable to allocate|vk::OutOfDeviceMemoryError|alloc.*failed',
    re.IGNORECASE,
)


def is_oom_log(log_text):
    """Return True only when stderr/server.log clearly indicates a GPU/RAM allocation OOM."""
    return bool(log_text and _OOM_PATTERN.search(log_text))


def _replace_flag_value(args, flags, new_value):
    out = list(args)
    for i, item in enumerate(out):
        if item in flags and i + 1 < len(out):
            out[i + 1] = str(new_value)
            return out
    return out


def build_oom_fallback_plans(base_args, context, *, supports_fit=False):
    """Return bounded 2-tier OOM fallback launch plans: (args, actual_context, note).

    Tier 0: original args
    Tier 1: KV q4_0 + --fit on (when supported)
    Tier 2: halve context (min 4096) + KV q4_0 + --fit on
    """
    ctx = max(4096, int(context or 8192))
    plans = [(list(base_args), ctx, '')]

    tier1 = _replace_flag_value(base_args, ('-ctk', '--cache-type-k'), 'q4_0')
    tier1 = _replace_flag_value(tier1, ('-ctv', '--cache-type-v'), 'q4_0')
    if supports_fit and '--fit' not in tier1:
        tier1.extend(['--fit', 'on', '--fit-target', '1536'])
    if tier1 != base_args:
        plans.append((tier1, ctx, 'OOM 自动降级：已切换 KV q4_0 压缩并启用显存自适应'))

    if ctx > 4096:
        half_ctx = max(4096, (ctx // 2 // 1024) * 1024)
        tier2 = _replace_flag_value(tier1, ('-c', '--ctx-size'), half_ctx)
        if '--fit-ctx' in tier2:
            tier2 = _replace_flag_value(tier2, ('--fit-ctx',), half_ctx)
        plans.append((tier2, half_ctx, f'OOM 自动降级：已将上下文适配为 {half_ctx // 1024}K + KV q4_0'))
    return plans


def warmup_openai_endpoint(client, base_url, api_key, model_id, *, timeout=30, task='chat'):
    """Run a tiny non-blocking warmup to prime weights and report real TTFT/tok/s."""
    started = time.perf_counter()
    headers = {'Authorization': 'Bearer ' + api_key} if api_key else {}
    task_mode = str(task or 'chat').strip().lower()
    if task_mode == 'embedding':
        try:
            r = client.post(
                base_url.rstrip('/') + '/v1/embeddings',
                headers=headers,
                json={'model': model_id, 'input': 'warmup'},
                timeout=timeout,
            )
            elapsed = max(0.001, time.perf_counter() - started)
            return {'ok': bool(r.ok), 'status': r.status_code, 'elapsed_s': round(elapsed, 2)}
        except Exception as exc:
            return {'ok': False, 'skipped': True, 'reason': type(exc).__name__}
    if task_mode == 'rerank':
        try:
            r = client.post(
                base_url.rstrip('/') + '/v1/rerank',
                headers=headers,
                json={'model': model_id, 'query': 'warmup', 'documents': ['warmup document']},
                timeout=timeout,
            )
            elapsed = max(0.001, time.perf_counter() - started)
            return {'ok': bool(r.ok), 'status': r.status_code, 'elapsed_s': round(elapsed, 2)}
        except Exception as exc:
            return {'ok': False, 'skipped': True, 'reason': type(exc).__name__}

    is_glimmer = 'glimmer' in str(model_id or '').lower()
    base_payload = {
        'model': model_id,
        'stream': False,
        'max_tokens': 32 if is_glimmer else 16,
        'temperature': 0,
        'messages': [{'role': 'user', 'content': 'Reply OK.'}],
    }
    first_payload = dict(
        base_payload,
        chat_template_kwargs={'reasoning_effort': 'low'} if is_glimmer else {'enable_thinking': False},
    )
    try:
        r = client.post(
            base_url.rstrip('/') + '/v1/chat/completions',
            headers=headers,
            json=first_payload,
            timeout=timeout,
        )
        if r.status_code in {400, 422, 500}:
            # Retry with minimal OpenAI payload for models whose chat template rejects thinking kwargs.
            r = client.post(
                base_url.rstrip('/') + '/v1/chat/completions',
                headers=headers,
                json=base_payload,
                timeout=timeout,
            )
        elapsed = max(0.001, time.perf_counter() - started)
        if not r.ok:
            return {'ok': False, 'status': r.status_code}
        data = r.json()
        timings = data.get('timings') if isinstance(data.get('timings'), dict) else {}
        usage = data.get('usage') if isinstance(data.get('usage'), dict) else {}
        comp_tokens = int(usage.get('completion_tokens') or timings.get('predicted_n') or 0)
        tps = timings.get('predicted_per_second')
        if not isinstance(tps, (int, float)) and comp_tokens > 0:
            tps = comp_tokens / elapsed
        ttft_ms = timings.get('prompt_ms')
        if not isinstance(ttft_ms, (int, float)):
            ttft_ms = elapsed * 1000.0
        return {
            'ok': True,
            'ttft_ms': round(float(ttft_ms), 1),
            'tok_per_s': round(float(tps), 1) if isinstance(tps, (int, float)) else None,
            'elapsed_s': round(elapsed, 2),
        }
    except Exception as exc:
        return {'ok': False, 'skipped': True, 'reason': type(exc).__name__}
