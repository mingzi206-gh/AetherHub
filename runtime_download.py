"""Resume a pinned Ollama release on ModelScope, selecting routes on the instance."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import requests


RELEASE = 'https://github.com/ollama/ollama/releases/download/v0.40.15/ollama-linux-amd64.tar.zst'
BLOCK = 2 * 1024**2
WORKERS = 6


class TransferError(Exception):
    pass


def read_range(url, start, end, size, seconds):
    if urlsplit(url).hostname == 'cdn.gh-proxy.org':
        url += '?wb_range=' + str(start) + '-' + str(end)
    headers = {'Range': f'bytes={start}-{end}', 'Accept': 'application/octet-stream', 'Accept-Encoding': 'identity'}
    started = time.monotonic()
    with requests.Session() as client:
        client.trust_env = False
        with client.get(url, headers=headers, proxies=requests.utils.get_environ_proxies(url),
                        stream=True, timeout=(6, 10)) as r:
            expected = end - start + 1
            if r.status_code != 206 or r.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                raise TransferError('Server did not supply the requested range')
            data = bytearray()
            for chunk in r.iter_content(32768):
                data.extend(chunk)
                if len(data) > expected or time.monotonic() - started > seconds:
                    raise TransferError('Range exceeded its size or time limit')
            if len(data) != expected:
                raise TransferError('Incomplete range')
            return data, r.url


def ranked_ranges(routes, offset, size):
    def measure(route):
        label, url = route
        start = time.monotonic()
        try:
            data, resolved = read_range(url, offset, min(size, offset + 128*1024) - 1, size, 12)
        except (TransferError, requests.RequestException):
            return None
        # The official API redirects to a signed release asset. Reuse that URL
        # within this transfer to avoid a GitHub API request for every chunk.
        endpoint = resolved if urlsplit(url).hostname == 'api.github.com' else url
        return len(data) / max(.001, time.monotonic() - start), label, endpoint
    with ThreadPoolExecutor(max_workers=len(routes)) as pool:
        measured = [item for item in pool.map(measure, routes) if item]
    return [(label, url) for _, label, url in sorted(measured, reverse=True)]


def download_ranges(partial, size, routes, report):
    offset = partial.stat().st_size if partial.exists() else 0
    report(offset, routes[0][0] + ' · 分段下载')

    def fetch(start):
        end = min(size, start + BLOCK) - 1
        for label, url in routes:
            try:
                return read_range(url, start, end, size, 55)[0], label
            except (TransferError, requests.RequestException):
                continue
        raise TransferError('Range routes unavailable')

    with partial.open('ab') as output, ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while offset < size:
            # Only adjacent, complete blocks become part of the resumable prefix.
            starts = range(offset, min(size, offset + WORKERS*BLOCK), BLOCK)
            for data, label in pool.map(fetch, starts):
                output.write(data)
                output.flush()
                offset += len(data)
                report(offset, label + ' · 分段下载')


def stream_remaining(client, url, label, partial, size, report):
    offset = partial.stat().st_size if partial.exists() else 0
    headers = {'Range': f'bytes={offset}-', 'Accept': 'application/octet-stream', 'Accept-Encoding': 'identity'}
    with client.get(url, headers=headers, proxies=requests.utils.get_environ_proxies(url),
                    stream=True, timeout=(8, 30)) as r:
        if r.status_code == 206 and r.headers.get('Content-Range') == f'bytes {offset}-{size-1}/{size}':
            skip = 0
        elif r.status_code == 200 and r.headers.get('Content-Length') == str(size):
            skip = offset
        else:
            raise TransferError('Unexpected download response')
        partial.touch(exist_ok=True)
        report(offset, label)
        with partial.open('rb') as prefix, partial.open('ab') as output:
            updated = time.monotonic()
            for chunk in r.iter_content(64*1024):
                if skip:
                    take = min(skip, len(chunk))
                    if chunk[:take] != prefix.read(take):
                        raise TransferError('Downloaded data does not match the existing prefix')
                    skip -= take
                    chunk = chunk[take:]
                if offset + len(chunk) > size:
                    raise TransferError('Download exceeded the pinned size')
                output.write(chunk)
                offset += len(chunk)
                if time.monotonic() - updated >= 3:
                    output.flush()
                    report(offset, label)
                    updated = time.monotonic()
        if offset != size or skip:
            raise TransferError('Incomplete download')
        report(offset, label)


def obtain_runtime(archive, official_url, size, digest, save, cache=None):
    archive = Path(archive)
    partial = archive.with_suffix(archive.suffix + '.part')
    def valid(path):
        if not path.is_file() or path.stat().st_size != size:
            return False
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest() == digest
    if cache is not None and valid(cache):
        return cache

    def publish():
        if cache is not None:
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                os.link(archive, cache)
            except OSError:
                # Sharing is optional on workspaces that do not support hard links.
                pass
        return archive

    if archive.exists():
        if valid(archive):
            return publish()
        raise RuntimeError('已有运行环境压缩包校验失败，原文件已保留。')

    offset = partial.stat().st_size if partial.exists() else 0
    started = time.monotonic()
    def report(done, label):
        elapsed = time.monotonic() - started
        speed = int((done-offset) / elapsed) if elapsed >= 1 and done > offset else None
        save('downloading_runtime', written_bytes=done, total_bytes=size, download_source=label,
             bytes_per_second=speed)
    if offset > size:
        raise RuntimeError('已有运行环境下载片段超过预期长度，原文件已保留。')
    if offset < size:
        report(offset, '正在选择下载线路')
        candidates = [('加速镜像', 'https://cdn.gh-proxy.org/' + RELEASE), ('GitHub 官方', official_url)]
        routes = ranked_ranges(candidates, offset, size)
        if routes:
            try:
                download_ranges(partial, size, routes, report)
            except TransferError:
                pass
        if not partial.exists() or partial.stat().st_size < size:
            with requests.Session() as client:
                client.trust_env = False
                for label, url in [('备用镜像', 'https://gh-proxy.org/' + RELEASE), ('GitHub 官方', official_url)]:
                    try:
                        stream_remaining(client, url, label, partial, size, report)
                        break
                    except (TransferError, requests.RequestException):
                        continue
                else:
                    raise RuntimeError('下载线路暂不可用，已保留断点，可再次部署。')
    save('verifying_runtime')
    if not valid(partial):
        rejected = partial.with_name(partial.name + '.bad-' + str(time.time_ns()))
        partial.rename(rejected)
        raise RuntimeError('运行环境 SHA256 不符，已隔离下载文件。')
    partial.replace(archive)
    return publish()
