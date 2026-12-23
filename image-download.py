"""Pinned, resumable image-model downloads, run inside the owner's GPU Notebook."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import urlencode

import requests

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'run'
CHUNK = 8 * 1024 * 1024
LOCK = threading.RLock()


def save(path, value):
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value))
    temp.replace(path)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    STATE.mkdir(exist_ok=True)
    with (STATE / 'workbench-image-download.lock').open('a') as lockfile:
        if os.name == 'nt':
            import msvcrt
            lockfile.write('0');lockfile.flush();lockfile.seek(0)
            msvcrt.locking(lockfile.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return download()


def download():
    manifest = json.loads((ROOT / 'workbench-image-manifest.json').read_text())
    total = sum(e['size'] for e in manifest['files'])
    finished = 0
    started = time.monotonic()
    for number, entry in enumerate(manifest['files']):
        relative = Path(entry['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        dest = ROOT / 'models' / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_suffix(dest.suffix + '.workbench.part')
        ranges = STATE / ('workbench-image-' + str(number) + '.ranges.json')
        done = set()
        if partial.exists() and ranges.exists():
            old = json.loads(ranges.read_text())
            assert old['sha256'] == entry['sha256'] and old['chunk'] == CHUNK
            assert partial.stat().st_size == entry['size']
            done = set(old['done'])
        def progress(phase):
            amount = sum(min(CHUNK, entry['size'] - i * CHUNK) for i in done)
            value = {'phase': phase, 'file': str(relative), 'percent': round((finished + amount) / total * 100, 2),
                     'downloaded_bytes': finished + amount, 'total_bytes': total,
                     'elapsed_seconds': round(time.monotonic() - started, 1)}
            save(STATE / 'workbench-image-download.json', value)
        if dest.exists():
            progress('verifying_existing')
            if dest.stat().st_size != entry['size'] or sha(dest) != entry['sha256']:
                raise RuntimeError('Existing model differs; preserved: ' + str(relative))
            finished += entry['size']
            continue
        remaining = entry['size'] - sum(min(CHUNK, entry['size'] - i * CHUNK) for i in done)
        if shutil.disk_usage(ROOT).free < remaining + 2 * 1024**3:
            raise RuntimeError('Insufficient disk space')
        if not partial.exists():
            with partial.open('xb') as f:
                f.truncate(entry['size'])
        url = entry.get('url') or 'https://modelscope.cn/api/v1/models/Comfy-Org/Qwen-Image-2.1/repo?' + urlencode({'Revision': entry['revision'], 'FilePath': entry['path']})
        descriptor = os.open(partial, os.O_WRONLY)
        abort = threading.Event()
        def fetch(index):
            begin = index * CHUNK
            end = min(entry['size'], begin + CHUNK) - 1
            client = requests.Session()
            client.trust_env = False
            try:
                for attempt in range(5):
                    if abort.is_set():
                        return
                    try:
                        with client.get(url, headers={'Range': f'bytes={begin}-{end}'}, stream=True, timeout=(15, 60)) as r:
                            if r.status_code != 206 or r.headers.get('Content-Range') != f"bytes {begin}-{end}/{entry['size']}":
                                raise RuntimeError('Source does not honor byte ranges')
                            position = begin
                            for block in r.iter_content(1024 * 1024):
                                if abort.is_set():
                                    return
                                if position + len(block) > end + 1:
                                    raise RuntimeError('Unexpected range size')
                                view = memoryview(block)
                                while view:
                                    if hasattr(os, 'pwrite'):
                                        written = os.pwrite(descriptor, view, position)
                                    else:
                                        with LOCK:
                                            os.lseek(descriptor, position, os.SEEK_SET)
                                            written = os.write(descriptor, view)
                                    if written <= 0:
                                        raise OSError('No write progress')
                                    view = view[written:]
                                    position += written
                            if position != end + 1:
                                raise RuntimeError('Incomplete range')
                        with LOCK:
                            done.add(index)
                            save(ranges, {'sha256': entry['sha256'], 'chunk': CHUNK, 'done': sorted(done)})
                            progress('downloading')
                        return
                    except Exception:
                        if attempt == 4:
                            raise
                        time.sleep(min(2**attempt, 8))
            finally:
                client.close()
        try:
            progress('downloading')
            indices = [i for i in range((entry['size'] + CHUNK - 1) // CHUNK) if i not in done]
            with ThreadPoolExecutor(max_workers=6) as pool:
                futures = [pool.submit(fetch, i) for i in indices]
                try:
                    for future in as_completed(futures):
                        future.result()
                except Exception:
                    abort.set()
                    raise
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        progress('verifying_sha256')
        if sha(partial) != entry['sha256']:
            raise RuntimeError('SHA256 mismatch; partial model retained')
        partial.replace(dest)
        finished += entry['size']
    save(STATE / 'workbench-image-download.json', {'phase': 'complete', 'percent': 100,
         'downloaded_bytes': total, 'total_bytes': total, 'sha256_verified': True})


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        message = str(error) if isinstance(error, RuntimeError) else type(error).__name__
        save(STATE / 'workbench-image-download.json', {'phase': 'failed', 'error': message[:300]})
        raise
