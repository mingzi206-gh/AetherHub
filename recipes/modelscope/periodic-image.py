"""Generate one real image every minute on this running Notebook."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time

import requests

ROOT = Path(__file__).resolve().parent
RUN = ROOT / 'run'
STATE = RUN / 'periodic-image-status.json'
PAUSE = RUN / 'periodic-image.pause'
STOP = RUN / 'periodic-image.stop'
INTERVAL = 60
BASE = 'http://127.0.0.1:8188'
stopping = False


def now():
    return datetime.now(timezone.utc).isoformat()


def load_state():
    try:
        return json.loads(STATE.read_text())
    except FileNotFoundError:
        return {}


def save(state, **changes):
    state.update(changes, updated_at=now())
    temp = STATE.with_suffix('.tmp')
    temp.write_text(json.dumps(state, ensure_ascii=False, indent=2))
    temp.replace(STATE)


def alive(state):
    try:
        if state.get('boot_id') != Path('/proc/sys/kernel/random/boot_id').read_text().strip():
            return False
        args = Path('/proc') / str(int(state['pid'])) / 'cmdline'
        return str(Path(__file__).resolve()).encode() in args.read_bytes().split(b'\0')
    except (OSError, ValueError, KeyError):
        return False


def requested_stop():
    return stopping or STOP.exists()


def request_stop(signum, frame):
    global stopping
    stopping = True


def run_worker():
    RUN.mkdir(exist_ok=True)
    lock = (RUN / 'periodic-image.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('A periodic image worker is already running.', flush=True)
        return 0
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    started = time.monotonic()
    state = {
        'pid': os.getpid(),
        'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        'started_at': now(), 'interval_seconds': INTERVAL,
        'completed': 0, 'failed': 0, 'skipped_busy': 0,
        'consecutive_errors': 0, 'history': [],
    }
    workflow = json.loads((ROOT / 'workflow-api.json').read_text())
    ui = json.loads((ROOT / 'workflow-ui.json').read_text())
    session = requests.Session()
    session.trust_env = False
    save(state, phase='starting')
    next_due = time.monotonic()
    pending = None
    try:
        while not requested_stop():
            wait = max(0, next_due - time.monotonic())
            if wait:
                time.sleep(min(wait, 1))
                continue
            next_due += INTERVAL
            if next_due <= time.monotonic():
                next_due = time.monotonic() + INTERVAL
            if PAUSE.exists():
                save(state, phase='paused')
                continue
            try:
                if pending:
                    response = session.get(BASE + '/history/' + pending, timeout=20)
                    response.raise_for_status()
                    if pending not in response.json():
                        save(state, phase='waiting_for_previous', skipped_busy=state['skipped_busy'] + 1)
                        continue
                    pending = None
                response = session.get(BASE + '/queue', timeout=20)
                response.raise_for_status()
                queue = response.json()
                if queue.get('queue_running') or queue.get('queue_pending'):
                    save(state, phase='skipped_busy', skipped_busy=state['skipped_busy'] + 1)
                    continue
                prompt = json.loads(json.dumps(workflow))
                seed = secrets.randbelow(2**53)
                prompt['488']['inputs']['noise_seed'] = seed
                prompt['491']['inputs']['filename_prefix'] = 'minute-images/Qwen_Image_21'
                save(state, phase='submitting', last_attempt_at=now(), last_seed=seed)
                response = session.post(BASE + '/prompt', json={
                    'prompt': prompt, 'client_id': 'minute-images-' + str(os.getpid()),
                    'extra_data': {'extra_pnginfo': {'workflow': ui}},
                }, timeout=25)
                response.raise_for_status()
                pending = response.json()['prompt_id']
                save(state, phase='generating', last_prompt_id=pending)
                deadline = time.monotonic() + 900
                history = None
                while time.monotonic() < deadline:
                    response = session.get(BASE + '/history/' + pending, timeout=20)
                    response.raise_for_status()
                    history = response.json().get(pending)
                    if history:
                        break
                    if requested_stop():
                        save(state, phase='stopping_after_current_image')
                    time.sleep(1)
                if not history:
                    raise TimeoutError('Generation has not completed within 900 seconds')
                pending = None
                if history.get('status', {}).get('status_str') != 'success':
                    raise RuntimeError('ComfyUI reported an unsuccessful generation')
                images = history.get('outputs', {}).get('491', {}).get('images', [])
                if not images:
                    raise RuntimeError('SaveImage returned no output')
                timestamps = {name: value['timestamp'] for name, value in history['status']['messages']
                              if name in {'execution_start', 'execution_success'}}
                elapsed = (timestamps['execution_success'] - timestamps['execution_start']) / 1000
                sample = {'at': now(), 'seed': seed, 'prompt_id': state['last_prompt_id'],
                          'images': images, 'server_seconds': elapsed}
                state['history'] = (state['history'] + [sample])[-20:]
                save(state, phase='waiting', completed=state['completed'] + 1,
                     last_success_at=now(), last_images=images,
                     last_server_seconds=elapsed, consecutive_errors=0,
                     next_due_in_seconds=round(max(0, next_due - time.monotonic()), 2))
                print(json.dumps(sample), flush=True)
            except Exception as error:
                # Never blindly retry a POST: an uncertain submission stops the
                # worker, preserving the server queue for explicit inspection.
                uncertain = state.get('phase') == 'submitting'
                save(state, phase='error', failed=state['failed'] + 1,
                     consecutive_errors=state['consecutive_errors'] + 1,
                     last_error=type(error).__name__)
                print(type(error).__name__, flush=True)
                if uncertain or state['consecutive_errors'] >= 3:
                    save(state, phase='stopped_error')
                    return 1
                next_due = max(next_due, time.monotonic() + INTERVAL)
        save(state, phase='stopped', uptime_seconds=round(time.monotonic() - started, 2))
        return 0
    finally:
        session.close()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def control(action):
    RUN.mkdir(exist_ok=True)
    state = load_state()
    running = alive(state)
    if action == 'start':
        if running:
            print(json.dumps({'already_running': True, **state}))
            return 0
        STOP.unlink(missing_ok=True)
        PAUSE.unlink(missing_ok=True)
        (ROOT / 'logs').mkdir(exist_ok=True)
        with (ROOT / 'logs/periodic-image.log').open('a') as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'run'],
                                       cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(30):
            state = load_state()
            if state.get('pid') == process.pid and alive(state):
                print(json.dumps({'running': True, **state}))
                return 0
            if process.poll() is not None:
                raise RuntimeError('Worker failed to start; inspect logs/periodic-image.log')
            time.sleep(.1)
        raise RuntimeError('Worker startup was not confirmed')
    if action == 'pause':
        PAUSE.touch()
    elif action == 'resume':
        if not running or STOP.exists():
            raise RuntimeError('Worker is stopped; use start')
        PAUSE.unlink(missing_ok=True)
    elif action == 'stop':
        STOP.touch()
    print(json.dumps({'running': running, 'paused': PAUSE.exists(),
                      'stop_requested': STOP.exists(), **state}))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['run', 'start', 'status', 'pause', 'resume', 'stop'])
    options = parser.parse_args()
    raise SystemExit(run_worker() if options.action == 'run' else control(options.action))
