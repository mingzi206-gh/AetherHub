"""Persistent job scheduler with per-GPU resource locks and live event notifications."""
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
import time
import uuid

from deployment_progress import StageUpdate
from gateway import Attention, Stopped, atomic_json
import model_catalog
import providers
import service_lifecycle


def now():
    return datetime.now(timezone.utc).isoformat()


def public_error(error):
    if isinstance(error, (Attention, Stopped)):
        text = str(error)
    else:
        raw = ' '.join(str(error or '').split())
        raw = re.sub(r'https?://[^\s"\'<>]+', '[url]', raw)
        detail = f'：{raw[:160]}' if raw and raw != type(error).__name__ else ''
        text = f'步骤未完成（{type(error).__name__}{detail}），请查看运行日志后重试。'
    text = re.sub(r'sk-[A-Za-z0-9_\-]{12,}', '[已隐藏]', text)
    return re.sub(r'(?i)(token|api_key|password|signature|bearer)=([^\s&]+)', r'\1=[已隐藏]', text)


ACTIONS = {
    'release_deploy': ['release_deploy'],
    'release_stop': ['release_stop'],
    'login_language': ['login_language'],
    'login_image': ['login_image'],
    'shutdown_all': ['stop_services', 'release_resources', 'verify_close'],
    'stop_service': ['stop_services', 'verify_close'],
}

TITLES = {
    'release_deploy': '部署并验证服务入口',
    'release_stop': '停止已部署服务',
    'login_language': '更新 Radeon 登录',
    'login_image': '更新魔搭登录',
    'stop_services': '停止模型服务',
    'release_resources': '释放可保数据云 GPU',
    'verify_close': '核对关闭结果',
}


@dataclass
class JobRun:
    value: dict
    config: dict
    resources: set
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


def platform_resources(config, provider):
    resources = {provider}
    if provider in {'modelscope-nvidia', 'modelscope-amd'}:
        instances = config.get('modelscope_instances') or {}
        bound = instances.get(provider)
        if bound:
            resources.update(key for key in ('modelscope-nvidia', 'modelscope-amd') if instances.get(key) == bound)
    return resources


class JobManager:
    def __init__(self, root, config, handlers=None):
        self.root = Path(root)
        self.config = config
        self.config.setdefault('workbench_root', str(self.root))
        self.path = self.root / 'logs/jobs'
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.runs = {}
        self.thread = None
        self.current = None
        self.latest_job = None
        self._listeners = set()
        self.handlers = handlers or {
            'login_language': lambda c, e, x: providers.import_login(c, 'language'),
            'login_image': lambda c, e, x: providers.import_login(c, 'image'),
            'stop_services': service_lifecycle.stop_services,
            'release_resources': service_lifecycle.release_resources,
            'verify_close': service_lifecycle.verify_close,
        }
        for file in self.path.glob('*.json'):
            try:
                previous = json.loads(file.read_text(encoding='utf8'))
                if previous['state'] in {'running', 'cancelling'}:
                    previous.update(state='interrupted', finished_at=now())
                    for stage in previous['stages']:
                        if stage['state'] == 'running':
                            stage.update(state='interrupted', message='上次等待中断，可继续连接云端任务。')
                    atomic_json(file, previous)
                if isinstance(previous, dict) and file.stem == previous.get('id'):
                    self._remember_latest(previous)
            except (ValueError, KeyError, OSError, TypeError):
                continue

    def subscribe(self, callback):
        with self.lock:
            self._listeners.add(callback)

    def unsubscribe(self, callback):
        with self.lock:
            self._listeners.discard(callback)

    def notify(self, kind='state', payload=None):
        with self.lock:
            listeners = list(self._listeners)
        for callback in listeners:
            try:
                callback(kind, payload)
            except Exception:
                pass

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.current)

    def recent(self):
        with self.lock:
            return copy.deepcopy([run.value for run in reversed(self.runs.values())])

    def _active(self):
        return [run for run in self.runs.values() if run.value['state'] in {'running', 'cancelling'}]

    def blocks(self, resources):
        with self.lock:
            return any(
                'global' in resources or 'global' in run.resources or bool(resources & run.resources)
                for run in self._active()
            )

    def _resources(self, action, config, service):
        if action == 'login_language':
            return {'radeon'}
        if action == 'login_image':
            return {'modelscope-nvidia', 'modelscope-amd'}
        if action == 'stop_service' and service and service.get('provider') in model_catalog.CAPACITY:
            return platform_resources(config, service['provider'])
        return {'global'}

    @staticmethod
    def _normalize_record(job):
        if not isinstance(job, dict):
            return None
        record = dict(job)
        if not isinstance(record.get('resources'), list):
            record['resources'] = []
        if not isinstance(record.get('stages'), list):
            record['stages'] = []
        if not isinstance(record.get('logs'), list):
            record['logs'] = []
        return record

    def history(self):
        result = []
        for file in self.path.glob('*.json'):
            try:
                parsed = self._normalize_record(json.loads(file.read_text(encoding='utf8')))
                if parsed is not None:
                    result.append(parsed)
            except (OSError, ValueError):
                continue
        return sorted(result, key=self._job_order, reverse=True)[:40]

    def history_job(self, job_id):
        if not re.fullmatch(r'[0-9a-f]{32}', job_id):
            return None
        try:
            job = self._normalize_record(json.loads((self.path / (job_id + '.json')).read_text(encoding='utf8')))
        except (OSError, ValueError):
            return None
        return job if job and job.get('id') == job_id else None

    @staticmethod
    def _job_order(job):
        try:
            started = datetime.fromisoformat(job.get('started_at') or '')
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            return started, job.get('id') or ''
        except (TypeError, ValueError):
            return datetime.min.replace(tzinfo=timezone.utc), job.get('id') or ''

    def _remember_latest(self, job):
        if not re.fullmatch(r'[0-9a-f]{32}', job.get('id') or '') or not isinstance(job.get('started_at'), str):
            return
        if not self.latest_job or self._job_order(job) >= self._job_order(self.latest_job):
            self.latest_job = {key: job.get(key) for key in ('id', 'action', 'state', 'started_at')}

    def latest(self):
        with self.lock:
            return copy.deepcopy(self.latest_job)

    def save(self, job):
        with self.lock:
            atomic_json(self.path / (job['id'] + '.json'), job)
            self._remember_latest(job)
        self.notify('job', {'id': job['id'], 'state': job['state']})

    def start(self, action, selection=None, target=None):
        if action not in ACTIONS:
            raise ValueError('Unknown action')
        with self.lock:
            run_config = copy.deepcopy(self.config)
            deployment_meta = None
            if action in {'release_deploy', 'release_stop'}:
                if not hasattr(self, 'release') or not isinstance(selection, dict) or not isinstance(target, str):
                    raise Attention('任务参数不完整。')
                devices = selection.get('devices') or []
                resources = (
                    {f'{target}:{gpu}' for gpu in devices}
                    if devices
                    else platform_resources(run_config, target)
                )
                run_config['release_task'] = selection
                dep = selection.get('deployment')
                if isinstance(dep, dict) and dep.get('model') and dep.get('platform'):
                    deployment_meta = {'model': str(dep['model']), 'platform': str(dep['platform'])}
            else:
                service = None
                if action == 'stop_service':
                    if not target:
                        raise Attention('请指定要停止的模型服务。')
                    import managed_services
                    service = managed_services.find(run_config, target)
                    run_config['close_target'] = target
                resources = self._resources(action, run_config, service)

            if self.blocks(resources):
                raise Attention('该算力节点已有任务在运行，请选择其他节点或等待完成。')

            job = {
                'id': uuid.uuid4().hex,
                'action': action,
                'state': 'running',
                'started_at': now(),
                'finished_at': None,
                'resources': sorted(resources),
                'stages': [
                    {'id': s, 'title': TITLES[s], 'state': 'pending', 'message': '', 'result': None}
                    for s in ACTIONS[action]
                ],
                'logs': [],
            }
            if deployment_meta:
                job['deployment'] = deployment_meta
            run = JobRun(job, run_config, resources)
            self.runs[job['id']] = run
            if len(self.runs) > 60:
                for old_id in list(self.runs.keys()):
                    if len(self.runs) <= 60:
                        break
                    if self.runs[old_id].value['state'] not in {'running', 'cancelling'}:
                        self.runs.pop(old_id, None)
            self.current = job
            self.save(job)
            run.thread = threading.Thread(target=self._run, args=(run,), daemon=True)
            self.thread = run.thread
            run.thread.start()
            return copy.deepcopy(job)

    def stop(self, job_id=None):
        with self.lock:
            active = self._active()
            if not active:
                raise Attention('当前没有运行中的任务。')
            if job_id is None:
                if len(active) > 1:
                    raise Attention('存在多个活动任务，请指定任务 ID。')
                run = active[0]
            else:
                run = self.runs.get(job_id)
                if not run or run.value['state'] not in {'running', 'cancelling'}:
                    raise Attention('该任务已结束。')
            run.cancel.set()
            run.value['state'] = 'cancelling'
            run.value['logs'].append(f'[{now()[11:19]}] 已请求取消本机等待，云端进程保持原状。')
            self.save(run.value)

    def _run(self, run):
        job = run.value
        for stage in job['stages']:
            with self.lock:
                stage['state'] = 'running'
                self.save(job)

            last_persist = {'t': 0.0}

            def emit(message, _stage=stage):
                update = message if isinstance(message, StageUpdate) else StageUpdate(str(message))
                ts_now = time.monotonic()
                with self.lock:
                    _stage['message'] = update.message
                    if update.download is not None:
                        _stage['download'] = dict(update.download, updated_at=now())
                    job['logs'].append(f'[{now()[11:19]}] {update.message}')
                    job['logs'] = job['logs'][-300:]
                    should_flush = update.download is not None or (ts_now - last_persist['t']) >= 0.35
                    if should_flush:
                        last_persist['t'] = ts_now
                        self.save(job)

            try:
                result = self.handlers[stage['id']](run.config, emit, run.cancel)
                with self.lock:
                    stage.update(state='success', result=result)
                    self.save(job)
            except Stopped as err:
                with self.lock:
                    stage.update(state='cancelled', message=public_error(err))
                    job.update(state='cancelled', finished_at=now())
                    job['logs'].append(f'[{now()[11:19]}] {public_error(err)}')
                    self.save(job)
                if job['action'] == 'release_deploy' and hasattr(self, 'release'):
                    self.release.end_wait(run.config['release_task'])
                return
            except Exception as err:
                msg = public_error(err)
                with self.lock:
                    stage.update(state='attention' if isinstance(err, Attention) else 'failed', message=msg)
                    job.update(state='attention' if isinstance(err, Attention) else 'failed', finished_at=now())
                    job['logs'].append(f'[{now()[11:19]}] {msg}')
                    self.save(job)
                return
        with self.lock:
            job.update(state='success', finished_at=now())
            self.save(job)
