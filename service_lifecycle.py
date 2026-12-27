"""Scoped lifecycle planner: model service != cloud GPU instance."""
import inspect
import json
import os
from pathlib import Path
import socket
import threading
from urllib.parse import urlsplit

from compute import colab as _colab
from compute import kaggle as _kaggle
from compute import modelscope as _modelscope
from compute import radeon as _radeon
from gateway import Attention, Stopped, atomic_json, session
import managed_services as managed

ROOT = Path(__file__).resolve().parent
_DEPLOYMENTS_LOCKS: dict[Path, threading.RLock] = {}
_DEPLOYMENTS_LOCKS_GUARD = threading.Lock()


def _deployments_lock(path):
    resolved = Path(path).resolve()
    with _DEPLOYMENTS_LOCKS_GUARD:
        lock = _DEPLOYMENTS_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _DEPLOYMENTS_LOCKS[resolved] = lock
        return lock


def _find_active_release(config, dep_path, release_obj=None):
    if release_obj is not None and hasattr(release_obj, 'lock') and hasattr(release_obj, 'stop_service'):
        return release_obj
    cfg_rel = (config or {}).get('_release')
    if cfg_rel is not None and hasattr(cfg_rel, 'lock') and hasattr(cfg_rel, 'stop_service'):
        return cfg_rel
    target = Path(dep_path).resolve()
    frame = inspect.currentframe()
    try:
        cur = frame.f_back if frame is not None else None
        depth = 0
        while cur is not None and depth < 8:
            self_obj = cur.f_locals.get('self')
            cand = getattr(self_obj, 'release', None)
            if cand is not None and hasattr(cand, 'lock') and hasattr(cand, 'stop_service') and hasattr(cand, 'path'):
                try:
                    if Path(cand.path).resolve() == target:
                        return cand
                except OSError:
                    pass
            cur = cur.f_back
            depth += 1
    finally:
        del frame
    return None


def _find_service_row_in_data(dep_data, identity):
    for batch in (dep_data.get('batches') or {}).values():
        for row in (batch.get('rows') or []):
            if row.get('service') == identity:
                return row
    return None


def _build_cloud_close_record(config, sid, svc, row=None):
    machine = svc.get('machine')
    if machine == 'local-gpu' or (svc.get('kind') == 'webapp' and machine == 'colab-a100'):
        return None
    if svc.get('kind') == 'image' or (row and row.get('kind') == 'image'):
        if config.get('image_root'):
            rec = managed.image_record(config)
            rec['state'] = 'registered'
            return rec
        return {
            'id': f'image:{machine or "modelscope-nvidia"}:{sid}',
            'kind': 'image',
            'title': svc.get('title', sid),
            'provider': machine or 'modelscope-nvidia',
            'platform': machine or 'modelscope-nvidia',
            'connection_file': svc.get('connection_file', ''),
            'remote_root': svc.get('remote_root') or '/mnt/workspace/qwen-image-21',
            'state': 'registered',
        }
    if svc.get('kind') == 'webapp' and machine == 'radeon':
        slug = svc.get('slug') or sid
        return {
            'id': f'webapp:radeon:{slug}',
            'kind': 'webapp',
            'title': svc.get('title', sid),
            'provider': 'radeon',
            'platform': 'Radeon Cloud',
            'state': 'registered',
        }
    sel = svc.get('selection')
    if isinstance(sel, dict) or (row is not None and row.get('model') and row.get('context')):
        target_sel = (
            dict(sel)
            if isinstance(sel, dict)
            else dict(provider=row['machine'], model=row['model'], context=row['context'])
        )
        try:
            rec = managed.language_record(config, target_sel)
            if svc.get('connection_file') and not Path(rec.get('connection_file', '')).is_file():
                rec['connection_file'] = svc['connection_file']
            rec['state'] = 'registered'
            return rec
        except Exception:
            pass
    if machine in {'radeon', 'modelscope-nvidia', 'modelscope-amd', 'kaggle', 'colab-t4', 'colab-a100'}:
        svc_conn = str(svc.get('connection_file') or '')
        svc_remote = str(svc.get('remote_root') or '')
        for existing in managed.records(config):
            if existing.get('provider') != machine:
                continue
            if (svc_conn and str(existing.get('connection_file') or '') == svc_conn) or (
                svc_remote and str(existing.get('remote_root') or '') == svc_remote
            ):
                rec = dict(existing)
                rec['state'] = 'registered'
                return rec
        return {
            'id': sid,
            'kind': svc.get('kind', 'language'),
            'title': svc.get('title', sid),
            'provider': machine,
            'platform': machine,
            'connection_file': svc_conn,
            'remote_root': svc_remote,
            'state': 'registered',
        }
    return None


def _stop_deployment_service_fallback(config, dep_path, sid, svc, machines, row, emit, cancel):
    machine_id = svc.get('machine')
    machine = machines.get(machine_id)
    if machine_id == 'local-gpu':
        from compute import local as local_compute
        emit('停止本机模型服务：' + str(svc.get('title') or sid))
        local_compute.stop_local_service(config, sid, svc, emit, cancel)
    elif svc.get('kind') == 'webapp' and machine_id == 'radeon':
        from compute import radeon_apps
        emit('停止 Radeon WebApp：' + str(svc.get('title') or sid))
        radeon_apps.stop_radeon_webapp(config, svc, emit, cancel)
    elif svc.get('kind') == 'webapp' and machine_id == 'colab-a100':
        from compute import colab_apps
        emit('释放 Colab WebApp：' + str(svc.get('title') or sid))
        colab_apps.stop_colab_webapp(config, svc, emit, cancel)
    elif machine:
        import ssh_compute
        emit('停止 SSH 模型服务：' + str(svc.get('title') or sid))
        ssh_compute.remote(
            machine['alias'],
            "from pathlib import Path\nimport subprocess,sys\np=Path.home()/'.local/share/aetherhub'/"
            + repr(sid)
            + "\nsubprocess.run([sys.executable,str(p/'release_worker.py'),'stop'],check=True)\nprint('true')",
        )
        ssh_compute.close_tunnel(dep_path.parent / 'tunnels' / (sid + '.json'))
    else:
        record = _build_cloud_close_record(config, sid, svc, row)
        if record is None:
            raise Attention('缺少该服务的部署记录，无法定位远端停止目标。')
        emit('停止模型服务：' + str(svc.get('title') or record.get('title') or sid))
        stop_model(config, record, emit, cancel)
        stop_bridges(config, record)
        managed.set_state(config, record, 'stopped')
    try:
        from compute import bridge_manager
        mgr = bridge_manager.get_active_bridge_manager()
        if mgr is not None:
            mgr.stop_bridge(service_id=sid, local_port=_resolve_record_local_port(svc))
    except Exception:
        pass
    with _deployments_lock(dep_path):
        if dep_path.is_file():
            latest = json.loads(dep_path.read_text(encoding='utf8'))
            if isinstance(latest, dict):
                target_svc = (latest.get('services') or {}).get(sid)
                if isinstance(target_svc, dict):
                    target_svc['status'] = 'stopped'
                for batch in (latest.get('batches') or {}).values():
                    for item in (batch.get('rows') or []):
                        if item.get('service') == sid:
                            item['state'] = 'stopped'
                            item['message'] = '已执行全部安全停机'
                atomic_json(dep_path, latest)


def port_open(port):
    with socket.socket() as probe:
        probe.settimeout(2)
        return probe.connect_ex(('127.0.0.1', port)) == 0


def stop_local(pidfile, script, required_args=()):
    """Stop an exact recorded program, never every process sharing a name/port."""
    pidfile, script = Path(pidfile), Path(script)
    if not pidfile.exists():
        return {'state': 'already_stopped'}
    import psutil
    try:
        pid = int(pidfile.read_text().strip())
        if pid <= 1:
            raise ValueError('Invalid PID')
        process = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return {'state': 'already_stopped'}
    except (OSError, ValueError):
        raise Attention('进程记录无效，未停止程序。') from None
    command = process.cmdline()
    expected = str(script.resolve()).casefold()
    matches = [str(Path(arg).resolve()).casefold() for arg in command[1:] if not arg.startswith('-')]
    if expected not in matches:
        raise Attention('记录的PID已由其他程序使用，未停止该程序。')
    if any(str(Path(arg).resolve()).casefold() not in matches for arg in required_args):
        raise Attention('该进程的部署参数不符，未停止其他模型连接。')
    process.terminate()
    try:
        process.wait(10)
    except psutil.TimeoutExpired:
        raise Attention('程序未及时退出，未强制结束，请检查当前任务。') from None
    return {'state': 'stopped', 'pid': pid}


def modelscope_target(config, record):
    import providers
    return _modelscope.modelscope_target(config, record, load_image_core_fn=providers.load_image_core)


def modelscope_gateway(config, record, client, row):
    return _modelscope.modelscope_gateway(config, record, client, row, root=ROOT)


remote_stop_code = _modelscope.remote_stop_code


def stop_kaggle(config, record, emit, cancel):
    import language_options
    return _kaggle.stop_kaggle(
        config,
        record,
        emit,
        cancel,
        kaggle_api_fn=language_options.kaggle_api,
        kernel_state_fn=language_options.kernel_state,
        session_fn=session,
        root=ROOT,
    )


def stop_model(config, record, emit, cancel):
    provider = record['provider']
    if record['kind'] not in {'language', 'image'} and (not record.get('remote_root') or not record.get('remote_processes')):
        raise Attention('该类模型尚未登记独立停止描述，未停止其他进程。')
    if provider == 'kaggle':
        return stop_kaggle(config, record, emit, cancel)
    if provider in {'colab-t4', 'colab-a100'}:
        import providers
        return _colab.stop_colab_service(config, record, emit, cancel, command_fn=providers.command, root=ROOT)
    if provider in {'modelscope-nvidia', 'modelscope-amd'}:
        return _modelscope.stop_modelscope_service(
            config,
            record,
            emit,
            cancel,
            modelscope_target_fn=modelscope_target,
            modelscope_gateway_fn=modelscope_gateway,
            remote_stop_code_fn=remote_stop_code,
        )
    if provider == 'radeon':
        import providers
        return _radeon.stop_radeon_service(
            config,
            record,
            emit,
            cancel,
            radeon_notebook_fn=providers.radeon_notebook,
            remote_stop_code_fn=remote_stop_code,
        )
    raise Attention('该服务未登记停止适配器，未操作其他模型。')


def _resolve_record_local_port(record):
    if not isinstance(record, dict):
        return None
    raw_port = record.get('local_port')
    if isinstance(raw_port, int) and not isinstance(raw_port, bool) and 1 <= raw_port <= 65535:
        return raw_port
    for key in ('bridge_base', 'ui_url', 'base_url'):
        raw_url = str(record.get(key) or '').strip()
        if raw_url:
            try:
                parsed = urlsplit(raw_url)
                if parsed.hostname in {'127.0.0.1', 'localhost'} and parsed.port:
                    return int(parsed.port)
            except ValueError:
                pass
    conn_file = record.get('connection_file')
    if isinstance(conn_file, str) and conn_file:
        try:
            path = Path(conn_file)
            if path.is_file():
                data = json.loads(path.read_text(encoding='utf8'))
                if isinstance(data, dict):
                    cp = data.get('local_port')
                    if isinstance(cp, int) and not isinstance(cp, bool) and 1 <= cp <= 65535:
                        return cp
                    bu = str(data.get('base_url') or '').strip()
                    if bu:
                        parsed = urlsplit(bu)
                        if parsed.hostname in {'127.0.0.1', 'localhost'} and parsed.port:
                            return int(parsed.port)
        except (OSError, ValueError):
            pass
    return None


def _safe_stop_local(pidfile, script, required_args=()):
    path = Path(pidfile)
    if path.is_file():
        try:
            if int(path.read_text(encoding='utf8').strip()) == os.getpid():
                return {'state': 'already_stopped'}
        except (OSError, ValueError):
            pass
    return stop_local(pidfile, script, required_args)


def stop_bridges(config, record):
    local_port = _resolve_record_local_port(record)
    mgr = None
    try:
        from compute import bridge_manager
        mgr = bridge_manager.get_active_bridge_manager()
    except Exception:
        mgr = None
    if mgr is not None and (record.get('id') or local_port is not None):
        if mgr.stop_bridge(service_id=record.get('id'), local_port=local_port):
            return {'state': 'stopped', 'mode': 'in_process', 'local_port': local_port}
        if local_port is not None and mgr.is_in_process_port(local_port):
            return {'state': 'already_stopped', 'mode': 'in_process'}

    provider = record['provider']
    if record['kind'] not in {'language', 'image'}:
        process = record.get('local_process')
        return _safe_stop_local(process['pid_file'], process['script'], process.get('required_args', [])) if process else {'state': 'no_local_bridge'}
    if provider == 'radeon':
        lp = record.get('local_process')
        if lp:
            return _safe_stop_local(lp['pid_file'], lp['script'], lp.get('required_args', []))
        raw_root = config.get('language_root')
        if not raw_root:
            return {'state': 'no_local_bridge'}
        root = Path(raw_root)
        return _safe_stop_local(root / 'private/bridge.pid', root / 'bridge.py')
    if provider in {'modelscope-nvidia', 'modelscope-amd'}:
        if record['kind'] == 'image':
            root = Path(config['image_root'])
            return _safe_stop_local(root / 'logs/bridge.pid', root / 'bridge.py')
        root = Path(config.get('workbench_root', ROOT))
        folder = Path(record.get('bridge_folder') or (root / 'private/language-options' / provider))
        return _safe_stop_local(folder / 'bridge.pid', ROOT / 'notebook_model_bridge.py', [record['connection_file']])
    return {'state': 'no_local_bridge'}


def stop_services(config, emit, cancel, *, release_obj=None):
    config['_close_manual'] = []
    config['_close_blocked_instances'] = []
    if config.get('close_target'):
        records = [managed.find(config, config['close_target'])]
        config['_close_records'] = records
        results = []
        for record in records:
            if cancel.is_set():
                raise Stopped('已取消后续关闭；已经停止的服务保持停止。')
            emit('停止模型服务：' + record['title'] + ' · ' + record['platform'])
            try:
                result = stop_model(config, record, emit, cancel)
                stop_bridges(config, record)
                managed.set_state(config, record, 'stopped')
                results.append({'id': record['id'], **result})
            except Stopped:
                raise
            except Exception as error:
                message = str(error) if isinstance(error, Attention) else type(error).__name__
                config['_close_manual'].append(record['title'] + '：' + message)
                config['_close_blocked_instances'].append(record['id'])
                managed.set_state(config, record, 'needs_attention')
                emit('仍需处理：' + record['title'] + '；' + message)
        config['_close_results'] = results
        return {'services': results, 'remaining': list(config['_close_manual'])}

    results = []
    close_records = []
    handled_managed_ids = set()

    # Phase 1: Traverse active ready services in unified deployments.json under Release.lock
    # (or per-path lock fallback), reusing the unified stop_service pipeline (including SSH).
    dep_path = Path(config.get('workbench_root', ROOT)) / 'private/deployments.json'
    active_release = _find_active_release(config, dep_path, release_obj=release_obj)
    ready_entries = []
    machines_snap = {}
    if active_release is not None:
        with active_release.lock:
            if hasattr(active_release, '_merge_from_disk_locked'):
                active_release._merge_from_disk_locked()
            machines_snap = dict(active_release.data.get('machines') or {})
            for sid, svc in list((active_release.data.get('services') or {}).items()):
                if isinstance(svc, dict) and svc.get('status') == 'ready':
                    row = active_release.find_service_row(sid) if hasattr(active_release, 'find_service_row') else _find_service_row_in_data(active_release.data, sid)
                    ready_entries.append((sid, dict(svc), dict(row) if isinstance(row, dict) else None))
    elif dep_path.is_file():
        with _deployments_lock(dep_path):
            try:
                dep_data = json.loads(dep_path.read_text(encoding='utf8'))
            except (OSError, ValueError):
                dep_data = {}
            if isinstance(dep_data, dict):
                machines_snap = dict(dep_data.get('machines') or {})
                for sid, svc in list((dep_data.get('services') or {}).items()):
                    if isinstance(svc, dict) and svc.get('status') == 'ready':
                        row = _find_service_row_in_data(dep_data, sid)
                        ready_entries.append((sid, dict(svc), dict(row) if isinstance(row, dict) else None))

    for sid, svc, row in ready_entries:
        if cancel.is_set():
            raise Stopped('已取消后续关闭；已经停止的服务保持停止。')
        is_ssh = bool(machines_snap.get(svc.get('machine')))
        cloud_rec = None if is_ssh else _build_cloud_close_record(config, sid, svc, row)
        if cloud_rec and cloud_rec.get('id'):
            handled_managed_ids.add(cloud_rec['id'])
        try:
            if active_release is not None:
                emit('停止服务：' + str(svc.get('title') or sid))
                stop_cfg = dict(config)
                stop_cfg['release_task'] = {'service': sid}
                active_release.stop_service(stop_cfg, emit, cancel)
            else:
                _stop_deployment_service_fallback(config, dep_path, sid, svc, machines_snap, row, emit, cancel)
            results.append({'id': sid, 'state': 'stopped'})
            if cloud_rec is not None:
                close_records.append(cloud_rec)
        except Stopped:
            raise
        except Exception as err:
            message = str(err) if isinstance(err, Attention) else type(err).__name__
            title = str(svc.get('title') or sid)
            config['_close_manual'].append(f'{title}：{message}')
            blocked_id = cloud_rec['id'] if (cloud_rec and cloud_rec.get('id')) else sid
            config['_close_blocked_instances'].append(blocked_id)
            if cloud_rec is not None:
                close_records.append(cloud_rec)
            emit('仍需处理：' + title + '；' + message)

    # Phase 2: Sweep any remaining active (non-stopped) records in legacy managed-services.json.
    # Strictly skip historical records with state == 'stopped' so stale entries never poison shutdown_all.
    remaining_managed = [
        record for record in managed.records(config)
        if record.get('state') != 'stopped' and record.get('id') not in handled_managed_ids
    ]
    for record in remaining_managed:
        if cancel.is_set():
            raise Stopped('已取消后续关闭；已经停止的服务保持停止。')
        emit('停止模型服务：' + record['title'] + ' · ' + record['platform'])
        close_records.append(record)
        try:
            result = stop_model(config, record, emit, cancel)
            stop_bridges(config, record)
            managed.set_state(config, record, 'stopped')
            results.append({'id': record['id'], **result})
        except Stopped:
            raise
        except Exception as error:
            message = str(error) if isinstance(error, Attention) else type(error).__name__
            config['_close_manual'].append(record['title'] + '：' + message)
            config['_close_blocked_instances'].append(record['id'])
            managed.set_state(config, record, 'needs_attention')
            emit('仍需处理：' + record['title'] + '；' + message)

    config['_close_records'] = close_records
    config['_close_results'] = results
    return {'services': results, 'remaining': list(config['_close_manual'])}


def release_resources(config, emit, cancel):
    released = []
    seen = set()
    active_records = [r for r in config.get('_close_records', []) if isinstance(r, dict) and r.get('state') != 'stopped']
    blocked_ids = set(config.get('_close_blocked_instances', []))
    for record in active_records:
        provider = record['provider']
        if provider == 'radeon':
            if 'radeon' in seen:
                continue
            seen.add('radeon')
            if any(r.get('provider') == 'radeon' and r.get('id') in blocked_ids for r in active_records):
                config.setdefault('_close_manual', []).append('Radeon Cloud：该GPU上仍有未停止的服务，未释放整个实例。')
                continue
            try:
                from compute import radeon as _radeon
                res = _radeon.destroy_radeon_notebook(config)
                if res.get('state') == 'released':
                    emit('已通过官方接口释放 Radeon Cloud 实例并停止积分计费（临时工作区已清理）。')
                released.append({'provider': 'radeon', **res})
            except Stopped:
                raise
            except Exception as error:
                message = str(error) if isinstance(error, Attention) else type(error).__name__
                config.setdefault('_close_manual', []).append('Radeon Cloud：' + message)
            continue
        if provider not in {'modelscope-nvidia', 'modelscope-amd'}:
            continue
        try:
            client, row, instance = modelscope_target(config, record)
            if instance in seen:
                continue
            seen.add(instance)
            released.append(
                _modelscope.release_modelscope_instance(
                    config,
                    record,
                    active_records,
                    emit,
                    cancel,
                    modelscope_target_fn=modelscope_target,
                    target=(client, row, instance),
                )
            )
        except Stopped:
            raise
        except Exception as error:
            message = str(error) if isinstance(error, Attention) else type(error).__name__
            config.setdefault('_close_manual', []).append(record['platform'] + '：' + message)
    config['_close_resources'] = released
    return {'resources': released}


def verify_close(config, emit, cancel):
    report = {
        'services': config.get('_close_results', []),
        'resources': config.get('_close_resources', []),
        'remaining': config.get('_close_manual', []),
        'control_plane_preserved': True,
    }
    atomic_json(Path(config.get('workbench_root', ROOT)) / 'logs/shutdown-last.json', report)
    if report['remaining']:
        raise Attention('部分资源仍需处理：' + '；'.join(report['remaining']))
    emit('关闭完成，AetherHub 控制面保持运行。')
    return report


def shutdown_all(config, emit, cancel, *, release_obj=None):
    """Run the complete safe shutdown pipeline: stop active services, release cloud GPUs, verify."""
    stop_services(config, emit, cancel, release_obj=release_obj)
    release_resources(config, emit, cancel)
    return verify_close(config, emit, cancel)
