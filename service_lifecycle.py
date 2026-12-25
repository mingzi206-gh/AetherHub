"""Scoped lifecycle planner: model service != cloud GPU instance."""
import json
import os
from pathlib import Path
import socket
from urllib.parse import urlsplit

from compute import colab as _colab
from compute import kaggle as _kaggle
from compute import modelscope as _modelscope
from compute import radeon as _radeon
from gateway import Attention, Stopped, atomic_json, session
import managed_services as managed

ROOT = Path(__file__).resolve().parent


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


def stop_services(config, emit, cancel):
    config['_close_manual'] = []
    config['_close_blocked_instances'] = []
    records = [managed.find(config, config['close_target'])] if config.get('close_target') else managed.records(config)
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
    # Also stop any ready local-gpu / colab-a100 webapp services recorded in unified deployments.json
    # and synchronize stopped state back so UI and /v1 gateway never display stale ready cards.
    dep_path = Path(config.get('workbench_root', ROOT)) / 'private/deployments.json'
    if not config.get('close_target') and dep_path.is_file():
        try:
            import json
            from compute import colab_apps, local as local_compute

            dep_data = json.loads(dep_path.read_text(encoding='utf8'))
            dep_changed = False
            for sid, svc in list((dep_data.get('services') or {}).items()):
                if not isinstance(svc, dict) or svc.get('status') != 'ready':
                    continue
                if svc.get('machine') == 'local-gpu':
                    try:
                        emit('停止本机模型服务：' + str(svc.get('title') or sid))
                        local_compute.stop_local_service(config, sid, svc, emit, cancel)
                        svc['status'] = 'stopped'
                        dep_changed = True
                    except Exception as err:
                        config['_close_manual'].append(f"{svc.get('title', sid)}：{err}")
                elif svc.get('kind') == 'webapp' and svc.get('machine') == 'colab-a100':
                    try:
                        emit('释放 Colab WebApp：' + str(svc.get('title') or sid))
                        colab_apps.stop_colab_webapp(config, svc, emit, cancel)
                        svc['status'] = 'stopped'
                        dep_changed = True
                    except Exception as err:
                        config['_close_manual'].append(f"{svc.get('title', sid)}：{err}")
                else:
                    # Mark cloud services whose managed stop succeeded as stopped in unified store.
                    if not config['_close_blocked_instances']:
                        try:
                            from compute import bridge_manager
                            mgr = bridge_manager.get_active_bridge_manager()
                            if mgr is not None:
                                mgr.stop_bridge(service_id=sid, local_port=_resolve_record_local_port(svc))
                        except Exception:
                            pass
                        svc['status'] = 'stopped'
                        dep_changed = True
            if dep_changed:
                for batch in (dep_data.get('batches') or {}).values():
                    for row in (batch.get('rows') or []):
                        sid = row.get('service')
                        if sid and (dep_data.get('services') or {}).get(sid, {}).get('status') == 'stopped':
                            row['state'] = 'stopped'
                            row['message'] = '已执行全部安全停机'
                atomic_json(dep_path, dep_data)
        except Exception:
            pass
    return {'services': results, 'remaining': list(config['_close_manual'])}


def release_resources(config, emit, cancel):
    released = []
    seen = set()
    records = config.get('_close_records', [])
    for record in records:
        provider = record['provider']
        if provider == 'radeon':
            if 'radeon' in seen:
                continue
            seen.add('radeon')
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
                    records,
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
