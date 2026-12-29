"""Read-only platform snapshots, isolated from deployment and session management."""
import asyncio
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from gateway import Attention, session


ROOT = Path(__file__).resolve().parent
GROUPS = {
    'local-gpu': ('local-gpu',),
    'modelscope': ('modelscope-nvidia', 'modelscope-amd'),
    'radeon': ('radeon',),
    'kaggle': ('kaggle',),
    'colab': ('colab-a100', 'colab-t4'),
}
SNAPSHOT_TTL = 60
MANUAL_INTERVAL = 15
PROBE_TIMEOUT = 22


def snapshot(login='unknown', runtime='unknown', quota=None, quota_state='unknown'):
    return {'login': login, 'runtime': runtime, 'quota': quota,
            'quota_state': 'reported' if quota is not None else quota_state}


def quota_value(remaining, unit, hourly=None):
    if type(remaining) not in (int, float) or not math.isfinite(remaining) or remaining < 0:
        return None
    quota = {'remaining': remaining, 'unit': unit}
    if type(hourly) in (int, float) and math.isfinite(hourly) and hourly >= 0:
        quota['hourly'] = hourly
    return quota


def error_login(error):
    code = getattr(error, 'status', None) or getattr(getattr(error, 'response', None), 'status_code', None)
    if code == 401 or type(error).__name__ == 'LoginRequired':
        return 'expired'
    if isinstance(error, FileNotFoundError):
        return 'unconfigured'
    if type(error).__name__ == 'RefreshError' and 'invalid_grant' in str(error):
        return 'expired'
    return 'unknown'


def modelscope(config):
    from compute import modelscope as compute_modelscope
    import modelscope_adapter
    import providers

    root = config.get('image_root')
    has_token = compute_modelscope.has_modelscope_access_token(config)
    login_file = (Path(root) / 'private/modelscope-login.dpapi.json') if root else None
    if not root or (login_file and not login_file.is_file()):
        if root and has_token and compute_modelscope.refresh_modelscope_session_from_token(config):
            pass
        else:
            return {key: snapshot('unconfigured', quota_state='unavailable') for key in GROUPS['modelscope']}
    try:
        core = providers.load_image_core(config)
        rows = core.ModelScopeClient(root).notebooks()
    except Exception as error:
        if error_login(error) == 'expired' and has_token and compute_modelscope.refresh_modelscope_session_from_token(config):
            try:
                core = providers.load_image_core(config)
                rows = core.ModelScopeClient(root).notebooks()
            except Exception as retry_err:
                login_err = error_login(retry_err)
                return {
                    key: dict(snapshot(login_err, quota_state='unavailable'), configured=True)
                    for key in GROUPS['modelscope']
                }
        else:
            login_err = error_login(error)
            return {
                key: dict(snapshot(login_err, quota_state='unavailable'), configured=True)
                for key in GROUPS['modelscope']
            }

    selected = config.get('modelscope_instances') or {}
    values = {}
    for key, spec in modelscope_adapter.SPECS.items():
        instance = selected.get(key)
        matches = [row for row in rows if row.get('AcceleratorType') == spec['accelerator']
                   and row.get('ResourceType') == 'free' and (not instance or row.get('InstanceId') == instance)]
        if len(matches) == 1:
            runtime = notebook_state(matches[0].get('Status'))
        elif len(matches) == 0:
            runtime = 'stopped'
        else:
            runtime = 'unknown'
        snap = snapshot('ready', runtime, quota_state='unavailable')
        if has_token:
            snap['auth_mode'] = 'token'
        values[key] = snap
    return values


def notebook_state(status):
    status = str(status or '').strip().lower()
    if status in {'running', 'starting', 'stopping', 'stopped', 'failed'}:
        return status
    if status in {'creating', 'pending', 'initializing', 'launching', 'booting', 'queued', 'allocating'}:
        return 'starting'
    if status in {'idle', 'inactive', 'not_started', 'not_running', 'none', 'closed', 'released', 'terminated', 'exited', 'off', 'shutdown', 'deleted', ''}:
        return 'stopped'
    return 'unknown'


def radeon(config):
    from compute import radeon as compute_radeon
    import providers

    from compute import radeon_rcc
    has_rcc = radeon_rcc.has_rcc_credential(config)
    login_state, data, cookies = compute_radeon.radeon_status_with_refresh(
        config,
        secret_store_fn=providers.secret_store,
        session_fn=session,
        allow_browser_fallback=not has_rcc,
    )
    if login_state != 'ready' or not isinstance(data, dict):
        if has_rcc:
            rcc_info = radeon_rcc.rcc_probe_account_and_instance(config, session_factory=session)
            if rcc_info.get('authenticated'):
                inst = rcc_info.get('instance') or {}
                qinfo = rcc_info.get('queue') or radeon_rcc.extract_rcc_queue_info(inst)
                if inst.get('ready') is True:
                    runtime = 'running'
                else:
                    parsed = notebook_state(inst.get('status'))
                    runtime = parsed if parsed != 'unknown' else 'stopped'
                quota = quota_value(rcc_info.get('credits'), 'credits')
                res = snapshot('ready', runtime, quota, quota_state='unavailable')
                res['auth_mode'] = 'rcc'
                res['auto_launch'] = True
                if rcc_info.get('unlimited_credits'):
                    res['unlimited_credits'] = True
                if qinfo:
                    res['queue'] = qinfo
                    qpos = qinfo.get('queue_position')
                    qsize = qinfo.get('queue_size')
                    qphase = str(qinfo.get('phase') or '').strip().lower()
                    qst = str(qinfo.get('status') or inst.get('status') or '').strip().lower()
                    p_state = ''
                    if inst.get('ready') is True:
                        p_state = 'available'
                    elif qst in {'pool_full', 'pool_wait_full', 'launch_queue_full'} or (isinstance(qpos, int) and qpos >= 1) or qphase == 'waiting_for_gpu':
                        p_state = 'full'
                    elif qst in {'queued', 'allocating', 'starting', 'pending'}:
                        p_state = 'tight'
                    est_wait = None
                    if isinstance(qpos, int) and qpos >= 1:
                        est_wait = int(round(max(1.0, (qpos - 1) * 3.5)))
                    elif p_state == 'full' and isinstance(qsize, int) and qsize >= 1:
                        est_wait = int(round(max(1.0, qsize * 3.5)))
                    if p_state or qpos is not None or qphase:
                        pool_obj = {
                            k: qinfo[k] for k in ('status', 'phase', 'queue_position', 'queue_size', 'gpu_allocated')
                            if k in qinfo
                        }
                        if p_state:
                            pool_obj['state'] = p_state
                        if est_wait is not None:
                            pool_obj['estimated_wait_minutes'] = est_wait
                        res['pool_status'] = pool_obj
                return res
        res = snapshot(login_state, quota_state='unavailable')
        if login_state != 'unconfigured' or has_rcc or bool(cookies):
            res['configured'] = True
        return res
    if data.get('ready') is True:
        runtime = 'running'
    else:
        parsed = notebook_state(data.get('status'))
        runtime = parsed if parsed != 'unknown' else 'stopped'
    extras = (
        compute_radeon.probe_radeon_pool_and_credits(cookies, session_factory=session)
        if cookies
        else {}
    )
    credits = extras.get('credits')
    if credits is None:
        credits = data.get('credits_remaining')
    quota = quota_value(credits, 'credits')
    result = snapshot('ready', runtime, quota, quota_state='unavailable')
    if extras.get('pool_status'):
        ps_obj = dict(extras['pool_status'])
        qpos = data.get('queue_position')
        qsize = data.get('queue_size')
        if isinstance(qpos, int) and qpos >= 1:
            ps_obj['queue_position'] = qpos
            ps_obj['estimated_wait_minutes'] = int(round(max(1.0, (qpos - 1) * 3.5)))
        if isinstance(qsize, int) and qsize >= 1:
            ps_obj['queue_size'] = qsize
            if 'estimated_wait_minutes' not in ps_obj and str(ps_obj.get('state') or '').lower() == 'full':
                ps_obj['estimated_wait_minutes'] = int(round(max(1.0, qsize * 3.5)))
        result['pool_status'] = ps_obj
    if extras.get('unlimited_credits'):
        result['unlimited_credits'] = True
    result['auto_launch'] = True
    return result


def kaggle(config):
    from compute import kaggle as compute_kaggle
    import language_options
    import managed_services

    try:
        api = language_options.kaggle_api(config)
    except Attention as error:
        auth_st = compute_kaggle.kaggle_auth_status(config)
        if not auth_st.get('configured'):
            return snapshot('unconfigured', quota_state='unavailable')
        if auth_st.get('expired') or '尚未登录' in str(error):
            return dict(snapshot('expired', quota_state='unavailable'), configured=True)
        return dict(snapshot('unknown', quota_state='unavailable'), configured=True)

    quota = None
    quota_state = 'unknown'
    login = 'ready'
    if hasattr(api, 'quota_view'):
        try:
            result = api.quota_view().gpu_quota
            login = 'ready'
            if result is None:
                quota_state = 'unavailable'
            else:
                seconds = (result.total_time_allowed - result.time_used).total_seconds()
                quota = quota_value(max(0, seconds / 3600), 'hours')
        except Exception as error:
            login = error_login(error)
    else:
        quota_state = 'unavailable'

    runtime = 'unknown'
    owner = api.get_config_value('username') or ''
    records = managed_services.records(config)
    for record in sorted(records, key=lambda item: item.get('registered_at') or '', reverse=True):
        if record.get('provider') != 'kaggle' or not record.get('connection_file'):
            continue
        try:
            connection = json.loads(Path(record['connection_file']).read_text(encoding='utf8'))
            ref = connection.get('kernel_ref')
            metadata = connection.get('kernel_metadata') or record.get('kernel_metadata')
            if not ref and metadata:
                ref = json.loads(Path(metadata).read_text(encoding='utf8')).get('id')
            if not ref or not owner or ref.partition('/')[0].lower() != owner.lower():
                continue
        except (OSError, ValueError, AttributeError):
            continue
        try:
            phase = language_options.kernel_state(api.kernels_status(ref))
            login = 'ready'
            runtime = {'RUNNING': 'running', 'QUEUED': 'starting', 'COMPLETE': 'stopped',
                       'ERROR': 'failed', 'CANCELLED': 'stopped', 'CANCELED': 'stopped'}.get(phase, 'unknown')
        except Exception as error:
            if login != 'ready':
                login = error_login(error)
        break
    return snapshot(login, runtime, quota, quota_state)


def _fix_replica_proxy(settings_mod):
    from compute.proxy import fix_replica_proxy
    fix_replica_proxy(settings_mod)


def _discover_colab_accounts(settings_mod, preferred_account, is_high_vram):
    cfg_dir = Path(getattr(settings_mod, 'CONFIG_DIR', '.'))
    ordered = []
    if preferred_account and (cfg_dir / preferred_account).is_file():
        ordered.append(preferred_account)
    if is_high_vram and (cfg_dir / 'token.account2.json').is_file() and 'token.account2.json' not in ordered:
        ordered.append('token.account2.json')
    for acc in getattr(settings_mod, 'ACCOUNTS', ()):
        if (cfg_dir / acc).is_file() and acc not in ordered:
            ordered.append(acc)
    for p in sorted(cfg_dir.glob('token*.json')):
        if p.name not in ordered:
            ordered.append(p.name)
    return ordered


_COLAB_GPU_VRAM = {'G4': 96, 'H100': 80, 'A100': 40, 'L4': 24, 'T4': 15}


def _fetch_colab_ccu_details(client):
    """Fetch CCU balance, hourly rate, and per-account eligible/ineligible GPU tiers from Colab."""
    from urllib.parse import urljoin

    colab_domain = getattr(client, 'colab_domain', None)
    sess = getattr(client, 'session', None)
    if colab_domain and sess is not None and hasattr(sess, 'get'):
        try:
            url = urljoin(colab_domain, '/tun/m/ccu-info')
            resp = sess.get(
                url,
                params={'authuser': '0'},
                headers={'Accept': 'application/json', 'X-Colab-Client-Agent': 'vscode'},
                timeout=20,
            )
            if resp.ok:
                raw = resp.text or ''
                if raw.startswith(")]}'\n"):
                    raw = raw[5:]
                elif raw.startswith(")]}'"):
                    raw = raw[4:]
                data = json.loads(raw)
                if isinstance(data, dict) and 'currentBalance' in data:
                    eligible = [
                        str(x).strip().upper()
                        for x in (data.get('eligibleGpus') or [])
                        if str(x or '').strip()
                    ]
                    ineligible = [
                        str(x).strip().upper()
                        for x in (data.get('ineligibleGpus') or [])
                        if str(x or '').strip()
                    ]
                    return {
                        'balance': data.get('currentBalance'),
                        'hourly': data.get('consumptionRateHourly'),
                        'eligible_gpus': eligible,
                        'ineligible_gpus': ineligible,
                    }
        except Exception:
            pass
    usage = client.get_consumption_user_info()
    return {
        'balance': getattr(usage, 'paid_compute_units_balance', None),
        'hourly': getattr(usage, 'consumption_rate_hourly', None),
        'eligible_gpus': None,
        'ineligible_gpus': None,
    }


def _account_label(filename):
    stem = Path(str(filename)).stem
    if stem.startswith('token.'):
        stem = stem[6:]
    return stem or str(filename)


def colab_pool(config):
    from colab_cli.client import Accelerator, Client, Prod
    from compute.colab_runtime import resolve_colab_helpers

    replica = Path(config.get('colab_replica_root', ROOT.parent / 'colab-replica')).resolve()
    settings, credentials, _, _ = resolve_colab_helpers(replica)

    acc2 = Path(settings.CONFIG_DIR) / 'token.account2.json'
    preferred = (
        config.get('colab_a100_account')
        or ('token.account2.json' if acc2.is_file() else (config.get('colab_account') or (settings.ACCOUNTS[0] if getattr(settings, 'ACCOUNTS', None) else None)))
    )
    accounts = _discover_colab_accounts(settings, preferred, True)
    if not accounts:
        return {'colab-a100': snapshot('unconfigured'), 'colab-t4': snapshot('unconfigured')}

    disabled_raw = ((config.get('colab_settings') or {}) if isinstance(config.get('colab_settings'), dict) else {}).get('disabled_accounts') or []
    disabled_set = set(str(x) for x in disabled_raw)

    high_accels = {getattr(Accelerator, n) for n in ('H100', 'A100', 'G4', 'L4') if hasattr(Accelerator, n)}
    t4_accels = {Accelerator.T4} if hasattr(Accelerator, 'T4') else set()

    account_details = []
    any_ready = False
    any_expired = False
    any_listed = False
    any_high_running = False
    any_t4_running = False
    total_bal = 0.0
    total_hourly = 0.0
    has_balance = False
    has_hourly = False

    for account in accounts:
        acc_login = 'unknown'
        acc_running = False
        acc_accels = []
        acc_bal = None
        acc_hourly = None
        acc_eligible = None
        acc_ineligible = None
        try:
            _, transport = credentials(account)
            with transport:
                client = Client(Prod(), transport)
                try:
                    assignments = client.list_assignments()
                    acc_login = 'ready'
                    any_ready = True
                    any_listed = True
                    for item in assignments:
                        accel = getattr(item, 'accelerator', None)
                        if accel is not None:
                            acc_name = getattr(accel, 'name', None) or str(accel).split('.')[-1]
                            if acc_name and acc_name != 'NONE':
                                acc_running = True
                                if acc_name not in acc_accels:
                                    acc_accels.append(acc_name)
                        if accel in high_accels:
                            any_high_running = True
                        if accel in t4_accels:
                            any_t4_running = True
                except Exception as error:
                    acc_login = error_login(error)
                if acc_login != 'expired':
                    try:
                        ccu_details = _fetch_colab_ccu_details(client)
                        acc_login = 'ready'
                        any_ready = True
                        bal_raw = ccu_details.get('balance')
                        hr_raw = ccu_details.get('hourly')
                        if type(bal_raw) in (int, float) and math.isfinite(bal_raw) and bal_raw >= 0:
                            acc_bal = round(float(bal_raw), 2)
                            total_bal += float(bal_raw)
                            has_balance = True
                        if type(hr_raw) in (int, float) and math.isfinite(hr_raw) and hr_raw >= 0:
                            acc_hourly = round(float(hr_raw), 2)
                            total_hourly += float(hr_raw)
                            has_hourly = True
                        if isinstance(ccu_details.get('eligible_gpus'), list):
                            acc_eligible = ccu_details['eligible_gpus']
                        if isinstance(ccu_details.get('ineligible_gpus'), list):
                            acc_ineligible = ccu_details['ineligible_gpus']
                    except Exception as error:
                        if acc_login != 'ready':
                            acc_login = error_login(error)
        except Exception as error:
            acc_login = error_login(error)

        if acc_login == 'expired':
            any_expired = True
        tier = 'paid' if (acc_bal is not None and acc_bal >= 0.5) else ('free' if acc_login == 'ready' else 'unknown')
        plan = tier
        if isinstance(acc_eligible, list):
            elig_set = set(acc_eligible)
            if elig_set & {'G4', 'H100'}:
                plan = 'pro_plus'
            elif elig_set & {'A100', 'L4'}:
                plan = 'pro'
            elif 'T4' in elig_set and (acc_bal is None or acc_bal < 0.5):
                plan = 'free'
        detail = {
            'id': account,
            'label': _account_label(account),
            'login': acc_login,
            'running': acc_running,
            'accelerators': acc_accels,
            'balance': acc_bal,
            'hourly': acc_hourly,
            'tier': tier,
            'plan': plan,
            'enabled': account not in disabled_set,
        }
        if isinstance(acc_eligible, list):
            detail['eligible_gpus'] = acc_eligible
        if isinstance(acc_ineligible, list):
            detail['ineligible_gpus'] = acc_ineligible
        account_details.append(detail)

    login = 'ready' if any_ready else ('expired' if any_expired else 'unknown')
    quota = quota_value(round(total_bal, 2), 'CU', round(total_hourly, 2) if has_hourly else None) if has_balance else None

    pool_eligible = []
    any_known_eligible = False
    for acc in account_details:
        if acc.get('login') == 'ready' and acc.get('enabled', True) and isinstance(acc.get('eligible_gpus'), list):
            any_known_eligible = True
            for g in acc['eligible_gpus']:
                if g not in pool_eligible:
                    pool_eligible.append(g)
    pool_eligible.sort(key=lambda g: _COLAB_GPU_VRAM.get(g, 0), reverse=True)
    paid_eligible = [g for g in pool_eligible if g != 'T4']

    high_snap = snapshot(login, 'running' if any_high_running else ('not_running' if any_listed else 'unknown'), quota)
    t4_snap = snapshot(login, 'running' if any_t4_running else ('not_running' if any_listed else 'unknown'), quota)
    if account_details:
        high_snap['accounts'] = account_details
        t4_snap['accounts'] = account_details
    if any_known_eligible:
        high_snap['eligible_gpus'] = pool_eligible
        t4_snap['eligible_gpus'] = [g for g in pool_eligible if g == 'T4']
        if paid_eligible:
            high_snap['max_vram_gib'] = max(_COLAB_GPU_VRAM.get(g, 24) for g in paid_eligible)
    return {'colab-a100': high_snap, 'colab-t4': t4_snap}


def colab(config, platform):
    return colab_pool(config)[platform]


def probe(group, config):
    try:
        if group == 'local-gpu':
            from compute.local import inspect_local
            return {'local-gpu': inspect_local(config)}
        if group == 'modelscope':
            return modelscope(config)
        if group == 'colab':
            return colab_pool(config)
        getter = {'kaggle': kaggle, 'radeon': radeon}.get(group)
        result = getter(config) if getter else colab(config, group)
    except Exception as error:
        if group == 'colab':
            st = snapshot(error_login(error), quota_state='unknown')
            return {'colab-a100': st, 'colab-t4': dict(st)}
        result = snapshot(error_login(error), quota_state='unavailable' if group in {'radeon', 'local-gpu'} else 'unknown')
    return {group: result}


async def probe_child(group, config):
    executable = sys.executable
    if group in {'colab', 'colab-t4', 'colab-a100'}:
        replica = Path(config.get('colab_replica_root', ROOT.parent / 'colab-replica')).resolve()
        venv_py = replica / '.venv/Scripts/python.exe'
        if not venv_py.is_file():
            venv_py = replica / '.venv/bin/python'
        if venv_py.is_file():
            executable = str(venv_py)
    child = await asyncio.create_subprocess_exec(
        executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()), group,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        output, _ = await asyncio.wait_for(child.communicate(json.dumps(config).encode()), PROBE_TIMEOUT)
        return json.loads(output) if child.returncode == 0 else {}
    finally:
        if child.returncode is None:
            try:
                child.kill()
            except ProcessLookupError:
                pass
            await child.wait()


def _has_local_credentials(platform, config):
    """Zero-network disk check for saved credentials so transient probe timeouts never hide a configured node."""
    cfg = config if isinstance(config, dict) else {}
    wb_root = Path(cfg.get('workbench_root') or ROOT)
    try:
        if platform == 'radeon':
            if (wb_root / 'private/radeon-login.dpapi.json').is_file():
                return True
            from compute import radeon_rcc
            return bool(radeon_rcc.has_rcc_credential(cfg, root=wb_root))
        if platform in {'modelscope-nvidia', 'modelscope-amd'}:
            img_root = cfg.get('image_root')
            if img_root and (Path(img_root) / 'private/modelscope-login.dpapi.json').is_file():
                return True
            from compute import modelscope as compute_modelscope
            return bool(compute_modelscope.has_modelscope_access_token(cfg, root=wb_root))
        if platform == 'kaggle':
            from compute import kaggle as compute_kaggle
            return bool((compute_kaggle.kaggle_auth_status(cfg) or {}).get('configured'))
        if platform in {'colab-a100', 'colab-t4'}:
            replica = Path(cfg.get('colab_replica_root') or (wb_root.parent / 'colab-replica'))
            for d in (wb_root / 'private/colab', replica / 'private/colab', replica):
                if d.is_dir() and any(d.glob('token.*.json')):
                    return True
    except Exception:
        return False
    return False


class ComputeStatus:
    def __init__(self, config):
        self.config = config
        self.started = None
        self.task = None
        self.platforms = {}

    def read(self, force=False):
        now = time.monotonic()
        interval = MANUAL_INTERVAL if force else SNAPSHOT_TTL
        if (self.task is None or self.task.done()) and (self.started is None or now - self.started >= interval):
            self.started = now
            self.task = asyncio.create_task(self.refresh())
        return {'refreshing': not self.task.done(), 'platforms': self.platforms.copy()}

    def invalidate(self):
        self.started = None

    async def refresh_group(self, group):
        try:
            values = await probe_child(group, self.config)
        except (OSError, ValueError, asyncio.TimeoutError):
            values = {}
        checked = datetime.now(timezone.utc).isoformat()
        for platform in GROUPS[group]:
            value = values.get(platform) or snapshot(quota_state='unavailable' if group in {'modelscope', 'radeon'} else 'unknown')
            if value.get('login') == 'unknown' and not value.get('configured'):
                if _has_local_credentials(platform, self.config):
                    value = dict(value, configured=True)
            prior = self.platforms.get(platform)
            failed = value['login'] == 'unknown' and value['runtime'] == 'unknown' and value['quota'] is None
            if failed and prior and prior['source_confirmed']:
                self.platforms[platform] = dict(prior, stale=True)
            else:
                self.platforms[platform] = dict(value, checked_at=checked, stale=False, source_confirmed=not failed)

    async def refresh(self):
        await asyncio.gather(*(self.refresh_group(group) for group in GROUPS))

    async def close(self):
        if self.task is not None:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


if __name__ == '__main__':
    os.environ['COLAB_CLI_REQUEST_TIMEOUT'] = '8'
    with redirect_stdout(io.StringIO()):
        payload = probe(sys.argv[1], json.load(sys.stdin))
    print(json.dumps(payload, ensure_ascii=False))
