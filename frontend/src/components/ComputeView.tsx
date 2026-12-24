import { useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronRight,
  Cloud,
  Copy,
  Cpu,
  ExternalLink,
  HardDrive,
  KeyRound,
  Pause,
  Play,
  Plus,
  RefreshCw,
  Settings2,
  Trash2,
  X,
} from 'lucide-react';
import type { AppState, ColabSettings, LocalRuntimeSettings, PlatformStatus } from '../types';
import { apiRequest, copyToClipboard, formatRelativeTime, openExternalUrl } from '../lib/api';

const DEFAULT_COLAB_FORM: ColabSettings = {
  gpu_order: ['G4', 'A100', 'H100', 'L4'],
  keepalive_enabled: true,
  idle_release_sec: 3600,
  min_ccu_floor: 2.0,
  release_on_stop: true,
  drive_cache: true,
  disabled_accounts: [],
};

const KNOWN_COLAB_GPUS = ['G4', 'A100', 'H100', 'L4', 'T4'];

const IDLE_RELEASE_PRESETS = [
  { label: '30m', sec: 1800 },
  { label: '60m', sec: 3600 },
  { label: '120m', sec: 7200 },
  { label: '关闭', sec: 0 },
];

interface ComputeViewProps {
  state: AppState;
  platforms: Record<string, PlatformStatus>;
  refreshingPlatforms: boolean;
  onRefreshPlatforms: (force?: boolean) => Promise<void>;
  onRefreshState: () => Promise<void>;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

const LOGIN_LABELS: Record<string, { text: string; tone: 'ok' | 'warn' | 'muted' }> = {
  ready: { text: '已登录', tone: 'ok' },
  expired: { text: '登录过期', tone: 'warn' },
  unconfigured: { text: '未配置', tone: 'muted' },
};

const RUNTIME_LABELS: Record<string, string> = {
  running: '云卡待命',
  starting: '启动中',
  stopped: '已关机',
  not_running: '未启动',
  failed: '上次启动失败',
};

export function ComputeView({
  state,
  platforms,
  refreshingPlatforms,
  onRefreshPlatforms,
  onRefreshState,
  onNotify,
}: ComputeViewProps) {
  const [sshModalOpen, setSshModalOpen] = useState(false);
  const [sshAlias, setSshAlias] = useState('');
  const [sshBusy, setSshBusy] = useState(false);

  const [localModalOpen, setLocalModalOpen] = useState(false);
  const [localForm, setLocalForm] = useState<LocalRuntimeSettings>(
    state.local?.settings || {
      ollama_url: 'http://127.0.0.1:11434',
      llama_url: '',
      llama_server_path: '',
      engine: 'auto',
    },
  );
  const [savingLocal, setSavingLocal] = useState(false);
  const [loginBusy, setLoginBusy] = useState('');
  const [loginGuide, setLoginGuide] = useState('');
  const loginPollRef = useRef<number | null>(null);
  const [cookieModalProvider, setCookieModalProvider] = useState<'modelscope' | 'radeon' | null>(null);
  const [cookieText, setCookieText] = useState('');
  const [cookieBusy, setCookieBusy] = useState(false);

  // ModelScope official Access Token login modal (zero-F12, zero-captcha, auto-refresh)
  const [msTokenModalOpen, setMsTokenModalOpen] = useState(false);
  const [msTokenText, setMsTokenText] = useState('');
  const [msTokenBusy, setMsTokenBusy] = useState(false);

  // Radeon official RCC device-link authorization modal (cookie-free)
  const [rccModalOpen, setRccModalOpen] = useState(false);
  const [rccBusy, setRccBusy] = useState(false);
  const [rccTxId, setRccTxId] = useState('');
  const [rccUrl, setRccUrl] = useState('');
  const [rccStatusText, setRccStatusText] = useState('');
  const [copiedRccUrl, setCopiedRccUrl] = useState(false);
  const rccPollRef = useRef<number | null>(null);

  // Cross-device encrypted sync (.ahauth) & 5-min pairing code modal
  const [syncModalOpen, setSyncModalOpen] = useState(false);
  const [syncTab, setSyncTab] = useState<'export' | 'import'>('export');
  const [syncProviders, setSyncProviders] = useState<string[]>(['modelscope', 'radeon']);
  const [syncBusy, setSyncBusy] = useState(false);
  const [syncExported, setSyncExported] = useState<{
    passcode: string;
    included: string[];
    expires_at: number;
    envelope: Record<string, unknown>;
  } | null>(null);
  const [syncImportText, setSyncImportText] = useState('');
  const [syncImportCode, setSyncImportCode] = useState('');
  const [pairInfo, setPairInfo] = useState<{ pair_id: string; code: string; expires_in: number } | null>(null);

  // Headless Playwright remote interactive login window modal (for Meta Muse / Linux)
  const [rbModalOpen, setRbModalOpen] = useState(false);
  const [rbBusy, setRbBusy] = useState(false);
  const [rbProvider, setRbProvider] = useState<'modelscope' | 'radeon'>('modelscope');
  const [rbUrl, setRbUrl] = useState('');
  const [rbStatusText, setRbStatusText] = useState('');
  const [copiedRbUrl, setCopiedRbUrl] = useState(false);
  const rbPollRef = useRef<number | null>(null);

  const [colabPopoverOpen, setColabPopoverOpen] = useState(false);
  const [colabForm, setColabForm] = useState<ColabSettings>(state.colab_settings || DEFAULT_COLAB_FORM);
  const [customGpuInput, setCustomGpuInput] = useState('');
  const [loadingColab, setLoadingColab] = useState(false);
  const [savingColab, setSavingColab] = useState(false);
  const [togglingAcc, setTogglingAcc] = useState('');
  const colabPopoverRef = useRef<HTMLDivElement | null>(null);

  const [colabAuthOpen, setColabAuthOpen] = useState(false);
  const [colabAuthLocked, setColabAuthLocked] = useState(false);
  const [colabAuthLabel, setColabAuthLabel] = useState('');
  const [colabAuthFlowId, setColabAuthFlowId] = useState('');
  const [colabAuthUrl, setColabAuthUrl] = useState('');
  const [colabAuthCode, setColabAuthCode] = useState('');
  const [colabAuthBusy, setColabAuthBusy] = useState<'start' | 'complete' | ''>('');
  const [copiedAuthUrl, setCopiedAuthUrl] = useState(false);
  const [showMoreClouds, setShowMoreClouds] = useState(false);

  useEffect(() => {
    return () => {
      if (loginPollRef.current) window.clearInterval(loginPollRef.current);
      if (rccPollRef.current) window.clearInterval(rccPollRef.current);
      if (rbPollRef.current) window.clearInterval(rbPollRef.current);
    };
  }, []);

  const stopRemoteBrowserPolling = () => {
    if (rbPollRef.current) {
      window.clearInterval(rbPollRef.current);
      rbPollRef.current = null;
    }
  };

  const closeRemoteBrowserModal = async (cancelRemote = false) => {
    stopRemoteBrowserPolling();
    setRbModalOpen(false);
    if (cancelRemote) {
      try {
        await apiRequest('/api/compute/auth/remote-browser/stop', { body: {} });
      } catch {
        // ignore cleanup errors
      }
    }
  };

  const startRemoteBrowserLogin = async (provider: 'modelscope' | 'radeon') => {
    stopRemoteBrowserPolling();
    setRbProvider(provider);
    setRbModalOpen(true);
    setRbBusy(true);
    setRbUrl('');
    setCopiedRbUrl(false);
    setRbStatusText('正在启动一次性安全远程登录浏览器与临时隧道（首次运行将自动准备 Chromium）…');
    try {
      const res = await apiRequest<{
        ok?: boolean;
        status?: string;
        login_url?: string;
        message?: string;
      }>('/api/compute/auth/remote-browser/start', { body: { provider, tunnel: true, ttl_sec: 300 } });
      if (res.login_url) {
        setRbUrl(res.login_url);
        setRbStatusText('请在任意浏览器打开下方一次性链接扫码/输入验证码，登录完成后自动保存并销毁…');
      } else {
        setRbStatusText(res.message || '远程登录窗未返回链接，请重试。');
      }
      rbPollRef.current = window.setInterval(async () => {
        try {
          const st = await apiRequest<{ status?: string; authenticated?: boolean; message?: string }>(
            '/api/compute/auth/remote-browser/status',
          );
          if (st.authenticated || st.status === 'authorized') {
            stopRemoteBrowserPolling();
            setRbModalOpen(false);
            onNotify(st.message || '远程登录成功，已安全保存登录态并销毁临时浏览器');
            await onRefreshPlatforms(true);
            await onRefreshState();
          } else if (st.status && !['waiting', 'starting'].includes(st.status)) {
            stopRemoteBrowserPolling();
            setRbStatusText(st.message || `会话已结束（${st.status}）`);
          }
        } catch {
          // transient glitch
        }
      }, 2200);
    } catch (err) {
      const msg = err instanceof Error ? err.message : '启动远程登录窗失败';
      setRbStatusText(msg);
      onNotify(msg, 'error');
    } finally {
      setRbBusy(false);
    }
  };

  const stopRccPolling = () => {
    if (rccPollRef.current) {
      window.clearInterval(rccPollRef.current);
      rccPollRef.current = null;
    }
  };

  const startRadeonRccAuth = async () => {
    stopRccPolling();
    setRccModalOpen(true);
    setRccBusy(true);
    setRccTxId('');
    setRccUrl('');
    setCopiedRccUrl(false);
    setRccStatusText('正在向 AMD Radeon Cloud 请求一次性官方授权链接…');
    try {
      const res = await apiRequest<{
        transaction_id: string;
        verification_url: string;
        interval?: number;
        message?: string;
      }>('/api/compute/radeon/rcc/start', { body: { site: 'china' } });
      setRccTxId(res.transaction_id);
      setRccUrl(res.verification_url);
      setRccStatusText('请在浏览器打开授权链接并点击确认，AetherHub 正在自动监听授权完成…');
      const pollMs = Math.max(2000, Math.round((res.interval || 2.5) * 1000));
      rccPollRef.current = window.setInterval(async () => {
        try {
          const pr = await apiRequest<{ status: string; authenticated?: boolean; message?: string }>(
            '/api/compute/radeon/rcc/poll',
            { body: { transaction_id: res.transaction_id } },
          );
          if (pr.authenticated) {
            stopRccPolling();
            setRccModalOpen(false);
            onNotify(pr.message || 'Radeon Cloud 官方 RCC 授权成功（免 Cookie）');
            await onRefreshPlatforms(true);
            await onRefreshState();
          } else if (pr.status && pr.status !== 'pending') {
            stopRccPolling();
            setRccStatusText(pr.message || `授权结束（${pr.status}），可重新生成链接。`);
          }
        } catch {
          // transient poll glitch
        }
      }, pollMs);
    } catch (err) {
      const msg = err instanceof Error ? err.message : '发起官方链接授权失败';
      setRccStatusText(msg);
      onNotify(msg, 'error');
    } finally {
      setRccBusy(false);
    }
  };

  const generateSyncExport = async () => {
    setSyncBusy(true);
    try {
      const res = await apiRequest<{
        passcode: string;
        included: string[];
        expires_at: number;
        envelope: Record<string, unknown>;
      }>('/api/compute/auth/sync-export', { body: { providers: syncProviders, ttl_sec: 900 } });
      setSyncExported(res);
      onNotify(`已生成加密同步包（含 ${res.included.join(', ')}）`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '导出加密同步包失败', 'error');
    } finally {
      setSyncBusy(false);
    }
  };

  const downloadSyncBundleFile = () => {
    if (!syncExported) return;
    const blob = new Blob([JSON.stringify(syncExported.envelope, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'aetherhub-sync.ahauth';
    a.click();
    URL.revokeObjectURL(url);
  };

  const submitSyncImport = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!syncImportText.trim() || !syncImportCode.trim() || syncBusy) return;
    setSyncBusy(true);
    try {
      const envelope = JSON.parse(syncImportText.trim());
      const res = await apiRequest<{ ok: boolean; imported?: string[]; message?: string }>(
        '/api/compute/auth/sync-import',
        { body: { envelope, passcode: syncImportCode.trim() } },
      );
      onNotify(res.message || '加密同步导入成功');
      setSyncModalOpen(false);
      setSyncImportText('');
      setSyncImportCode('');
      await onRefreshPlatforms(true);
      await onRefreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '同步包解密或导入失败', 'error');
    } finally {
      setSyncBusy(false);
    }
  };

  const startPairingCode = async () => {
    setSyncBusy(true);
    try {
      const res = await apiRequest<{ pair_id: string; code: string; expires_in: number }>(
        '/api/compute/auth/pair/start',
        { body: { ttl_sec: 300 } },
      );
      setPairInfo(res);
      onNotify('已生成 5 分钟一次性配对码');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '生成配对码失败', 'error');
    } finally {
      setSyncBusy(false);
    }
  };

  useEffect(() => {
    if (!colabPopoverOpen) return;
    const onDown = (e: MouseEvent) => {
      if (colabPopoverRef.current && !colabPopoverRef.current.contains(e.target as Node)) {
        setColabPopoverOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setColabPopoverOpen(false);
    };
    document.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [colabPopoverOpen]);

  const openColabPopover = async () => {
    if (colabPopoverOpen) {
      setColabPopoverOpen(false);
      return;
    }
    if (state.colab_settings) setColabForm(state.colab_settings);
    setColabPopoverOpen(true);
    setLoadingColab(true);
    try {
      const res = await apiRequest<{ colab_settings: ColabSettings }>('/api/compute/colab/settings');
      if (res.colab_settings) setColabForm(res.colab_settings);
    } catch {
      // keep state fallback
    } finally {
      setLoadingColab(false);
    }
  };

  const moveColabGpu = (idx: number, delta: -1 | 1) => {
    setColabForm((prev) => {
      const next = [...prev.gpu_order];
      const target = idx + delta;
      if (target < 0 || target >= next.length) return prev;
      [next[idx], next[target]] = [next[target], next[idx]];
      return { ...prev, gpu_order: next };
    });
  };

  const addColabGpu = (rawName: string) => {
    const clean = rawName.trim().toUpperCase();
    if (!/^[A-Z][A-Z0-9_]{0,15}$/.test(clean)) {
      onNotify('卡型代号仅支持字母、数字或下划线（如 G4、A100、T4、B200）', 'error');
      return;
    }
    setColabForm((prev) => {
      if (prev.gpu_order.includes(clean)) return prev;
      return { ...prev, gpu_order: [...prev.gpu_order, clean].slice(0, 12) };
    });
    setCustomGpuInput('');
  };

  const removeColabGpu = (gpu: string) => {
    setColabForm((prev) => {
      if (prev.gpu_order.length <= 1) return prev;
      return { ...prev, gpu_order: prev.gpu_order.filter((x) => x !== gpu) };
    });
  };

  const saveColabSettings = async () => {
    setSavingColab(true);
    try {
      const res = await apiRequest<{ colab_settings: ColabSettings }>('/api/compute/colab/settings', {
        body: colabForm,
      });
      if (res.colab_settings) setColabForm(res.colab_settings);
      await onRefreshState();
      setColabPopoverOpen(false);
      onNotify('已保存 Colab 调度与保活策略');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '保存 Colab 策略失败', 'error');
    } finally {
      setSavingColab(false);
    }
  };

  const toggleColabAccountEnabled = async (accountId: string, currentlyEnabled: boolean) => {
    setTogglingAcc(accountId);
    try {
      const base = state.colab_settings || colabForm || DEFAULT_COLAB_FORM;
      const curDisabled = new Set(base.disabled_accounts || []);
      if (currentlyEnabled) curDisabled.add(accountId);
      else curDisabled.delete(accountId);
      const nextSettings: ColabSettings = { ...base, disabled_accounts: Array.from(curDisabled) };
      const res = await apiRequest<{ colab_settings: ColabSettings }>('/api/compute/colab/settings', {
        body: nextSettings,
      });
      if (res.colab_settings) setColabForm(res.colab_settings);
      await onRefreshState();
      void onRefreshPlatforms(true);
      onNotify(currentlyEnabled ? `已暂停该账号参与自动调度` : `已恢复该账号参与自动调度`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '切换账号状态失败', 'error');
    } finally {
      setTogglingAcc('');
    }
  };

  const removeColabAccount = async (accountId: string, label: string) => {
    if (!window.confirm(`确认移除 Colab 账号「${label}」的本地授权凭据吗？不会影响 Google 云端账号本身。`)) {
      return;
    }
    setTogglingAcc(accountId);
    try {
      await apiRequest(`/api/compute/colab/accounts/${encodeURIComponent(accountId)}`, { method: 'DELETE' });
      await onRefreshState();
      void onRefreshPlatforms(true);
      onNotify(`已移除 Colab 账号：${label}`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '移除账号失败', 'error');
    } finally {
      setTogglingAcc('');
    }
  };

  const openColabAuthModal = (presetLabel = '', locked = false) => {
    const existing = (platforms['colab-a100']?.accounts || platforms['colab-t4']?.accounts || []).map((a) => a.label);
    let suggested = presetLabel;
    if (!suggested) {
      let n = existing.length + 1;
      while (existing.includes(`account${n}`)) n += 1;
      suggested = `account${n}`;
    }
    setColabAuthLabel(suggested);
    setColabAuthLocked(locked);
    setColabAuthFlowId('');
    setColabAuthUrl('');
    setColabAuthCode('');
    setCopiedAuthUrl(false);
    setColabAuthOpen(true);
  };

  const startColabOAuth = async () => {
    if (!colabAuthLabel.trim() || colabAuthBusy) return;
    setColabAuthBusy('start');
    try {
      const res = await apiRequest<{ flow_id: string; account: string; label: string; auth_url: string }>(
        '/api/compute/colab/oauth/start',
        { body: { label: colabAuthLabel.trim() } },
      );
      setColabAuthFlowId(res.flow_id);
      setColabAuthUrl(res.auth_url);
      setColabAuthLabel(res.label);
      onNotify('已生成 Google 授权链接，请打开或复制至对应浏览器配置文件完成登录');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '生成授权链接失败', 'error');
    } finally {
      setColabAuthBusy('');
    }
  };

  const completeColabOAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!colabAuthFlowId || !colabAuthCode.trim() || colabAuthBusy) return;
    setColabAuthBusy('complete');
    try {
      const res = await apiRequest<{ ok: boolean; account: string; label: string }>(
        '/api/compute/colab/oauth/complete',
        { body: { flow_id: colabAuthFlowId, code: colabAuthCode.trim() } },
      );
      setColabAuthOpen(false);
      onNotify(`已完成 Colab 账号「${res.label}」授权，正在刷新余额…`);
      await onRefreshState();
      void onRefreshPlatforms(true);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '完成账号绑定失败', 'error');
    } finally {
      setColabAuthBusy('');
    }
  };

  // Merge colab-t4 and colab-a100 into one unified Google Colab multi-account pool card in ComputeView
  const cloudProviders = state.catalog.providers.filter((p) => p.id !== 'local-gpu' && p.id !== 'colab-t4');
  const local = state.local;

  const togglePause = async () => {
    try {
      const next = !state.status_probes_paused;
      await apiRequest('/api/compute/pause', { body: { paused: next } });
      await onRefreshState();
      onNotify(next ? '已暂停云端自动状态探测' : '已恢复云端状态探测');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '切换失败', 'error');
    }
  };

  const triggerLogin = async (provider: 'modelscope' | 'kaggle' | 'radeon') => {
    setLoginBusy(provider);
    try {
      const res = await apiRequest<{ message: string; authenticated?: boolean }>(
        `/api/compute/login/${provider}`,
        { body: {} },
      );
      setLoginGuide(res.authenticated ? '' : `${res.message}（正在后台自动检测登录结果，完成后会自动刷新）`);
      onNotify(res.message);
      await onRefreshState();
      if (res.authenticated) {
        await onRefreshPlatforms(true);
      } else {
        if (loginPollRef.current) window.clearInterval(loginPollRef.current);
        let tries = 0;
        loginPollRef.current = window.setInterval(() => {
          tries += 1;
          void onRefreshPlatforms(true);
          if (tries >= 20 && loginPollRef.current) {
            window.clearInterval(loginPollRef.current);
            loginPollRef.current = null;
          }
        }, 4500);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : '登录触发失败';
      setLoginGuide(msg);
      onNotify(msg, 'error');
    } finally {
      setLoginBusy('');
    }
  };

  const addSshMachine = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sshAlias.trim() || sshBusy) return;
    setSshBusy(true);
    try {
      await apiRequest('/api/compute/ssh', { body: { alias: sshAlias.trim() } });
      setSshAlias('');
      setSshModalOpen(false);
      await onRefreshState();
      onNotify('已检测显卡并接入 SSH 机器');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : 'SSH 机器检测失败', 'error');
    } finally {
      setSshBusy(false);
    }
  };

  const removeSsh = async (id: string, alias: string) => {
    if (!window.confirm(`确认移除 SSH 机器「${alias}」吗？`)) return;
    try {
      await apiRequest(`/api/compute/ssh/${encodeURIComponent(id)}`, { method: 'DELETE' });
      await onRefreshState();
      onNotify(`已移除 ${alias}`);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '移除失败', 'error');
    }
  };

  const saveLocalSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingLocal(true);
    try {
      await apiRequest('/api/compute/local', { body: localForm });
      await onRefreshState();
      setLocalModalOpen(false);
      onNotify('已保存本机引擎配置并完成扫描');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : '保存失败', 'error');
    } finally {
      setSavingLocal(false);
    }
  };

  return (
    <div className="mx-auto max-w-[1060px] space-y-6">
      <div className="flex flex-wrap items-center justify-end gap-2">
          <button
            type="button"
            onClick={togglePause}
            title={
              state.status_probes_paused
                ? '恢复后台定时查询云端平台的登录状态、运行状态与剩余配额'
                : '暂停后台定时查询云平台状态与剩余配额（仅用本机显卡或节省网络请求时可开启）'
            }
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2E5EA] bg-white px-3 py-2 text-[12.5px] font-medium text-[#3F434D] transition hover:bg-neutral-50"
          >
            {state.status_probes_paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
            {state.status_probes_paused ? '恢复云探测' : '暂停云探测'}
          </button>
          <button
            type="button"
            disabled={refreshingPlatforms}
            onClick={() => void onRefreshPlatforms(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2E5EA] bg-white px-3 py-2 text-[12.5px] font-medium text-[#111113] transition hover:bg-neutral-50 disabled:opacity-40"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshingPlatforms ? 'animate-spin' : ''}`} />
            刷新状态
          </button>
          <button
            type="button"
            onClick={() => {
              setSyncExported(null);
              setPairInfo(null);
              setSyncModalOpen(true);
            }}
            title="将本机登录态加密同步到无头 Linux / Meta Muse 容器，或生成 5 分钟配对码"
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2E5EA] bg-white px-3 py-2 text-[12.5px] font-medium text-[#3F434D] transition hover:bg-neutral-50"
          >
            <KeyRound className="h-3.5 w-3.5" />
            跨设备同步
          </button>
          <button
            type="button"
            onClick={() => setSshModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3.5 py-2 text-[12.5px] font-medium text-white transition hover:bg-neutral-800"
          >
            <Plus className="h-4 w-4" />
            添加 SSH 机器
          </button>
      </div>

      {/* Persistent inline login guide banner when waiting for browser login */}
      {loginGuide && (
        <div className="flex items-center justify-between gap-3 rounded-xl border border-[#DCDFE5] bg-white px-4 py-3 text-[12.5px] text-[#111113] shadow-xs">
          <span>{loginGuide}</span>
          <button
            type="button"
            onClick={() => setLoginGuide('')}
            className="shrink-0 text-[#8A8F98] hover:text-[#111113]"
            aria-label="关闭提示"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Section 1: Local & Own SSH Machines */}
      <section className="space-y-3">
        <h2 className="text-[12px] font-medium uppercase tracking-wider text-[#646873]">
          本机与自有机器
        </h2>
        <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-2">
          {/* Local GPU Card */}
          <article className="rounded-xl border border-[#E6E8EC] bg-white p-4 shadow-[0_1px_2px_rgba(0,0,0,0.03)]">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#F4F5F6] text-[#111113]">
                  <Cpu className="h-4 w-4" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <h3 className="text-[14px] font-semibold text-[#111113]">本机 GPU</h3>
                    <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10.5px] font-medium text-emerald-700">
                      本机免费
                    </span>
                  </div>
                  <p className="text-[12px] text-[#646873]">Ollama / llama.cpp 直连推理，零网络延迟</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setLocalForm(state.local.settings);
                  setLocalModalOpen(true);
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] px-2.5 py-1 text-[12px] font-medium text-[#3F434D] hover:bg-neutral-50"
              >
                <Settings2 className="h-3.5 w-3.5" />
                配置
              </button>
            </div>

            <div className="mt-3.5 space-y-2">
              <div className="flex flex-wrap gap-1.5">
                {local?.gpus?.length ? (
                  local.gpus.map((g) => (
                    <span
                      key={g.uuid}
                      className="inline-flex items-center gap-1.5 rounded-md bg-[#F4F5F6] px-2 py-1 text-[11.5px] text-[#111113]"
                    >
                      <span className="font-medium">{g.name}</span>
                      {g.total_mib > 0 && (
                        <span className="font-mono text-[#646873]">
                          {g.unified_memory && g.unified_total_mib
                            ? `统一内存 ${Math.round(g.unified_total_mib / 1024)}G (Metal ${(g.total_mib / 1024).toFixed(1).replace(/\.0$/, '')}G)`
                            : `${Math.round(g.total_mib / 1024)}G`}
                        </span>
                      )}
                    </span>
                  ))
                ) : (
                  <span className="text-[12px] text-[#8A8F98]">未检测到独立显卡（可使用 CPU 模式）</span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2 pt-1 text-[12px]">
                <div className="rounded-lg border border-[#EFEFF2] bg-[#FAFAFA] px-3 py-2">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-[#3F434D]">Ollama</span>
                    <span
                      className={`inline-flex items-center gap-1 text-[11px] font-medium ${
                        local?.ollama?.running ? 'text-emerald-700' : 'text-[#8A8F98]'
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          local?.ollama?.running ? 'bg-emerald-500' : 'bg-neutral-300'
                        }`}
                      />
                      {local?.ollama?.running ? '运行中' : '未启动'}
                    </span>
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-[#646873]">
                    {local?.ollama?.running
                      ? `${local.ollama.models.length} 个已拉取模型`
                      : local?.ollama?.url || '127.0.0.1:11434'}
                  </p>
                </div>

                <div className="rounded-lg border border-[#EFEFF2] bg-[#FAFAFA] px-3 py-2">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-[#3F434D]">llama.cpp</span>
                    <span
                      className={`inline-flex items-center gap-1 text-[11px] font-medium ${
                        local?.llama?.running || local?.llama?.binary ? 'text-emerald-700' : 'text-[#8A8F98]'
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          local?.llama?.running || local?.llama?.binary ? 'bg-emerald-500' : 'bg-neutral-300'
                        }`}
                      />
                      {local?.llama?.running ? '服务在线' : local?.llama?.binary ? '已就绪' : '未配置'}
                    </span>
                  </div>
                  <p className="mt-1 truncate font-mono text-[11px] text-[#646873]">
                    {local?.llama?.binary ? 'llama-server 可用' : local?.llama?.url || '可在配置中指定路径'}
                  </p>
                </div>
              </div>
            </div>
          </article>

          {/* SSH Machines */}
          {state.release.machines.map((m) => (
            <article
              key={m.id}
              className="flex flex-col justify-between rounded-xl border border-[#E6E8EC] bg-white p-4 shadow-[0_1px_2px_rgba(0,0,0,0.03)]"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#F4F5F6] text-[#111113]">
                      <HardDrive className="h-4 w-4" />
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <h3 className="font-mono text-[13.5px] font-semibold text-[#111113]">{m.alias}</h3>
                        <span className="rounded bg-[#F4F5F6] px-1.5 py-0.5 text-[10.5px] font-medium text-[#4A4E5A]">
                          自有主机
                        </span>
                      </div>
                      <p className="text-[12px] text-[#646873]">
                        SSH Linux · 磁盘空闲 <span className="font-mono">{m.disk_gib} GB</span>
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void removeSsh(m.id, m.alias)}
                    className="rounded-lg p-1.5 text-[#8A8F98] hover:bg-rose-50 hover:text-rose-600"
                    title="移除机器"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
                <div className="mt-3 space-y-1.5">
                  {m.devices.map((g) => (
                    <div
                      key={g.uuid}
                      className="flex items-center justify-between rounded-lg border border-[#EFEFF2] bg-[#FAFAFA] px-3 py-1.5 text-[12px]"
                    >
                      <span className="font-medium text-[#111113]">
                        GPU {g.index} · {g.name}
                      </span>
                      <span className="font-mono text-[11.5px] text-[#646873]">
                        {Math.round(g.free / 1024)}/{Math.round(g.total / 1024)} GB
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </article>
          ))}
        </div>
      </section>

      {/* Section 2: Cloud GPU Providers */}
      <section className="space-y-3">
        {(() => {
          const isCloudReady = (p: (typeof cloudProviders)[number]) => {
            const snap = p.id === 'colab-a100' ? platforms['colab-a100'] || platforms['colab-t4'] : platforms[p.id];
            return snap?.login === 'ready' || snap?.login === 'expired';
          };
          const readyClouds = cloudProviders.filter(isCloudReady);
          const unconfiguredClouds = cloudProviders.filter((p) => !isCloudReady(p));
          const starterIds = new Set(['modelscope-nvidia', 'colab-a100', 'radeon']);
          const primaryClouds =
            readyClouds.length > 0
              ? readyClouds
              : cloudProviders.filter((p) => starterIds.has(p.id));
          const secondaryClouds =
            readyClouds.length > 0
              ? unconfiguredClouds
              : cloudProviders.filter((p) => !starterIds.has(p.id));
          const displayedClouds = showMoreClouds ? [...primaryClouds, ...secondaryClouds] : primaryClouds;
          return (
            <>
        <div className="flex items-center justify-between">
          <h2 className="text-[12px] font-medium uppercase tracking-wider text-[#646873]">
            {readyClouds.length > 0
              ? `已连接云算力 (${readyClouds.length})`
              : `推荐入门云算力 (${primaryClouds.length})`}
          </h2>
          <div className="flex items-center gap-3">
            {state.status_probes_paused && (
              <span className="text-[11.5px] text-amber-700">云端状态自动探测已暂停</span>
            )}
            {secondaryClouds.length > 0 && (
              <button
                type="button"
                onClick={() => setShowMoreClouds((v) => !v)}
                className="inline-flex items-center gap-1 text-[12px] font-medium text-[#646873] hover:text-[#111113]"
              >
                {showMoreClouds ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                {showMoreClouds ? '收起未配置平台' : `更多可选云平台 (${secondaryClouds.length})`}
              </button>
            )}
          </div>
        </div>
        <div className="grid grid-cols-1 gap-3.5 md:grid-cols-2 lg:grid-cols-3">
          {displayedClouds.map((p) => {
            const isColabPool = p.id === 'colab-a100';
            const snap = isColabPool ? platforms['colab-a100'] || platforms['colab-t4'] : platforms[p.id];
            const accounts = snap?.accounts || [];
            const anyColabRunning =
              isColabPool &&
              (snap?.runtime === 'running' ||
                platforms['colab-t4']?.runtime === 'running' ||
                accounts.some((a) => a.running));
            const effectiveRuntime = anyColabRunning ? 'running' : snap?.runtime;
            const loginInfo = LOGIN_LABELS[snap?.login || ''] || { text: '状态未知', tone: 'muted' as const };
            const runtimeText =
              RUNTIME_LABELS[effectiveRuntime || ''] || (state.status_probes_paused ? '已暂停探测' : '待刷新');
            const hourlyRate = typeof snap?.quota?.hourly === 'number' ? snap.quota.hourly : null;
            const quotaUnitLabel =
              snap?.quota?.unit === 'hours'
                ? '小时'
                : snap?.quota?.unit === 'credits'
                  ? '积分'
                  : snap?.quota?.unit || '';
            const quotaText = snap?.quota
              ? `剩余 ${Number(snap.quota.remaining).toFixed(1)} ${quotaUnitLabel}`
              : snap?.unlimited_credits
                ? '无限积分'
                : p.cost;
            const poolStatus = p.id === 'radeon' ? snap?.pool_status : null;
            const poolState = String(poolStatus?.state || '').toLowerCase();
            const poolFitCount = typeof poolStatus?.fit_count === 'number' ? poolStatus.fit_count : null;
            const disabledAccounts = new Set(state.colab_settings?.disabled_accounts || []);
            const readyCount = accounts.filter((a) => a.login === 'ready').length;
            const candidateGpus = KNOWN_COLAB_GPUS.filter((g) => !colabForm.gpu_order.includes(g));

            return (
              <article
                key={p.id}
                className="relative flex flex-col justify-between rounded-xl border border-[#E6E8EC] bg-white p-4 shadow-[0_1px_2px_rgba(0,0,0,0.03)]"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <Cloud className="h-4 w-4 shrink-0 text-[#646873]" />
                      <h3 className="truncate text-[13.5px] font-semibold text-[#111113]" title={isColabPool ? 'Google Colab 多账号池' : p.name}>
                        {isColabPool ? 'Colab 多账号池' : p.name}
                      </h3>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <span className="font-mono text-[11.5px] font-medium text-[#646873] tabular-nums">
                        {isColabPool ? '96G / 15G' : `${p.vram_gib}G`}
                      </span>
                      {isColabPool && (
                        <div className="relative" ref={colabPopoverRef}>
                          <button
                            type="button"
                            onClick={() => void openColabPopover()}
                            className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11px] font-medium transition-colors ${
                              colabPopoverOpen
                                ? 'border-[#111113] bg-[#111113] text-white'
                                : 'border-[#E2E5EA] bg-white text-[#4A4E5A] hover:border-[#111113] hover:text-[#111113]'
                            }`}
                            title="配置 Colab 自定义抢卡顺序、保活与安全阀"
                          >
                            <Settings2 className="h-3 w-3" />
                            策略
                          </button>

                          {colabPopoverOpen && (
                            <div className="absolute right-0 top-7 z-40 w-[320px] rounded-xl border border-[#DCDFE5] bg-white p-3.5 shadow-xl space-y-3">
                              <div className="flex items-center justify-between border-b border-[#F2F3F5] pb-2">
                                <span className="text-[12px] font-semibold text-[#111113]">Colab 调度与安全阀</span>
                                <button
                                  type="button"
                                  onClick={() => setColabPopoverOpen(false)}
                                  className="text-[#8A8F98] hover:text-[#111113]"
                                >
                                  <X className="h-3.5 w-3.5" />
                                </button>
                              </div>

                              {loadingColab ? (
                                <div className="py-4 text-center text-[11.5px] text-[#8A8F98]">加载策略中…</div>
                              ) : (
                                <>
                                  <div className="space-y-2">
                                    <div className="flex items-center justify-between text-[11px] text-[#646873]">
                                      <span className="font-medium text-[#3F434D]">自定义抢卡顺序</span>
                                      <span>调序 / 增删</span>
                                    </div>
                                    <div className="flex flex-wrap items-center gap-1">
                                      {colabForm.gpu_order.map((gpu, idx) => (
                                        <span
                                          key={gpu}
                                          className="inline-flex items-center gap-0.5 rounded-md border border-[#DCDFE5] bg-[#FAFAFA] px-1.5 py-0.5 font-mono text-[11px] text-[#111113]"
                                        >
                                          <button
                                            type="button"
                                            disabled={idx === 0}
                                            onClick={() => moveColabGpu(idx, -1)}
                                            className="text-[#8A8F98] hover:text-[#111113] disabled:opacity-25"
                                            aria-label={`前移 ${gpu}`}
                                          >
                                            <ArrowLeft className="h-2.5 w-2.5" />
                                          </button>
                                          <span className="px-0.5 font-semibold">{gpu}</span>
                                          <button
                                            type="button"
                                            disabled={idx === colabForm.gpu_order.length - 1}
                                            onClick={() => moveColabGpu(idx, 1)}
                                            className="text-[#8A8F98] hover:text-[#111113] disabled:opacity-25"
                                            aria-label={`后移 ${gpu}`}
                                          >
                                            <ArrowRight className="h-2.5 w-2.5" />
                                          </button>
                                          {colabForm.gpu_order.length > 1 && (
                                            <button
                                              type="button"
                                              onClick={() => removeColabGpu(gpu)}
                                              className="ml-0.5 text-[#9CA0AB] hover:text-rose-600"
                                              aria-label={`移除 ${gpu}`}
                                              title={`从抢卡列表移除 ${gpu}`}
                                            >
                                              <X className="h-2.5 w-2.5" />
                                            </button>
                                          )}
                                        </span>
                                      ))}
                                    </div>

                                    {candidateGpus.length > 0 && (
                                      <div className="flex flex-wrap items-center gap-1 text-[10.5px]">
                                        <span className="text-[#8A8F98]">可添加：</span>
                                        {candidateGpus.map((gpu) => (
                                          <button
                                            key={gpu}
                                            type="button"
                                            onClick={() => addColabGpu(gpu)}
                                            className="rounded border border-dashed border-[#CFD4DC] bg-white px-1.5 py-0.5 font-mono text-[#4A4E5A] transition-colors hover:border-[#111113] hover:text-[#111113]"
                                          >
                                            + {gpu}
                                          </button>
                                        ))}
                                      </div>
                                    )}

                                    <div className="flex items-center gap-1.5">
                                      <input
                                        type="text"
                                        value={customGpuInput}
                                        onChange={(e) => setCustomGpuInput(e.target.value)}
                                        onKeyDown={(e) => {
                                          if (e.key === 'Enter') {
                                            e.preventDefault();
                                            if (customGpuInput.trim()) addColabGpu(customGpuInput);
                                          }
                                        }}
                                        placeholder="自定义新卡型（如 B200）"
                                        className="min-w-0 flex-1 rounded-md border border-[#DCDFE5] px-2 py-1 font-mono text-[11px] text-[#111113] outline-none placeholder:font-sans placeholder:text-[#9CA0AB] focus:border-[#111113]"
                                      />
                                      <button
                                        type="button"
                                        disabled={!customGpuInput.trim()}
                                        onClick={() => addColabGpu(customGpuInput)}
                                        className="rounded-md border border-[#DCDFE5] bg-[#FAFAFA] px-2 py-1 text-[11px] font-medium text-[#111113] hover:border-[#111113] disabled:opacity-35"
                                      >
                                        添加
                                      </button>
                                    </div>
                                  </div>

                                  <div className="space-y-2 border-t border-[#F2F3F5] pt-2.5 text-[11.5px]">
                                    <label className="flex cursor-pointer items-center justify-between gap-2">
                                      <span className="text-[#3F434D]">双层保活心跳</span>
                                      <input
                                        type="checkbox"
                                        checked={colabForm.keepalive_enabled}
                                        onChange={(e) =>
                                          setColabForm((prev) => ({ ...prev, keepalive_enabled: e.target.checked }))
                                        }
                                        className="accent-[#111113]"
                                      />
                                    </label>

                                    <div className="flex items-center justify-between gap-2">
                                      <span className="text-[#3F434D]">无请求空闲释卡</span>
                                      <div className="inline-flex rounded-md border border-[#E2E5EA] bg-[#FAFAFA] p-0.5">
                                        {IDLE_RELEASE_PRESETS.map((opt) => (
                                          <button
                                            key={opt.sec}
                                            type="button"
                                            onClick={() =>
                                              setColabForm((prev) => ({ ...prev, idle_release_sec: opt.sec }))
                                            }
                                            className={`rounded px-1.5 py-0.5 font-mono text-[10.5px] transition-colors ${
                                              colabForm.idle_release_sec === opt.sec
                                                ? 'bg-[#111113] text-white'
                                                : 'text-[#646873] hover:text-[#111113]'
                                            }`}
                                          >
                                            {opt.label}
                                          </button>
                                        ))}
                                      </div>
                                    </div>

                                    <div className="flex items-center justify-between gap-2">
                                      <span className="text-[#3F434D]">余额熔断底线 (CU)</span>
                                      <input
                                        type="number"
                                        min={0}
                                        max={500}
                                        step={0.5}
                                        value={colabForm.min_ccu_floor}
                                        onChange={(e) =>
                                          setColabForm((prev) => ({
                                            ...prev,
                                            min_ccu_floor: Math.max(0, Number(e.target.value) || 0),
                                          }))
                                        }
                                        className="w-16 rounded-md border border-[#DCDFE5] px-2 py-0.5 text-right font-mono text-[11px] text-[#111113] outline-none focus:border-[#111113]"
                                      />
                                    </div>

                                    <label className="flex cursor-pointer items-center justify-between gap-2">
                                      <span className="text-[#3F434D]">停机自动释放 GPU 停扣费</span>
                                      <input
                                        type="checkbox"
                                        checked={colabForm.release_on_stop}
                                        onChange={(e) =>
                                          setColabForm((prev) => ({ ...prev, release_on_stop: e.target.checked }))
                                        }
                                        className="accent-[#111113]"
                                      />
                                    </label>

                                    <label className="flex cursor-pointer items-center justify-between gap-2">
                                      <span className="text-[#3F434D]">Google Drive SHA256 缓存</span>
                                      <input
                                        type="checkbox"
                                        checked={colabForm.drive_cache}
                                        onChange={(e) =>
                                          setColabForm((prev) => ({ ...prev, drive_cache: e.target.checked }))
                                        }
                                        className="accent-[#111113]"
                                      />
                                    </label>
                                  </div>

                                  <div className="flex justify-end gap-1.5 border-t border-[#F2F3F5] pt-2.5">
                                    <button
                                      type="button"
                                      onClick={() => setColabPopoverOpen(false)}
                                      className="rounded-md border border-[#E2E5EA] px-2.5 py-1 text-[11.5px] text-[#4A4E5A] hover:bg-neutral-50"
                                    >
                                      取消
                                    </button>
                                    <button
                                      type="button"
                                      disabled={savingColab}
                                      onClick={() => void saveColabSettings()}
                                      className="rounded-md bg-[#111113] px-3 py-1 text-[11.5px] font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
                                    >
                                      {savingColab ? '保存中…' : '保存'}
                                    </button>
                                  </div>
                                </>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>

                  <p className="mt-1.5 text-[12px] leading-relaxed text-[#646873]">
                    {isColabPool
                      ? '免费号自动跑 T4 15G，付费 Pro/Ultra 号按自定义卡序调度高显存并支持多账号并行。'
                      : p.note}
                  </p>

                  <div className="mt-3 flex flex-wrap items-center gap-1.5">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10.5px] font-medium ${
                        isColabPool
                          ? 'bg-amber-50 text-amber-800'
                          : 'bg-sky-50 text-sky-700'
                      }`}
                    >
                      {isColabPool ? '免费T4 + 按CU' : '免费配额'}
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        loginInfo.tone === 'ok'
                          ? 'bg-emerald-50 text-emerald-700'
                          : loginInfo.tone === 'warn'
                            ? 'bg-rose-50 text-rose-700'
                            : 'bg-[#F4F5F6] text-[#646873]'
                      }`}
                    >
                      {isColabPool && accounts.length > 0
                        ? `已登录 ${readyCount}/${accounts.length}`
                        : snap?.auth_mode === 'rcc' && loginInfo.tone === 'ok'
                          ? '已登录 · RCC'
                          : snap?.auth_mode === 'token' && loginInfo.tone === 'ok'
                            ? '已登录 · Token'
                            : loginInfo.text}
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        effectiveRuntime === 'running'
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-[#F4F5F6] text-[#646873]'
                      }`}
                      title={effectiveRuntime === 'running' ? '云端 GPU 实例已开机，可快速拉起或复用模型服务' : undefined}
                    >
                      {runtimeText}
                    </span>
                    {poolStatus && effectiveRuntime !== 'running' && (
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10.5px] font-medium tabular-nums ${
                          poolState === 'full'
                            ? 'bg-rose-50 text-rose-700'
                            : poolState === 'tight'
                              ? 'bg-amber-50 text-amber-800'
                              : poolState === 'available'
                                ? 'bg-emerald-50 text-emerald-700'
                                : 'bg-[#F4F5F6] text-[#646873]'
                        }`}
                        title={
                          poolState === 'full'
                            ? '当前 Radeon GPU 资源池已满；部署时 AetherHub 会自动加入官方队列并在掉队/满员时持续重排，直到抢到卡或手动取消'
                            : poolState === 'available'
                              ? '当前资源池有空位，部署时将自动免手点开机'
                              : undefined
                        }
                      >
                        {poolState === 'full'
                          ? `池已满${poolFitCount !== null ? ` (${poolFitCount})` : ''}`
                          : poolState === 'tight'
                            ? `余量紧张${poolFitCount !== null ? ` (${poolFitCount})` : ''}`
                            : poolState === 'available'
                              ? `空位${poolFitCount !== null ? ` ${poolFitCount}` : ''}`
                              : '余量未知'}
                      </span>
                    )}
                    {hourlyRate !== null && hourlyRate > 0 && (
                      <span className="rounded-full bg-amber-50 px-2 py-0.5 font-mono text-[10.5px] font-medium text-amber-800 tabular-nums">
                        {hourlyRate.toFixed(2)} {snap?.quota?.unit === 'credits' ? '积分/h' : 'CU/h'}
                      </span>
                    )}
                  </div>

                  <div className="mt-2.5 flex items-center justify-between text-[11.5px] text-[#8A8F98] tabular-nums">
                    <span className="font-mono text-[#4A4E5A]">
                      {quotaText}
                      {hourlyRate !== null && hourlyRate === 0 && snap?.quota?.unit === 'CU' ? ' · 0 CU/h' : ''}
                    </span>
                    <span>{snap?.checked_at ? formatRelativeTime(snap.checked_at) : ''}</span>
                  </div>

                  {isColabPool && accounts.length > 0 && (
                    <div className="mt-2.5 divide-y divide-[#F2F3F5] border-t border-[#F2F3F5] pt-1.5">
                      {accounts.map((acc) => {
                        const isEnabled = acc.enabled !== false && !disabledAccounts.has(acc.id);
                        const isFree = acc.tier === 'free' || (acc.login === 'ready' && acc.balance !== null && acc.balance < 0.5);
                        return (
                          <div
                            key={acc.id}
                            className="group flex items-center justify-between gap-2 py-1 text-[11px] tabular-nums"
                          >
                            <div className="flex min-w-0 items-center gap-1.5">
                              <span
                                className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                  acc.login === 'expired'
                                    ? 'bg-rose-400'
                                    : !isEnabled
                                      ? 'bg-neutral-300'
                                      : acc.running
                                        ? 'bg-emerald-500'
                                        : 'bg-neutral-400'
                                }`}
                              />
                              <span
                                className={`truncate font-mono ${
                                  isEnabled ? 'text-[#3F434D]' : 'text-[#9CA0AB] line-through'
                                }`}
                              >
                                {acc.label}
                              </span>
                              {acc.accelerators.length > 0 ? (
                                <span className="rounded bg-emerald-50 px-1 font-mono text-[10px] font-medium text-emerald-700">
                                  {acc.accelerators.join('/')}
                                </span>
                              ) : isFree ? (
                                <span className="rounded bg-[#F4F5F6] px-1 text-[10px] text-[#646873]">免费T4</span>
                              ) : acc.plan === 'pro_plus' ? (
                                <span
                                  className="rounded bg-indigo-50 px-1 font-mono text-[10px] font-medium text-indigo-700"
                                  title={acc.eligible_gpus?.length ? `支持卡型：${acc.eligible_gpus.join(' / ')}` : undefined}
                                >
                                  Pro+
                                </span>
                              ) : acc.plan === 'pro' ? (
                                <span
                                  className="rounded bg-sky-50 px-1 font-mono text-[10px] font-medium text-sky-700"
                                  title={acc.eligible_gpus?.length ? `支持卡型：${acc.eligible_gpus.join(' / ')}` : undefined}
                                >
                                  Pro
                                </span>
                              ) : null}
                            </div>

                            <div className="flex shrink-0 items-center gap-1.5">
                              {acc.login === 'expired' ? (
                                <button
                                  type="button"
                                  onClick={() => openColabAuthModal(acc.label, true)}
                                  className="rounded border border-rose-200 bg-rose-50 px-1.5 py-0.5 text-[10.5px] font-medium text-rose-700 transition-colors hover:bg-rose-100"
                                >
                                  重新授权
                                </button>
                              ) : (
                                <>
                                  <span className="font-mono text-[#4A4E5A]">
                                    {acc.balance !== null ? (
                                      <>
                                        {acc.balance.toFixed(1)} CU
                                        {acc.hourly !== null && acc.hourly > 0 && (
                                          <span className="ml-1 text-amber-700">· {acc.hourly.toFixed(2)}/h</span>
                                        )}
                                      </>
                                    ) : (
                                      <span className="font-sans text-[#8A8F98]">未知</span>
                                    )}
                                  </span>
                                  <button
                                    type="button"
                                    disabled={togglingAcc === acc.id}
                                    onClick={() => void toggleColabAccountEnabled(acc.id, isEnabled)}
                                    className={`rounded px-1 py-0.5 text-[10px] font-medium transition-colors ${
                                      isEnabled
                                        ? 'text-[#8A8F98] hover:bg-[#F4F5F6] hover:text-[#111113]'
                                        : 'bg-amber-50 text-amber-800 hover:bg-amber-100'
                                    }`}
                                    title={isEnabled ? '暂停此账号参与自动调度' : '恢复此账号参与自动调度'}
                                  >
                                    {isEnabled ? '暂停' : '已暂停'}
                                  </button>
                                </>
                              )}
                              <button
                                type="button"
                                disabled={togglingAcc === acc.id}
                                onClick={() => void removeColabAccount(acc.id, acc.label)}
                                className="rounded p-0.5 text-[#B5BAC4] opacity-70 transition-colors hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
                                title={`移除 ${acc.label}`}
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                <div className="mt-4 flex items-center gap-2 border-t border-[#F2F3F5] pt-3">
                  {isColabPool && (
                    <button
                      type="button"
                      onClick={() => openColabAuthModal('', false)}
                      className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1 text-[12px] font-medium text-[#111113] transition-colors hover:border-[#111113]"
                    >
                      <Plus className="h-3.5 w-3.5" />
                      添加账号
                    </button>
                  )}
                  {(p.id === 'modelscope-nvidia' || p.id === 'modelscope-amd') && (
                    <>
                      <button
                        type="button"
                        onClick={() => {
                          setMsTokenText('');
                          setMsTokenModalOpen(true);
                        }}
                        className={`rounded-lg border px-2.5 py-1 text-[12px] font-medium transition-colors ${
                          snap?.login === 'ready'
                            ? 'border-[#E6E8EC] bg-[#FAFAFA] text-[#4A4E5A] hover:border-[#111113] hover:text-[#111113]'
                            : 'border-[#111113] bg-[#111113] text-white hover:bg-neutral-800'
                        }`}
                        title="推荐：粘贴魔搭官方 Access Token（免 F12、免滑块、过期自动续登）"
                      >
                        {snap?.login === 'ready' ? 'Token 续授' : 'Token 登录'}
                      </button>
                      <button
                        type="button"
                        disabled={loginBusy === 'modelscope'}
                        onClick={() => void triggerLogin('modelscope')}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113] disabled:opacity-45"
                        title="桌面内置窗口登录"
                      >
                        {loginBusy === 'modelscope' ? '验证中…' : '窗口登录'}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setCookieModalProvider('modelscope');
                          setCookieText('');
                        }}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113]"
                        title="备用：手动粘贴浏览器 Cookie 完成登录"
                      >
                        Cookie
                      </button>
                    </>
                  )}
                  {p.id === 'kaggle' && (
                    <button
                      type="button"
                      disabled={loginBusy === 'kaggle'}
                      onClick={() => void triggerLogin('kaggle')}
                      className={`rounded-lg border px-2.5 py-1 text-[12px] font-medium transition-colors disabled:opacity-45 ${
                        snap?.login === 'ready'
                          ? 'border-[#E6E8EC] bg-[#FAFAFA] text-[#4A4E5A] hover:border-[#111113] hover:text-[#111113]'
                          : 'border-[#111113] bg-[#111113] text-white hover:bg-neutral-800'
                      }`}
                    >
                      {loginBusy === 'kaggle' ? '启动中…' : snap?.login === 'ready' ? '重新登录' : '登录'}
                    </button>
                  )}
                  {p.id === 'radeon' && (
                    <>
                      <button
                        type="button"
                        onClick={() => void startRadeonRccAuth()}
                        className={`rounded-lg border px-2.5 py-1 text-[12px] font-medium transition-colors ${
                          snap?.login === 'ready'
                            ? 'border-[#E6E8EC] bg-[#FAFAFA] text-[#4A4E5A] hover:border-[#111113] hover:text-[#111113]'
                            : 'border-[#111113] bg-[#111113] text-white hover:bg-neutral-800'
                        }`}
                        title="推荐：通过 AMD 官方一次性链接授权（免 Cookie、支持手机/无头 Linux 跨设备确认）"
                      >
                        {snap?.login === 'ready' ? 'RCC 重授' : '官方链接授权'}
                      </button>
                      <button
                        type="button"
                        disabled={loginBusy === 'radeon'}
                        onClick={() => void triggerLogin('radeon')}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113] disabled:opacity-45"
                        title="使用桌面内置窗口登录 Radeon Cloud"
                      >
                        {loginBusy === 'radeon' ? '检查中…' : '窗口登录'}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setCookieModalProvider('radeon');
                          setCookieText('');
                        }}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113]"
                        title="备用：手动粘贴浏览器 Cookie 完成登录"
                      >
                        Cookie
                      </button>
                    </>
                  )}
                  {p.url && (
                    <button
                      type="button"
                      onClick={() => openExternalUrl(p.url)}
                      className="ml-auto inline-flex items-center gap-1 text-[12px] text-[#646873] hover:text-[#111113]"
                    >
                      控制台
                      <ExternalLink className="h-3 w-3" />
                    </button>
                  )}
                </div>
              </article>
            );
          })}
        </div>
            </>
          );
        })()}
      </section>

      {/* Add / Re-authorize Google Colab Account Modal */}
      {colabAuthOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]"
          onClick={() => setColabAuthOpen(false)}
        >
          <form
            onSubmit={completeColabOAuth}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] rounded-2xl border border-[#E6E8EC] bg-white p-6 shadow-2xl space-y-4"
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-[#111113]" />
                <h3 className="text-[15px] font-semibold text-[#111113]">
                  {colabAuthLocked ? `重新授权 Colab 账号 · ${colabAuthLabel}` : '添加 Google Colab 账号'}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setColabAuthOpen(false)}
                className="text-[#646873] hover:text-[#111113]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3">
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">本地账号代号（仅保存在本机）</label>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    required
                    disabled={colabAuthLocked || Boolean(colabAuthUrl)}
                    value={colabAuthLabel}
                    onChange={(e) => setColabAuthLabel(e.target.value)}
                    placeholder="如 account4 或 free-t4-1"
                    className="min-w-0 flex-1 rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113] disabled:bg-[#FAFAFA] disabled:text-[#646873]"
                  />
                  <button
                    type="button"
                    disabled={!colabAuthLabel.trim() || colabAuthBusy === 'start'}
                    onClick={() => void startColabOAuth()}
                    className="shrink-0 rounded-lg bg-[#111113] px-3.5 py-2 text-[12px] font-medium text-white transition-colors hover:bg-neutral-800 disabled:opacity-40"
                  >
                    {colabAuthBusy === 'start' ? '生成中…' : colabAuthUrl ? '重新生成' : '生成授权链接'}
                  </button>
                </div>
                <p className="text-[11.5px] text-[#646873]">
                  免费与付费 Google 账号均可加入：免费号自动优先跑 T4，付费 Pro/Ultra 号按余额择优并行调度。
                </p>
              </div>

              {colabAuthUrl && (
                <div className="space-y-3 rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-3.5">
                  <div className="space-y-1.5">
                    <div className="text-[12px] font-medium text-[#111113]">第 1 步：在目标 Google 账号浏览器中同意授权</div>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => openExternalUrl(colabAuthUrl)}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                      >
                        打开 Google 授权页
                        <ExternalLink className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          if (await copyToClipboard(colabAuthUrl)) {
                            setCopiedAuthUrl(true);
                            onNotify('已复制授权链接，可粘贴到其他 Chrome 配置文件或无痕窗口');
                            setTimeout(() => setCopiedAuthUrl(false), 1800);
                          }
                        }}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111113] hover:border-[#111113]"
                      >
                        {copiedAuthUrl ? (
                          <Check className="h-3.5 w-3.5 text-emerald-600" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                        {copiedAuthUrl ? '已复制链接' : '复制链接（切多账号窗口）'}
                      </button>
                    </div>
                  </div>

                  <div className="space-y-1.5 border-t border-[#ECEEF2] pt-2.5">
                    <label className="text-[12px] font-medium text-[#111113]">第 2 步：粘贴 Google 页面返回的授权码</label>
                    <input
                      type="text"
                      required
                      autoFocus
                      value={colabAuthCode}
                      onChange={(e) => setColabAuthCode(e.target.value)}
                      placeholder="粘贴 4/0A... 开头的完整授权码"
                      className="w-full rounded-lg border border-[#DCDFE5] bg-white px-3 py-2 font-mono text-[12px] outline-none focus:border-[#111113]"
                    />
                  </div>
                </div>
              )}
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setColabAuthOpen(false)}
                className="rounded-lg border border-[#E2E5EA] px-3.5 py-2 text-[12.5px] font-medium text-[#4A4E5A]"
              >
                取消
              </button>
              <button
                type="submit"
                disabled={!colabAuthUrl || !colabAuthCode.trim() || colabAuthBusy === 'complete'}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {colabAuthBusy === 'complete' ? '正在绑定…' : '完成绑定'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Add SSH Machine Modal */}
      {sshModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]"
          onClick={() => setSshModalOpen(false)}
        >
          <form
            onSubmit={addSshMachine}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[440px] rounded-2xl border border-[#E6E8EC] bg-white p-6 shadow-2xl space-y-4"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-[15px] font-semibold text-[#111113]">添加自有 NVIDIA SSH 机器</h3>
              <button type="button" onClick={() => setSshModalOpen(false)} className="text-[#646873] hover:text-[#111113]">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[12px] font-medium text-[#3F434D]">SSH 主机名或 ~/.ssh/config 别名</label>
              <input
                type="text"
                required
                autoFocus
                value={sshAlias}
                onChange={(e) => setSshAlias(e.target.value)}
                placeholder="例如 ubuntu@192.168.1.50 或 gpu-box"
                className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[13px] outline-none focus:border-[#111113]"
              />
              <p className="text-[11.5px] text-[#646873]">
                使用本机 OpenSSH 密钥免密连接，自动识别显卡型号、显存与磁盘空间。
              </p>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setSshModalOpen(false)}
                className="rounded-lg border border-[#E2E5EA] px-3.5 py-2 text-[12.5px] font-medium text-[#4A4E5A]"
              >
                取消
              </button>
              <button
                type="submit"
                disabled={sshBusy || !sshAlias.trim()}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {sshBusy ? '正在检测…' : '检测显卡并接入'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Local Runtime Settings Modal */}
      {localModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]"
          onClick={() => setLocalModalOpen(false)}
        >
          <form
            onSubmit={saveLocalSettings}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] rounded-2xl border border-[#E6E8EC] bg-white p-6 shadow-2xl space-y-4"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-[15px] font-semibold text-[#111113]">本机推理引擎设置</h3>
              <button type="button" onClick={() => setLocalModalOpen(false)} className="text-[#646873] hover:text-[#111113]">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-3">
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">优先引擎</label>
                <select
                  value={localForm.engine}
                  onChange={(e) => setLocalForm({ ...localForm, engine: e.target.value as LocalRuntimeSettings['engine'] })}
                  className="w-full rounded-lg border border-[#DCDFE5] bg-white px-3 py-2 text-[13px] outline-none focus:border-[#111113]"
                >
                  <option value="auto">自动选择（优先运行中的 Ollama）</option>
                  <option value="ollama">Ollama</option>
                  <option value="llama.cpp">llama-server (llama.cpp)</option>
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">本机 Ollama 地址</label>
                <input
                  type="text"
                  value={localForm.ollama_url}
                  onChange={(e) => setLocalForm({ ...localForm, ollama_url: e.target.value })}
                  placeholder="http://127.0.0.1:11434"
                  className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113]"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">llama-server 可执行文件路径（可选）</label>
                <input
                  type="text"
                  value={localForm.llama_server_path}
                  onChange={(e) => setLocalForm({ ...localForm, llama_server_path: e.target.value })}
                  placeholder="留空自动搜索 PATH，或填入 llama-server 完整路径"
                  className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113]"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">已有本机 OpenAI 兼容服务地址（可选）</label>
                <input
                  type="text"
                  value={localForm.llama_url}
                  onChange={(e) => setLocalForm({ ...localForm, llama_url: e.target.value })}
                  placeholder="例如 http://127.0.0.1:8080"
                  className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113]"
                />
              </div>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setLocalModalOpen(false)}
                className="rounded-lg border border-[#E2E5EA] px-3.5 py-2 text-[12.5px] font-medium text-[#4A4E5A]"
              >
                取消
              </button>
              <button
                type="submit"
                disabled={savingLocal}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {savingLocal ? '正在保存…' : '保存并扫描'}
              </button>
            </div>
          </form>
        </div>
      )}
      {/* ModelScope Official Access Token Login Modal */}
      {msTokenModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]"
          onClick={() => !msTokenBusy && setMsTokenModalOpen(false)}
        >
          <form
            onClick={(e) => e.stopPropagation()}
            onSubmit={async (e) => {
              e.preventDefault();
              if (!msTokenText.trim() || msTokenBusy) return;
              setMsTokenBusy(true);
              try {
                const res = await apiRequest<{ authenticated?: boolean; message?: string }>(
                  '/api/compute/login/modelscope',
                  { body: { access_token: msTokenText.trim() } },
                );
                onNotify(res.message || '魔搭官方 Token 登录成功（已开启过期自动续登）');
                setMsTokenModalOpen(false);
                setMsTokenText('');
                await onRefreshPlatforms(true);
                await onRefreshState();
              } catch (err) {
                onNotify((err as Error).message, 'error');
              } finally {
                setMsTokenBusy(false);
              }
            }}
            className="w-full max-w-[460px] space-y-4 rounded-2xl border border-[#E2E5EA] bg-white p-6 shadow-2xl"
          >
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-[#111113]" />
                <h3 className="text-[15px] font-semibold text-[#111113]">魔搭 ModelScope · 官方 Token 登录</h3>
              </div>
              <button
                type="button"
                disabled={msTokenBusy}
                onClick={() => setMsTokenModalOpen(false)}
                className="text-[#646873] hover:text-[#111113]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-[12.5px] leading-relaxed text-[#646873]">
              免 F12 抓 Cookie、免滑块验证：使用魔搭官方访问令牌自动换取 Notebook 会话并本地安全保存，会话过期时自动无感续登（同时覆盖 NVIDIA 24G 与 AMD 192G）。
            </p>
            <div className="flex items-center justify-between rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] px-3.5 py-2.5 text-[12px]">
              <span className="text-[#3F434D]">第 1 步：前往魔搭访问令牌页复制令牌</span>
              <button
                type="button"
                onClick={() => openExternalUrl('https://modelscope.cn/my/access/token')}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCDFE5] bg-white px-2.5 py-1 text-[11.5px] font-medium text-[#111113] hover:border-[#111113]"
              >
                打开令牌页
                <ExternalLink className="h-3 w-3" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[12px] font-medium text-[#3F434D]">第 2 步：粘贴魔搭访问令牌 (Access Token)</label>
              <input
                type="password"
                required
                autoFocus
                value={msTokenText}
                onChange={(e) => setMsTokenText(e.target.value)}
                placeholder="粘贴 ms-... 或魔搭访问令牌"
                className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113]"
              />
            </div>
            <div className="flex items-center justify-between gap-2 pt-1">
              <button
                type="button"
                disabled={msTokenBusy}
                onClick={() => {
                  setMsTokenModalOpen(false);
                  void startRemoteBrowserLogin('modelscope');
                }}
                className="text-[11.5px] text-[#646873] hover:text-[#111113] underline underline-offset-2"
              >
                改用远程登录窗
              </button>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={msTokenBusy}
                  onClick={() => setMsTokenModalOpen(false)}
                  className="rounded-lg border border-[#E2E5EA] px-3.5 py-2 text-[12.5px] font-medium text-[#4A4E5A]"
                >
                  取消
                </button>
                <button
                  type="submit"
                  disabled={msTokenBusy || !msTokenText.trim()}
                  className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
                >
                  {msTokenBusy ? '正在验证并登录…' : '验证并保存'}
                </button>
              </div>
            </div>
          </form>
        </div>
      )}

      {/* Headless Linux / Meta Muse Cookie Import Modal */}
      {cookieModalProvider && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[1px]"
          onClick={() => !cookieBusy && setCookieModalProvider(null)}
        >
          <form
            onClick={(e) => e.stopPropagation()}
            onSubmit={async (e) => {
              e.preventDefault();
              if (!cookieText.trim()) return;
              setCookieBusy(true);
              try {
                const res = await apiRequest<{ authenticated?: boolean; message?: string }>(
                  `/api/compute/login/${cookieModalProvider}`,
                  { body: { cookie_header: cookieText.trim() } },
                );
                onNotify(res.message || 'Cookie 导入成功');
                setCookieModalProvider(null);
                setCookieText('');
                await onRefreshPlatforms(true);
                await onRefreshState();
              } catch (err) {
                onNotify((err as Error).message, 'error');
              } finally {
                setCookieBusy(false);
              }
            }}
            className="w-full max-w-[460px] space-y-4 rounded-2xl border border-[#E2E5EA] bg-white p-5 shadow-xl"
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <h3 className="text-[15px] font-semibold text-[#111113]">
                  {cookieModalProvider === 'modelscope' ? '魔搭 ModelScope' : 'AMD Radeon Cloud'} · 无头 Cookie 导入
                </h3>
                <p className="mt-0.5 text-[12px] text-[#646873]">
                  适用于 Linux 服务器、Docker 与 Meta Muse 无图形界面环境；粘贴后会立即核验并加密/0600 本地保存。
                </p>
              </div>
              <button
                type="button"
                disabled={cookieBusy}
                onClick={() => setCookieModalProvider(null)}
                className="rounded-lg p-1 text-[#8A8F98] hover:bg-neutral-100 hover:text-[#111113]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[12px] font-medium text-[#3F434D]">
                粘贴浏览器请求头中的 Cookie 字符串或 Cookie JSON 数组
              </label>
              <textarea
                rows={4}
                value={cookieText}
                onChange={(e) => setCookieText(e.target.value)}
                placeholder={
                  cookieModalProvider === 'modelscope'
                    ? '例如：m_session_id=...; csrf_token=...（在 DevTools Network 任意请求头复制 Cookie）'
                    : '例如：__Host-oneclick-china-production=...; sso_access_token_prod=...'
                }
                className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12px] outline-none focus:border-[#111113]"
              />
            </div>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                disabled={cookieBusy}
                onClick={() => setCookieModalProvider(null)}
                className="rounded-lg border border-[#E2E5EA] px-3.5 py-2 text-[12.5px] font-medium text-[#4A4E5A]"
              >
                取消
              </button>
              <button
                type="submit"
                disabled={cookieBusy || !cookieText.trim()}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {cookieBusy ? '核验中…' : '验证并保存'}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* AMD Radeon Cloud Official RCC Device-Link Authorization Modal */}
      {rccModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]"
          onClick={() => {
            stopRccPolling();
            setRccModalOpen(false);
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] space-y-4 rounded-2xl border border-[#E6E8EC] bg-white p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-[#111113]" />
                <h3 className="text-[15px] font-semibold text-[#111113]">Radeon Cloud 官方链接授权 (RCC)</h3>
              </div>
              <button
                type="button"
                onClick={() => {
                  stopRccPolling();
                  setRccModalOpen(false);
                }}
                className="text-[#646873] hover:text-[#111113]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-[12.5px] leading-relaxed text-[#646873]">
              使用 AMD 官方一次性设备授权通道，无需提取浏览器 Cookie，在任意电脑或手机浏览器确认即可自动接入（支持无头 Linux / Meta Muse）。
            </p>
            {rccUrl && (
              <div className="space-y-2.5 rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-3.5">
                <div className="truncate font-mono text-[11.5px] text-[#3F434D]" title={rccUrl}>
                  {rccUrl}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => openExternalUrl(rccUrl)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                  >
                    打开 AMD 授权页
                    <ExternalLink className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      if (await copyToClipboard(rccUrl)) {
                        setCopiedRccUrl(true);
                        onNotify('已复制一次性授权链接，可发送到手机或其他浏览器确认');
                        setTimeout(() => setCopiedRccUrl(false), 1800);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111113] hover:border-[#111113]"
                  >
                    {copiedRccUrl ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                    {copiedRccUrl ? '已复制' : '复制授权链接'}
                  </button>
                </div>
              </div>
            )}
            <div className="flex items-center justify-between gap-2 text-[12px] text-[#646873]">
              <span className="inline-flex items-center gap-1.5">
                {rccTxId && <RefreshCw className="h-3.5 w-3.5 animate-spin text-emerald-600" />}
                {rccStatusText}
              </span>
            </div>
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                disabled={rccBusy}
                onClick={() => void startRadeonRccAuth()}
                className="rounded-lg border border-[#E2E5EA] px-3 py-1.5 text-[12px] font-medium text-[#4A4E5A] hover:bg-neutral-50"
              >
                重新生成链接
              </button>
              <button
                type="button"
                onClick={() => {
                  stopRccPolling();
                  setRccModalOpen(false);
                }}
                className="rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white"
              >
                关闭
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Headless Playwright Remote Browser Login Modal */}
      {rbModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]"
          onClick={() => void closeRemoteBrowserModal(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] space-y-4 rounded-2xl border border-[#E6E8EC] bg-white p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <KeyRound className="h-4 w-4 text-[#111113]" />
                <h3 className="text-[15px] font-semibold text-[#111113]">
                  {rbProvider === 'modelscope' ? '魔搭 ModelScope' : 'Radeon Cloud'} · 一次性远程登录窗
                </h3>
              </div>
              <button
                type="button"
                onClick={() => void closeRemoteBrowserModal(false)}
                className="text-[#646873] hover:text-[#111113]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <p className="text-[12.5px] leading-relaxed text-[#646873]">
              免 F12 抓 Cookie、免桌面客户端：点击下方一次性安全链接即可在手机或任意浏览器中扫码/输验证码登录，登录完成后自动加密保存并销毁临时浏览器与隧道。
            </p>
            {rbUrl && (
              <div className="space-y-2.5 rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-3.5">
                <div className="truncate font-mono text-[11.5px] text-[#3F434D]" title={rbUrl}>
                  {rbUrl}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => openExternalUrl(rbUrl)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                  >
                    打开一次性登录窗
                    <ExternalLink className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      if (await copyToClipboard(rbUrl)) {
                        setCopiedRbUrl(true);
                        onNotify('已复制一次性登录链接，可在手机或其他浏览器打开');
                        setTimeout(() => setCopiedRbUrl(false), 1800);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111113] hover:border-[#111113]"
                  >
                    {copiedRbUrl ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                    {copiedRbUrl ? '已复制' : '复制登录链接'}
                  </button>
                </div>
              </div>
            )}
            <div className="flex items-center gap-1.5 text-[12px] text-[#646873]">
              {(rbBusy || rbUrl) && <RefreshCw className="h-3.5 w-3.5 shrink-0 animate-spin text-emerald-600" />}
              <span>{rbStatusText}</span>
            </div>
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => void closeRemoteBrowserModal(true)}
                className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-1.5 text-[12px] font-medium text-rose-700 hover:bg-rose-100"
              >
                取消并销毁会话
              </button>
              <button
                type="button"
                onClick={() => void closeRemoteBrowserModal(false)}
                className="rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white"
              >
                后台等待
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Cross-Device Encrypted Sync (.ahauth) & 5-Min Pairing Code Modal */}
      {syncModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/25 p-4 backdrop-blur-[2px]"
          onClick={() => !syncBusy && setSyncModalOpen(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[500px] space-y-4 rounded-2xl border border-[#E6E8EC] bg-white p-6 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <div>
                <h3 className="text-[15px] font-semibold text-[#111113]">跨设备加密同步 (桌面端 ⇄ 无头 Linux / Meta Muse)</h3>
                <p className="mt-0.5 text-[12px] text-[#646873]">
                  零 F12 抓 Cookie：通过一次性口令加密的 .ahauth 文件或 5 分钟配对码同步已登录平台。
                </p>
              </div>
              <button
                type="button"
                disabled={syncBusy}
                onClick={() => setSyncModalOpen(false)}
                className="text-[#646873] hover:text-[#111113]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex rounded-lg border border-[#E6E8EC] bg-[#FAFAFA] p-1 text-[12px] font-medium">
              <button
                type="button"
                onClick={() => setSyncTab('export')}
                className={`flex-1 rounded-md py-1.5 transition ${
                  syncTab === 'export' ? 'bg-white text-[#111113] shadow-xs' : 'text-[#646873] hover:text-[#111113]'
                }`}
              >
                导出给无头端 (.ahauth)
              </button>
              <button
                type="button"
                onClick={() => setSyncTab('import')}
                className={`flex-1 rounded-md py-1.5 transition ${
                  syncTab === 'import' ? 'bg-white text-[#111113] shadow-xs' : 'text-[#646873] hover:text-[#111113]'
                }`}
              >
                导入 / 生成配对码
              </button>
            </div>

            {syncTab === 'export' ? (
              <div className="space-y-3">
                <div className="flex flex-wrap gap-3 text-[12.5px] text-[#3F434D]">
                  {[
                    { id: 'modelscope', label: '魔搭 ModelScope' },
                    { id: 'radeon', label: 'Radeon Cloud' },
                    { id: 'kaggle', label: 'Kaggle' },
                  ].map((item) => {
                    const checked = syncProviders.includes(item.id);
                    return (
                      <label key={item.id} className="inline-flex cursor-pointer items-center gap-1.5">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => {
                            setSyncProviders((prev) =>
                              e.target.checked ? [...prev, item.id] : prev.filter((x) => x !== item.id),
                            );
                          }}
                          className="accent-[#111113]"
                        />
                        {item.label}
                      </label>
                    );
                  })}
                </div>
                <button
                  type="button"
                  disabled={syncBusy || syncProviders.length === 0}
                  onClick={() => void generateSyncExport()}
                  className="w-full rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
                >
                  {syncBusy ? '正在加密打包…' : '生成加密同步包 (.ahauth · 15 分钟有效)'}
                </button>
                {syncExported && (
                  <div className="space-y-2.5 rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-3.5 text-[12px]">
                    <div className="flex items-center justify-between">
                      <span className="text-[#646873]">一次性解密口令</span>
                      <div className="flex items-center gap-2">
                        <span className="rounded bg-white px-2 py-0.5 font-mono text-[13.5px] font-semibold tracking-wider text-[#111113] border border-[#DCDFE5]">
                          {syncExported.passcode}
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            if (await copyToClipboard(syncExported.passcode)) onNotify('已复制一次性口令');
                          }}
                          className="rounded border border-[#DCDFE5] bg-white px-2 py-0.5 text-[11.5px] hover:border-[#111113]"
                        >
                          复制
                        </button>
                      </div>
                    </div>
                    <div className="text-[11.5px] text-[#646873]">
                      已包含：{syncExported.included.join(', ')}（PBKDF2 + HMAC-SHA256 加密，不含明文）
                    </div>
                    <div className="flex flex-wrap gap-2 pt-1">
                      <button
                        type="button"
                        onClick={downloadSyncBundleFile}
                        className="rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                      >
                        下载 aetherhub-sync.ahauth
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          const cmd = `aetherhub sync-import aetherhub-sync.ahauth --passcode ${syncExported.passcode}`;
                          if (await copyToClipboard(cmd)) onNotify('已复制无头端导入命令');
                        }}
                        className="rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111113] hover:border-[#111113]"
                      >
                        复制无头端导入命令
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-4">
                <form onSubmit={submitSyncImport} className="space-y-2.5">
                  <div className="space-y-1">
                    <label className="text-[12px] font-medium text-[#3F434D]">粘贴 .ahauth 文件内容</label>
                    <textarea
                      rows={3}
                      value={syncImportText}
                      onChange={(e) => setSyncImportText(e.target.value)}
                      placeholder='{"format":"aetherhub-auth-sync-v1",...}'
                      className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[11.5px] outline-none focus:border-[#111113]"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={syncImportCode}
                      onChange={(e) => setSyncImportCode(e.target.value)}
                      placeholder="一次性口令 XXXX-XXXX"
                      className="min-w-0 flex-1 rounded-lg border border-[#DCDFE5] px-3 py-1.5 font-mono text-[12.5px] outline-none focus:border-[#111113]"
                    />
                    <button
                      type="submit"
                      disabled={syncBusy || !syncImportText.trim() || !syncImportCode.trim()}
                      className="rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white disabled:opacity-40"
                    >
                      解密并导入
                    </button>
                  </div>
                </form>
                <div className="border-t border-[#EFEFF2] pt-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[12px] font-medium text-[#3F434D]">或者：生成 5 分钟在线配对码（接收 PC 推送）</span>
                    <button
                      type="button"
                      disabled={syncBusy}
                      onClick={() => void startPairingCode()}
                      className="rounded-lg border border-[#DCDFE5] bg-white px-2.5 py-1 text-[11.5px] font-medium text-[#111113] hover:border-[#111113]"
                    >
                      生成配对码
                    </button>
                  </div>
                  {pairInfo && (
                    <div className="rounded-lg border border-[#E6E8EC] bg-[#FAFAFA] p-2.5 text-[11.5px] space-y-1">
                      <div className="flex items-center justify-between font-mono">
                        <span className="text-[#111113] font-semibold">
                          {pairInfo.pair_id}:{pairInfo.code}
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            const cmd = `aetherhub pair --remote-url ${window.location.origin} --push ${pairInfo.pair_id}:${pairInfo.code}`;
                            if (await copyToClipboard(cmd)) onNotify('已复制 PC 推送命令');
                          }}
                          className="rounded border border-[#DCDFE5] bg-white px-2 py-0.5 text-[11px] hover:border-[#111113]"
                        >
                          复制推送命令
                        </button>
                      </div>
                      <p className="text-[#646873]">在已登录的桌面电脑执行该命令即可自动加密同步，{pairInfo.expires_in} 秒内单次有效。</p>
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
