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
import { useI18n } from '../lib/i18n';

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
  { label: 'Off', labelZh: '关闭', sec: 0 },
];

interface ComputeViewProps {
  state: AppState;
  platforms: Record<string, PlatformStatus>;
  refreshingPlatforms: boolean;
  onRefreshPlatforms: (force?: boolean) => Promise<void>;
  onRefreshState: () => Promise<void>;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

const LOGIN_LABELS: Record<string, { en: string; zh: string; tone: 'ok' | 'warn' | 'muted' }> = {
  ready: { en: 'Signed In', zh: '已登录', tone: 'ok' },
  expired: { en: 'Expired', zh: '登录过期', tone: 'warn' },
  unconfigured: { en: 'Not Connected', zh: '未配置', tone: 'muted' },
};

const RUNTIME_LABELS: Record<string, { en: string; zh: string }> = {
  running: { en: 'GPU Warm', zh: '云卡待命' },
  starting: { en: 'Starting', zh: '启动中' },
  stopped: { en: 'Stopped', zh: '已关机' },
  not_running: { en: 'Idle', zh: '未启动' },
  failed: { en: 'Last Boot Failed', zh: '上次启动失败' },
};

export function ComputeView({
  state,
  platforms,
  refreshingPlatforms,
  onRefreshPlatforms,
  onRefreshState,
  onNotify,
}: ComputeViewProps) {
  const { isZh, tx, tProvider, tProviderCost, tProviderNote } = useI18n();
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
    setRbStatusText(
      tx(
        'Starting one-time remote login browser and tunnel (first run prepares Chromium automatically)…',
        '正在启动一次性安全远程登录浏览器与临时隧道（首次运行将自动准备 Chromium）…',
      ),
    );
    try {
      const res = await apiRequest<{
        ok?: boolean;
        status?: string;
        login_url?: string;
        message?: string;
      }>('/api/compute/auth/remote-browser/start', { body: { provider, tunnel: true, ttl_sec: 300 } });
      if (res.login_url) {
        setRbUrl(res.login_url);
        setRbStatusText(
          tx(
            'Open the one-time link in any browser to sign in. Credentials are saved automatically and the browser self-destructs once complete…',
            '请在任意浏览器打开下方一次性链接扫码/输入验证码，登录完成后自动保存并销毁…',
          ),
        );
      } else {
        setRbStatusText(res.message || tx('Remote login window did not return a URL. Please retry.', '远程登录窗未返回链接，请重试。'));
      }
      rbPollRef.current = window.setInterval(async () => {
        try {
          const st = await apiRequest<{ status?: string; authenticated?: boolean; message?: string }>(
            '/api/compute/auth/remote-browser/status',
          );
          if (st.authenticated || st.status === 'authorized') {
            stopRemoteBrowserPolling();
            setRbModalOpen(false);
            onNotify(
              st.message || tx('Remote login succeeded; credentials saved and temporary browser closed.', '远程登录成功，已安全保存登录态并销毁临时浏览器'),
            );
            await onRefreshPlatforms(true);
            await onRefreshState();
          } else if (st.status && !['waiting', 'starting'].includes(st.status)) {
            stopRemoteBrowserPolling();
            setRbStatusText(st.message || tx(`Session ended (${st.status})`, `会话已结束（${st.status}）`));
          }
        } catch {
          // transient glitch
        }
      }, 2200);
    } catch (err) {
      const msg = err instanceof Error ? err.message : tx('Failed to start remote login window', '启动远程登录窗失败');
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
    setRccStatusText(tx('Requesting one-time official authorization link from AMD Radeon Cloud…', '正在向 AMD Radeon Cloud 请求一次性官方授权链接…'));
    try {
      const res = await apiRequest<{
        transaction_id: string;
        verification_url: string;
        interval?: number;
        message?: string;
      }>('/api/compute/radeon/rcc/start', { body: { site: 'china' } });
      setRccTxId(res.transaction_id);
      setRccUrl(res.verification_url);
      setRccStatusText(
        tx(
          'Open the authorization link in your browser and confirm. AetherHub is watching for completion…',
          '请在浏览器打开授权链接并点击确认，AetherHub 正在自动监听授权完成…',
        ),
      );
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
            onNotify(pr.message || tx('Radeon Cloud official RCC authorized (cookie-free)', 'Radeon Cloud 官方 RCC 授权成功（免 Cookie）'));
            await onRefreshPlatforms(true);
            await onRefreshState();
          } else if (pr.status && pr.status !== 'pending') {
            stopRccPolling();
            setRccStatusText(
              pr.message || tx(`Authorization ended (${pr.status}). You can generate a new link.`, `授权结束（${pr.status}），可重新生成链接。`),
            );
          }
        } catch {
          // transient poll glitch
        }
      }, pollMs);
    } catch (err) {
      const msg = err instanceof Error ? err.message : tx('Failed to start official link authorization', '发起官方链接授权失败');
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
      onNotify(tx(`Encrypted sync bundle generated (${res.included.join(', ')})`, `已生成加密同步包（含 ${res.included.join(', ')}）`));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to export encrypted sync bundle', '导出加密同步包失败'), 'error');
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
      onNotify(res.message || tx('Encrypted sync bundle imported', '加密同步导入成功'));
      setSyncModalOpen(false);
      setSyncImportText('');
      setSyncImportCode('');
      await onRefreshPlatforms(true);
      await onRefreshState();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to decrypt or import bundle', '同步包解密或导入失败'), 'error');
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
      onNotify(tx('Generated 5-minute one-time pairing code', '已生成 5 分钟一次性配对码'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to generate pairing code', '生成配对码失败'), 'error');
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
      onNotify(tx('GPU codes only allow letters, numbers, or underscores (e.g. G4, A100, T4, B200)', '卡型代号仅支持字母、数字或下划线（如 G4、A100、T4、B200）'), 'error');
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
      onNotify(tx('Saved Colab scheduling & keepalive policy', '已保存 Colab 调度与保活策略'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to save Colab policy', '保存 Colab 策略失败'), 'error');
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
      onNotify(
        currentlyEnabled
          ? tx('Paused account from auto-scheduling', '已暂停该账号参与自动调度')
          : tx('Resumed account for auto-scheduling', '已恢复该账号参与自动调度'),
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to toggle account status', '切换账号状态失败'), 'error');
    } finally {
      setTogglingAcc('');
    }
  };

  const removeColabAccount = async (accountId: string, label: string) => {
    if (
      !window.confirm(
        tx(
          `Remove local credentials for Colab account "${label}"? Your Google account itself will not be affected.`,
          `确认移除 Colab 账号「${label}」的本地授权凭据吗？不会影响 Google 云端账号本身。`,
        ),
      )
    ) {
      return;
    }
    setTogglingAcc(accountId);
    try {
      await apiRequest(`/api/compute/colab/accounts/${encodeURIComponent(accountId)}`, { method: 'DELETE' });
      await onRefreshState();
      void onRefreshPlatforms(true);
      onNotify(tx(`Removed Colab account: ${label}`, `已移除 Colab 账号：${label}`));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to remove account', '移除账号失败'), 'error');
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
      onNotify(tx('Generated Google auth link. Open or copy it into the target browser profile to sign in.', '已生成 Google 授权链接，请打开或复制至对应浏览器配置文件完成登录'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to generate authorization link', '生成授权链接失败'), 'error');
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
      onNotify(tx(`Authorized Colab account "${res.label}". Refreshing CU balance…`, `已完成 Colab 账号「${res.label}」授权，正在刷新余额…`));
      await onRefreshState();
      void onRefreshPlatforms(true);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to bind Colab account', '完成账号绑定失败'), 'error');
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
      onNotify(next ? tx('Paused automatic cloud status probing', '已暂停云端自动状态探测') : tx('Resumed cloud status probing', '已恢复云端状态探测'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Toggle failed', '切换失败'), 'error');
    }
  };

  const triggerLogin = async (provider: 'modelscope' | 'kaggle' | 'radeon') => {
    setLoginBusy(provider);
    try {
      const res = await apiRequest<{ message: string; authenticated?: boolean }>(
        `/api/compute/login/${provider}`,
        { body: {} },
      );
      setLoginGuide(
        res.authenticated
          ? ''
          : tx(
              `${res.message} (Checking login automatically in the background and refreshing once ready)`,
              `${res.message}（正在后台自动检测登录结果，完成后会自动刷新）`,
            ),
      );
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
      const msg = err instanceof Error ? err.message : tx('Failed to launch login', '登录触发失败');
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
      onNotify(tx('Detected GPUs and connected SSH host', '已检测显卡并接入 SSH 机器'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('SSH host probe failed', 'SSH 机器检测失败'), 'error');
    } finally {
      setSshBusy(false);
    }
  };

  const removeSsh = async (id: string, alias: string) => {
    if (!window.confirm(tx(`Remove SSH host "${alias}"?`, `确认移除 SSH 机器「${alias}」吗？`))) return;
    try {
      await apiRequest(`/api/compute/ssh/${encodeURIComponent(id)}`, { method: 'DELETE' });
      await onRefreshState();
      onNotify(tx(`Removed ${alias}`, `已移除 ${alias}`));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Remove failed', '移除失败'), 'error');
    }
  };

  const saveLocalSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    setSavingLocal(true);
    try {
      await apiRequest('/api/compute/local', { body: localForm });
      await onRefreshState();
      setLocalModalOpen(false);
      onNotify(tx('Saved local engine settings and completed scan', '已保存本机引擎配置并完成扫描'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Save failed', '保存失败'), 'error');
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
                ? tx('Resume periodic background polling for cloud login, runtime, and quota status', '恢复后台定时查询云端平台的登录状态、运行状态与剩余配额')
                : tx('Pause background cloud polling (useful for local-only mode or saving network requests)', '暂停后台定时查询云平台状态与剩余配额（仅用本机显卡或节省网络请求时可开启）')
            }
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2E5EA] bg-white px-3 py-2 text-[12.5px] font-medium text-[#3F434D] transition hover:bg-neutral-50"
          >
            {state.status_probes_paused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
            {state.status_probes_paused ? tx('Resume Probes', '恢复云探测') : tx('Pause Probes', '暂停云探测')}
          </button>
          <button
            type="button"
            disabled={refreshingPlatforms}
            onClick={() => void onRefreshPlatforms(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2E5EA] bg-white px-3 py-2 text-[12.5px] font-medium text-[#111113] transition hover:bg-neutral-50 disabled:opacity-40"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshingPlatforms ? 'animate-spin' : ''}`} />
            {tx('Refresh', '刷新状态')}
          </button>
          <button
            type="button"
            onClick={() => {
              setSyncExported(null);
              setPairInfo(null);
              setSyncModalOpen(true);
            }}
            title={tx('Encrypt and sync logged-in sessions to headless Linux / Meta Muse, or generate a 5-min pairing code', '将本机登录态加密同步到无头 Linux / Meta Muse 容器，或生成 5 分钟配对码')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#E2E5EA] bg-white px-3 py-2 text-[12.5px] font-medium text-[#3F434D] transition hover:bg-neutral-50"
          >
            <KeyRound className="h-3.5 w-3.5" />
            {tx('Sync Devices', '跨设备同步')}
          </button>
          <button
            type="button"
            onClick={() => setSshModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3.5 py-2 text-[12.5px] font-medium text-white transition hover:bg-neutral-800"
          >
            <Plus className="h-4 w-4" />
            {tx('Add SSH Host', '添加 SSH 机器')}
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
            aria-label={tx('Dismiss notice', '关闭提示')}
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Section 1: Local & Own SSH Machines */}
      <section className="space-y-3">
        <h2 className="text-[12px] font-medium uppercase tracking-wider text-[#646873]">
          {tx('Local & Self-Hosted', '本机与自有机器')}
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
                    <h3 className="text-[14px] font-semibold text-[#111113]">{tx('Local GPU', '本机 GPU')}</h3>
                    <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10.5px] font-medium text-emerald-700">
                      {tx('Local Free', '本机免费')}
                    </span>
                  </div>
                  <p className="text-[12px] text-[#646873]">{tx('Direct Ollama / llama.cpp inference with zero network latency', 'Ollama / llama.cpp 直连推理，零网络延迟')}</p>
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
                {tx('Configure', '配置')}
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
                            ? tx(
                                `Unified ${Math.round(g.unified_total_mib / 1024)}G (Metal ${(g.total_mib / 1024).toFixed(1).replace(/\.0$/, '')}G)`,
                                `统一内存 ${Math.round(g.unified_total_mib / 1024)}G (Metal ${(g.total_mib / 1024).toFixed(1).replace(/\.0$/, '')}G)`,
                              )
                            : `${Math.round(g.total_mib / 1024)}G`}
                        </span>
                      )}
                    </span>
                  ))
                ) : (
                  <span className="text-[12px] text-[#8A8F98]">{tx('No discrete GPU detected (CPU mode available)', '未检测到独立显卡（可使用 CPU 模式）')}</span>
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
                      {local?.ollama?.running ? tx('Running', '运行中') : tx('Stopped', '未启动')}
                    </span>
                  </div>
                  <p className="mt-1 font-mono text-[11px] text-[#646873]">
                    {local?.ollama?.running
                      ? tx(`${local.ollama.models.length} pulled models`, `${local.ollama.models.length} 个已拉取模型`)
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
                      {local?.llama?.running
                        ? tx('Online', '服务在线')
                        : local?.llama?.binary
                          ? tx('Ready', '已就绪')
                          : tx('Not Set', '未配置')}
                    </span>
                  </div>
                  <p className="mt-1 truncate font-mono text-[11px] text-[#646873]">
                    {local?.llama?.binary
                      ? tx('llama-server detected', 'llama-server 可用')
                      : local?.llama?.url || tx('Set path in Configure', '可在配置中指定路径')}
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
                          {tx('Self-Hosted', '自有主机')}
                        </span>
                      </div>
                      <p className="text-[12px] text-[#646873]">
                        SSH Linux · {tx('Disk free', '磁盘空闲')} <span className="font-mono">{m.disk_gib} GB</span>
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void removeSsh(m.id, m.alias)}
                    className="rounded-lg p-1.5 text-[#8A8F98] hover:bg-rose-50 hover:text-rose-600"
                    title={tx('Remove host', '移除机器')}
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
              ? tx(`Connected Cloud GPUs (${readyClouds.length})`, `已连接云算力 (${readyClouds.length})`)
              : tx(`Starter Cloud GPUs (${primaryClouds.length})`, `推荐入门云算力 (${primaryClouds.length})`)}
          </h2>
          <div className="flex items-center gap-3">
            {state.status_probes_paused && (
              <span className="text-[11.5px] text-amber-700">{tx('Auto cloud probing paused', '云端状态自动探测已暂停')}</span>
            )}
            {secondaryClouds.length > 0 && (
              <button
                type="button"
                onClick={() => setShowMoreClouds((v) => !v)}
                className="inline-flex items-center gap-1 text-[12px] font-medium text-[#646873] hover:text-[#111113]"
              >
                {showMoreClouds ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
                {showMoreClouds
                  ? tx('Hide unconfigured providers', '收起未配置平台')
                  : tx(`More cloud providers (${secondaryClouds.length})`, `更多可选云平台 (${secondaryClouds.length})`)}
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
            const loginEntry = LOGIN_LABELS[snap?.login || ''];
            const loginInfo = loginEntry
              ? { text: isZh ? loginEntry.zh : loginEntry.en, tone: loginEntry.tone }
              : { text: tx('Unknown', '状态未知'), tone: 'muted' as const };
            const runtimeEntry = RUNTIME_LABELS[effectiveRuntime || ''];
            const runtimeText = runtimeEntry
              ? isZh
                ? runtimeEntry.zh
                : runtimeEntry.en
              : state.status_probes_paused
                ? tx('Probes Paused', '已暂停探测')
                : tx('Pending', '待刷新');
            const hourlyRate = typeof snap?.quota?.hourly === 'number' ? snap.quota.hourly : null;
            const quotaUnitLabel =
              snap?.quota?.unit === 'hours'
                ? tx('h', '小时')
                : snap?.quota?.unit === 'credits'
                  ? tx('credits', '积分')
                  : snap?.quota?.unit || '';
            const quotaText = snap?.quota
              ? tx(
                  `${Number(snap.quota.remaining).toFixed(1)} ${quotaUnitLabel} left`,
                  `剩余 ${Number(snap.quota.remaining).toFixed(1)} ${quotaUnitLabel}`,
                )
              : snap?.unlimited_credits
                ? tx('Unlimited credits', '无限积分')
                : tProviderCost(p.id, p.cost);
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
                      <h3
                        className="truncate text-[13.5px] font-semibold text-[#111113]"
                        title={isColabPool ? tx('Google Colab Multi-Account Pool', 'Google Colab 多账号池') : tProvider(p.id, p.name)}
                      >
                        {isColabPool ? tx('Colab Account Pool', 'Colab 多账号池') : tProvider(p.id, p.name)}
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
                            title={tx('Configure Colab GPU fallback order, keepalive, and CU safety valves', '配置 Colab 自定义抢卡顺序、保活与安全阀')}
                          >
                            <Settings2 className="h-3 w-3" />
                            {tx('Policy', '策略')}
                          </button>

                          {colabPopoverOpen && (
                            <div className="absolute right-0 top-7 z-40 w-[320px] rounded-xl border border-[#DCDFE5] bg-white p-3.5 shadow-xl space-y-3">
                              <div className="flex items-center justify-between border-b border-[#F2F3F5] pb-2">
                                <span className="text-[12px] font-semibold text-[#111113]">{tx('Colab Scheduling & Safety', 'Colab 调度与安全阀')}</span>
                                <button
                                  type="button"
                                  onClick={() => setColabPopoverOpen(false)}
                                  className="text-[#8A8F98] hover:text-[#111113]"
                                >
                                  <X className="h-3.5 w-3.5" />
                                </button>
                              </div>

                              {loadingColab ? (
                                <div className="py-4 text-center text-[11.5px] text-[#8A8F98]">{tx('Loading policy…', '加载策略中…')}</div>
                              ) : (
                                <>
                                  <div className="space-y-2">
                                    <div className="flex items-center justify-between text-[11px] text-[#646873]">
                                      <span className="font-medium text-[#3F434D]">{tx('GPU Priority Order', '自定义抢卡顺序')}</span>
                                      <span>{tx('Reorder / Edit', '调序 / 增删')}</span>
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
                                            aria-label={tx(`Move ${gpu} earlier`, `前移 ${gpu}`)}
                                          >
                                            <ArrowLeft className="h-2.5 w-2.5" />
                                          </button>
                                          <span className="px-0.5 font-semibold">{gpu}</span>
                                          <button
                                            type="button"
                                            disabled={idx === colabForm.gpu_order.length - 1}
                                            onClick={() => moveColabGpu(idx, 1)}
                                            className="text-[#8A8F98] hover:text-[#111113] disabled:opacity-25"
                                            aria-label={tx(`Move ${gpu} later`, `后移 ${gpu}`)}
                                          >
                                            <ArrowRight className="h-2.5 w-2.5" />
                                          </button>
                                          {colabForm.gpu_order.length > 1 && (
                                            <button
                                              type="button"
                                              onClick={() => removeColabGpu(gpu)}
                                              className="ml-0.5 text-[#9CA0AB] hover:text-rose-600"
                                              aria-label={tx(`Remove ${gpu}`, `移除 ${gpu}`)}
                                              title={tx(`Remove ${gpu} from priority list`, `从抢卡列表移除 ${gpu}`)}
                                            >
                                              <X className="h-2.5 w-2.5" />
                                            </button>
                                          )}
                                        </span>
                                      ))}
                                    </div>

                                    {candidateGpus.length > 0 && (
                                      <div className="flex flex-wrap items-center gap-1 text-[10.5px]">
                                        <span className="text-[#8A8F98]">{tx('Add:', '可添加：')}</span>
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
                                        placeholder={tx('Custom GPU code (e.g. B200)', '自定义新卡型（如 B200）')}
                                        className="min-w-0 flex-1 rounded-md border border-[#DCDFE5] px-2 py-1 font-mono text-[11px] text-[#111113] outline-none placeholder:font-sans placeholder:text-[#9CA0AB] focus:border-[#111113]"
                                      />
                                      <button
                                        type="button"
                                        disabled={!customGpuInput.trim()}
                                        onClick={() => addColabGpu(customGpuInput)}
                                        className="rounded-md border border-[#DCDFE5] bg-[#FAFAFA] px-2 py-1 text-[11px] font-medium text-[#111113] hover:border-[#111113] disabled:opacity-35"
                                      >
                                        {tx('Add', '添加')}
                                      </button>
                                    </div>
                                  </div>

                                  <div className="space-y-2 border-t border-[#F2F3F5] pt-2.5 text-[11.5px]">
                                    <label className="flex cursor-pointer items-center justify-between gap-2">
                                      <span className="text-[#3F434D]">{tx('Dual Keepalive Heartbeat', '双层保活心跳')}</span>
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
                                      <span className="text-[#3F434D]">{tx('Idle Auto-Release', '无请求空闲释卡')}</span>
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
                                            {isZh && opt.labelZh ? opt.labelZh : opt.label}
                                          </button>
                                        ))}
                                      </div>
                                    </div>

                                    <div className="flex items-center justify-between gap-2">
                                      <span className="text-[#3F434D]">{tx('Low-CU Cutoff Floor', '余额熔断底线 (CU)')}</span>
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
                                      <span className="text-[#3F434D]">{tx('Release GPU on service stop', '停机自动释放 GPU 停扣费')}</span>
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
                                      <span className="text-[#3F434D]">{tx('Google Drive SHA256 Cache', 'Google Drive SHA256 缓存')}</span>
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
                                      {tx('Cancel', '取消')}
                                    </button>
                                    <button
                                      type="button"
                                      disabled={savingColab}
                                      onClick={() => void saveColabSettings()}
                                      className="rounded-md bg-[#111113] px-3 py-1 text-[11.5px] font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
                                    >
                                      {savingColab ? tx('Saving…', '保存中…') : tx('Save', '保存')}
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
                      ? tx(
                          'Free accounts automatically run T4 15G; Pro/Ultra accounts schedule high-VRAM GPUs in your priority order across multiple accounts.',
                          '免费号自动跑 T4 15G，付费 Pro/Ultra 号按自定义卡序调度高显存并支持多账号并行。',
                        )
                      : tProviderNote(p.id, p.note)}
                  </p>

                  <div className="mt-3 flex flex-wrap items-center gap-1.5">
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10.5px] font-medium ${
                        isColabPool
                          ? 'bg-amber-50 text-amber-800'
                          : 'bg-sky-50 text-sky-700'
                      }`}
                    >
                      {isColabPool ? tx('Free T4 + CU', '免费T4 + 按CU') : tx('Free Quota', '免费配额')}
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
                        ? tx(`Signed In ${readyCount}/${accounts.length}`, `已登录 ${readyCount}/${accounts.length}`)
                        : snap?.auth_mode === 'rcc' && loginInfo.tone === 'ok'
                          ? tx('Signed In · RCC', '已登录 · RCC')
                          : snap?.auth_mode === 'token' && loginInfo.tone === 'ok'
                            ? tx('Signed In · Token', '已登录 · Token')
                            : loginInfo.text}
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                        effectiveRuntime === 'running'
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-[#F4F5F6] text-[#646873]'
                      }`}
                      title={
                        effectiveRuntime === 'running'
                          ? tx('Cloud GPU instance is running and ready to serve or reuse models', '云端 GPU 实例已开机，可快速拉起或复用模型服务')
                          : undefined
                      }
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
                            ? tx(
                                'Radeon GPU pool is currently full. Deploying joins the official queue and auto-requeues until a slot opens or you cancel.',
                                '当前 Radeon GPU 资源池已满；部署时 AetherHub 会自动加入官方队列并在掉队/满员时持续重排，直到抢到卡或手动取消',
                              )
                            : poolState === 'available'
                              ? tx('Slots available — deploys automatically without manual clicks', '当前资源池有空位，部署时将自动免手点开机')
                              : undefined
                        }
                      >
                        {poolState === 'full'
                          ? tx(`Pool Full${poolFitCount !== null ? ` (${poolFitCount})` : ''}`, `池已满${poolFitCount !== null ? ` (${poolFitCount})` : ''}`)
                          : poolState === 'tight'
                            ? tx(`Tight${poolFitCount !== null ? ` (${poolFitCount})` : ''}`, `余量紧张${poolFitCount !== null ? ` (${poolFitCount})` : ''}`)
                            : poolState === 'available'
                              ? tx(`Open${poolFitCount !== null ? ` ${poolFitCount}` : ''}`, `空位${poolFitCount !== null ? ` ${poolFitCount}` : ''}`)
                              : tx('Pool Unknown', '余量未知')}
                      </span>
                    )}
                    {hourlyRate !== null && hourlyRate > 0 && (
                      <span className="rounded-full bg-amber-50 px-2 py-0.5 font-mono text-[10.5px] font-medium text-amber-800 tabular-nums">
                        {hourlyRate.toFixed(2)} {snap?.quota?.unit === 'credits' ? tx('cr/h', '积分/h') : 'CU/h'}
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
                                <span className="rounded bg-[#F4F5F6] px-1 text-[10px] text-[#646873]">{tx('Free T4', '免费T4')}</span>
                              ) : acc.plan === 'pro_plus' ? (
                                <span
                                  className="rounded bg-indigo-50 px-1 font-mono text-[10px] font-medium text-indigo-700"
                                  title={acc.eligible_gpus?.length ? tx(`Eligible GPUs: ${acc.eligible_gpus.join(' / ')}`, `支持卡型：${acc.eligible_gpus.join(' / ')}`) : undefined}
                                >
                                  Pro+
                                </span>
                              ) : acc.plan === 'pro' ? (
                                <span
                                  className="rounded bg-sky-50 px-1 font-mono text-[10px] font-medium text-sky-700"
                                  title={acc.eligible_gpus?.length ? tx(`Eligible GPUs: ${acc.eligible_gpus.join(' / ')}`, `支持卡型：${acc.eligible_gpus.join(' / ')}`) : undefined}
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
                                  {tx('Re-auth', '重新授权')}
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
                                      <span className="font-sans text-[#8A8F98]">{tx('Unknown', '未知')}</span>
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
                                    title={isEnabled ? tx('Pause account from auto-scheduling', '暂停此账号参与自动调度') : tx('Resume account for auto-scheduling', '恢复此账号参与自动调度')}
                                  >
                                    {isEnabled ? tx('Pause', '暂停') : tx('Paused', '已暂停')}
                                  </button>
                                </>
                              )}
                              <button
                                type="button"
                                disabled={togglingAcc === acc.id}
                                onClick={() => void removeColabAccount(acc.id, acc.label)}
                                className="rounded p-0.5 text-[#B5BAC4] opacity-70 transition-colors hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
                                title={tx(`Remove ${acc.label}`, `移除 ${acc.label}`)}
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
                      {tx('Add Account', '添加账号')}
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
                        title={tx('Recommended: paste official ModelScope Access Token (no DevTools, no captcha, auto-refresh)', '推荐：粘贴魔搭官方 Access Token（免 F12、免滑块、过期自动续登）')}
                      >
                        {snap?.login === 'ready' ? tx('Update Token', 'Token 续授') : tx('Token Login', 'Token 登录')}
                      </button>
                      <button
                        type="button"
                        disabled={loginBusy === 'modelscope'}
                        onClick={() => void triggerLogin('modelscope')}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113] disabled:opacity-45"
                        title={tx('Built-in desktop login window', '桌面内置窗口登录')}
                      >
                        {loginBusy === 'modelscope' ? tx('Checking…', '验证中…') : tx('Window', '窗口登录')}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setCookieModalProvider('modelscope');
                          setCookieText('');
                        }}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113]"
                        title={tx('Fallback: manually paste browser Cookie header', '备用：手动粘贴浏览器 Cookie 完成登录')}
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
                      {loginBusy === 'kaggle'
                        ? tx('Starting…', '启动中…')
                        : snap?.login === 'ready'
                          ? tx('Re-sign In', '重新登录')
                          : tx('Sign In', '登录')}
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
                        title={tx('Recommended: authorize via official AMD RCC device link (cookie-free, works on phone & headless Linux)', '推荐：通过 AMD 官方一次性链接授权（免 Cookie、支持手机/无头 Linux 跨设备确认）')}
                      >
                        {snap?.login === 'ready' ? tx('Re-auth RCC', 'RCC 重授') : tx('RCC Link Auth', '官方链接授权')}
                      </button>
                      <button
                        type="button"
                        disabled={loginBusy === 'radeon'}
                        onClick={() => void triggerLogin('radeon')}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113] disabled:opacity-45"
                        title={tx('Sign in via built-in desktop window', '使用桌面内置窗口登录 Radeon Cloud')}
                      >
                        {loginBusy === 'radeon' ? tx('Checking…', '检查中…') : tx('Window', '窗口登录')}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setCookieModalProvider('radeon');
                          setCookieText('');
                        }}
                        className="rounded-lg border border-[#E6E8EC] bg-white px-2 py-1 text-[11.5px] text-[#646873] hover:border-[#111113] hover:text-[#111113]"
                        title={tx('Fallback: manually paste browser Cookie header', '备用：手动粘贴浏览器 Cookie 完成登录')}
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
                      {tx('Console', '控制台')}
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
                  {colabAuthLocked
                    ? tx(`Re-authorize Colab Account · ${colabAuthLabel}`, `重新授权 Colab 账号 · ${colabAuthLabel}`)
                    : tx('Add Google Colab Account', '添加 Google Colab 账号')}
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
                <label className="text-[12px] font-medium text-[#3F434D]">{tx('Local Account Alias (saved locally only)', '本地账号代号（仅保存在本机）')}</label>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    required
                    disabled={colabAuthLocked || Boolean(colabAuthUrl)}
                    value={colabAuthLabel}
                    onChange={(e) => setColabAuthLabel(e.target.value)}
                    placeholder={tx('e.g. account4 or free-t4-1', '如 account4 或 free-t4-1')}
                    className="min-w-0 flex-1 rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113] disabled:bg-[#FAFAFA] disabled:text-[#646873]"
                  />
                  <button
                    type="button"
                    disabled={!colabAuthLabel.trim() || colabAuthBusy === 'start'}
                    onClick={() => void startColabOAuth()}
                    className="shrink-0 rounded-lg bg-[#111113] px-3.5 py-2 text-[12px] font-medium text-white transition-colors hover:bg-neutral-800 disabled:opacity-40"
                  >
                    {colabAuthBusy === 'start'
                      ? tx('Generating…', '生成中…')
                      : colabAuthUrl
                        ? tx('Regenerate', '重新生成')
                        : tx('Get Auth Link', '生成授权链接')}
                  </button>
                </div>
                <p className="text-[11.5px] text-[#646873]">
                  {tx(
                    'Both free and Pro/Ultra Google accounts work: free accounts automatically target T4, while paid accounts schedule in parallel by highest CU balance.',
                    '免费与付费 Google 账号均可加入：免费号自动优先跑 T4，付费 Pro/Ultra 号按余额择优并行调度。',
                  )}
                </p>
              </div>

              {colabAuthUrl && (
                <div className="space-y-3 rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-3.5">
                  <div className="space-y-1.5">
                    <div className="text-[12px] font-medium text-[#111113]">{tx('Step 1: Approve in your target Google account browser', '第 1 步：在目标 Google 账号浏览器中同意授权')}</div>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => openExternalUrl(colabAuthUrl)}
                        className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                      >
                        {tx('Open Google Auth Page', '打开 Google 授权页')}
                        <ExternalLink className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          if (await copyToClipboard(colabAuthUrl)) {
                            setCopiedAuthUrl(true);
                            onNotify(tx('Copied auth link — paste it into another Chrome profile or incognito window', '已复制授权链接，可粘贴到其他 Chrome 配置文件或无痕窗口'));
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
                        {copiedAuthUrl ? tx('Link Copied', '已复制链接') : tx('Copy Link (Multi-Profile)', '复制链接（切多账号窗口）')}
                      </button>
                    </div>
                  </div>

                  <div className="space-y-1.5 border-t border-[#ECEEF2] pt-2.5">
                    <label className="text-[12px] font-medium text-[#111113]">{tx('Step 2: Paste the authorization code returned by Google', '第 2 步：粘贴 Google 页面返回的授权码')}</label>
                    <input
                      type="text"
                      required
                      autoFocus
                      value={colabAuthCode}
                      onChange={(e) => setColabAuthCode(e.target.value)}
                      placeholder={tx('Paste the full code starting with 4/0A...', '粘贴 4/0A... 开头的完整授权码')}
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
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={!colabAuthUrl || !colabAuthCode.trim() || colabAuthBusy === 'complete'}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {colabAuthBusy === 'complete' ? tx('Binding…', '正在绑定…') : tx('Complete Setup', '完成绑定')}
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
              <h3 className="text-[15px] font-semibold text-[#111113]">{tx('Add Self-Hosted NVIDIA SSH Machine', '添加自有 NVIDIA SSH 机器')}</h3>
              <button type="button" onClick={() => setSshModalOpen(false)} className="text-[#646873] hover:text-[#111113]">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[12px] font-medium text-[#3F434D]">{tx('SSH hostname or ~/.ssh/config alias', 'SSH 主机名或 ~/.ssh/config 别名')}</label>
              <input
                type="text"
                required
                autoFocus
                value={sshAlias}
                onChange={(e) => setSshAlias(e.target.value)}
                placeholder={tx('e.g. ubuntu@192.168.1.50 or gpu-box', '例如 ubuntu@192.168.1.50 或 gpu-box')}
                className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[13px] outline-none focus:border-[#111113]"
              />
              <p className="text-[11.5px] text-[#646873]">
                {tx(
                  'Connects passwordlessly using your local OpenSSH keys and probes GPU models, VRAM, and free disk space automatically.',
                  '使用本机 OpenSSH 密钥免密连接，自动识别显卡型号、显存与磁盘空间。',
                )}
              </p>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setSshModalOpen(false)}
                className="rounded-lg border border-[#E2E5EA] px-3.5 py-2 text-[12.5px] font-medium text-[#4A4E5A]"
              >
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={sshBusy || !sshAlias.trim()}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {sshBusy ? tx('Probing…', '正在检测…') : tx('Probe GPUs & Connect', '检测显卡并接入')}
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
              <h3 className="text-[15px] font-semibold text-[#111113]">{tx('Local Inference Engine Settings', '本机推理引擎设置')}</h3>
              <button type="button" onClick={() => setLocalModalOpen(false)} className="text-[#646873] hover:text-[#111113]">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-3">
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">{tx('Preferred Engine', '优先引擎')}</label>
                <select
                  value={localForm.engine}
                  onChange={(e) => setLocalForm({ ...localForm, engine: e.target.value as LocalRuntimeSettings['engine'] })}
                  className="w-full rounded-lg border border-[#DCDFE5] bg-white px-3 py-2 text-[13px] outline-none focus:border-[#111113]"
                >
                  <option value="auto">{tx('Auto (prefer running Ollama)', '自动选择（优先运行中的 Ollama）')}</option>
                  <option value="ollama">Ollama</option>
                  <option value="llama.cpp">llama-server (llama.cpp)</option>
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">{tx('Local Ollama URL', '本机 Ollama 地址')}</label>
                <input
                  type="text"
                  value={localForm.ollama_url}
                  onChange={(e) => setLocalForm({ ...localForm, ollama_url: e.target.value })}
                  placeholder="http://127.0.0.1:11434"
                  className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113]"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">{tx('llama-server Executable Path (optional)', 'llama-server 可执行文件路径（可选）')}</label>
                <input
                  type="text"
                  value={localForm.llama_server_path}
                  onChange={(e) => setLocalForm({ ...localForm, llama_server_path: e.target.value })}
                  placeholder={tx('Leave blank to search PATH, or enter full path to llama-server', '留空自动搜索 PATH，或填入 llama-server 完整路径')}
                  className="w-full rounded-lg border border-[#DCDFE5] px-3 py-2 font-mono text-[12.5px] outline-none focus:border-[#111113]"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[12px] font-medium text-[#3F434D]">{tx('Existing Local OpenAI-Compatible Endpoint (optional)', '已有本机 OpenAI 兼容服务地址（可选）')}</label>
                <input
                  type="text"
                  value={localForm.llama_url}
                  onChange={(e) => setLocalForm({ ...localForm, llama_url: e.target.value })}
                  placeholder={tx('e.g. http://127.0.0.1:8080', '例如 http://127.0.0.1:8080')}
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
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={savingLocal}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {savingLocal ? tx('Saving…', '正在保存…') : tx('Save & Scan', '保存并扫描')}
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
                onNotify(res.message || tx('ModelScope official Token login succeeded (auto-refresh enabled)', '魔搭官方 Token 登录成功（已开启过期自动续登）'));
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
                <h3 className="text-[15px] font-semibold text-[#111113]">{tx('ModelScope · Official Access Token', '魔搭 ModelScope · 官方 Token 登录')}</h3>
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
              {tx(
                'Zero DevTools, zero captcha: exchanges your official ModelScope Access Token for a Notebook session stored locally with automatic re-login on expiry (covers both NVIDIA 24G and AMD 192G).',
                '免 F12 抓 Cookie、免滑块验证：使用魔搭官方访问令牌自动换取 Notebook 会话并本地安全保存，会话过期时自动无感续登（同时覆盖 NVIDIA 24G 与 AMD 192G）。',
              )}
            </p>
            <div className="flex items-center justify-between rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] px-3.5 py-2.5 text-[12px]">
              <span className="text-[#3F434D]">{tx('Step 1: Copy your token from ModelScope', '第 1 步：前往魔搭访问令牌页复制令牌')}</span>
              <button
                type="button"
                onClick={() => openExternalUrl('https://modelscope.cn/my/access/token')}
                className="inline-flex items-center gap-1 rounded-lg border border-[#DCDFE5] bg-white px-2.5 py-1 text-[11.5px] font-medium text-[#111113] hover:border-[#111113]"
              >
                {tx('Open Token Page', '打开令牌页')}
                <ExternalLink className="h-3 w-3" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[12px] font-medium text-[#3F434D]">{tx('Step 2: Paste your ModelScope Access Token', '第 2 步：粘贴魔搭访问令牌 (Access Token)')}</label>
              <input
                type="password"
                required
                autoFocus
                value={msTokenText}
                onChange={(e) => setMsTokenText(e.target.value)}
                placeholder={tx('Paste ms-... or ModelScope access token', '粘贴 ms-... 或魔搭访问令牌')}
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
                {tx('Use Remote Login Window', '改用远程登录窗')}
              </button>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={msTokenBusy}
                  onClick={() => setMsTokenModalOpen(false)}
                  className="rounded-lg border border-[#E2E5EA] px-3.5 py-2 text-[12.5px] font-medium text-[#4A4E5A]"
                >
                  {tx('Cancel', '取消')}
                </button>
                <button
                  type="submit"
                  disabled={msTokenBusy || !msTokenText.trim()}
                  className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
                >
                  {msTokenBusy ? tx('Verifying…', '正在验证并登录…') : tx('Verify & Save', '验证并保存')}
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
                onNotify(res.message || tx('Cookie imported successfully', 'Cookie 导入成功'));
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
                  {cookieModalProvider === 'modelscope' ? tx('ModelScope', '魔搭 ModelScope') : 'AMD Radeon Cloud'} ·{' '}
                  {tx('Headless Cookie Import', '无头 Cookie 导入')}
                </h3>
                <p className="mt-0.5 text-[12px] text-[#646873]">
                  {tx(
                    'Fallback for headless Linux, Docker, and Meta Muse environments. Verified immediately and saved locally with 0600 permissions.',
                    '适用于 Linux 服务器、Docker 与 Meta Muse 无图形界面环境；粘贴后会立即核验并加密/0600 本地保存。',
                  )}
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
                {tx('Paste browser Cookie header string or Cookie JSON array', '粘贴浏览器请求头中的 Cookie 字符串或 Cookie JSON 数组')}
              </label>
              <textarea
                rows={4}
                value={cookieText}
                onChange={(e) => setCookieText(e.target.value)}
                placeholder={
                  cookieModalProvider === 'modelscope'
                    ? tx(
                        'e.g. m_session_id=...; csrf_token=... (copied from DevTools Network request headers)',
                        '例如：m_session_id=...; csrf_token=...（在 DevTools Network 任意请求头复制 Cookie）',
                      )
                    : tx(
                        'e.g. __Host-oneclick-china-production=...; sso_access_token_prod=...',
                        '例如：__Host-oneclick-china-production=...; sso_access_token_prod=...',
                      )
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
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={cookieBusy || !cookieText.trim()}
                className="rounded-lg bg-[#111113] px-4 py-2 text-[12.5px] font-medium text-white disabled:opacity-40"
              >
                {cookieBusy ? tx('Verifying…', '核验中…') : tx('Verify & Save', '验证并保存')}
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
                <h3 className="text-[15px] font-semibold text-[#111113]">{tx('Radeon Cloud Official Device Link (RCC)', 'Radeon Cloud 官方链接授权 (RCC)')}</h3>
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
              {tx(
                'Uses AMD official one-time device authorization — no browser Cookie extraction needed. Confirm on any desktop or phone browser (ideal for headless Linux / Meta Muse).',
                '使用 AMD 官方一次性设备授权通道，无需提取浏览器 Cookie，在任意电脑或手机浏览器确认即可自动接入（支持无头 Linux / Meta Muse）。',
              )}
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
                    {tx('Open AMD Auth Page', '打开 AMD 授权页')}
                    <ExternalLink className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      if (await copyToClipboard(rccUrl)) {
                        setCopiedRccUrl(true);
                        onNotify(tx('Copied one-time auth link — open on your phone or another browser to approve', '已复制一次性授权链接，可发送到手机或其他浏览器确认'));
                        setTimeout(() => setCopiedRccUrl(false), 1800);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111113] hover:border-[#111113]"
                  >
                    {copiedRccUrl ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                    {copiedRccUrl ? tx('Copied', '已复制') : tx('Copy Link', '复制授权链接')}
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
                {tx('New Link', '重新生成链接')}
              </button>
              <button
                type="button"
                onClick={() => {
                  stopRccPolling();
                  setRccModalOpen(false);
                }}
                className="rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white"
              >
                {tx('Close', '关闭')}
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
                  {rbProvider === 'modelscope' ? tx('ModelScope', '魔搭 ModelScope') : 'Radeon Cloud'} ·{' '}
                  {tx('One-Time Remote Login Window', '一次性远程登录窗')}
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
              {tx(
                'Zero DevTools, zero desktop app required: open the one-time link on your phone or any browser to sign in. Once complete, credentials are saved automatically and the temporary browser and tunnel self-destruct.',
                '免 F12 抓 Cookie、免桌面客户端：点击下方一次性安全链接即可在手机或任意浏览器中扫码/输验证码登录，登录完成后自动加密保存并销毁临时浏览器与隧道。',
              )}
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
                    {tx('Open Login Window', '打开一次性登录窗')}
                    <ExternalLink className="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      if (await copyToClipboard(rbUrl)) {
                        setCopiedRbUrl(true);
                        onNotify(tx('Copied one-time login link — open on your phone or any browser', '已复制一次性登录链接，可在手机或其他浏览器打开'));
                        setTimeout(() => setCopiedRbUrl(false), 1800);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111113] hover:border-[#111113]"
                  >
                    {copiedRbUrl ? <Check className="h-3.5 w-3.5 text-emerald-600" /> : <Copy className="h-3.5 w-3.5" />}
                    {copiedRbUrl ? tx('Copied', '已复制') : tx('Copy Link', '复制登录链接')}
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
                {tx('Cancel & Destroy', '取消并销毁会话')}
              </button>
              <button
                type="button"
                onClick={() => void closeRemoteBrowserModal(false)}
                className="rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white"
              >
                {tx('Wait in Background', '后台等待')}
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
                <h3 className="text-[15px] font-semibold text-[#111113]">
                  {tx('Encrypted Cross-Device Sync (Desktop ⇄ Headless Linux / Meta Muse)', '跨设备加密同步 (桌面端 ⇄ 无头 Linux / Meta Muse)')}
                </h3>
                <p className="mt-0.5 text-[12px] text-[#646873]">
                  {tx(
                    'Zero DevTools: transfer signed-in providers via a passcode-encrypted .ahauth file or 5-minute pairing code.',
                    '零 F12 抓 Cookie：通过一次性口令加密的 .ahauth 文件或 5 分钟配对码同步已登录平台。',
                  )}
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
                {tx('Export for Headless (.ahauth)', '导出给无头端 (.ahauth)')}
              </button>
              <button
                type="button"
                onClick={() => setSyncTab('import')}
                className={`flex-1 rounded-md py-1.5 transition ${
                  syncTab === 'import' ? 'bg-white text-[#111113] shadow-xs' : 'text-[#646873] hover:text-[#111113]'
                }`}
              >
                {tx('Import / Pairing Code', '导入 / 生成配对码')}
              </button>
            </div>

            {syncTab === 'export' ? (
              <div className="space-y-3">
                <div className="flex flex-wrap gap-3 text-[12.5px] text-[#3F434D]">
                  {[
                    { id: 'modelscope', label: tx('ModelScope', '魔搭 ModelScope') },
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
                  {syncBusy ? tx('Encrypting bundle…', '正在加密打包…') : tx('Generate Encrypted Bundle (.ahauth · 15m TTL)', '生成加密同步包 (.ahauth · 15 分钟有效)')}
                </button>
                {syncExported && (
                  <div className="space-y-2.5 rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-3.5 text-[12px]">
                    <div className="flex items-center justify-between">
                      <span className="text-[#646873]">{tx('One-Time Passcode', '一次性解密口令')}</span>
                      <div className="flex items-center gap-2">
                        <span className="rounded bg-white px-2 py-0.5 font-mono text-[13.5px] font-semibold tracking-wider text-[#111113] border border-[#DCDFE5]">
                          {syncExported.passcode}
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            if (await copyToClipboard(syncExported.passcode)) onNotify(tx('Copied passcode', '已复制一次性口令'));
                          }}
                          className="rounded border border-[#DCDFE5] bg-white px-2 py-0.5 text-[11.5px] hover:border-[#111113]"
                        >
                          {tx('Copy', '复制')}
                        </button>
                      </div>
                    </div>
                    <div className="text-[11.5px] text-[#646873]">
                      {tx(
                        `Included: ${syncExported.included.join(', ')} (PBKDF2 + HMAC-SHA256 encrypted, zero plaintext)`,
                        `已包含：${syncExported.included.join(', ')}（PBKDF2 + HMAC-SHA256 加密，不含明文）`,
                      )}
                    </div>
                    <div className="flex flex-wrap gap-2 pt-1">
                      <button
                        type="button"
                        onClick={downloadSyncBundleFile}
                        className="rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                      >
                        {tx('Download aetherhub-sync.ahauth', '下载 aetherhub-sync.ahauth')}
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          const cmd = `aetherhub sync-import aetherhub-sync.ahauth --passcode ${syncExported.passcode}`;
                          if (await copyToClipboard(cmd)) onNotify(tx('Copied headless import command', '已复制无头端导入命令'));
                        }}
                        className="rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#111113] hover:border-[#111113]"
                      >
                        {tx('Copy Import Command', '复制无头端导入命令')}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="space-y-4">
                <form onSubmit={submitSyncImport} className="space-y-2.5">
                  <div className="space-y-1">
                    <label className="text-[12px] font-medium text-[#3F434D]">{tx('Paste .ahauth file JSON', '粘贴 .ahauth 文件内容')}</label>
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
                      placeholder={tx('One-time passcode XXXX-XXXX', '一次性口令 XXXX-XXXX')}
                      className="min-w-0 flex-1 rounded-lg border border-[#DCDFE5] px-3 py-1.5 font-mono text-[12.5px] outline-none focus:border-[#111113]"
                    />
                    <button
                      type="submit"
                      disabled={syncBusy || !syncImportText.trim() || !syncImportCode.trim()}
                      className="rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white disabled:opacity-40"
                    >
                      {tx('Decrypt & Import', '解密并导入')}
                    </button>
                  </div>
                </form>
                <div className="border-t border-[#EFEFF2] pt-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[12px] font-medium text-[#3F434D]">{tx('Or: generate a 5-min online pairing code (receive PC push)', '或者：生成 5 分钟在线配对码（接收 PC 推送）')}</span>
                    <button
                      type="button"
                      disabled={syncBusy}
                      onClick={() => void startPairingCode()}
                      className="rounded-lg border border-[#DCDFE5] bg-white px-2.5 py-1 text-[11.5px] font-medium text-[#111113] hover:border-[#111113]"
                    >
                      {tx('Generate Code', '生成配对码')}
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
                            if (await copyToClipboard(cmd)) onNotify(tx('Copied PC push command', '已复制 PC 推送命令'));
                          }}
                          className="rounded border border-[#DCDFE5] bg-white px-2 py-0.5 text-[11px] hover:border-[#111113]"
                        >
                          {tx('Copy Push Command', '复制推送命令')}
                        </button>
                      </div>
                      <p className="text-[#646873]">
                        {tx(
                          `Run this command on your signed-in desktop machine to sync securely (single-use, expires in ${pairInfo.expires_in}s).`,
                          `在已登录的桌面电脑执行该命令即可自动加密同步，${pairInfo.expires_in} 秒内单次有效。`,
                        )}
                      </p>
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
