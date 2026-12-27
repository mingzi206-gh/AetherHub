import { useEffect, useRef, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { ArrowDown01Icon, ArrowLeft01Icon, ArrowRight01Icon, ArrowUpRight01Icon, Cancel01Icon, CloudIcon, Copy01Icon, CpuIcon, Delete02Icon, HardDriveIcon, LinkSquare01Icon, PauseIcon, PlayIcon, PlusSignIcon, RefreshIcon, ServerStack01Icon, Settings02Icon, SquareLock01Icon, Tick02Icon } from '@hugeicons/core-free-icons';
import type { AppState, ColabSettings, LocalRuntimeSettings, PlatformStatus } from '../types';
import { apiRequest, copyToClipboard, formatRelativeTime, openExternalUrl } from '../lib/api';
import { useI18n } from '../lib/i18n';
import { BrandLogo } from './BrandLogo';

const SYNC_CODE_ALPHABET = '23456789ABCDEFGHJKLMNPQRSTUVWXYZ'; // 32 chars (power of 2 -> zero modulo bias)
const SYNC_CODE_LETTERS = 'ABCDEFGHJKLMNPQRSTUVWXYZ';
const SYNC_CODE_DIGITS = '23456789';

function isSequentialCode(norm: string): boolean {
  if (norm.length < 2) return true;
  for (let i = 0; i < norm.length - 1; i += 1) {
    if (Math.abs(norm.charCodeAt(i + 1) - norm.charCodeAt(i)) > 1) return false;
  }
  return true;
}

function generateClientSyncPasscode(): string {
  const bytes = new Uint8Array(8);
  for (let attempt = 0; attempt < 64; attempt += 1) {
    window.crypto.getRandomValues(bytes);
    let raw = '';
    for (let i = 0; i < 8; i += 1) {
      raw += SYNC_CODE_ALPHABET[bytes[i] & 31];
    }
    const uniqueCount = new Set(raw).size;
    if (uniqueCount >= 5 && /[A-Z]/.test(raw) && /[0-9]/.test(raw) && !isSequentialCode(raw)) {
      return `${raw.slice(0, 4)}-${raw.slice(4)}`;
    }
  }
  window.crypto.getRandomValues(bytes);
  const letters = SYNC_CODE_LETTERS.split('');
  const digits = SYNC_CODE_DIGITS.split('');
  const chars: string[] = [];
  for (let i = 0; i < 8; i += 1) {
    const pool = i % 2 === 0 ? letters : digits;
    const idx = bytes[i] % pool.length;
    chars.push(pool.splice(idx, 1)[0]);
  }
  return `${chars.slice(0, 4).join('')}-${chars.slice(4).join('')}`;
}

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
  const [syncExportPasscode, setSyncExportPasscode] = useState('');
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
  const [addNodeOpen, setAddNodeOpen] = useState(false);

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
      const passcode = syncExportPasscode.trim() || generateClientSyncPasscode();
      const res = await apiRequest<{
        included: string[];
        expires_at: number;
        envelope: Record<string, unknown>;
      }>('/api/compute/auth/sync-export', { body: { providers: syncProviders, ttl_sec: 900, passcode } });
      setSyncExportPasscode(passcode);
      setSyncExported({ ...res, passcode });
      onNotify(tx(`Encrypted sync bundle generated (${res.included.join(',')})`, `已生成加密同步包（含 ${res.included.join(',')}）`));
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

  // A compute node is a target a deployment can run on right now: the local engine,
  // one of our own SSH hosts, or a cloud account that is already signed in.
  const localNodeReady = Boolean(local?.ollama?.running || local?.llama?.running || local?.llama?.binary);
  const cloudSnap = (p: (typeof cloudProviders)[number]) =>
    p.id === 'colab-a100' ? platforms['colab-a100'] || platforms['colab-t4'] : platforms[p.id];
  const cloudConnected = (p: (typeof cloudProviders)[number]) => {
    const snap = cloudSnap(p);
    return snap?.login === 'ready' || snap?.login === 'expired';
  };
  const connectedClouds = cloudProviders.filter(cloudConnected);
  const nodeCount = (localNodeReady ? 1 : 0) + state.release.machines.length + connectedClouds.length;

  const cloudNodeAction = (id: string) => {
    if (id.startsWith('modelscope')) {
      return () => {
        setMsTokenText('');
        setMsTokenModalOpen(true);
      };
    }
    if (id === 'kaggle') return () => void triggerLogin('kaggle');
    if (id === 'radeon') return () => void startRadeonRccAuth();
    return () => openColabAuthModal('', false);
  };

  // Every kind of machine the hub can attach, in the order the picker offers them.
  const nodeTypes = [
    {
      id: 'local',
      icon: CpuIcon,
      brands: ['ollama'],
      connected: localNodeReady,
      name: tx('Local GPU', '本机 GPU'),
      cost: tx('Free · this machine', '免费 · 本机'),
      note: tx('Ollama or llama.cpp served here, with no network hop', '本机直连 Ollama / llama.cpp，无网络跳转'),
      action: () => {
        setLocalForm(state.local.settings);
        setLocalModalOpen(true);
      },
    },
    {
      id: 'ssh',
      icon: ServerStack01Icon,
      brands: ['nvidia'],
      connected: state.release.machines.length > 0,
      name: tx('Self-hosted SSH host', '自有 SSH 机器'),
      cost: tx('Your own hardware', '自有硬件'),
      note: tx('Any Linux box you already own with an NVIDIA GPU', '任意已有 NVIDIA 显卡的 Linux 机器'),
      action: () => setSshModalOpen(true),
    },
    ...cloudProviders.map((p) => ({
      id: p.id,
      icon: CloudIcon,
      brands: [p.id, p.name, p.url],
      connected: cloudConnected(p),
      name: p.id === 'colab-a100' ? tx('Google Colab Pool', 'Google Colab 多账号池') : tProvider(p.id, p.name),
      cost: p.id === 'colab-a100' ? tx('Free T4 + Pro CU', '免费 T4 + Pro 额度') : tProviderCost(p.id, p.cost),
      note: p.id === 'colab-a100'
        ? tx(
            'Free T4 (15GB) plus optional Pro/Pro+ high-VRAM pool (L4 / A100 / H100 / G4) with auto idle-release',
            '免费 T4 (15GB)，可选 Pro/Pro+ 高显存池（L4 / A100 / H100 / G4），支持空闲自动释放',
          )
        : tProviderNote(p.id, p.note),
      action: cloudNodeAction(p.id),
    })),
  ];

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
    <div className="mx-auto max-w-[1060px] space-y-5">
      <div className="flex flex-wrap items-center justify-end gap-2">
          <button
            type="button"
            onClick={togglePause}
            title={
              state.status_probes_paused
                ? tx('Resume periodic background polling for cloud login, runtime, and quota status', '恢复后台定时查询云端平台的登录状态、运行状态与剩余配额')
                : tx('Pause background cloud polling (useful for local-only mode or saving network requests)', '暂停后台定时查询云平台状态与剩余配额（仅用本机显卡或节省网络请求时可开启）')
            }
            className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-[13px] font-medium text-ink-2 transition hover:bg-surface-2"
          >
            {state.status_probes_paused ? <HugeiconsIcon icon={PlayIcon} className="h-3.5 w-3.5" /> : <HugeiconsIcon icon={PauseIcon} className="h-3.5 w-3.5" />}
            {state.status_probes_paused ? tx('Resume Probes', '恢复云探测') : tx('Pause Probes', '暂停云探测')}
          </button>
          <button
            type="button"
            disabled={refreshingPlatforms}
            onClick={() => void onRefreshPlatforms(true)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-[13px] font-medium text-ink transition hover:bg-surface-2 disabled:opacity-40"
          >
            <HugeiconsIcon icon={RefreshIcon} className={`h-3.5 w-3.5 ${refreshingPlatforms ? 'animate-spin' : ''}`} />
            {tx('Refresh', '刷新状态')}
          </button>
          <button
            type="button"
            onClick={() => {
              setSyncExportPasscode('');
              setSyncExported(null);
              setPairInfo(null);
              setSyncModalOpen(true);
            }}
            title={tx('Encrypt and sync logged-in sessions to headless Linux / Meta Muse, or generate a 5-min pairing code', '将本机登录态加密同步到无头 Linux / Meta Muse 容器，或生成 5 分钟配对码')}
            className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-[13px] font-medium text-ink-2 transition hover:bg-surface-2"
          >
            <HugeiconsIcon icon={SquareLock01Icon} className="h-3.5 w-3.5" />
            {tx('Sync Devices', '跨设备同步')}
          </button>
          <button
            type="button"
            onClick={() => setAddNodeOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-lg solid px-3 py-1.5 text-[13px] font-medium transition"
          >
            <HugeiconsIcon icon={PlusSignIcon} className="h-3.5 w-3.5" />
            {tx('Add Compute Node', '添加算力节点')}
          </button>
      </div>

      {/* Persistent inline login guide banner when waiting for browser login */}
      {loginGuide && (
        <div className="flex items-center justify-between gap-3 rounded-lg border border-line-2 bg-surface px-4 py-3 text-[14px] text-ink">
          <span>{loginGuide}</span>
          <button
            type="button"
            onClick={() => setLoginGuide('')}
            className="shrink-0 text-ink-4 hover:text-ink"
            aria-label={tx('Dismiss notice', '关闭提示')}
          >
            <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* Compute nodes: the machines a deployment can run on right now */}
      <section className="space-y-3">
        <div className="flex items-center gap-2">
          <h2 className="section-title">{tx('Compute nodes', '算力节点')}</h2>
          <span className="chip chip-neutral font-mono">{nodeCount}</span>
        </div>

        {nodeCount === 0 ? (
          <div className="node-empty">
            <HugeiconsIcon icon={ServerStack01Icon} className="h-6 w-6 text-ink-4" />
            <p className="empty-title">{tx('No compute node yet', '还没有算力节点')}</p>
            <p className="max-w-[440px] text-[14px] leading-snug text-ink-3">
              {tx(
                'Attach a local engine, an SSH host or one free cloud GPU. A node becomes a deploy target the moment it is connected.',
                '接入本机引擎、SSH 机器或任意一个免费云 GPU；连接成功后即可作为部署目标。',
              )}
            </p>
            <button
              type="button"
              onClick={() => setAddNodeOpen(true)}
              className="mt-0.5 inline-flex items-center gap-1.5 rounded-lg solid px-3.5 py-2 text-[14px] font-medium transition"
            >
              <HugeiconsIcon icon={PlusSignIcon} className="h-4 w-4" />
              {tx('Add compute node', '添加算力节点')}
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-[repeat(auto-fill,minmax(285px,1fr))] items-start gap-3">
            {localNodeReady && (
              <article className="node-card">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="grid size-8 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink-2">
                      <BrandLogo text={['ollama']} fallback={CpuIcon} size={18} scope="provider" />
                    </span>
                    <div className="min-w-0">
                      <h3 className="truncate text-[13.5px] font-semibold leading-tight text-ink">{tx('Local GPU', '本机 GPU')}</h3>
                      <p className="mt-0.5 truncate text-[12px] text-ink-3">Ollama / llama.cpp</p>
                    </div>
                  </div>
                  <span className="chip chip-neutral shrink-0">{tx('Local', '本机')}</span>
                </div>
                <p className="truncate font-mono text-[12px] text-ink-3">
                  {local?.gpus?.length
                    ? local.gpus
                        .map((g) =>
                          g.unified_memory && g.unified_total_mib
                            ? `Unified ${Math.round(g.unified_total_mib / 1024)}G`
                            : `${Math.round(g.total_mib / 1024)}G`,
                        )
                        .join(' · ')
                    : tx('CPU mode', 'CPU 模式')}
                </p>
                <div className="modal-foot mt-auto border-t border-line/60 pt-2">
                  <span className="text-[12px] text-ink-4">{tx('Free', '免费')}</span>
                  <button
                    type="button"
                    onClick={() => {
                      setLocalForm(state.local.settings);
                      setLocalModalOpen(true);
                    }}
                    className="text-[12px] font-medium text-ink-2 transition-colors hover:text-ink"
                  >
                    {tx('Configure', '配置')}
                  </button>
                </div>
              </article>
            )}

            {state.release.machines.map((m) => (
              <article key={m.id} className="node-card">
                <div className="flex items-start justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="grid size-8 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink-2">
                      <BrandLogo text={[m.alias, 'nvidia']} fallback={ServerStack01Icon} size={18} scope="provider" />
                    </span>
                    <div className="min-w-0">
                      <h3 className="truncate font-mono text-[13.5px] font-semibold leading-tight text-ink">{m.alias}</h3>
                      <p className="mt-0.5 truncate text-[12px] text-ink-3">{tx('SSH host', 'SSH 机器')}</p>
                    </div>
                  </div>
                  <span className="chip chip-neutral shrink-0">{tx('Self-hosted', '自有')}</span>
                </div>
                <p className="truncate font-mono text-[12px] text-ink-3">
                  {m.devices.length
                    ? m.devices
                        .map((g) => `${g.name} ${Math.round(g.free / 1024)}/${Math.round(g.total / 1024)}G`)
                        .join(' · ')
                    : `${tx('Disk free', '磁盘空闲')} ${m.disk_gib}G`}
                </p>
                <div className="modal-foot mt-auto border-t border-line/60 pt-2">
                  <span className="text-[12px] text-ink-4">
                    {tx(
                      m.devices.length === 1 ? '1 GPU' : `${m.devices.length} GPUs`,
                      `${m.devices.length} 块 GPU`,
                    )}
                  </span>
                  <button
                    type="button"
                    onClick={() => void removeSsh(m.id, m.alias)}
                    className="text-[12px] font-medium text-ink-2 transition-colors hover:text-err"
                  >
                    {tx('Remove', '移除')}
                  </button>
                </div>
              </article>
            ))}

            {connectedClouds.map((p) => {
              const isColabPool = p.id === 'colab-a100';
              const snap = cloudSnap(p);
              const loginEntry = LOGIN_LABELS[snap?.login || ''];
              const runtimeEntry = RUNTIME_LABELS[snap?.runtime || ''];
              const expired = snap?.login === 'expired';
              return (
                <article key={p.id} className="node-card">
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span className="grid size-8 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink-2">
                        <BrandLogo text={[p.id, p.name, p.url]} fallback={CloudIcon} size={18} scope="provider" />
                      </span>
                      <div className="min-w-0">
                        <h3
                          className="truncate text-[13.5px] font-semibold leading-tight text-ink"
                          title={isColabPool ? tx('Google Colab Multi-Account Pool', 'Google Colab 多账号池') : tProvider(p.id, p.name)}
                        >
                          {isColabPool ? tx('Colab Account Pool', 'Colab 多账号池') : tProvider(p.id, p.name)}
                        </h3>
                        <p className="mt-0.5 truncate text-[12px] text-ink-3">
                          {runtimeEntry ? (isZh ? runtimeEntry.zh : runtimeEntry.en) : tx('Cloud GPU', '云 GPU')}
                        </p>
                      </div>
                    </div>
                    <span className={`chip shrink-0 ${expired ? 'chip-warn' : 'chip-ok'}`}>
                      {loginEntry ? (isZh ? loginEntry.zh : loginEntry.en) : tx('Connected', '已连接')}
                    </span>
                  </div>
                  <p className="truncate font-mono text-[12px] text-ink-3">
                    {isColabPool
                      ? `96G / 15G · ${(snap?.accounts || []).length} ${tx('accounts', '账号')}`
                      : `${p.vram_gib}G`}
                  </p>
                  <div className="modal-foot mt-auto border-t border-line/60 pt-2">
                    <span className="truncate text-[12px] text-ink-4">{tProviderCost(p.id, p.cost)}</span>
                    {p.url && (
                      <button
                        type="button"
                        onClick={() => openExternalUrl(p.url)}
                        className="inline-flex shrink-0 items-center gap-1 text-[12px] font-medium text-ink-2 transition-colors hover:text-ink"
                      >
                        {tx('Console', '控制台')}
                        <HugeiconsIcon icon={ArrowUpRight01Icon} className="h-3 w-3" />
                      </button>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Section 1: Local & Own SSH Machines */}
      <section className="space-y-2.5">
        <h2 className="text-[13px] font-medium text-ink-3">
          {tx('Local & Self-Hosted', '本机与自有机器')}
        </h2>
        <div className={`grid grid-cols-1 gap-3 ${state.release.machines.length > 0 ? 'lg:grid-cols-2' : ''}`}>
          {/* Local GPU Card */}
          <article className="surface-card p-3.5">
            <div className="flex items-start justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <div className="grid size-8 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink">
                  <HugeiconsIcon icon={CpuIcon} className="h-4 w-4" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <h3 className="text-[13.5px] font-semibold text-ink">{tx('Local GPU', '本机 GPU')}</h3>
                    <span className="rounded-md bg-ok-soft px-1.5 py-0.5 text-[11.5px] font-medium leading-none text-ok">
                      {tx('Local Free', '本机免费')}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[12px] text-ink-3">{tx('Direct Ollama / llama.cpp inference with zero network latency', 'Ollama / llama.cpp 直连推理，零网络延迟')}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => {
                  setLocalForm(state.local.settings);
                  setLocalModalOpen(true);
                }}
                className="inline-flex shrink-0 items-center gap-1 rounded-md border border-line bg-surface px-2.5 py-1 text-[12px] font-medium text-ink-2 hover:border-ink hover:text-ink"
              >
                <HugeiconsIcon icon={Settings02Icon} className="h-3.5 w-3.5" />
                {tx('Configure', '配置')}
              </button>
            </div>

            <div className="mt-2.5 space-y-2">
              <div className="flex flex-wrap gap-1.5">
                {local?.gpus?.length ? (
                  local.gpus.map((g) => (
                    <span
                      key={g.uuid}
                      className="inline-flex items-center gap-1.5 rounded-md bg-surface-3 px-2 py-0.5 text-[12px] text-ink"
                    >
                      <span className="font-medium">{g.name}</span>
                      {g.total_mib > 0 && (
                        <span className="font-mono text-ink-3">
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
                  <span className="text-[12px] text-ink-4">{tx('No discrete GPU detected (CPU mode available)', '未检测到独立显卡（可使用 CPU 模式）')}</span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2 text-[12.5px]">
                <div className="rounded-md border border-line/80 bg-surface px-3 py-2">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-ink-2">Ollama</span>
                    <span
                      className={`inline-flex items-center gap-1 text-[11.5px] font-medium ${
                        local?.ollama?.running ? 'text-ok' : 'text-ink-4'
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          local?.ollama?.running ? 'bg-ok' : 'bg-line-2'
                        }`}
                      />
                      {local?.ollama?.running ? tx('Running', '运行中') : tx('Stopped', '未启动')}
                    </span>
                  </div>
                  <p className="mt-0.5 font-mono text-[11.5px] text-ink-3">
                    {local?.ollama?.running
                      ? tx(`${local.ollama.models.length} pulled models`, `${local.ollama.models.length} 个已拉取模型`)
                      : local?.ollama?.url || '127.0.0.1:11434'}
                  </p>
                </div>

                <div className="rounded-md border border-line/80 bg-surface px-3 py-2">
                  <div className="flex items-center justify-between">
                    <span className="font-medium text-ink-2">llama.cpp</span>
                    <span
                      className={`inline-flex items-center gap-1 text-[11.5px] font-medium ${
                        local?.llama?.running || local?.llama?.binary ? 'text-ok' : 'text-ink-4'
                      }`}
                    >
                      <span
                        className={`h-1.5 w-1.5 rounded-full ${
                          local?.llama?.running || local?.llama?.binary ? 'bg-ok' : 'bg-line-2'
                        }`}
                      />
                      {local?.llama?.running
                        ? tx('Online', '服务在线')
                        : local?.llama?.binary
                          ? tx('Ready', '已就绪')
                          : tx('Not Set', '未配置')}
                    </span>
                  </div>
                  <p className="mt-0.5 truncate font-mono text-[11.5px] text-ink-3">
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
              className="surface-card flex flex-col justify-between p-3.5"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="grid size-8 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink">
                      <HugeiconsIcon icon={HardDriveIcon} className="h-4 w-4" />
                    </div>
                    <div>
                      <div className="flex items-center gap-2">
                        <h3 className="font-mono text-[13.5px] font-semibold text-ink">{m.alias}</h3>
                        <span className="rounded-md bg-surface-3 px-1.5 py-0.5 text-[11.5px] font-medium leading-none text-ink-2">
                          {tx('Self-Hosted', '自有主机')}
                        </span>
                      </div>
                      <p className="mt-0.5 text-[12px] text-ink-3">
                        SSH Linux · {tx('Disk free', '磁盘空闲')} <span className="font-mono">{m.disk_gib} GB</span>
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => void removeSsh(m.id, m.alias)}
                    className="rounded-md p-1.5 text-ink-4 hover:bg-err-soft hover:text-err"
                    title={tx('Remove host', '移除机器')}
                  >
                    <HugeiconsIcon icon={Delete02Icon} className="h-3.5 w-3.5" />
                  </button>
                </div>
                <div className="mt-2.5 space-y-1">
                  {m.devices.map((g) => (
                    <div
                      key={g.uuid}
                      className="flex items-center justify-between rounded-md border border-line/80 bg-surface px-2.5 py-1.5 text-[12px]"
                    >
                      <span className="font-medium text-ink">
                        GPU {g.index} · {g.name}
                      </span>
                      <span className="font-mono text-[11.5px] text-ink-3">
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
      <section className="space-y-2.5">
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
          <h2 className="text-[13px] font-medium text-ink-3">
            {readyClouds.length > 0
              ? tx(`Connected Cloud GPUs (${readyClouds.length})`, `已连接云算力 (${readyClouds.length})`)
              : tx(`Starter Cloud GPUs (${primaryClouds.length})`, `推荐入门云算力 (${primaryClouds.length})`)}
          </h2>
          <div className="flex items-center gap-3">
            {state.status_probes_paused && (
              <span className="text-[12px] text-warn">{tx('Auto cloud probing paused', '云端状态自动探测已暂停')}</span>
            )}
            {secondaryClouds.length > 0 && (
              <button
                type="button"
                onClick={() => setShowMoreClouds((v) => !v)}
                className="inline-flex items-center gap-1 text-[12.5px] font-medium text-ink-3 hover:text-ink"
              >
                {showMoreClouds ? <HugeiconsIcon icon={ArrowDown01Icon} className="h-3.5 w-3.5" /> : <HugeiconsIcon icon={ArrowRight01Icon} className="h-3.5 w-3.5" />}
                {showMoreClouds
                  ? tx('Hide unconfigured providers', '收起未配置平台')
                  : tx(`More cloud providers (${secondaryClouds.length})`, `更多可选云平台 (${secondaryClouds.length})`)}
              </button>
            )}
          </div>
        </div>
        <div className="grid grid-cols-[repeat(auto-fill,minmax(295px,1fr))] items-start gap-3">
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
                className="surface-card relative flex flex-col gap-2.5 p-3.5"
              >
                <div className="flex items-start justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="grid size-8 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink-2">
                      <BrandLogo text={[p.id, p.name, p.url]} fallback={CloudIcon} size={18} scope="provider" />
                    </span>
                    <div className="min-w-0">
                      <h3
                        className="truncate text-[13.5px] font-semibold leading-tight text-ink"
                        title={isColabPool ? tx('Google Colab Multi-Account Pool', 'Google Colab 多账号池') : tProvider(p.id, p.name)}
                      >
                        {isColabPool ? tx('Colab Account Pool', 'Colab 多账号池') : tProvider(p.id, p.name)}
                      </h3>
                      <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[11.5px] leading-tight text-ink-3 tabular-nums">
                        <span
                          className="truncate text-ink-2"
                          title={
                            hourlyRate !== null && hourlyRate === 0 && snap?.quota?.unit === 'CU'
                              ? `${quotaText} · 0 CU/h`
                              : quotaText
                          }
                        >
                          {quotaText}
                          {hourlyRate !== null && hourlyRate === 0 && snap?.quota?.unit === 'CU' ? ' · 0/h' : ''}
                        </span>
                        {snap?.checked_at && (
                          <span className="shrink-0 text-ink-4">· {formatRelativeTime(snap.checked_at)}</span>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="flex shrink-0 items-center gap-1">
                    {!isColabPool && (
                      <span className="rounded-md bg-surface-3 px-1.5 py-0.5 font-mono text-[11.5px] font-medium text-ink-2 tabular-nums">
                        {p.vram_gib}G
                      </span>
                    )}
                    {isColabPool && (
                      <div className="relative" ref={colabPopoverRef}>
                        <button
                          type="button"
                          onClick={() => void openColabPopover()}
                          className={`inline-flex items-center gap-1 rounded-md border px-1.5 py-0.5 text-[11.5px] font-medium transition-colors ${
                            colabPopoverOpen
                              ? 'border-ink solid'
                              : 'border-line bg-surface text-ink-2 hover:border-ink hover:text-ink'
                          }`}
                          title={tx('Configure Colab GPU fallback order, keepalive, and CU safety valves', '配置 Colab 自定义抢卡顺序、保活与安全阀')}
                        >
                          <HugeiconsIcon icon={Settings02Icon} className="h-3 w-3" />
                          {tx('Policy', '策略')}
                        </button>

                        {colabPopoverOpen && (
                          <div className="absolute right-0 top-7 z-40 w-[312px] rounded-lg border border-line-2 bg-surface p-3 space-y-2.5">
                            <div className="flex items-center justify-between border-b border-surface-3 pb-2">
                              <span className="text-[13px] font-semibold text-ink">{tx('Colab Scheduling & Safety', 'Colab 调度与安全阀')}</span>
                              <button
                                type="button"
                                onClick={() => setColabPopoverOpen(false)}
                                className="btn btn-quiet size-6"
                                aria-label={tx('Close', '关闭')}
                              >
                                <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
                              </button>
                            </div>

                            {loadingColab ? (
                              <div className="py-3 text-center text-[12.5px] text-ink-4">{tx('Loading policy…', '加载策略中…')}</div>
                            ) : (
                              <>
                                <div className="space-y-1.5">
                                  <div className="flex items-center justify-between text-[12px] text-ink-3">
                                    <span className="font-medium text-ink-2">{tx('GPU Priority Order', '自定义抢卡顺序')}</span>
                                    <span>{tx('Reorder / Edit', '调序 / 增删')}</span>
                                  </div>
                                  <div className="flex flex-wrap items-center gap-1">
                                    {colabForm.gpu_order.map((gpu, idx) => (
                                      <span
                                        key={gpu}
                                        className="inline-flex items-center gap-0.5 rounded-md border border-line-2 bg-surface-2 px-1.5 py-0.5 font-mono text-[12px] text-ink"
                                      >
                                        <button
                                          type="button"
                                          disabled={idx === 0}
                                          onClick={() => moveColabGpu(idx, -1)}
                                          className="text-ink-4 hover:text-ink disabled:opacity-25"
                                          aria-label={tx(`Move ${gpu} earlier`, `前移 ${gpu}`)}
                                        >
                                          <HugeiconsIcon icon={ArrowLeft01Icon} className="h-2.5 w-2.5" />
                                        </button>
                                        <span className="px-0.5 font-semibold">{gpu}</span>
                                        <button
                                          type="button"
                                          disabled={idx === colabForm.gpu_order.length - 1}
                                          onClick={() => moveColabGpu(idx, 1)}
                                          className="text-ink-4 hover:text-ink disabled:opacity-25"
                                          aria-label={tx(`Move ${gpu} later`, `后移 ${gpu}`)}
                                        >
                                          <HugeiconsIcon icon={ArrowRight01Icon} className="h-2.5 w-2.5" />
                                        </button>
                                        {colabForm.gpu_order.length > 1 && (
                                          <button
                                            type="button"
                                            onClick={() => removeColabGpu(gpu)}
                                            className="ml-0.5 text-ink-4 hover:text-err"
                                            aria-label={tx(`Remove ${gpu}`, `移除 ${gpu}`)}
                                            title={tx(`Remove ${gpu} from priority list`, `从抢卡列表移除 ${gpu}`)}
                                          >
                                            <HugeiconsIcon icon={Cancel01Icon} className="h-2.5 w-2.5" />
                                          </button>
                                        )}
                                      </span>
                                    ))}
                                  </div>

                                  {candidateGpus.length > 0 && (
                                    <div className="flex flex-wrap items-center gap-1 text-[11.5px]">
                                      <span className="text-ink-4">{tx('Add:', '可添加：')}</span>
                                      {candidateGpus.map((gpu) => (
                                        <button
                                          key={gpu}
                                          type="button"
                                          onClick={() => addColabGpu(gpu)}
                                          className="rounded border border-dashed border-line-2 bg-surface px-1.5 py-0.5 font-mono text-ink-2 transition-colors hover:border-ink hover:text-ink"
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
                                      className="min-w-0 flex-1 rounded-md border border-line-2 px-2 py-1 font-mono text-[12px] text-ink outline-none placeholder:font-sans placeholder:text-ink-4 focus:border-ink"
                                    />
                                    <button
                                      type="button"
                                      disabled={!customGpuInput.trim()}
                                      onClick={() => addColabGpu(customGpuInput)}
                                      className="rounded-md border border-line-2 bg-surface-2 px-2 py-1 text-[12px] font-medium text-ink hover:border-ink disabled:opacity-35"
                                    >
                                      {tx('Add', '添加')}
                                    </button>
                                  </div>
                                </div>

                                <div className="space-y-1.5 border-t border-surface-3 pt-2 text-[12.5px]">
                                  <label className="flex cursor-pointer items-center justify-between gap-2">
                                    <span className="text-ink-2">{tx('Dual Keepalive Heartbeat', '双层保活心跳')}</span>
                                    <input
                                      type="checkbox"
                                      checked={colabForm.keepalive_enabled}
                                      onChange={(e) =>
                                        setColabForm((prev) => ({ ...prev, keepalive_enabled: e.target.checked }))
                                      }
                                      className="accent-ink"
                                    />
                                  </label>

                                  <div className="flex items-center justify-between gap-2">
                                    <span className="text-ink-2">{tx('Idle Auto-Release', '无请求空闲释卡')}</span>
                                    <div className="inline-flex rounded-md border border-line bg-surface-2 p-0.5">
                                      {IDLE_RELEASE_PRESETS.map((opt) => (
                                        <button
                                          key={opt.sec}
                                          type="button"
                                          onClick={() =>
                                            setColabForm((prev) => ({ ...prev, idle_release_sec: opt.sec }))
                                          }
                                          className={`rounded px-1.5 py-0.5 font-mono text-[11.5px] transition-colors ${
                                            colabForm.idle_release_sec === opt.sec
                                              ? 'solid'
                                              : 'text-ink-3 hover:text-ink'
                                          }`}
                                        >
                                          {isZh && opt.labelZh ? opt.labelZh : opt.label}
                                        </button>
                                      ))}
                                    </div>
                                  </div>

                                  <div className="flex items-center justify-between gap-2">
                                    <span className="text-ink-2">{tx('Low-CU Cutoff Floor', '余额熔断底线 (CU)')}</span>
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
                                      className="w-16 rounded-md border border-line-2 px-2 py-0.5 text-right font-mono text-[12px] text-ink outline-none focus:border-ink"
                                    />
                                  </div>

                                  <label className="flex cursor-pointer items-center justify-between gap-2">
                                    <span className="text-ink-2">{tx('Release GPU on service stop', '停机自动释放 GPU 停扣费')}</span>
                                    <input
                                      type="checkbox"
                                      checked={colabForm.release_on_stop}
                                      onChange={(e) =>
                                        setColabForm((prev) => ({ ...prev, release_on_stop: e.target.checked }))
                                      }
                                      className="accent-ink"
                                    />
                                  </label>

                                  <label className="flex cursor-pointer items-center justify-between gap-2">
                                    <span className="text-ink-2">{tx('Google Drive SHA256 Cache', 'Google Drive SHA256 缓存')}</span>
                                    <input
                                      type="checkbox"
                                      checked={colabForm.drive_cache}
                                      onChange={(e) =>
                                        setColabForm((prev) => ({ ...prev, drive_cache: e.target.checked }))
                                      }
                                      className="accent-ink"
                                    />
                                  </label>
                                </div>

                                <div className="flex justify-end gap-1.5 border-t border-surface-3 pt-2">
                                  <button
                                    type="button"
                                    onClick={() => setColabPopoverOpen(false)}
                                    className="rounded-md border border-line px-2.5 py-1 text-[12px] text-ink-2 hover:bg-surface-2"
                                  >
                                    {tx('Cancel', '取消')}
                                  </button>
                                  <button
                                    type="button"
                                    disabled={savingColab}
                                    onClick={() => void saveColabSettings()}
                                    className="rounded-md solid px-3 py-1 text-[12px] font-medium disabled:opacity-40"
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

                <p className="line-clamp-2 text-[12px] leading-[1.45] text-ink-3">
                  {isColabPool
                    ? tx(
                        'Free accounts automatically run T4 15G; Pro/Ultra accounts schedule high-VRAM GPUs in your priority order across multiple accounts.',
                        '免费号自动跑 T4 15G，付费 Pro/Ultra 号按自定义卡序调度高显存并支持多账号并行。',
                      )
                    : tProviderNote(p.id, p.note)}
                </p>

                <div className="flex flex-wrap items-center gap-1.5">
                  {isColabPool && (
                    <span className="rounded-md bg-surface-3 px-1.5 py-0.5 font-mono text-[11.5px] font-medium leading-snug text-ink-2 tabular-nums">
                      15–96G
                    </span>
                  )}
                  <span
                    className={`rounded-md px-1.5 py-0.5 text-[11.5px] font-medium leading-snug ${
                      isColabPool
                        ? 'bg-warn-soft text-warn'
                        : 'bg-info-soft text-info'
                    }`}
                  >
                    {isColabPool ? tx('Free T4 + CU', '免费T4 + 按CU') : tx('Free Quota', '免费配额')}
                  </span>
                  <span
                    className={`rounded-md px-1.5 py-0.5 text-[11.5px] font-medium leading-snug ${
                      loginInfo.tone === 'ok'
                        ? 'bg-ok-soft text-ok'
                        : loginInfo.tone === 'warn'
                          ? 'bg-err-soft text-err'
                          : 'bg-surface-3 text-ink-3'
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
                    className={`rounded-md px-1.5 py-0.5 text-[11.5px] font-medium leading-snug ${
                      effectiveRuntime === 'running'
                        ? 'bg-ok-soft text-ok'
                        : 'bg-surface-3 text-ink-3'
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
                      className={`rounded-md px-1.5 py-0.5 text-[11.5px] font-medium leading-snug tabular-nums ${
                        poolState === 'full'
                          ? 'bg-err-soft text-err'
                          : poolState === 'tight'
                            ? 'bg-warn-soft text-warn'
                            : poolState === 'available'
                              ? 'bg-ok-soft text-ok'
                              : 'bg-surface-3 text-ink-3'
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
                    <span className="rounded-md bg-warn-soft px-1.5 py-0.5 font-mono text-[11.5px] font-medium leading-snug text-warn tabular-nums">
                      {hourlyRate.toFixed(2)} {snap?.quota?.unit === 'credits' ? tx('cr/h', '积分/h') : 'CU/h'}
                    </span>
                  )}
                </div>

                {isColabPool && accounts.length > 0 && (
                  <div className="max-h-[144px] divide-y divide-line/60 overflow-y-auto rounded-md border border-line/70 bg-surface px-2.5 py-0.5">
                    {accounts.map((acc) => {
                      const isEnabled = acc.enabled !== false && !disabledAccounts.has(acc.id);
                      const isFree = acc.tier === 'free' || (acc.login === 'ready' && acc.balance !== null && acc.balance < 0.5);
                      return (
                        <div
                          key={acc.id}
                          className="group flex items-center justify-between gap-1.5 py-1.5 text-[11.5px] tabular-nums"
                        >
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span
                              className={`h-1.5 w-1.5 shrink-0 rounded-full ${
                                acc.login === 'expired'
                                  ? 'bg-err'
                                  : !isEnabled
                                    ? 'bg-line-2'
                                    : acc.running
                                      ? 'bg-ok'
                                      : 'bg-ink-4'
                              }`}
                            />
                            <span
                              className={`truncate font-mono ${
                                isEnabled ? 'text-ink-2' : 'text-ink-4 line-through'
                              }`}
                            >
                              {acc.label}
                            </span>
                            {acc.accelerators.length > 0 ? (
                              <span className="shrink-0 rounded bg-ok-soft px-1 py-0.5 font-mono text-[10.5px] font-medium leading-none text-ok">
                                {acc.accelerators.join('/')}
                              </span>
                            ) : isFree ? (
                              <span className="shrink-0 rounded bg-surface-3 px-1 py-0.5 text-[10.5px] leading-none text-ink-3">{tx('Free T4', '免费T4')}</span>
                            ) : acc.plan === 'pro_plus' ? (
                              <span
                                className="shrink-0 rounded bg-info-soft px-1 py-0.5 font-mono text-[10.5px] font-medium leading-none text-info"
                                title={acc.eligible_gpus?.length ? tx(`Eligible GPUs: ${acc.eligible_gpus.join('/')}`, `支持卡型：${acc.eligible_gpus.join('/')}`) : undefined}
                              >
                                Pro+
                              </span>
                            ) : acc.plan === 'pro' ? (
                              <span
                                className="shrink-0 rounded bg-info-soft px-1 py-0.5 font-mono text-[10.5px] font-medium leading-none text-info"
                                title={acc.eligible_gpus?.length ? tx(`Eligible GPUs: ${acc.eligible_gpus.join('/')}`, `支持卡型：${acc.eligible_gpus.join('/')}`) : undefined}
                              >
                                Pro
                              </span>
                            ) : null}
                          </div>

                          <div className="flex shrink-0 items-center gap-1">
                            {acc.login === 'expired' ? (
                              <button
                                type="button"
                                onClick={() => openColabAuthModal(acc.label, true)}
                                className="rounded border border-err-line bg-err-soft px-1.5 py-0.5 text-[11px] font-medium leading-none text-err transition-colors hover:bg-err-soft"
                              >
                                {tx('Re-auth', '重授')}
                              </button>
                            ) : (
                              <>
                                <span className="font-mono text-[11.5px] text-ink-2">
                                  {acc.balance !== null ? (
                                    <>
                                      {acc.balance.toFixed(1)} CU
                                      {acc.hourly !== null && acc.hourly > 0 && (
                                        <span className="ml-1 text-warn">· {acc.hourly.toFixed(2)}/h</span>
                                      )}
                                    </>
                                  ) : (
                                    <span className="font-sans text-ink-4">{tx('Unknown', '未知')}</span>
                                  )}
                                </span>
                                <button
                                  type="button"
                                  disabled={togglingAcc === acc.id}
                                  onClick={() => void toggleColabAccountEnabled(acc.id, isEnabled)}
                                  className={`rounded px-1 py-0.5 text-[11px] font-medium leading-none transition-colors ${
                                    isEnabled
                                      ? 'text-ink-4 hover:bg-surface-3 hover:text-ink'
                                      : 'bg-warn-soft text-warn hover:bg-warn-soft'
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
                              className="rounded p-0.5 text-ink-4 opacity-70 transition-colors hover:bg-err-soft hover:text-err group-hover:opacity-100"
                              title={tx(`Remove ${acc.label}`, `移除 ${acc.label}`)}
                            >
                              <HugeiconsIcon icon={Delete02Icon} className="h-3 w-3" />
                            </button>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-1.5 border-t border-line/70 pt-2.5">
                  {isColabPool && (
                    <button
                      type="button"
                      onClick={() => openColabAuthModal('', false)}
                      className="inline-flex items-center gap-1 rounded-md border border-line bg-surface px-2 py-1 text-[12px] font-medium text-ink transition-colors hover:border-ink"
                    >
                      <HugeiconsIcon icon={PlusSignIcon} className="h-3 w-3" />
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
                        className={`whitespace-nowrap rounded-md border px-2 py-1 text-[12px] font-medium transition-colors ${
                          snap?.login === 'ready'
                            ? 'border-line bg-surface text-ink-2 hover:border-ink hover:text-ink'
                            : 'border-ink solid'
                        }`}
                        title={tx('Recommended: paste official ModelScope Access Token (no DevTools, no captcha, auto-refresh)', '推荐：粘贴魔搭官方 Access Token（免 F12、免滑块、过期自动续登）')}
                      >
                        {snap?.login === 'ready' ? tx('Update Token', 'Token 续授') : tx('Token Login', 'Token 登录')}
                      </button>
                      <button
                        type="button"
                        disabled={loginBusy === 'modelscope'}
                        onClick={() => void triggerLogin('modelscope')}
                        className="whitespace-nowrap rounded-md border border-line bg-surface px-2 py-1 text-[12px] text-ink-3 hover:border-ink hover:text-ink disabled:opacity-45"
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
                        className="rounded-md border border-line bg-surface px-2 py-1 text-[12px] text-ink-3 hover:border-ink hover:text-ink"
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
                      className={`rounded-md border px-2.5 py-1 text-[12px] font-medium transition-colors disabled:opacity-45 ${
                        snap?.login === 'ready'
                          ? 'border-line bg-surface text-ink-2 hover:border-ink hover:text-ink'
                          : 'border-ink solid'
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
                        className={`whitespace-nowrap rounded-md border px-2 py-1 text-[12px] font-medium transition-colors ${
                          snap?.login === 'ready'
                            ? 'border-line bg-surface text-ink-2 hover:border-ink hover:text-ink'
                            : 'border-ink solid'
                        }`}
                        title={tx('Recommended: authorize via official AMD RCC device link (cookie-free, works on phone & headless Linux)', '推荐：通过 AMD 官方一次性链接授权（免 Cookie、支持手机/无头 Linux 跨设备确认）')}
                      >
                        {snap?.login === 'ready' ? tx('Re-auth RCC', 'RCC 重授') : tx('RCC Link Auth', '官方链接授权')}
                      </button>
                      <button
                        type="button"
                        disabled={loginBusy === 'radeon'}
                        onClick={() => void triggerLogin('radeon')}
                        className="whitespace-nowrap rounded-md border border-line bg-surface px-2 py-1 text-[12px] text-ink-3 hover:border-ink hover:text-ink disabled:opacity-45"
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
                        className="rounded-md border border-line bg-surface px-2 py-1 text-[12px] text-ink-3 hover:border-ink hover:text-ink"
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
                      className="ml-auto inline-flex items-center gap-1 text-[12px] text-ink-3 transition-colors hover:text-ink"
                    >
                      {tx('Console', '控制台')}
                      <HugeiconsIcon icon={LinkSquare01Icon} className="h-3 w-3" />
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
          className="modal-scrim"
          onClick={() => setColabAuthOpen(false)}
        >
          <form
            onSubmit={completeColabOAuth}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] modal-panel space-y-4 p-6"
          >
            <div className="modal-head">
              <div className="flex items-center gap-2">
                <HugeiconsIcon icon={SquareLock01Icon} className="h-4 w-4 text-ink" />
                <h3 className="text-[15px] font-semibold text-ink">
                  {colabAuthLocked
                    ? tx(`Re-authorize Colab Account · ${colabAuthLabel}`, `重新授权 Colab 账号 · ${colabAuthLabel}`)
                    : tx('Add Google Colab Account', '添加 Google Colab 账号')}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => setColabAuthOpen(false)}
                className="btn btn-quiet size-8"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3">
              <div className="space-y-1">
                <label className="text-[14px] font-medium text-ink-2">{tx('Local Account Alias (saved locally only)', '本地账号代号（仅保存在本机）')}</label>
                <div className="flex items-center gap-2">
                  <input
                    type="text"
                    required
                    disabled={colabAuthLocked || Boolean(colabAuthUrl)}
                    value={colabAuthLabel}
                    onChange={(e) => setColabAuthLabel(e.target.value)}
                    placeholder={tx('e.g. account4 or free-t4-1', '如 account4 或 free-t4-1')}
                    className="min-w-0 flex-1 rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink disabled:bg-surface-2 disabled:text-ink-3"
                  />
                  <button
                    type="button"
                    disabled={!colabAuthLabel.trim() || colabAuthBusy === 'start'}
                    onClick={() => void startColabOAuth()}
                    className="shrink-0 rounded-lg solid px-3.5 py-2 text-[14px] font-medium transition-colors disabled:opacity-40"
                  >
                    {colabAuthBusy === 'start'
                      ? tx('Generating…', '生成中…')
                      : colabAuthUrl
                        ? tx('Regenerate', '重新生成')
                        : tx('Get Auth Link', '生成授权链接')}
                  </button>
                </div>
                <p className="text-[14px] text-ink-3">
                  {tx(
                    'Both free and Pro/Ultra Google accounts work: free accounts automatically target T4, while paid accounts schedule in parallel by highest CU balance.',
                    '免费与付费 Google 账号均可加入：免费号自动优先跑 T4，付费 Pro/Ultra 号按余额择优并行调度。',
                  )}
                </p>
              </div>

              {colabAuthUrl && (
                <div className="space-y-3 rounded-lg border border-line bg-surface-2 p-3.5">
                  <div className="space-y-1.5">
                    <div className="text-[14px] font-medium text-ink">{tx('Step 1: Approve in your target Google account browser', '第 1 步：在目标 Google 账号浏览器中同意授权')}</div>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => openExternalUrl(colabAuthUrl)}
                        className="inline-flex items-center gap-1.5 rounded-lg solid px-3 py-1.5 text-[14px] font-medium"
                      >
                        {tx('Open Google Auth Page', '打开 Google 授权页')}
                        <HugeiconsIcon icon={LinkSquare01Icon} className="h-3.5 w-3.5" />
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
                        className="inline-flex items-center gap-1.5 rounded-lg border border-line-2 bg-surface px-3 py-1.5 text-[14px] font-medium text-ink hover:border-ink"
                      >
                        {copiedAuthUrl ? (
                          <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" />
                        ) : (
                          <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />
                        )}
                        {copiedAuthUrl ? tx('Link Copied', '已复制链接') : tx('Copy Link (Multi-Profile)', '复制链接（切多账号窗口）')}
                      </button>
                    </div>
                  </div>

                  <div className="space-y-1.5 border-t border-line pt-2.5">
                    <label className="text-[14px] font-medium text-ink">{tx('Step 2: Paste the authorization code returned by Google', '第 2 步：粘贴 Google 页面返回的授权码')}</label>
                    <input
                      type="text"
                      required
                      autoFocus
                      value={colabAuthCode}
                      onChange={(e) => setColabAuthCode(e.target.value)}
                      placeholder={tx('Paste the full code starting with 4/0A...', '粘贴 4/0A... 开头的完整授权码')}
                      className="w-full rounded-lg border border-line-2 bg-surface px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
                    />
                  </div>
                </div>
              )}
            </div>

            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => setColabAuthOpen(false)}
                className="rounded-lg border border-line px-3.5 py-2 text-[14px] font-medium text-ink-2"
              >
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={!colabAuthUrl || !colabAuthCode.trim() || colabAuthBusy === 'complete'}
                className="rounded-lg solid px-4 py-2 text-[14px] font-medium disabled:opacity-40"
              >
                {colabAuthBusy === 'complete' ? tx('Binding…', '正在绑定…') : tx('Complete Setup', '完成绑定')}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* Add compute node: pick the kind of machine, then hand over to its own sign-in flow */}
      {addNodeOpen && (
        <div className="modal-scrim" onClick={() => setAddNodeOpen(false)}>
          <div onClick={(e) => e.stopPropagation()} className="modal-panel max-h-[85dvh] w-full max-w-[560px] gap-4 p-6">
            <div className="modal-head">
              <div className="space-y-1">
                <h3 className="modal-title">
                  <HugeiconsIcon icon={ServerStack01Icon} className="h-4 w-4 text-ink" />
                  {tx('Add compute node', '添加算力节点')}
                </h3>
                <p className="modal-desc">
                  {tx(
                    'Pick the kind of machine to attach. Each option continues in its own sign-in or setup step.',
                    '选择要接入的机器类型，随后进入对应的登录或配置步骤。',
                  )}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setAddNodeOpen(false)}
                className="text-ink-3 transition-colors hover:text-ink"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>

            <div className="grid grid-cols-1 gap-3 overflow-y-auto sm:grid-cols-2">
              {nodeTypes.map((type) => (
                <button
                  key={type.id}
                  type="button"
                  onClick={() => {
                    setAddNodeOpen(false);
                    type.action();
                  }}
                  className="node-type-card"
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span className="grid size-7 shrink-0 place-items-center rounded-md border border-line/70 bg-surface-2 text-ink-2">
                      <BrandLogo text={type.brands} fallback={type.icon} size={16} scope="provider" />
                    </span>
                    <span className="truncate text-[13.5px] font-semibold text-ink">{type.name}</span>
                  </div>
                  <p className="line-clamp-2 text-[12.5px] leading-snug text-ink-3">{type.note}</p>
                  <div className="modal-foot mt-auto">
                    <span className="truncate text-[12px] text-ink-4">{type.cost}</span>
                    {type.connected ? (
                      <span className="chip chip-ok shrink-0">{tx('Connected', '已连接')}</span>
                    ) : (
                      <HugeiconsIcon icon={ArrowUpRight01Icon} className="h-3.5 w-3.5 shrink-0 text-ink-4" />
                    )}
                  </div>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Add SSH Machine Modal */}
      {sshModalOpen && (
        <div
          className="modal-scrim"
          onClick={() => setSshModalOpen(false)}
        >
          <form
            onSubmit={addSshMachine}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[440px] modal-panel space-y-4 p-6"
          >
            <div className="modal-head">
              <h3 className="text-[15px] font-semibold text-ink">{tx('Add Self-Hosted NVIDIA SSH Machine', '添加自有 NVIDIA SSH 机器')}</h3>
              <button
                type="button"
                onClick={() => setSshModalOpen(false)}
                className="btn btn-quiet size-8"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[14px] font-medium text-ink-2">{tx('SSH hostname or ~/.ssh/config alias', 'SSH 主机名或 ~/.ssh/config 别名')}</label>
              <input
                type="text"
                required
                autoFocus
                value={sshAlias}
                onChange={(e) => setSshAlias(e.target.value)}
                placeholder={tx('e.g. ubuntu@192.168.1.50 or gpu-box', '例如 ubuntu@192.168.1.50 或 gpu-box')}
                className="w-full rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
              />
              <p className="text-[14px] text-ink-3">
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
                className="rounded-lg border border-line px-3.5 py-2 text-[14px] font-medium text-ink-2"
              >
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={sshBusy || !sshAlias.trim()}
                className="rounded-lg solid px-4 py-2 text-[14px] font-medium disabled:opacity-40"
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
          className="modal-scrim"
          onClick={() => setLocalModalOpen(false)}
        >
          <form
            onSubmit={saveLocalSettings}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] modal-panel space-y-4 p-6"
          >
            <div className="modal-head">
              <h3 className="text-[15px] font-semibold text-ink">{tx('Local Inference Engine Settings', '本机推理引擎设置')}</h3>
              <button
                type="button"
                onClick={() => setLocalModalOpen(false)}
                className="btn btn-quiet size-8"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-3">
              <div className="space-y-1">
                <label className="text-[14px] font-medium text-ink-2">{tx('Preferred Engine', '优先引擎')}</label>
                <select
                  value={localForm.engine}
                  onChange={(e) => setLocalForm({ ...localForm, engine: e.target.value as LocalRuntimeSettings['engine'] })}
                  className="w-full rounded-lg border border-line-2 bg-surface px-3 py-2 text-[14px] outline-none focus:border-ink"
                >
                  <option value="auto">{tx('Auto (prefer running Ollama)', '自动选择（优先运行中的 Ollama）')}</option>
                  <option value="ollama">Ollama</option>
                  <option value="llama.cpp">llama-server (llama.cpp)</option>
                </select>
              </div>
              <div className="space-y-1">
                <label className="text-[14px] font-medium text-ink-2">{tx('Local Ollama URL', '本机 Ollama 地址')}</label>
                <input
                  type="text"
                  value={localForm.ollama_url}
                  onChange={(e) => setLocalForm({ ...localForm, ollama_url: e.target.value })}
                  placeholder="http://127.0.0.1:11434"
                  className="w-full rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[14px] font-medium text-ink-2">{tx('llama-server Executable Path (optional)', 'llama-server 可执行文件路径（可选）')}</label>
                <input
                  type="text"
                  value={localForm.llama_server_path}
                  onChange={(e) => setLocalForm({ ...localForm, llama_server_path: e.target.value })}
                  placeholder={tx('Leave blank to search PATH, or enter full path to llama-server', '留空自动搜索 PATH，或填入 llama-server 完整路径')}
                  className="w-full rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
                />
              </div>
              <div className="space-y-1">
                <label className="text-[14px] font-medium text-ink-2">{tx('Existing Local OpenAI-Compatible Endpoint (optional)', '已有本机 OpenAI 兼容服务地址（可选）')}</label>
                <input
                  type="text"
                  value={localForm.llama_url}
                  onChange={(e) => setLocalForm({ ...localForm, llama_url: e.target.value })}
                  placeholder={tx('e.g. http://127.0.0.1:8080', '例如 http://127.0.0.1:8080')}
                  className="w-full rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
                />
              </div>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setLocalModalOpen(false)}
                className="rounded-lg border border-line px-3.5 py-2 text-[14px] font-medium text-ink-2"
              >
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={savingLocal}
                className="rounded-lg solid px-4 py-2 text-[14px] font-medium disabled:opacity-40"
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
          className="modal-scrim"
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
            className="w-full max-w-[460px] modal-panel space-y-4 p-6"
          >
            <div className="modal-head">
              <div className="flex items-center gap-2">
                <HugeiconsIcon icon={SquareLock01Icon} className="h-4 w-4 text-ink" />
                <h3 className="text-[15px] font-semibold text-ink">{tx('ModelScope · Official Access Token', '魔搭 ModelScope · 官方 Token 登录')}</h3>
              </div>
              <button
                type="button"
                disabled={msTokenBusy}
                onClick={() => setMsTokenModalOpen(false)}
                className="btn btn-quiet size-8"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>
            <p className="text-[14px] leading-relaxed text-ink-3">
              {tx(
                'Zero DevTools, zero captcha: exchanges your official ModelScope Access Token for a Notebook session stored locally with automatic re-login on expiry (covers both NVIDIA 24G and AMD 192G).',
                '免 F12 抓 Cookie、免滑块验证：使用魔搭官方访问令牌自动换取 Notebook 会话并本地安全保存，会话过期时自动无感续登（同时覆盖 NVIDIA 24G 与 AMD 192G）。',
              )}
            </p>
            <div className="flex items-center justify-between modal-step">
              <span className="text-ink-2">{tx('Step 1: Copy your token from ModelScope', '第 1 步：前往魔搭访问令牌页复制令牌')}</span>
              <button
                type="button"
                onClick={() => openExternalUrl('https://modelscope.cn/my/access/token')}
                className="inline-flex items-center gap-1 rounded-lg border border-line-2 bg-surface px-2.5 py-1 text-[14px] font-medium text-ink hover:border-ink"
              >
                {tx('Open Token Page', '打开令牌页')}
                <HugeiconsIcon icon={LinkSquare01Icon} className="h-3 w-3" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[14px] font-medium text-ink-2">{tx('Step 2: Paste your ModelScope Access Token', '第 2 步：粘贴魔搭访问令牌 (Access Token)')}</label>
              <input
                type="password"
                required
                autoFocus
                value={msTokenText}
                onChange={(e) => setMsTokenText(e.target.value)}
                placeholder={tx('Paste ms-... or ModelScope access token', '粘贴 ms-... 或魔搭访问令牌')}
                className="w-full rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
              />
            </div>
            <div className="modal-foot">
              <button
                type="button"
                disabled={msTokenBusy}
                onClick={() => {
                  setMsTokenModalOpen(false);
                  void startRemoteBrowserLogin('modelscope');
                }}
                className="text-[14px] text-ink-3 hover:text-ink underline underline-offset-2"
              >
                {tx('Use Remote Login Window', '改用远程登录窗')}
              </button>
              <div className="flex gap-2">
                <button
                  type="button"
                  disabled={msTokenBusy}
                  onClick={() => setMsTokenModalOpen(false)}
                  className="rounded-lg border border-line px-3.5 py-2 text-[14px] font-medium text-ink-2"
                >
                  {tx('Cancel', '取消')}
                </button>
                <button
                  type="submit"
                  disabled={msTokenBusy || !msTokenText.trim()}
                  className="rounded-lg solid px-4 py-2 text-[14px] font-medium disabled:opacity-40"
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
          className="modal-scrim"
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
            className="modal-panel space-y-4 p-5"
          >
            <div className="modal-head">
              <div>
                <h3 className="text-[15px] font-semibold text-ink">
                  {cookieModalProvider === 'modelscope' ? tx('ModelScope', '魔搭 ModelScope') : 'AMD Radeon Cloud'} ·{''}
                  {tx('Headless Cookie Import', '无头 Cookie 导入')}
                </h3>
                <p className="mt-0.5 text-[14px] text-ink-3">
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
                className="btn btn-quiet size-8"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>
            <div className="space-y-1.5">
              <label className="text-[14px] font-medium text-ink-2">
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
                className="w-full rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
              />
            </div>
            <div className="flex justify-end gap-2">
              <button
                type="button"
                disabled={cookieBusy}
                onClick={() => setCookieModalProvider(null)}
                className="rounded-lg border border-line px-3.5 py-2 text-[14px] font-medium text-ink-2"
              >
                {tx('Cancel', '取消')}
              </button>
              <button
                type="submit"
                disabled={cookieBusy || !cookieText.trim()}
                className="rounded-lg solid px-4 py-2 text-[14px] font-medium disabled:opacity-40"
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
          className="modal-scrim"
          onClick={() => {
            stopRccPolling();
            setRccModalOpen(false);
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] modal-panel space-y-4 p-6"
          >
            <div className="modal-head">
              <div className="flex items-center gap-2">
                <HugeiconsIcon icon={SquareLock01Icon} className="h-4 w-4 text-ink" />
                <h3 className="text-[15px] font-semibold text-ink">{tx('Radeon Cloud Official Device Link (RCC)', 'Radeon Cloud 官方链接授权 (RCC)')}</h3>
              </div>
              <button
                type="button"
                onClick={() => {
                  stopRccPolling();
                  setRccModalOpen(false);
                }}
                className="text-ink-3 hover:text-ink"
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>
            <p className="text-[14px] leading-relaxed text-ink-3">
              {tx(
                'Uses AMD official one-time device authorization — no browser Cookie extraction needed. Confirm on any desktop or phone browser (ideal for headless Linux / Meta Muse).',
                '使用 AMD 官方一次性设备授权通道，无需提取浏览器 Cookie，在任意电脑或手机浏览器确认即可自动接入（支持无头 Linux / Meta Muse）。',
              )}
            </p>
            {rccUrl && (
              <div className="space-y-2.5 rounded-lg border border-line bg-surface-2 p-3.5">
                <div className="truncate font-mono text-[14px] text-ink-2" title={rccUrl}>
                  {rccUrl}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => openExternalUrl(rccUrl)}
                    className="inline-flex items-center gap-1.5 rounded-lg solid px-3 py-1.5 text-[14px] font-medium"
                  >
                    {tx('Open AMD Auth Page', '打开 AMD 授权页')}
                    <HugeiconsIcon icon={LinkSquare01Icon} className="h-3.5 w-3.5" />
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
                    className="inline-flex items-center gap-1.5 rounded-lg border border-line-2 bg-surface px-3 py-1.5 text-[14px] font-medium text-ink hover:border-ink"
                  >
                    {copiedRccUrl ? <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" /> : <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />}
                    {copiedRccUrl ? tx('Copied', '已复制') : tx('Copy Link', '复制授权链接')}
                  </button>
                </div>
              </div>
            )}
            <div className="flex items-center justify-between gap-2 text-[14px] text-ink-3">
              <span className="inline-flex items-center gap-1.5">
                {rccTxId && <HugeiconsIcon icon={RefreshIcon} className="h-3.5 w-3.5 animate-spin text-ok" />}
                {rccStatusText}
              </span>
            </div>
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                disabled={rccBusy}
                onClick={() => void startRadeonRccAuth()}
                className="rounded-lg border border-line px-3 py-1.5 text-[14px] font-medium text-ink-2 hover:bg-surface-2"
              >
                {tx('New Link', '重新生成链接')}
              </button>
              <button
                type="button"
                onClick={() => {
                  stopRccPolling();
                  setRccModalOpen(false);
                }}
                className="rounded-lg solid px-3.5 py-1.5 text-[14px] font-medium"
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
          className="modal-scrim"
          onClick={() => void closeRemoteBrowserModal(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[460px] modal-panel space-y-4 p-6"
          >
            <div className="modal-head">
              <div className="flex items-center gap-2">
                <HugeiconsIcon icon={SquareLock01Icon} className="h-4 w-4 text-ink" />
                <h3 className="text-[15px] font-semibold text-ink">
                  {rbProvider === 'modelscope' ? tx('ModelScope', '魔搭 ModelScope') : 'Radeon Cloud'} ·{''}
                  {tx('One-Time Remote Login Window', '一次性远程登录窗')}
                </h3>
              </div>
              <button
                type="button"
                onClick={() => void closeRemoteBrowserModal(false)}
                className="btn btn-quiet size-8"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>
            <p className="text-[14px] leading-relaxed text-ink-3">
              {tx(
                'Zero DevTools, zero desktop app required: open the one-time link on your phone or any browser to sign in. Once complete, credentials are saved automatically and the temporary browser and tunnel self-destruct.',
                '免 F12 抓 Cookie、免桌面客户端：点击下方一次性安全链接即可在手机或任意浏览器中扫码/输验证码登录，登录完成后自动加密保存并销毁临时浏览器与隧道。',
              )}
            </p>
            {rbUrl && (
              <div className="space-y-2.5 rounded-lg border border-line bg-surface-2 p-3.5">
                <div className="truncate font-mono text-[14px] text-ink-2" title={rbUrl}>
                  {rbUrl}
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    onClick={() => openExternalUrl(rbUrl)}
                    className="inline-flex items-center gap-1.5 rounded-lg solid px-3 py-1.5 text-[14px] font-medium"
                  >
                    {tx('Open Login Window', '打开一次性登录窗')}
                    <HugeiconsIcon icon={LinkSquare01Icon} className="h-3.5 w-3.5" />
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
                    className="inline-flex items-center gap-1.5 rounded-lg border border-line-2 bg-surface px-3 py-1.5 text-[14px] font-medium text-ink hover:border-ink"
                  >
                    {copiedRbUrl ? <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" /> : <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />}
                    {copiedRbUrl ? tx('Copied', '已复制') : tx('Copy Link', '复制登录链接')}
                  </button>
                </div>
              </div>
            )}
            <div className="flex items-center gap-1.5 text-[14px] text-ink-3">
              {(rbBusy || rbUrl) && <HugeiconsIcon icon={RefreshIcon} className="h-3.5 w-3.5 shrink-0 animate-spin text-ok" />}
              <span>{rbStatusText}</span>
            </div>
            <div className="flex justify-end gap-2 pt-1">
              <button
                type="button"
                onClick={() => void closeRemoteBrowserModal(true)}
                className="rounded-lg border border-err-line bg-err-soft px-3 py-1.5 text-[14px] font-medium text-err hover:bg-err-soft"
              >
                {tx('Cancel & Destroy', '取消并销毁会话')}
              </button>
              <button
                type="button"
                onClick={() => void closeRemoteBrowserModal(false)}
                className="rounded-lg solid px-3.5 py-1.5 text-[14px] font-medium"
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
          className="modal-scrim"
          onClick={() => !syncBusy && setSyncModalOpen(false)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-[500px] modal-panel space-y-4 p-6"
          >
            <div className="modal-head">
              <div>
                <h3 className="text-[15px] font-semibold text-ink">
                  {tx('Encrypted Cross-Device Sync (Desktop ⇄ Headless Linux / Meta Muse)', '跨设备加密同步 (桌面端 ⇄ 无头 Linux / Meta Muse)')}
                </h3>
                <p className="mt-0.5 text-[14px] text-ink-3">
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
                className="btn btn-quiet size-8"
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            </div>

            <div className="flex rounded-lg border border-line bg-surface-2 p-1 text-[14px] font-medium">
              <button
                type="button"
                onClick={() => setSyncTab('export')}
                className={`flex-1 rounded-lg py-1.5 transition ${
                  syncTab === 'export' ? 'bg-surface text-ink' : 'text-ink-3 hover:text-ink'
                }`}
              >
                {tx('Export for Headless (.ahauth)', '导出给无头端 (.ahauth)')}
              </button>
              <button
                type="button"
                onClick={() => setSyncTab('import')}
                className={`flex-1 rounded-lg py-1.5 transition ${
                  syncTab === 'import' ? 'bg-surface text-ink' : 'text-ink-3 hover:text-ink'
                }`}
              >
                {tx('Import / Pairing Code', '导入 / 生成配对码')}
              </button>
            </div>

            {syncTab === 'export' ? (
              <div className="space-y-3">
                <div className="flex flex-wrap gap-3 text-[14px] text-ink-2">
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
                          className="accent-ink"
                        />
                        {item.label}
                      </label>
                    );
                  })}
                </div>
                <div className="space-y-1.5">
                  <label className="text-[13px] font-medium text-ink-2">
                    {tx('Encryption Passcode (client-held, never echoed by server)', '加密口令（前端本地生成/输入，后端响应不回显）')}
                  </label>
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={syncExportPasscode}
                      onChange={(e) => setSyncExportPasscode(e.target.value)}
                      placeholder={tx('Auto-generated if blank, or enter ≥8 alphanumeric chars', '留空自动生成高熵 XXXX-XXXX，或手动输入 ≥8 位字母+数字')}
                      className="min-w-0 flex-1 rounded-lg border border-line-2 bg-surface px-3 py-1.5 font-mono text-[13px] text-ink outline-none placeholder:font-sans placeholder:text-ink-4 focus:border-ink"
                    />
                    <button
                      type="button"
                      disabled={syncBusy}
                      onClick={() => setSyncExportPasscode(generateClientSyncPasscode())}
                      className="shrink-0 rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 text-[13px] font-medium text-ink-2 transition-colors hover:border-ink hover:text-ink disabled:opacity-40"
                    >
                      {tx('Random', '随机生成')}
                    </button>
                  </div>
                </div>
                <button
                  type="button"
                  disabled={syncBusy || syncProviders.length === 0}
                  onClick={() => void generateSyncExport()}
                  className="w-full rounded-lg solid px-4 py-2 text-[14px] font-medium disabled:opacity-40"
                >
                  {syncBusy ? tx('Encrypting bundle…', '正在加密打包…') : tx('Generate Encrypted Bundle (.ahauth · 15m TTL)', '生成加密同步包 (.ahauth · 15 分钟有效)')}
                </button>
                {syncExported && (
                  <div className="space-y-2.5 rounded-lg border border-line bg-surface-2 p-3.5 text-[14px]">
                    <div className="flex items-center justify-between">
                      <span className="text-ink-3">{tx('One-Time Passcode', '一次性解密口令')}</span>
                      <div className="flex items-center gap-2">
                        <span className="rounded bg-surface px-2 py-0.5 font-mono text-[14px] font-semibold text-ink border border-line-2">
                          {syncExported.passcode}
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            if (await copyToClipboard(syncExported.passcode)) onNotify(tx('Copied passcode', '已复制一次性口令'));
                          }}
                          className="rounded border border-line-2 bg-surface px-2 py-0.5 text-[14px] hover:border-ink"
                        >
                          {tx('Copy', '复制')}
                        </button>
                      </div>
                    </div>
                    <div className="text-[14px] text-ink-3">
                      {tx(
                        `Included: ${syncExported.included.join(',')} (PBKDF2 + HMAC-SHA256 encrypted, zero plaintext)`,
                        `已包含：${syncExported.included.join(',')}（PBKDF2 + HMAC-SHA256 加密，不含明文）`,
                      )}
                    </div>
                    <div className="flex flex-wrap gap-2 pt-1">
                      <button
                        type="button"
                        onClick={downloadSyncBundleFile}
                        className="rounded-lg solid px-3 py-1.5 text-[14px] font-medium"
                      >
                        {tx('Download aetherhub-sync.ahauth', '下载 aetherhub-sync.ahauth')}
                      </button>
                      <button
                        type="button"
                        onClick={async () => {
                          const cmd = `aetherhub sync-import aetherhub-sync.ahauth --passcode ${syncExported.passcode}`;
                          if (await copyToClipboard(cmd)) onNotify(tx('Copied headless import command', '已复制无头端导入命令'));
                        }}
                        className="rounded-lg border border-line-2 bg-surface px-3 py-1.5 text-[14px] font-medium text-ink hover:border-ink"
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
                    <label className="text-[14px] font-medium text-ink-2">{tx('Paste .ahauth file JSON', '粘贴 .ahauth 文件内容')}</label>
                    <textarea
                      rows={3}
                      value={syncImportText}
                      onChange={(e) => setSyncImportText(e.target.value)}
                      placeholder='{"format":"aetherhub-auth-sync-v1",...}'
                      className="w-full rounded-lg border border-line-2 px-3 py-2 font-mono text-[14px] outline-none focus:border-ink"
                    />
                  </div>
                  <div className="flex items-center gap-2">
                    <input
                      type="text"
                      value={syncImportCode}
                      onChange={(e) => setSyncImportCode(e.target.value)}
                      placeholder={tx('One-time passcode XXXX-XXXX', '一次性口令 XXXX-XXXX')}
                      className="min-w-0 flex-1 rounded-lg border border-line-2 px-3 py-1.5 font-mono text-[14px] outline-none focus:border-ink"
                    />
                    <button
                      type="submit"
                      disabled={syncBusy || !syncImportText.trim() || !syncImportCode.trim()}
                      className="rounded-lg solid px-3.5 py-1.5 text-[14px] font-medium disabled:opacity-40"
                    >
                      {tx('Decrypt & Import', '解密并导入')}
                    </button>
                  </div>
                </form>
                <div className="border-t border-line pt-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[14px] font-medium text-ink-2">{tx('Or: generate a 5-min online pairing code (receive PC push)', '或者：生成 5 分钟在线配对码（接收 PC 推送）')}</span>
                    <button
                      type="button"
                      disabled={syncBusy}
                      onClick={() => void startPairingCode()}
                      className="rounded-lg border border-line-2 bg-surface px-2.5 py-1 text-[14px] font-medium text-ink hover:border-ink"
                    >
                      {tx('Generate Code', '生成配对码')}
                    </button>
                  </div>
                  {pairInfo && (
                    <div className="rounded-lg border border-line bg-surface-2 p-2.5 text-[14px] space-y-1">
                      <div className="flex items-center justify-between font-mono">
                        <span className="text-ink font-semibold">
                          {pairInfo.pair_id}:{pairInfo.code}
                        </span>
                        <button
                          type="button"
                          onClick={async () => {
                            const cmd = `aetherhub pair --remote-url ${window.location.origin} --push ${pairInfo.pair_id}:${pairInfo.code}`;
                            if (await copyToClipboard(cmd)) onNotify(tx('Copied PC push command', '已复制 PC 推送命令'));
                          }}
                          className="rounded border border-line-2 bg-surface px-2 py-0.5 text-[14px] hover:border-ink"
                        >
                          {tx('Copy Push Command', '复制推送命令')}
                        </button>
                      </div>
                      <p className="text-ink-3">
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
