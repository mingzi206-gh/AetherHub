import { useCallback, useEffect, useRef, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import {
  Activity01Icon,
  ArrowLeft01Icon,
  Cancel01Icon,
  Copy01Icon,
  CpuIcon,
  GlobeIcon,
  Layers01Icon,
  LinkSquare01Icon,
  Menu01Icon,
  Message01Icon,
  MonitorIcon,
  Moon01Icon,
  Package01Icon,
  PlusSignIcon,
  PowerIcon,
  RefreshIcon,
  SidebarLeftIcon,
  Sun01Icon,
  Tick02Icon,
  WifiOff01Icon,
} from '@hugeicons/core-free-icons';
import type {
  AppState,
  DeployedService,
  DesktopRuntimeStatus,
  DesktopShortcutStatus,
  PlatformStatus,
  UpdateApplyResponse,
  UpdateStatus,
  ViewId,
} from './types';
import { ApiError, apiRequest, copyToClipboard, openExternalUrl, setCsrfToken } from './lib/api';
import { useI18n } from './lib/i18n';
import { applyTheme, getThemeMode, onSystemThemeChange, setThemeMode, type ThemeMode } from './lib/theme';
import { ServicesView } from './components/ServicesView';
import { ChatWorkspace } from './components/ChatWorkspace';
import { ComputeView } from './components/ComputeView';
import { ModelsView } from './components/ModelsView';
import { ActivityView } from './components/ActivityView';
import { DeployWorkspace } from './components/DeployWorkspace';
import { ConnectionModal } from './components/ConnectionModal';
import { ChatDrawer } from './components/ChatDrawer';
import { ErrorBoundary } from './components/ErrorBoundary';

export default function App() {
  const { locale, setLocale, tx } = useI18n();
  const viewMeta: Record<ViewId, { title: string; subtitle: string }> = {
    services: {
      title: tx('Services', '服务台'),
      subtitle: tx('One-click cloud & local compute with a unified OpenAI / Anthropic gateway', '一键启停云/本机算力与统一 OpenAI / Anthropic 网关'),
    },
    deploy: {
      title: tx('Deploy Model', '部署模型'),
      subtitle: tx('Configure model, context window, and compute node with live VRAM budgeting', '同屏配置模型、上下文与算力节点，右侧显存与推荐显卡实时联动'),
    },
    compute: {
      title: tx('Compute Nodes', '算力节点'),
      subtitle: tx('Local GPU, Apple Silicon, SSH hosts, and cloud GPU quotas', '本机 GPU、SSH 与多云平台登录及配额'),
    },
    models: {
      title: tx('Models', '模型库'),
      subtitle: tx('Curated presets, local Ollama, and URL import', '精选预设、本机 Ollama 与链接导入'),
    },
    chat: {
      title: tx('Quick Chat', '快速试聊'),
      subtitle: tx('Built-in streaming test chat (persists across view switches)', '内置轻量调试对话（切页不断流）'),
    },
    activity: {
      title: tx('Activity', '运行记录'),
      subtitle: tx('Live deployment logs and stage history', '实时部署日志与阶段回溯'),
    },
  };
  const [state, setState] = useState<AppState | null>(null);
  const [offline, setOffline] = useState(false);
  const [view, setView] = useState<ViewId>('services');
  const [focusJobId, setFocusJobId] = useState('');
  const [copiedGw, setCopiedGw] = useState(false);

  const [platforms, setPlatforms] = useState<Record<string, PlatformStatus>>({});
  const [refreshingPlatforms, setRefreshingPlatforms] = useState(false);

  const [deployReturnView, setDeployReturnView] = useState<ViewId>('services');
  const [deployInitialModel, setDeployInitialModel] = useState<string | undefined>(undefined);
  const [deployInitialMode, setDeployInitialMode] = useState<'library' | 'link' | 'local'>('library');
  const [deploySwapService, setDeploySwapService] = useState<DeployedService | null>(null);

  const [connModal, setConnModal] = useState<{
    open: boolean;
    mode: 'gateway' | 'service';
    serviceId?: string;
    title?: string;
  }>({ open: false, mode: 'gateway' });

  const [chatService, setChatService] = useState<DeployedService | null>(null);
  const [chatTarget, setChatTarget] = useState<{ serviceId?: string; threadId?: string }>({});
  const [chatMounted, setChatMounted] = useState(false);
  const [updateModalOpen, setUpdateModalOpen] = useState(false);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [copiedUpgradeCmd, setCopiedUpgradeCmd] = useState(false);
  const [liveUpdateInfo, setLiveUpdateInfo] = useState<UpdateStatus | null>(null);
  const [updateBannerDismissed, setUpdateBannerDismissed] = useState(false);
  const [skippedUpdateVersion, setSkippedUpdateVersion] = useState<string>(() => {
    try {
      return localStorage.getItem('aetherhub-skipped-update-version') || '';
    } catch {
      return '';
    }
  });
  const [applyingUpdate, setApplyingUpdate] = useState(false);
  const [restartingForUpdate, setRestartingForUpdate] = useState(false);
  const [updateTargetVersion, setUpdateTargetVersion] = useState('');
  const [updateBusyWork, setUpdateBusyWork] = useState<string[]>([]);
  const [updateApplyError, setUpdateApplyError] = useState('');
  const [shortcutStatus, setShortcutStatus] = useState<DesktopShortcutStatus | null>(null);
  const [shortcutBusy, setShortcutBusy] = useState(false);
  const [desktopRuntime, setDesktopRuntime] = useState<DesktopRuntimeStatus | null>(null);
  const [switchingMode, setSwitchingMode] = useState(false);
  const [toast, setToast] = useState<{ msg: string; tone: 'info' | 'error' } | null>(null);
  const initialAppVersionRef = useRef<string>('');
  const restartingForUpdateRef = useRef(false);
  const [navOpen, setNavOpen] = useState(false);
  const [navCollapsed, setNavCollapsed] = useState(() => {
    try {
      return localStorage.getItem('aetherhub-nav') === 'collapsed';
    } catch {
      return false;
    }
  });
  const toggleNavCollapsed = () => {
    setNavCollapsed((prev) => {
      const next = !prev;
      try {
        localStorage.setItem('aetherhub-nav', next ? 'collapsed' : 'expanded');
      } catch {
        /* private mode: keep the choice for this session only */
      }
      return next;
    });
  };
  const [themeMode, setThemeModeState] = useState<ThemeMode>(() => getThemeMode());
  const toastTimer = useRef<number | null>(null);
  const stateInFlight = useRef(false);
  const statePending = useRef(false);
  const sseDebounce = useRef<number | null>(null);
  const platformsInFlight = useRef(false);

  useEffect(() => {
    applyTheme(themeMode);
    return onSystemThemeChange(() => {
      if (themeMode === 'auto') applyTheme('auto');
    });
  }, [themeMode]);

  const chooseTheme = useCallback((mode: ThemeMode) => {
    setThemeMode(mode);
    setThemeModeState(mode);
  }, []);

  const cycleTheme = useCallback(() => {
    chooseTheme(themeMode === 'auto' ? 'light' : themeMode === 'light' ? 'dark' : 'auto');
  }, [chooseTheme, themeMode]);

  const themeOptions: Array<{ id: ThemeMode; icon: typeof Sun01Icon; label: string }> = [
    { id: 'auto', icon: MonitorIcon, label: tx('Follow system', '跟随系统') },
    { id: 'light', icon: Sun01Icon, label: tx('Light', '浅色') },
    { id: 'dark', icon: Moon01Icon, label: tx('Dark', '深色') },
  ];
  const themeModeLabel =
    themeMode === 'auto' ? tx('Theme: follow system', '外观：跟随系统') : themeMode === 'light' ? tx('Theme: light', '外观：浅色') : tx('Theme: dark', '外观：深色');

  const notify = useCallback((msg: string, tone: 'info' | 'error' = 'info') => {
    setToast({ msg, tone });
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), tone === 'error' ? 5200 : 3200);
  }, []);

  const fetchState = useCallback(async () => {
    if (stateInFlight.current) {
      statePending.current = true;
      return;
    }
    stateInFlight.current = true;
    try {
      const data = await apiRequest<AppState>('/api/state');
      if (data.csrf) setCsrfToken(data.csrf);
      if (data.app_version) {
        if (!initialAppVersionRef.current) {
          initialAppVersionRef.current = data.app_version;
        } else if (restartingForUpdateRef.current && data.app_version !== initialAppVersionRef.current) {
          window.location.reload();
          return;
        }
      }
      setState(data);
      setOffline(false);
    } catch {
      setOffline(true);
    } finally {
      stateInFlight.current = false;
      if (statePending.current) {
        statePending.current = false;
        window.setTimeout(() => void fetchState(), 150);
      }
    }
  }, []);

  const fetchPlatforms = useCallback(async (force = false) => {
    if (platformsInFlight.current && !force) return;
    platformsInFlight.current = true;
    setRefreshingPlatforms(true);
    try {
      for (let i = 0; i < 12; i++) {
        const data = await apiRequest<{ refreshing: boolean; platforms: Record<string, PlatformStatus> }>(
          '/api/compute/status' + (force && i === 0 ? '?refresh=1' : ''),
        );
        setPlatforms(data.platforms || {});
        if (!data.refreshing) break;
        await new Promise((r) => setTimeout(r, 1800));
      }
    } catch {
      // keep prior snapshot
    } finally {
      platformsInFlight.current = false;
      setRefreshingPlatforms(false);
    }
  }, []);

  useEffect(() => {
    void fetchState();
    void fetchPlatforms(false);

    let es: EventSource | null = null;
    let closed = false;
    const scheduleStateFetch = () => {
      if (sseDebounce.current) return;
      sseDebounce.current = window.setTimeout(() => {
        sseDebounce.current = null;
        void fetchState();
      }, 350);
    };
    const connectSse = () => {
      if (closed) return;
      es = new EventSource('/api/events');
      es.addEventListener('update', scheduleStateFetch);
      es.onerror = () => {
        es?.close();
        if (!closed) window.setTimeout(connectSse, 3000);
      };
    };
    connectSse();

    const fallback = window.setInterval(() => {
      void fetchState();
    }, 12000);

    return () => {
      closed = true;
      es?.close();
      if (sseDebounce.current) window.clearTimeout(sseDebounce.current);
      window.clearInterval(fallback);
    };
  }, [fetchState, fetchPlatforms]);

  useEffect(() => {
    if (view === 'chat' && !chatMounted) {
      setChatMounted(true);
    }
  }, [view, chatMounted]);

  useEffect(() => {
    if (!restartingForUpdate) return;
    const poll = window.setInterval(() => {
      void fetchState();
    }, 1500);
    return () => window.clearInterval(poll);
  }, [restartingForUpdate, fetchState]);

  const closeUpdateModal = useCallback(() => {
    setUpdateModalOpen(false);
    setUpdateBusyWork([]);
    setUpdateApplyError('');
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (navOpen) {
        setNavOpen(false);
      } else if (updateModalOpen) {
        closeUpdateModal();
      } else if (connModal.open) {
        setConnModal((prev) => ({ ...prev, open: false }));
      } else if (chatService) {
        setChatService(null);
      } else if (view === 'deploy') {
        setView(deployReturnView === 'deploy' ? 'services' : deployReturnView);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [connModal.open, chatService, view, deployReturnView, navOpen, updateModalOpen, closeUpdateModal]);

  const openDeploy = (modelId?: string, mode: 'library' | 'link' | 'local' = 'library') => {
    if (view !== 'deploy') {
      setDeployReturnView(view);
    }
    setDeploySwapService(null);
    setDeployInitialModel(modelId);
    setDeployInitialMode(mode);
    setView('deploy');
  };

  const openSwapDeploy = (service: DeployedService) => {
    if (view !== 'deploy') {
      setDeployReturnView(view);
    }
    setDeploySwapService(service);
    setDeployInitialModel(undefined);
    setDeployInitialMode('library');
    setView('deploy');
  };

  const handleShutdownAll = async () => {
    if (
      !window.confirm(
        tx(
          'Stop all managed model services and release cloud GPUs? The AetherHub control plane will keep running.',
          '确认停止全部受管模型服务并释放可保数据的云 GPU？AetherHub 控制面将继续保持运行。',
        ),
      )
    ) {
      return;
    }
    try {
      const job = await apiRequest<{ id: string }>('/api/shutdown-all', { body: {} });
      notify(tx('Safe shutdown started for all services', '已发起全部安全停机任务'));
      setFocusJobId(job.id);
      setView('activity');
      await fetchState();
    } catch (err) {
      notify(err instanceof Error ? err.message : tx('Shutdown request failed', '停机请求失败'), 'error');
    }
  };

  const updateInfo = liveUpdateInfo ?? state?.update ?? null;
  const displayVersion = updateInfo?.current_version || state?.app_version || '0.5.5';

  const handleCheckUpdateNow = async () => {
    if (checkingUpdate) return;
    setCheckingUpdate(true);
    try {
      const res = await apiRequest<UpdateStatus>('/api/update/status?refresh=1');
      setLiveUpdateInfo(res);
      if (res.disabled) {
        notify(tx('Update checks are disabled via configuration', '已配置关闭版本检查'));
      } else if (res.error && !res.latest_version) {
        notify(tx(`Update check failed: ${res.error}`, `检查更新失败：${res.error}`), 'error');
      } else if (res.update_available) {
        setUpdateBannerDismissed(false);
        notify(tx(`New version v${res.latest_version} available`, `发现新版本 v${res.latest_version}`));
      } else {
        notify(tx(`AetherHub v${res.current_version} is up to date`, `当前 v${res.current_version} 已是最新版本`));
      }
      void fetchState();
    } catch (err) {
      notify(err instanceof Error ? err.message : tx('Update check failed', '检查更新失败'), 'error');
    } finally {
      setCheckingUpdate(false);
    }
  };

  const handleSkipUpdateVersion = (ver: string) => {
    if (!ver) return;
    setSkippedUpdateVersion(ver);
    setUpdateBannerDismissed(true);
    try {
      localStorage.setItem('aetherhub-skipped-update-version', ver);
    } catch {
      /* ignore storage errors */
    }
    notify(
      tx(
        `Skipped v${ver} prompt. You can still update anytime from the version menu.`,
        `已忽略 v${ver} 弹窗提醒，随时可从左下角版本菜单手动更新。`,
      ),
    );
  };

  const handleApplyUpdate = async (force = false) => {
    if (applyingUpdate || restartingForUpdate) return;
    setApplyingUpdate(true);
    setUpdateApplyError('');
    try {
      const res = await apiRequest<UpdateApplyResponse>('/api/update/apply', {
        body: { force },
      });
      if (res.ok && res.will_restart) {
        const targetVer = res.target_version || updateInfo?.latest_version || '';
        setUpdateTargetVersion(targetVer);
        setUpdateBusyWork([]);
        setUpdateApplyError('');
        setUpdateModalOpen(false);
        setUpdateBannerDismissed(true);
        restartingForUpdateRef.current = true;
        setRestartingForUpdate(true);
        notify(
          tx(
            `Updating to v${targetVer} and restarting AetherHub…`,
            `正在更新至 v${targetVer} 并自动重启 AetherHub，请稍候…`,
          ),
        );
      } else if (res.ok) {
        setUpdateBusyWork([]);
        notify(res.message || tx('AetherHub is already up to date.', '当前已是最新版本。'));
        void fetchState();
      } else {
        const msg = res.message || res.error || tx('Update failed', '一键更新失败');
        setUpdateApplyError(msg);
        notify(msg, 'error');
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 409 && err.data && typeof err.data === 'object') {
        const payload = err.data as UpdateApplyResponse;
        const msg = payload.message || payload.error || err.message;
        setUpdateApplyError(msg);
        if (payload.status === 'busy') {
          setUpdateBusyWork(Array.isArray(payload.active_work) ? payload.active_work : []);
          setUpdateModalOpen(true);
          return;
        }
        setUpdateBusyWork([]);
        setUpdateModalOpen(true);
        notify(msg, 'error');
        return;
      }
      const msg = err instanceof Error ? err.message : tx('Failed to start update', '启动一键更新失败');
      setUpdateApplyError(msg);
      notify(msg, 'error');
    } finally {
      setApplyingUpdate(false);
    }
  };

  useEffect(() => {
    if (!updateModalOpen) return;
    void apiRequest<DesktopShortcutStatus>('/api/desktop/shortcut')
      .then((res) => setShortcutStatus(res))
      .catch(() => setShortcutStatus(null));
    void apiRequest<DesktopRuntimeStatus>('/api/desktop/runtime')
      .then((res) => setDesktopRuntime(res))
      .catch(() => setDesktopRuntime(null));
  }, [updateModalOpen]);

  const handleSwitchDesktopMode = async (mode: 'native' | 'tray_browser', restart = true) => {
    if (switchingMode) return;
    setSwitchingMode(true);
    try {
      const res = await apiRequest<{ ok: boolean; desktop_mode: string; will_restart?: boolean }>('/api/desktop/mode', {
        body: { mode, restart },
      });
      setDesktopRuntime((prev) => (prev ? { ...prev, desktop_mode: res.desktop_mode } : prev));
      if (res.will_restart) {
        notify(
          mode === 'tray_browser'
            ? tx('Switching to Ultra-Light Tray mode (~45MB RAM) and restarting…', '正在切换为极简托盘模式（~45MB 内存）并重启…')
            : tx('Switching to Native Desktop window and restarting…', '正在切换回独立桌面窗口并重启…'),
        );
      } else {
        notify(tx('Desktop mode preference saved (applies on next launch).', '运行模式偏好已保存，下次启动生效。'));
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        // Active GPUs running: save preference without restarting!
        try {
          const saved = await apiRequest<{ ok: boolean; desktop_mode: string }>('/api/desktop/mode', {
            body: { mode, restart: false },
          });
          setDesktopRuntime((prev) => (prev ? { ...prev, desktop_mode: saved.desktop_mode } : prev));
          notify(
            tx(
              'Active GPUs running: mode preference saved and will apply cleanly on next restart.',
              '检测到显卡任务运行中，已保存模式偏好（不中断当前任务，下次重启生效）。',
            ),
          );
          return;
        } catch {
          // fall through
        }
      }
      notify(err instanceof Error ? err.message : tx('Failed to switch desktop mode', '切换运行模式失败'), 'error');
    } finally {
      setSwitchingMode(false);
    }
  };

  const handleCreateShortcut = async () => {
    if (shortcutBusy) return;
    setShortcutBusy(true);
    try {
      const res = await apiRequest<DesktopShortcutStatus>('/api/desktop/shortcut', {
        body: { desktop: true, start_menu: true },
      });
      setShortcutStatus(res);
      notify(
        tx(
          'Desktop & Start Menu shortcuts created',
          '已创建桌面与开始菜单快捷方式',
        ),
      );
    } catch (err) {
      notify(err instanceof Error ? err.message : tx('Failed to create shortcut', '创建快捷方式失败'), 'error');
    } finally {
      setShortcutBusy(false);
    }
  };

  const handleRemoveShortcut = async () => {
    if (shortcutBusy) return;
    setShortcutBusy(true);
    try {
      const res = await apiRequest<DesktopShortcutStatus>('/api/desktop/shortcut', {
        method: 'DELETE',
      });
      setShortcutStatus(res);
      notify(tx('Desktop shortcuts removed', '已移除桌面与开始菜单快捷方式'));
    } catch (err) {
      notify(err instanceof Error ? err.message : tx('Failed to remove shortcut', '移除快捷方式失败'), 'error');
    } finally {
      setShortcutBusy(false);
    }
  };

  const copyUpgradeCommand = async () => {
    const cmd = updateInfo?.upgrade_command || '';
    if (!cmd) return;
    if (await copyToClipboard(cmd)) {
      setCopiedUpgradeCmd(true);
      notify(tx('Copied upgrade command', '已复制升级命令'));
      setTimeout(() => setCopiedUpgradeCmd(false), 1500);
    }
  };

  const installModeLabel = (mode?: string) => {
    switch (mode) {
      case 'uv_tool':
        return 'uv tool';
      case 'uvx':
        return 'uvx';
      case 'pip':
        return 'pip';
      case 'git_checkout':
        return tx('Source checkout (Git)', '源码目录 (Git)');
      case 'portable_zip':
        return tx('Portable package', '便携压缩包');
      default:
        return mode || '—';
    }
  };

  const copySidebarGateway = async () => {
    if (!state?.gateway?.base_url) return;
    if (await copyToClipboard(state.gateway.base_url)) {
      setCopiedGw(true);
      notify(tx('Copied unified gateway URL', '已复制统一网关地址'));
      setTimeout(() => setCopiedGw(false), 1500);
    }
  };

  const readyCount = state?.release?.services?.filter((s) => s.status === 'ready').length ?? 0;
  const readyTextCount =
    state?.release?.services?.filter((s) => s.status === 'ready' && s.kind === 'language').length ?? 0;
  const runningCount =
    state?.release?.batches?.flatMap((b) => b.rows || []).filter((r) => ['running', 'queued'].includes(r.state))
      .length ?? 0;
  const hasRunningCloudPlatform = Object.entries(platforms).some(
    ([pid, snap]) => pid !== 'local-gpu' && snap?.runtime === 'running',
  );
  const canShutdownAll = readyCount > 0 || runningCount > 0 || hasRunningCloudPlatform;

  const navItems: Array<{ id: ViewId; label: string; icon: typeof Layers01Icon; badge?: number }> = [
    { id: 'services', label: tx('Services', '服务台'), icon: Layers01Icon, badge: readyCount || undefined },
    { id: 'compute', label: tx('Compute Nodes', '算力节点'), icon: CpuIcon },
    { id: 'models', label: tx('Models', '模型库'), icon: Package01Icon },
    { id: 'chat', label: tx('Quick Chat', '快速试聊'), icon: Message01Icon, badge: readyTextCount || undefined },
    { id: 'activity', label: tx('Activity', '运行记录'), icon: Activity01Icon, badge: runningCount || undefined },
  ];

  const renderNavItem = (item: (typeof navItems)[number]) => {
    const Icon = item.icon;
    const active = activeView === item.id;
    return (
      <button
        key={item.id}
        type="button"
        onClick={() => {
          setView(item.id);
          setNavOpen(false);
        }}
        data-active={active}
        className={`rail-item group ${navCollapsed ? 'justify-center px-0' : ''}`}
      >
        <span className={`flex min-w-0 items-center ${navCollapsed ? 'justify-center' : 'gap-2.5'}`}>
          <span className="rail-icon">
            <HugeiconsIcon icon={Icon} size={17} />
          </span>
          {!navCollapsed && <span className="truncate">{item.label}</span>}
        </span>
        {!navCollapsed && item.badge !== undefined && (
          <span className={`rail-badge ${active ? 'rail-badge-live' : ''}`}>{item.badge}</span>
        )}
      </button>
    );
  };

  const activeView = view === 'deploy' ? (deployReturnView === 'deploy' ? 'services' : deployReturnView) : view;

  const renderShellControls = () => (
    <div className="space-y-3 pt-8">
      <div className={`flex items-center gap-2 ${navCollapsed ? 'justify-center' : 'px-1'}`}>
        <div className={`seg ${navCollapsed ? 'flex-col' : ''}`}>
          {themeOptions.map((opt) => {
            const Icon = opt.icon;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => chooseTheme(opt.id)}
                data-active={themeMode === opt.id}
                className="seg-item"
                title={opt.label}
                aria-label={opt.label}
              >
                <HugeiconsIcon icon={Icon} className="h-3.5 w-3.5" />
              </button>
            );
          })}
        </div>
      </div>

      <div className={`flex items-center gap-2 ${navCollapsed ? 'hidden' : 'px-1'}`}>
        <div className="seg">
          <button type="button" onClick={() => setLocale('en')} data-active={locale === 'en'} className="seg-item">
            EN
          </button>
          <button type="button" onClick={() => setLocale('zh')} data-active={locale === 'zh'} className="seg-item">
            中文
          </button>
        </div>
      </div>

      {navCollapsed ? (
        <div className="flex justify-center">
          <button
            type="button"
            onClick={() => setUpdateModalOpen(true)}
            className="btn btn-quiet relative size-8 !p-0 font-mono text-[10px] text-ink-3 hover:text-ink"
            title={
              updateInfo?.update_available
                ? tx(`Update available: v${updateInfo.latest_version}`, `发现新版本：v${updateInfo.latest_version}`)
                : tx(`AetherHub v${displayVersion} · Check for updates`, `AetherHub v${displayVersion} · 版本与更新`)
            }
          >
            v{displayVersion.split('.').slice(0, 2).join('.')}
            {updateInfo?.update_available && (
              <span className="absolute top-1 right-1 h-1.5 w-1.5 rounded-full bg-ok" />
            )}
          </button>
        </div>
      ) : (
        <div className="px-1">
          <button
            type="button"
            onClick={() => setUpdateModalOpen(true)}
            className="flex w-full items-center justify-between rounded-[var(--radius-ctl)] px-2 py-1.5 text-[12px] text-ink-3 transition-colors hover:bg-surface-2 hover:text-ink"
            title={
              updateInfo?.update_available
                ? tx(`New version v${updateInfo.latest_version} available`, `发现新版本 v${updateInfo.latest_version}`)
                : tx('Version & updates', '版本与更新')
            }
          >
            <span className="font-mono text-[11.5px] opacity-85">v{displayVersion}</span>
            {updateInfo?.update_available ? (
              <span className="inline-flex items-center gap-1 rounded-full bg-ok-soft px-1.5 py-0.5 text-[11px] font-medium text-ok">
                <span className="h-1.5 w-1.5 rounded-full bg-ok" />
                {tx(`v${updateInfo.latest_version}`, `新 v${updateInfo.latest_version}`)}
              </span>
            ) : (
              <span className="text-[11px] text-ink-4">{tx('Updates', '检查更新')}</span>
            )}
          </button>
        </div>
      )}

      {canShutdownAll && (
        <button
          type="button"
          onClick={() => void handleShutdownAll()}
          title={
            readyCount > 0 || runningCount > 0
              ? tx('Stop all managed services and release cloud GPUs', '停止全部受管模型服务并释放云端 GPU')
              : tx('Idle cloud instances detected; click to release and stop billing', '检测到云端算力实例处于待命状态，点击可释放云卡停扣费')
          }
          className={`btn btn-quiet justify-between hover:bg-err-soft hover:text-err ${navCollapsed ? 'w-auto' : 'w-full'}`}
        >
          <span className="flex items-center gap-2">
            <HugeiconsIcon icon={PowerIcon} className="h-3.5 w-3.5" />
            {readyCount === 0 && runningCount === 0 && hasRunningCloudPlatform
              ? tx('Release Idle GPUs', '释放待命云卡')
              : tx('Stop All Cloud Services', '停止全部云服务')}
          </span>
          {readyCount === 0 && runningCount === 0 && hasRunningCloudPlatform && (
            <span className="h-1.5 w-1.5 rounded-full bg-warn" />
          )}
        </button>
      )}
    </div>
  );

  return (
    <div className="flex h-[100dvh] w-full overflow-hidden bg-paper text-ink">
      {/* Rail: transparent over the paper canvas (>= lg). Narrow windows get the tab strip below. */}
      <aside
        className={`hidden min-h-0 shrink-0 flex-col overflow-y-auto px-2.5 py-4 select-none lg:flex ${
          navCollapsed ? 'w-[68px]' : 'w-[210px]'
        }`}
      >
        {/* Brand */}
        <div
          className={`mb-5 flex h-8 items-center gap-2 px-1.5 ${
            navCollapsed ? 'justify-center' : 'justify-between'
          }`}
        >
          {!navCollapsed && (
            <span className="inline-flex min-w-0 items-center gap-2">
              <img
                src="/favicon.svg"
                alt="AetherHub"
                className="block h-6 w-6 shrink-0 rounded-[7px]"
              />
              <span className="truncate font-sans text-[15.5px] font-semibold leading-6 tracking-[-0.015em] text-ink">
                AetherHub
              </span>
            </span>
          )}
          <button
            type="button"
            onClick={toggleNavCollapsed}
            className="btn btn-quiet size-7 shrink-0 !p-0"
            title={navCollapsed ? tx('Expand sidebar', '展开侧边栏') : tx('Collapse sidebar', '折叠侧边栏')}
            aria-label={navCollapsed ? tx('Expand sidebar', '展开侧边栏') : tx('Collapse sidebar', '折叠侧边栏')}
            aria-expanded={!navCollapsed}
          >
            {navCollapsed ? (
              <img src="/favicon.svg" alt="AetherHub" className="block h-6 w-6 rounded-[7px]" />
            ) : (
              <HugeiconsIcon icon={SidebarLeftIcon} size={16} className="text-ink-3" />
            )}
          </button>
        </div>

        {/* Navigation */}
        <nav className="flex flex-1 flex-col gap-1">{navItems.map(renderNavItem)}</nav>

        {renderShellControls()}
      </aside>

      {/* Work area: one shell surface on the canvas */}
      <div className="flex min-w-0 flex-1 flex-col p-1 lg:py-1.5 lg:pr-1.5 lg:pl-0">
        <div className="app-shell flex min-h-0 flex-1 flex-col">
          {/* Sandwich navigation for narrow windows */}
          {navOpen && (
            <div className="fixed inset-0 z-50 lg:hidden">
              <div className="scrim absolute inset-0" onClick={() => setNavOpen(false)} />
              <div className="absolute top-0 left-0 flex h-full w-[264px] max-w-[84vw] flex-col bg-surface px-3 py-4">
                <div className="mb-4 flex items-center justify-between px-1.5">
                  <span className="inline-flex items-center gap-2">
                    <img
                      src="/favicon.svg"
                      alt="AetherHub"
                      className="block h-6 w-6 shrink-0 rounded-[7px]"
                    />
                    <span className="font-sans text-[15px] font-semibold leading-6 tracking-[-0.015em] text-ink">AetherHub</span>
                  </span>
                  <button
                    type="button"
                    className="btn btn-quiet size-9 !p-0"
                    onClick={() => setNavOpen(false)}
                    aria-label={tx('Close navigation', '关闭导航')}
                  >
                    <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
                  </button>
                </div>
                <nav className="flex flex-1 flex-col gap-4">{navItems.map(renderNavItem)}</nav>
                {state?.gateway?.base_url && (
                  <button
                    type="button"
                    onClick={() => {
                      setNavOpen(false);
                      setConnModal({ open: true, mode: 'gateway' });
                    }}
                    className="chip chip-neutral mb-2 self-start"
                  >
                    <span
                      className={`h-1.5 w-1.5 rounded-full ${offline ? 'bg-err' : readyCount > 0 ? 'bg-accent' : 'bg-line-2'}`}
                    />
                    {readyCount > 0 ? tx(`${readyCount} live`, `${readyCount} 在线`) : tx('Gateway idle', '网关待部署')}
                  </button>
                )}
                {renderShellControls()}
              </div>
            </div>
          )}

          <header className="flex shrink-0 flex-wrap items-start justify-between gap-3 px-4 pt-4 pb-2.5 sm:px-7 sm:pt-5 lg:flex-nowrap">
            <div className="flex min-w-0 items-start gap-2">
              <button
                type="button"
                className="btn btn-quiet size-10 shrink-0 !p-0 lg:hidden"
                onClick={() => setNavOpen(true)}
                aria-label={tx('Open navigation', '打开导航')}
                aria-expanded={navOpen}
              >
                <HugeiconsIcon icon={Menu01Icon} className="h-5 w-5" />
              </button>
              <div className="min-w-0">
                <h1 className="page-title">{viewMeta[view === 'deploy' ? (deployReturnView === 'deploy' ? 'services' : deployReturnView) : view].title}</h1>
                <p className="page-sub mt-1 hidden max-w-[720px] sm:block">{viewMeta[view === 'deploy' ? (deployReturnView === 'deploy' ? 'services' : deployReturnView) : view].subtitle}</p>
              </div>
            </div>

            <div className="flex shrink-0 items-center gap-2 pt-0.5">
              {restartingForUpdate ? (
                <span className="chip border-ok-line bg-ok-soft text-ok">
                  <HugeiconsIcon icon={RefreshIcon} className="h-3 w-3 animate-spin" />
                  {tx(`Updating to v${updateTargetVersion}…`, `正在更新 v${updateTargetVersion}…`)}
                </span>
              ) : (
                offline && (
                  <span className="chip chip-err">
                    <HugeiconsIcon icon={WifiOff01Icon} className="h-3 w-3" />
                    {tx('Backend offline', '后台失联')}
                  </span>
                )
              )}
              {view !== 'deploy' && (
                <button type="button" onClick={() => openDeploy(undefined, 'library')} className="btn btn-primary">
                  <HugeiconsIcon icon={PlusSignIcon} className="h-3.5 w-3.5" />
                  {tx('Deploy Model', '部署模型')}
                </button>
              )}
            </div>
          </header>

          <main
            className={`min-h-0 flex-1 ${
              view === 'chat' ? 'overflow-hidden p-3 sm:p-4' : 'overflow-y-auto px-4 py-5 sm:px-7'
            }`}
          >
          {restartingForUpdate ? (
            <div className="mx-auto mb-4 flex max-w-[1100px] items-center gap-2.5 rounded-[var(--radius-ctl)] border border-ok-line bg-ok-soft px-3.5 py-2.5 text-[14px] text-ok">
              <HugeiconsIcon icon={RefreshIcon} className="h-4 w-4 shrink-0 animate-spin" />
              <span>
                {tx(
                  `Updating AetherHub to v${updateTargetVersion} and restarting automatically… This page will refresh once the new version is online.`,
                  `正在更新至 v${updateTargetVersion} 并自动重启 AetherHub，新版本就绪后页面将自动刷新…`,
                )}
              </span>
            </div>
          ) : (
            offline && (
              <div className="mx-auto mb-4 flex max-w-[1100px] items-center gap-2 rounded-[var(--radius-ctl)] border border-err-line bg-err-soft px-3.5 py-2 text-[14px] text-err">
                <HugeiconsIcon icon={WifiOff01Icon} className="h-4 w-4 shrink-0" />
                <span>{tx('Local backend is unreachable. Reconnecting automatically…', '本机后台服务暂未响应，正在自动重连…')}</span>
              </div>
            )
          )}

          <ErrorBoundary onReset={() => setView('services')}>
            {!state ? (
              <div className="flex h-full items-center justify-center text-[14px] text-ink-4">
                {tx('Connecting to AetherHub local control plane…', '正在连接 AetherHub 本机控制面…')}
              </div>
            ) : (
              <>
                {view === 'services' && (
                  <ServicesView
                    state={state}
                    platforms={platforms}
                    onRefresh={fetchState}
                    onOpenDeploy={openDeploy}
                    onSwapService={openSwapDeploy}
                    onOpenCompute={() => setView('compute')}
                    onOpenGatewayModal={() => setConnModal({ open: true, mode: 'gateway' })}
                    onOpenServiceModal={(svc) =>
                      setConnModal({ open: true, mode: 'service', serviceId: svc.id, title: svc.title })
                    }
                    onOpenChat={(svc) => setChatService(svc)}
                    onOpenJobLog={(jobId) => {
                      setFocusJobId(jobId);
                      setView('activity');
                    }}
                    onNotify={notify}
                  />
                )}
                {chatMounted && (
                  <div className={view === 'chat' ? 'h-full' : 'hidden'}>
                    <ChatWorkspace
                      mode="workspace"
                      services={state.release.services || []}
                      healthServices={state.health?.services}
                      initialServiceId={chatTarget.serviceId}
                      initialThreadId={chatTarget.threadId}
                      onOpenDeploy={() => openDeploy(undefined, 'link')}
                      onNotify={notify}
                    />
                  </div>
                )}
                {view === 'compute' && (
                  <ComputeView
                    state={state}
                    platforms={platforms}
                    refreshingPlatforms={refreshingPlatforms}
                    onRefreshPlatforms={fetchPlatforms}
                    onRefreshState={fetchState}
                    onNotify={notify}
                  />
                )}
                {view === 'models' && (
                  <ModelsView
                    state={state}
                    onRefresh={fetchState}
                    onDeployModel={(modelId) => openDeploy(modelId, 'library')}
                    onOpenLinkDeploy={() => openDeploy(undefined, 'link')}
                    onNotify={notify}
                  />
                )}
                {view === 'activity' && <ActivityView focusJobId={focusJobId} />}
              </>
            )}
          </ErrorBoundary>
          </main>
        </div>
      </div>

      {/* Deploy flow: a modal workbench over the current view */}
      {state && view === 'deploy' && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={viewMeta.deploy.title}
          className="fixed inset-0 z-40 flex items-center justify-center overflow-y-auto p-3 sm:p-6"
        >
          <div
            className="scrim absolute inset-0"
            onClick={() => setView(deployReturnView === 'deploy' ? 'services' : deployReturnView)}
          />
          <div className="surface-card relative z-10 flex w-full max-w-[1160px] flex-col p-4 sm:p-5 lg:h-[min(760px,90dvh)] lg:overflow-hidden">
            <div className="mb-4 flex items-start justify-between gap-3">
              <div className="min-w-0">
                <h2 className="page-title">{viewMeta.deploy.title}</h2>
                <p className="page-sub mt-1.5 opacity-60">{viewMeta.deploy.subtitle}</p>
              </div>
              <button
                type="button"
                className="btn btn-quiet size-9 shrink-0 !p-0 text-ink-2 hover:text-ink"
                onClick={() => setView(deployReturnView === 'deploy' ? 'services' : deployReturnView)}
                aria-label={tx('Close deploy', '关闭部署')}
              >
                <HugeiconsIcon icon={Cancel01Icon} size={20} />
              </button>
            </div>
            <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
            <DeployWorkspace
              initialModel={deployInitialModel}
              initialSourceMode={deployInitialMode}
              swapTargetService={deploySwapService}
              returnLabel={viewMeta[deployReturnView === 'deploy' ? 'services' : deployReturnView].title}
              state={state}
              platforms={platforms}
              onBack={() => {
                setDeploySwapService(null);
                setView(deployReturnView === 'deploy' ? 'services' : deployReturnView);
              }}
              onOpenCompute={() => setView('compute')}
              onRefreshState={fetchState}
              onSubmitted={() => {
                setDeploySwapService(null);
                setView('services');
                void fetchState();
              }}
              onNotify={notify}
            />
            </div>
          </div>
        </div>
      )}

      {/* Connection Credentials Modal */}
      <ErrorBoundary onReset={() => setConnModal((prev) => ({ ...prev, open: false }))}>
        <ConnectionModal
          open={connModal.open}
          mode={connModal.mode}
          serviceId={connModal.serviceId}
          title={connModal.title}
          state={state}
          onRefreshState={fetchState}
          onClose={() => setConnModal((prev) => ({ ...prev, open: false }))}
          onNotify={notify}
        />
      </ErrorBoundary>

      {/* Quick Test / Expandable Chat Drawer */}
      <ErrorBoundary onReset={() => setChatService(null)}>
        <ChatDrawer
          service={chatService}
          services={state?.release?.services || []}
          healthServices={state?.health?.services}
          onClose={() => setChatService(null)}
          onExpandToWorkspace={(serviceId, threadId) => {
            setChatTarget({ serviceId, threadId });
            setView('chat');
          }}
          onNotify={notify}
        />
      </ErrorBoundary>

      {/* Version & Updates Modal */}
      {updateModalOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={tx('AetherHub Updates', 'AetherHub 版本与更新')}
          className="fixed inset-0 z-50 flex items-center justify-center p-4"
        >
          <div className="scrim absolute inset-0" onClick={closeUpdateModal} />
          <div className="surface-card relative z-10 w-full max-w-[460px] space-y-4 p-5">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="text-[16px] font-semibold text-ink">
                  {tx('AetherHub Updates', 'AetherHub 版本与更新')}
                </h2>
                <p className="mt-0.5 text-[12.5px] text-ink-3">
                  {tx('Non-intrusive check (24h cached). Never restarts active GPUs automatically.', '24 小时缓存无感检查，绝不在后台偷偷重启正在运行的显卡。')}
                </p>
              </div>
              <button
                type="button"
                className="btn btn-quiet size-8 shrink-0 !p-0 text-ink-3 hover:text-ink"
                onClick={closeUpdateModal}
                aria-label={tx('Close', '关闭')}
              >
                <HugeiconsIcon icon={Cancel01Icon} size={18} />
              </button>
            </div>

            <div className="rounded-[var(--radius-ctl)] border border-line bg-surface-2/60 p-3.5 text-[13px]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-ink-3">{tx('Current version', '当前版本')}</span>
                <span className="font-mono font-medium text-ink">v{displayVersion}</span>
              </div>
              <div className="mt-2 flex items-center justify-between gap-2">
                <span className="text-ink-3">{tx('Latest release', '最新版本')}</span>
                {updateInfo?.disabled ? (
                  <span className="chip chip-neutral">{tx('Check disabled', '已关闭检查')}</span>
                ) : updateInfo?.latest_version ? (
                  <span className="inline-flex items-center gap-1.5 font-mono font-medium">
                    <span className={updateInfo.update_available ? 'text-ok' : 'text-ink'}>
                      v{updateInfo.latest_version}
                    </span>
                    {updateInfo.update_available ? (
                      <span className="rounded-full bg-ok-soft px-1.5 py-0.5 font-sans text-[11px] text-ok">
                        {tx('Available', '可更新')}
                      </span>
                    ) : (
                      <span className="rounded-full bg-surface px-1.5 py-0.5 font-sans text-[11px] text-ink-3">
                        {tx('Up to date', '已是最新')}
                      </span>
                    )}
                  </span>
                ) : (
                  <span className="text-[12px] text-ink-4">{tx('Not checked yet', '尚未检查')}</span>
                )}
              </div>
              <div className="mt-2 flex items-center justify-between gap-2">
                <span className="text-ink-3">{tx('Install mode', '安装方式')}</span>
                <span className="text-ink-2">{installModeLabel(updateInfo?.install_mode)}</span>
              </div>
              {shortcutStatus?.supported && (
                <div className="mt-2.5 space-y-1.5 border-t border-line pt-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <span className="text-ink-3">{tx('Desktop Shortcut', '桌面快捷方式')}</span>
                      <span className="ml-2 text-[11.5px] text-ink-4">
                        {shortcutStatus.exists ? tx('Created', '已创建') : tx('Not created', '未创建')}
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <button
                        type="button"
                        disabled={shortcutBusy || shortcutStatus.can_create === false}
                        onClick={() => void handleCreateShortcut()}
                        className="rounded-md border border-line-2 bg-surface px-2.5 py-1 text-[12px] font-medium text-ink hover:border-ink disabled:opacity-40"
                      >
                        {shortcutBusy
                          ? tx('Working…', '处理中…')
                          : shortcutStatus.exists
                            ? tx('Recreate', '重建快捷方式')
                            : tx('Create Shortcut', '一键创建')}
                      </button>
                      {shortcutStatus.exists && (
                        <button
                          type="button"
                          disabled={shortcutBusy}
                          onClick={() => void handleRemoveShortcut()}
                          className="rounded-md border border-err-line bg-err-soft px-2 py-1 text-[12px] font-medium text-err hover:opacity-90 disabled:opacity-40"
                        >
                          {tx('Remove', '移除')}
                        </button>
                      )}
                    </div>
                  </div>
                  {shortcutStatus.blocked_reason && (
                    <p className="text-[11px] text-warn">{shortcutStatus.blocked_reason}</p>
                  )}
                  {shortcutStatus.desktop_path && !shortcutStatus.blocked_reason && (
                    <p className="truncate font-mono text-[10.5px] text-ink-4" title={shortcutStatus.desktop_path}>
                      {shortcutStatus.desktop_path}
                    </p>
                  )}
                </div>
              )}
              {desktopRuntime?.supported && (
                <div className="mt-2.5 space-y-1.5 border-t border-line pt-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <span className="text-ink-3">{tx('Desktop Shell & RAM', '运行模式与内存')}</span>
                      {desktopRuntime.memory_mb?.total_mb != null && (
                        <span className="ml-2 font-mono text-[11px] text-ink-4">
                          {desktopRuntime.memory_mb.total_mb.toFixed(0)} MB
                          {desktopRuntime.memory_mb.webview_processes > 0
                            ? tx(` (${desktopRuntime.memory_mb.webview_mb.toFixed(0)}M WebView)`, `（含 ${desktopRuntime.memory_mb.webview_mb.toFixed(0)}M WebView）`)
                            : tx(' (zero WebView)', '（零 WebView）')}
                        </span>
                      )}
                    </div>
                    <div className="inline-flex rounded-md border border-line-2 bg-surface p-0.5 text-[11.5px]">
                      <button
                        type="button"
                        disabled={switchingMode}
                        onClick={() => void handleSwitchDesktopMode('native', desktopRuntime.desktop_mode !== 'native')}
                        className={`rounded px-2 py-0.5 font-medium transition ${
                          desktopRuntime.desktop_mode !== 'tray_browser' ? 'solid' : 'text-ink-3 hover:text-ink'
                        }`}
                      >
                        {tx('Native Window', '独立窗口')}
                      </button>
                      <button
                        type="button"
                        disabled={switchingMode}
                        onClick={() => void handleSwitchDesktopMode('tray_browser', desktopRuntime.desktop_mode !== 'tray_browser')}
                        className={`rounded px-2 py-0.5 font-medium transition ${
                          desktopRuntime.desktop_mode === 'tray_browser' ? 'solid' : 'text-ink-3 hover:text-ink'
                        }`}
                      >
                        {tx('Lite Tray (~45MB)', '极简托盘 (~45MB)')}
                      </button>
                    </div>
                  </div>
                  <p className="text-[11px] text-ink-4">
                    {desktopRuntime.desktop_mode === 'tray_browser'
                      ? tx(
                          'Ultra-light tray mode runs with zero WebView2 processes (~45MB RAM) and opens in your default browser.',
                          '极简托盘模式不加载任何 WebView2 / .NET 进程（常驻 ~45MB），点击托盘图标用系统浏览器打开。',
                        )
                      : tx(
                          `Closing the window suspends WebView2 after ${Math.round(desktopRuntime.tray_suspend_sec)}s in tray to free RAM. Switch to Lite Tray to save ~250MB more.`,
                          `关窗缩到托盘 ${Math.round(desktopRuntime.tray_suspend_sec)} 秒后自动挂起 WebView 释放内存；切极简托盘可常驻 ~45MB。`,
                        )}
                  </p>
                </div>
              )}
            </div>

            {updateBusyWork.length > 0 && (
              <div className="space-y-2.5 rounded-[var(--radius-ctl)] border border-warn-line bg-warn-soft/80 p-3 text-[12.5px]">
                <div className="font-medium text-warn">
                  {tx('Active GPU services or tasks detected', '检测到正在运行的模型服务或云算力任务')}
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {updateBusyWork.map((item) => (
                    <span
                      key={item}
                      className="rounded border border-warn-line bg-surface px-1.5 py-0.5 font-mono text-[11px] text-ink-2"
                    >
                      {item}
                    </span>
                  ))}
                </div>
                <p className="text-[12px] text-ink-2">
                  {tx(
                    'Stop these workloads first to avoid interrupting active chats or cloud GPUs, or force the update immediately.',
                    '为避免中断模型对话或云卡任务，建议先停止上述任务。确认无需保留也可以立即强制更新：',
                  )}
                </p>
                <div className="flex items-center justify-end gap-2">
                  <button
                    type="button"
                    disabled={applyingUpdate}
                    onClick={() => {
                      setUpdateBusyWork([]);
                      setUpdateApplyError('');
                    }}
                    className="btn btn-quiet h-8 px-2.5 text-[12px]"
                  >
                    {tx('Cancel', '先不更新')}
                  </button>
                  <button
                    type="button"
                    disabled={applyingUpdate}
                    onClick={() => void handleApplyUpdate(true)}
                    className="rounded-[var(--radius-ctl)] border border-warn-line bg-surface px-3 py-1.5 text-[12px] font-medium text-warn transition-colors hover:border-warn disabled:opacity-40"
                  >
                    {applyingUpdate
                      ? tx('Starting update…', '正在启动更新…')
                      : tx('Force Update & Restart', '忽略风险，强制更新')}
                  </button>
                </div>
              </div>
            )}

            {updateApplyError && updateBusyWork.length === 0 && (
              <div className="rounded-[var(--radius-ctl)] border border-err-line bg-err-soft px-3 py-2 text-[12.5px] text-err">
                {updateApplyError}
              </div>
            )}

            {updateInfo?.error && !updateInfo?.latest_version && (
              <div className="rounded-[var(--radius-ctl)] border border-err-line bg-err-soft px-3 py-2 text-[12.5px] text-err">
                {tx(`Last check failed (${updateInfo.error}). Offline mode works normally.`, `上次检查失败（${updateInfo.error}），离线使用不受影响。`)}
              </div>
            )}

            {updateInfo?.upgrade_command ? (
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[12px] text-ink-3">
                  <span>{tx('Manual command', '手动升级命令')}</span>
                  {updateInfo.can_auto_upgrade && (
                    <span className="font-mono text-[11px] text-ink-4">aetherhub upgrade</span>
                  )}
                </div>
                <div className="flex items-center gap-2 rounded-[var(--radius-ctl)] border border-line bg-paper px-3 py-2">
                  <code className="min-w-0 flex-1 overflow-x-auto font-mono text-[12.5px] text-ink">
                    {updateInfo.upgrade_command}
                  </code>
                  <button
                    type="button"
                    onClick={() => void copyUpgradeCommand()}
                    className="btn btn-quiet size-7 shrink-0 !p-0"
                    title={tx('Copy command', '复制命令')}
                  >
                    <HugeiconsIcon icon={copiedUpgradeCmd ? Tick02Icon : Copy01Icon} className="h-3.5 w-3.5" />
                  </button>
                </div>
                <p className="text-[12px] text-ink-4">
                  {tx(
                    'Click "Update & Restart" below for automated safe upgrade, or run the command above manually.',
                    '点击下方「立即更新并重启」可自动完成升级与重启，也可以手动复制上方命令执行。',
                  )}
                </p>
              </div>
            ) : (
              <div className="rounded-[var(--radius-ctl)] border border-line bg-surface-2/40 px-3 py-2.5 text-[12.5px] text-ink-3">
                {tx(
                  'Portable package: one-click update downloads the SHA256-verified Lite overlay and keeps your private/, config.json, and runtime/ intact.',
                  '便携包安装：一键更新会自动下载通过 SHA256 校验的新版覆写包，并完整保留你的 private/、config.json 与 runtime/。',
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <button
                type="button"
                onClick={() => void handleCheckUpdateNow()}
                disabled={checkingUpdate || applyingUpdate}
                className="btn btn-quiet"
              >
                <HugeiconsIcon icon={RefreshIcon} className={`h-3.5 w-3.5 ${checkingUpdate ? 'animate-spin' : ''}`} />
                {checkingUpdate ? tx('Checking…', '正在检查…') : tx('Check Now', '立即检查')}
              </button>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    openExternalUrl(
                      updateInfo?.release_url ||
                        updateInfo?.releases_page ||
                        'https://github.com/mingzi206-gh/AetherHub/releases',
                    )
                  }
                  className={updateInfo?.update_available && !updateInfo.disabled ? 'btn btn-quiet' : 'btn btn-primary'}
                >
                  {tx('Release Notes', '查看 Release')}
                  <HugeiconsIcon icon={LinkSquare01Icon} className="h-3.5 w-3.5" />
                </button>
                {updateInfo?.update_available && !updateInfo.disabled && (
                  <button
                    type="button"
                    disabled={applyingUpdate || restartingForUpdate}
                    onClick={() => void handleApplyUpdate(false)}
                    className="btn btn-primary"
                  >
                    {applyingUpdate && <HugeiconsIcon icon={RefreshIcon} className="h-3.5 w-3.5 animate-spin" />}
                    {applyingUpdate
                      ? tx('Preparing…', '正在准备更新…')
                      : tx('Update & Restart', '立即更新并重启')}
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Non-intrusive Floating Update Prompt Card */}
      {updateInfo?.update_available &&
        !updateInfo.disabled &&
        updateInfo.latest_version &&
        !updateBannerDismissed &&
        skippedUpdateVersion !== updateInfo.latest_version &&
        !updateModalOpen &&
        !restartingForUpdate && (
          <div
            role="region"
            aria-label={tx('New version available', '发现新版本')}
            className={`surface-card rise-in fixed right-4 z-40 w-[min(368px,calc(100vw-2rem))] border-ok-line p-4 sm:right-6 ${
              toast ? 'bottom-16' : 'bottom-4'
            }`}
          >
            <div className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <div className="flex items-center gap-2">
                  <span className="h-2 w-2 shrink-0 rounded-full bg-ok" />
                  <span className="text-[13.5px] font-semibold text-ink">
                    {tx(`Update available: v${updateInfo.latest_version}`, `发现新版本 v${updateInfo.latest_version}`)}
                  </span>
                  <span className="font-mono text-[11.5px] text-ink-4">v{displayVersion}</span>
                </div>
                <p className="mt-1.5 text-[12px] leading-relaxed text-ink-3">
                  {tx(
                    `Detected "${installModeLabel(updateInfo.install_mode)}". Click to safely update & restart without silently interrupting active GPUs.`,
                    `已识别为「${installModeLabel(updateInfo.install_mode)}」，点击即可一键安全更新并重启（若显卡运行中会先提醒，绝不静默中断）。`,
                  )}
                </p>
              </div>
              <button
                type="button"
                onClick={() => setUpdateBannerDismissed(true)}
                className="btn btn-quiet size-7 shrink-0 !p-0 text-ink-3 hover:text-ink"
                aria-label={tx('Remind later', '稍后提醒')}
                title={tx('Remind later', '稍后提醒')}
              >
                <HugeiconsIcon icon={Cancel01Icon} size={15} />
              </button>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                disabled={applyingUpdate}
                onClick={() => void handleApplyUpdate(false)}
                className="btn btn-primary h-8 px-3 text-[12.5px]"
              >
                {applyingUpdate && <HugeiconsIcon icon={RefreshIcon} className="h-3.5 w-3.5 animate-spin" />}
                {applyingUpdate
                  ? tx('Preparing…', '正在准备…')
                  : tx('Update & Restart', '立即更新并重启')}
              </button>
              <button
                type="button"
                disabled={applyingUpdate}
                onClick={() => setUpdateBannerDismissed(true)}
                className="btn btn-quiet h-8 px-2.5 text-[12px]"
              >
                {tx('Later', '稍后提醒')}
              </button>
              <button
                type="button"
                disabled={applyingUpdate}
                onClick={() => handleSkipUpdateVersion(updateInfo.latest_version)}
                className="btn btn-quiet ml-auto h-8 px-2 text-[12px] text-ink-3 hover:text-ink"
              >
                {tx(`Skip v${updateInfo.latest_version}`, '忽略此版本')}
              </button>
            </div>
          </div>
        )}

      {/* Minimal Floating Toast */}
      {toast && (
        <div
          role="status"
          className={`rise-in fixed bottom-4 left-4 right-4 z-50 rounded-[var(--radius-ctl)] border px-3.5 py-2 text-[14px] font-medium sm:left-auto sm:right-6 ${ toast.tone === 'error' ? 'border-err-line bg-err-soft text-err' : 'border-ink solid' }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
