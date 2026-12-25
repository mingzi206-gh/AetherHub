import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  ArrowLeft,
  Box,
  Check,
  Copy,
  Cpu,
  Globe,
  Layers,
  MessageSquare,
  Plus,
  Power,
  WifiOff,
} from 'lucide-react';
import type { AppState, DeployedService, PlatformStatus, ViewId } from './types';
import { apiRequest, copyToClipboard, setCsrfToken } from './lib/api';
import { useI18n } from './lib/i18n';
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
      subtitle: tx('Configure model, context window, and compute target with live VRAM budgeting', '双栏配置模型、上下文与算力节点，显存实时联动'),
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

  const [connModal, setConnModal] = useState<{
    open: boolean;
    mode: 'gateway' | 'service';
    serviceId?: string;
    title?: string;
  }>({ open: false, mode: 'gateway' });

  const [chatService, setChatService] = useState<DeployedService | null>(null);
  const [chatTarget, setChatTarget] = useState<{ serviceId?: string; threadId?: string }>({});
  const [chatMounted, setChatMounted] = useState(false);
  const [toast, setToast] = useState<{ msg: string; tone: 'info' | 'error' } | null>(null);
  const toastTimer = useRef<number | null>(null);
  const stateInFlight = useRef(false);
  const statePending = useRef(false);
  const sseDebounce = useRef<number | null>(null);
  const platformsInFlight = useRef(false);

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
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      if (connModal.open) {
        setConnModal((prev) => ({ ...prev, open: false }));
      } else if (chatService) {
        setChatService(null);
      } else if (view === 'deploy') {
        setView(deployReturnView === 'deploy' ? 'services' : deployReturnView);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [connModal.open, chatService, view, deployReturnView]);

  const openDeploy = (modelId?: string, mode: 'library' | 'link' | 'local' = 'library') => {
    if (view !== 'deploy') {
      setDeployReturnView(view);
    }
    setDeployInitialModel(modelId);
    setDeployInitialMode(mode);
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

  const navItems: Array<{ id: ViewId; label: string; icon: typeof Layers; badge?: number }> = [
    { id: 'services', label: tx('Services', '服务台'), icon: Layers, badge: readyCount || undefined },
    { id: 'compute', label: tx('Compute Nodes', '算力节点'), icon: Cpu },
    { id: 'models', label: tx('Models', '模型库'), icon: Box },
    { id: 'chat', label: tx('Quick Chat', '快速试聊'), icon: MessageSquare, badge: readyTextCount || undefined },
    { id: 'activity', label: tx('Activity', '运行记录'), icon: Activity, badge: runningCount || undefined },
  ];

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-[#FAFAFA] text-[#111113]">
      {/* Refined Sidebar Rail (matches Win11 Light DWM caption bar #F5F6F8) */}
      <aside className="flex w-[228px] shrink-0 flex-col border-r border-[#E8EAEE] bg-[#F5F6F8] px-3 py-4 select-none">
        {/* Brand */}
        <div className="mb-5 flex items-center gap-2.5 px-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-xl bg-[#111113] text-white shadow-[0_2px_6px_rgba(17,17,19,0.2)] ring-1 ring-black/10">
            <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2.1">
              <line x1="12" y1="7.8" x2="12" y2="2.5" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.4" />
              <line x1="15.6" y1="14.1" x2="20.6" y2="16.8" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.4" />
              <line x1="8.4" y1="14.1" x2="3.4" y2="16.8" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.4" />
              <polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2" />
              <circle cx="12" cy="12" r="2.7" fill="#10B981" stroke="none" />
            </svg>
          </div>
          <div className="leading-tight">
            <div className="text-[14px] font-semibold tracking-tight text-[#111113]">AetherHub</div>
            <div className="text-[10.5px] font-medium text-[#8A8F98]">AI Compute Studio</div>
          </div>
        </div>

        <div className="mb-1.5 px-2.5 text-[10.5px] font-semibold uppercase tracking-wider text-[#959AA5]">
          {tx('Workspace', '工作区')}
        </div>

        {/* Navigation */}
        <nav className="flex-1 space-y-0.5">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = view === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setView(item.id)}
                className={`group flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-[13px] font-medium transition ${
                  active
                    ? 'bg-white text-[#111113] shadow-[0_1px_2px_rgba(17,17,19,0.06)] ring-1 ring-[#E4E7EC]'
                    : 'text-[#555966] hover:bg-black/[0.04] hover:text-[#111113]'
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon
                    className={`h-4 w-4 stroke-[1.85] ${
                      active ? 'text-[#111113]' : 'text-[#777C87] group-hover:text-[#111113]'
                    }`}
                  />
                  {item.label}
                </span>
                {item.badge !== undefined && (
                  <span
                    className={`rounded-full px-1.5 py-0.5 font-mono text-[10.5px] leading-none ${
                      active ? 'bg-[#111113] text-white' : 'bg-[#E9ECF0] text-[#3F434D]'
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Compact Gateway Telemetry Card */}
        <div className="space-y-2 border-t border-[#E6E8EC] pt-3">
          <div className="flex items-center justify-between rounded-lg border border-[#E6E8EC] bg-white/80 px-2.5 py-1.5 text-[11px]">
            <span className="inline-flex items-center gap-1.5 font-medium text-[#555966]">
              <Globe className="h-3.5 w-3.5 text-[#777C87]" />
              {tx('Language', '界面语言')}
            </span>
            <div className="inline-flex rounded-md bg-[#F2F3F6] p-0.5 text-[10.5px] font-medium">
              <button
                type="button"
                onClick={() => setLocale('en')}
                className={`rounded px-1.5 py-0.5 transition ${
                  locale === 'en' ? 'bg-[#111113] text-white' : 'text-[#646873] hover:text-[#111113]'
                }`}
              >
                EN
              </button>
              <button
                type="button"
                onClick={() => setLocale('zh')}
                className={`rounded px-1.5 py-0.5 transition ${
                  locale === 'zh' ? 'bg-[#111113] text-white' : 'text-[#646873] hover:text-[#111113]'
                }`}
              >
                中文
              </button>
            </div>
          </div>

          {state?.gateway?.base_url && (
            <div
              onClick={() => setConnModal({ open: true, mode: 'gateway' })}
              className="cursor-pointer rounded-xl border border-[#E6E8EC] bg-white px-2.5 py-2 shadow-[0_1px_2px_rgba(0,0,0,0.02)] transition hover:border-[#C5C9D2]"
              title={tx('View gateway API key and client setup', '点击查看统一网关密钥与客户端接入配置')}
            >
              <div className="flex items-center justify-between text-[11px]">
                <span className="flex items-center gap-1.5 font-medium text-[#3F434D]">
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      offline ? 'bg-rose-500' : readyCount > 0 ? 'bg-emerald-500' : 'bg-neutral-300'
                    }`}
                  />
                  {offline ? tx('Offline', '已断开') : tx('Gateway', '统一网关')}
                  {!offline && (
                    <span
                      className={`rounded-full px-1.5 py-0.2 font-mono text-[10px] ${
                        readyCount > 0
                          ? 'bg-emerald-50 text-emerald-700'
                          : 'bg-[#F4F5F7] text-[#8A8F98]'
                      }`}
                    >
                      {readyCount > 0 ? tx(`${readyCount} Live`, `${readyCount} 在线`) : tx('Idle', '待部署')}
                    </span>
                  )}
                </span>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    void copySidebarGateway();
                  }}
                  className="text-[#8A8F98] hover:text-[#111113]"
                  title={tx('Copy unified gateway URL', '复制统一网关地址')}
                >
                  {copiedGw ? <Check className="h-3 w-3 text-emerald-600" /> : <Copy className="h-3 w-3" />}
                </button>
              </div>
              <code className="mt-1 block truncate text-[10.5px] text-[#646873]">
                {state.gateway.base_url.replace('http://', '')}
              </code>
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
              className="flex w-full items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-[12px] font-medium text-[#646873] transition hover:bg-rose-50 hover:text-rose-700"
            >
              <span className="flex items-center gap-2">
                <Power className="h-3.5 w-3.5" />
                {readyCount === 0 && runningCount === 0 && hasRunningCloudPlatform
                  ? tx('Release Idle GPUs', '释放待命云卡')
                  : tx('Stop All Cloud Services', '停止全部云服务')}
              </span>
              {readyCount === 0 && runningCount === 0 && hasRunningCloudPlatform && (
                <span className="h-1.5 w-1.5 rounded-full bg-amber-500" />
              )}
            </button>
          )}
        </div>
      </aside>

      {/* Main Column with Integrated Translucent Top Header */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-12 shrink-0 items-center justify-between border-b border-[#EBECEF] bg-white/85 px-8 backdrop-blur-md">
          <div className="flex items-center gap-2.5 text-[13.5px]">
            {view === 'deploy' && (
              <button
                type="button"
                onClick={() => setView(deployReturnView === 'deploy' ? 'services' : deployReturnView)}
                className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1 text-[12px] font-medium text-[#3F434D] transition hover:border-[#111113] hover:text-[#111113]"
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                {tx(
                  `Back to ${viewMeta[deployReturnView === 'deploy' ? 'services' : deployReturnView].title}`,
                  `返回${viewMeta[deployReturnView === 'deploy' ? 'services' : deployReturnView].title}`,
                )}
              </button>
            )}
            <span className="font-semibold text-[#111113]">{viewMeta[view].title}</span>
          </div>

          {view !== 'deploy' && (
            <button
              type="button"
              onClick={() => openDeploy(undefined, 'library')}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white shadow-xs transition hover:bg-neutral-800"
            >
              <Plus className="h-3.5 w-3.5" />
              {tx('Deploy Model', '部署模型')}
            </button>
          )}
        </header>

        <main
          className={`flex-1 ${
            view === 'chat' ? 'overflow-hidden p-4' : 'overflow-y-auto px-8 py-6'
          }`}
        >
          {offline && (
            <div className="mx-auto mb-4 flex max-w-[1100px] items-center gap-2 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-[12.5px] text-rose-700">
              <WifiOff className="h-4 w-4 shrink-0" />
              <span>{tx('Local backend is unreachable. Reconnecting automatically…', '本机后台服务暂未响应，正在自动重连…')}</span>
            </div>
          )}

          <ErrorBoundary onReset={() => setView('services')}>
            {!state ? (
              <div className="flex h-full items-center justify-center text-[13px] text-[#8A8F98]">
                {tx('Connecting to AetherHub local control plane…', '正在连接 AetherHub 本机控制面…')}
              </div>
            ) : (
              <>
                {view === 'deploy' && (
                  <DeployWorkspace
                    initialModel={deployInitialModel}
                    initialSourceMode={deployInitialMode}
                    returnLabel={viewMeta[deployReturnView === 'deploy' ? 'services' : deployReturnView].title}
                    state={state}
                    platforms={platforms}
                    onBack={() => setView(deployReturnView === 'deploy' ? 'services' : deployReturnView)}
                    onOpenCompute={() => setView('compute')}
                    onRefreshState={fetchState}
                    onSubmitted={() => {
                      setView('services');
                      void fetchState();
                    }}
                    onNotify={notify}
                  />
                )}
                {view === 'services' && (
                  <ServicesView
                    state={state}
                    platforms={platforms}
                    onRefresh={fetchState}
                    onOpenDeploy={openDeploy}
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

      {/* Minimal Floating Toast */}
      {toast && (
        <div
          role="status"
          className={`fixed bottom-5 right-6 z-50 rounded-xl border px-4 py-2.5 text-[12.5px] font-medium shadow-lg transition ${
            toast.tone === 'error'
              ? 'border-rose-200 bg-rose-50 text-rose-800'
              : 'border-[#E6E8EC] bg-[#111113] text-white'
          }`}
        >
          {toast.msg}
        </div>
      )}
    </div>
  );
}
