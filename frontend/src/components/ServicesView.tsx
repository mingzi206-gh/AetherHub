import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronRight,
  Clock,
  Cloud,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  FolderOpen,
  KeyRound,
  MessageSquare,
  Plus,
  RefreshCw,
  Square,
  Terminal,
  Trash2,
  X,
} from 'lucide-react';
import type { AppState, DeployedService, DeploymentBatch, DeploymentRow, PlatformStatus, StageDownload } from '../types';
import {
  apiRequest,
  copyToClipboard,
  formatBytes,
  formatContext,
  formatDurationRemaining,
  formatRelativeTime,
  openExternalUrl,
} from '../lib/api';
import { useI18n } from '../lib/i18n';

function LiveLogBox({ lines }: { lines: string[] }) {
  const { tx } = useI18n();
  const preRef = useRef<HTMLPreElement>(null);
  useEffect(() => {
    const el = preRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines.length]);
  return (
    <pre
      ref={preRef}
      className="mt-3 max-h-48 overflow-y-auto rounded-lg border border-[#E6E8EC] bg-[#FAFAFA] p-3 font-mono text-[11px] leading-relaxed text-[#3F434D] whitespace-pre-wrap break-all"
    >
      {lines.length ? lines.join('\n') : tx('Waiting for log output…', '等待日志输出…')}
    </pre>
  );
}

interface ServicesViewProps {
  state: AppState;
  platforms: Record<string, PlatformStatus>;
  onRefresh: () => Promise<void>;
  onOpenDeploy: (modelId?: string, mode?: 'library' | 'link' | 'local') => void;
  onOpenCompute: () => void;
  onOpenGatewayModal: () => void;
  onOpenServiceModal: (service: DeployedService) => void;
  onOpenChat: (service: DeployedService) => void;
  onOpenJobLog: (jobId: string) => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

interface FlatTask {
  batch: DeploymentBatch;
  row: DeploymentRow;
  index: number;
}

const STATE_LABELS: Record<string, { en: string; zh: string }> = {
  queued: { en: 'Queued', zh: '排队中' },
  running: { en: 'Deploying', zh: '部署中' },
  withdrawing: { en: 'Cancelling', zh: '取消中' },
  attention: { en: 'Attention', zh: '需处理' },
  failed: { en: 'Failed', zh: '失败' },
  invalid: { en: 'Invalid', zh: '配置无效' },
  cancelled: { en: 'Cancelled', zh: '已取消等待' },
  withdrawn: { en: 'Withdrawn', zh: '已撤销' },
  interrupted: { en: 'Interrupted', zh: '已中断' },
  stopped: { en: 'Stopped', zh: '已停止' },
};

export function ServicesView({
  state,
  platforms,
  onRefresh,
  onOpenDeploy,
  onOpenCompute,
  onOpenGatewayModal,
  onOpenServiceModal,
  onOpenChat,
  onOpenJobLog,
  onNotify,
}: ServicesViewProps) {
  const { isZh, tx, tProvider } = useI18n();
  const stateLabel = (s: string) => (STATE_LABELS[s] ? (isZh ? STATE_LABELS[s].zh : STATE_LABELS[s].en) : s);
  const [copiedId, setCopiedId] = useState('');
  const [busyId, setBusyId] = useState('');
  const [showArchive, setShowArchive] = useState(false);
  const [expandedLogJob, setExpandedLogJob] = useState('');

  const allTasks: FlatTask[] = (state.release?.batches || []).flatMap((batch) =>
    (batch.rows || []).map((row, index) => ({ batch, row, index })),
  );

  const isWithin24h = (iso?: string) => {
    if (!iso) return false;
    const ms = Date.parse(iso);
    return Number.isFinite(ms) && Date.now() - ms <= 24 * 3600 * 1000;
  };
  const readyServices = (state.release?.services || []).filter((s) => s.status === 'ready');
  const activeTasks = allTasks.filter((t) => ['running', 'queued', 'withdrawing'].includes(t.row.state));
  const recentFailedTasks = allTasks
    .filter((t) => ['attention', 'failed', 'invalid'].includes(t.row.state) && isWithin24h(t.batch.created))
    .slice(0, 3);
  const recentFailedKeys = new Set(recentFailedTasks.map((t) => `${t.batch.id}-${t.index}`));
  const archiveTasks = allTasks.filter(
    (t) =>
      !['success', 'running', 'queued', 'withdrawing'].includes(t.row.state) &&
      !recentFailedKeys.has(`${t.batch.id}-${t.index}`) &&
      isWithin24h(t.batch.created),
  );
  const gatewayAliases = state.gateway?.aliases || {};
  const aliasCount = Object.keys(gatewayAliases).length;
  const handoverPolicies = state.gateway?.lifecycle?.policies || {};
  const enabledHandoverCount = Object.values(handoverPolicies).filter((p) => p?.enabled).length;
  const activeHandoverCount = Object.keys(state.gateway?.lifecycle?.active_handovers || {}).length;

  // Surface a loud toast if any previously active task transitions into failed/attention
  const prevActiveRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    const prev = prevActiveRef.current;
    for (const { batch, row, index } of allTasks) {
      const k = `${batch.id}-${index}`;
      if (prev.has(k) && ['attention', 'failed', 'invalid'].includes(row.state)) {
        onNotify(
          tx(
            `Deployment incomplete (${row.title}): ${row.message || 'Check logs'}`,
            `部署未完成（${row.title}）：${row.message || '请查看日志'}`,
          ),
          'error',
        );
      } else if (prev.has(k) && row.state === 'success') {
        onNotify(tx(`Service ready: ${row.title}`, `服务已就绪：${row.title}`));
      }
    }
    prevActiveRef.current = new Set(activeTasks.map((t) => `${t.batch.id}-${t.index}`));
  }, [allTasks, activeTasks, onNotify]);

  const readyCloudCount = Object.entries(platforms).filter(
    ([id, p]) => id !== 'local-gpu' && p?.login === 'ready',
  ).length;
  const localEngineReady = Boolean(
    state.local?.ollama?.running || state.local?.llama?.running || state.local?.llama?.binary,
  );
  const availableNodesCount = readyCloudCount + (state.release?.machines?.length || 0) + (localEngineReady ? 1 : 0);

  const findRowForService = (serviceId: string) =>
    allTasks.find((t) => t.row.service === serviceId && t.row.state === 'success') ||
    allTasks.find((t) => t.row.service === serviceId);

  const doCopy = async (id: string, value: string, label: string) => {
    if (await copyToClipboard(value)) {
      setCopiedId(id);
      onNotify(tx(`Copied ${label}`, `已复制${label}`));
      setTimeout(() => setCopiedId(''), 1500);
    }
  };

  const runAction = async (key: string, fn: () => Promise<void>) => {
    setBusyId(key);
    try {
      await fn();
      await onRefresh();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Action failed', '操作失败'), 'error');
    } finally {
      setBusyId('');
    }
  };

  const comfyProbe = state.health?.services?.image;
  const healthyCount = readyServices.filter((svc) => {
    if (svc.kind === 'language' || svc.kind === 'webapp') {
      const p = state.health?.services?.[svc.id];
      return p ? p.ready : true;
    }
    return svc.machine === 'modelscope-nvidia' ? Boolean(comfyProbe?.ready) : true;
  }).length;
  const msGpuStopped =
    platforms['modelscope-nvidia']?.runtime === 'stopped' && !platforms['modelscope-nvidia']?.stale;

  const aliasesForService = (svc: DeployedService): string[] => {
    const mid = (svc.client_model_id || svc.id).toLowerCase();
    const matched: string[] = [];
    for (const [alias, rawTarget] of Object.entries(gatewayAliases)) {
      const targets = String(rawTarget || '')
        .split(',')
        .map((t) => t.trim().toLowerCase())
        .filter(Boolean);
      if (targets.some((t) => t === mid || t === svc.id.toLowerCase() || (mid.startsWith(t + '-') && t.length >= 4))) {
        matched.push(alias);
      }
    }
    return matched;
  };

  return (
    <div className="mx-auto max-w-[1100px] space-y-5">
      {/* Compact Unified Gateway Command Bar */}
      <section className="surface-card flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-2.5">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-[#111113]">
            <span
              className={`h-2 w-2 rounded-full ${
                healthyCount > 0 ? 'bg-emerald-500' : readyServices.length > 0 ? 'bg-amber-500' : 'bg-neutral-300'
              }`}
            />
            {tx('Unified Gateway', '统一网关')}
          </span>
          <button
            type="button"
            onClick={() => doCopy('gw-url', state.gateway.base_url, tx('gateway URL', '网关地址'))}
            className="group inline-flex max-w-full items-center gap-1.5 rounded-lg border border-[#E6E8EC] bg-[#FAFAFA] px-2.5 py-1 font-mono text-[12px] text-[#111113] transition-colors hover:border-[#111113] hover:bg-white"
            title={tx('Click to copy OpenAI / Anthropic unified gateway URL', '点击复制 OpenAI / Anthropic 统一网关地址')}
          >
            <span className="truncate">{state.gateway.base_url}</span>
            {copiedId === 'gw-url' ? (
              <Check className="h-3.5 w-3.5 shrink-0 text-emerald-600" />
            ) : (
              <Copy className="h-3 w-3 shrink-0 text-[#8A8F98] transition-colors group-hover:text-[#111113]" />
            )}
          </button>
          <div className="flex flex-wrap items-center gap-1.5 text-[11.5px] text-[#646873] tabular-nums">
            <span className="rounded-full bg-[#F4F5F7] px-2 py-0.5 font-mono text-[#3F434D]">
              {healthyCount}/{readyServices.length} {tx('online', '在线')}
            </span>
            {aliasCount > 0 && (
              <span className="rounded-full bg-[#F4F5F7] px-2 py-0.5 font-mono text-[#4A4E5A]">
                {tx(`${aliasCount} aliases`, `${aliasCount} 别名`)}
              </span>
            )}
            {(enabledHandoverCount > 0 || activeHandoverCount > 0) && (
              <span
                className={`rounded-full px-2 py-0.5 font-medium ${
                  activeHandoverCount > 0 ? 'bg-amber-50 text-amber-800' : 'bg-emerald-50 text-emerald-700'
                }`}
              >
                {activeHandoverCount > 0
                  ? tx(`Handover active (${activeHandoverCount})`, `热备切换中 (${activeHandoverCount})`)
                  : tx(`Handover ready (${enabledHandoverCount})`, `热备已启 (${enabledHandoverCount})`)}
              </span>
            )}
            <button
              type="button"
              onClick={onOpenCompute}
              className="inline-flex items-center gap-1 rounded-full border border-[#E6E8EC] bg-white px-2 py-0.5 text-[#3F434D] transition-colors hover:border-[#111113] hover:text-[#111113]"
              title={tx('Inspect compute nodes and quotas', '查看算力节点与配额')}
            >
              <Cpu className="h-3 w-3" />
              <span className="font-mono">{availableNodesCount}</span>
              {tx('nodes', '节点')}
              <ArrowUpRight className="h-3 w-3 text-[#8A8F98]" />
            </button>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <button
            type="button"
            onClick={onOpenGatewayModal}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white transition-colors hover:bg-neutral-800"
          >
            <KeyRound className="h-3.5 w-3.5" />
            {tx('Keys & Routing', '密钥与路由')}
          </button>
        </div>
      </section>

      {/* Active Deploying Tasks */}
      {activeTasks.length > 0 && (
        <section className="space-y-2.5">
          <div className="flex items-center gap-2 text-[11.5px] font-semibold uppercase tracking-wider text-[#646873]">
            <span className="h-2 w-2 rounded-full bg-amber-500 animate-status-pulse" />
            {tx(`Deploying (${activeTasks.length})`, `正在部署 (${activeTasks.length})`)}
          </div>
          <div className="space-y-2.5">
            {activeTasks.map(({ batch, row, index }) => {
              const job = state.jobs.find((j) => j.id === row.job);
              const modelMeta = state.catalog.models.find((m) => m.id === row.model);
              const down: StageDownload | undefined = (() => {
                const stages = job?.stages || [];
                for (let s = stages.length - 1; s >= 0; s--) {
                  if (stages[s]?.download) return stages[s].download;
                }
                return undefined;
              })();
              const pct =
                down && down.total_bytes && down.total_bytes > 0 && down.completed_bytes != null
                  ? Math.min(100, Math.round((down.completed_bytes / down.total_bytes) * 100))
                  : null;
              const logsOpen = expandedLogJob === (row.job || `${batch.id}-${index}`);
              const taskKey = `${batch.id}-${index}`;

              return (
                <div
                  key={taskKey}
                  className="rounded-xl border border-amber-200 bg-white p-4 shadow-[0_1px_3px_rgba(245,158,11,0.08)]"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2 min-w-0">
                        <span className="text-[14px] font-semibold text-[#111113]">{row.title}</span>
                        <span className="rounded-md bg-[#F4F5F7] px-2 py-0.5 text-[11.5px] text-[#4A4E5A]">
                          {tProvider(row.machine || '', row.machine_name)}
                        </span>
                        {row.context && (
                          <span className="font-mono text-[11.5px] text-[#646873]">
                            {formatContext(row.context)}
                          </span>
                        )}
                        {modelMeta?.shard_count && modelMeta.shard_count > 1 && (
                          <span className="rounded bg-blue-50 px-1.5 py-0.5 text-[10.5px] font-medium text-blue-700">
                            {tx(`${modelMeta.shard_count} shards`, `${modelMeta.shard_count}分片`)}
                          </span>
                        )}
                      </div>
                      {modelMeta?.source && (
                        <div className="mt-0.5 truncate font-mono text-[11px] text-[#8A8F98]">
                          {tx('Source: ', '来源：')}{modelMeta.source}
                        </div>
                      )}
                    </div>
                    <div className="flex items-center gap-2">
                      {(row.machine === 'modelscope-nvidia' ||
                        row.machine === 'modelscope-amd' ||
                        (!row.machine && (row.message || '').includes('魔搭'))) && (
                        <button
                          type="button"
                          onClick={() => openExternalUrl('https://www.modelscope.cn/my/mynotebook')}
                          className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 px-2.5 py-1 text-[12px] font-medium text-amber-900 hover:bg-amber-100"
                        >
                          {tx('Start ModelScope GPU', '启动魔搭 GPU')}
                          <ExternalLink className="h-3 w-3" />
                        </button>
                      )}
                      {(row.machine === 'radeon' || (!row.machine && (row.message || '').includes('Radeon'))) && (
                        <button
                          type="button"
                          onClick={() => openExternalUrl('https://developer.amd.com.cn/radeon/')}
                          className={
                            (row.message || '').includes('验证') || (row.message || '').includes('弹出平台开机页')
                              ? 'inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 px-2.5 py-1 text-[12px] font-medium text-amber-900 hover:bg-amber-100'
                              : 'inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1 text-[12px] font-medium text-[#4A4E5A] hover:bg-neutral-50'
                          }
                        >
                          {(row.message || '').includes('验证') || (row.message || '').includes('弹出平台开机页')
                            ? tx('Launch Radeon GPU', '启动 Radeon GPU')
                            : tx('Radeon Console', 'Radeon 控制台')}
                          <ExternalLink className="h-3 w-3" />
                        </button>
                      )}
                      {job && (
                        <button
                          type="button"
                          onClick={() => setExpandedLogJob(logsOpen ? '' : job.id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] px-2.5 py-1 text-[12px] text-[#4A4E5A] hover:bg-neutral-50"
                        >
                          <Terminal className="h-3.5 w-3.5" />
                          {tx('Logs', '日志')}
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={busyId === `wd-${taskKey}` || row.state === 'withdrawing'}
                        onClick={() =>
                          runAction(`wd-${taskKey}`, async () => {
                            await apiRequest('/api/deployments/withdraw', { body: { id: batch.id, index } });
                            onNotify(tx('Cancellation requested', '已请求取消本机等待'));
                          })
                        }
                        className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] px-2.5 py-1 text-[12px] text-[#646873] hover:border-rose-300 hover:text-rose-600 disabled:opacity-40"
                      >
                        <X className="h-3.5 w-3.5" />
                        {row.state === 'withdrawing' ? tx('Cancelling…', '取消中…') : tx('Cancel', '取消')}
                      </button>
                    </div>
                  </div>

                  <p className="mt-2 text-[12.5px] text-[#4A4E5A]">{row.message || tx('Preparing…', '准备中…')}</p>

                  <div className="mt-3 space-y-1.5">
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#EFEFF2]">
                      <div
                        className={`h-full rounded-full transition-[width] duration-300 ${
                          pct === null ? 'w-1/4 bg-amber-400 animate-pulse' : 'bg-[#111113]'
                        }`}
                        style={pct !== null ? { width: `${Math.max(2, pct)}%` } : undefined}
                      />
                    </div>
                    {down ? (
                      <div className="flex items-center justify-between font-mono text-[11px] text-[#646873]">
                        <span>{down.label}{pct !== null ? ` (${pct}%)` : ''}</span>
                        <span>
                          {formatBytes(down.completed_bytes)}
                          {down.total_bytes ? ` / ${formatBytes(down.total_bytes)}` : ''}
                          {down.bytes_per_second ? ` · ${formatBytes(down.bytes_per_second)}/s` : ''}
                        </span>
                      </div>
                    ) : (
                      <div className="font-mono text-[11px] text-[#8A8F98]">
                        {tx('Preparing cloud runtime; click "Logs" above for live progress…', '正在执行云端准备阶段，可点右上角「日志」查看实时进度…')}
                      </div>
                    )}
                  </div>

                  {logsOpen && job && <LiveLogBox lines={job.logs || []} />}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Prominent Recent Failed / Attention Banner (never silently buried in collapsed archive) */}
      {recentFailedTasks.length > 0 && (
        <section className="space-y-2">
          <div className="flex items-center gap-2 text-[11.5px] font-semibold uppercase tracking-wider text-rose-700">
            <AlertTriangle className="h-3.5 w-3.5" />
            {tx(`Deployments Needing Attention (${recentFailedTasks.length})`, `需处理的部署 (${recentFailedTasks.length})`)}
          </div>
          <div className="space-y-2">
            {recentFailedTasks.map(({ batch, row, index }) => {
              const taskKey = `${batch.id}-${index}`;
              return (
                <div
                  key={taskKey}
                  className="rounded-xl border border-rose-200 bg-rose-50/55 p-3.5 text-[12.5px]"
                >
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-[#111113]">{row.title || tx('Untitled Item', '未命名项')}</span>
                        <span className="rounded bg-white px-1.5 py-0.5 text-[11px] text-[#4A4E5A] ring-1 ring-rose-200/70">
                          {tProvider(row.machine || '', row.machine_name)}
                        </span>
                        <span className="rounded-full bg-rose-100 px-2 py-0.5 text-[11px] font-medium text-rose-800">
                          {stateLabel(row.state)}
                        </span>
                      </div>
                      {row.message && (
                        <p className="text-[12px] leading-relaxed text-rose-900 break-words">{row.message}</p>
                      )}
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {row.job && (
                        <button
                          type="button"
                          onClick={() => onOpenJobLog(row.job!)}
                          className="rounded-lg border border-rose-200 bg-white px-2.5 py-1 text-[11.5px] font-medium text-[#3F434D] hover:bg-rose-50"
                        >
                          {tx('View Logs', '查看日志')}
                        </button>
                      )}
                      {row.model && row.state !== 'invalid' && (
                        <button
                          type="button"
                          disabled={busyId === `retry-${taskKey}`}
                          onClick={() =>
                            runAction(`retry-${taskKey}`, async () => {
                              await apiRequest('/api/deployments/retry', { body: { id: batch.id, index } });
                              onNotify(tx(`Resubmitted ${row.title}`, `已重新提交 ${row.title}`));
                            })
                          }
                          className="rounded-lg bg-[#111113] px-2.5 py-1 text-[11.5px] font-medium text-white hover:bg-neutral-800 disabled:opacity-40"
                        >
                          {tx('Retry', '重试')}
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={busyId === `dis-${taskKey}`}
                        onClick={() =>
                          runAction(`dis-${taskKey}`, async () => {
                            await apiRequest('/api/deployments/dismiss', { body: { id: batch.id, index } });
                          })
                        }
                        className="rounded-lg p-1 text-rose-700/70 hover:bg-rose-100 hover:text-rose-800"
                        title={tx('Dismiss alert', '清除此条提示')}
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Deployed Ready Services Grid */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-[11.5px] font-semibold uppercase tracking-wider text-[#646873]">
            {tx(`Deployed Services (${readyServices.length})`, `已部署服务 (${readyServices.length})`)}
          </h2>
        </div>

        {readyServices.length === 0 ? (
          availableNodesCount === 0 ? (
            <div className="bg-dot-subtle rounded-2xl border border-[#E6E8EC] bg-white px-6 py-12">
              <div className="mx-auto max-w-[680px] text-center">
                <div className="mx-auto mb-3.5 flex h-11 w-11 items-center justify-center rounded-2xl bg-[#111113] text-white shadow-md">
                  <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2">
                    <line x1="12" y1="7.8" x2="12" y2="2.5" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.35" />
                    <line x1="15.6" y1="14.1" x2="20.6" y2="16.8" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.35" />
                    <line x1="8.4" y1="14.1" x2="3.4" y2="16.8" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.35" />
                    <polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2" />
                    <circle cx="12" cy="12" r="2.6" fill="#10B981" stroke="none" />
                  </svg>
                </div>
                <h3 className="text-[16px] font-semibold text-[#111113]">{tx('Welcome to AetherHub', '欢迎使用 AetherHub')}</h3>
                <p className="mt-1.5 text-[12.5px] text-[#646873]">
                  {tx(
                    'Pick the fastest path to deploy your first model — no need to configure every provider upfront.',
                    '选一条最顺手的起步方式，无需配置全部平台即可运行第一个模型',
                  )}
                </p>

                <div className="mt-6 grid grid-cols-1 gap-3.5 text-left sm:grid-cols-2">
                  <div className="flex flex-col justify-between rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-4">
                    <div>
                      <div className="flex items-center gap-2 text-[13.5px] font-semibold text-[#111113]">
                        <Cpu className="h-4 w-4 shrink-0 text-emerald-600" />
                        <span className="whitespace-nowrap">{tx('Local GPU / Mac', '本机显卡直跑')}</span>
                        <span className="shrink-0 whitespace-nowrap rounded bg-emerald-50 px-1.5 py-0.5 text-[10.5px] font-medium text-emerald-700">
                          {tx('No Sign-In', '零注册')}
                        </span>
                      </div>
                      <p className="mt-1.5 text-[12px] leading-relaxed text-[#646873]">
                        {tx(
                          'Connect local Ollama or load existing .gguf weights directly from disk with zero download.',
                          '连接本机 Ollama，或直接选择磁盘上已有的 .gguf 权重免下载运行',
                        )}
                      </p>
                    </div>
                    <div className="mt-4 flex flex-wrap gap-2">
                      <button
                        type="button"
                        onClick={() => onOpenDeploy(undefined, 'local')}
                        className="inline-flex items-center gap-1 rounded-lg bg-[#111113] px-3 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                      >
                        <FolderOpen className="h-3.5 w-3.5" />
                        {tx('Import Local GGUF', '导入本地 GGUF')}
                      </button>
                      <button
                        type="button"
                        onClick={onOpenCompute}
                        className="rounded-lg border border-[#DCDFE5] bg-white px-3 py-1.5 text-[12px] font-medium text-[#3F434D] hover:border-[#111113] hover:text-[#111113]"
                      >
                        {tx('Configure Local Engine', '配置本机引擎')}
                      </button>
                    </div>
                  </div>

                  <div className="flex flex-col justify-between rounded-xl border border-[#E6E8EC] bg-[#FAFAFA] p-4">
                    <div>
                      <div className="flex items-center gap-2 text-[13.5px] font-semibold text-[#111113]">
                        <Cloud className="h-4 w-4 shrink-0 text-sky-600" />
                        <span className="whitespace-nowrap">{tx('Free Cloud GPUs', '连接免费云端 GPU')}</span>
                        <span className="shrink-0 whitespace-nowrap rounded bg-sky-50 px-1.5 py-0.5 text-[10.5px] font-medium text-sky-700">
                          {tx('No Local GPU', '免本地显卡')}
                        </span>
                      </div>
                      <p className="mt-1.5 text-[12px] leading-relaxed text-[#646873]">
                        {tx(
                          'Sign in to any free GPU platform (Radeon 48G, ModelScope 24G/192G, Kaggle Dual T4, or Colab T4) to deploy in one click.',
                          '先登录 1 个常用免费平台（如魔搭 24G、Colab 免费 T4 或 Radeon 48G）即可一键部署大模型',
                        )}
                      </p>
                    </div>
                    <div className="mt-4">
                      <button
                        type="button"
                        onClick={onOpenCompute}
                        className="inline-flex items-center gap-1 rounded-lg bg-[#111113] px-3.5 py-1.5 text-[12px] font-medium text-white hover:bg-neutral-800"
                      >
                        {tx('Connect a Free Cloud GPU', '去连接 1 个免费云卡')}
                        <ArrowUpRight className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="bg-dot-subtle flex flex-col items-center justify-center rounded-2xl border border-[#E6E8EC] bg-white px-6 py-16 text-center">
              <div className="mb-3.5 flex h-11 w-11 items-center justify-center rounded-2xl bg-[#111113] text-white shadow-md">
                <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2">
                  <line x1="12" y1="7.8" x2="12" y2="2.5" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.35" />
                  <line x1="15.6" y1="14.1" x2="20.6" y2="16.8" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.35" />
                  <line x1="8.4" y1="14.1" x2="3.4" y2="16.8" stroke="currentColor" strokeOpacity="0.45" strokeWidth="1.35" />
                  <polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2" />
                  <circle cx="12" cy="12" r="2.6" fill="#10B981" stroke="none" />
                </svg>
              </div>
              <h3 className="text-[15px] font-semibold text-[#111113]">{tx('Ready to deploy your first model', '准备就绪，开始部署你的模型')}</h3>
              <p className="mt-1.5 max-w-md text-[12.5px] leading-relaxed text-[#646873]">
                {tx(
                  `${availableNodesCount} compute nodes are ready. Deploy from curated presets, paste any Hugging Face / ModelScope link, or import a local GGUF.`,
                  `当前已有 ${availableNodesCount} 个可用算力节点，支持精选模型、粘贴 HF / 魔搭链接或导入本机 GGUF`,
                )}
              </p>
              <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5">
                <button
                  type="button"
                  onClick={() => onOpenDeploy(undefined, 'library')}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#111113] px-4 py-2 text-[13px] font-medium text-white shadow-xs transition hover:bg-neutral-800"
                >
                  <Plus className="h-4 w-4" />
                  {tx('Deploy Model', '部署模型')}
                </button>
                <button
                  type="button"
                  onClick={onOpenCompute}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#DCDFE5] bg-white px-4 py-2 text-[13px] font-medium text-[#111113] transition hover:border-[#111113]"
                >
                  <Cpu className="h-3.5 w-3.5" />
                  {tx(`Compute Nodes (${availableNodesCount})`, `算力节点 (${availableNodesCount})`)}
                </button>
              </div>
            </div>
          )
        ) : (
          <div className="grid grid-cols-1 gap-3.5 lg:grid-cols-2">
            {readyServices.map((svc) => {
              const linked = findRowForService(svc.id);
              const platformLabel = tProvider(
                svc.machine,
                linked?.row.machine_name || state.catalog.providers.find((p) => p.id === svc.machine)?.name || svc.machine,
              );
              const modelId = svc.client_model_id || svc.id;
              const isMsImage = svc.kind === 'image' && svc.machine === 'modelscope-nvidia';
              const serviceProbe = state.health?.services?.[svc.id];
              const svcMetrics = state.gateway?.metrics?.services?.[svc.id];
              const svcLifecycle = state.gateway?.lifecycle?.services?.[svc.id];
              const remainingLabel = formatDurationRemaining(svcLifecycle?.remaining_sec);
              const endpointReady =
                svc.kind === 'webapp' || svc.kind === 'language'
                  ? serviceProbe
                    ? serviceProbe.ready
                    : true
                  : isMsImage
                    ? comfyProbe?.ready
                    : true;
              const endpointStatusLabel =
                svc.kind === 'webapp' || svc.kind === 'language'
                  ? serviceProbe?.label || tx('Reachable', '可达')
                  : endpointReady
                    ? tx('Reachable', '可达')
                    : tx('Offline', '未连通');
              const entryLinks = svc.entry_links?.length
                ? svc.entry_links
                : svc.ui_url
                  ? [{ label: tx('Open App', '打开应用'), url: svc.ui_url }]
                  : [];
              const boundAliases = svc.kind === 'language' ? aliasesForService(svc) : [];
              const hasActiveHandover = boundAliases.some(
                (a) => Boolean(state.gateway?.lifecycle?.active_handovers?.[a]),
              );
              const hasHandoverPolicy = boundAliases.some((a) => Boolean(handoverPolicies[a]?.enabled));
              const isColabKeepalive =
                (svc.machine === 'colab-a100' || svc.machine === 'colab-t4') &&
                state.colab_settings?.keepalive_enabled !== false;
              const isDisconnected =
                (isMsImage && (msGpuStopped || endpointReady === false)) ||
                ((svc.kind === 'webapp' || svc.kind === 'language') && endpointReady === false);
              const copyTarget =
                svc.kind === 'language'
                  ? modelId
                  : svc.ui_url || svc.bridge_base || 'http://127.0.0.1:18189';

              return (
                <article
                  key={svc.id}
                  className="surface-card surface-card-hover flex flex-col justify-between rounded-xl p-4"
                >
                  <div>
                    {/* Layer 1: Title + Status Eyebrow */}
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span
                            className={`h-2 w-2 shrink-0 rounded-full ${
                              isDisconnected ? 'bg-amber-500' : 'bg-emerald-500'
                            }`}
                          />
                          <h3 className="truncate text-[14.5px] font-semibold tracking-tight text-[#111113]">
                            {svc.title}
                          </h3>
                          {isDisconnected && (
                            <span className="shrink-0 rounded bg-rose-50 px-1.5 py-0.5 text-[10.5px] font-medium text-rose-700 ring-1 ring-rose-200">
                              {isMsImage && msGpuStopped ? tx('GPU Stopped', 'GPU 已关机') : endpointStatusLabel}
                            </span>
                          )}
                        </div>
                        <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[11.5px] text-[#646873] tabular-nums">
                          <span className="font-medium text-[#3F434D]">{platformLabel}</span>
                          {svc.context && <span className="font-mono">{formatContext(svc.context)}</span>}
                          {svc.kind !== 'language' && (
                            <span>
                              {svc.kind === 'webapp' ? (svc.space_id ? 'HF Space' : 'WebApp') : 'ComfyUI'}
                            </span>
                          )}
                          {svc.kind === 'language' && svcMetrics && svcMetrics.requests > 0 && (
                            <span
                              className="font-mono text-emerald-700"
                              title={tx(
                                `Total ${svcMetrics.requests} requests, ${svcMetrics.errors} errors`,
                                `累计 ${svcMetrics.requests} 次请求，失败 ${svcMetrics.errors} 次`,
                              )}
                            >
                              {svcMetrics.avg_tps ? `${svcMetrics.avg_tps} tok/s` : `${svcMetrics.requests} req`}
                              {svcMetrics.last_ttft_ms ? ` · ${svcMetrics.last_ttft_ms}ms` : ''}
                            </span>
                          )}
                          {remainingLabel && (
                            <span
                              className={`inline-flex items-center gap-1 font-mono text-[11px] ${
                                svcLifecycle?.state === 'expiring_soon' || svcLifecycle?.draining
                                  ? 'font-medium text-amber-700'
                                  : 'text-[#646873]'
                              }`}
                              title={tx('Estimated remaining cloud session window', '预估云端单次会话剩余窗口')}
                            >
                              <Clock className="h-3 w-3" />
                              {svcLifecycle?.draining ? tx('Draining', '排空退场中') : remainingLabel}
                            </span>
                          )}
                          {isColabKeepalive && !isDisconnected && (
                            <span className="rounded bg-emerald-50 px-1.5 py-0.5 text-[10.5px] font-medium text-emerald-700">
                              {tx('Keepalive', '保活')}
                            </span>
                          )}
                          {(hasActiveHandover || hasHandoverPolicy) && (
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10.5px] font-medium ${
                                hasActiveHandover
                                  ? 'bg-amber-50 text-amber-800'
                                  : 'bg-[#F4F5F7] text-[#3F434D]'
                              }`}
                            >
                              {hasActiveHandover ? tx('Handover Active', '热备接力中') : tx('Standby', '热备')}
                            </span>
                          )}
                        </div>
                      </div>
                      <span className="shrink-0 text-[11px] text-[#8A8F98]">
                        {formatRelativeTime(svc.verified_at)}
                      </span>
                    </div>

                    {/* Layer 2: Click-to-Copy Model ID / Endpoint Strip + Alias Chips */}
                    <div className="mt-3 space-y-1.5">
                      <button
                        type="button"
                        onClick={() =>
                          doCopy(
                            svc.id,
                            copyTarget,
                            svc.kind === 'language' ? tx('Model ID', '模型 ID') : tx('endpoint URL', '访问地址'),
                          )
                        }
                        className="group flex w-full items-center justify-between gap-2 rounded-lg border border-[#ECEEF2] bg-[#FAFAFA] px-2.5 py-1.5 text-left transition-colors hover:border-[#111113] hover:bg-white"
                        title={
                          svc.kind === 'language'
                            ? tx('Click to copy Model ID', '点击整条复制 Model ID')
                            : tx('Click to copy endpoint URL', '点击复制访问地址')
                        }
                      >
                        <code className="truncate text-[12px] text-[#3F434D] group-hover:text-[#111113]">
                          {copyTarget}
                        </code>
                        <span className="inline-flex shrink-0 items-center gap-1 text-[11px] text-[#8A8F98] group-hover:text-[#111113]">
                          {copiedId === svc.id ? (
                            <>
                              <Check className="h-3.5 w-3.5 text-emerald-600" />
                              <span className="text-emerald-600">{tx('Copied', '已复制')}</span>
                            </>
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                        </span>
                      </button>

                      {boundAliases.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {boundAliases.map((alias) => (
                            <button
                              key={alias}
                              type="button"
                              onClick={() =>
                                doCopy(`alias-${svc.id}-${alias}`, alias, tx(`alias ${alias}`, `别名 ${alias}`))
                              }
                              className="inline-flex items-center gap-1 rounded-md border border-[#E6E8EC] bg-white px-2 py-0.5 font-mono text-[11px] text-[#3F434D] transition-colors hover:border-[#111113] hover:text-[#111113]"
                              title={tx(`Click to copy routing alias ${alias}`, `点击复制路由别名 ${alias}`)}
                            >
                              <span className="text-[#8A8F98]">@</span>
                              {alias}
                              {copiedId === `alias-${svc.id}-${alias}` && (
                                <Check className="h-3 w-3 text-emerald-600" />
                              )}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[#F2F3F5] pt-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {isDisconnected ? (
                        <>
                          <button
                            type="button"
                            disabled={busyId === `re-${svc.id}`}
                            onClick={() => {
                              if (linked) {
                                void runAction(`re-${svc.id}`, async () => {
                                  await apiRequest('/api/deployments/retry', {
                                    body: { id: linked.batch.id, index: linked.index },
                                  });
                                  onNotify(tx(`Reconnect queued: ${svc.title}`, `已提交重连/重建：${svc.title}`));
                                });
                              } else {
                                onOpenDeploy(
                                  svc.space_id ? `space:${svc.space_id}` : undefined,
                                  svc.space_id ? 'library' : 'library',
                                );
                              }
                            }}
                            className="inline-flex items-center gap-1 rounded-lg bg-[#111113] px-2.5 py-1.5 text-[12px] font-medium text-white transition-colors hover:bg-neutral-800 disabled:opacity-40"
                          >
                            <RefreshCw className="h-3.5 w-3.5" />
                            {tx('Reconnect', '重连/重建')}
                          </button>
                          <button
                            type="button"
                            disabled={busyId === `dismiss-${svc.id}`}
                            onClick={() =>
                              runAction(`dismiss-${svc.id}`, async () => {
                                await apiRequest('/api/services/dismiss', { body: { id: svc.id } });
                                onNotify(tx(`Dismissed stale service: ${svc.title}`, `已清理失联记录：${svc.title}`));
                              })
                            }
                            className="inline-flex items-center gap-1 rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1.5 text-[12px] font-medium text-amber-800 transition-colors hover:bg-amber-100 disabled:opacity-40"
                            title={tx('Remove stale local record from gateway without touching remote instance', '仅清理本地失联记录并从网关摘除，不操作远端')}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                            {tx('Dismiss', '清理失联')}
                          </button>
                        </>
                      ) : svc.kind === 'language' ? (
                        <>
                          <button
                            type="button"
                            onClick={() => onOpenServiceModal(svc)}
                            className="inline-flex items-center gap-1 rounded-lg bg-[#111113] px-2.5 py-1.5 text-[12px] font-medium text-white transition-colors hover:bg-neutral-800"
                          >
                            <KeyRound className="h-3.5 w-3.5" />
                            {tx('Connect', '连接')}
                          </button>
                          <button
                            type="button"
                            onClick={() => onOpenChat(svc)}
                            className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#111113] transition-colors hover:bg-neutral-50"
                          >
                            <MessageSquare className="h-3.5 w-3.5" />
                            {tx('Chat', '试聊')}
                          </button>
                        </>
                      ) : svc.kind === 'webapp' ? (
                        <>
                          {entryLinks.map((entry, entryIdx) => (
                            <button
                              key={entry.url}
                              type="button"
                              onClick={() => openExternalUrl(entry.url)}
                              className={
                                entryIdx === 0
                                  ? 'inline-flex items-center gap-1 rounded-lg bg-[#111113] px-2.5 py-1.5 text-[12px] font-medium text-white transition-colors hover:bg-neutral-800'
                                  : 'inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#3F434D] transition-colors hover:bg-neutral-50'
                              }
                            >
                              {entryIdx === 0 && entryLinks.length > 1 ? tx(`Open ${entry.label}`, `打开 ${entry.label}`) : entry.label}
                              <ExternalLink className="h-3 w-3" />
                            </button>
                          ))}
                          <button
                            type="button"
                            onClick={() => onOpenServiceModal(svc)}
                            className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#111113] transition-colors hover:bg-neutral-50"
                          >
                            <KeyRound className="h-3.5 w-3.5" />
                            {tx('API Setup', 'API 连接')}
                          </button>
                        </>
                      ) : (
                        <>
                          <button
                            type="button"
                            onClick={() => openExternalUrl(svc.ui_url || 'http://127.0.0.1:18189')}
                            className="inline-flex items-center gap-1 rounded-lg bg-[#111113] px-2.5 py-1.5 text-[12px] font-medium text-white transition-colors hover:bg-neutral-800"
                          >
                            {tx('Open ComfyUI', '打开 ComfyUI')}
                            <ExternalLink className="h-3 w-3" />
                          </button>
                          <button
                            type="button"
                            onClick={() => onOpenServiceModal(svc)}
                            className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#111113] transition-colors hover:bg-neutral-50"
                          >
                            <KeyRound className="h-3.5 w-3.5" />
                            {tx('API Setup', 'API 连接')}
                          </button>
                          <a
                            href="/api/workflow/qwen-image"
                            download="AetherHub-Qwen-Image.json"
                            className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] bg-white px-2.5 py-1.5 text-[12px] font-medium text-[#3F434D] transition-colors hover:bg-neutral-50"
                          >
                            <Download className="h-3.5 w-3.5" />
                            {tx('Workflow', '工作流')}
                          </a>
                        </>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5">
                      {!isDisconnected && linked && (
                        <button
                          type="button"
                          disabled={busyId === `re-${svc.id}`}
                          onClick={() =>
                            runAction(`re-${svc.id}`, async () => {
                              await apiRequest('/api/deployments/retry', {
                                body: { id: linked.batch.id, index: linked.index },
                              });
                              onNotify(tx('Re-verify submitted', '已提交重新连接验证'));
                            })
                          }
                          className="rounded-lg p-1.5 text-[#646873] transition-colors hover:bg-neutral-100 hover:text-[#111113] disabled:opacity-40"
                          title={tx('Reconnect and re-verify', '重新连接并验证')}
                        >
                          <RefreshCw className="h-3.5 w-3.5" />
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={busyId === `stop-${svc.id}`}
                        onClick={() => {
                          if (!window.confirm(tx(`Stop service "${svc.title}"?`, `确认停止服务「${svc.title}」吗？`))) return;
                          void runAction(`stop-${svc.id}`, async () => {
                            await apiRequest('/api/services/stop', { body: { id: svc.id } });
                            onNotify(tx(`Stopping ${svc.title}`, `正在停止 ${svc.title}`));
                          });
                        }}
                        className="inline-flex items-center gap-1 rounded-lg border border-[#E2E5EA] px-2.5 py-1.5 text-[12px] font-medium text-[#646873] transition-colors hover:border-rose-200 hover:bg-rose-50 hover:text-rose-700 disabled:opacity-40"
                      >
                        <Square className="h-3 w-3 fill-current" />
                        {tx('Stop', '停止')}
                      </button>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>

      {/* Collapsible Failed / Stopped Archive */}
      {archiveTasks.length > 0 && (
        <section className="surface-card overflow-hidden rounded-xl">
          <div className="flex items-center justify-between px-4 py-3">
            <button
              type="button"
              onClick={() => setShowArchive((v) => !v)}
              className="inline-flex items-center gap-1.5 text-left text-[12.5px] font-medium text-[#4A4E5A] hover:text-[#111113]"
            >
              {showArchive ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
              {tx("Today's Incomplete Tasks", '今日未完成记录')}
              <span className="rounded-full bg-[#F4F5F7] px-2 py-0.5 font-mono text-[11px] text-[#646873]">
                {archiveTasks.length}
              </span>
            </button>
            <button
              type="button"
              disabled={busyId === 'clear-archive'}
              onClick={() => {
                if (
                  !window.confirm(
                    tx(
                      `Clear all ${archiveTasks.length} incomplete and archived records?`,
                      `确认清空全部 ${archiveTasks.length} 条历史与未完成记录吗？`,
                    ),
                  )
                )
                  return;
                void runAction('clear-archive', async () => {
                  const ordered = [...archiveTasks].sort((a, b) => {
                    if (a.batch.id === b.batch.id) return b.index - a.index;
                    return a.batch.id.localeCompare(b.batch.id);
                  });
                  for (const item of ordered) {
                    await apiRequest('/api/deployments/dismiss', {
                      body: { id: item.batch.id, index: item.index },
                    });
                  }
                  onNotify(tx(`Cleared ${ordered.length} records`, `已清空 ${ordered.length} 条历史记录`));
                });
              }}
              className="inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11.5px] text-[#8A8F98] transition-colors hover:bg-rose-50 hover:text-rose-600 disabled:opacity-40"
              title={tx('Clear all archived records', '批量清除全部历史与未完成记录')}
            >
              <Trash2 className="h-3 w-3" />
              {tx('Clear History', '清空历史')}
            </button>
          </div>

          {showArchive && (
            <div className="divide-y divide-[#F2F3F5] border-t border-[#EFEFF2]">
              {archiveTasks.map(({ batch, row, index }) => {
                const taskKey = `${batch.id}-${index}`;
                const isErr = ['attention', 'failed', 'invalid'].includes(row.state);
                const when = batch.created ? formatRelativeTime(batch.created) : '';
                return (
                  <div
                    key={taskKey}
                    className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-[12.5px]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-medium text-[#111113]">{row.title || tx('Untitled Item', '未命名项')}</span>
                        <span className="text-[#646873]">{tProvider(row.machine || '', row.machine_name)}</span>
                        <span
                          className={`rounded-full px-2 py-0.5 text-[11px] font-medium ${
                            isErr ? 'bg-rose-50 text-rose-700' : 'bg-neutral-100 text-[#646873]'
                          }`}
                        >
                          {stateLabel(row.state)}
                        </span>
                        {when && (
                          <span className="text-[11px] text-[#9CA0AB]">{when}</span>
                        )}
                      </div>
                      {row.message && <p className="mt-0.5 truncate text-[12px] text-[#646873]">{row.message}</p>}
                    </div>

                    <div className="flex items-center gap-1.5">
                      {row.job && (
                        <button
                          type="button"
                          onClick={() => onOpenJobLog(row.job!)}
                          className="rounded-md border border-[#E2E5EA] px-2 py-1 text-[11.5px] text-[#4A4E5A] hover:bg-neutral-50"
                        >
                          {tx('Logs', '日志')}
                        </button>
                      )}
                      {row.model && row.state !== 'invalid' && (
                        <button
                          type="button"
                          disabled={busyId === `retry-${taskKey}`}
                          onClick={() =>
                            runAction(`retry-${taskKey}`, async () => {
                              await apiRequest('/api/deployments/retry', { body: { id: batch.id, index } });
                              onNotify(tx(`Resubmitted ${row.title}`, `已重新提交 ${row.title}`));
                            })
                          }
                          className="rounded-md border border-[#E2E5EA] px-2 py-1 text-[11.5px] font-medium text-[#111113] hover:bg-neutral-50"
                        >
                          {tx('Retry', '重试')}
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={busyId === `dis-${taskKey}`}
                        onClick={() =>
                          runAction(`dis-${taskKey}`, async () => {
                            await apiRequest('/api/deployments/dismiss', { body: { id: batch.id, index } });
                          })
                        }
                        className="rounded-md p-1 text-[#8A8F98] hover:bg-neutral-100 hover:text-rose-600"
                        title={tx('Remove record', '清除此条记录')}
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      )}
    </div>
  );
}
