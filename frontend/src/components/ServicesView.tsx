import { useEffect, useRef, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { Alert02Icon, ArrowDown01Icon, ArrowRight01Icon, ArrowUpRight01Icon, Cancel01Icon, Clock01Icon, ComputerTerminal01Icon, Copy01Icon, CpuIcon, Delete02Icon, Download01Icon, LinkSquare01Icon, Message01Icon, Package01Icon, RefreshIcon, SquareIcon, SquareLock01Icon, Tick02Icon } from '@hugeicons/core-free-icons';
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
      className="mt-3 max-h-48 overflow-y-auto rounded-lg border border-line bg-surface-2 p-3 font-mono text-[14px] leading-relaxed text-ink-2 whitespace-pre-wrap break-all"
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
  onSwapService?: (service: DeployedService) => void;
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
  onSwapService,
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
      {/* Gateway strip */}
      <section className="surface-card flex flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex min-w-0 flex-wrap items-center gap-2.5">
          <span className="inline-flex items-center gap-2 text-[14px] font-semibold text-ink">
            <span
              className={`h-2 w-2 rounded-full ${
                healthyCount > 0 ? 'bg-accent' : readyServices.length > 0 ? 'bg-warn' : 'bg-line-2'
              }`}
            />
            {tx('Gateway', '统一网关')}
          </span>
          <button
            type="button"
            onClick={() => doCopy('gw-url', state.gateway.base_url, tx('gateway URL', '网关地址'))}
            className="surface-inset group inline-flex max-w-full items-center gap-1.5 px-2.5 py-1 font-mono text-[14px] text-ink-2 transition-colors hover:border-ink hover:text-ink"
            title={tx('Click to copy OpenAI / Anthropic unified gateway URL', '点击复制 OpenAI / Anthropic 统一网关地址')}
          >
            <span className="truncate">{state.gateway.base_url}</span>
            {copiedId === 'gw-url' ? (
              <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 shrink-0 text-ok" />
            ) : (
              <HugeiconsIcon icon={Copy01Icon} className="h-3 w-3 shrink-0 text-ink-4 transition-colors group-hover:text-ink" />
            )}
          </button>
          <div className="flex flex-wrap items-center gap-1.5 tabular-nums">
            <span className={`chip ${healthyCount > 0 ? 'chip-ok' : 'chip-neutral'} font-mono`}>
              {healthyCount}/{readyServices.length} {tx('online', '在线')}
            </span>
            {aliasCount > 0 && (
              <span className="chip chip-neutral font-mono">
                {tx(`${aliasCount} aliases`, `${aliasCount} 别名`)}
              </span>
            )}
            {(enabledHandoverCount > 0 || activeHandoverCount > 0) && (
              <span className={`chip ${activeHandoverCount > 0 ? 'chip-warn' : 'chip-ok'}`}>
                {activeHandoverCount > 0
                  ? tx(`Handover active (${activeHandoverCount})`, `热备切换中 (${activeHandoverCount})`)
                  : tx(`Handover ready (${enabledHandoverCount})`, `热备已启 (${enabledHandoverCount})`)}
              </span>
            )}
            <button
              type="button"
              onClick={onOpenCompute}
              className="chip chip-neutral transition-colors hover:border-ink hover:text-ink"
              title={tx('Inspect compute nodes and quotas', '查看算力节点与配额')}
            >
              <HugeiconsIcon icon={CpuIcon} className="h-3 w-3" />
              <span className="font-mono">{availableNodesCount}</span>
              {tx('nodes', '节点')}
              <HugeiconsIcon icon={ArrowUpRight01Icon} className="h-3 w-3" />
            </button>
          </div>
        </div>
        <button type="button" onClick={onOpenGatewayModal} className="btn btn-outline shrink-0">
          <HugeiconsIcon icon={SquareLock01Icon} className="h-3.5 w-3.5" />
          {tx('Keys & Routing', '密钥与路由')}
        </button>
      </section>

      {/* Active Deploying Tasks */}
      {activeTasks.length > 0 && (
        <section className="space-y-2.5">
          <div className="section-title flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-warn animate-status-pulse" />
            {tx('Deploying', '正在部署')}
            <span className="chip chip-warn font-mono">{activeTasks.length}</span>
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
                <div key={taskKey} className="surface-card border-warn-line p-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-2 min-w-0">
                        <span className="text-[14px] font-semibold text-ink">{row.title}</span>
                        <span className="rounded-lg bg-surface-3 px-2 py-0.5 text-[14px] text-ink-2">
                          {tProvider(row.machine || '', row.machine_name)}
                        </span>
                        {batch.race && (
                          <span
                            className={`rounded-full px-2 py-0.5 text-[12px] font-medium ${
                              row.race_role === 'winner'
                                ? 'bg-ok-soft text-ok'
                                : 'bg-info-soft text-info'
                            }`}
                          >
                            {row.race_role === 'winner'
                              ? tx('Race Winner', '竞速胜出')
                              : tx('Racing', '多卡竞速中')}
                          </span>
                        )}
                        {row.placement_mode === 'cohost' && (
                          <span className="rounded-full bg-ok-soft px-2 py-0.5 text-[12px] font-medium text-ok">
                            {tx('Co-host', '同卡共存')}
                          </span>
                        )}
                        {row.placement_mode === 'swap' && (
                          <span className="rounded-full bg-surface-3 px-2 py-0.5 text-[12px] font-medium text-ink-2">
                            {tx('Warm Swap', '原地换模')}
                          </span>
                        )}
                        {row.context && (
                          <span className="font-mono text-[14px] text-ink-3">
                            {formatContext(row.context)}
                          </span>
                        )}
                        {modelMeta?.shard_count && modelMeta.shard_count > 1 && (
                          <span className="rounded bg-info-soft px-1.5 py-0.5 text-[14px] font-medium text-info">
                            {tx(`${modelMeta.shard_count} shards`, `${modelMeta.shard_count}分片`)}
                          </span>
                        )}
                      </div>
                      {modelMeta?.source && (
                        <div className="mt-0.5 truncate font-mono text-[14px] text-ink-4">
                          {tx('Source:', '来源：')}{modelMeta.source}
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
                          className="inline-flex items-center gap-1 rounded-lg border border-warn-line bg-warn-soft px-2.5 py-1 text-[14px] font-medium text-warn hover:bg-warn-soft"
                        >
                          {tx('Start ModelScope GPU', '启动魔搭 GPU')}
                          <HugeiconsIcon icon={LinkSquare01Icon} className="h-3 w-3" />
                        </button>
                      )}
                      {(row.machine === 'radeon' || (!row.machine && (row.message || '').includes('Radeon'))) && (
                        <button
                          type="button"
                          onClick={() => openExternalUrl('https://developer.amd.com.cn/radeon/')}
                          className={
                            (row.message || '').includes('验证') || (row.message || '').includes('弹出平台开机页')
                              ? 'inline-flex items-center gap-1 rounded-lg border border-warn-line bg-warn-soft px-2.5 py-1 text-[14px] font-medium text-warn hover:bg-warn-soft'
                              : 'inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2.5 py-1 text-[14px] font-medium text-ink-2 hover:bg-surface-2'
                          }
                        >
                          {(row.message || '').includes('验证') || (row.message || '').includes('弹出平台开机页')
                            ? tx('Launch Radeon GPU', '启动 Radeon GPU')
                            : tx('Radeon Console', 'Radeon 控制台')}
                          <HugeiconsIcon icon={LinkSquare01Icon} className="h-3 w-3" />
                        </button>
                      )}
                      {job && (
                        <button
                          type="button"
                          onClick={() => setExpandedLogJob(logsOpen ? '' : job.id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-line px-2.5 py-1 text-[14px] text-ink-2 hover:bg-surface-2"
                        >
                          <HugeiconsIcon icon={ComputerTerminal01Icon} className="h-3.5 w-3.5" />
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
                        className="inline-flex items-center gap-1 rounded-lg border border-line px-2.5 py-1 text-[14px] text-ink-3 hover:border-err-line hover:text-err disabled:opacity-40"
                      >
                        <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
                        {row.state === 'withdrawing' ? tx('Cancelling…', '取消中…') : tx('Cancel', '取消')}
                      </button>
                    </div>
                  </div>

                  <p className="mt-2 text-[14px] text-ink-2">{row.message || tx('Preparing…', '准备中…')}</p>

                  <div className="mt-3 space-y-1.5">
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-line">
                      <div
                        className={`h-full rounded-full transition-[width] duration-300 ${
                          pct === null ? 'w-1/4 bg-warn animate-pulse' : 'bg-ink'
                        }`}
                        style={pct !== null ? { width: `${Math.max(2, pct)}%` } : undefined}
                      />
                    </div>
                    {down ? (
                      <div className="flex items-center justify-between font-mono text-[14px] text-ink-3">
                        <span>{down.label}{pct !== null ? ` (${pct}%)` : ''}</span>
                        <span>
                          {formatBytes(down.completed_bytes)}
                          {down.total_bytes ? ` / ${formatBytes(down.total_bytes)}` : ''}
                          {down.bytes_per_second ? ` · ${formatBytes(down.bytes_per_second)}/s` : ''}
                        </span>
                      </div>
                    ) : (
                      <div className="font-mono text-[14px] text-ink-4">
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
          <div className="section-title flex items-center gap-2 text-err">
            <HugeiconsIcon icon={Alert02Icon} className="h-3.5 w-3.5" />
            {tx('Needs attention', '需处理的部署')}
            <span className="chip chip-err font-mono">{recentFailedTasks.length}</span>
          </div>
          <div className="space-y-2">
            {recentFailedTasks.map(({ batch, row, index }) => {
              const taskKey = `${batch.id}-${index}`;
              return (
                <div key={taskKey} className="surface-card border-err-line bg-err-soft/55 p-3.5 text-[14px]">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-ink">{row.title || tx('Untitled Item', '未命名项')}</span>
                        <span className="rounded bg-surface px-1.5 py-0.5 text-[14px] text-ink-2 ring-1 ring-err-line/70">
                          {tProvider(row.machine || '', row.machine_name)}
                        </span>
                        <span className="rounded-full bg-err-soft px-2 py-0.5 text-[14px] font-medium text-err">
                          {stateLabel(row.state)}
                        </span>
                      </div>
                      {row.message && (
                        <p className="text-[14px] leading-relaxed text-err break-words">{row.message}</p>
                      )}
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      {row.job && (
                        <button
                          type="button"
                          onClick={() => onOpenJobLog(row.job!)}
                          className="rounded-lg border border-err-line bg-surface px-2.5 py-1 text-[14px] font-medium text-ink-2 hover:bg-err-soft"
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
                          className="rounded-lg solid px-2.5 py-1 text-[14px] font-medium disabled:opacity-40"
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
                        className="rounded-lg p-1 text-err/70 hover:bg-err-soft hover:text-err"
                        title={tx('Dismiss alert', '清除此条提示')}
                      >
                        <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Deployed ready services */}
      <section className="space-y-3">
        {readyServices.length > 0 && (
          <div className="flex items-center justify-between">
            <h2 className="section-title">{tx('Deployed services', '已部署服务')}</h2>
            <span className="chip chip-neutral font-mono">{readyServices.length}</span>
          </div>
        )}

        {readyServices.length === 0 ? (
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
            <div className="space-y-4 xl:col-span-2">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                {[
                  {
                    label: tx('Compute nodes', '可用算力节点'),
                    value: availableNodesCount,
                    icon: CpuIcon,
                    onClick: onOpenCompute,
                    title: tx('Open Compute Nodes', '前往算力节点'),
                  },
                  {
                    label: tx('Cloud logins', '云平台登录'),
                    value: readyCloudCount,
                    icon: SquareLock01Icon,
                    onClick: onOpenCompute,
                    title: tx('Manage cloud accounts', '管理云平台账号'),
                  },
                  {
                    label: tx('Deployed services', '已部署服务'),
                    value: readyServices.length,
                    icon: Package01Icon,
                    onClick: () => onOpenDeploy(undefined, availableNodesCount === 0 ? 'local' : 'library'),
                    title: tx('Deploy a model', '去部署模型'),
                  },
                  {
                    label: tx('Gateway aliases', '网关路由别名'),
                    value: aliasCount,
                    icon: LinkSquare01Icon,
                    onClick: onOpenGatewayModal,
                    title: tx('Open Keys & Routing', '打开密钥与路由'),
                  },
                ].map((stat) => (
                  <button
                    key={stat.label}
                    type="button"
                    onClick={stat.onClick}
                    title={stat.title}
                    className="stat-card group cursor-pointer text-left transition-colors hover:bg-surface-3"
                  >
                    <HugeiconsIcon icon={stat.icon} className="stat-card-mark" />
                    <span className="metric-label flex items-center justify-between gap-1">
                      <span>{stat.label}</span>
                      <HugeiconsIcon icon={ArrowRight01Icon} className="h-3.5 w-3.5 shrink-0 opacity-0 transition-opacity group-hover:opacity-70" />
                    </span>
                    <span className="metric-value">{stat.value}</span>
                  </button>
                ))}
              </div>

            <div className="onboard p-4 sm:p-5">
              <div className="flex items-center justify-between">
                <span className="caption">{tx('Get started', '快速开始')}</span>
                <span className="flex items-center gap-2">
                  <span className="chip chip-neutral font-mono">
                    {`${[availableNodesCount > 0, readyServices.length > 0, healthyCount > 0].filter(Boolean).length}/3`}
                  </span>
                  <span className="caption text-ink-3 opacity-100">{tx('Completed', '已完成')}</span>
                </span>
              </div>
              <div className="mt-3 flex flex-col gap-3">
                {[
                  {
                    done: availableNodesCount > 0,
                    icon: CpuIcon,
                    title: tx('Connect a compute node', '接入算力节点'),
                    hint: tx(
                      'Local engine, an SSH host, or any one free cloud GPU',
                      '本机引擎、SSH 主机，或任意一个免费云卡',
                    ),
                    onClick: onOpenCompute,
                  },
                  {
                    done: readyServices.length > 0,
                    icon: Package01Icon,
                    title: tx('Pick a model and deploy it', '选择模型并部署'),
                    hint: tx(
                      'Curated preset, Hugging Face / ModelScope link, or a local GGUF file',
                      '精选预设、Hugging Face / 魔搭链接，或本机 GGUF 文件',
                    ),
                    onClick: () => onOpenDeploy(undefined, availableNodesCount === 0 ? 'local' : 'library'),
                  },
                  {
                    done: healthyCount > 0,
                    icon: ComputerTerminal01Icon,
                    title: tx('Send your first API request', '发出第一个 API 请求'),
                    hint: tx(
                      'Open the gateway key and a ready-to-paste client snippet',
                      '查看网关密钥，并复制可直接粘贴的客户端代码',
                    ),
                    onClick: onOpenGatewayModal,
                  },
                ].map((step, index) => {
                  const StepIcon = step.icon;
                  return (
                    <button
                      key={step.title}
                      type="button"
                      onClick={step.onClick}
                      data-done={step.done}
                      className="group flex w-full items-center gap-3 px-0 py-0.5 text-left"
                    >
                      <span
                        className={`flex size-7 shrink-0 items-center justify-center rounded-full ${
                          step.done ? 'bg-ok-soft text-ok' : 'solid'
                        }`}
                      >
                        {step.done ? <HugeiconsIcon icon={Tick02Icon} className="h-4 w-4" /> : <HugeiconsIcon icon={StepIcon} className="h-4 w-4" />}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="flex items-center gap-2 text-[14px] text-ink">
                          <span className="font-medium">{`${index + 1}. ${step.title}`}</span>
                          <HugeiconsIcon icon={ArrowRight01Icon} className="h-4 w-4 shrink-0 opacity-60" />
                        </span>
                        <span className="block text-[14px] text-ink-3">{step.hint}</span>
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>
            </div>

            <div className="space-y-4">
              <div className="surface-card flex h-full flex-col justify-between gap-4 p-5">
                <div className="space-y-2.5">
                  <span className="caption">{tx('Deployed services', '已部署服务')}</span>
                  <p className="text-[14px] leading-relaxed text-ink-2">
                    {availableNodesCount === 0
                      ? tx(
                          'Connect a local/SSH GPU (no account needed) or sign in to any free cloud GPU tier to deploy with one click.',
                          '接入本机 / SSH 显卡（免账号），或登录任意免费云端算力，即可一键部署。',
                        )
                      : tx(`${availableNodesCount} compute nodes are ready for a deployment.`, `已检测到 ${availableNodesCount} 个算力节点，可立即部署。`)}
                  </p>
                  <p className="text-[14px] text-ink-3">
                    {tx(
                      'All deployed text, vision, and image models route automatically through your local /v1 gateway.',
                      '部署后的对话、视觉与生图模型都会自动汇入本机 /v1 统一网关。',
                    )}
                  </p>
                </div>
                <div className="flex flex-wrap gap-2 pt-1">
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => onOpenDeploy(undefined, availableNodesCount === 0 ? 'local' : 'library')}
                  >
                    <HugeiconsIcon icon={Package01Icon} className="h-4 w-4" />
                    {tx('Deploy Model', '部署模型')}
                  </button>
                  <button type="button" className="btn btn-outline" onClick={onOpenCompute}>
                    <HugeiconsIcon icon={CpuIcon} className="h-4 w-4" />
                    {tx('Connect Compute', '接入算力')}
                  </button>
                </div>
              </div>
            </div>
          </div>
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
                <article key={svc.id} className="surface-card surface-card-hover flex flex-col justify-between p-4">
                  <div>
                    {/* Layer 1: Title + Status Eyebrow */}
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span
                            className={`h-2 w-2 shrink-0 rounded-full ${
                              isDisconnected ? 'bg-warn' : 'bg-accent'
                            }`}
                          />
                          <h3 className="truncate text-[14px] font-semibold tracking-tight text-ink">
                            {svc.title}
                          </h3>
                          {isDisconnected && (
                            <span className="chip chip-err shrink-0">
                              {isMsImage && msGpuStopped ? tx('GPU stopped', 'GPU 已关机') : endpointStatusLabel}
                            </span>
                          )}
                        </div>
                        <div className="mt-1.5 flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[14px] text-ink-3 tabular-nums">
                          <span className="font-medium text-ink-2">{platformLabel}</span>
                          {svc.context && <span className="font-mono">{formatContext(svc.context)}</span>}
                          {svc.kind !== 'language' && (
                            <span>
                              {svc.kind === 'webapp' ? (svc.space_id ? 'HF Space' : 'WebApp') : 'ComfyUI'}
                            </span>
                          )}
                          {svc.kind === 'language' && svcMetrics && svcMetrics.requests > 0 && (
                            <span
                              className="font-mono text-ok"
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
                              className={`inline-flex items-center gap-1 font-mono text-[14px] ${
                                svcLifecycle?.state === 'expiring_soon' || svcLifecycle?.draining
                                  ? 'font-medium text-warn'
                                  : 'text-ink-3'
                              }`}
                              title={tx('Estimated remaining cloud session window', '预估云端单次会话剩余窗口')}
                            >
                              <HugeiconsIcon icon={Clock01Icon} className="h-3 w-3" />
                              {svcLifecycle?.draining ? tx('Draining', '排空退场中') : remainingLabel}
                            </span>
                          )}
                          {isColabKeepalive && !isDisconnected && (
                            <span className="rounded bg-ok-soft px-1.5 py-0.5 text-[14px] font-medium text-ok">
                              {tx('Keepalive', '保活')}
                            </span>
                          )}
                          {(hasActiveHandover || hasHandoverPolicy) && (
                            <span
                              className={`rounded px-1.5 py-0.5 text-[14px] font-medium ${
                                hasActiveHandover
                                  ? 'bg-warn-soft text-warn'
                                  : 'bg-surface-3 text-ink-2'
                              }`}
                            >
                              {hasActiveHandover ? tx('Handover Active', '热备接力中') : tx('Standby', '热备')}
                            </span>
                          )}
                        </div>
                      </div>
                      <span className="shrink-0 text-[14px] text-ink-4">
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
                        className="surface-inset group flex w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left transition-colors hover:border-ink"
                        title={
                          svc.kind === 'language'
                            ? tx('Click to copy Model ID', '点击整条复制 Model ID')
                            : tx('Click to copy endpoint URL', '点击复制访问地址')
                        }
                      >
                        <code className="truncate text-[14px] text-ink-2 group-hover:text-ink">
                          {copyTarget}
                        </code>
                        <span className="inline-flex shrink-0 items-center gap-1 text-[14px] text-ink-4 group-hover:text-ink">
                          {copiedId === svc.id ? (
                            <>
                              <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 text-ok" />
                              <span className="text-ok">{tx('Copied', '已复制')}</span>
                            </>
                          ) : (
                            <HugeiconsIcon icon={Copy01Icon} className="h-3.5 w-3.5" />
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
                              className="chip chip-neutral border border-line font-mono transition-colors hover:border-ink hover:text-ink"
                              title={tx(`Click to copy routing alias ${alias}`, `点击复制路由别名 ${alias}`)}
                            >
                              <span className="text-ink-4">@</span>
                              {alias}
                              {copiedId === `alias-${svc.id}-${alias}` && (
                                <HugeiconsIcon icon={Tick02Icon} className="h-3 w-3 text-ok" />
                              )}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3">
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
                            className="btn btn-primary disabled:opacity-40"
                          >
                            <HugeiconsIcon icon={RefreshIcon} className="h-3.5 w-3.5" />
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
                            className="btn border border-warn-line bg-warn-soft text-warn disabled:opacity-40"
                            title={tx('Remove stale local record from gateway without touching remote instance', '仅清理本地失联记录并从网关摘除，不操作远端')}
                          >
                            <HugeiconsIcon icon={Delete02Icon} className="h-3.5 w-3.5" />
                            {tx('Dismiss', '清理失联')}
                          </button>
                        </>
                      ) : svc.kind === 'language' ? (
                        <>
                          <button
                            type="button"
                            onClick={() => onOpenServiceModal(svc)}
                            className="btn btn-primary"
                          >
                            <HugeiconsIcon icon={SquareLock01Icon} className="h-3.5 w-3.5" />
                            {tx('Connect', '连接')}
                          </button>
                          <button type="button" onClick={() => onOpenChat(svc)} className="btn btn-outline">
                            <HugeiconsIcon icon={Message01Icon} className="h-3.5 w-3.5" />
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
                                  ? 'inline-flex items-center gap-1 rounded-lg solid px-2.5 py-1.5 text-[14px] font-medium transition-colors'
                                  : 'inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-[14px] font-medium text-ink-2 transition-colors hover:bg-surface-2'
                              }
                            >
                              {entryIdx === 0 && entryLinks.length > 1 ? tx(`Open ${entry.label}`, `打开 ${entry.label}`) : entry.label}
                              <HugeiconsIcon icon={LinkSquare01Icon} className="h-3 w-3" />
                            </button>
                          ))}
                          <button
                            type="button"
                            onClick={() => onOpenServiceModal(svc)}
                            className="btn btn-outline"
                          >
                            <HugeiconsIcon icon={SquareLock01Icon} className="h-3.5 w-3.5" />
                            {tx('API Setup', 'API 连接')}
                          </button>
                        </>
                      ) : (
                        <>
                          <button
                            type="button"
                            onClick={() => openExternalUrl(svc.ui_url || 'http://127.0.0.1:18189')}
                            className="btn btn-primary"
                          >
                            {tx('Open ComfyUI', '打开 ComfyUI')}
                            <HugeiconsIcon icon={LinkSquare01Icon} className="h-3 w-3" />
                          </button>
                          <button type="button" onClick={() => onOpenServiceModal(svc)} className="btn btn-outline">
                            <HugeiconsIcon icon={SquareLock01Icon} className="h-3.5 w-3.5" />
                            {tx('API Setup', 'API 连接')}
                          </button>
                          <a
                            href="/api/workflow/qwen-image"
                            download="AetherHub-Qwen-Image.json"
                            className="btn btn-outline"
                          >
                            <HugeiconsIcon icon={Download01Icon} className="h-3.5 w-3.5" />
                            {tx('Workflow', '工作流')}
                          </a>
                        </>
                      )}
                    </div>

                    <div className="flex items-center gap-1.5">
                      {!isDisconnected && svc.kind === 'language' && onSwapService && (
                        <button
                          type="button"
                          onClick={() => onSwapService(svc)}
                          className="btn btn-outline"
                          title={tx('Unload this model while keeping the warm GPU alive, then load another model', '卸载当前模型但保留热卡不关机，几秒原地切换新模型')}
                        >
                          {tx('Swap', '换模')}
                        </button>
                      )}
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
                          className="rounded-lg p-1.5 text-ink-3 transition-colors hover:bg-surface-3 hover:text-ink disabled:opacity-40"
                          title={tx('Reconnect and re-verify', '重新连接并验证')}
                        >
                          <HugeiconsIcon icon={RefreshIcon} className="h-3.5 w-3.5" />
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
                        className="btn btn-outline hover:border-err-line hover:bg-err-soft hover:text-err disabled:opacity-40"
                      >
                        <HugeiconsIcon icon={SquareIcon} className="h-3 w-3 fill-current" />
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
        <section className="surface-card overflow-hidden">
          <div className="flex items-center justify-between px-4 py-3">
            <button
              type="button"
              onClick={() => setShowArchive((v) => !v)}
              className="inline-flex items-center gap-1.5 text-left text-[14px] font-medium text-ink-2 hover:text-ink"
            >
              {showArchive ? <HugeiconsIcon icon={ArrowDown01Icon} className="h-4 w-4" /> : <HugeiconsIcon icon={ArrowRight01Icon} className="h-4 w-4" />}
              {tx("Today's Incomplete Tasks",'今日未完成记录')} <span className="rounded-full bg-surface-3 px-2 py-0.5 font-mono text-[14px] text-ink-3"> {archiveTasks.length} </span> </button> <button type="button" disabled={busyId ==='clear-archive'}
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
              className="inline-flex items-center gap-1 rounded-lg px-2 py-1 text-[14px] text-ink-4 transition-colors hover:bg-err-soft hover:text-err disabled:opacity-40"
              title={tx('Clear all archived records', '批量清除全部历史与未完成记录')}
            >
              <HugeiconsIcon icon={Delete02Icon} className="h-3 w-3" />
              {tx('Clear History', '清空历史')}
            </button>
          </div>

          {showArchive && (
            <div className="divide-y divide-line border-t border-line">
              {archiveTasks.map(({ batch, row, index }) => {
                const taskKey = `${batch.id}-${index}`;
                const isErr = ['attention', 'failed', 'invalid'].includes(row.state);
                const when = batch.created ? formatRelativeTime(batch.created) : '';
                return (
                  <div
                    key={taskKey}
                    className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 text-[14px]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-medium text-ink">{row.title || tx('Untitled Item', '未命名项')}</span>
                        <span className="text-ink-3">{tProvider(row.machine || '', row.machine_name)}</span>
                        <span className={`chip ${isErr ? 'chip-err' : 'chip-neutral'}`}>
                          {stateLabel(row.state)}
                        </span>
                        {when && (
                          <span className="text-[14px] text-ink-4">{when}</span>
                        )}
                      </div>
                      {row.message && <p className="mt-0.5 truncate text-[14px] text-ink-3">{row.message}</p>}
                    </div>

                    <div className="flex items-center gap-1.5">
                      {row.job && (
                        <button
                          type="button"
                          onClick={() => onOpenJobLog(row.job!)}
                          className="rounded-lg border border-line px-2 py-1 text-[14px] text-ink-2 hover:bg-surface-2"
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
                          className="rounded-lg border border-line px-2 py-1 text-[14px] font-medium text-ink hover:bg-surface-2"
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
                        className="rounded-lg p-1 text-ink-4 hover:bg-surface-3 hover:text-err"
                        title={tx('Remove record', '清除此条记录')}
                      >
                        <HugeiconsIcon icon={Delete02Icon} className="h-3.5 w-3.5" />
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
