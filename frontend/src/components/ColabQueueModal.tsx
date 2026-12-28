import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import {
  ArrowLeft01Icon,
  ArrowRight01Icon,
  Cancel01Icon,
  Copy01Icon,
  Delete02Icon,
  LinkSquare01Icon,
  PauseIcon,
  PlayIcon,
  RefreshIcon,
  SquareLock01Icon,
  Tick02Icon,
} from '@hugeicons/core-free-icons';
import type {
  ColabAccountStatus,
  ColabQueueStatus,
  ColabRuntimeLiveItem,
  ColabSettings,
} from '../types';
import { apiRequest, copyToClipboard, openExternalUrl } from '../lib/api';
import { useI18n } from '../lib/i18n';

interface ColabQueueModalProps {
  open: boolean;
  onClose: () => void;
  accounts: ColabAccountStatus[];
  colabSettings?: ColabSettings;
  initialQueue?: ColabQueueStatus;
  onRefreshAll: () => Promise<void>;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

const GPU_CATALOG: Array<{ id: string; vram: string; paid: boolean; rate: string }> = [
  { id: 'G4', vram: '96G', paid: true, rate: '~14 CU/h' },
  { id: 'H100', vram: '80G', paid: true, rate: '~13 CU/h' },
  { id: 'A100', vram: '40/80G', paid: true, rate: '~13 CU/h' },
  { id: 'L4', vram: '24G', paid: true, rate: '~5 CU/h' },
  { id: 'T4', vram: '15G', paid: false, rate: 'Free / ~2 CU/h' },
  { id: 'V5E1', vram: 'TPU', paid: true, rate: '~2 CU/h' },
  { id: 'V6E1', vram: 'TPU', paid: true, rate: '~2 CU/h' },
];

const INTERVAL_PRESETS = [30, 45, 60, 120];
const DURATION_PRESETS = [30, 60, 120, 240];

function formatCountdown(sec: number | null | undefined): string {
  if (sec == null || !Number.isFinite(sec) || sec <= 0) return '0s';
  const s = Math.floor(sec);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const r = s % 60;
  return r > 0 ? `${m}m ${r}s` : `${m}m`;
}

export function ColabQueueModal({
  open,
  onClose,
  accounts,
  colabSettings,
  initialQueue,
  onRefreshAll,
  onNotify,
}: ColabQueueModalProps) {
  const { tx } = useI18n();
  const [queue, setQueue] = useState<ColabQueueStatus | null>(initialQueue || null);
  const [runtimes, setRuntimes] = useState<ColabRuntimeLiveItem[]>([]);
  const [loadingRuntimes, setLoadingRuntimes] = useState(false);
  const [busyAction, setBusyAction] = useState('');
  const [copiedEp, setCopiedEp] = useState('');

  const defaultOrder = useMemo(() => {
    const raw = (colabSettings?.gpu_order || ['G4', 'A100', 'H100', 'L4']).filter((g) =>
      GPU_CATALOG.some((c) => c.id === g),
    );
    return raw.length ? raw : ['G4', 'A100', 'H100', 'L4'];
  }, [colabSettings?.gpu_order]);

  const [gpuOrder, setGpuOrder] = useState<string[]>(defaultOrder);
  const [selectedAccount, setSelectedAccount] = useState<string>('');
  const [shape, setShape] = useState<'HIGH_RAM' | 'STANDARD'>('HIGH_RAM');
  const [intervalSec, setIntervalSec] = useState<number>(45);
  const [maxMinutes, setMaxMinutes] = useState<number>(60);
  const [slidingIdleMin, setSlidingIdleMin] = useState<number>(30);
  const [hardTtlMin, setHardTtlMin] = useState<number>(120);
  const [preferWarm, setPreferWarm] = useState<boolean>(true);
  const [allowPaid, setAllowPaid] = useState<boolean>(false);

  const prevStateRef = useRef<string>('');
  const initializedForOpenRef = useRef<boolean>(false);
  const onRefreshAllRef = useRef(onRefreshAll);
  const onNotifyRef = useRef(onNotify);
  const txRef = useRef(tx);
  const initialQueueRef = useRef(initialQueue);
  const defaultOrderRef = useRef(defaultOrder);

  onRefreshAllRef.current = onRefreshAll;
  onNotifyRef.current = onNotify;
  txRef.current = tx;
  initialQueueRef.current = initialQueue;
  defaultOrderRef.current = defaultOrder;

  const needsPaid = useMemo(
    () => gpuOrder.some((g) => GPU_CATALOG.find((c) => c.id === g)?.paid !== false),
    [gpuOrder],
  );

  const fetchQueue = useCallback(async () => {
    try {
      const res = await apiRequest<{ ok?: boolean; queue?: ColabQueueStatus }>('/api/colab/queue');
      if (res?.queue) {
        setQueue(res.queue);
        if (prevStateRef.current !== 'acquired' && res.queue.state === 'acquired' && res.queue.acquired_runtime) {
          const rt = res.queue.acquired_runtime;
          onNotifyRef.current(
            txRef.current(
              `Colab GPU acquired: ${rt.accelerator} (${rt.account_label || rt.account})`,
              `抢卡成功：已获得 ${rt.accelerator}（${rt.account_label || rt.account}），并已挂载空闲自动释卡`,
            ),
          );
          void onRefreshAllRef.current();
        }
        prevStateRef.current = res.queue.state;
      }
    } catch {
      // keep previous snapshot
    }
  }, []);

  const fetchRuntimes = useCallback(async (force = false) => {
    setLoadingRuntimes(true);
    try {
      const res = await apiRequest<{ ok?: boolean; runtimes?: ColabRuntimeLiveItem[] }>(
        `/api/colab/runtimes${force ? '?refresh=1' : ''}`,
      );
      if (Array.isArray(res?.runtimes)) {
        setRuntimes(res.runtimes);
      }
    } catch {
      // ignore transient error
    } finally {
      setLoadingRuntimes(false);
    }
  }, []);

  useEffect(() => {
    if (!open) {
      initializedForOpenRef.current = false;
      return;
    }
    if (!initializedForOpenRef.current) {
      initializedForOpenRef.current = true;
      const snap = initialQueueRef.current;
      const fallbackOrder = defaultOrderRef.current;
      if (snap) {
        setQueue(snap);
        prevStateRef.current = snap.state;
        if (snap.running) {
          setGpuOrder(snap.gpu_order.length ? snap.gpu_order : fallbackOrder);
          setSelectedAccount(snap.account || '');
          setShape(snap.shape === 'STANDARD' ? 'STANDARD' : 'HIGH_RAM');
          setIntervalSec(snap.interval_sec || 45);
          setMaxMinutes(snap.max_minutes || 60);
          setAllowPaid(Boolean(snap.allow_paid));
        } else {
          setGpuOrder(fallbackOrder);
        }
      } else {
        setGpuOrder(fallbackOrder);
      }
      void fetchQueue();
      void fetchRuntimes(false);
    }
  }, [open, fetchQueue, fetchRuntimes]);

  useEffect(() => {
    if (!open) return;
    const pollMs = queue?.running ? 2000 : 12000;
    const timer = window.setInterval(() => {
      void fetchQueue();
    }, pollMs);
    return () => window.clearInterval(timer);
  }, [open, queue?.running, fetchQueue]);

  if (!open) return null;

  const isRunning = Boolean(queue?.running);
  const disabledSet = new Set(colabSettings?.disabled_accounts || []);
  const enabledAccounts = accounts.filter((a) => a.enabled !== false && !disabledSet.has(a.id));

  const toggleGpu = (gpuId: string) => {
    if (isRunning) return;
    setGpuOrder((prev) => {
      if (prev.includes(gpuId)) {
        return prev.length > 1 ? prev.filter((x) => x !== gpuId) : prev;
      }
      return [...prev, gpuId];
    });
  };

  const moveGpu = (idx: number, delta: -1 | 1) => {
    if (isRunning) return;
    const target = idx + delta;
    if (target < 0 || target >= gpuOrder.length) return;
    setGpuOrder((prev) => {
      const next = [...prev];
      const [item] = next.splice(idx, 1);
      next.splice(target, 0, item);
      return next;
    });
  };

  const handleStart = async () => {
    if (busyAction) return;
    if (needsPaid && !allowPaid) {
      onNotify(
        tx(
          'Please confirm paid GPU billing before starting a paid Colab queue.',
          '目标队列包含付费卡型，请先勾选「允许申请付费 GPU（按 CU 计费）」。',
        ),
        'error',
      );
      return;
    }
    setBusyAction('start');
    try {
      const res = await apiRequest<{ ok?: boolean; queue?: ColabQueueStatus }>('/api/colab/queue/start', {
        body: {
          gpu_order: gpuOrder,
          account: selectedAccount,
          shape,
          interval_sec: Math.max(30, intervalSec),
          max_minutes: maxMinutes,
          allow_paid: allowPaid,
          prefer_warm: preferWarm,
          sliding_idle_minutes: slidingIdleMin,
          hard_ttl_minutes: hardTtlMin,
        },
      });
      if (res?.queue) {
        setQueue(res.queue);
        prevStateRef.current = res.queue.state;
      }
      onNotify(tx('Colab safe GPU queue started', '已启动 Colab 安全排队抢卡'));
      await onRefreshAll();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to start queue', '启动队列失败'), 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleStop = async () => {
    if (busyAction) return;
    setBusyAction('stop');
    try {
      const res = await apiRequest<{ ok?: boolean; queue?: ColabQueueStatus }>('/api/colab/queue/stop', {
        body: {},
      });
      if (res?.queue) setQueue(res.queue);
      onNotify(tx('Colab GPU queue stopped', '已停止 Colab 抢卡队列'));
      await onRefreshAll();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to stop queue', '停止队列失败'), 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleAdoptRuntime = async (rt: ColabRuntimeLiveItem) => {
    const key = `adopt:${rt.endpoint}`;
    setBusyAction(key);
    try {
      await apiRequest('/api/colab/runtimes/adopt', {
        body: {
          account: rt.account,
          endpoint: rt.endpoint,
          sliding_idle_minutes: slidingIdleMin,
          hard_ttl_minutes: hardTtlMin,
          auto_unassign: true,
        },
      });
      onNotify(
        tx(
          `Adopted ${rt.accelerator} with auto-release lease`,
          `已纳管 ${rt.accelerator}，并开启空闲自动释卡保护`,
        ),
      );
      await fetchRuntimes(true);
      await onRefreshAll();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Adopt failed', '纳管失败'), 'error');
    } finally {
      setBusyAction('');
    }
  };

  const handleUnassignRuntime = async (rt: ColabRuntimeLiveItem) => {
    if (
      !window.confirm(
        tx(
          `Release Colab ${rt.accelerator} (${rt.endpoint}) now to stop CU billing?`,
          `确认立即释放 Colab ${rt.accelerator}（${rt.endpoint}）以停止扣费？`,
        ),
      )
    ) {
      return;
    }
    const key = `unassign:${rt.endpoint}`;
    setBusyAction(key);
    try {
      const res = await apiRequest<{
        ok?: boolean;
        released?: boolean;
        gone?: boolean;
        reason?: string;
        error?: string;
      }>('/api/colab/runtimes/unassign', {
        body: { account: rt.account, endpoint: rt.endpoint, reason: 'manual_panel' },
      });
      if (res?.released) {
        onNotify(tx(`Released ${rt.accelerator}`, `已释放 ${rt.accelerator}`));
      } else if (res?.gone) {
        onNotify(
          tx(
            `${rt.accelerator} was already gone remotely; cleaned local lease`,
            `${rt.accelerator} 远端已不存在，已清理本地租约`,
          ),
        );
      } else {
        const detail = res?.error || res?.reason || tx('remote release did not confirm', '远端未确认释放');
        onNotify(
          tx(
            `Failed to release ${rt.accelerator}: ${detail} — GPU may still be billing!`,
            `释放 ${rt.accelerator} 失败（${detail}）— 请立即检查是否仍在扣费！`,
          ),
          'error',
        );
      }
      await fetchRuntimes(true);
      await onRefreshAll();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Release failed', '释放失败'), 'error');
    } finally {
      setBusyAction('');
    }
  };

  const stateBadge = (() => {
    const st = queue?.state || 'idle';
    if (st === 'checking') return { label: tx('Probing…', '探测中…'), cls: 'bg-info-soft text-info' };
    if (st === 'queued') return { label: tx('Queued', '排队等待中'), cls: 'bg-warn-soft text-warn' };
    if (st === 'acquired') return { label: tx('Acquired', '已抢到卡'), cls: 'bg-ok-soft text-ok' };
    if (st === 'error') return { label: tx('Error', '异常停止'), cls: 'bg-err-soft text-err' };
    if (st === 'timeout') return { label: tx('Timed Out', '超时结束'), cls: 'bg-surface-3 text-ink-3' };
    if (st === 'stopped') return { label: tx('Stopped', '已停止'), cls: 'bg-surface-3 text-ink-3' };
    return { label: tx('Idle', '未启动'), cls: 'bg-surface-3 text-ink-3' };
  })();

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={tx('Colab GPU Queue & Runtimes', 'Colab 抢卡队列与实例控制台')}
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
    >
      <div className="scrim absolute inset-0" onClick={onClose} />
      <div className="surface-card relative z-10 flex max-h-[88vh] w-full max-w-[680px] flex-col overflow-hidden">
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-line px-5 py-4">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-[16px] font-semibold text-ink">
                {tx('Colab GPU Queue & Runtimes', 'Colab 抢卡队列与实例控制台')}
              </h2>
              <span className={`rounded-full px-2 py-0.5 text-[11.5px] font-medium ${stateBadge.cls}`}>
                {stateBadge.label}
              </span>
              {queue && queue.attempt > 0 && (
                <span className="font-mono text-[11.5px] text-ink-4">
                  #{queue.attempt}
                </span>
              )}
            </div>
            <p className="mt-0.5 text-[12.5px] text-ink-3">
              {tx(
                'Safe rate-limited priority queue (≥30s interval), warm-reuse first, churn-guard protected, and auto-release on idle.',
                '安全低频优先级抢卡（强制 ≥30 秒间隔）、优先热复用在线卡、遵守防抖冷却，抢到后自动托管空闲释卡。',
              )}
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="btn btn-quiet size-8 shrink-0 !p-0 text-ink-3 hover:text-ink"
            aria-label={tx('Close', '关闭')}
          >
            <HugeiconsIcon icon={Cancel01Icon} size={18} />
          </button>
        </div>

        {/* Scrollable body */}
        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
          {/* Live status / acquired banner */}
          {queue && (queue.last_message || queue.acquired_runtime) && (
            <div
              className={`rounded-lg border px-3.5 py-2.5 text-[12.5px] ${
                queue.state === 'acquired'
                  ? 'border-ok/30 bg-ok-soft text-ink'
                  : queue.state === 'error'
                    ? 'border-err-line bg-err-soft text-err'
                    : 'border-line bg-surface-2/70 text-ink-2'
              }`}
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium">{queue.last_message}</span>
                {isRunning && queue.next_attempt_in_sec != null && (
                  <span className="shrink-0 rounded bg-surface px-2 py-0.5 font-mono text-[11.5px] text-ink-2 tabular-nums">
                    {tx(
                      `Next probe in ${formatCountdown(queue.next_attempt_in_sec)}`,
                      `下次探测 ${formatCountdown(queue.next_attempt_in_sec)}`,
                    )}
                  </span>
                )}
              </div>
              {queue.acquired_runtime && (
                <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded-md border border-line/60 bg-surface px-3 py-2 font-mono text-[12px]">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="rounded bg-ok-soft px-1.5 py-0.5 font-semibold text-ok">
                      {queue.acquired_runtime.accelerator}
                      {queue.acquired_runtime.vram_gb ? ` ${queue.acquired_runtime.vram_gb}G` : ''}
                    </span>
                    <span className="text-ink-2">
                      {queue.acquired_runtime.account_label || queue.acquired_runtime.account}
                    </span>
                    <span className="text-ink-4">{queue.acquired_runtime.endpoint}</span>
                  </div>
                  <button
                    type="button"
                    onClick={async () => {
                      const ep = queue.acquired_runtime?.endpoint || '';
                      if (await copyToClipboard(ep)) {
                        setCopiedEp(ep);
                        onNotify(tx('Copied endpoint ID', '已复制 Endpoint ID'));
                        window.setTimeout(() => setCopiedEp(''), 1500);
                      }
                    }}
                    className="inline-flex items-center gap-1 rounded border border-line px-2 py-0.5 font-sans text-[11.5px] text-ink-2 hover:border-ink hover:text-ink"
                  >
                    <HugeiconsIcon
                      icon={copiedEp === queue.acquired_runtime.endpoint ? Tick02Icon : Copy01Icon}
                      className="h-3 w-3"
                    />
                    {tx('Copy ID', '复制 ID')}
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Section 1: GPU Priority Queue Config */}
          <section className="space-y-3 rounded-lg border border-line bg-surface-2/40 p-3.5">
            <div className="flex items-center justify-between">
              <h3 className="text-[13px] font-semibold text-ink">
                {tx('1. Priority GPU Order (Fallback Top → Down)', '1. 目标卡型优先级（按顺序自动回退）')}
              </h3>
              <span className="text-[11.5px] text-ink-4">
                {tx('Click to toggle · arrows to reorder', '点击增删 · 箭头调序')}
              </span>
            </div>

            {/* Active ordered pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              {gpuOrder.map((gpuId, idx) => {
                const spec = GPU_CATALOG.find((c) => c.id === gpuId);
                return (
                  <span
                    key={gpuId}
                    className="inline-flex items-center gap-1 rounded-md border border-line-2 bg-surface px-2 py-1 font-mono text-[12px] text-ink"
                  >
                    <span className="text-[10.5px] text-ink-4">{idx + 1}.</span>
                    <button
                      type="button"
                      disabled={isRunning || idx === 0}
                      onClick={() => moveGpu(idx, -1)}
                      className="text-ink-4 hover:text-ink disabled:opacity-25"
                      aria-label={tx(`Move ${gpuId} earlier`, `前移 ${gpuId}`)}
                    >
                      <HugeiconsIcon icon={ArrowLeft01Icon} className="h-3 w-3" />
                    </button>
                    <span className="font-semibold">{gpuId}</span>
                    {spec && <span className="text-[10.5px] text-ink-4">{spec.vram}</span>}
                    <button
                      type="button"
                      disabled={isRunning || idx === gpuOrder.length - 1}
                      onClick={() => moveGpu(idx, 1)}
                      className="text-ink-4 hover:text-ink disabled:opacity-25"
                      aria-label={tx(`Move ${gpuId} later`, `后移 ${gpuId}`)}
                    >
                      <HugeiconsIcon icon={ArrowRight01Icon} className="h-3 w-3" />
                    </button>
                    {gpuOrder.length > 1 && (
                      <button
                        type="button"
                        disabled={isRunning}
                        onClick={() => toggleGpu(gpuId)}
                        className="ml-0.5 text-ink-4 hover:text-err disabled:opacity-25"
                        aria-label={tx(`Remove ${gpuId}`, `移除 ${gpuId}`)}
                      >
                        <HugeiconsIcon icon={Cancel01Icon} className="h-3 w-3" />
                      </button>
                    )}
                  </span>
                );
              })}
            </div>

            {/* Unselected GPUs to add */}
            <div className="flex flex-wrap items-center gap-1.5 text-[11.5px]">
              <span className="text-ink-4">{tx('Available:', '可加入：')}</span>
              {GPU_CATALOG.filter((c) => !gpuOrder.includes(c.id)).map((c) => (
                <button
                  key={c.id}
                  type="button"
                  disabled={isRunning}
                  onClick={() => toggleGpu(c.id)}
                  className="rounded border border-dashed border-line-2 bg-surface px-2 py-0.5 font-mono text-ink-2 hover:border-ink hover:text-ink disabled:opacity-40"
                >
                  + {c.id} <span className="text-ink-4">({c.vram})</span>
                </button>
              ))}
            </div>

            {/* Parameters grid */}
            <div className="grid grid-cols-1 gap-3 border-t border-line/60 pt-3 sm:grid-cols-2 text-[12.5px]">
              <label className="space-y-1">
                <span className="block text-[12px] text-ink-3">{tx('Target Account', '目标账号')}</span>
                <select
                  disabled={isRunning}
                  value={selectedAccount}
                  onChange={(e) => setSelectedAccount(e.target.value)}
                  className="w-full rounded-md border border-line-2 bg-surface px-2.5 py-1.5 text-[12.5px] text-ink outline-none focus:border-ink disabled:opacity-50"
                >
                  <option value="">
                    {tx(`All enabled accounts (${enabledAccounts.length})`, `全部已启用账号自动轮询 (${enabledAccounts.length})`)}
                  </option>
                  {enabledAccounts.map((acc) => (
                    <option key={acc.id} value={acc.id}>
                      {acc.label}
                      {acc.balance != null ? ` (${acc.balance.toFixed(1)} CU)` : ''}
                    </option>
                  ))}
                </select>
              </label>

              <div className="space-y-1">
                <span className="block text-[12px] text-ink-3">{tx('Memory Shape', '系统内存规格')}</span>
                <div className="inline-flex w-full rounded-md border border-line bg-surface p-0.5">
                  {(['HIGH_RAM', 'STANDARD'] as const).map((sh) => (
                    <button
                      key={sh}
                      type="button"
                      disabled={isRunning}
                      onClick={() => setShape(sh)}
                      className={`flex-1 rounded py-1 text-[12px] font-medium transition-colors disabled:opacity-50 ${
                        shape === sh ? 'solid' : 'text-ink-3 hover:text-ink'
                      }`}
                    >
                      {sh === 'HIGH_RAM' ? tx('High-RAM', '高内存') : tx('Standard', '标准内存')}
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1">
                <span className="block text-[12px] text-ink-3">
                  {tx('Safe Poll Interval (min 30s)', '安全轮询间隔（最低 30s 防风控）')}
                </span>
                <div className="inline-flex w-full rounded-md border border-line bg-surface p-0.5">
                  {INTERVAL_PRESETS.map((sec) => (
                    <button
                      key={sec}
                      type="button"
                      disabled={isRunning}
                      onClick={() => setIntervalSec(sec)}
                      className={`flex-1 rounded py-1 font-mono text-[12px] transition-colors disabled:opacity-50 ${
                        intervalSec === sec ? 'solid' : 'text-ink-3 hover:text-ink'
                      }`}
                    >
                      {sec}s
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1">
                <span className="block text-[12px] text-ink-3">{tx('Max Queue Duration', '最长排队时限')}</span>
                <div className="inline-flex w-full rounded-md border border-line bg-surface p-0.5">
                  {DURATION_PRESETS.map((m) => (
                    <button
                      key={m}
                      type="button"
                      disabled={isRunning}
                      onClick={() => setMaxMinutes(m)}
                      className={`flex-1 rounded py-1 font-mono text-[12px] transition-colors disabled:opacity-50 ${
                        maxMinutes === m ? 'solid' : 'text-ink-3 hover:text-ink'
                      }`}
                    >
                      {m}m
                    </button>
                  ))}
                </div>
              </div>

              <div className="space-y-1">
                <span className="block text-[12px] text-ink-3">
                  {tx('Auto-Release on Idle (min)', '抢到后空闲自动释卡（分钟）')}
                </span>
                <input
                  type="number"
                  min={5}
                  max={240}
                  disabled={isRunning}
                  value={slidingIdleMin}
                  onChange={(e) => setSlidingIdleMin(Math.max(5, Math.min(240, Number(e.target.value) || 30)))}
                  className="w-full rounded-md border border-line-2 bg-surface px-2.5 py-1 font-mono text-[12.5px] text-ink outline-none focus:border-ink disabled:opacity-50"
                />
              </div>

              <div className="space-y-1">
                <span className="block text-[12px] text-ink-3">
                  {tx('Hard TTL Dead-Man Switch (min)', '绝对硬上限自动释卡（分钟）')}
                </span>
                <input
                  type="number"
                  min={15}
                  max={480}
                  disabled={isRunning}
                  value={hardTtlMin}
                  onChange={(e) => setHardTtlMin(Math.max(15, Math.min(480, Number(e.target.value) || 120)))}
                  className="w-full rounded-md border border-line-2 bg-surface px-2.5 py-1 font-mono text-[12.5px] text-ink outline-none focus:border-ink disabled:opacity-50"
                />
              </div>
            </div>

            {/* Guardrails checkboxes */}
            <div className="space-y-2 border-t border-line/60 pt-2.5 text-[12.5px]">
              <label className="flex cursor-pointer items-center gap-2 text-ink-2">
                <input
                  type="checkbox"
                  disabled={isRunning}
                  checked={preferWarm}
                  onChange={(e) => setPreferWarm(e.target.checked)}
                  className="accent-ink"
                />
                <span>
                  {tx(
                    'Prefer reusing an already-running matching GPU before assigning a new one',
                    '优先直接复用已在线的同型号热机（避免重复开关卡触发风控）',
                  )}
                </span>
              </label>

              {needsPaid && (
                <label className="flex cursor-pointer items-start gap-2 rounded-md border border-warn/40 bg-warn-soft/50 px-2.5 py-2 text-ink">
                  <input
                    type="checkbox"
                    disabled={isRunning}
                    checked={allowPaid}
                    onChange={(e) => setAllowPaid(e.target.checked)}
                    className="mt-0.5 accent-ink"
                  />
                  <span>
                    <span className="inline-flex items-center gap-1 font-medium text-warn">
                      <HugeiconsIcon icon={SquareLock01Icon} className="h-3.5 w-3.5" />
                      {tx('Authorize Paid Colab GPUs (CU billing)', '确认允许申请付费 Colab GPU（消耗 CU 算力单元）')}
                    </span>
                    <span className="mt-0.5 block text-[11.5px] text-ink-3">
                      {tx(
                        'Queue respects your CU cutoff floor and 30-min anti-churn cooldown automatically.',
                        '队列会自动遵守余额熔断底线与 30 分钟防抖冷却，抢到后立即挂载空闲自动释卡。',
                      )}
                    </span>
                  </span>
                </label>
              )}
            </div>

            {/* Action bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <button
                type="button"
                onClick={() => openExternalUrl('https://colab.research.google.com/#create=true')}
                className="inline-flex items-center gap-1 rounded-md border border-line bg-surface px-2.5 py-1.5 text-[12px] font-medium text-ink-2 hover:border-ink hover:text-ink"
              >
                <HugeiconsIcon icon={LinkSquare01Icon} className="h-3.5 w-3.5" />
                {tx('Open Colab Web', '打开 Colab 网页端')}
              </button>

              <div className="flex items-center gap-2">
                {isRunning ? (
                  <button
                    type="button"
                    disabled={busyAction === 'stop'}
                    onClick={() => void handleStop()}
                    className="inline-flex items-center gap-1.5 rounded-md border border-err-line bg-err-soft px-3.5 py-1.5 text-[12.5px] font-medium text-err hover:opacity-90 disabled:opacity-40"
                  >
                    <HugeiconsIcon icon={PauseIcon} className="h-3.5 w-3.5" />
                    {busyAction === 'stop' ? tx('Stopping…', '停止中…') : tx('Stop Queue', '停止排队')}
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={busyAction === 'start' || enabledAccounts.length === 0}
                    onClick={() => void handleStart()}
                    className="inline-flex items-center gap-1.5 rounded-md solid px-4 py-1.5 text-[12.5px] font-medium disabled:opacity-40"
                  >
                    <HugeiconsIcon icon={PlayIcon} className="h-3.5 w-3.5" />
                    {busyAction === 'start'
                      ? tx('Starting…', '启动中…')
                      : tx('Start Safe Queue', '一键开始排队抢卡')}
                  </button>
                )}
              </div>
            </div>
          </section>

          {/* Section 2: Live Online Colab Runtimes */}
          <section className="space-y-2">
            <div className="flex items-center justify-between">
              <h3 className="text-[13px] font-semibold text-ink">
                {tx(`2. Active Colab Runtimes (${runtimes.length})`, `2. 当前在线 Colab 实例 (${runtimes.length})`)}
              </h3>
              <button
                type="button"
                disabled={loadingRuntimes}
                onClick={() => void fetchRuntimes(true)}
                className="inline-flex items-center gap-1 text-[12px] text-ink-3 hover:text-ink disabled:opacity-40"
              >
                <HugeiconsIcon icon={RefreshIcon} className={`h-3.5 w-3.5 ${loadingRuntimes ? 'animate-spin' : ''}`} />
                {loadingRuntimes ? tx('Scanning…', '扫描中…') : tx('Rescan', '刷新扫描')}
              </button>
            </div>

            {runtimes.length === 0 ? (
              <div className="rounded-lg border border-dashed border-line px-3.5 py-4 text-center text-[12.5px] text-ink-4">
                {loadingRuntimes
                  ? tx('Scanning Colab accounts…', '正在扫描所有 Colab 账号实例…')
                  : tx('No active Colab runtimes right now.', '当前没有运行中的 Colab 实例。')}
              </div>
            ) : (
              <div className="space-y-1.5">
                {runtimes.map((rt) => (
                  <div
                    key={`${rt.account}:${rt.endpoint}`}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-line bg-surface px-3 py-2 text-[12px]"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="rounded bg-ok-soft px-1.5 py-0.5 font-mono text-[11px] font-semibold text-ok">
                          {rt.accelerator}
                        </span>
                        <span className="font-mono font-medium text-ink">
                          {rt.account_label || rt.account}
                        </span>
                        {rt.estimated_ccu_per_hour != null && (
                          <span className="font-mono text-[11px] text-warn">
                            ~{rt.estimated_ccu_per_hour} CU/h
                          </span>
                        )}
                        {rt.ccu_balance != null && (
                          <span className="font-mono text-[11px] text-ink-3">
                            {tx(`Bal ${rt.ccu_balance.toFixed(1)} CU`, `余 ${rt.ccu_balance.toFixed(1)} CU`)}
                          </span>
                        )}
                        {rt.adopted && (
                          <span className="rounded bg-info-soft px-1.5 py-0.5 text-[10.5px] font-medium text-info">
                            {tx('Warm Lease', '已托管')}
                          </span>
                        )}
                      </div>
                      <p className="truncate font-mono text-[11px] text-ink-4">{rt.endpoint}</p>
                    </div>

                    <div className="flex shrink-0 items-center gap-1.5">
                      {!rt.adopted && (
                        <button
                          type="button"
                          disabled={busyAction === `adopt:${rt.endpoint}`}
                          onClick={() => void handleAdoptRuntime(rt)}
                          className="rounded border border-line-2 bg-surface-2 px-2 py-1 text-[11.5px] font-medium text-ink hover:border-ink disabled:opacity-40"
                        >
                          {tx('Adopt Lease', '纳管防空烧')}
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={busyAction === `unassign:${rt.endpoint}`}
                        onClick={() => void handleUnassignRuntime(rt)}
                        className="inline-flex items-center gap-1 rounded border border-err-line bg-err-soft px-2 py-1 text-[11.5px] font-medium text-err hover:opacity-90 disabled:opacity-40"
                      >
                        <HugeiconsIcon icon={Delete02Icon} className="h-3 w-3" />
                        {tx('Release', '释放停扣费')}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* Section 3: Recent Probe History */}
          {queue && queue.history && queue.history.length > 0 && (
            <section className="space-y-1.5">
              <h3 className="text-[12.5px] font-semibold text-ink-2">
                {tx('Recent Queue Attempts', '最近探测记录')}
              </h3>
              <div className="max-h-[140px] space-y-1 overflow-y-auto rounded-lg border border-line bg-paper px-3 py-2 font-mono text-[11.5px]">
                {[...queue.history].reverse().map((item, i) => (
                  <div key={`${item.ts}-${i}`} className="flex items-baseline justify-between gap-2 text-ink-3">
                    <span className="truncate">
                      <span className="text-ink-4">#{item.attempt}</span>{' '}
                      {item.account ? `[${item.account}] ` : ''}
                      {item.accelerator ? `${item.accelerator} · ` : ''}
                      <span className={item.status === 'acquired' || item.status === 'reused_warm' ? 'text-ok' : ''}>
                        {item.detail}
                      </span>
                    </span>
                    <span className="shrink-0 text-[10.5px] text-ink-4">
                      {new Date(item.ts * 1000).toLocaleTimeString()}
                    </span>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
