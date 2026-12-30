import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import {
  Cancel01Icon,
  CpuIcon,
  RefreshIcon,
  ZapIcon,
} from '@hugeicons/core-free-icons';
import type { TelemetrySnapshot } from '../types';
import { apiRequest } from '../lib/api';
import { useI18n } from '../lib/i18n';

export interface TelemetryTargetOption {
  id: string;
  label: string;
  running: boolean;
}

interface TelemetryDrawerProps {
  targetId: string | null;
  targets: TelemetryTargetOption[];
  initialSnap?: TelemetrySnapshot | null;
  onSelectTarget: (id: string) => void;
  onSnapshot?: (targetId: string, snap: TelemetrySnapshot) => void;
  onClose: () => void;
  onNotify?: (msg: string, tone?: 'info' | 'error') => void;
}

function MonoSparkline({
  values,
  highLoad = false,
  max = 100,
}: {
  values: Array<number | null | undefined>;
  highLoad?: boolean;
  max?: number;
}) {
  const clean = values.filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  if (clean.length < 2) return null;
  const w = 100;
  const h = 18;
  const pad = 1.5;
  const pts = clean.map((v, i) => {
    const x = pad + (i / (clean.length - 1)) * (w - pad * 2);
    const clamped = Math.max(0, Math.min(max, v));
    const y = h - pad - (clamped / max) * (h - pad * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      className={`mt-1.5 h-4 w-full overflow-visible ${highLoad ? 'text-ok' : 'text-ink-2'}`}
      aria-hidden="true"
    >
      <polyline
        points={pts.join(' ')}
        fill="none"
        stroke="currentColor"
        strokeOpacity={0.78}
        strokeWidth="1.45"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function fmtPct(v: number | null | undefined): string {
  return typeof v === 'number' && Number.isFinite(v) ? `${v.toFixed(1).replace(/\.0$/, '')}%` : '—';
}

function fmtGib(v: number | null | undefined): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(1) : '—';
}

export function TelemetryDrawer({
  targetId,
  targets,
  initialSnap,
  onSelectTarget,
  onSnapshot,
  onClose,
  onNotify,
}: TelemetryDrawerProps) {
  const { tx } = useI18n();
  const [snap, setSnap] = useState<TelemetrySnapshot | null>(initialSnap || null);
  const [loading, setLoading] = useState(false);
  const [bursting, setBursting] = useState(false);
  const [error, setError] = useState('');
  const inFlightRef = useRef(false);
  const prevTargetRef = useRef<string | null>(null);

  const releaseRemoteSession = useCallback((tid: string | null) => {
    if (!tid || tid === 'local-gpu' || tid.startsWith('ssh:')) return;
    void apiRequest(`/api/compute/telemetry?target=${encodeURIComponent(tid)}`, {
      method: 'DELETE',
    }).catch(() => {
      // ignore teardown errors; server idle reaper & cleanup_ctx also clean up
    });
  }, []);

  useEffect(() => {
    if (prevTargetRef.current && prevTargetRef.current !== targetId) {
      releaseRemoteSession(prevTargetRef.current);
    }
    prevTargetRef.current = targetId;
  }, [targetId, releaseRemoteSession]);

  useEffect(() => {
    return () => {
      if (prevTargetRef.current) {
        releaseRemoteSession(prevTargetRef.current);
        prevTargetRef.current = null;
      }
    };
  }, [releaseRemoteSession]);

  useEffect(() => {
    setSnap(initialSnap || null);
    setError('');
  }, [targetId, initialSnap]);

  const handleClose = useCallback(() => {
    releaseRemoteSession(targetId);
    onClose();
  }, [targetId, releaseRemoteSession, onClose]);

  useEffect(() => {
    if (!targetId) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') handleClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [targetId, handleClose]);

  const fetchSample = useCallback(
    async (tid: string, opts?: { samples?: number; fresh?: boolean; silent?: boolean }) => {
      if (inFlightRef.current && !opts?.samples) return;
      inFlightRef.current = true;
      const samples = opts?.samples || 1;
      if (samples > 1) setBursting(true);
      else if (!opts?.silent) setLoading(true);
      setError('');
      try {
        const qs = new URLSearchParams({
          target: tid,
          samples: String(samples),
          fresh: opts?.fresh ? '1' : '0',
        });
        const data = await apiRequest<TelemetrySnapshot>(`/api/compute/telemetry?${qs.toString()}`);
        setSnap(data);
        if (onSnapshot) onSnapshot(tid, data);
        if (!data.ok && data.message) {
          setError(data.message);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : tx('Failed to sample hardware', '硬件采样失败');
        setError(msg);
        if (!opts?.silent && onNotify) onNotify(msg, 'error');
      } finally {
        inFlightRef.current = false;
        setLoading(false);
        setBursting(false);
      }
    },
    [onNotify, onSnapshot, tx],
  );

  // Strictly on-demand: take one snapshot when the user opens or switches node in the drawer; no background polling.
  useEffect(() => {
    if (!targetId) return;
    void fetchSample(targetId, { fresh: true, silent: Boolean(initialSnap) });
  }, [targetId, fetchSample]);

  const sampledClock = useMemo(() => {
    if (!snap?.sampled_at) return '';
    try {
      return new Date(snap.sampled_at).toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
    } catch {
      return '';
    }
  }, [snap?.sampled_at]);

  if (!targetId) return null;

  const activeTarget = targets.find((t) => t.id === targetId);
  const summary = snap?.summary;
  const gpus = snap?.gpus || [];
  const primaryGpu = gpus[0] || null;
  const history = snap?.history || [];
  const procs = snap?.processes || [];
  const burstSamples = summary?.gpu_util_samples || primaryGpu?.util_samples || [];
  const hasHostKfd = procs.some((p) => p.scope === 'host_kfd');

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-scrim backdrop-blur-[2px]" onClick={handleClose}>
      <aside
        className="flex h-full w-full max-w-[460px] flex-col border-l border-line bg-surface"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-line px-5 py-3.5">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <HugeiconsIcon icon={CpuIcon} className="h-4 w-4 shrink-0 text-ink" />
              <h3 className="truncate text-[14px] font-semibold text-ink">
                {activeTarget?.label || snap?.label || targetId}
              </h3>
              {snap?.ok && (
                <span className="inline-flex items-center gap-1 rounded-md bg-ok-soft px-1.5 py-0.5 font-mono text-[10.5px] font-medium text-ok tabular-nums">
                  <span className="h-1.5 w-1.5 rounded-full bg-ok" />
                  {sampledClock}
                </span>
              )}
            </div>
            <p className="mt-0.5 truncate text-[12px] text-ink-3">
              {primaryGpu?.name || tx('On-demand read-only hardware snapshot', '按需只读硬件快照（无后台轮询）')}
              {snap?.instance_id ? ` · ${snap.instance_id}` : ''}
            </p>
          </div>

          <div className="flex shrink-0 items-center gap-1">
            <button
              type="button"
              disabled={loading || bursting}
              onClick={() => void fetchSample(targetId, { samples: 1, fresh: true })}
              className="inline-flex items-center gap-1 rounded-md border border-line bg-surface px-2 py-1 text-[12px] font-medium text-ink-2 transition hover:border-ink hover:text-ink disabled:opacity-40"
              title={tx('Sample current hardware metrics once', '单次采样当前硬件状态')}
            >
              <HugeiconsIcon icon={RefreshIcon} className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              {tx('Sample', '采样')}
            </button>
            <button
              type="button"
              onClick={handleClose}
              className="rounded-md p-1 text-ink-4 transition hover:bg-surface-2 hover:text-ink"
              aria-label={tx('Close drawer', '关闭抽屉')}
            >
              <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Target Switcher (shown only when multiple monitorable nodes exist) */}
        {targets.length > 1 && (
          <div className="flex flex-wrap items-center gap-1 border-b border-line bg-surface-2 px-5 py-2">
            {targets.map((t) => {
              const isSel = t.id === targetId;
              return (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => onSelectTarget(t.id)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-2 py-1 text-[11.5px] font-medium transition ${
                    isSel ? 'solid' : 'text-ink-3 hover:bg-surface-3 hover:text-ink'
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      t.running ? 'bg-ok' : 'bg-line-2'
                    }`}
                  />
                  {t.label}
                </button>
              );
            })}
          </div>
        )}

        {/* Body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
          {error && (
            <div className="rounded-lg border border-err-line bg-err-soft px-3 py-2 text-[12px] text-err">
              {error}
            </div>
          )}

          {/* 2x2 Metric Grid */}
          <div className="grid grid-cols-2 gap-2.5">
            {/* GPU Utilization */}
            <div className="rounded-lg border border-line bg-surface-2 p-3">
              <div className="flex items-center justify-between text-[11.5px] text-ink-3">
                <span>{tx('GPU Util', 'GPU 利用率')}</span>
                <span className="font-mono text-[10.5px] text-ink-4 tabular-nums">
                  {summary?.temp_c != null ? `${Math.round(summary.temp_c)}°C` : ''}
                  {summary?.temp_c != null && summary?.power_w != null ? ' · ' : ''}
                  {summary?.power_w != null ? `${Math.round(summary.power_w)}W` : ''}
                </span>
              </div>
              <div className="mt-1 font-mono text-[22px] font-semibold tracking-tight text-ink tabular-nums">
                {fmtPct(summary?.gpu_util_pct)}
              </div>
              <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-surface-3">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    (summary?.gpu_util_pct || 0) >= 80 ? 'bg-ok' : 'bg-ink'
                  }`}
                  style={{ width: `${Math.max(0, Math.min(100, summary?.gpu_util_pct || 0))}%` }}
                />
              </div>
              <MonoSparkline
                values={history.map((h) => h.gpu_util_pct)}
                highLoad={(summary?.gpu_util_pct || 0) >= 80}
              />
            </div>

            {/* GPU VRAM */}
            <div className="rounded-lg border border-line bg-surface-2 p-3">
              <div className="flex items-center justify-between text-[11.5px] text-ink-3">
                <span>{tx('GPU VRAM', 'GPU 显存')}</span>
                <span className="font-mono text-[10.5px] text-ink-2 tabular-nums">
                  {fmtPct(summary?.vram_pct)}
                </span>
              </div>
              <div className="mt-1 flex items-baseline gap-1 font-mono tabular-nums">
                <span className="text-[22px] font-semibold tracking-tight text-ink">
                  {fmtGib(summary?.vram_used_gib)}
                </span>
                <span className="text-[12px] text-ink-3">/ {fmtGib(summary?.vram_total_gib)}G</span>
              </div>
              <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-surface-3">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    (summary?.vram_pct || 0) >= 90 ? 'bg-err' : 'bg-ink'
                  }`}
                  style={{ width: `${Math.max(0, Math.min(100, summary?.vram_pct || 0))}%` }}
                />
              </div>
              <MonoSparkline values={history.map((h) => h.vram_pct)} />
            </div>

            {/* CPU Usage */}
            <div className="rounded-lg border border-line bg-surface-2 p-3">
              <div className="flex items-center justify-between text-[11.5px] text-ink-3">
                <span>CPU</span>
                {snap?.cpu?.cores != null && (
                  <span className="font-mono text-[10.5px] text-ink-4 tabular-nums">
                    {snap.cpu.cores} {tx('cores', '核')}
                  </span>
                )}
              </div>
              <div className="mt-1 font-mono text-[22px] font-semibold tracking-tight text-ink tabular-nums">
                {fmtPct(summary?.cpu_pct)}
              </div>
              <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-surface-3">
                <div
                  className="h-full rounded-full bg-ink transition-all duration-300"
                  style={{ width: `${Math.max(0, Math.min(100, summary?.cpu_pct || 0))}%` }}
                />
              </div>
              <MonoSparkline values={history.map((h) => h.cpu_pct)} />
            </div>

            {/* System RAM */}
            <div className="rounded-lg border border-line bg-surface-2 p-3">
              <div className="flex items-center justify-between text-[11.5px] text-ink-3">
                <span>{tx('System RAM', '系统内存')}</span>
                <span className="font-mono text-[10.5px] text-ink-4 tabular-nums">
                  {fmtGib(summary?.ram_used_gib)}/{fmtGib(summary?.ram_total_gib)}G
                </span>
              </div>
              <div className="mt-1 font-mono text-[22px] font-semibold tracking-tight text-ink tabular-nums">
                {fmtPct(summary?.ram_pct)}
              </div>
              <div className="mt-2 h-1 w-full overflow-hidden rounded-full bg-surface-3">
                <div
                  className={`h-full rounded-full transition-all duration-300 ${
                    (summary?.ram_pct || 0) >= 90 ? 'bg-warn' : 'bg-ink'
                  }`}
                  style={{ width: `${Math.max(0, Math.min(100, summary?.ram_pct || 0))}%` }}
                />
              </div>
              <MonoSparkline values={history.map((h) => h.ram_pct)} />
            </div>
          </div>

          {/* On-demand 10x Sustained-Load Verification */}
          <div className="rounded-lg border border-line bg-surface p-3">
            <div className="flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[12.5px] font-medium text-ink">
                  {tx('Sustained Load Check', '连续采样核验')}
                </div>
                <p className="text-[11.5px] text-ink-3">
                  {burstSamples.length > 1
                    ? tx(
                        `${burstSamples.length}x avg ${fmtPct(primaryGpu?.gpu_util_avg_pct)} (${fmtPct(primaryGpu?.gpu_util_min_pct)}–${fmtPct(primaryGpu?.gpu_util_max_pct)})`,
                        `连续 ${burstSamples.length} 次 · 均值 ${fmtPct(primaryGpu?.gpu_util_avg_pct)}（${fmtPct(primaryGpu?.gpu_util_min_pct)}–${fmtPct(primaryGpu?.gpu_util_max_pct)}）`,
                      )
                    : tx('Take 10 consecutive GPU samples (~2.2s) in one request', '单次请求内连续采样 10 次 GPU 利用率（约 2.2 秒）')}
                </p>
              </div>
              <button
                type="button"
                disabled={loading || bursting}
                onClick={() => void fetchSample(targetId, { samples: 10, fresh: true })}
                className="inline-flex shrink-0 items-center gap-1 rounded-md solid px-2.5 py-1.5 text-[12px] font-medium disabled:opacity-40"
              >
                <HugeiconsIcon icon={ZapIcon} className="h-3.5 w-3.5" />
                {bursting ? tx('Sampling…', '采样中…') : tx('10x Sample', '连续 10 次')}
              </button>
            </div>

            {burstSamples.length > 1 && (
              <div className="mt-3 grid grid-cols-10 gap-1" title={burstSamples.map((v) => `${Math.round(v)}%`).join(', ')}>
                {burstSamples.slice(0, 10).map((val, idx) => (
                  <div key={idx} className="flex flex-col items-center gap-1">
                    <div className="flex h-8 w-full items-end overflow-hidden rounded bg-surface-3">
                      <div
                        className={`w-full rounded-t transition-all ${val >= 80 ? 'bg-ok' : 'bg-ink'}`}
                        style={{ height: `${Math.max(6, Math.min(100, val))}%` }}
                      />
                    </div>
                    <span className="font-mono text-[10px] text-ink-3 tabular-nums">{Math.round(val)}</span>
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Multi-GPU Breakdown */}
          {gpus.length > 1 && (
            <div className="space-y-1.5">
              <div className="text-[11.5px] font-medium text-ink-3">
                {tx(`GPUs (${gpus.length})`, `多卡明细 (${gpus.length})`)}
              </div>
              {gpus.map((g) => (
                <div
                  key={g.index}
                  className="flex items-center justify-between gap-2 rounded-md border border-line bg-surface-2 px-3 py-2 text-[12px]"
                >
                  <span className="truncate font-medium text-ink">
                    GPU {g.index} · {g.name}
                  </span>
                  <span className="shrink-0 font-mono text-ink-2 tabular-nums">
                    {fmtPct(g.gpu_util_pct)} · {fmtGib(g.vram_used_gib)}/{fmtGib(g.vram_total_gib)}G
                  </span>
                </div>
              ))}
            </div>
          )}

          {/* Active Processes */}
          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11.5px]">
              <span className="font-medium text-ink-3">
                {tx(`Active Processes (${procs.length})`, `活跃进程 (${procs.length})`)}
              </span>
              {snap?.latency_ms != null && (
                <span className="font-mono text-[11px] text-ink-4 tabular-nums">
                  {snap.latency_ms}ms
                </span>
              )}
            </div>

            {procs.length === 0 ? (
              <div className="rounded-lg border border-dashed border-line px-3 py-4 text-center text-[12px] text-ink-4">
                {tx('No active GPU compute processes detected', '当前无活跃 GPU 计算进程')}
              </div>
            ) : (
              <div className="divide-y divide-line rounded-lg border border-line bg-surface">
                {procs.map((p) => (
                  <div
                    key={`${p.scope || 'p'}-${p.pid}`}
                    className="flex items-center justify-between gap-3 px-3 py-2 text-[12px]"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5">
                        <span className="font-medium text-ink">{p.name}</span>
                        <span className="font-mono text-[10.5px] text-ink-4">#{p.pid}</span>
                      </div>
                      {p.cmd && (
                        <p className="mt-0.5 truncate font-mono text-[10.5px] text-ink-3" title={p.cmd}>
                          {p.cmd}
                        </p>
                      )}
                    </div>
                    <div className="shrink-0 text-right font-mono text-[11.5px] tabular-nums">
                      {p.vram_gib && p.vram_gib > 0 ? (
                        <span className="font-medium text-ink">{p.vram_gib.toFixed(1)}G</span>
                      ) : typeof p.cpu_pct === 'number' ? (
                        <span className="text-ink-2">CPU {p.cpu_pct.toFixed(0)}%</span>
                      ) : (
                        <span className="text-ink-4">—</span>
                      )}
                      {typeof p.ram_mib === 'number' && p.ram_mib > 0 && (
                        <div className="text-[10.5px] text-ink-4">{(p.ram_mib / 1024).toFixed(1)}G RAM</div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            )}

            {hasHostKfd && (
              <p className="text-[11px] leading-relaxed text-ink-4">
                {tx(
                  'ROCm container note: KFD VRAM rows report host PIDs; Python rows below show matching container commands.',
                  '注：容器化 ROCm 环境中，KFD 显存行为宿主机 PID，下方 Python 行为容器内对应进程。',
                )}
              </p>
            )}
          </div>
        </div>
      </aside>
    </div>
  );
}
