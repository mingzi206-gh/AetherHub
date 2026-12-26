import { useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { Alert02Icon, ArrowDown01Icon, ArrowRight01Icon, SlidersHorizontalIcon } from '@hugeicons/core-free-icons';
import { formatContext } from '../../lib/api';
import { useI18n } from '../../lib/i18n';
import {
  CONTEXT_PRESETS,
  type DraftItem,
  type RankedTarget,
  type RowModelSpec,
  type VramEstimate,
  parseCustomContext,
} from './types';

interface ContextStepProps {
  row: DraftItem;
  idx: number;
  spec: RowModelSpec;
  chosenTarget: RankedTarget | undefined;
  est: VramEstimate | null;
  smartCtx: number;
  isCustomCtx: boolean;
  updateRow: (idx: number, updater: (prev: DraftItem) => DraftItem) => void;
}

export function ContextStep({
  row,
  idx,
  spec,
  chosenTarget,
  est,
  smartCtx,
  isCustomCtx,
  updateRow,
}: ContextStepProps) {
  const { tx } = useI18n();
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const contextButtons =
    spec.maxContext > 131072
      ? [...CONTEXT_PRESETS, ...[262144, 524288, 1048576].filter((v) => v <= spec.maxContext)]
      : CONTEXT_PRESETS;
  const planMatch =
    row.plan?.best && row.plan.best.machine === row.machine && row.plan.best.context === row.context
      ? row.plan.best.vram_estimate
      : null;

  const displayWeights = planMatch ? planMatch.vram_weights_gib : est?.weightsGib ?? 0;
  const displayKv = planMatch ? planMatch.kv_gib : est?.kvGib ?? 0;
  const displayOverhead = planMatch ? planMatch.overhead_gib : est?.overheadGib ?? 0;
  const displayTotal = planMatch ? planMatch.total_vram_gib : est?.totalGib ?? 0;
  const targetVram = chosenTarget?.vram || 0;
  const denom = targetVram > 0 ? Math.max(targetVram, displayTotal) : Math.max(displayTotal, 1);
  const wPct = Math.min(100, (displayWeights / denom) * 100);
  const kvPct = Math.min(100 - wPct, (displayKv / denom) * 100);
  const ovPct = Math.min(100 - wPct - kvPct, (displayOverhead / denom) * 100);
  const overVram = targetVram > 0 && displayTotal > targetVram * 0.98 && !planMatch;
  const usagePct = targetVram > 0 ? Math.round((displayTotal / targetVram) * 100) : null;

  const maxModelCtx = spec.maxContext || 131072;
  const standardCtx = Math.min(32768, maxModelCtx, smartCtx > 0 ? Math.max(8192, Math.min(32768, smartCtx)) : 32768);
  const longCtxCandidate = smartCtx > standardCtx ? smartCtx : Math.min(131072, maxModelCtx);
  const hasLongTier = longCtxCandidate > standardCtx;
  const isCustomTier = row.context !== standardCtx && (!hasLongTier || row.context !== longCtxCandidate);
  const showAdvanced = advancedOpen || isCustomTier || isCustomCtx;

  const fitLabel = overVram
    ? { text: tx('Over VRAM', '超出显存'), cls: 'text-err' }
    : usagePct !== null && usagePct >= 85
      ? { text: tx('Tight VRAM', '显存较紧'), cls: 'text-warn' }
      : { text: tx('Comfortable', '充裕'), cls: 'text-ok' };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[14px] font-semibold text-ink">{tx('2. Context Length', '2. 上下文长度')}</span>
        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          className="inline-flex items-center gap-1 text-[14px] font-medium text-ink-3 transition hover:text-ink"
        >
          <HugeiconsIcon icon={SlidersHorizontalIcon} className="h-3 w-3" />
          {showAdvanced ? tx('Hide VRAM Details', '收起高级明细') : tx('Advanced & VRAM Breakdown', '高级与显存明细')}
          {showAdvanced ? <HugeiconsIcon icon={ArrowDown01Icon} className="h-3 w-3" /> : <HugeiconsIcon icon={ArrowRight01Icon} className="h-3 w-3" />}
        </button>
      </div>

      {/* Simple 3-way everyday tier bar */}
      <div className="grid grid-cols-3 gap-2">
        <button
          type="button"
          onClick={() => {
            updateRow(idx, (r) => ({ ...r, context: standardCtx, customCtxInput: '', userTouched: true }));
          }}
          className={`flex flex-col items-start rounded-xl border px-3 py-2 text-left transition ${
            row.context === standardCtx
              ? 'border-ink solid'
              : 'border-line bg-surface text-ink hover:border-ink'
          }`}
        >
          <span className="text-[14px] font-medium">{tx('Standard Chat', '标准对话')}</span>
          <span
            className={`font-mono text-[14px] ${
              row.context === standardCtx ? 'text-white/75' : 'text-ink-4'
            }`}
          >
            {formatContext(standardCtx)} · {tx('Fast', '速度快')}
          </span>
        </button>

        {hasLongTier ? (
          <button
            type="button"
            onClick={() => {
              updateRow(idx, (r) => ({ ...r, context: longCtxCandidate, customCtxInput: '', userTouched: true }));
            }}
            className={`flex flex-col items-start rounded-xl border px-3 py-2 text-left transition ${
              row.context === longCtxCandidate
                ? 'border-ink solid'
                : 'border-line bg-surface text-ink hover:border-ink'
            }`}
          >
            <span className="text-[14px] font-medium">{tx('Long / Agent', '长文本 / Agent')}</span>
            <span
              className={`font-mono text-[14px] ${
                row.context === longCtxCandidate ? 'text-white/75' : 'text-ink-4'
              }`}
            >
              {formatContext(longCtxCandidate)} · {tx('Agent', '适合 Agent')}
            </span>
          </button>
        ) : (
          <div className="flex flex-col items-start justify-center rounded-xl border border-dashed border-line bg-surface-2 px-3 py-2 text-ink-4">
            <span className="text-[14px]">{tx('Long Context', '长文本')}</span>
            <span className="text-[14px]">{tx('At GPU limit', '当前卡已达上限')}</span>
          </div>
        )}

        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          className={`flex flex-col items-start rounded-xl border px-3 py-2 text-left transition ${
            isCustomTier
              ? 'border-ink solid'
              : showAdvanced
                ? 'border-ink bg-surface-2 text-ink'
                : 'border-line bg-surface text-ink-2 hover:border-ink'
          }`}
        >
          <span className="text-[14px] font-medium">{tx('Custom', '自定义')}</span>
          <span
            className={`font-mono text-[14px] ${
              isCustomTier ? 'text-white/75' : 'text-ink-4'
            }`}
          >
            {isCustomTier ? formatContext(row.context) : tx('Any length / 1M', '任意长度 / 1M')}
          </span>
        </button>
      </div>

      {/* Compact single-line VRAM health bar when collapsed */}
      {est && !showAdvanced && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-surface-2 px-3 py-2 text-[14px]">
          <div className="flex min-w-0 flex-1 items-center gap-2.5">
            <div className="h-1.5 w-24 shrink-0 overflow-hidden rounded-full bg-line">
              <div
                className={`h-full rounded-full transition-all duration-200 ${
                  overVram ? 'bg-err' : usagePct !== null && usagePct >= 85 ? 'bg-warn' : 'bg-ok'
                }`}
                style={{ width: `${Math.min(100, wPct + kvPct + ovPct)}%` }}
              />
            </div>
            <span className="truncate font-mono text-ink-2 tabular-nums">
              {tx('Est. VRAM', '显存约')}
              {displayTotal.toFixed(1)}
              {targetVram > 0 ? ` / ${targetVram}G (${usagePct}%)` : 'G'}
            </span>
            <span className={`shrink-0 font-medium ${fitLabel.cls}`}>{fitLabel.text}</span>
          </div>
          {chosenTarget && !chosenTarget.fitsVram && !planMatch && chosenTarget.vram > 0 && (
            <button
              type="button"
              onClick={() =>
                updateRow(idx, (r) => ({
                  ...r,
                  context: smartCtx,
                  customCtxInput: '',
                  userTouched: true,
                }))
              }
              className="inline-flex items-center gap-1 font-medium text-warn hover:underline"
            >
              <HugeiconsIcon icon={Alert02Icon} className="h-3 w-3" />
              {tx(`Fit ${formatContext(smartCtx)}`, `适配 ${formatContext(smartCtx)}`)}
            </button>
          )}
        </div>
      )}

      {/* Expanded power-user presets + exact stacked VRAM breakdown */}
      {showAdvanced && (
        <div className="space-y-2.5 rounded-xl border border-line bg-surface-2 p-3">
          <div className="flex flex-wrap items-center gap-1.5">
            {contextButtons.map((ctx) => {
              const active = row.context === ctx;
              const overModelMax = ctx > spec.maxContext;
              return (
                <button
                  key={ctx}
                  type="button"
                  onClick={() =>
                    updateRow(idx, (r) => ({ ...r, context: ctx, customCtxInput: '', userTouched: true }))
                  }
                  className={`rounded-lg border px-2.5 py-1 font-mono text-[14px] transition ${
                    active
                      ? 'border-ink solid'
                      : overModelMax
                        ? 'border-line bg-surface/60 text-ink-4 hover:border-ink-4'
                        : 'border-line bg-surface text-ink-2 hover:border-ink-4'
                  }`}
                >
                  {formatContext(ctx)}
                </button>
              );
            })}

            <div
              className={`flex items-center rounded-lg border bg-surface px-2.5 py-1 ${
                isCustomCtx ? 'border-ink' : 'border-line'
              }`}
            >
              <input
                type="text"
                value={row.customCtxInput}
                onChange={(e) => {
                  const val = e.target.value;
                  const parsed = parseCustomContext(val);
                  updateRow(idx, (r) => ({
                    ...r,
                    customCtxInput: val,
                    userTouched: true,
                    ...(parsed ? { context: parsed } : {}),
                  }));
                }}
                placeholder={isCustomCtx ? String(row.context) : tx('e.g. 24K / 1M', '如 24K / 1M')}
                className="w-24 bg-transparent font-mono text-[14px] text-ink outline-none placeholder:font-sans placeholder:text-ink-4"
                aria-label={tx('Custom context length', '自定义上下文长度')}
              />
            </div>
          </div>

          {est && (
            <div className="space-y-2 border-t border-line pt-2.5 text-[14px]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-ink-2 tabular-nums">
                  {row.context.toLocaleString()} tokens · {tx('Est.', '预估')}{''}
                  <strong className={overVram ? 'text-err' : 'text-ink'}>
                    ~{displayTotal.toFixed(2)} GB
                  </strong>
                  {targetVram > 0 && usagePct !== null && (
                    <span className="ml-1.5 text-ink-4">
                      / {targetVram}G ({usagePct}%)
                    </span>
                  )}
                </span>
                {chosenTarget && !chosenTarget.fitsVram && !planMatch && chosenTarget.vram > 0 && (
                  <button
                    type="button"
                    onClick={() =>
                      updateRow(idx, (r) => ({
                        ...r,
                        context: smartCtx,
                        customCtxInput: '',
                        userTouched: true,
                      }))
                    }
                    className="inline-flex items-center gap-1 font-medium text-warn hover:underline"
                  >
                    <HugeiconsIcon icon={Alert02Icon} className="h-3 w-3" />
                    {tx(`Fit ${formatContext(smartCtx)}`, `适配 ${formatContext(smartCtx)}`)}
                  </button>
                )}
              </div>

              <div className="flex h-2 w-full overflow-hidden rounded-full bg-line">
                <div
                  className="h-full bg-ink transition-all duration-200"
                  style={{ width: `${wPct}%` }}
                  title={tx(`Weights ${displayWeights}G`, `权重 ${displayWeights}G`)}
                />
                <div
                  className={`h-full transition-all duration-200 ${overVram ? 'bg-err' : 'bg-ok'}`}
                  style={{ width: `${kvPct}%` }}
                  title={tx(`KV Cache ${displayKv}G`, `KV 缓存 ${displayKv}G`)}
                />
                <div
                  className="h-full bg-line-2 transition-all duration-200"
                  style={{ width: `${ovPct}%` }}
                  title={tx(`Overhead ${displayOverhead}G`, `运行开销 ${displayOverhead}G`)}
                />
              </div>

              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[14px] text-ink-3 tabular-nums">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-ink" />
                  {tx('Weights', '权重')} {displayWeights}G
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className={`h-2 w-2 rounded-full ${overVram ? 'bg-err' : 'bg-ok'}`} />
                  {tx('KV Cache', 'KV 缓存')} {displayKv}G{planMatch?.exact_kv ? tx('(exact)', '(精确)') : ''}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-line-2" />
                  {tx('Overhead', '运行开销')} {displayOverhead}G
                </span>
                {planMatch && planMatch.ram_offload_gib > 0 && (
                  <span className="text-info">
                    {tx(`+ RAM Offload ${planMatch.ram_offload_gib}G`, `+ 内存卸载 ${planMatch.ram_offload_gib}G`)}
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
