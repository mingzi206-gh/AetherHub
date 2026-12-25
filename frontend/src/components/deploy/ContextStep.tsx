import { useState } from 'react';
import { AlertTriangle, ChevronDown, ChevronRight, SlidersHorizontal } from 'lucide-react';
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
    ? { text: tx('Over VRAM', '超出显存'), cls: 'text-rose-700' }
    : usagePct !== null && usagePct >= 85
      ? { text: tx('Tight VRAM', '显存较紧'), cls: 'text-amber-700' }
      : { text: tx('Comfortable', '充裕'), cls: 'text-emerald-700' };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[12.5px] font-semibold text-[#111113]">{tx('2. Context Length', '2. 上下文长度')}</span>
        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          className="inline-flex items-center gap-1 text-[11.5px] font-medium text-[#646873] transition hover:text-[#111113]"
        >
          <SlidersHorizontal className="h-3 w-3" />
          {showAdvanced ? tx('Hide VRAM Details', '收起高级明细') : tx('Advanced & VRAM Breakdown', '高级与显存明细')}
          {showAdvanced ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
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
              ? 'border-[#111113] bg-[#111113] text-white'
              : 'border-[#E2E5EA] bg-white text-[#111113] hover:border-[#111113]'
          }`}
        >
          <span className="text-[12.5px] font-medium">{tx('Standard Chat', '标准对话')}</span>
          <span
            className={`font-mono text-[11px] ${
              row.context === standardCtx ? 'text-white/75' : 'text-[#8A8F98]'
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
                ? 'border-[#111113] bg-[#111113] text-white'
                : 'border-[#E2E5EA] bg-white text-[#111113] hover:border-[#111113]'
            }`}
          >
            <span className="text-[12.5px] font-medium">{tx('Long / Agent', '长文本 / Agent')}</span>
            <span
              className={`font-mono text-[11px] ${
                row.context === longCtxCandidate ? 'text-white/75' : 'text-[#8A8F98]'
              }`}
            >
              {formatContext(longCtxCandidate)} · {tx('Agent', '适合 Agent')}
            </span>
          </button>
        ) : (
          <div className="flex flex-col items-start justify-center rounded-xl border border-dashed border-[#E6E8EC] bg-[#FAFAFA] px-3 py-2 text-[#9CA0AB]">
            <span className="text-[12px]">{tx('Long Context', '长文本')}</span>
            <span className="text-[10.5px]">{tx('At GPU limit', '当前卡已达上限')}</span>
          </div>
        )}

        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          className={`flex flex-col items-start rounded-xl border px-3 py-2 text-left transition ${
            isCustomTier
              ? 'border-[#111113] bg-[#111113] text-white'
              : showAdvanced
                ? 'border-[#111113] bg-[#FAFAFA] text-[#111113]'
                : 'border-[#E2E5EA] bg-white text-[#3F434D] hover:border-[#111113]'
          }`}
        >
          <span className="text-[12.5px] font-medium">{tx('Custom', '自定义')}</span>
          <span
            className={`font-mono text-[11px] ${
              isCustomTier ? 'text-white/75' : 'text-[#8A8F98]'
            }`}
          >
            {isCustomTier ? formatContext(row.context) : tx('Any length / 1M', '任意长度 / 1M')}
          </span>
        </button>
      </div>

      {/* Compact single-line VRAM health bar when collapsed */}
      {est && !showAdvanced && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl bg-[#FAFAFA] px-3 py-2 text-[11.5px]">
          <div className="flex min-w-0 flex-1 items-center gap-2.5">
            <div className="h-1.5 w-24 shrink-0 overflow-hidden rounded-full bg-[#EAECEF]">
              <div
                className={`h-full rounded-full transition-all duration-200 ${
                  overVram ? 'bg-rose-500' : usagePct !== null && usagePct >= 85 ? 'bg-amber-500' : 'bg-emerald-500'
                }`}
                style={{ width: `${Math.min(100, wPct + kvPct + ovPct)}%` }}
              />
            </div>
            <span className="truncate font-mono text-[#4A4E5A] tabular-nums">
              {tx('Est. VRAM ', '显存约 ')}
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
              className="inline-flex items-center gap-1 font-medium text-amber-700 hover:underline"
            >
              <AlertTriangle className="h-3 w-3" />
              {tx(`Fit ${formatContext(smartCtx)}`, `适配 ${formatContext(smartCtx)}`)}
            </button>
          )}
        </div>
      )}

      {/* Expanded power-user presets + exact stacked VRAM breakdown */}
      {showAdvanced && (
        <div className="space-y-2.5 rounded-xl border border-[#ECEEF2] bg-[#FAFAFA] p-3">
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
                  className={`rounded-md border px-2.5 py-1 font-mono text-[12px] transition ${
                    active
                      ? 'border-[#111113] bg-[#111113] text-white'
                      : overModelMax
                        ? 'border-[#ECEEF2] bg-white/60 text-[#9CA0AB] hover:border-neutral-400'
                        : 'border-[#E2E5EA] bg-white text-[#4A4E5A] hover:border-neutral-400'
                  }`}
                >
                  {formatContext(ctx)}
                </button>
              );
            })}

            <div
              className={`flex items-center rounded-md border bg-white px-2.5 py-1 ${
                isCustomCtx ? 'border-[#111113]' : 'border-[#E2E5EA]'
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
                className="w-24 bg-transparent font-mono text-[11.5px] text-[#111113] outline-none placeholder:font-sans placeholder:text-[#9CA0AB]"
                aria-label={tx('Custom context length', '自定义上下文长度')}
              />
            </div>
          </div>

          {est && (
            <div className="space-y-2 border-t border-[#EAECEF] pt-2.5 text-[11.5px]">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-mono text-[#3F434D] tabular-nums">
                  {row.context.toLocaleString()} tokens · {tx('Est.', '预估')}{' '}
                  <strong className={overVram ? 'text-rose-700' : 'text-[#111113]'}>
                    ~{displayTotal.toFixed(2)} GB
                  </strong>
                  {targetVram > 0 && usagePct !== null && (
                    <span className="ml-1.5 text-[#8A8F98]">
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
                    className="inline-flex items-center gap-1 font-medium text-amber-700 hover:underline"
                  >
                    <AlertTriangle className="h-3 w-3" />
                    {tx(`Fit ${formatContext(smartCtx)}`, `适配 ${formatContext(smartCtx)}`)}
                  </button>
                )}
              </div>

              <div className="flex h-2 w-full overflow-hidden rounded-full bg-[#EAECEF]">
                <div
                  className="h-full bg-[#111113] transition-all duration-200"
                  style={{ width: `${wPct}%` }}
                  title={tx(`Weights ${displayWeights}G`, `权重 ${displayWeights}G`)}
                />
                <div
                  className={`h-full transition-all duration-200 ${overVram ? 'bg-rose-500' : 'bg-emerald-500'}`}
                  style={{ width: `${kvPct}%` }}
                  title={tx(`KV Cache ${displayKv}G`, `KV 缓存 ${displayKv}G`)}
                />
                <div
                  className="h-full bg-[#B4BAC6] transition-all duration-200"
                  style={{ width: `${ovPct}%` }}
                  title={tx(`Overhead ${displayOverhead}G`, `运行开销 ${displayOverhead}G`)}
                />
              </div>

              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11px] text-[#646873] tabular-nums">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-[#111113]" />
                  {tx('Weights', '权重')} {displayWeights}G
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className={`h-2 w-2 rounded-full ${overVram ? 'bg-rose-500' : 'bg-emerald-500'}`} />
                  {tx('KV Cache', 'KV 缓存')} {displayKv}G{planMatch?.exact_kv ? tx(' (exact)', ' (精确)') : ''}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2 w-2 rounded-full bg-[#B4BAC6]" />
                  {tx('Overhead', '运行开销')} {displayOverhead}G
                </span>
                {planMatch && planMatch.ram_offload_gib > 0 && (
                  <span className="text-indigo-700">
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
