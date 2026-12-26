import { useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { ArrowDown01Icon, ArrowRight01Icon, Loading03Icon, MagicWand02Icon, Tick02Icon } from '@hugeicons/core-free-icons';
import type { HfInspectFile } from '../../types';
import { type Locale, txFor, useI18n } from '../../lib/i18n';
import {
  type DraftItem,
  type RankedTarget,
  isLikelyHfQuery,
  pickBestQuantForVram,
  recommendContextForGpu,
} from './types';

function curateQuantTiers(
  files: HfInspectFile[],
  bestForGpu: HfInspectFile | undefined,
  selectedFilename: string,
  locale: Locale,
): Array<{ file: HfInspectFile; role: string; tone: 'emerald' | 'sky' | 'indigo' | 'muted' }> {
  if (files.length <= 4) {
    return files.map((file) => ({
      file,
      role: file.filename === bestForGpu?.filename ? txFor(locale, 'Recommended', '推荐') : '',
      tone: file.filename === bestForGpu?.filename ? 'emerald' : 'muted',
    }));
  }
  const bySize = [...files].sort((a, b) => a.bytes - b.bytes);
  const balanced = bestForGpu || bySize[Math.floor(bySize.length / 2)];
  const compact =
    bySize.find((f) => f.filename !== balanced.filename && f.download_gib <= balanced.download_gib * 0.82 && /IQ3|Q3_K|IQ2|Q2_K/i.test(f.quant)) ||
    bySize.find((f) => f.filename !== balanced.filename && f.download_gib < balanced.download_gib * 0.85);
  const quality =
    [...bySize]
      .reverse()
      .find((f) => f.filename !== balanced.filename && f.download_gib >= balanced.download_gib * 1.15 && /Q6_K|Q8_0|Q5_K/i.test(f.quant)) ||
    bySize.find((f) => f.filename !== balanced.filename && f.download_gib > balanced.download_gib * 1.15);

  const picked: Array<{ file: HfInspectFile; role: string; tone: 'emerald' | 'sky' | 'indigo' | 'muted' }> = [];
  const seen = new Set<string>();
  const push = (file: HfInspectFile | undefined, role: string, tone: 'emerald' | 'sky' | 'indigo' | 'muted') => {
    if (!file || seen.has(file.filename)) return;
    seen.add(file.filename);
    picked.push({ file, role, tone });
  };
  push(compact, txFor(locale, 'Compact', '省显存'), 'sky');
  push(balanced, txFor(locale, 'Balanced', '均衡推荐'), 'emerald');
  push(quality, txFor(locale, 'High Quality', '高精度'), 'indigo');
  if (selectedFilename && !seen.has(selectedFilename)) {
    const cur = files.find((f) => f.filename === selectedFilename);
    push(cur, txFor(locale, 'Selected', '已选'), 'muted');
  }
  return picked;
}

interface LinkInspectPanelProps {
  row: DraftItem;
  idx: number;
  chosenTarget: RankedTarget | undefined;
  updateRow: (idx: number, updater: (prev: DraftItem) => DraftItem) => void;
  inspectInlineLink: (idx: number, rawInput?: string, mirrorOverride?: DraftItem['mirror']) => Promise<void>;
  buildRankedTargets: (row: DraftItem) => RankedTarget[];
}

export function LinkInspectPanel({
  row,
  idx,
  chosenTarget,
  updateRow,
  inspectInlineLink,
  buildRankedTargets,
}: LinkInspectPanelProps) {
  const { locale, tx, isZh } = useI18n();
  const [showAllFiles, setShowAllFiles] = useState(false);

  return (
    <div className="space-y-2.5">
      <div className="flex items-center gap-1.5">
        <input
          type="text"
          value={row.linkInput}
          onChange={(e) => {
            const val = e.target.value;
            updateRow(idx, (r) => ({ ...r, linkInput: val, inspectError: '' }));
          }}
          onPaste={(e) => {
            const pasted = e.clipboardData.getData('text').trim();
            if (pasted && isLikelyHfQuery(pasted) && pasted.includes('http')) {
              e.preventDefault();
              void inspectInlineLink(idx, pasted);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              void inspectInlineLink(idx);
            }
          }}
          placeholder={tx(
            'Paste Hugging Face / ModelScope model or Space URL, owner/repo, or Ollama tag',
            '粘贴 HF / 魔搭模型或 Space 链接、owner/repo 或 Ollama 标签',
          )}
          className="flex-1 rounded-lg border border-line-2 bg-surface px-3 py-2 font-mono text-[14px] text-ink outline-none placeholder:font-sans placeholder:text-ink-4 focus:border-ink"
        />
        <select
          value={row.mirror}
          onChange={(e) =>
            updateRow(idx, (r) => ({
              ...r,
              mirror: e.target.value as DraftItem['mirror'],
            }))
          }
          className="rounded-lg border border-line-2 bg-surface px-2 py-2 text-[14px] text-ink-2 outline-none focus:border-ink"
          aria-label={tx('Metadata source', '元数据来源')}
          title={tx(
            'Metadata route: Auto tries direct first with mirror fallback; pick China Mirror if Hugging Face is slow.',
            '模型元数据获取线路：自动源优先直连并支持镜像回退，国内网络访问慢时可切国内镜像',
          )}
        >
          <option value="auto">{tx('Auto', '自动源')}</option>
          <option value="mirror">{tx('CN Mirror', '国内镜像')}</option>
          <option value="official">{tx('Official', '官方源')}</option>
        </select>
        <button
          type="button"
          disabled={row.inspecting || !row.linkInput.trim()}
          onClick={() => void inspectInlineLink(idx)}
          className="inline-flex shrink-0 items-center gap-1 rounded-lg solid px-3 py-2 text-[14px] font-medium transition disabled:opacity-40"
        >
          {row.inspecting && <HugeiconsIcon icon={Loading03Icon} className="h-3.5 w-3.5 animate-spin" />}
          {tx('Inspect', '解析')}
        </button>
      </div>

      {!row.inspected && !row.inspecting && (
        <div className="flex flex-wrap items-center gap-1.5 text-[14px] text-ink-3">
          <span>{tx('Quick fill:', '快捷填入：')}</span>
          {[
            { label: 'Lakonik/pi-H3 (Space)', value: 'https://huggingface.co/spaces/Lakonik/pi-H3' },
            { label: 'Qwen2.5-7B-GGUF', value: 'Qwen/Qwen2.5-7B-Instruct-GGUF' },
          ].map((item) => (
            <button
              key={item.value}
              type="button"
              onClick={() => void inspectInlineLink(idx, item.value)}
              className="rounded bg-surface px-1.5 py-0.5 font-mono text-[14px] text-ink-2 ring-1 ring-line hover:ring-ink"
            >
              {item.label}
            </button>
          ))}
          <span className="w-full text-[14px] text-ink-4">
            {tx(
              'Already have a local .gguf weight file? Switch to the "Local GGUF" tab above to import directly.',
              '已有本机 .gguf 权重？直接切换上方「本地 GGUF」页签免下载导入。',
            )}
          </span>
        </div>
      )}

      {row.inspectError && (
        <div className="rounded-lg border border-err-line bg-err-soft px-3 py-2 text-[14px] text-err">
          {row.inspectError}
        </div>
      )}

      {row.inspected && row.inspected.kind === 'space' && (
        <div className="rounded-lg border border-line bg-surface p-3 space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[14px]">
            <span className="truncate font-semibold text-ink">
              {row.inspected.title || row.inspected.space_id}
            </span>
            <span className="shrink-0 rounded solid px-1.5 py-0.5 font-mono text-[14px] font-medium">
              {row.inspected.sdk || 'space'}
            </span>
          </div>
          <p className="text-[14px] text-ink-3">
            {row.inspected.description || tx('Deploys to Radeon Cloud 48GB and bridges to localhost automatically.', '部署至 Radeon Cloud 48GB 并通过本地回环桥接访问。')}
          </p>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[14px] text-ink-4">
            <span>spaces/{row.inspected.space_id}</span>
            {row.inspected.preset_id && (
              <span className="rounded bg-ok-soft px-1.5 py-0.5 font-sans font-medium text-ok">
                {tx('Optimized Recipe', '已匹配优化配方')}
              </span>
            )}
          </div>
        </div>
      )}

      {row.inspected && row.inspected.kind === 'image_model' && (
        <div className="rounded-lg border border-line bg-surface p-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2 text-[14px]">
            <span className="truncate font-mono font-semibold text-ink">
              {row.inspected.repository}
            </span>
            <div className="flex shrink-0 items-center gap-1.5">
              {row.inspected.download_gib ? (
                <span className="rounded bg-surface-3 px-1.5 py-0.5 font-mono text-[14px] text-ink-2">
                  {row.inspected.download_gib}G
                </span>
              ) : null}
              <span className="rounded solid px-1.5 py-0.5 font-mono text-[14px] font-medium">
                {row.inspected.pipeline_tag || 'text-to-image'}
              </span>
            </div>
          </div>
          <p className="text-[14px] leading-relaxed text-ink-2">
            {row.inspected.description}
          </p>
          <div className="space-y-1">
            <div className="text-[14px] font-medium text-ink-3">{tx('Deployment Mode', '部署方式')}</div>
            <div className="max-h-36 space-y-1 overflow-y-auto pr-0.5">
              {(row.inspected.linked_spaces || []).map((sp) => {
                const val =
                  row.inspected?.preset_id && sp.space_id === row.inspected.recommended_space
                    ? row.inspected.preset_id
                    : `space:${sp.space_id}`;
                const picked = row.selectedImageDeploy === val;
                return (
                  <button
                    key={sp.space_id}
                    type="button"
                    onClick={() =>
                      updateRow(idx, (r) => ({
                        ...r,
                        selectedImageDeploy: val,
                        machine: 'radeon',
                        devices: [],
                      }))
                    }
                    className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left text-[14px] transition ${
                      picked
                        ? 'border-ink bg-surface-2'
                        : 'border-transparent hover:bg-surface-2'
                    }`}
                  >
                    <span className="flex items-center gap-2 min-w-0">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[14px] font-medium ${
                          sp.official
                            ? 'bg-ok-soft text-ok'
                            : 'bg-line text-ink-2'
                        }`}
                      >
                        {sp.official ? tx('Official Space', '官方 Space') : tx('Linked Space', '关联 Space')}
                      </span>
                      <span className="truncate font-mono text-[14px] text-ink-2">
                        {sp.space_id}
                      </span>
                    </span>
                    {picked && <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 shrink-0 text-ink" />}
                  </button>
                );
              })}
              {(row.inspected.has_model_index || !(row.inspected.linked_spaces || []).length) && (
                <button
                  type="button"
                  onClick={() =>
                    updateRow(idx, (r) => ({
                      ...r,
                      selectedImageDeploy: `hf-image:${row.inspected!.repository}`,
                      machine: 'radeon',
                      devices: [],
                    }))
                  }
                  className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left text-[14px] transition ${
                    row.selectedImageDeploy === `hf-image:${row.inspected.repository}`
                      ? 'border-ink bg-surface-2'
                      : 'border-transparent hover:bg-surface-2'
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <span className="rounded bg-line px-1.5 py-0.5 text-[14px] font-medium text-ink-2">
                      Diffusers WebUI
                    </span>
                    <span className="truncate font-mono text-[14px] text-ink-2">
                      {tx('Auto-generated Gradio image UI', '自动生成 Gradio 生图界面')}
                    </span>
                  </span>
                  {row.selectedImageDeploy === `hf-image:${row.inspected.repository}` && (
                    <HugeiconsIcon icon={Tick02Icon} className="h-3.5 w-3.5 shrink-0 text-ink" />
                  )}
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {row.inspected && row.inspected.kind !== 'space' && row.inspected.kind !== 'image_model' && (
        <div className="rounded-lg border border-line bg-surface p-2.5 space-y-2">
          {row.inspected.resolved_from && (
            <div className="rounded-lg border border-ok-line bg-ok-soft/70 px-2.5 py-1.5 text-[14px] text-ok space-y-1">
              <div>
                {isZh ? (
                  <>
                    原仓库 <span className="font-mono font-medium">{row.inspected.resolved_from}</span> 不含 GGUF，已自动匹配{''}
                    <span className="font-mono font-medium">{row.inspected.repository}</span>
                  </>
                ) : (
                  <>
                    No GGUF in <span className="font-mono font-medium">{row.inspected.resolved_from}</span>; auto-matched{''}
                    <span className="font-mono font-medium">{row.inspected.repository}</span>
                  </>
                )}
              </div>
              {(row.inspected.companion_repos?.length || 0) > 1 && (
                <div className="flex flex-wrap items-center gap-1">
                  <span className="text-ok">{tx('Switch GGUF repo:', '切换 GGUF 源：')}</span>
                  {row.inspected.companion_repos!.map((comp) => (
                    <button
                      key={`${comp.source_platform}:${comp.repository}`}
                      type="button"
                      onClick={() => void inspectInlineLink(idx, comp.url)}
                      className={`rounded px-1.5 py-0.5 font-mono text-[14px] transition ${
                        comp.repository === row.inspected?.repository
                          ? 'bg-ok text-white'
                          : 'bg-surface text-ok ring-1 ring-ok-line hover:ring-ok'
                      }`}
                    >
                      {comp.repository}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
          <div className="flex items-center justify-between gap-2 text-[14px]">
            <span className="truncate font-mono font-medium text-ink">
              {row.inspected.repository}
            </span>
            <div className="flex shrink-0 items-center gap-1.5">
              {chosenTarget && chosenTarget.vram > 0 && (() => {
                const bestQ = pickBestQuantForVram(row.inspected!.files, chosenTarget.vram, chosenTarget.id);
                if (!bestQ || bestQ.filename === row.selectedHfFile) return null;
                return (
                  <button
                    type="button"
                    onClick={() =>
                      updateRow(idx, (r) => ({
                        ...r,
                        selectedHfFile: bestQ.filename,
                        context: Math.min(
                          32768,
                          recommendContextForGpu(
                            bestQ.download_gib,
                            bestQ.params,
                            chosenTarget.vram,
                            row.inspected?.max_context || 131072,
                          ),
                        ),
                      }))
                    }
                    className="inline-flex items-center gap-1 rounded bg-ok-soft px-1.5 py-0.5 text-[14px] font-medium text-ok ring-1 ring-ok-line hover:bg-ok-soft"
                  >
                    <HugeiconsIcon icon={MagicWand02Icon} className="h-2.5 w-2.5" />
                    {tx(`Recommend ${bestQ.quant}`, `推荐 ${bestQ.quant}`)}
                  </button>
                );
              })()}
              <span className="font-mono text-[14px] text-ink-3">
                {tx(`${row.inspected.files.length} quants`, `${row.inspected.files.length} 个版本`)} · {row.inspected.metadata_source}
              </span>
            </div>
          </div>
          {(() => {
            const allFiles = row.inspected!.files;
            const bestForGpu =
              chosenTarget && chosenTarget.vram > 0
                ? pickBestQuantForVram(allFiles, chosenTarget.vram, chosenTarget.id)
                : undefined;
            const hasMany = allFiles.length > 4;
            const curated = curateQuantTiers(allFiles, bestForGpu, row.selectedHfFile, locale);
            const displayItems =
              hasMany && !showAllFiles
                ? curated
                : allFiles.map((file) => ({
                    file,
                    role: file.filename === bestForGpu?.filename ? tx('Recommended', '推荐') : '',
                    tone: (file.filename === bestForGpu?.filename ? 'emerald' : 'muted') as 'emerald' | 'sky' | 'indigo' | 'muted',
                  }));
            return (
              <div className="space-y-1.5">
                <div className={`${showAllFiles ? 'max-h-48 overflow-y-auto pr-0.5' : ''} space-y-1`}>
                  {displayItems.map(({ file: f, role, tone }) => {
                    const picked = row.selectedHfFile === f.filename;
                    const roleCls =
                      tone === 'emerald'
                        ? 'bg-ok-soft text-ok'
                        : tone === 'sky'
                          ? 'bg-info-soft text-info'
                          : tone === 'indigo'
                            ? 'bg-info-soft text-info'
                            : 'bg-line text-ink-2';
                    return (
                      <button
                        key={f.filename}
                        type="button"
                        onClick={() =>
                          updateRow(idx, (r) => {
                            const draft = { ...r, selectedHfFile: f.filename };
                            const ranked = buildRankedTargets(draft);
                            if (ranked[0] && !ranked.find((t) => t.id === draft.machine && t.fitsVram)) {
                              draft.machine = ranked[0].id;
                            }
                            return draft;
                          })
                        }
                        className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left text-[14px] transition ${
                          picked
                            ? 'border-ink bg-surface-2'
                            : 'border-transparent hover:bg-surface-2'
                        }`}
                      >
                        <span className="flex min-w-0 items-center gap-1.5">
                          {role && (
                            <span className={`shrink-0 rounded px-1.5 py-0.5 text-[14px] font-medium ${roleCls}`}>
                              {role}
                            </span>
                          )}
                          <span
                            className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[14px] font-medium ${
                              picked ? 'solid' : 'bg-line text-ink-2'
                            }`}
                          >
                            {f.quant}
                          </span>
                          {f.shard_count && f.shard_count > 1 && (
                            <span className="shrink-0 rounded bg-info-soft px-1 py-0.5 text-[14px] font-medium text-info">
                              {tx(`${f.shard_count} shards`, `${f.shard_count}分片`)}
                            </span>
                          )}
                          <span className="truncate font-mono text-[14px] text-ink-3">
                            {f.filename}
                          </span>
                        </span>
                        <span className="shrink-0 pl-2 font-mono text-[14px] font-medium text-ink-2">
                          {f.download_gib}G
                        </span>
                      </button>
                    );
                  })}
                </div>
                {hasMany && (
                  <button
                    type="button"
                    onClick={() => setShowAllFiles((v) => !v)}
                    className="inline-flex items-center gap-1 pt-0.5 text-[14px] font-medium text-ink-3 hover:text-ink"
                  >
                    {showAllFiles ? <HugeiconsIcon icon={ArrowDown01Icon} className="h-3 w-3" /> : <HugeiconsIcon icon={ArrowRight01Icon} className="h-3 w-3" />}
                    {showAllFiles
                      ? tx('Show top 3 picks', '收起为精选 3 档')
                      : tx(`Show all ${allFiles.length} quants`, `展开全部 ${allFiles.length} 个量化版本`)}
                  </button>
                )}
              </div>
            );
          })()}
        </div>
      )}
    </div>
  );
}
