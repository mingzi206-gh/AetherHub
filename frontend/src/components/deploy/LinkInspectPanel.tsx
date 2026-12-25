import { useState } from 'react';
import { Check, ChevronDown, ChevronRight, Loader2, Wand2 } from 'lucide-react';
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
          className="flex-1 rounded-lg border border-[#DCDFE5] bg-white px-3 py-2 font-mono text-[12px] text-[#111113] outline-none placeholder:font-sans placeholder:text-[#9CA0AB] focus:border-[#111113]"
        />
        <select
          value={row.mirror}
          onChange={(e) =>
            updateRow(idx, (r) => ({
              ...r,
              mirror: e.target.value as DraftItem['mirror'],
            }))
          }
          className="rounded-lg border border-[#DCDFE5] bg-white px-2 py-2 text-[12px] text-[#3F434D] outline-none focus:border-[#111113]"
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
          className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-[#111113] px-3 py-2 text-[12px] font-medium text-white transition hover:bg-neutral-800 disabled:opacity-40"
        >
          {row.inspecting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
          {tx('Inspect', '解析')}
        </button>
      </div>

      {!row.inspected && !row.inspecting && (
        <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-[#646873]">
          <span>{tx('Quick fill:', '快捷填入：')}</span>
          {[
            { label: 'Lakonik/pi-H3 (Space)', value: 'https://huggingface.co/spaces/Lakonik/pi-H3' },
            { label: 'Qwen2.5-7B-GGUF', value: 'Qwen/Qwen2.5-7B-Instruct-GGUF' },
          ].map((item) => (
            <button
              key={item.value}
              type="button"
              onClick={() => void inspectInlineLink(idx, item.value)}
              className="rounded bg-white px-1.5 py-0.5 font-mono text-[10.5px] text-[#3F434D] ring-1 ring-[#E2E5EA] hover:ring-[#111113]"
            >
              {item.label}
            </button>
          ))}
          <span className="w-full text-[10.5px] text-[#8A8F98]">
            {tx(
              'Already have a local .gguf weight file? Switch to the "Local GGUF" tab above to import directly.',
              '已有本机 .gguf 权重？直接切换上方「本地 GGUF」页签免下载导入。',
            )}
          </span>
        </div>
      )}

      {row.inspectError && (
        <div className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-[12px] text-rose-700">
          {row.inspectError}
        </div>
      )}

      {row.inspected && row.inspected.kind === 'space' && (
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3 space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[12px]">
            <span className="truncate font-semibold text-[#111113]">
              {row.inspected.title || row.inspected.space_id}
            </span>
            <span className="shrink-0 rounded bg-[#111113] px-1.5 py-0.5 font-mono text-[10px] font-medium text-white uppercase">
              {row.inspected.sdk || 'space'}
            </span>
          </div>
          <p className="text-[11.5px] text-[#646873]">
            {row.inspected.description || tx('Deploys to Radeon Cloud 48GB and bridges to localhost automatically.', '部署至 Radeon Cloud 48GB 并通过本地回环桥接访问。')}
          </p>
          <div className="flex flex-wrap items-center gap-2 font-mono text-[10.5px] text-[#8A8F98]">
            <span>spaces/{row.inspected.space_id}</span>
            {row.inspected.preset_id && (
              <span className="rounded bg-emerald-50 px-1.5 py-0.5 font-sans font-medium text-emerald-700">
                {tx('Optimized Recipe', '已匹配优化配方')}
              </span>
            )}
          </div>
        </div>
      )}

      {row.inspected && row.inspected.kind === 'image_model' && (
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-3 space-y-2.5">
          <div className="flex items-center justify-between gap-2 text-[12px]">
            <span className="truncate font-mono font-semibold text-[#111113]">
              {row.inspected.repository}
            </span>
            <div className="flex shrink-0 items-center gap-1.5">
              {row.inspected.download_gib ? (
                <span className="rounded bg-[#F4F5F7] px-1.5 py-0.5 font-mono text-[10.5px] text-[#3F434D]">
                  {row.inspected.download_gib}G
                </span>
              ) : null}
              <span className="rounded bg-[#111113] px-1.5 py-0.5 font-mono text-[10px] font-medium text-white">
                {row.inspected.pipeline_tag || 'text-to-image'}
              </span>
            </div>
          </div>
          <p className="text-[11.5px] leading-relaxed text-[#4A4E5A]">
            {row.inspected.description}
          </p>
          <div className="space-y-1">
            <div className="text-[11px] font-medium text-[#646873]">{tx('Deployment Mode', '部署方式')}</div>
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
                    className={`flex w-full items-center justify-between rounded-md border px-2.5 py-1.5 text-left text-[12px] transition ${
                      picked
                        ? 'border-[#111113] bg-[#FAFAFA]'
                        : 'border-transparent hover:bg-[#FAFAFA]'
                    }`}
                  >
                    <span className="flex items-center gap-2 min-w-0">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10.5px] font-medium ${
                          sp.official
                            ? 'bg-emerald-50 text-emerald-700'
                            : 'bg-[#F0F1F4] text-[#3F434D]'
                        }`}
                      >
                        {sp.official ? tx('Official Space', '官方 Space') : tx('Linked Space', '关联 Space')}
                      </span>
                      <span className="truncate font-mono text-[11.5px] text-[#3F434D]">
                        {sp.space_id}
                      </span>
                    </span>
                    {picked && <Check className="h-3.5 w-3.5 shrink-0 text-[#111113]" />}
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
                  className={`flex w-full items-center justify-between rounded-md border px-2.5 py-1.5 text-left text-[12px] transition ${
                    row.selectedImageDeploy === `hf-image:${row.inspected.repository}`
                      ? 'border-[#111113] bg-[#FAFAFA]'
                      : 'border-transparent hover:bg-[#FAFAFA]'
                  }`}
                >
                  <span className="flex items-center gap-2 min-w-0">
                    <span className="rounded bg-[#F0F1F4] px-1.5 py-0.5 text-[10.5px] font-medium text-[#3F434D]">
                      Diffusers WebUI
                    </span>
                    <span className="truncate font-mono text-[11.5px] text-[#3F434D]">
                      {tx('Auto-generated Gradio image UI', '自动生成 Gradio 生图界面')}
                    </span>
                  </span>
                  {row.selectedImageDeploy === `hf-image:${row.inspected.repository}` && (
                    <Check className="h-3.5 w-3.5 shrink-0 text-[#111113]" />
                  )}
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {row.inspected && row.inspected.kind !== 'space' && row.inspected.kind !== 'image_model' && (
        <div className="rounded-lg border border-[#E2E5EA] bg-white p-2.5 space-y-2">
          {row.inspected.resolved_from && (
            <div className="rounded-md border border-emerald-200 bg-emerald-50/70 px-2.5 py-1.5 text-[11px] text-emerald-800 space-y-1">
              <div>
                {isZh ? (
                  <>
                    原仓库 <span className="font-mono font-medium">{row.inspected.resolved_from}</span> 不含 GGUF，已自动匹配{' '}
                    <span className="font-mono font-medium">{row.inspected.repository}</span>
                  </>
                ) : (
                  <>
                    No GGUF in <span className="font-mono font-medium">{row.inspected.resolved_from}</span>; auto-matched{' '}
                    <span className="font-mono font-medium">{row.inspected.repository}</span>
                  </>
                )}
              </div>
              {(row.inspected.companion_repos?.length || 0) > 1 && (
                <div className="flex flex-wrap items-center gap-1">
                  <span className="text-emerald-700">{tx('Switch GGUF repo:', '切换 GGUF 源：')}</span>
                  {row.inspected.companion_repos!.map((comp) => (
                    <button
                      key={`${comp.source_platform}:${comp.repository}`}
                      type="button"
                      onClick={() => void inspectInlineLink(idx, comp.url)}
                      className={`rounded px-1.5 py-0.5 font-mono text-[10px] transition ${
                        comp.repository === row.inspected?.repository
                          ? 'bg-emerald-700 text-white'
                          : 'bg-white text-emerald-800 ring-1 ring-emerald-200 hover:ring-emerald-500'
                      }`}
                    >
                      {comp.repository}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}
          <div className="flex items-center justify-between gap-2 text-[11.5px]">
            <span className="truncate font-mono font-medium text-[#111113]">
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
                    className="inline-flex items-center gap-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[10.5px] font-medium text-emerald-700 ring-1 ring-emerald-200 hover:bg-emerald-100"
                  >
                    <Wand2 className="h-2.5 w-2.5" />
                    {tx(`Recommend ${bestQ.quant}`, `推荐 ${bestQ.quant}`)}
                  </button>
                );
              })()}
              <span className="font-mono text-[10.5px] text-[#646873]">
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
                        ? 'bg-emerald-50 text-emerald-700'
                        : tone === 'sky'
                          ? 'bg-sky-50 text-sky-700'
                          : tone === 'indigo'
                            ? 'bg-indigo-50 text-indigo-700'
                            : 'bg-[#F0F1F4] text-[#4A4E5A]';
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
                        className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left text-[12px] transition ${
                          picked
                            ? 'border-[#111113] bg-[#FAFAFA]'
                            : 'border-transparent hover:bg-[#FAFAFA]'
                        }`}
                      >
                        <span className="flex min-w-0 items-center gap-1.5">
                          {role && (
                            <span className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${roleCls}`}>
                              {role}
                            </span>
                          )}
                          <span
                            className={`shrink-0 rounded px-1.5 py-0.5 font-mono text-[10.5px] font-medium ${
                              picked ? 'bg-[#111113] text-white' : 'bg-[#F0F1F4] text-[#3F434D]'
                            }`}
                          >
                            {f.quant}
                          </span>
                          {f.shard_count && f.shard_count > 1 && (
                            <span className="shrink-0 rounded bg-blue-50 px-1 py-0.5 text-[10px] font-medium text-blue-700">
                              {tx(`${f.shard_count} shards`, `${f.shard_count}分片`)}
                            </span>
                          )}
                          <span className="truncate font-mono text-[11px] text-[#646873]">
                            {f.filename}
                          </span>
                        </span>
                        <span className="shrink-0 pl-2 font-mono text-[11px] font-medium text-[#3F434D]">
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
                    className="inline-flex items-center gap-1 pt-0.5 text-[11px] font-medium text-[#646873] hover:text-[#111113]"
                  >
                    {showAllFiles ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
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
