import { useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { ArrowDown01Icon, ArrowRight01Icon, CpuIcon, HardDriveIcon, LinkSquare01Icon, SparklesIcon, Tick02Icon } from '@hugeicons/core-free-icons';
import type { PlacementAssessment, SshMachine } from '../../types';
import { openExternalUrl } from '../../lib/api';
import { useI18n } from '../../lib/i18n';
import {
  type DraftItem,
  type RankedTarget,
  pickBestQuantForVram,
  recommendContextForGpu,
} from './types';

interface ComputeTargetStepProps {
  row: DraftItem;
  idx: number;
  rankedTargets: RankedTarget[];
  localEngineReady: boolean;
  sshMachines: SshMachine[];
  sshMachine: SshMachine | undefined;
  isPlanActive?: boolean;
  planSummaryNote?: string;
  canRace?: boolean;
  placement?: PlacementAssessment | null;
  swapTargetTitle?: string;
  onOpenCompute?: () => void;
  updateRow: (idx: number, updater: (prev: DraftItem) => DraftItem) => void;
}

export function ComputeTargetStep({
  row,
  idx,
  rankedTargets,
  localEngineReady,
  sshMachines,
  sshMachine,
  isPlanActive,
  planSummaryNote,
  canRace = false,
  placement = null,
  swapTargetTitle = '',
  onOpenCompute,
  updateRow,
}: ComputeTargetStepProps) {
  const { tx, isZh } = useI18n();
  const [showUnavailable, setShowUnavailable] = useState(false);

  const isPrimary = (t: RankedTarget) => t.fitsVram && t.loggedIn && (t.kind !== 'local' || localEngineReady);
  const availableTargets = rankedTargets.filter((t) => isPrimary(t));
  const unavailableTargets = rankedTargets.filter((t) => !isPrimary(t));
  const unloggedCount = unavailableTargets.filter((t) => t.kind === 'cloud' && !t.loggedIn).length;
  const forceShowUnavailable =
    availableTargets.length === 0 || unavailableTargets.some((t) => t.id === row.machine);

  const raceMode = Boolean(canRace && row.raceEnabled);
  const raceSelected = row.raceMachines || [];

  const toggleRaceTarget = (t: RankedTarget) => {
    updateRow(idx, (r) => {
      const cur = r.raceMachines || [];
      const exists = cur.includes(t.id);
      const next = exists ? cur.filter((id) => id !== t.id) : cur.length < 6 ? [...cur, t.id] : cur;
      return {
        ...r,
        raceEnabled: true,
        raceMachines: next,
        machine: next[0] || r.machine,
        userTouched: true,
      };
    });
  };

  const enableRaceMode = () => {
    const autoPicks = availableTargets.slice(0, 3).map((t) => t.id);
    const fallbackPicks = autoPicks.length >= 2 ? autoPicks : rankedTargets.filter((t) => t.fitsVram).slice(0, 3).map((t) => t.id);
    updateRow(idx, (r) => ({
      ...r,
      raceEnabled: true,
      raceMachines: (r.raceMachines && r.raceMachines.length >= 2) ? r.raceMachines : fallbackPicks,
      raceWinOn: r.raceWinOn || 'gpu_acquired',
      userTouched: true,
    }));
  };

  const handleSelectTarget = (t: RankedTarget) => {
    updateRow(idx, (r) => {
      const ssh = sshMachines.find((m) => m.id === t.id);
      const next: DraftItem = {
        ...r,
        machine: t.id,
        userTouched: true,
        devices: ssh?.devices[0] ? [ssh.devices[0].uuid] : [],
      };
      if (r.sourceMode === 'link' && r.inspected?.files?.length && t.vram > 0) {
        const curFile = r.inspected.files.find((f) => f.filename === r.selectedHfFile);
        const bestForTarget = pickBestQuantForVram(r.inspected.files, t.vram, t.id);
        if (bestForTarget && (!curFile || curFile.min_vram_gib > t.vram)) {
          next.selectedHfFile = bestForTarget.filename;
          next.context = Math.min(
            32768,
            recommendContextForGpu(
              bestForTarget.download_gib,
              bestForTarget.params,
              t.vram,
              r.inspected.max_context || 131072,
            ),
          );
        } else if (curFile) {
          next.context = Math.min(
            r.context,
            recommendContextForGpu(
              curFile.download_gib,
              curFile.params,
              t.vram,
              r.inspected.max_context || 131072,
            ),
          );
        }
      }
      return next;
    });
  };

  const renderTargetCard = (t: RankedTarget, isBest: boolean, dimmed: boolean) => {
    const selected = raceMode ? raceSelected.includes(t.id) : row.machine === t.id;
    const usedPct =
      t.vram > 0 && t.vramUsedGib != null
        ? Math.min(100, Math.round((t.vramUsedGib / t.vram) * 100))
        : null;

    return (
      <button
        key={t.id}
        type="button"
        onClick={() => (raceMode ? toggleRaceTarget(t) : handleSelectTarget(t))}
        className={`flex w-full flex-col rounded-lg border px-3 py-2.5 text-left transition ${
          selected
            ? 'border-ink bg-surface ring-1 ring-ink/5'
            : dimmed
              ? 'border-line bg-surface-2 opacity-75 hover:opacity-100'
              : 'border-line bg-surface hover:border-line-2'
        }`}
      >
        <div className="flex w-full flex-wrap items-center justify-between gap-2">
          <div className="flex min-w-0 items-center gap-2">
            <span
              className={`flex h-4 w-4 shrink-0 items-center justify-center border ${
                raceMode ? 'rounded' : 'rounded-full'
              } ${
                selected ? 'border-ink solid' : 'border-line-2 bg-surface'
              }`}
            >
              {selected && <HugeiconsIcon icon={Tick02Icon} className="h-2.5 w-2.5" strokeWidth={3} />}
            </span>
            <div className="flex min-w-0 items-center gap-1.5 text-[14px] font-medium text-ink">
              {t.kind === 'local' ? (
                <HugeiconsIcon icon={CpuIcon} className="h-3.5 w-3.5 shrink-0 text-ok" />
              ) : t.kind === 'ssh' ? (
                <HugeiconsIcon icon={HardDriveIcon} className="h-3.5 w-3.5 shrink-0 text-ink-3" />
              ) : (
                <HugeiconsIcon icon={SparklesIcon} className="h-3.5 w-3.5 shrink-0 text-ink-3" />
              )}
              <span className="truncate">{t.name}</span>
              {isBest && (
                <span className="shrink-0 rounded solid px-1.5 py-0.5 text-[14px] font-medium leading-none">
                  {tx('Best', '推荐')}
                </span>
              )}
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            {t.vram > 0 && (
              <span className="font-mono text-[14px] font-medium text-ink-2 tabular-nums">{t.vram}G</span>
            )}
            {t.kind === 'cloud' && !t.loggedIn && onOpenCompute && (
              <span
                role="button"
                tabIndex={0}
                onClick={(e) => {
                  e.stopPropagation();
                  onOpenCompute();
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === '') {
                    e.stopPropagation();
                    onOpenCompute();
                  }
                }}
                className="rounded-lg border border-line-2 bg-surface px-2 py-0.5 text-[14px] font-medium text-ink hover:border-ink"
              >
                {tx('Sign In', '去登录')}
              </span>
            )}
            {t.kind === 'local' && !localEngineReady && onOpenCompute && (
              <span
                role="button"
                tabIndex={0}
                onClick={(e) => {
                  e.stopPropagation();
                  onOpenCompute();
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === '') {
                    e.stopPropagation();
                    onOpenCompute();
                  }
                }}
                className="rounded-lg border border-line-2 bg-surface px-2 py-0.5 text-[14px] font-medium text-ink hover:border-ink"
              >
                {tx('Setup', '去配置')}
              </span>
            )}
            {t.kind === 'cloud' && t.loggedIn && t.needsManualStart && t.startUrl && (
              <span
                role="button"
                tabIndex={0}
                onClick={(e) => {
                  e.stopPropagation();
                  openExternalUrl(t.startUrl!);
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === '') {
                    e.stopPropagation();
                    openExternalUrl(t.startUrl!);
                  }
                }}
                className="inline-flex items-center gap-0.5 rounded-lg border border-warn-line bg-warn-soft px-1.5 py-0.5 text-[14px] font-medium text-warn hover:bg-warn-soft"
                title={tx('This platform requires a one-time manual start or verification click; open its console to boot and AetherHub will auto-detect and resume.', '平台开机需人工点击或过一次验证；打开控制台启动后 AetherHub 会自动检测并续接')}
              >
                {tx('Launch', '去开机')}
                <HugeiconsIcon icon={LinkSquare01Icon} className="h-2.5 w-2.5" />
              </span>
            )}
            <span
              className={`rounded-full px-2 py-0.5 text-[14px] font-medium ${
                t.statusTone === 'ok'
                  ? 'bg-ok-soft text-ok'
                  : t.statusTone === 'warn'
                    ? 'bg-warn-soft text-warn'
                    : t.statusTone === 'err'
                      ? 'bg-err-soft text-err'
                      : 'bg-line text-ink-3'
              }`}
            >
              {t.statusText}
            </span>
          </div>
        </div>

        {/* Clean secondary metadata strip (keeps row 1 titles 100% readable) */}
        {(t.costBadge || t.metaHint || t.reason) && (
          <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 pl-6 text-[14px]">
            {t.costBadge && (
              <span
                className={`rounded px-1.5 py-0.5 text-[14px] font-medium leading-none ${
                  t.costTone === 'paid'
                    ? 'bg-warn-soft text-warn ring-1 ring-warn-line/80'
                    : 'bg-ok-soft text-ok'
                }`}
              >
                {t.costBadge}
              </span>
            )}
            {t.metaHint && (
              <span
                className={`font-mono text-[14px] ${
                  t.metaTone === 'warn'
                    ? 'text-warn'
                    : t.metaTone === 'ok'
                      ? 'text-ok'
                      : 'text-ink-4'
                }`}
              >
                {t.metaHint}
              </span>
            )}
            {t.reason && (
              <span className={t.statusTone === 'err' ? 'text-err' : 'text-ink-4'}>
                {t.metaHint ? `· ${t.reason}` : t.reason}
              </span>
            )}
          </div>
        )}

        {/* Live VRAM progress indicator on selected card */}
        {selected && t.fitsVram && usedPct !== null && t.vramUsedGib != null && (
          <div className="mt-2 flex w-full items-center gap-2 pl-6">
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-line">
              <div
                className={`h-full rounded-full transition-all duration-200 ${
                  t.tightVram ? 'bg-warn' : 'bg-ok'
                }`}
                style={{ width: `${usedPct}%` }}
              />
            </div>
            <span className="shrink-0 font-mono text-[14px] text-ink-3 tabular-nums">
              {tx(`~${t.vramUsedGib.toFixed(1)}/${t.vram}G (${usedPct}%)`, `约占 ${t.vramUsedGib.toFixed(1)}/${t.vram}G (${usedPct}%)`)}
            </span>
          </div>
        )}
        {selected && t.needsManualStart && (
          <div className="mt-1.5 pl-6 text-[14px] text-warn">
            {tx(
              'Clicking Deploy will open the platform console automatically. Click Start and pass any check once — AetherHub will detect readiness and finish deployment.',
              '点击「立即部署」后将自动弹出该平台开机页，你只需点一下启动并完成验证，本机自动检测就绪并接管后续部署。',
            )}
          </div>
        )}
      </button>
    );
  };

  return (
    <div className="space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-[14px] font-semibold text-ink">{tx('3. Compute Node', '3. 选择算力节点')}</span>
        {canRace && !swapTargetTitle ? (
          <div className="inline-flex rounded-lg border border-line-2 bg-surface-2 p-0.5 text-[12px]">
            <button
              type="button"
              onClick={() => updateRow(idx, (r) => ({ ...r, raceEnabled: false }))}
              className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                !raceMode ? 'solid' : 'text-ink-3 hover:text-ink'
              }`}
            >
              {tx('Single Node', '单卡部署')}
            </button>
            <button
              type="button"
              onClick={enableRaceMode}
              className={`rounded-md px-2.5 py-0.5 font-medium transition ${
                raceMode ? 'solid' : 'text-ink-3 hover:text-ink'
              }`}
            >
              {tx('Multi-GPU Race', '多卡并发竞速')}
            </button>
          </div>
        ) : isPlanActive && planSummaryNote ? (
          <span className="inline-flex items-center gap-1 rounded-lg bg-ok-soft px-2 py-0.5 text-[12px] font-medium text-ok">
            <HugeiconsIcon icon={Tick02Icon} className="h-3 w-3" />
            {planSummaryNote}
          </span>
        ) : (
          <span className="text-[12px] text-ink-4">{tx('Free available nodes first', '优先免费可用节点')}</span>
        )}
      </div>

      {swapTargetTitle && (
        <div className="rounded-lg border border-ok-line bg-ok-soft/60 px-3 py-2 text-[12.5px] text-ok">
          {tx(
            `Warm Swap target: will unload "${swapTargetTitle}" while keeping its GPU alive, then load the new model immediately.`,
            `原地换模：将卸载「${swapTargetTitle}」释放显存并保留当前热卡不关机，几秒直接加载新模型。`,
          )}
        </div>
      )}

      {raceMode && (
        <div className="space-y-2 rounded-lg border border-line bg-surface-2 px-3 py-2.5 text-[12.5px]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-ink">
              {tx(
                `Pick 2–6 candidate nodes (${raceSelected.length} selected)`,
                `勾选 2 至 6 张候选卡同时抢（已选 ${raceSelected.length} 张）`,
              )}
            </span>
            <div className="inline-flex rounded-md border border-line-2 bg-surface p-0.5 text-[11.5px]">
              <button
                type="button"
                onClick={() => updateRow(idx, (r) => ({ ...r, raceWinOn: 'gpu_acquired' }))}
                className={`rounded px-2 py-0.5 font-medium transition ${
                  (row.raceWinOn || 'gpu_acquired') === 'gpu_acquired' ? 'solid' : 'text-ink-3 hover:text-ink'
                }`}
              >
                {tx('First GPU Wins (Saves Quota)', '先拿到卡就用谁（省算力）')}
              </button>
              <button
                type="button"
                onClick={() => updateRow(idx, (r) => ({ ...r, raceWinOn: 'service_ready' }))}
                className={`rounded px-2 py-0.5 font-medium transition ${
                  row.raceWinOn === 'service_ready' ? 'solid' : 'text-ink-3 hover:text-ink'
                }`}
              >
                {tx('First Ready Wins', '先跑通就用谁')}
              </button>
            </div>
          </div>
          <p className="text-[12px] text-ink-3">
            {tx(
              'Requests launch in parallel; once the first node wins, slower requests are automatically cancelled and any late cloud GPU is rolled back. If the winner fails to load, the next candidate takes over automatically.',
              '勾选的节点会同时发起抢卡申请，第一张胜出后立即停止其余候选并自动退回晚到云卡；若胜出节点加载失败，会自动切到下一候选节点。',
            )}
          </p>
        </div>
      )}

      {!raceMode && placement && placement.occupants.length > 0 && (
        <div className="space-y-2 rounded-lg border border-line bg-surface-2 px-3 py-2.5 text-[12.5px]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-medium text-ink">
              {tx(
                `Warm GPU occupied (${placement.occupants.map((o) => o.title).join(', ')})`,
                `当前热卡已运行「${placement.occupants.map((o) => o.title).join('、')}」`,
              )}
            </span>
            {placement.total_vram_gib > 0 && (
              <span className="font-mono text-[12px] text-ink-3">
                {tx(
                  `Used ~${placement.used_vram_gib.toFixed(1)}G / ${placement.total_vram_gib.toFixed(0)}G (Free ~${placement.free_vram_gib.toFixed(1)}G)`,
                  `已用 ~${placement.used_vram_gib.toFixed(1)}G / 共 ${placement.total_vram_gib.toFixed(0)}G（余 ~${placement.free_vram_gib.toFixed(1)}G）`,
                )}
              </span>
            )}
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <button
              type="button"
              disabled={!placement.can_cohost}
              onClick={() => updateRow(idx, (r) => ({ ...r, placementMode: 'cohost', replaceServices: undefined }))}
              className={`rounded-lg border px-2.5 py-2 text-left transition ${
                (row.placementMode || (placement.can_cohost ? 'cohost' : 'swap')) === 'cohost' && placement.can_cohost
                  ? 'border-ok bg-ok-soft/70 text-ink'
                  : 'border-line bg-surface text-ink-3 hover:border-line-2'
              } disabled:cursor-not-allowed disabled:opacity-45`}
            >
              <div className="text-[12.5px] font-medium text-ink">
                {tx('Co-host Alongside', '同卡加跑（多模型共存）')}
              </div>
              <div className="mt-0.5 text-[11.5px] text-ink-3">
                {placement.can_cohost
                  ? tx(
                      `Leaves ~${Math.max(0, placement.remaining_after_cohost_gib).toFixed(1)}G free; keeps existing model live.`,
                      `加载后预计仍余 ~${Math.max(0, placement.remaining_after_cohost_gib).toFixed(1)}G，独立端口不打断旧模型。`,
                    )
                  : tx('Not enough free VRAM or node is single-model.', '剩余显存不足或该平台仅支持单模型。')}
              </div>
            </button>
            <button
              type="button"
              disabled={!placement.can_swap}
              onClick={() =>
                updateRow(idx, (r) => ({
                  ...r,
                  placementMode: 'swap',
                  replaceServices: r.replaceServices?.length ? r.replaceServices : placement.occupants.map((o) => o.id),
                }))
              }
              className={`rounded-lg border px-2.5 py-2 text-left transition ${
                (row.placementMode || (placement.can_cohost ? 'cohost' : 'swap')) === 'swap' && placement.can_swap
                  ? 'border-ink bg-surface text-ink ring-1 ring-ink/10'
                  : 'border-line bg-surface text-ink-3 hover:border-line-2'
              } disabled:cursor-not-allowed disabled:opacity-45`}
            >
              <div className="text-[12.5px] font-medium text-ink">
                {tx('Warm Swap (Keep GPU)', '原地换模（保卡不重抢）')}
              </div>
              <div className="mt-0.5 text-[11.5px] text-ink-3">
                {placement.can_swap
                  ? tx(
                      'Unloads old model process, keeps warm GPU alive, loads new model immediately.',
                      '仅卸载旧模型释放显存，保留当前云卡不关机，直接加载新模型。',
                    )
                  : tx('Model exceeds total card VRAM.', '模型显存需求超过该卡总显存。')}
              </div>
            </button>
          </div>
        </div>
      )}

      {rankedTargets.length === 0 ? (
        <p className="rounded-lg border border-dashed border-line-2 bg-surface p-4 text-[14px] text-ink-3">
          {tx('No compatible compute nodes available for this model.', '暂无兼容该模型的算力节点。')}
        </p>
      ) : (
        <div className="space-y-1.5">
          {availableTargets.map((t, tIdx) => renderTargetCard(t, tIdx === 0 && t.fitsVram && t.loggedIn, false))}

          {unavailableTargets.length > 0 && (
            <div className="pt-1">
              <button
                type="button"
                onClick={() => setShowUnavailable((v) => !v)}
                className="inline-flex items-center gap-1 text-[12.5px] font-medium text-ink-3 transition-colors hover:text-ink"
              >
                {showUnavailable || forceShowUnavailable ? (
                  <HugeiconsIcon icon={ArrowDown01Icon} className="h-3.5 w-3.5" />
                ) : (
                  <HugeiconsIcon icon={ArrowRight01Icon} className="h-3.5 w-3.5" />
                )}
                {showUnavailable || forceShowUnavailable
                  ? tx('Hide other nodes', '收起其他节点')
                  : unloggedCount > 0
                    ? tx(
                        `Connect more compute nodes (${unloggedCount} not signed in)`,
                        `连接更多算力节点（含 ${unloggedCount} 个未登录平台）`,
                      )
                    : isZh
                      ? `展开 ${unavailableTargets.length} 个暂不可用节点（${unavailableTargets
                          .slice(0, 2)
                          .map((u) => u.name.split('·')[0].trim())
                          .join('、')}${unavailableTargets.length > 2 ? '等' : ''}）`
                      : `Show ${unavailableTargets.length} unavailable node${unavailableTargets.length > 1 ? 's' : ''} (${unavailableTargets
                          .slice(0, 2)
                          .map((u) => u.name.split('·')[0].trim())
                          .join(',')}${unavailableTargets.length > 2 ? ', …' : ''})`}
              </button>

              {(showUnavailable || forceShowUnavailable) && (
                <div className="mt-1.5 space-y-1.5">
                  {unavailableTargets.map((t) => renderTargetCard(t, false, true))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {sshMachine && (
        <div className="space-y-1.5 pt-1">
          <div className="text-[14px] font-medium text-ink-2">{tx('Select GPU Devices', '指定显卡')}</div>
          <div className="space-y-1">
            {sshMachine.devices.map((gpu) => {
              const checked = row.devices.includes(gpu.uuid);
              return (
                <label
                  key={gpu.uuid}
                  className="flex cursor-pointer items-center justify-between rounded-lg border border-line bg-surface px-3 py-2 text-[14px]"
                >
                  <span className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={(e) => {
                        const next = e.target.checked
                          ? [...row.devices, gpu.uuid]
                          : row.devices.filter((id) => id !== gpu.uuid);
                        updateRow(idx, (r) => ({ ...r, devices: next }));
                      }}
                      className="accent-ink"
                    />
                    <span className="font-medium text-ink">
                      GPU {gpu.index} · {gpu.name}
                    </span>
                  </span>
                  <span className="font-mono text-ink-3">
                    {Math.round(gpu.free / 1024)}/{Math.round(gpu.total / 1024)} {tx('GB free', 'GB 空闲')}
                  </span>
                </label>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
