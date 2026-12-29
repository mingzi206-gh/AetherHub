import { useEffect, useMemo, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { ArrowDown01Icon, ArrowLeft01Icon, ArrowRight01Icon, Cancel01Icon, FolderOpenIcon, Layers01Icon, Link02Icon, Loading03Icon, PlusSignIcon, RocketIcon, SparklesIcon, Tick02Icon } from '@hugeicons/core-free-icons';
import type { DeployPlanItem, DeployPlanResponse, HfInspectResponse, PlacementAssessment } from '../types';
import { apiRequest } from '../lib/api';
import { useI18n } from '../lib/i18n';
import { ComputeTargetStep } from './deploy/ComputeTargetStep';
import { ContextStep } from './deploy/ContextStep';
import { LinkInspectPanel } from './deploy/LinkInspectPanel';
import {
  COLAB_GPU_SPECS,
  CONTEXT_PRESETS,
  type DeployWorkspaceProps,
  type DraftItem,
  IMAGE_MODEL_ID,
  type RankedTarget,
  type RowModelSpec,
  estimateVram,
  pickBestQuantForVram,
  recommendContextForGpu,
} from './deploy/types';

const COLAB_VRAM_MAP: Record<string, number> = {
  G4: 96,
  H100: 80,
  A100: 40,
  L4: 24,
  T4: 15,
};

export function DeployWorkspace({
  initialModel,
  initialSourceMode = 'library',
  swapTargetService = null,
  returnLabel,
  state,
  platforms,
  onBack,
  onOpenCompute,
  onRefreshState,
  onSubmitted,
  onNotify,
}: DeployWorkspaceProps) {
  const { tx, isZh, tProvider, tModelName, tModelDesc, tWebAppTitle, tTag, tPlanReason, tPlanSummary } = useI18n();
  const [rows, setRows] = useState<DraftItem[]>([]);
  const [activeIdx, setActiveIdx] = useState(0);
  const [submitting, setSubmitting] = useState(false);
  const [colabPanelOpen, setColabPanelOpen] = useState(false);
  const [colabExpanded, setColabExpanded] = useState(false);
  const [savingColabInline, setSavingColabInline] = useState(false);
  const [pickingLocal, setPickingLocal] = useState<'main' | 'mmproj' | null>(null);
  const [importingLocalRow, setImportingLocalRow] = useState(false);
  const [placementCheck, setPlacementCheck] = useState<PlacementAssessment | null>(null);

  const validModels = useMemo(
    () => state.catalog.models.filter((m) => !m.deployment_issue),
    [state.catalog.models],
  );
  const webappPresets = useMemo(
    () => state.catalog.webapps ?? [],
    [state.catalog.webapps],
  );
  const localOllamaModels = state.local?.ollama?.models ?? [];
  const localEngineReady = Boolean(
    state.local?.ollama?.running || state.local?.llama?.running || state.local?.llama?.binary,
  );

  const getRowModelSpec = (row: DraftItem): RowModelSpec => {
    if (row.sourceMode === 'local') {
      return {
        isImage: false,
        isWebApp: false,
        isOllama: false,
        weightsGib: 5,
        params: 8,
        minVramGib: 6,
        maxContext: 131072,
      };
    }
    if (row.sourceMode === 'link' && row.inspected) {
      if (row.inspected.kind === 'space') {
        const minVram = row.inspected.min_vram_gib || 16;
        return {
          isImage: false,
          isWebApp: true,
          isOllama: false,
          weightsGib: minVram,
          params: 0,
          minVramGib: minVram,
          maxContext: 0,
        };
      }
      if (row.inspected.kind === 'image_model') {
        const target = row.selectedImageDeploy || row.inspected.recommended_model || '';
        const isComfy = target === IMAGE_MODEL_ID;
        const minVram = row.inspected.min_vram_gib || 20;
        return {
          isImage: isComfy,
          isWebApp: !isComfy,
          isOllama: false,
          weightsGib: row.inspected.download_gib || minVram,
          params: 0,
          minVramGib: minVram,
          maxContext: 0,
        };
      }
      if (
        row.inspected.kind === 'safetensors' ||
        row.inspected.kind === 'audio' ||
        row.inspected.kind === 'video_model'
      ) {
        const w = row.inspected.download_gib || 8;
        const mv = row.inspected.min_vram_gib || Math.ceil(w * 1.2 + 2);
        return {
          isImage: false,
          isWebApp: false,
          isOllama: false,
          weightsGib: w,
          params: Math.max(1, Math.round(w)),
          minVramGib: mv,
          maxContext: row.inspected.max_context || 32768,
        };
      }
      const f =
        row.inspected.files.find((x) => x.filename === row.selectedHfFile) || row.inspected.files[0];
      if (f) {
        const chosenMmproj = row.selectedMmproj
          ? row.inspected.aux_files?.mmproj?.find((m) => m.filename === row.selectedMmproj)
          : undefined;
        const extraGib = chosenMmproj ? chosenMmproj.download_gib : 0;
        return {
          isImage: false,
          isWebApp: false,
          isOllama: false,
          weightsGib: Number((f.download_gib + extraGib).toFixed(2)),
          params: f.params,
          minVramGib: Math.ceil(f.min_vram_gib + extraGib),
          maxContext: row.inspected.max_context || 131072,
          hfFile: f,
        };
      }
    }
    if (row.model === IMAGE_MODEL_ID) {
      return { isImage: true, isWebApp: false, isOllama: false, weightsGib: 20, params: 20, minVramGib: 22, maxContext: 0 };
    }
    const preset = webappPresets.find((w) => w.id === row.model);
    if (preset || row.model.startsWith('space:')) {
      const minVram = preset?.min_vram_gib || 16;
      return { isImage: false, isWebApp: true, isOllama: false, weightsGib: minVram, params: 0, minVramGib: minVram, maxContext: 0 };
    }
    if (row.model.startsWith('ollama:')) {
      const tag = row.model.slice(7);
      const localM = localOllamaModels.find((m) => m.name === tag);
      const w = localM?.size_gib || 4.5;
      return { isImage: false, isWebApp: false, isOllama: true, weightsGib: w, params: Math.max(3, Math.round(w * 1.6)), minVramGib: Math.ceil(w + 1.5), maxContext: 131072 };
    }
    const info = validModels.find((m) => m.id === row.model);
    if (info) {
      const w = info.download_gib || Math.max(2, info.min_vram_gib * 0.7);
      return {
        isImage: false,
        isWebApp: false,
        isOllama: false,
        weightsGib: w,
        params: info.params || 7,
        minVramGib: info.min_vram_gib,
        maxContext: info.max_context || 131072,
        modelInfo: info,
      };
    }
    return { isImage: false, isWebApp: false, isOllama: false, weightsGib: 4, params: 7, minVramGib: 6, maxContext: 131072 };
  };

  const getColabEligibility = (row: DraftItem, estTotalGib?: number) => {
    const snap = platforms['colab-a100'] || platforms['colab-t4'];
    const readyAccs = (snap?.accounts || []).filter((a) => a.login === 'ready');
    const pinnedAcc = row.colabAccount ? readyAccs.find((a) => a.id === row.colabAccount) : undefined;
    let eligibleSet: Set<string> | null = null;
    if (pinnedAcc && Array.isArray(pinnedAcc.eligible_gpus)) {
      eligibleSet = new Set(pinnedAcc.eligible_gpus.map((g) => g.toUpperCase()));
    } else if (Array.isArray(snap?.eligible_gpus)) {
      eligibleSet = new Set(snap.eligible_gpus.map((g) => g.toUpperCase()));
    }
    const defaultOrder =
      state.colab_settings?.gpu_order?.length ? state.colab_settings.gpu_order : ['G4', 'A100', 'H100', 'L4'];
    const autoUseFreeT4 =
      !row.colabGpuMode &&
      (row.machine === 'colab-t4' || (estTotalGib !== undefined && estTotalGib <= 15 * 0.98));
    const mode: 'pool' | 'single' = row.colabGpuMode || (autoUseFreeT4 ? 'single' : 'pool');
    const singleGpu = row.colabGpuSingle || (autoUseFreeT4 ? 'T4' : 'A100');
    const isFreeT4 = mode === 'single' && singleGpu === 'T4';
    const order =
      mode === 'single'
        ? [singleGpu]
        : row.colabGpuOrder?.length
          ? row.colabGpuOrder
          : defaultOrder;
    const activeEligible = eligibleSet ? order.filter((g) => eligibleSet!.has(g)) : order;
    const vramCandidates = activeEligible.length ? activeEligible : order;
    const effectiveVram = isFreeT4
      ? 15
      : Math.max(...vramCandidates.map((g) => COLAB_VRAM_MAP[g] || 40), 24);
    return { eligibleSet, mode, singleGpu, isFreeT4, order, activeEligible, effectiveVram };
  };

  const getCloudMetaHint = (providerId: string): { text?: string; tone?: 'muted' | 'warn' | 'ok' } => {
    const snap = platforms[providerId];
    if (providerId === 'colab-t4') {
      const readyAccs = (snap?.accounts || []).filter((a) => a.login === 'ready');
      const freeAccs = readyAccs.filter((a) => a.tier === 'free' || (a.balance !== null && a.balance < 0.5));
      if (freeAccs.length > 0) {
        return {
          text: tx(`${freeAccs.length} free acct${freeAccs.length > 1 ? 's' : ''}`, `${freeAccs.length} 个免费号可用`),
          tone: 'ok',
        };
      }
      if (readyAccs.length > 0) return { text: tx('0 CU/h · reuses pool', 'T4 不扣 CU · 复用当前池'), tone: 'muted' };
      return { text: tx('Free T4', '免费 T4'), tone: 'muted' };
    }
    const q = snap?.quota;
    if (providerId === 'radeon') {
      const creditPart =
        q && typeof q.remaining === 'number' && Number.isFinite(q.remaining)
          ? tx(`${q.remaining.toFixed(1)} cr left`, `剩 ${q.remaining.toFixed(1)} 积分`)
          : snap?.unlimited_credits
            ? tx('Unlimited credits', '无限积分')
            : tx('48G long context', '48G 长上下文');
      const pstate = String(snap?.pool_status?.state || '').toLowerCase();
      const fit = typeof snap?.pool_status?.fit_count === 'number' ? snap.pool_status.fit_count : null;
      const qpos = typeof snap?.pool_status?.queue_position === 'number' ? snap.pool_status.queue_position : null;
      const qsize = typeof snap?.pool_status?.queue_size === 'number' ? snap.pool_status.queue_size : null;
      const estWait = typeof snap?.pool_status?.estimated_wait_minutes === 'number' ? Math.round(snap.pool_status.estimated_wait_minutes) : null;
      if (snap?.runtime === 'running') {
        return { text: tx(`${creditPart} · running`, `${creditPart} · 实例运行中`), tone: 'ok' };
      }
      if (qpos !== null) {
        return {
          text: tx(
            `${creditPart} · queue #${qpos}${qsize ? `/${qsize}` : ''}${estWait ? ` (~${estWait}m)` : ''}`,
            `${creditPart} · 排队 #${qpos}${qsize ? `/${qsize}` : ''}${estWait ? `（约 ${estWait} 分）` : ''}`,
          ),
          tone: 'warn',
        };
      }
      if (pstate === 'full') {
        return {
          text: tx(
            `${creditPart} · pool full${estWait ? ` (~${estWait}m)` : ' (auto-queues)'}`,
            `${creditPart} · 池已满${estWait ? `（预计约 ${estWait} 分）` : '（部署后自动排队）'}`,
          ),
          tone: 'warn',
        };
      }
      if (pstate === 'tight') {
        return {
          text: tx(
            `${creditPart} · tight${fit !== null ? ` (${fit})` : ''} · auto-launch`,
            `${creditPart} · 余量紧${fit !== null ? `(${fit})` : ''} · 自动开机`,
          ),
          tone: 'warn',
        };
      }
      if (pstate === 'available') {
        return {
          text: tx(
            `${creditPart} · ${fit !== null ? `${fit} open` : 'open'} · auto-launch`,
            `${creditPart} · 空位${fit !== null ? ` ${fit}` : ''} · 免手点开机`,
          ),
          tone: 'ok',
        };
      }
      return { text: tx(`${creditPart} · auto-launch`, `${creditPart} · 自动开机`), tone: 'muted' };
    }
    if (q && typeof q.remaining === 'number' && Number.isFinite(q.remaining)) {
      if (q.unit === 'hours') {
        const hrs = q.remaining.toFixed(1);
        if (providerId === 'kaggle') {
          return { text: tx(`${hrs}h left · may queue`, `剩 ${hrs}h · 易排队`), tone: 'warn' };
        }
        return { text: tx(`${hrs}h left`, `剩 ${hrs}h`), tone: q.remaining <= 2 ? 'warn' : 'muted' };
      }
      if (q.unit === 'CU') {
        return { text: tx(`${q.remaining.toFixed(1)} CU left`, `剩 ${q.remaining.toFixed(1)} CU`), tone: q.remaining < 5 ? 'warn' : 'muted' };
      }
      if (q.unit === 'credits') {
        return { text: tx(`${q.remaining.toFixed(1)} cr left`, `剩 ${q.remaining.toFixed(1)} 积分`), tone: q.remaining < 2 ? 'warn' : 'muted' };
      }
      return { text: tx(`${q.remaining.toFixed(1)} ${q.unit} left`, `剩 ${q.remaining.toFixed(1)} ${q.unit}`), tone: 'muted' };
    }
    if (providerId === 'kaggle') return { text: tx('May queue', '易排队'), tone: 'warn' };
    if (providerId === 'radeon') return { text: tx('48G long context', '48G 长上下文'), tone: 'muted' };
    if (providerId === 'modelscope-nvidia') return { text: tx('A10 stable', 'A10 稳定'), tone: 'muted' };
    if (providerId === 'modelscope-amd') return { text: tx('192G huge VRAM', '192G 大显存'), tone: 'muted' };
    if (providerId === 'colab-a100') return { text: tx('High-VRAM pool', '高显存池'), tone: 'muted' };
    return {};
  };

  const buildRankedTargets = (row: DraftItem): RankedTarget[] => {
    const spec = getRowModelSpec(row);
    const est =
      spec.isImage || spec.isWebApp
        ? { weightsGib: spec.minVramGib, kvGib: 0, overheadGib: 0, totalGib: spec.minVramGib, params: 0, maxContext: 0 }
        : estimateVram(spec.weightsGib, spec.params, row.context, spec.maxContext);

    const list: RankedTarget[] = [];

    const evalVram = (vram: number) => {
      if (vram <= 0) return { fits: false, tight: false };
      if (est.totalGib <= vram * 0.92) return { fits: true, tight: false };
      if (est.totalGib <= vram * 1.05) return { fits: true, tight: true };
      return { fits: false, tight: false };
    };

    if (row.sourceMode === 'local') {
      const vram = state.local?.vram_gib || 0;
      const usable = localEngineReady;
      list.push({
        id: 'local-gpu',
        name: tProvider('local-gpu', '本机 GPU · Ollama / llama.cpp'),
        vram,
        kind: 'local',
        ready: usable,
        loggedIn: usable,
        fitsVram: true,
        tightVram: false,
        statusText: !localEngineReady
          ? tx('No Engine', '未检测到引擎')
          : state.local?.llama?.binary || state.local?.llama?.running
            ? tx('llama.cpp Ready', 'llama.cpp 就绪')
            : tx('Ollama Ready', 'Ollama 就绪'),
        statusTone: usable ? 'ok' : 'muted',
        costBadge: tx('Local', '本机'),
        costTone: 'local',
        reason: usable
          ? tx('Loads directly from local disk with zero download or cloud latency.', '本机磁盘权重直接加载，零下载与零云端延迟')
          : tx('Configure your local llama-server path in Compute Nodes first.', '请先配置本机 llama-server 路径'),
        score: 120,
      });
      return list;
    }

    if (spec.isWebApp) {
      const preset = webappPresets.find((w) => w.id === row.model);
      const targetIds = preset?.provider
        ? [preset.provider]
        : row.sourceMode === 'link' && row.inspected?.recommended_provider === 'colab-a100'
          ? ['colab-a100', 'radeon']
          : ['radeon'];
      for (const pid of targetIds) {
        const prov = state.catalog.providers.find((p) => p.id === pid);
        if (!prov) continue;
        const snap = platforms[prov.id];
        const loggedIn = snap?.login === 'ready';
        const running = snap?.runtime === 'running';
        const meta = getCloudMetaHint(prov.id);
        list.push({
          id: prov.id,
          name: tProvider(prov.id, prov.name),
          vram: prov.vram_gib,
          kind: 'cloud',
          ready: running,
          loggedIn,
          fitsVram: true,
          tightVram: false,
          statusText: running
            ? tx('GPU Warm', '云卡待命')
            : loggedIn
              ? tx('Signed In', '已登录')
              : snap?.login === 'expired'
                ? tx('Expired', '登录过期')
                : snap?.login === 'unconfigured'
                  ? tx('Not Signed In', '未登录')
                  : tx('Checking', '待查询'),
          statusTone: running || loggedIn ? 'ok' : snap?.login === 'expired' ? 'warn' : 'muted',
          ...(prov.id === 'colab-a100' ? { costBadge: tx('Billed CU', '按 CU'), costTone: 'paid' as const } : {}),
          metaHint: meta.text,
          metaTone: meta.tone,
          score: (running ? 110 : loggedIn ? 90 : 40) + (pid === preset?.provider ? 15 : 0),
        });
      }
      return list.sort((a, b) => b.score - a.score);
    }

    if (spec.isImage) {
      const ms = state.catalog.providers.find((p) => p.id === 'modelscope-nvidia');
      if (ms) {
        const snap = platforms[ms.id];
        const loggedIn = snap?.login === 'ready';
        const running = snap?.runtime === 'running';
        const meta = getCloudMetaHint(ms.id);
        list.push({
          id: ms.id,
          name: tProvider(ms.id, ms.name),
          vram: ms.vram_gib,
          kind: 'cloud',
          ready: running,
          loggedIn,
          fitsVram: true,
          tightVram: false,
          statusText: running
            ? tx('GPU Warm', '云卡待命')
            : loggedIn
              ? tx('Signed In', '已登录')
              : snap?.login === 'expired'
                ? tx('Expired', '登录过期')
                : tx('Not Signed In', '未登录'),
          statusTone: running || loggedIn ? 'ok' : snap?.login === 'expired' ? 'warn' : 'muted',
          metaHint: meta.text,
          metaTone: meta.tone,
          score: (running ? 100 : loggedIn ? 80 : 30) + 10,
        });
      }
      for (const m of state.release.machines) {
        const maxSingle = Math.max(...m.devices.map((d) => Math.round(d.total / 1024)), 0);
        const fits = maxSingle >= 22;
        list.push({
          id: m.id,
          name: m.alias,
          vram: maxSingle,
          kind: 'ssh',
          ready: true,
          loggedIn: true,
          fitsVram: fits,
          tightVram: false,
          statusText: fits ? tx('SSH Ready', 'SSH 就绪') : tx('VRAM Too Low', '单卡显存不足'),
          statusTone: fits ? 'ok' : 'err',
          costBadge: tx('Own SSH', '自有 SSH'),
          costTone: 'local',
          reason: fits ? undefined : tx(`Needs 22G / max single GPU ${maxSingle}G`, `需 22G / 最大单卡 ${maxSingle}G`),
          score: fits ? 95 : 5,
        });
      }
      return list.sort((a, b) => b.score - a.score);
    }

    let colabEmitted = false;
    for (const p of state.catalog.providers) {
      if (spec.isOllama && p.id !== 'local-gpu') continue;
      if (p.id === 'colab-t4') {
        // Unified into the single Google Colab card below (supports G4 / H100 / A100 / L4 / free T4 inline).
        continue;
      }
      if (p.id === 'colab-a100') {
        if (colabEmitted) continue;
        const t4Prov = state.catalog.providers.find((x) => x.id === 'colab-t4');
        const colabSupportsModel =
          row.sourceMode === 'link' ||
          spec.isOllama ||
          p.models.includes(row.model) ||
          Boolean(t4Prov?.models.includes(row.model));
        if (!colabSupportsModel) continue;
        colabEmitted = true;
      } else if (row.sourceMode === 'library' && !spec.isOllama && !p.models.includes(row.model)) {
        continue;
      }
      if (
        row.sourceMode === 'link' &&
        !['local-gpu', 'radeon', 'modelscope-nvidia', 'modelscope-amd', 'kaggle', 'colab-a100', 'colab-t4'].includes(p.id)
      ) {
        continue;
      }

      if (p.id === 'local-gpu') {
        const vram = state.local?.vram_gib || 0;
        const { fits, tight } = evalVram(vram);
        const usable = localEngineReady && (fits || spec.isOllama);
        let reason: string | undefined;
        if (!localEngineReady) reason = tx('Ollama / llama.cpp not detected', '未检测到 Ollama / llama.cpp');
        else if (!fits && !spec.isOllama) {
          reason = state.local?.unified_memory
            ? tx(
                `Insufficient Metal budget (~${est.totalGib}G needed / Metal ${vram}G${state.local.system_ram_gib ? ` · Unified ${state.local.system_ram_gib}G` : ''})`,
                `Metal 显存预算不足（需 ~${est.totalGib}G / Metal ${vram}G${state.local.system_ram_gib ? ` · 统一内存 ${state.local.system_ram_gib}G` : ''}）`,
              )
            : tx(
                `Insufficient VRAM (~${est.totalGib}G needed / local ${vram}G)`,
                `显存不足（需 ~${est.totalGib}G / 本机 ${vram}G）`,
              );
        }
        list.push({
          id: p.id,
          name: tProvider(p.id, p.name),
          vram,
          kind: 'local',
          ready: usable,
          loggedIn: localEngineReady,
          fitsVram: fits || spec.isOllama,
          tightVram: tight,
          statusText: !localEngineReady
            ? tx('No Engine', '未检测到引擎')
            : state.local?.ollama?.running
              ? tx('Ollama Ready', 'Ollama 就绪')
              : tx('llama.cpp Ready', 'llama.cpp 就绪'),
          statusTone: usable ? (tight ? 'warn' : 'ok') : 'muted',
          costBadge: tx('Local', '本机'),
          costTone: 'local',
          vramUsedGib: est.totalGib,
          reason,
          score: usable ? (tight ? 72 : 110) : 1,
        });
        continue;
      }

      const isColabCard = p.id === 'colab-a100';
      const colabMeta = isColabCard ? getColabEligibility(row, est.totalGib) : null;
      const effectiveTargetId = isColabCard && colabMeta?.isFreeT4 ? 'colab-t4' : p.id;
      const isPaidColab = effectiveTargetId === 'colab-a100';
      const snap = isColabCard
        ? platforms[effectiveTargetId] || platforms['colab-a100'] || platforms['colab-t4']
        : platforms[p.id];
      const loggedIn = snap?.login === 'ready';
      const running = loggedIn && snap?.runtime === 'running';
      const isStarting = loggedIn && snap?.runtime === 'starting';
      const effectiveVram = isColabCard && colabMeta ? colabMeta.effectiveVram : p.vram_gib;
      const isManualBootPlatform = p.id === 'modelscope-nvidia' || p.id === 'modelscope-amd';
      const needsManualStart = isManualBootPlatform && loggedIn && !running && !isStarting;
      const radeonPoolState = p.id === 'radeon' ? String(snap?.pool_status?.state || '').toLowerCase() : '';
      const radeonQPos = p.id === 'radeon' && typeof snap?.pool_status?.queue_position === 'number' ? snap.pool_status.queue_position : null;
      const radeonEstWait = p.id === 'radeon' && typeof snap?.pool_status?.estimated_wait_minutes === 'number' ? Math.round(snap.pool_status.estimated_wait_minutes) : null;
      const radeonPoolFull =
        p.id === 'radeon' &&
        loggedIn &&
        !running &&
        !isStarting &&
        (radeonPoolState === 'full' || radeonQPos !== null || String(snap?.pool_status?.phase || '').toLowerCase() === 'waiting_for_gpu');
      const radeonPoolTight = p.id === 'radeon' && loggedIn && !running && !isStarting && !radeonPoolFull && radeonPoolState === 'tight';
      const rawEval = evalVram(effectiveVram);
      const hybridAllowed =
        !rawEval.fits &&
        p.id === 'modelscope-nvidia' &&
        spec.weightsGib <= 36 &&
        (Boolean(spec.hfFile?.hybrid_providers?.includes('modelscope-nvidia')) ||
          Boolean(spec.modelInfo?.hybrid_offload) ||
          spec.weightsGib <= 36);
      const fits = rawEval.fits || hybridAllowed;
      const tight = rawEval.tight || hybridAllowed;
      const statusText = running
        ? tx('GPU Warm', '云卡待命')
        : isStarting
          ? tx('Starting', '开机中')
          : radeonPoolFull
            ? radeonEstWait
              ? tx(`Full · ~${radeonEstWait}m`, `池满 · 约${radeonEstWait}分`)
              : tx('Full · Queues', '池已满·需排队')
            : radeonPoolTight
              ? tx('Tight · Auto', '余量紧·自动开')
              : p.id === 'radeon' && loggedIn
                ? tx('Auto-Launch', '可自动开机')
                : needsManualStart
                  ? snap?.runtime === 'stopped'
                    ? tx('Stopped', '已关机')
                    : tx('Start Needed', '需先开机')
                  : loggedIn
                    ? tx('Signed In', '已登录')
                    : snap?.login === 'expired'
                      ? tx('Expired', '登录过期')
                      : snap?.login === 'unconfigured'
                        ? tx('Not Signed In', '未登录')
                        : tx('Checking', '待查询');
      const statusTone = !fits
        ? 'err'
        : isStarting || needsManualStart || radeonPoolFull || radeonPoolTight
          ? 'warn'
          : running || loggedIn
            ? tight
              ? 'warn'
              : 'ok'
            : snap?.login === 'expired'
              ? 'warn'
              : 'muted';
      const reason = !fits
        ? tx(
            `Insufficient VRAM (~${est.totalGib}G needed / ${effectiveVram}G avail)`,
            `显存不足（需 ~${est.totalGib}G / 仅 ${effectiveVram}G）`,
          )
        : hybridAllowed
          ? tx(
              'Hybrid offload (24G VRAM + 32G RAM via llama.cpp auto-split)',
              '混合卸载模式（24G 显存 + 32G 内存，llama.cpp 自动分载）',
            )
          : tight
            ? tx('Tight VRAM; consider lowering context length', '显存较紧，建议适当调低上下文')
            : isPaidColab
              ? colabMeta?.mode === 'single' && colabMeta.order[0]
                ? tx(
                    `Pinned ${colabMeta.order[0]} · billed by CU`,
                    `已指定单卡 ${colabMeta.order[0]} · 按 CU 计费`,
                  )
                : tx(
                    `Pool ${colabMeta?.order.join('›')} · billed by CU`,
                    `轮询 ${colabMeta?.order.join('›')} · 按 CU 计费`,
                  )
              : undefined;
      const efficiencyBonus = fits ? Math.max(0, 12 - Math.floor(effectiveVram / 24)) : 0;
      const kagglePenalty = p.id === 'kaggle' ? -4 : 0;
      const radeonDeepQueue = radeonQPos !== null && radeonQPos >= 15;
      const radeonPoolPenalty = radeonDeepQueue ? -38 : radeonPoolFull ? -26 : radeonPoolTight ? -4 : 0;
      const score =
        (fits ? (tight ? 45 : 70) : 10) +
        (running ? 25 : loggedIn ? 18 : 0) +
        efficiencyBonus +
        kagglePenalty +
        radeonPoolPenalty;
      const meta = getCloudMetaHint(effectiveTargetId);
      const displayName = isColabCard
        ? colabMeta?.isFreeT4
          ? tx('Google Colab · Free T4 (15GB)', 'Google Colab · 免费 T4 (15GB)')
          : colabMeta?.mode === 'single' && colabMeta.order[0]
            ? `Google Colab · ${colabMeta.order[0]} (${effectiveVram}GB)`
            : tx(`Google Colab · Paid GPU Pool (${effectiveVram}GB)`, `Google Colab · 付费 GPU 池 (${effectiveVram}GB)`)
        : tProvider(p.id, p.name);

      list.push({
        id: effectiveTargetId,
        name: displayName,
        vram: effectiveVram,
        kind: 'cloud',
        ready: running,
        loggedIn,
        fitsVram: fits,
        tightVram: tight,
        statusText,
        statusTone,
        ...(isPaidColab ? { costBadge: tx('Billed CU', '按 CU'), costTone: 'paid' as const } : {}),
        metaHint: meta.text,
        metaTone: meta.tone,
        vramUsedGib: est.totalGib,
        needsManualStart,
        startUrl: p.url || undefined,
        reason,
        score,
      });
    }

    if (!spec.isOllama) {
      for (const m of state.release.machines) {
        const totalVram = Math.round(m.devices.reduce((s, d) => s + d.total, 0) / 1024);
        const { fits, tight } = evalVram(totalVram);
        list.push({
          id: m.id,
          name: m.alias,
          vram: totalVram,
          kind: 'ssh',
          ready: true,
          loggedIn: true,
          fitsVram: fits,
          tightVram: tight,
          statusText: fits ? tx('SSH Ready', 'SSH 就绪') : tx('VRAM Too Low', '显存不足'),
          statusTone: fits ? (tight ? 'warn' : 'ok') : 'err',
          costBadge: tx('Own SSH', '自有 SSH'),
          costTone: 'local',
          vramUsedGib: est.totalGib,
          reason: !fits ? tx(`Needs ~${est.totalGib}G / total ${totalVram}G`, `需 ~${est.totalGib}G / 总计 ${totalVram}G`) : undefined,
          score: fits ? (tight ? 75 : 102) : 8,
        });
      }
    }

    const hasFreeLoggedInFit = list.some(
      (t) => t.id !== 'colab-a100' && t.loggedIn && t.fitsVram,
    );
    if (hasFreeLoggedInFit) {
      for (const t of list) {
        if (t.id === 'colab-a100') {
          t.score -= 32;
        }
      }
    }

    return list.sort((a, b) => b.score - a.score);
  };

  const makeRow = (preferredModel?: string, preferredMode: 'library' | 'link' | 'local' = 'library'): DraftItem => {
    const modelId = preferredModel || validModels[0]?.id || IMAGE_MODEL_ID;
    const info = validModels.find((m) => m.id === modelId);
    const seed: DraftItem = {
      key: crypto.randomUUID(),
      sourceMode: preferredModel ? 'library' : preferredMode,
      model: modelId,
      machine: '',
      context: info?.default_context ?? 8192,
      customCtxInput: '',
      devices: [],
      linkInput: '',
      mirror: 'auto',
      inspecting: false,
      inspectError: '',
      inspected: null,
      selectedHfFile: '',
      selectedImageDeploy: '',
      localPath: '',
      localMmprojPath: '',
      plan: null,
    };
    const targets = buildRankedTargets(seed);
    const best = targets[0];
    if (best) {
      seed.machine = best.id;
      const ssh = state.release.machines.find((m) => m.id === best.id);
      if (ssh?.devices[0]) seed.devices = [ssh.devices[0].uuid];
      const spec = getRowModelSpec(seed);
      if (!spec.isImage && !spec.isWebApp && best.vram > 0) {
        const rec = recommendContextForGpu(spec.weightsGib, spec.params, best.vram, spec.maxContext);
        const cap = Math.max(32768, info?.default_context ?? 32768);
        seed.context = Math.min(rec, cap);
      }
    }
    return seed;
  };

  const requestPlanForModel = async (rowKey: string, modelId: string, autoApply = false) => {
    if (
      !modelId ||
      modelId === IMAGE_MODEL_ID ||
      modelId.startsWith('ollama:') ||
      modelId.startsWith('space:') ||
      webappPresets.some((w) => w.id === modelId)
    ) {
      return;
    }
    try {
      const planRes = await apiRequest<DeployPlanResponse>('/api/deploy/plan', {
        body: { model: modelId },
      });
      setRows((prev) =>
        prev.map((r) => {
          if (r.key !== rowKey || r.sourceMode !== 'library' || r.model !== modelId) return r;
          const next: DraftItem = { ...r, plan: planRes };
          if (autoApply && !r.userTouched && planRes.best) {
            next.machine = planRes.best.machine;
            next.context = planRes.best.context;
            next.customCtxInput = '';
            const ssh = state.release.machines.find((m) => m.id === planRes.best!.machine);
            next.devices = ssh?.devices[0] ? [ssh.devices[0].uuid] : [];
          }
          return next;
        }),
      );
    } catch {
      // Advisory only.
    }
  };

  useEffect(() => {
    const first = makeRow(initialModel, initialSourceMode);
    if (swapTargetService) {
      first.machine = swapTargetService.machine;
      first.placementMode = 'swap';
      first.replaceServices = [swapTargetService.id];
      first.colabAccount = swapTargetService.colab_account || undefined;
      first.targetColabEndpoint = swapTargetService.colab_endpoint || undefined;
      first.swapFromTitle = swapTargetService.title;
      first.userTouched = true;
      const ssh = state.release.machines.find((m) => m.id === swapTargetService.machine);
      if (ssh?.devices[0]) first.devices = [ssh.devices[0].uuid];
    }
    setRows([first]);
    setActiveIdx(0);
    setColabPanelOpen(false);
    setColabExpanded(false);
    if (first.sourceMode === 'library' && first.model && !swapTargetService) {
      void requestPlanForModel(first.key, first.model, true);
    }
  }, [initialModel, initialSourceMode, swapTargetService]);

  useEffect(() => {
    if (!rows.length || Object.keys(platforms).length === 0) return;
    setRows((prev) =>
      prev.map((r) => {
        if (r.userTouched) return r;
        const ranked = buildRankedTargets(r);
        const cur = ranked.find((t) => t.id === r.machine);
        const best = ranked.find((t) => t.loggedIn && t.fitsVram) || ranked[0];
        if (!best || (cur && cur.loggedIn && cur.fitsVram)) return r;
        const ssh = state.release.machines.find((m) => m.id === best.id);
        return {
          ...r,
          machine: best.id,
          devices: ssh?.devices[0] ? [ssh.devices[0].uuid] : [],
        };
      }),
    );
  }, [platforms]);

  const safeIdx = rows.length ? Math.min(activeIdx, rows.length - 1) : 0;
  const activeRow = rows[safeIdx];

  useEffect(() => {
    if (!activeRow || activeRow.raceEnabled || !activeRow.machine || !activeRow.model || activeRow.sourceMode !== 'library') {
      setPlacementCheck(null);
      return;
    }
    const hasOccupants = state.release.services.some(
      (s) => s.status === 'ready' && s.machine === activeRow.machine,
    );
    if (!hasOccupants) {
      setPlacementCheck(null);
      return;
    }
    let cancelled = false;
    const timer = window.setTimeout(() => {
      void apiRequest<PlacementAssessment>('/api/deployments/placement-check', {
        body: {
          model: activeRow.model,
          machine: activeRow.machine,
          context: activeRow.context,
          devices: activeRow.devices,
          ...(activeRow.colabAccount ? { colab_account: activeRow.colabAccount } : {}),
        },
      })
        .then((res) => {
          if (cancelled) return;
          setPlacementCheck(res);
          if (!swapTargetService && res.occupants.length > 0 && !activeRow.placementMode) {
            setRows((prev) =>
              prev.map((item, i) =>
                i === safeIdx && !item.placementMode
                  ? {
                      ...item,
                      placementMode: res.can_cohost ? 'cohost' : 'swap',
                      replaceServices: res.can_cohost ? undefined : res.occupants.map((o) => o.id),
                    }
                  : item,
              ),
            );
          }
        })
        .catch(() => {
          if (!cancelled) setPlacementCheck(null);
        });
    }, 180);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    activeRow?.machine,
    activeRow?.model,
    activeRow?.context,
    activeRow?.colabAccount,
    activeRow?.raceEnabled,
    activeRow?.sourceMode,
    state.release.services,
    safeIdx,
    swapTargetService,
  ]);

  const submitBlocker = useMemo(() => {
    if (!rows.length) return tx('Add at least one deployment item', '请添加部署项');
    for (const r of rows) {
      if (r.sourceMode === 'local') {
        if (!r.localPath.trim()) return tx('Select or paste a local .gguf weight file path', '请选择或粘贴本机 .gguf 权重路径');
        if (!localEngineReady) return tx('Configure local llama-server in Compute Nodes first', '请先在算力节点配置本机 llama-server');
        continue;
      }
      if (r.sourceMode === 'link') {
        if (!r.inspected) return tx('Inspect the pasted model or Space link first', '请先解析粘贴的模型或 Space 链接');
        if (
          r.inspected.kind !== 'space' &&
          r.inspected.kind !== 'safetensors' &&
          r.inspected.kind !== 'audio' &&
          r.inspected.kind !== 'video_model' &&
          !(r.inspected.kind === 'image_model' && Boolean(r.selectedImageDeploy || r.inspected.recommended_model)) &&
          !r.selectedHfFile
        ) {
          return tx('Select a quantization file', '请选择量化版本');
        }
      }
      if (r.raceEnabled) {
        const picked = r.raceMachines || [];
        if (picked.length < 2) {
          return tx('Select at least 2 candidate nodes to race', '多卡竞速至少需要勾选 2 个候选算力节点');
        }
        const ranked = buildRankedTargets(r);
        for (const mid of picked) {
          const t = ranked.find((x) => x.id === mid);
          if (t && t.kind === 'cloud' && platforms[t.id] && !t.loggedIn) {
            return tx(`Sign in to "${t.name}" before racing it`, `请先登录「${t.name}」再加入竞速`);
          }
        }
        continue;
      }
      if (!r.machine) return tx('Select a compute node', '请选择算力节点');
      if (r.machine === 'colab-a100') {
        const cm = getColabEligibility(r);
        if (cm.eligibleSet && cm.mode === 'single' && cm.order[0] && !cm.eligibleSet.has(cm.order[0])) {
          return tx(
            `Current Colab account tier does not allow ${cm.order[0]}. Pick a supported GPU or switch to Pool mode.`,
            `当前 Colab 账号权限不支持 ${cm.order[0]}，请改选支持的卡型或切回轮询抢卡`,
          );
        }
        if (cm.eligibleSet && cm.mode === 'pool' && cm.activeEligible.length === 0) {
          return tx(
            'None of the selected pool GPUs are allowed by your Colab tier. Add a supported GPU (e.g. A100 / L4).',
            '所选轮询卡型均超出当前 Colab 账号权限，请添加账号支持的卡型（如 A100 / L4）',
          );
        }
      }
      const target = buildRankedTargets(r).find((t) => t.id === r.machine);
      if (target) {
        if (target.kind === 'local' && !localEngineReady) return tx('Configure or start local Ollama / llama.cpp first', '请先配置或启动本机 Ollama / llama.cpp');
        if (target.kind === 'cloud' && platforms[target.id] && !target.loggedIn) {
          return tx(`Sign in to "${target.name}" in Compute Nodes first`, `请先在算力节点登录「${target.name}」`);
        }
      }
    }
    return '';
  }, [rows, platforms, localEngineReady, state, isZh]);

  const hasPaidColab = useMemo(
    () => rows.some((r) => (r.raceEnabled ? (r.raceMachines || []).includes('colab-a100') : r.machine === 'colab-a100')),
    [rows],
  );

  const canSubmit = !submitting && !submitBlocker;

  const updateRow = (idx: number, updater: (prev: DraftItem) => DraftItem) => {
    setRows((prev) => prev.map((row, i) => (i === idx ? updater(row) : row)));
  };

  const pickLocalFile = async (idx: number, target: 'main' | 'mmproj') => {
    if (pickingLocal) return;
    setPickingLocal(target);
    const title =
      target === 'main'
        ? tx('Select local .gguf main model file', '选择本地 .gguf 主权重文件')
        : tx('Select vision encoder mmproj-.gguf file', '选择视觉编码器 mmproj-.gguf 文件');
    try {
      let chosen = '';
      if (window.pywebview?.api?.pick_gguf_file) {
        chosen = (await window.pywebview.api.pick_gguf_file(title)) || '';
      } else {
        const res = await apiRequest<{ path: string; cancelled: boolean }>('/api/models/pick-local-gguf', {
          body: { title },
        });
        chosen = res?.path || '';
      }
      if (chosen) {
        updateRow(idx, (r) =>
          target === 'main' ? { ...r, localPath: chosen } : { ...r, localMmprojPath: chosen },
        );
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to open file picker. Paste the path directly.', '打开文件选择器失败，请直接粘贴路径'), 'error');
    } finally {
      setPickingLocal(null);
    }
  };

  const registerLocalRow = async (idx: number) => {
    const row = rows[idx];
    if (!row || !row.localPath.trim() || importingLocalRow) return;
    setImportingLocalRow(true);
    try {
      const res = await apiRequest<{ model: { id: string; name: string; default_context?: number } }>(
        '/api/models/local-gguf',
        {
          body: {
            path: row.localPath.trim(),
            ...(row.localMmprojPath.trim() ? { mmproj_path: row.localMmprojPath.trim() } : {}),
          },
        },
      );
      await onRefreshState();
      updateRow(idx, (r) => ({
        ...r,
        sourceMode: 'library',
        model: res.model.id,
        machine: 'local-gpu',
        context: res.model.default_context || 8192,
        localPath: '',
        localMmprojPath: '',
      }));
      onNotify(tx(`Loaded local weights: ${res.model.name}`, `已读取本机权重：${res.model.name}`));
      void requestPlanForModel(row.key, res.model.id, false);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to inspect local GGUF', '读取本机 GGUF 失败'), 'error');
    } finally {
      setImportingLocalRow(false);
    }
  };

  const inspectInlineLink = async (idx: number, rawInput?: string, mirrorOverride?: DraftItem['mirror']) => {
    const row = rows[idx];
    if (!row) return;
    const query = (rawInput ?? row.linkInput).trim();
    if (!query) return;

    if (query.startsWith('ollama:') || (!query.includes('/') && !query.includes('http') && query.includes(':'))) {
      const tag = query.replace(/^ollama:/i, '').trim();
      updateRow(idx, (r) => ({
        ...r,
        sourceMode: 'library',
        model: `ollama:${tag}`,
        machine: 'local-gpu',
        context: 8192,
        inspectError: '',
        inspected: null,
      }));
      onNotify(tx(`Detected local Ollama model: ${tag}`, `已识别为本机 Ollama 模型：${tag}`));
      return;
    }

    const activeMirror = mirrorOverride ?? row.mirror;
    updateRow(idx, (r) => ({
      ...r,
      linkInput: query,
      mirror: activeMirror,
      inspecting: true,
      inspectError: '',
    }));

    try {
      const res = await apiRequest<HfInspectResponse>('/api/hf/inspect', {
        body: { repo: query, mirror: activeMirror },
      });
      if (res.kind === 'space') {
        updateRow(idx, (r) => ({
          ...r,
          inspecting: false,
          inspectError: '',
          inspected: res,
          selectedHfFile: '',
          selectedImageDeploy: '',
          machine: res.recommended_provider || 'radeon',
          devices: [],
        }));
        return;
      }
      if (res.kind === 'image_model') {
        const chosen =
          res.recommended_model ||
          (res.recommended_space ? `space:${res.recommended_space}` : `hf-image:${res.repository}`);
        updateRow(idx, (r) => ({
          ...r,
          inspecting: false,
          inspectError: '',
          inspected: res,
          selectedHfFile: '',
          selectedImageDeploy: chosen,
          machine: res.recommended_provider || 'radeon',
          devices: [],
        }));
        return;
      }
      const runningCloudVrams = state.catalog.providers
        .filter((p) => p.id !== 'local-gpu' && platforms[p.id]?.login === 'ready' && platforms[p.id]?.runtime === 'running')
        .map((p) => ({ id: p.id, vram: p.vram_gib }));
      const loggedInCloudVrams = state.catalog.providers
        .filter((p) => p.id !== 'local-gpu' && platforms[p.id]?.login === 'ready')
        .map((p) => ({ id: p.id, vram: p.vram_gib }));
      const primaryPool = runningCloudVrams.length ? runningCloudVrams : loggedInCloudVrams;
      const targetGpu = primaryPool.sort((a, b) => b.vram - a.vram)[0] || {
        id: 'modelscope-nvidia',
        vram: Math.max(
          ...state.release.machines.map((m) => Math.round(m.devices.reduce((s, d) => s + d.total, 0) / 1024)),
          localEngineReady ? state.local?.vram_gib || 0 : 0,
          24,
        ),
      };
      const preferred =
        res.files.find((f) => f.filename === res.preferred_file) ||
        pickBestQuantForVram(res.files, targetGpu.vram, targetGpu.id) ||
        res.files[0];

      updateRow(idx, (r) => {
        const defaultMmproj = res.recommended_mmproj?.filename || res.aux_files?.mmproj?.[0]?.filename || '';
        const draft: DraftItem = {
          ...r,
          inspecting: false,
          inspectError: '',
          inspected: res,
          selectedHfFile: preferred?.filename || '',
          selectedMmproj: defaultMmproj,
          plan: null,
        };
        const ranked = buildRankedTargets(draft);
        const best = ranked[0];
        if (best) {
          draft.machine = best.id;
          const ssh = state.release.machines.find((m) => m.id === best.id);
          draft.devices = ssh?.devices[0] ? [ssh.devices[0].uuid] : [];
          if (preferred && best.vram > 0) {
            draft.context = Math.min(
              32768,
              recommendContextForGpu(preferred.download_gib, preferred.params, best.vram, res.max_context || 131072),
            );
          }
        }
        return draft;
      });
      try {
        const planRes = await apiRequest<DeployPlanResponse>('/api/deploy/plan', {
          body: { inspected: res },
        });
        updateRow(idx, (r) => {
          if (r.inspected?.repository !== res.repository) return r;
          const next: DraftItem = { ...r, plan: planRes };
          const b = planRes.best;
          if (b && !r.userTouched && !res.preferred_file) {
            next.machine = b.machine;
            if (b.filename) next.selectedHfFile = b.filename;
            next.context = b.context;
            next.customCtxInput = '';
            const ssh = state.release.machines.find((m) => m.id === b.machine);
            next.devices = ssh?.devices[0] ? [ssh.devices[0].uuid] : [];
          }
          return next;
        });
      } catch {
        // Advisory only.
      }
    } catch (err) {
      updateRow(idx, (r) => ({
        ...r,
        inspecting: false,
        inspectError: err instanceof Error ? err.message : tx('Failed to inspect link', '解析链接失败'),
      }));
    }
  };

  const handleSubmit = async () => {
    if (!rows.length || submitting) return;
    setSubmitting(true);
    try {
      const resolvedRows: Array<{
        model: string;
        machine: string;
        context?: number;
        devices: string[];
        colab_account?: string;
        colab_gpu_order?: string[];
        placement_mode?: 'auto' | 'cohost' | 'swap';
        replace_services?: string[];
        target_colab_endpoint?: string;
      }> = [];

      for (const row of rows) {
        let finalModelId = row.model;
        let finalMachine = row.machine;

        if (row.sourceMode === 'local') {
          if (!row.localPath.trim()) {
            throw new Error(tx('Select or enter a local .gguf main model path.', '请选择或输入本机 .gguf 主权重文件路径。'));
          }
          const added = await apiRequest<{ model: { id: string } }>('/api/models/local-gguf', {
            body: {
              path: row.localPath.trim(),
              ...(row.localMmprojPath.trim() ? { mmproj_path: row.localMmprojPath.trim() } : {}),
            },
          });
          finalModelId = added.model.id;
          finalMachine = 'local-gpu';
        } else if (row.sourceMode === 'link') {
          if (!row.inspected) {
            throw new Error(tx('Inspect the pasted model or Space link first.', '请先解析粘贴的模型或 Space 链接。'));
          }
          if (row.inspected.kind === 'space') {
            finalModelId = row.inspected.preset_id || `space:${row.inspected.space_id || row.inspected.repository}`;
          } else if (row.inspected.kind === 'image_model') {
            finalModelId =
              row.selectedImageDeploy ||
              row.inspected.recommended_model ||
              `hf-image:${row.inspected.repository}`;
          } else if (
            row.inspected.kind === 'safetensors' ||
            row.inspected.kind === 'audio' ||
            row.inspected.kind === 'video_model'
          ) {
            const added = await apiRequest<{ model: { id: string } }>('/api/models/custom', {
              body: {
                repository: row.inspected.repository,
                revision: row.inspected.revision,
                engine: row.inspected.engine || row.inspected.recommended_engine?.engine || 'vllm',
                task: row.inspected.task || 'chat',
                quantization: row.inspected.quantization,
                download_gib: row.inspected.download_gib,
                min_vram_gib: row.inspected.min_vram_gib,
                max_context: row.inspected.max_context || 32768,
                family: row.inspected.family,
                license: row.inspected.license,
                metadata_source: row.inspected.metadata_source,
                source_platform: row.inspected.source_platform,
              },
            });
            finalModelId = added.model.id;
          } else {
            const file =
              row.inspected.files.find((f) => f.filename === row.selectedHfFile) || row.inspected.files[0];
            if (!file) {
              throw new Error(tx('No deployable GGUF quantization selected.', '未选择可部署的 GGUF 量化版本。'));
            }
            const chosenMmproj = row.selectedMmproj
              ? row.inspected.aux_files?.mmproj?.find((m) => m.filename === row.selectedMmproj)
              : undefined;
            const added = await apiRequest<{ model: { id: string } }>('/api/models/custom', {
              body: {
                repository: row.inspected.repository,
                revision: row.inspected.revision,
                filename: file.filename,
                bytes: file.bytes,
                sha256: file.sha256,
                shards: file.shards,
                ...(chosenMmproj ? { mmproj: chosenMmproj } : {}),
                ...(row.inspected.task && row.inspected.task !== 'chat' ? { task: row.inspected.task } : {}),
                quant: file.quant,
                params: file.params,
                min_vram_gib: file.min_vram_gib,
                max_context: row.inspected.max_context || 131072,
                family: row.inspected.family,
                license: row.inspected.license,
                metadata_source: row.inspected.metadata_source,
                source_platform: row.inspected.source_platform,
              },
            });
            finalModelId = added.model.id;
          }
        }
        const isVisualOrApp =
          finalModelId === IMAGE_MODEL_ID ||
          finalModelId.startsWith('space:') ||
          finalModelId.startsWith('hf-image:') ||
          webappPresets.some((w) => w.id === finalModelId);
        const colabOrderOverride =
          finalMachine === 'colab-a100' || (row.raceEnabled && (row.raceMachines || []).includes('colab-a100'))
            ? row.colabGpuMode === 'single' && row.colabGpuSingle
              ? [row.colabGpuSingle]
              : row.colabGpuOrder?.length
                ? row.colabGpuOrder
                : undefined
            : undefined;

        if (rows.length === 1 && row.raceEnabled && (row.raceMachines?.length ?? 0) >= 2 && !isVisualOrApp) {
          const candidates = (row.raceMachines || []).map((mid) => {
            const ssh = state.release.machines.find((m) => m.id === mid);
            return {
              machine: mid,
              devices: ssh?.devices[0] ? [ssh.devices[0].uuid] : [],
              ...((mid === 'colab-a100' || mid === 'colab-t4') && row.colabAccount
                ? { colab_account: row.colabAccount }
                : {}),
              ...(mid === 'colab-a100' && colabOrderOverride ? { colab_gpu_order: colabOrderOverride } : {}),
            };
          });
          await apiRequest('/api/deployments/race', {
            body: {
              model: finalModelId,
              context: row.context,
              candidates,
              win_on: row.raceWinOn || 'gpu_acquired',
              auto_fallback: true,
              placement_mode: 'auto',
            },
          });
          onNotify(
            tx(
              `Started ${candidates.length}-node parallel GPU race`,
              `已发起 ${candidates.length} 路多卡并发竞速部署，率先抢到算力的节点将自动胜出`,
            ),
          );
          onSubmitted();
          return;
        }

        resolvedRows.push({
          model: finalModelId,
          machine: finalMachine,
          context: isVisualOrApp ? undefined : row.context,
          devices: row.devices,
          ...((finalMachine === 'colab-a100' || finalMachine === 'colab-t4') && row.colabAccount
            ? { colab_account: row.colabAccount }
            : {}),
          ...(colabOrderOverride ? { colab_gpu_order: colabOrderOverride } : {}),
          ...(row.placementMode ? { placement_mode: row.placementMode } : {}),
          ...(row.placementMode === 'swap' && row.replaceServices?.length ? { replace_services: row.replaceServices } : {}),
          ...(row.targetColabEndpoint ? { target_colab_endpoint: row.targetColabEndpoint } : {}),
        });
      }

      await apiRequest('/api/deployments', { body: { rows: resolvedRows } });
      const firstMode = resolvedRows[0]?.placement_mode;
      onNotify(
        firstMode === 'swap'
          ? tx('Warm swap submitted: unloading old model while keeping GPU alive', '已提交原地换模：卸载旧模型并保留热卡加载新模型')
          : firstMode === 'cohost'
            ? tx('Co-host deployment submitted on warm GPU', '已提交同卡共存部署（不打断现有服务）')
            : tx(
                `Submitted ${resolvedRows.length} deployment job${resolvedRows.length > 1 ? 's' : ''}`,
                `已提交 ${resolvedRows.length} 项部署任务`,
              ),
      );
      onSubmitted();
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to submit deployment', '提交部署失败'), 'error');
    } finally {
      setSubmitting(false);
    }
  };

  const row = rows[safeIdx];
  if (!row) return null;

  const spec = getRowModelSpec(row);
  const rankedTargets = buildRankedTargets(row);
  const chosenTarget = rankedTargets.find((t) => t.id === row.machine) || rankedTargets[0];
  const est =
    spec.isImage || spec.isWebApp
      ? null
      : estimateVram(spec.weightsGib, spec.params, row.context, spec.maxContext);
  const smartCtx =
    !spec.isImage && !spec.isWebApp && chosenTarget && chosenTarget.vram > 0
      ? recommendContextForGpu(spec.weightsGib, spec.params, chosenTarget.vram, spec.maxContext)
      : 8192;
  const sshMachine = state.release.machines.find((m) => m.id === row.machine);
  const isCustomCtx = !CONTEXT_PRESETS.includes(row.context);
  const showContextStep =
    !spec.isImage &&
    !spec.isWebApp &&
    (row.sourceMode === 'library' || row.sourceMode === 'local' || Boolean(row.inspected));
  const isPlanActive = Boolean(
    row.plan?.best &&
      row.machine === row.plan.best.machine &&
      row.context === row.plan.best.context &&
      (row.sourceMode !== 'link' || row.selectedHfFile === row.plan.best.filename),
  );
  const isColabSelected = row.machine === 'colab-a100' || row.machine === 'colab-t4';
  const colabOpts = state.colab_settings;
  const colabSnap = isColabSelected ? platforms[row.machine] || platforms['colab-a100'] || platforms['colab-t4'] : undefined;
  const readyColabAccs = (colabSnap?.accounts || []).filter((a) => a.login === 'ready');
  const freeColabCount = readyColabAccs.filter(
    (a) => a.tier === 'free' || (a.balance !== null && a.balance < 0.5),
  ).length;
  const colabMeta = isColabSelected ? getColabEligibility(row, est?.totalGib) : null;
  const currentPoolOrder =
    row.colabGpuOrder?.length
      ? row.colabGpuOrder
      : colabOpts?.gpu_order?.length
        ? colabOpts.gpu_order
        : ['G4', 'A100', 'H100', 'L4'];

  const saveInlineColabSettings = async (patch: Partial<NonNullable<typeof colabOpts>>) => {
    setSavingColabInline(true);
    try {
      await apiRequest('/api/compute/colab/settings', {
        body: {
          gpu_order: colabOpts?.gpu_order || ['G4', 'A100', 'H100', 'L4'],
          keepalive_enabled: colabOpts?.keepalive_enabled !== false,
          idle_release_sec: colabOpts?.idle_release_sec ?? 3600,
          min_ccu_floor: colabOpts?.min_ccu_floor ?? 2.0,
          release_on_stop: colabOpts?.release_on_stop !== false,
          drive_cache: colabOpts?.drive_cache !== false,
          disabled_accounts: colabOpts?.disabled_accounts || [],
          ...patch,
        },
      });
      await onRefreshState();
      onNotify(tx('Saved default Colab scheduling policy', '已保存 Colab 默认调度策略'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to save Colab policy', '保存 Colab 策略失败'), 'error');
    } finally {
      setSavingColabInline(false);
    }
  };

  const moveInlineColabGpu = (index: number, delta: number) => {
    const next = [...currentPoolOrder];
    const target = index + delta;
    if (target < 0 || target >= next.length) return;
    [next[index], next[target]] = [next[target], next[index]];
    updateRow(safeIdx, (r) => ({ ...r, colabGpuMode: 'pool', colabGpuOrder: next }));
  };

  const toggleInlineColabGpu = (gpuId: string, add: boolean) => {
    if (add) {
      if (currentPoolOrder.includes(gpuId)) return;
      updateRow(safeIdx, (r) => ({ ...r, colabGpuMode: 'pool', colabGpuOrder: [...currentPoolOrder, gpuId] }));
    } else if (currentPoolOrder.length > 1) {
      updateRow(safeIdx, (r) => ({
        ...r,
        colabGpuMode: 'pool',
        colabGpuOrder: currentPoolOrder.filter((g) => g !== gpuId),
      }));
    }
  };

  const selectedModelInfo = row.sourceMode === 'library' ? validModels.find((m) => m.id === row.model) : undefined;
  const planSummaryNote = row.plan?.best
    ? tx(
        `Recommended · ${row.plan.best.quant}${row.plan.best.vram_estimate.exact_kv ? '· Exact KV' : ''}`,
        `已套用推荐 · ${row.plan.best.quant}${row.plan.best.vram_estimate.exact_kv ? '· 精确KV' : ''}`,
      )
    : '';

  const rowTabTitle = (r: DraftItem, i: number) => {
    if (r.sourceMode === 'local') {
      const base = r.localPath.split(/[\\/]/).pop();
      return base || tx(`Local #${i + 1}`, `本地模型 #${i + 1}`);
    }
    if (r.sourceMode === 'link') {
      return r.inspected?.repository?.split('/').pop() || r.linkInput.split('/').pop() || tx(`Link #${i + 1}`, `链接 #${i + 1}`);
    }
    if (r.model === IMAGE_MODEL_ID) return 'Qwen-Image ComfyUI';
    const m = validModels.find((x) => x.id === r.model);
    return m ? tModelName(m.id, m.name).split('·')[0].trim() : r.model.replace(/^ollama:/, '');
  };

  return (
    <div className="mx-auto flex min-h-0 w-full max-w-[1120px] flex-1 flex-col">
      {/* Multi-item Tab Bar (ONLY rendered when user adds 2+ parallel deployments) */}
      {rows.length > 1 && (
        <div className="mb-4 flex flex-wrap items-center gap-1.5">
          {rows.map((r, i) => {
            const active = i === safeIdx;
            return (
              <div
                key={r.key}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[14px] font-medium transition ${
                  active
                    ? 'border-ink solid'
                    : 'border-line bg-surface text-ink-2 hover:border-ink hover:text-ink'
                }`}
              >
                <button
                  type="button"
                  onClick={() => setActiveIdx(i)}
                  className="max-w-[180px] truncate"
                >
                  #{i + 1} {rowTabTitle(r, i)}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setRows((p) => p.filter((_, idx2) => idx2 !== i));
                    setActiveIdx((prev) => Math.max(0, prev >= i ? prev - 1 : prev));
                  }}
                  className={`rounded p-0.5 ${active ? 'hover:bg-surface/20' : 'hover:bg-err-soft hover:text-err'}`}
                  aria-label={tx(`Remove item #${i + 1}`, `移除部署项 #${i + 1}`)}
                >
                  <HugeiconsIcon icon={Cancel01Icon} className="h-3 w-3" />
                </button>
              </div>
            );
          })}
          {rows.length < 8 && (
            <button
              type="button"
              onClick={() => {
                const fresh = makeRow();
                setRows((p) => {
                  const next = [...p, fresh];
                  setActiveIdx(next.length - 1);
                  return next;
                });
                if (fresh.model) void requestPlanForModel(fresh.key, fresh.model, true);
              }}
              className="inline-flex items-center gap-1 rounded-lg border border-dashed border-line-2 bg-surface px-2.5 py-1 text-[14px] font-medium text-ink-3 transition hover:border-ink hover:text-ink"
            >
              <HugeiconsIcon icon={PlusSignIcon} className="h-3.5 w-3.5" />
              {tx('Add Item', '再加一项')}
            </button>
          )}
        </div>
      )}

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 overflow-hidden lg:grid-cols-12 lg:items-stretch">
        {/* LEFT COLUMN: Model Source + Context & VRAM Composition */}
        <div className="space-y-3.5 lg:col-span-6 lg:min-h-0 lg:overflow-y-auto lg:pr-1">
          <section className="surface-card space-y-3.5 p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-[14px] font-semibold text-ink">{tx('1. Model Source', '1. 模型来源')}</span>
              <div className="inline-flex rounded-lg border border-line bg-surface-2 p-0.5 text-[14px]">
                <button
                  type="button"
                  onClick={() =>
                    updateRow(safeIdx, (r) => {
                      const next: DraftItem = { ...r, sourceMode: 'library' };
                      if (r.sourceMode === 'local' || (next.machine === 'local-gpu' && !localEngineReady)) {
                        const ranked = buildRankedTargets(next);
                        const best =
                          (next.plan?.best && ranked.find((t) => t.id === next.plan!.best!.machine && t.fitsVram)) ||
                          ranked.find((t) => t.loggedIn && t.fitsVram) ||
                          ranked[0];
                        if (best) {
                          next.machine = best.id;
                          const ssh = state.release.machines.find((m) => m.id === best.id);
                          next.devices = ssh?.devices[0] ? [ssh.devices[0].uuid] : [];
                        }
                      }
                      return next;
                    })
                  }
                  className={`rounded-lg px-2.5 py-1 font-medium transition ${
                    row.sourceMode === 'library'
                      ? 'solid'
                      : 'text-ink-3 hover:text-ink'
                  }`}
                >
                  {tx('Library', '模型库')}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    updateRow(safeIdx, (r) => {
                      const next: DraftItem = { ...r, sourceMode: 'link' };
                      if (r.sourceMode === 'local' && !localEngineReady) {
                        const ranked = buildRankedTargets(next);
                        const best = ranked.find((t) => t.loggedIn && t.fitsVram) || ranked[0];
                        if (best) next.machine = best.id;
                      }
                      return next;
                    })
                  }
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 font-medium transition ${
                    row.sourceMode === 'link'
                      ? 'solid'
                      : 'text-ink-3 hover:text-ink'
                  }`}
                >
                  <HugeiconsIcon icon={Link02Icon} className="h-3 w-3" />
                  {tx('Paste Link', '粘贴链接')}
                </button>
                <button
                  type="button"
                  onClick={() =>
                    updateRow(safeIdx, (r) => ({
                      ...r,
                      sourceMode: 'local',
                      machine: 'local-gpu',
                    }))
                  }
                  className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 font-medium transition ${
                    row.sourceMode === 'local'
                      ? 'solid'
                      : 'text-ink-3 hover:text-ink'
                  }`}
                >
                  <HugeiconsIcon icon={FolderOpenIcon} className="h-3 w-3" />
                  {tx('Local GGUF', '本地 GGUF')}
                </button>
              </div>
            </div>

            {row.sourceMode === 'library' && (
              <div className="space-y-2.5">
                <select
                  value={row.model}
                  onChange={(e) => {
                    const nextModel = e.target.value;
                    const rowKey = row.key;
                    updateRow(safeIdx, (r) => {
                      const info = validModels.find((m) => m.id === nextModel);
                      const draft: DraftItem = {
                        ...r,
                        model: nextModel,
                        context: info?.default_context ?? 8192,
                        customCtxInput: '',
                        plan: null,
                        colabGpuMode: undefined,
                        colabGpuSingle: undefined,
                        userTouched: false,
                      };
                      const nextTargets = buildRankedTargets(draft);
                      if (!nextTargets.some((t) => t.id === draft.machine && t.fitsVram && t.loggedIn)) {
                        const best = nextTargets[0];
                        if (best) {
                          draft.machine = best.id;
                          const ssh = state.release.machines.find((m) => m.id === best.id);
                          draft.devices = ssh?.devices[0] ? [ssh.devices[0].uuid] : [];
                        }
                      }
                      return draft;
                    });
                    void requestPlanForModel(rowKey, nextModel, true);
                  }}
                  className="w-full rounded-lg border border-line-2 bg-surface px-3.5 py-2.5 text-[14px] font-medium text-ink outline-none transition focus:border-ink"
                >
                  {localOllamaModels.length > 0 && (
                    <optgroup label={tx('Installed Locally (Ollama)', '本机已安装（Ollama）')}>
                      {localOllamaModels.map((m) => (
                        <option key={`ollama:${m.name}`} value={`ollama:${m.name}`}>
                          {m.name} {m.size_gib ? `· ${m.size_gib} GB` : ''}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  <optgroup label={tx('Text & Multimodal Models (Curated & HF Saved)', '文字与多模态模型（精选 & HF 收藏）')}>
                    {validModels.map((m) => (
                      <option key={m.id} value={m.id}>
                        {tModelName(m.id, m.name)} ·{''}
                        {m.download_gib
                          ? tx(`Weights ${m.download_gib}G`, `权重 ${m.download_gib}G`)
                          : tx(`Needs ${m.min_vram_gib}G`, `需 ${m.min_vram_gib}G`)}
                      </option>
                    ))}
                  </optgroup>
                  <optgroup label={tx('Image Gen & Space Apps', '文生图与 Space 应用')}>
                    {webappPresets.map((w) => (
                      <option key={w.id} value={w.id}>
                        {tWebAppTitle(w.id, w.title)} · {w.platform}
                      </option>
                    ))}
                    <option value={IMAGE_MODEL_ID}>Qwen-Image 2.1 Turbo · ComfyUI</option>
                  </optgroup>
                </select>

                {selectedModelInfo && (
                  <div className="space-y-1 rounded-lg bg-surface-2 px-3 py-2 text-[14px] text-ink-3">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {(selectedModelInfo.uses || []).slice(0, 3).map((useTag) => (
                        <span
                          key={useTag}
                          className="rounded bg-surface px-1.5 py-0.5 text-[14px] font-medium text-ink-2 ring-1 ring-line"
                        >
                          {tTag(useTag)}
                        </span>
                      ))}
                      {(selectedModelInfo.vision || selectedModelInfo.mmproj_filename) && (
                        <span className="rounded bg-ok-soft px-1.5 py-0.5 text-[14px] font-medium text-ok">
                          {tx('Vision', '可看图')}
                        </span>
                      )}
                      {selectedModelInfo.engine && selectedModelInfo.engine !== 'llama.cpp' && (
                        <span className="rounded bg-info-soft px-1.5 py-0.5 font-mono text-[14px] font-medium text-info">
                          {selectedModelInfo.engine}
                        </span>
                      )}
                      <span className="ml-auto font-mono text-[14px] text-ink-4">
                        {selectedModelInfo.quant ? `${selectedModelInfo.quant} · ` : ''}
                        {tx(`Min ${selectedModelInfo.min_vram_gib}G`, `需 ${selectedModelInfo.min_vram_gib}G`)}
                      </span>
                    </div>
                    {selectedModelInfo.description && (
                      <p className="truncate text-[14px] text-ink-3">
                        {tModelDesc(selectedModelInfo.id, selectedModelInfo.description)}
                      </p>
                    )}
                  </div>
                )}
              </div>
            )}

            {row.sourceMode === 'link' && (
              <LinkInspectPanel
                row={row}
                idx={safeIdx}
                chosenTarget={chosenTarget}
                updateRow={updateRow}
                inspectInlineLink={inspectInlineLink}
                buildRankedTargets={buildRankedTargets}
              />
            )}

            {row.sourceMode === 'local' && (
              <div className="space-y-3 rounded-lg border border-line bg-surface-2 p-3.5 text-[14px]">
                <div className="space-y-2">
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={row.localPath}
                      onChange={(e) => updateRow(safeIdx, (r) => ({ ...r, localPath: e.target.value }))}
                      placeholder={tx('Local main weights path, e.g. D:/Models/model-Q4_K_M.gguf', '本机主权重路径，例如 D:/Models/model-Q4_K_M.gguf')}
                      className="min-w-0 flex-1 rounded-lg border border-line-2 bg-surface px-3 py-2 font-mono text-[14px] text-ink outline-none focus:border-ink"
                    />
                    <button
                      type="button"
                      disabled={pickingLocal !== null}
                      onClick={() => void pickLocalFile(safeIdx, 'main')}
                      className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-line-2 bg-surface px-3 py-2 text-[14px] font-medium text-ink transition hover:border-ink disabled:opacity-45"
                    >
                      {pickingLocal === 'main' ? (
                        <HugeiconsIcon icon={Loading03Icon} className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <HugeiconsIcon icon={FolderOpenIcon} className="h-3.5 w-3.5" />
                      )}
                      {tx('Browse…', '浏览…')}
                    </button>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={row.localMmprojPath}
                      onChange={(e) => updateRow(safeIdx, (r) => ({ ...r, localMmprojPath: e.target.value }))}
                      placeholder={tx('Optional: vision projector mmproj-.gguf path in same folder', '可选：同目录视觉编码器 mmproj-.gguf 路径')}
                      className="min-w-0 flex-1 rounded-lg border border-line-2 bg-surface px-3 py-2 font-mono text-[14px] text-ink outline-none focus:border-ink"
                    />
                    <button
                      type="button"
                      disabled={pickingLocal !== null}
                      onClick={() => void pickLocalFile(safeIdx, 'mmproj')}
                      className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-line-2 bg-surface px-3 py-2 text-[14px] font-medium text-ink-2 transition hover:border-ink hover:text-ink disabled:opacity-45"
                    >
                      {pickingLocal === 'mmproj' ? (
                        <HugeiconsIcon icon={Loading03Icon} className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <HugeiconsIcon icon={FolderOpenIcon} className="h-3.5 w-3.5" />
                      )}
                      {tx('Browse…', '浏览…')}
                    </button>
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-between gap-2 text-[14px] text-ink-3">
                  <span>
                    {tx(
                      'Served directly by local llama-server with zero download. Click Deploy below or read exact VRAM first.',
                      '免下载由本机 llama-server 直接托管，可直接点击下方「立即部署」或先读取权重头',
                    )}
                  </span>
                  <button
                    type="button"
                    disabled={!row.localPath.trim() || importingLocalRow}
                    onClick={() => void registerLocalRow(safeIdx)}
                    className="inline-flex items-center gap-1 rounded-lg border border-line-2 bg-surface px-2.5 py-1 text-[14px] font-medium text-ink hover:border-ink disabled:opacity-40"
                  >
                    {importingLocalRow && <HugeiconsIcon icon={Loading03Icon} className="h-3 w-3 animate-spin" />}
                    {tx('Read Exact VRAM', '读取精确显存')}
                  </button>
                </div>
              </div>
            )}
          </section>

          {showContextStep && (
            <section className="surface-card space-y-3 p-4">
              <ContextStep
                row={row}
                idx={safeIdx}
                spec={spec}
                chosenTarget={chosenTarget}
                est={est}
                smartCtx={smartCtx}
                isCustomCtx={isCustomCtx}
                updateRow={updateRow}
              />

              {row.inspected?.aux_files?.mmproj?.length ? (
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line pt-3 text-[14px]">
                  <span className="font-medium text-ink-2">{tx('Vision Projector (mmproj)', '视觉编码器（mmproj）')}</span>
                  <select
                    value={row.selectedMmproj ?? ''}
                    onChange={(e) =>
                      updateRow(safeIdx, (r) => ({ ...r, selectedMmproj: e.target.value, userTouched: true }))
                    }
                    className="max-w-[280px] rounded-lg border border-line-2 bg-surface px-2.5 py-1 font-mono text-[14px] text-ink outline-none focus:border-ink"
                  >
                    {row.inspected.aux_files.mmproj.map((m) => (
                      <option key={m.filename} value={m.filename}>
                        {m.filename} ({m.download_gib}G)
                      </option>
                    ))}
                    <option value="">{tx('Do not attach vision projector', '不挂载视觉编码器')}</option>
                  </select>
                </div>
              ) : null}
            </section>
          )}
        </div>

        {/* RIGHT COLUMN: Live Compute Targets + Colab Policy */}
        <div className="space-y-3.5 lg:col-span-6 lg:min-h-0 lg:overflow-y-auto lg:pr-1">
          <section className="surface-card space-y-3.5 p-4">
            {/* Actionable Optimal Suggestion (ONLY shown when user drifted away from planner recommendation) */}
            {row.plan?.best && !isPlanActive && showContextStep && (
              <div className="flex items-center justify-between gap-2 rounded-lg border border-ok-line bg-ok-soft/60 px-3 py-2">
                <div className="min-w-0 text-[14px] text-ok">
                  <div className="flex items-center gap-1.5 font-medium">
                    <HugeiconsIcon icon={SparklesIcon} className="h-3.5 w-3.5 shrink-0 text-ok" />
                    <span className="truncate">
                      {tx('Recommended:', '推荐：')}
                      {tPlanSummary(row.plan.best.summary, row.plan.best.machine)}
                    </span>
                  </div>
                  {row.plan.best.reasons.length > 0 && (
                    <div className="mt-0.5 truncate text-[14px] text-ok/80">
                      {row.plan.best.reasons.map((rsn) => tPlanReason(rsn)).join('·')}
                    </div>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => {
                    const best: DeployPlanItem = row.plan!.best!;
                    updateRow(safeIdx, (r) => {
                      const ssh = state.release.machines.find((m) => m.id === best.machine);
                      return {
                        ...r,
                        machine: best.machine,
                        context: best.context,
                        colabGpuMode: best.machine === 'colab-t4' ? 'single' : best.machine === 'colab-a100' ? 'pool' : r.colabGpuMode,
                        colabGpuSingle: best.machine === 'colab-t4' ? 'T4' : r.colabGpuSingle,
                        customCtxInput: '',
                        ...(r.sourceMode === 'link' && best.filename ? { selectedHfFile: best.filename } : {}),
                        devices: ssh?.devices[0] ? [ssh.devices[0].uuid] : [],
                      };
                    });
                  }}
                  className="shrink-0 rounded-lg bg-ok px-2.5 py-1 text-[14px] font-medium text-white transition hover:bg-ok"
                >
                  {tx('Apply', '套用')}
                </button>
              </div>
            )}

            <ComputeTargetStep
              row={row}
              idx={safeIdx}
              rankedTargets={rankedTargets}
              localEngineReady={localEngineReady}
              sshMachines={state.release.machines}
              sshMachine={sshMachine}
              isPlanActive={isPlanActive}
              planSummaryNote={planSummaryNote}
              canRace={rows.length === 1 && !spec.isImage && !spec.isWebApp && !spec.isOllama && row.sourceMode !== 'local'}
              placement={placementCheck}
              swapTargetTitle={row.swapFromTitle || swapTargetService?.title || ''}
              onOpenCompute={onOpenCompute}
              updateRow={updateRow}
            />

            {(() => {
              const radeonSnap = platforms['radeon'];
              const rPs = radeonSnap?.pool_status;
              const rCongested = Boolean(
                row.machine === 'radeon' &&
                  !row.raceEnabled &&
                  radeonSnap?.login === 'ready' &&
                  radeonSnap?.runtime !== 'running' &&
                  (String(rPs?.state || '').toLowerCase() === 'full' || typeof rPs?.queue_position === 'number'),
              );
              const canRaceNow =
                rows.length === 1 && !spec.isImage && !spec.isWebApp && !spec.isOllama && row.sourceMode !== 'local';
              const altFit = rankedTargets.filter((t) => t.id !== 'radeon' && t.loggedIn && t.fitsVram);
              if (!rCongested || !canRaceNow || altFit.length === 0) return null;
              const waitMin = typeof rPs?.estimated_wait_minutes === 'number' ? Math.round(rPs.estimated_wait_minutes) : null;
              const suggestedRaceIds = [altFit[0].id, 'radeon', ...(altFit[1] ? [altFit[1].id] : [])];
              return (
                <div className="flex items-center justify-between gap-2.5 rounded-lg border border-warn-line bg-warn-soft/55 px-3 py-2 text-[13px] text-warn">
                  <div className="min-w-0 leading-snug">
                    <div className="font-medium">
                      {waitMin
                        ? tx(
                            `Radeon pool is full (~${waitMin} min wait). Race idle GPUs instead?`,
                            `Radeon 当前满员排队（预计约 ${waitMin} 分钟），推荐开启多卡竞速`,
                          )
                        : tx(
                            'Radeon pool is full. Race idle GPUs in parallel so you do not wait hours.',
                            'Radeon 当前池已满，可开启多卡并发竞速，其他卡抢先开机后自动撤掉 Radeon 队列。',
                          )}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      updateRow(safeIdx, (r) => ({
                        ...r,
                        raceEnabled: true,
                        raceMachines: suggestedRaceIds,
                        raceWinOn: 'gpu_acquired',
                        userTouched: true,
                      }))
                    }
                    className="shrink-0 rounded-md bg-warn px-2.5 py-1 text-[12px] font-medium text-white hover:opacity-90"
                  >
                    {tx('Enable Race', '一键多卡竞速')}
                  </button>
                </div>
              );
            })()}

            {isColabSelected && colabMeta && (
              <div className="rounded-lg border border-line bg-surface-2 px-3 py-2.5 text-[14px] text-ink-2">
                <div className="flex items-center justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => setColabPanelOpen((v) => !v)}
                    className="inline-flex min-w-0 items-center gap-1.5 text-left font-medium text-ink hover:opacity-80"
                  >
                    {colabPanelOpen ? (
                      <HugeiconsIcon icon={ArrowDown01Icon} className="h-3.5 w-3.5 shrink-0 text-ink-3" />
                    ) : (
                      <HugeiconsIcon icon={ArrowRight01Icon} className="h-3.5 w-3.5 shrink-0 text-ink-3" />
                    )}
                    <span className="shrink-0">{tx('Colab GPU', 'Colab 卡型')}</span>
                    <span className="truncate font-normal text-ink-3">
                      {colabMeta.isFreeT4
                        ? tx('Free T4 (15G)', '免费 T4 (15G)')
                        : colabMeta.mode === 'single'
                          ? tx(`Pinned ${colabMeta.singleGpu} (${colabMeta.effectiveVram}G)`, `指定 ${colabMeta.singleGpu} (${colabMeta.effectiveVram}G)`)
                          : tx(`Pool ${colabMeta.order.join('›')}`, `轮询 ${colabMeta.order.join('›')}`)}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setColabPanelOpen((v) => !v)}
                    className="shrink-0 text-[14px] font-medium text-ink underline-offset-2 hover:underline"
                  >
                    {colabPanelOpen ? tx('Collapse', '收起') : tx('GPU / Policy', '切换卡型 / 策略')}
                  </button>
                </div>

                {colabPanelOpen && (
                <div className="mt-2.5 space-y-2.5 border-t border-line pt-2.5">
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-medium text-ink-2">{tx('Allocation Mode', '分配方式')}</span>
                    <div className="inline-flex rounded-lg border border-line-2 bg-surface p-0.5 text-[14px]">
                      <button
                        type="button"
                        onClick={() =>
                          updateRow(safeIdx, (r) => ({
                            ...r,
                            machine: 'colab-a100',
                            colabGpuMode: 'pool',
                            userTouched: true,
                          }))
                        }
                        className={`rounded px-2 py-0.5 font-medium transition ${
                          colabMeta.mode === 'pool'
                            ? 'solid'
                            : 'text-ink-3 hover:text-ink'
                        }`}
                      >
                        {tx('Pool Fallback (Recommended)', '轮询抢卡（推荐）')}
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          const defaultSingle =
                            row.colabGpuSingle ||
                            (row.machine === 'colab-t4' ? 'T4' : colabMeta.activeEligible[0] || 'A100');
                          updateRow(safeIdx, (r) => ({
                            ...r,
                            machine: defaultSingle === 'T4' ? 'colab-t4' : 'colab-a100',
                            colabGpuMode: 'single',
                            colabGpuSingle: defaultSingle,
                            userTouched: true,
                          }));
                        }}
                        className={`rounded px-2 py-0.5 font-medium transition ${
                          colabMeta.mode === 'single'
                            ? 'solid'
                            : 'text-ink-3 hover:text-ink'
                        }`}
                      >
                        {tx('Single GPU', '指定单卡')}
                      </button>
                    </div>
                  </div>

                  {colabMeta.mode === 'single' ? (
                    <div className="grid grid-cols-5 gap-1.5">
                      {COLAB_GPU_SPECS.map((gpu) => {
                        const picked = colabMeta.singleGpu === gpu.id;
                        const ineligible = Boolean(
                          !gpu.free && colabMeta.eligibleSet && !colabMeta.eligibleSet.has(gpu.id),
                        );
                        const vramShort = Boolean(est && est.totalGib > gpu.vram * 1.05);
                        return (
                          <button
                            key={gpu.id}
                            type="button"
                            onClick={() =>
                              updateRow(safeIdx, (r) => ({
                                ...r,
                                machine: gpu.free ? 'colab-t4' : 'colab-a100',
                                colabGpuMode: 'single',
                                colabGpuSingle: gpu.id,
                                userTouched: true,
                              }))
                            }
                            title={
                              ineligible
                                ? tx(
                                    `Selected account tier does not include ${gpu.id} (typically requires ${gpu.tierHint})`,
                                    `当前已选/可用账号权限不含 ${gpu.id}（通常需 ${gpu.tierHint}）`,
                                  )
                                : vramShort
                                  ? tx(
                                      `${gpu.id} (${gpu.vram}GB) may be too small for this model (~${est?.totalGib}G needed)`,
                                      `${gpu.id} (${gpu.vram}GB) 对当前模型显存偏小（需 ~${est?.totalGib}G）`,
                                    )
                                  : gpu.free
                                    ? tx(
                                        'Google Colab Free T4 (15GB): prioritizes free accounts at 0 CU/h',
                                        'Google Colab 免费 T4 (15GB)，优先用免费号且 0 CU/h',
                                      )
                                    : tx(`Request ${gpu.id} (${gpu.vram}GB) directly`, `直接申请 ${gpu.id} (${gpu.vram}GB)`)
                            }
                            className={`flex flex-col items-center rounded-lg border px-1.5 py-1.5 transition ${
                              picked
                                ? ineligible
                                  ? 'border-err bg-err-soft text-err'
                                  : gpu.free
                                    ? 'border-ok bg-ok text-white'
                                    : 'border-ink solid'
                                : ineligible || vramShort
                                  ? 'border-dashed border-line-2 bg-surface/50 text-ink-4 hover:border-ink-4'
                                  : gpu.free
                                    ? 'border-ok-line bg-ok-soft/50 text-ok hover:border-ok'
                                    : 'border-line-2 bg-surface text-ink hover:border-ink'
                            }`}
                          >
                            <span className="font-mono text-[14px] font-semibold">{gpu.label}</span>
                            <span
                              className={`font-mono text-[14px] ${
                                picked
                                  ? ineligible
                                    ? 'text-err'
                                    : gpu.free
                                      ? 'text-white/85'
                                      : 'opacity-75'
                                  : gpu.free && !vramShort
                                    ? 'text-ok'
                                    : 'text-ink-4'
                              }`}
                            >
                              {ineligible
                                ? tx(`${gpu.vram}G·Locked`, `${gpu.vram}G·无权`)
                                : gpu.free
                                  ? vramShort
                                    ? tx('15G·Small', '15G·偏小')
                                    : tx('15G·Free', '15G·免费')
                                  : vramShort
                                    ? tx(`${gpu.vram}G·Small`, `${gpu.vram}G·偏小`)
                                    : `${gpu.vram}G`}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-1">
                        {currentPoolOrder.map((gpuId, gIdx) => {
                          const ineligible = Boolean(colabMeta.eligibleSet && !colabMeta.eligibleSet.has(gpuId));
                          const vram = COLAB_VRAM_MAP[gpuId];
                          return (
                            <span
                              key={gpuId}
                              title={
                                ineligible
                                  ? tx(
                                      `Not allowed by current tier; skipped automatically during fallback`,
                                      `当前账号权限不含 ${gpuId}，轮询时会自动跳过不浪费请求`,
                                    )
                                  : `${gpuId}${vram ? ` (${vram}GB)` : ''}`
                              }
                              className={`inline-flex items-center gap-0.5 rounded-lg border px-1.5 py-0.5 font-mono text-[14px] ${
                                ineligible
                                  ? 'border-dashed border-line-2 bg-surface/60 text-ink-4'
                                  : 'border-line-2 bg-surface text-ink'
                              }`}
                            >
                              <button
                                type="button"
                                disabled={gIdx === 0}
                                onClick={() => moveInlineColabGpu(gIdx, -1)}
                                className="text-ink-4 hover:text-ink disabled:opacity-25"
                                aria-label={tx(`Move ${gpuId} earlier`, `前移 ${gpuId}`)}
                              >
                                <HugeiconsIcon icon={ArrowLeft01Icon} className="h-2.5 w-2.5" />
                              </button>
                              <span className={`px-0.5 font-semibold ${ineligible ? 'line-through' : ''}`}>
                                {gpuId}
                              </span>
                              {vram && <span className="text-[14px] text-ink-4">{vram}G</span>}
                              {ineligible && <span className="font-sans text-[14px] text-warn">{tx('Skip', '跳过')}</span>}
                              <button
                                type="button"
                                disabled={gIdx === currentPoolOrder.length - 1}
                                onClick={() => moveInlineColabGpu(gIdx, 1)}
                                className="text-ink-4 hover:text-ink disabled:opacity-25"
                                aria-label={tx(`Move ${gpuId} later`, `后移 ${gpuId}`)}
                              >
                                <HugeiconsIcon icon={ArrowRight01Icon} className="h-2.5 w-2.5" />
                              </button>
                              {currentPoolOrder.length > 1 && (
                                <button
                                  type="button"
                                  onClick={() => toggleInlineColabGpu(gpuId, false)}
                                  className="ml-0.5 text-ink-4 hover:text-err"
                                  aria-label={tx(`Remove ${gpuId}`, `移除 ${gpuId}`)}
                                >
                                  <HugeiconsIcon icon={Cancel01Icon} className="h-2.5 w-2.5" />
                                </button>
                              )}
                            </span>
                          );
                        })}
                        {COLAB_GPU_SPECS.filter((g) => !g.free && !currentPoolOrder.includes(g.id)).map((g) => (
                          <button
                            key={g.id}
                            type="button"
                            onClick={() => toggleInlineColabGpu(g.id, true)}
                            className="rounded-lg border border-dashed border-line-2 bg-surface px-1.5 py-0.5 font-mono text-[14px] text-ink-3 hover:border-ink hover:text-ink"
                          >
                            + {g.id}
                          </button>
                        ))}
                        <button
                          type="button"
                          onClick={() =>
                            updateRow(safeIdx, (r) => ({
                              ...r,
                              machine: 'colab-t4',
                              colabGpuMode: 'single',
                              colabGpuSingle: 'T4',
                              userTouched: true,
                            }))
                          }
                          className="rounded-lg border border-ok-line bg-ok-soft/70 px-1.5 py-0.5 font-sans text-[14px] font-medium text-ok hover:border-ok"
                          title={tx('Switch to Free T4 (15GB), 0 CU/h', '切到免费 T4 (15GB)，0 CU/h')}
                        >
                          {tx('Free T4 (15G)', '切免费 T4 (15G)')}
                        </button>
                      </div>
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[14px] text-ink-4">
                        <span>
                          {colabMeta.eligibleSet
                            ? tx(
                                'GPUs are tagged by your subscription tier; ineligible cards are skipped automatically.',
                                '已按账号订阅权限自动标记可用卡型；Pro 账号轮询时自动跳过无权卡',
                              )
                            : tx(
                                'Tries GPUs in priority order and boots the first available one; skips unsupported tiers automatically.',
                                '按顺序依次尝试，优先抢到的卡自动启动；不同订阅账号会自动跳过无权卡',
                              )}
                        </span>
                        {row.colabGpuOrder &&
                          JSON.stringify(row.colabGpuOrder) !== JSON.stringify(colabOpts?.gpu_order || []) && (
                            <button
                              type="button"
                              disabled={savingColabInline}
                              onClick={() => void saveInlineColabSettings({ gpu_order: currentPoolOrder })}
                              className="inline-flex shrink-0 items-center gap-1 rounded border border-line-2 bg-surface px-2 py-0.5 font-medium text-ink hover:border-ink disabled:opacity-45"
                            >
                              <HugeiconsIcon icon={Tick02Icon} className="h-3 w-3" />
                              {tx('Save Default', '存为默认')}
                            </button>
                          )}
                      </div>
                    </div>
                  )}
                </div>

                <div className="border-t border-line pt-2 text-[14px]">
                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => setColabExpanded((v) => !v)}
                      className="inline-flex min-w-0 items-center gap-1.5 text-left font-medium text-ink hover:opacity-80"
                    >
                      {colabExpanded ? (
                        <HugeiconsIcon icon={ArrowDown01Icon} className="h-3.5 w-3.5 shrink-0 text-ink-3" />
                      ) : (
                        <HugeiconsIcon icon={ArrowRight01Icon} className="h-3.5 w-3.5 shrink-0 text-ink-3" />
                      )}
                      <span className="shrink-0">{tx('Accounts & Keepalive', '账号与保活')}</span>
                      <span className="truncate font-normal text-ink-3">
                        {row.colabAccount
                          ? tx(
                              `Pinned · ${readyColabAccs.find((a) => a.id === row.colabAccount)?.label || row.colabAccount}`,
                              `指定 · ${readyColabAccs.find((a) => a.id === row.colabAccount)?.label || row.colabAccount}`,
                            )
                          : row.machine === 'colab-t4'
                            ? tx(
                                `Free first (${freeColabCount} free / ${readyColabAccs.length} total)`,
                                `优先免费号（${freeColabCount} 免费 / 共 ${readyColabAccs.length}）`,
                              )
                            : tx(
                                `Auto highest balance (${readyColabAccs.length} accts)`,
                                `自动高余额优先（共 ${readyColabAccs.length} 账号）`,
                              )}
                        {'·'}
                        {colabOpts?.keepalive_enabled !== false
                          ? tx(
                              `${Math.round((colabOpts?.idle_release_sec ?? 3600) / 60)}m idle release`,
                              `${Math.round((colabOpts?.idle_release_sec ?? 3600) / 60)}m释卡`,
                            )
                          : tx('Keepalive off', '保活关')}
                      </span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setColabExpanded((v) => !v)}
                      className="shrink-0 font-sans text-[14px] font-medium text-ink underline-offset-2 hover:underline"
                    >
                      {colabExpanded ? tx('Collapse', '收起') : tx('Adjust Inline', '就地调整')}
                    </button>
                  </div>

                  {colabExpanded && (
                    <div className="mt-2 space-y-2 border-t border-line pt-2">
                      {readyColabAccs.length > 0 && (
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-ink-3">{tx('Account', '调度账号')}</span>
                          <select
                            value={row.colabAccount || ''}
                            onChange={(e) =>
                              updateRow(safeIdx, (r) => ({ ...r, colabAccount: e.target.value || undefined }))
                            }
                            className="max-w-[260px] rounded border border-line-2 bg-surface px-2 py-0.5 font-sans text-[14px] text-ink outline-none focus:border-ink"
                          >
                            <option value="">
                              {row.machine === 'colab-t4'
                                ? tx(
                                    `Auto (${freeColabCount} free / ${readyColabAccs.length} total)`,
                                    `自动（${freeColabCount} 免费 / 共 ${readyColabAccs.length}）`,
                                  )
                                : tx(
                                    `Auto (highest CU · ${readyColabAccs.length} accts)`,
                                    `自动（高余额优先 · 共 ${readyColabAccs.length}）`,
                                  )}
                            </option>
                            {readyColabAccs.map((acc) => {
                              const planTag =
                                acc.plan === 'pro_plus'
                                  ? 'Pro+'
                                  : acc.plan === 'pro'
                                    ? 'Pro'
                                    : acc.tier === 'free'
                                      ? tx('Free T4', '免费T4')
                                      : '';
                              return (
                                <option key={acc.id} value={acc.id}>
                                  {acc.label}
                                  {planTag ? ` · ${planTag}` : ''}
                                  {acc.balance !== null && acc.tier !== 'free'
                                    ? ` · ${acc.balance.toFixed(1)} CU`
                                    : ''}
                                  {acc.eligible_gpus?.length ? ` [${acc.eligible_gpus.join('/')}]` : ''}
                                  {acc.running ? ` (${acc.accelerators.join('/') || tx('GPU Warm', '云卡待命')})` : ''}
                                </option>
                              );
                            })}
                          </select>
                        </div>
                      )}
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                          <label className="inline-flex cursor-pointer items-center gap-1.5 text-ink-2">
                            <input
                              type="checkbox"
                              disabled={savingColabInline}
                              checked={colabOpts?.keepalive_enabled !== false}
                              onChange={(e) =>
                                void saveInlineColabSettings({ keepalive_enabled: e.target.checked })
                              }
                              className="accent-ink"
                            />
                            {tx('Dual Keepalive Heartbeat', '双层保活心跳')}
                          </label>
                          {row.machine === 'colab-a100' && (
                            <label className="inline-flex cursor-pointer items-center gap-1.5 text-ink-2">
                              <input
                                type="checkbox"
                                disabled={savingColabInline}
                                checked={colabOpts?.release_on_stop !== false}
                                onChange={(e) =>
                                  void saveInlineColabSettings({ release_on_stop: e.target.checked })
                                }
                                className="accent-ink"
                              />
                              {tx('Auto-release GPU on stop', '停机自动释卡停扣费')}
                            </label>
                          )}
                        </div>
                        <button
                          type="button"
                          onClick={onOpenCompute}
                          className="text-[14px] text-ink-3 underline-offset-2 hover:text-ink hover:underline"
                        >
                          {tx('Add / Manage Google Accounts ↗', '添加/管理 Google 账号 ↗')}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
                </div>
                )}
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Clean Sticky Bottom Action Bar */}
      <div className="surface-card mt-4 flex shrink-0 flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex min-w-0 items-center gap-2 text-[13px]">
          <HugeiconsIcon icon={Layers01Icon} className="h-4 w-4 shrink-0 text-ink-3" />
          {submitBlocker ? (
            <span className="truncate font-medium text-warn">{submitBlocker}</span>
          ) : (
            <span className="truncate text-ink-2">
              {isZh ? (
                <>
                  共 <strong className="font-mono text-ink">{rows.length}</strong> 项就绪
                </>
              ) : (
                <>
                  <strong className="font-mono text-ink">{rows.length}</strong>{' '}
                  {rows.length > 1 ? 'deployments ready' : 'deployment ready'}
                </>
              )}
              {chosenTarget ? ` · ${chosenTarget.name}` : ''}
              {hasPaidColab ? (
                <span className="ml-2 rounded-lg bg-warn-soft px-2 py-0.5 text-[12px] font-medium text-warn">
                  {tx('Includes paid node (CU billed)', '含付费节点（按 CU 计费）')}
                </span>
              ) : (
                <span className="ml-2 rounded-lg bg-ok-soft px-2 py-0.5 text-[12px] font-medium text-ok">
                  {tx('Free / local compute', '免费 / 本机算力')}
                </span>
              )}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 max-sm:w-full">
          {rows.length === 1 && (
            <button
              type="button"
              onClick={() => {
                const fresh = makeRow();
                setRows((p) => {
                  const next = [...p, fresh];
                  setActiveIdx(next.length - 1);
                  return next;
                });
                if (fresh.model) void requestPlanForModel(fresh.key, fresh.model, true);
              }}
              className="btn btn-quiet text-[13px]"
              title={tx('Deploy multiple models in parallel', '同时并行部署多个模型')}
            >
              <HugeiconsIcon icon={PlusSignIcon} className="h-3.5 w-3.5" />
              {tx('Deploy Parallel', '多模型并行')}
            </button>
          )}
          <button
            type="button"
            onClick={onBack}
            className="btn btn-outline max-sm:flex-1"
          >
            {tx(`Back to ${returnLabel}`, `返回${returnLabel}`)}
          </button>
          <button
            type="button"
            disabled={!canSubmit}
            onClick={() => void handleSubmit()}
            className="btn btn-primary max-sm:flex-1 disabled:opacity-40"
          >
            {submitting ? <HugeiconsIcon icon={Loading03Icon} className="h-3.5 w-3.5 animate-spin" /> : <HugeiconsIcon icon={RocketIcon} className="h-3.5 w-3.5" />}
            {submitting
              ? tx('Submitting…', '正在提交…')
              : rows.length === 1 && row.raceEnabled
                ? tx(`Race Deploy (${row.raceMachines?.length || 0} GPUs)`, `并发竞速部署 (${row.raceMachines?.length || 0} 张卡)`)
                : rows.length === 1 && row.placementMode === 'swap'
                  ? tx('Swap Model (Keep GPU)', '卸载旧模并原地加载')
                  : rows.length === 1 && row.placementMode === 'cohost' && placementCheck?.occupants?.length
                    ? tx('Co-host on Warm GPU', '同卡共存部署')
                    : rows.length > 1
                      ? tx(`Deploy All (${rows.length})`, `立即部署全部 (${rows.length})`)
                      : tx('Deploy Now', '立即部署')}
          </button>
        </div>
      </div>
    </div>
  );
}
