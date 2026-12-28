import type {
  AppState,
  DeployedService,
  DeployPlanResponse,
  HfInspectFile,
  HfInspectResponse,
  ModelInfo,
  PlatformStatus,
} from '../../types';

export const IMAGE_MODEL_ID = 'qwen-image-21-turbo';
export const CONTEXT_PRESETS = [4096, 8192, 16384, 32768, 65536, 131072];

export const COLAB_GPU_SPECS: Array<{ id: string; label: string; vram: number; tierHint: string; free?: boolean }> = [
  { id: 'G4', label: 'G4', vram: 96, tierHint: 'Pro+/Ultra' },
  { id: 'H100', label: 'H100', vram: 80, tierHint: 'Pro+' },
  { id: 'A100', label: 'A100', vram: 40, tierHint: 'Pro' },
  { id: 'L4', label: 'L4', vram: 24, tierHint: 'Pro' },
  { id: 'T4', label: 'T4', vram: 15, tierHint: 'Free', free: true },
];

export interface DraftItem {
  key: string;
  sourceMode: 'library' | 'link' | 'local';
  model: string;
  machine: string;
  context: number;
  customCtxInput: string;
  devices: string[];
  colabAccount?: string;
  colabGpuMode?: 'pool' | 'single';
  colabGpuSingle?: string;
  colabGpuOrder?: string[];
  linkInput: string;
  mirror: 'auto' | 'mirror' | 'official';
  inspecting: boolean;
  inspectError: string;
  inspected: HfInspectResponse | null;
  selectedHfFile: string;
  selectedMmproj?: string;
  selectedImageDeploy: string;
  localPath: string;
  localMmprojPath: string;
  plan?: DeployPlanResponse | null;
  userTouched?: boolean;
  raceEnabled?: boolean;
  raceMachines?: string[];
  raceWinOn?: 'gpu_acquired' | 'service_ready';
  placementMode?: 'auto' | 'cohost' | 'swap';
  replaceServices?: string[];
  targetColabEndpoint?: string;
  swapFromTitle?: string;
}

export interface DeployWorkspaceProps {
  initialModel?: string;
  initialSourceMode?: 'library' | 'link' | 'local';
  swapTargetService?: DeployedService | null;
  returnLabel: string;
  state: AppState;
  platforms: Record<string, PlatformStatus>;
  onBack: () => void;
  onOpenCompute: () => void;
  onRefreshState: () => Promise<void>;
  onStepChange?: (step: number) => void;
  onSubmitted: () => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

export interface VramEstimate {
  weightsGib: number;
  kvGib: number;
  overheadGib: number;
  totalGib: number;
  params: number;
  maxContext: number;
}

export interface RowModelSpec {
  isImage: boolean;
  isWebApp: boolean;
  isOllama: boolean;
  weightsGib: number;
  params: number;
  minVramGib: number;
  maxContext: number;
  modelInfo?: ModelInfo;
  hfFile?: HfInspectFile;
}

export interface RankedTarget {
  id: string;
  name: string;
  vram: number;
  kind: 'local' | 'cloud' | 'ssh';
  ready: boolean;
  loggedIn: boolean;
  fitsVram: boolean;
  tightVram: boolean;
  statusText: string;
  statusTone: 'ok' | 'warn' | 'muted' | 'err';
  costBadge?: string;
  costTone?: 'paid' | 'local';
  metaHint?: string;
  metaTone?: 'muted' | 'warn' | 'ok';
  vramUsedGib?: number;
  needsManualStart?: boolean;
  startUrl?: string;
  reason?: string;
  score: number;
}

export function estimateVram(
  weightsGib: number,
  params: number,
  context: number,
  maxContext = 131072,
): VramEstimate {
  const safeWeights = Number(Math.max(0.5, weightsGib).toFixed(2));
  const safeParams = Math.max(1, params);
  const kvGib = Number((Math.max(0.03, safeParams * 0.0042) * (context / 1024)).toFixed(2));
  const overheadGib = Number(Math.min(2.4, Math.max(0.9, 0.8 + safeWeights * 0.04)).toFixed(2));
  return {
    weightsGib: safeWeights,
    kvGib,
    overheadGib,
    totalGib: Number((safeWeights + kvGib + overheadGib).toFixed(2)),
    params: safeParams,
    maxContext,
  };
}

export function recommendContextForGpu(
  weightsGib: number,
  params: number,
  gpuVramGib: number,
  maxContext = 131072,
): number {
  if (!gpuVramGib || gpuVramGib <= 0) return 8192;
  const budget = gpuVramGib * 0.92;
  const ladder =
    maxContext > 131072
      ? [...CONTEXT_PRESETS, ...[262144, 524288, 1048576].filter((v) => v <= maxContext)]
      : CONTEXT_PRESETS;
  for (const ctx of [...ladder].reverse()) {
    if (ctx > maxContext) continue;
    if (estimateVram(weightsGib, params, ctx, maxContext).totalGib <= budget) {
      return ctx;
    }
  }
  return 4096;
}

export function parseCustomContext(raw: string): number | null {
  const cleaned = raw.trim().toLowerCase().replaceAll(',', '').replaceAll('_', '');
  if (!cleaned) return null;
  const mMatch = cleaned.match(/^(\d+(?:\.\d+)?)m$/);
  const kMatch = cleaned.match(/^(\d+(?:\.\d+)?)k$/);
  const value = mMatch
    ? Math.round(parseFloat(mMatch[1]) * 1048576)
    : kMatch
      ? Math.round(parseFloat(kMatch[1]) * 1024)
      : /^\d+$/.test(cleaned)
        ? parseInt(cleaned, 10)
        : NaN;
  if (!Number.isFinite(value) || value < 1024 || value > 1048576) return null;
  return value;
}

export function pickBestQuantForVram(
  files: HfInspectFile[],
  vramGib: number,
  providerId?: string,
): HfInspectFile | undefined {
  if (!files.length) return undefined;
  const quantRank = (q: string) => {
    const order = ['Q4_K_M', 'IQ4_XS', 'Q4_K_S', 'Q5_K_M', 'Q6_K', 'Q8_0', 'IQ3_M', 'Q3_K_M', 'IQ2_M', 'IQ2_S', 'Q2_K'];
    const idx = order.indexOf(q.toUpperCase());
    return idx === -1 ? 50 : idx;
  };
  const fitsComfortably = files.filter((f) => f.min_vram_gib <= vramGib);
  if (fitsComfortably.length) {
    return [...fitsComfortably].sort((a, b) => {
      const ra = quantRank(a.quant);
      const rb = quantRank(b.quant);
      if (ra !== rb) return ra - rb;
      return b.bytes - a.bytes;
    })[0];
  }
  if (providerId === 'modelscope-nvidia' || vramGib <= 24) {
    const hybrid = files.filter((f) => f.download_gib <= 26);
    if (hybrid.length) {
      return [...hybrid].sort((a, b) => b.bytes - a.bytes)[0];
    }
  }
  return [...files].sort((a, b) => a.bytes - b.bytes)[0];
}

export function isLikelyHfQuery(raw: string): boolean {
  const t = raw.trim().toLowerCase();
  return (
    t.includes('huggingface.co') ||
    t.includes('hf-mirror.com') ||
    t.includes('modelscope.cn') ||
    t.includes('modelscope.ai') ||
    /^[\w.-]+\/[\w.-]+/.test(raw.trim())
  );
}
