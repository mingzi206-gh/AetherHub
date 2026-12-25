import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from 'react';

export type Locale = 'en' | 'zh';

const LOCALE_STORAGE_KEY = 'aetherhub.locale.v1';

let activeLocale: Locale = 'en';

export function getInitialLocale(): Locale {
  if (typeof window === 'undefined') return 'en';
  try {
    const params = new URLSearchParams(window.location.search);
    const paramLang = (params.get('lang') || '').trim().toLowerCase();
    if (paramLang === 'zh' || paramLang === 'zh-cn') return 'zh';
    if (paramLang === 'en' || paramLang === 'en-us') return 'en';
  } catch {
    // ignore URL parse errors
  }
  try {
    const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
    if (saved === 'zh' || saved === 'en') return saved;
  } catch {
    // ignore storage errors
  }
  return 'en';
}

export function getCurrentLocale(): Locale {
  return activeLocale;
}

export function txFor(locale: Locale, en: string, zh: string): string {
  return locale === 'zh' ? zh : en;
}

export function txGlobal(en: string, zh: string): string {
  return activeLocale === 'zh' ? zh : en;
}

const PROVIDER_EN: Record<string, { name: string; cost: string; note: string }> = {
  'local-gpu': {
    name: 'Local GPU · Ollama / llama.cpp',
    cost: 'Local Hardware',
    note: 'Direct local Ollama or managed llama-server with zero cloud latency.',
  },
  'modelscope-nvidia': {
    name: 'ModelScope · NVIDIA 24GB',
    cost: 'Free Quota',
    note: '24GB NVIDIA GPU for LLM inference and ComfyUI image generation.',
  },
  'modelscope-amd': {
    name: 'ModelScope · AMD 192GB',
    cost: 'Free AMD Quota',
    note: '192GB AMD GPU (gfx942) built for 27B–70B+ large models and long context.',
  },
  kaggle: {
    name: 'Kaggle · Dual T4 (30GB)',
    cost: 'Free Weekly GPU',
    note: 'Dual T4 30GB weekly free GPU quota bridged automatically into the local gateway.',
  },
  'colab-t4': {
    name: 'Colab · Free T4 (15GB)',
    cost: 'Free Tier First',
    note: 'Prioritizes 0-CU free Google accounts on T4 15GB with ownership-safe teardown.',
  },
  radeon: {
    name: 'Radeon Cloud · 48GB',
    cost: 'Platform Credits',
    note: '48GB AMD instance with live pool telemetry, auto-queueing, and 128K context.',
  },
  'colab-a100': {
    name: 'Colab · High-VRAM Pro (96GB)',
    cost: 'Billed by CU',
    note: 'Colab Pro / Pro+ pool (custom priority across G4 / H100 / A100 / L4) with 1M context, idle auto-release, and low-CU cutoff.',
  },
};

const MODEL_DESC_EN: Record<string, string> = {
  'qwen4-heresy-q4': 'Lightweight fast startup for 8GB GPUs or free cloud cards; ideal for daily chat and quick checks.',
  'deepseek9-q4': 'Balanced 12GB-class daily driver; runs smoothly at 32K context on free Colab T4.',
  'qwen27-q4': '24GB-class flagship model with strong reasoning and long-form writing on 24G cloud GPUs.',
  'qwen27-q6': 'High-fidelity Q6 quantization with 128K context for 40GB/48GB+ GPUs.',
  'qwen4-35b-strata-balanced': '35B MoE fast inference via Strata engine + MTP speculative decoding; stable long context on 24G GPUs.',
  'qwen4-35b-strata-compact': '10.7 GB compact hybrid-precision MoE starting at 12G VRAM, leaving ample headroom for 128K context.',
  'muse-glimmer-15-heretic-q8': 'Full Q8 precision with BF16 vision projector supporting multimodal understanding and up to 1M context on 48G/96G GPUs.',
  'muse-glimmer-15-heretic-q6': 'High-fidelity Q6 quantization with BF16 vision projector for A100 40G / Radeon 48G.',
  'muse-glimmer-15-q4': 'Dynamic 4-bit quantization with vision projector; runs 64K–128K context on free 24G GPUs.',
  'muse-glimmer-15-heretic-q4': 'Balanced 4-bit quantization with full BF16 vision projector for 24G free cloud GPUs.',
};

const MODEL_USE_EN: Record<string, string> = {
  轻量入门: 'Lightweight',
  轻量: 'Lightweight',
  日常对话: 'Daily Chat',
  均衡通用: 'General',
  通用: 'General',
  文本创作: 'Writing',
  创作: 'Writing',
  高精度: 'High Precision',
  长上下文: 'Long Context',
  '高速 MoE': 'Fast MoE',
  高速MoE: 'Fast MoE',
  '编程 Agent': 'Coding Agent',
  多模态看图: 'Vision',
  '1M 上下文': '1M Context',
  文生图: 'Text-to-Image',
  图像编辑: 'Image Edit',
  语音: 'Audio',
};

export function localizeProviderName(locale: Locale, id: string, fallback?: string): string {
  if (locale === 'zh') return fallback || id;
  if (PROVIDER_EN[id]) return PROVIDER_EN[id].name;
  const raw = fallback || id;
  return raw
    .replace(/^本机 GPU/, 'Local GPU')
    .replace(/^魔搭/, 'ModelScope')
    .replace(/双 T4/, 'Dual T4')
    .replace(/免费 T4/, 'Free T4')
    .replace(/高显存 Pro/, 'High-VRAM Pro')
    .replace(/付费 GPU 池/, 'Paid GPU Pool');
}

export function localizeProviderCost(locale: Locale, id: string, fallback?: string): string {
  if (locale === 'zh') return fallback || '';
  return PROVIDER_EN[id]?.cost || fallback || '';
}

export function localizeProviderNote(locale: Locale, id: string, fallback?: string): string {
  if (locale === 'zh') return fallback || '';
  return PROVIDER_EN[id]?.note || fallback || '';
}

export function localizeModelName(locale: Locale, _id: string, fallback?: string): string {
  const raw = fallback || _id;
  if (locale === 'zh') return raw;
  return raw
    .replace('（全精度视觉）', '(Full Vision)')
    .replace('(全精度视觉)', '(Full Vision)')
    .replace('（高精度视觉）', '(High-Precision Vision)')
    .replace('(高精度视觉)', '(High-Precision Vision)')
    .replace('（省显存）', '(Low VRAM)')
    .replace('(省显存)', '(Low VRAM)')
    .replace('（均衡视觉）', '(Balanced Vision)')
    .replace('(均衡视觉)', '(Balanced Vision)')
    .replace('文生图', 'Image Gen');
}

export function localizeModelDesc(locale: Locale, id: string, fallback?: string): string {
  if (locale === 'zh') return fallback || '';
  return MODEL_DESC_EN[id] || fallback || '';
}

const WEBAPP_TITLE_EN: Record<string, string> = {
  'radeon-pih3': 'Lakonik/pi-H3 · Turbo Image',
  'radeon-h3-ncnn': 'MiniMax-H3 · ncnn Vulkan + pi-H3 Turbo',
  'radeon-ideogram46': 'Ideogram 4.6 dev · Studio',
};

export function localizeWebAppTitle(locale: Locale, id: string, fallback?: string): string {
  const raw = fallback || id;
  if (locale === 'zh') return raw;
  if (WEBAPP_TITLE_EN[id]) return WEBAPP_TITLE_EN[id];
  return raw
    .replace('极速生图', 'Turbo Image')
    .replace('生图工作台', 'Image Studio')
    .replace('加速', 'Turbo');
}

export function localizeTag(locale: Locale, tag: string): string {
  if (locale === 'zh') return tag;
  return MODEL_USE_EN[tag] || tag;
}

export function localizePlanReason(locale: Locale, reason: string): string {
  if (locale === 'zh' || !reason) return reason;
  const fullIdeal = reason.match(/^全卡无损装载（约占\s*(.+?)）$/);
  if (fullIdeal) return `Full GPU fit (~${fullIdeal[1]})`;
  const fullGood = reason.match(/^全卡装载（约占\s*(.+?)）$/);
  if (fullGood) return `Full GPU fit (~${fullGood[1]})`;
  const map: Record<string, string> = {
    '开启 KV q4_0 压缩实现全卡装载': 'Full GPU fit with KV q4_0 compression',
    '统一内存分层混合装载': 'Unified-memory hybrid tiering',
    'MoE 专家层内存卸载（高速混合模式）': 'MoE expert RAM offload (fast hybrid)',
    '混合显存+内存自动卸载（--fit on）': 'Hybrid VRAM + RAM auto-offload (--fit on)',
    '本机直连零延迟': 'Local direct · zero latency',
    '自有 SSH 节点就绪': 'SSH GPU node ready',
    '云端实例运行中': 'Cloud instance running',
    '平台已登录': 'Signed in',
    '资源池当前已满（部署后自动持续排队）': 'Pool currently full (auto-queues after deploy)',
    '资源池余量紧张（支持免手点自动开机）': 'Low pool capacity (hands-free auto-launch)',
    '资源池有空位 · 支持免手点自动开机': 'Pool available · hands-free auto-launch',
    '按 CU 计费（优先推荐免费节点）': 'Billed by CU (free tiers preferred)',
    '按 CU 计费': 'Billed by CU',
  };
  return map[reason] || reason;
}

export function localizePlanSummary(locale: Locale, summary: string, machineId?: string): string {
  if (locale === 'zh' || !summary) return summary;
  const parts = summary.split(' · ');
  if (parts.length > 0 && machineId) {
    parts[0] = localizeProviderName(locale, machineId, parts[0]);
    return parts.join(' · ');
  }
  return summary
    .replace('本机 GPU', 'Local GPU')
    .replace('魔搭', 'ModelScope')
    .replace('双 T4', 'Dual T4')
    .replace('免费 T4', 'Free T4')
    .replace('高显存 Pro', 'High-VRAM Pro');
}

interface I18nContextValue {
  locale: Locale;
  isZh: boolean;
  setLocale: (next: Locale) => void;
  toggleLocale: () => void;
  tx: (en: string, zh: string) => string;
  tProvider: (id: string, fallback?: string) => string;
  tProviderCost: (id: string, fallback?: string) => string;
  tProviderNote: (id: string, fallback?: string) => string;
  tModelName: (id: string, fallback?: string) => string;
  tModelDesc: (id: string, fallback?: string) => string;
  tWebAppTitle: (id: string, fallback?: string) => string;
  tTag: (tag: string) => string;
  tPlanReason: (reason: string) => string;
  tPlanSummary: (summary: string, machineId?: string) => string;
}

const I18nContext = createContext<I18nContextValue | null>(null);

export function I18nProvider({ children }: { children: ReactNode }) {
  const [locale, setLocaleState] = useState<Locale>(() => {
    const initial = getInitialLocale();
    activeLocale = initial;
    return initial;
  });

  const setLocale = useCallback((next: Locale) => {
    activeLocale = next;
    setLocaleState(next);
    try {
      window.localStorage.setItem(LOCALE_STORAGE_KEY, next);
    } catch {
      // ignore storage errors
    }
  }, []);

  const toggleLocale = useCallback(() => {
    setLocale(activeLocale === 'en' ? 'zh' : 'en');
  }, [setLocale]);

  useEffect(() => {
    activeLocale = locale;
    document.documentElement.lang = locale === 'zh' ? 'zh-CN' : 'en';
  }, [locale]);

  const value = useMemo<I18nContextValue>(
    () => ({
      locale,
      isZh: locale === 'zh',
      setLocale,
      toggleLocale,
      tx: (en: string, zh: string) => (locale === 'zh' ? zh : en),
      tProvider: (id: string, fallback?: string) => localizeProviderName(locale, id, fallback),
      tProviderCost: (id: string, fallback?: string) => localizeProviderCost(locale, id, fallback),
      tProviderNote: (id: string, fallback?: string) => localizeProviderNote(locale, id, fallback),
      tModelName: (id: string, fallback?: string) => localizeModelName(locale, id, fallback),
      tModelDesc: (id: string, fallback?: string) => localizeModelDesc(locale, id, fallback),
      tWebAppTitle: (id: string, fallback?: string) => localizeWebAppTitle(locale, id, fallback),
      tTag: (tag: string) => localizeTag(locale, tag),
      tPlanReason: (reason: string) => localizePlanReason(locale, reason),
      tPlanSummary: (summary: string, machineId?: string) => localizePlanSummary(locale, summary, machineId),
    }),
    [locale, setLocale, toggleLocale],
  );

  return <I18nContext.Provider value={value}>{children}</I18nContext.Provider>;
}

export function useI18n(): I18nContextValue {
  const ctx = useContext(I18nContext);
  if (!ctx) {
    throw new Error('useI18n must be used within I18nProvider');
  }
  return ctx;
}
