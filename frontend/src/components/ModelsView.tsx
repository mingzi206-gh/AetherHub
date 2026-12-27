import { useMemo, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import {
  Book01Icon,
  Cancel01Icon,
  CodeIcon,
  CpuIcon,
  Delete02Icon,
  EyeIcon,
  FlashIcon,
  FolderOpenIcon,
  Image01Icon,
  Link02Icon,
  Loading03Icon,
  PlusSignIcon,
  RoboticIcon,
  RocketIcon,
  Search01Icon,
  SquareLock01Icon,
  Video01Icon,
} from '@hugeicons/core-free-icons';
import type { AppState, HfInspectFile, HfInspectResponse, ModelInfo, WebAppPreset } from '../types';
import { apiRequest, formatContext } from '../lib/api';
import { BrandLogo } from './BrandLogo';
import { localizeModelDesc, localizeTag, txFor, useI18n, type Locale } from '../lib/i18n';

interface ModelsViewProps {
  state: AppState;
  onRefresh: () => Promise<void>;
  onDeployModel: (modelId: string) => void;
  onOpenLinkDeploy?: () => void;
  onNotify: (msg: string, tone?: 'info' | 'error') => void;
}

type CatalogTab = 'all' | 'chat' | 'visual' | 'mine';

interface FamilyVariant {
  id: string;
  pill: string;
  model: ModelInfo;
}

interface ModelFamilyCard {
  key: string;
  title: string;
  tag: string;
  summary?: string;
  variants: FamilyVariant[];
  defaultVariantId: string;
  isCustom: boolean;
}

interface VisualVariant {
  id: string;
  pill: string;
  minVramGib: number;
  description: string;
}

interface VisualFamilyCard {
  key: string;
  title: string;
  tag: string;
  kind: 'image' | 'video';
  variants: VisualVariant[];
  defaultVariantId: string;
}

const HF_PRESETS = [
  'Qwen/Qwen2.5-7B-Instruct-GGUF',
  'bartowski/Llama-3.2-3B-Instruct-GGUF',
  'bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF',
];

const CURATED_FAMILY_SPECS: Array<{
  key: string;
  title: string;
  tag: { en: string; zh: string };
  defaultVariantId: string;
  variants: Array<{ id: string; pill: { en: string; zh: string } }>;
}> = [
  {
    key: 'muse-glimmer-15',
    title: 'Muse Glimmer 1.5 30B',
    tag: { en: 'Coding · Vision', zh: '编程 · 看图' },
    defaultVariantId: 'muse-glimmer-15-q4',
    variants: [
      { id: 'muse-glimmer-15-q4', pill: { en: '22G Light', zh: '22G 省显存' } },
      { id: 'muse-glimmer-15-heretic-q4', pill: { en: '24G Balanced', zh: '24G 均衡' } },
      { id: 'muse-glimmer-15-heretic-q6', pill: { en: '36G High', zh: '36G 高精' } },
      { id: 'muse-glimmer-15-heretic-q8', pill: { en: '48G Full', zh: '48G 满血' } },
    ],
  },
  {
    key: 'qwen4-35b-a3b',
    title: 'Qwen4-35B-A3B',
    tag: { en: 'Fast MoE', zh: '高速 MoE' },
    defaultVariantId: 'qwen4-35b-strata-compact',
    variants: [
      { id: 'qwen4-35b-strata-compact', pill: { en: '12G Compact', zh: '12G 轻量' } },
      { id: 'qwen4-35b-strata-balanced', pill: { en: '24G Balanced', zh: '24G 均衡' } },
    ],
  },
  {
    key: 'qwen38-27b',
    title: 'Qwen3.8 27B',
    tag: { en: 'General · Writing', zh: '通用 · 创作' },
    defaultVariantId: 'qwen27-q4',
    variants: [
      { id: 'qwen27-q4', pill: { en: '24G Balanced', zh: '24G 均衡' } },
      { id: 'qwen27-q6', pill: { en: '40G High', zh: '40G 高精' } },
    ],
  },
  {
    key: 'deepseek-qwen35-9b',
    title: 'DeepSeek / Qwen3.5 9B',
    tag: { en: 'Balanced', zh: '均衡主力' },
    defaultVariantId: 'deepseek9-q4',
    variants: [{ id: 'deepseek9-q4', pill: { en: '12G Balanced', zh: '12G 均衡' } }],
  },
  {
    key: 'qwen35-4b',
    title: 'Qwen3.5 4B',
    tag: { en: 'Lightweight', zh: '轻量入门' },
    defaultVariantId: 'qwen4-heresy-q4',
    variants: [{ id: 'qwen4-heresy-q4', pill: { en: '7G Light', zh: '7G 轻量' } }],
  },
];

function cardIcon(fam: { title: string; tag: string }) {
  const key = `${fam.title} ${fam.tag}`.toLowerCase();
  if (/(vision|multimodal|image|看图|视觉)/.test(key)) return RoboticIcon;
  if (/(coding|agent|代码|智能体)/.test(key)) return CodeIcon;
  if (/(writing|general|写作|通用)/.test(key)) return Book01Icon;
  if (/(lightweight|fast|轻量|快速)/.test(key)) return FlashIcon;
  return CpuIcon;
}

function getFitBadge(minVramGib: number, localVram: number, locale: Locale): { text: string; cls: string } {
  if (localVram > 0 && minVramGib <= localVram) {
    return { text: txFor(locale, 'Fits Local GPU', '本机可跑'), cls: 'bg-ok-soft text-ok' };
  }
  if (minVramGib <= 24) {
    return { text: txFor(locale, 'Free 24G Ready', '免费 24G 可跑'), cls: 'bg-info-soft text-info' };
  }
  if (minVramGib <= 48) {
    return { text: txFor(locale, 'Free 48G Ready', '免费 48G 可跑'), cls: 'bg-info-soft text-info' };
  }
  return { text: txFor(locale, 'High VRAM', '需高显存'), cls: 'bg-warn-soft text-warn' };
}

function buildLanguageFamilies(models: ModelInfo[], locale: Locale): ModelFamilyCard[] {
  const byId = new Map<string, ModelInfo>();
  for (const m of models) {
    byId.set(m.id, m);
  }
  const consumed = new Set<string>();
  const cards: ModelFamilyCard[] = [];

  for (const spec of CURATED_FAMILY_SPECS) {
    const present: FamilyVariant[] = [];
    for (const v of spec.variants) {
      const found = byId.get(v.id);
      if (found) {
        present.push({ id: found.id, pill: txFor(locale, v.pill.en, v.pill.zh), model: found });
        consumed.add(found.id);
      }
    }
    if (present.length > 0) {
      const def = present.some((v) => v.id === spec.defaultVariantId) ? spec.defaultVariantId : present[0].id;
      cards.push({
        key: spec.key,
        title: spec.title,
        tag: txFor(locale, spec.tag.en, spec.tag.zh),
        variants: present,
        defaultVariantId: def,
        isCustom: false,
      });
    }
  }

  const remaining = models.filter((m) => !consumed.has(m.id));
  const customByRepo = new Map<string, ModelInfo[]>();
  const customOrder: string[] = [];

  for (const m of remaining) {
    const repoKey = m.custom && !m.local_file && m.source && m.source.includes('/') ? `repo:${m.source}` : `single:${m.id}`;
    if (!customByRepo.has(repoKey)) {
      customByRepo.set(repoKey, []);
      customOrder.push(repoKey);
    }
    customByRepo.get(repoKey)!.push(m);
  }

  for (const key of customOrder) {
    const group = customByRepo.get(key)!;
    const first = group[0];
    const primaryTag = first.local_file
      ? txFor(locale, 'Local GGUF', '本机 GGUF')
      : first.vision || first.mmproj_filename
        ? txFor(locale, 'Vision', '多模态看图')
        : first.task === 'embedding'
          ? txFor(locale, 'Embedding', '向量 Embedding')
          : first.task === 'rerank'
            ? txFor(locale, 'Rerank', '重排 Rerank')
            : first.task === 'asr'
              ? txFor(locale, 'ASR', '语音识别')
              : first.task === 'tts'
                ? txFor(locale, 'TTS', '语音合成')
                : first.uses?.[0]
                  ? localizeTag(locale, first.uses[0])
                  : first.custom
                    ? txFor(locale, 'Saved', '已收藏')
                    : txFor(locale, 'General', '通用');
    const cleanTitle =
      group.length > 1 && first.source.includes('/')
        ? first.source.split('/')[1].replace(/-GGUF$/i, '')
        : first.name;
    const sorted = [...group].sort((a, b) => (a.min_vram_gib || 0) - (b.min_vram_gib || 0));
    cards.push({
      key,
      title: cleanTitle,
      tag: primaryTag,
      variants: sorted.map((item) => ({
        id: item.id,
        pill: item.quant || `${item.min_vram_gib}G`,
        model: item,
      })),
      defaultVariantId: sorted[0].id,
      isCustom: Boolean(first.custom),
    });
  }

  return cards;
}

function buildVisualFamilies(webapps: WebAppPreset[], locale: Locale): VisualFamilyCard[] {
  const byId = new Map<string, WebAppPreset>();
  for (const w of webapps) byId.set(w.id, w);
  const consumed = new Set<string>();
  const cards: VisualFamilyCard[] = [];

  cards.push({
    key: 'qwen-image-21-turbo',
    title: 'Qwen-Image 2.1 Turbo',
    tag: txFor(locale, 'Text-to-Image · ComfyUI', '文生图 · ComfyUI'),
    kind: 'image',
    defaultVariantId: 'qwen-image-21-turbo',
    variants: [
      {
        id: 'qwen-image-21-turbo',
        pill: '24G ComfyUI',
        minVramGib: 24,
        description: txFor(
          locale,
          'One-click ComfyUI workflow deployment for ModelScope 24G or your own NVIDIA GPU.',
          '一键部署 ComfyUI 节点界面与预置中文生图工作流，适配魔搭 24G 或自有显卡。',
        ),
      },
    ],
  });

  const ideogram = byId.get('radeon-ideogram46');
  if (ideogram) {
    consumed.add(ideogram.id);
    cards.push({
      key: 'ideogram-46',
      title: 'Ideogram 4.6 dev',
      tag: txFor(locale, 'Text-to-Image · Studio', '文生图 · Studio'),
      kind: 'image',
      defaultVariantId: ideogram.id,
      variants: [
        {
          id: ideogram.id,
          pill: '36G Radeon',
          minVramGib: ideogram.min_vram_gib || 36,
          description: txFor(
            locale,
            'High-precision typography and multi-reference image studio, also exposed via unified /v1/images.',
            '支持精准文字排版与多图参考一致性的生图工作台，同时接入统一 /v1/images 接口。',
          ),
        },
      ],
    });
  }

  const h3Variants: VisualVariant[] = [];
  const h3Ncnn = byId.get('radeon-h3-ncnn');
  if (h3Ncnn) {
    consumed.add(h3Ncnn.id);
    h3Variants.push({
      id: h3Ncnn.id,
      pill: txFor(locale, '16G Fast Direct', '16G 轻量直出'),
      minVramGib: h3Ncnn.min_vram_gib || 16,
      description: txFor(
        locale,
        'Lightweight engine for fast video + synchronized stereo audio with first/last frame control starting at 16G VRAM.',
        '轻量引擎快速生成视频与同步立体声音频，支持首尾帧控制，16G 起步即可运行。',
      ),
    });
  }
  const h3Radeon = byId.get('radeon-h3-comfy');
  if (h3Radeon) {
    consumed.add(h3Radeon.id);
    h3Variants.push({
      id: h3Radeon.id,
      pill: '32G Radeon ComfyUI',
      minVramGib: h3Radeon.min_vram_gib || 32,
      description: txFor(
        locale,
        'Full ComfyUI video workflow on free Radeon 48G with customizable nodes and acceleration LoRAs.',
        'Radeon 48G 免费云卡完整 ComfyUI 视频工作流，支持自由编排节点与加速 LoRA。',
      ),
    });
  }
  const h3Colab = byId.get('colab-h3-comfy');
  if (h3Colab) {
    consumed.add(h3Colab.id);
    h3Variants.push({
      id: h3Colab.id,
      pill: '40G Colab A100',
      minVramGib: h3Colab.min_vram_gib || 40,
      description: txFor(
        locale,
        'High-VRAM Colab A100 ComfyUI video workflow with automatic unassign on stop to prevent CU burn.',
        'Colab A100 高显存 ComfyUI 视频工作流，停止服务时自动释放云卡停扣费。',
      ),
    });
  }
  if (h3Variants.length > 0) {
    cards.push({
      key: 'minimax-h3-video',
      title: txFor(locale, 'MiniMax-H3 Video Generation', 'MiniMax-H3 视频生成'),
      tag: txFor(locale, 'Text-to-Video', '文生视频'),
      kind: 'video',
      defaultVariantId: h3Variants[0].id,
      variants: h3Variants,
    });
  }

  const pih3 = byId.get('radeon-pih3');
  if (pih3) {
    consumed.add(pih3.id);
    cards.push({
      key: 'radeon-pih3',
      title: txFor(locale, 'pi-H3 Turbo Image', 'pi-H3 极速生图'),
      tag: txFor(locale, 'Fast Image Gen', '极速文生图'),
      kind: 'image',
      defaultVariantId: pih3.id,
      variants: [
        {
          id: pih3.id,
          pill: '24G Radeon',
          minVramGib: pih3.min_vram_gib || 24,
          description: txFor(
            locale,
            '2–4 step ultra-fast image generation with Classic, Studio, and Workflow views.',
            '2-4 步极速出图，内置 Classic、Studio 与 Workflow 三种交互视图。',
          ),
        },
      ],
    });
  }

  for (const w of webapps) {
    if (consumed.has(w.id)) continue;
    cards.push({
      key: w.id,
      title: w.title,
      tag: txFor(locale, 'Cloud App', '云端应用'),
      kind: 'image',
      defaultVariantId: w.id,
      variants: [
        {
          id: w.id,
          pill: `${w.min_vram_gib || 16}G`,
          minVramGib: w.min_vram_gib || 16,
          description: w.description || txFor(locale, `One-click interactive app from ${w.space_id}.`, `基于 ${w.space_id} 一键部署交互界面。`),
        },
      ],
    });
  }

  return cards;
}

export function ModelsView({ state, onRefresh, onDeployModel, onOpenLinkDeploy, onNotify }: ModelsViewProps) {
  const { locale, tx } = useI18n();
  const [queryInput, setQueryInput] = useState('');
  const [searchFocused, setSearchFocused] = useState(false);
  const [mirror, setMirror] = useState<'auto' | 'mirror' | 'official'>('auto');
  const [inspecting, setInspecting] = useState(false);
  const [inspected, setInspected] = useState<HfInspectResponse | null>(null);
  const [selectedMmproj, setSelectedMmproj] = useState<string>('');
  const [selectedEngine, setSelectedEngine] = useState<string>('');
  const [addingFile, setAddingFile] = useState('');
  const [tab, setTab] = useState<CatalogTab>('all');
  const [selectedVariants, setSelectedVariants] = useState<Record<string, string>>({});
  const [showHubSettings, setShowHubSettings] = useState(false);
  const [hfTokenInput, setHfTokenInput] = useState('');
  const [msTokenInput, setMsTokenInput] = useState('');
  const [llamaTagInput, setLlamaTagInput] = useState('');
  const [savingHubSettings, setSavingHubSettings] = useState(false);
  const [showLocalImport, setShowLocalImport] = useState(false);
  const [localGgufPath, setLocalGgufPath] = useState('');
  const [localMmprojPath, setLocalMmprojPath] = useState('');
  const [importingLocal, setImportingLocal] = useState(false);
  const [pickingLocal, setPickingLocal] = useState<'main' | 'mmproj' | null>(null);

  const trimmedQuery = queryInput.trim();
  const isRemoteQuery =
    trimmedQuery.includes('/') ||
    trimmedQuery.startsWith('http://') ||
    trimmedQuery.startsWith('https://') ||
    trimmedQuery.includes('huggingface.co') ||
    trimmedQuery.includes('modelscope.cn');

  const inspectRepo = async (targetRepo?: string) => {
    const query = (targetRepo ?? queryInput).trim();
    if (!query || inspecting) return;
    if (targetRepo) setQueryInput(targetRepo);
    if (query.startsWith('ollama:')) {
      onDeployModel(query);
      return;
    }
    setInspecting(true);
    setInspected(null);
    try {
      const res = await apiRequest<HfInspectResponse>('/api/hf/inspect', {
        body: { repo: query, mirror },
      });
      setInspected(res);
      setSelectedMmproj(res.recommended_mmproj?.filename || res.aux_files?.mmproj?.[0]?.filename || '');
      setSelectedEngine(res.recommended_engine?.engine || res.engine || '');
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to inspect repository', '解析仓库失败'), 'error');
    } finally {
      setInspecting(false);
    }
  };

  const addRepoEngineModel = async (deployAfter: boolean) => {
    if (!inspected) return;
    setAddingFile(inspected.repository);
    try {
      const res = await apiRequest<{ model: { id: string; name: string } }>('/api/models/custom', {
        body: {
          repository: inspected.repository,
          revision: inspected.revision,
          engine: inspected.engine || inspected.recommended_engine?.engine || 'vllm',
          task: inspected.task || 'chat',
          quantization: inspected.quantization,
          download_gib: inspected.download_gib,
          min_vram_gib: inspected.min_vram_gib,
          max_context: inspected.max_context || 32768,
          family: inspected.family,
          license: inspected.license,
          metadata_source: inspected.metadata_source,
          source_platform: inspected.source_platform,
        },
      });
      await onRefresh();
      onNotify(tx(`Saved to library (${inspected.engine || 'vllm'}): ${res.model.name}`, `已加入模型库（${inspected.engine || 'vllm'}）：${res.model.name}`));
      if (deployAfter) {
        onDeployModel(res.model.id);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to add model', '添加模型失败'), 'error');
    } finally {
      setAddingFile('');
    }
  };

  const addCustom = async (file: HfInspectFile, deployAfter: boolean) => {
    if (!inspected) return;
    setAddingFile(file.filename);
    try {
      const chosenMmproj = selectedMmproj
        ? inspected.aux_files?.mmproj?.find((m) => m.filename === selectedMmproj)
        : undefined;
      const res = await apiRequest<{ model: { id: string; name: string } }>('/api/models/custom', {
        body: {
          repository: inspected.repository,
          revision: inspected.revision,
          filename: file.filename,
          bytes: file.bytes,
          sha256: file.sha256,
          shards: file.shards,
          ...(chosenMmproj ? { mmproj: chosenMmproj } : {}),
          ...(selectedEngine ? { engine: selectedEngine } : {}),
          ...(inspected.task && inspected.task !== 'chat' ? { task: inspected.task } : {}),
          quant: file.quant,
          params: file.params,
          min_vram_gib: file.min_vram_gib,
          max_context: inspected.max_context || 131072,
          family: inspected.family,
          license: inspected.license,
          metadata_source: inspected.metadata_source,
          source_platform: inspected.source_platform,
        },
      });
      await onRefresh();
      onNotify(tx(`Saved to library: ${res.model.name}`, `已加入模型库：${res.model.name}`));
      if (deployAfter) {
        onDeployModel(res.model.id);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to add model', '添加模型失败'), 'error');
    } finally {
      setAddingFile('');
    }
  };

  const saveHubAndEngineSettings = async () => {
    setSavingHubSettings(true);
    try {
      const tokenBody: Record<string, string> = {};
      if (hfTokenInput.trim()) tokenBody.hf_token = hfTokenInput.trim();
      if (msTokenInput.trim()) tokenBody.modelscope_token = msTokenInput.trim();
      if (Object.keys(tokenBody).length > 0) {
        await apiRequest('/api/compute/hub-tokens', { body: tokenBody });
        setHfTokenInput('');
        setMsTokenInput('');
      }
      if (llamaTagInput.trim()) {
        await apiRequest('/api/compute/runtime-versions', { body: { llama_cpp_tag: llamaTagInput.trim() } });
        setLlamaTagInput('');
      }
      await onRefresh();
      onNotify(tx('Saved Hub tokens and runtime settings', '已保存仓库访问令牌与引擎版本配置'));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to save settings', '保存配置失败'), 'error');
    } finally {
      setSavingHubSettings(false);
    }
  };

  const pickLocalGgufFile = async (target: 'main' | 'mmproj') => {
    if (pickingLocal) return;
    setPickingLocal(target);
    const title =
      target === 'main'
        ? tx('Select local .gguf model file', '选择本地 .gguf 主权重文件')
        : tx('Select vision projector mmproj .gguf file', '选择视觉编码器 mmproj-.gguf 文件');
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
        if (target === 'main') setLocalGgufPath(chosen);
        else setLocalMmprojPath(chosen);
      }
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Could not open file picker; paste path manually', '打开文件选择器失败，请手动粘贴路径'), 'error');
    } finally {
      setPickingLocal(null);
    }
  };

  const clearHubToken = async (field: 'hf_token' | 'modelscope_token') => {
    setSavingHubSettings(true);
    try {
      await apiRequest('/api/compute/hub-tokens', { body: { [field]: '' } });
      await onRefresh();
      onNotify(
        field === 'hf_token'
          ? tx('Cleared Hugging Face token', '已清除 Hugging Face Token')
          : tx('Cleared ModelScope token', '已清除魔搭 Token'),
      );
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to clear token', '清除令牌失败'), 'error');
    } finally {
      setSavingHubSettings(false);
    }
  };

  const importLocalGguf = async (deployAfter: boolean) => {
    if (!localGgufPath.trim() || importingLocal) return;
    setImportingLocal(true);
    try {
      const res = await apiRequest<{ model: { id: string; name: string } }>('/api/models/local-gguf', {
        body: {
          path: localGgufPath.trim(),
          ...(localMmprojPath.trim() ? { mmproj_path: localMmprojPath.trim() } : {}),
        },
      });
      await onRefresh();
      onNotify(tx(`Imported local model: ${res.model.name}`, `已导入本机模型：${res.model.name}`));
      setLocalGgufPath('');
      setLocalMmprojPath('');
      setShowLocalImport(false);
      if (deployAfter) onDeployModel(res.model.id);
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to import local GGUF', '导入本机 GGUF 失败'), 'error');
    } finally {
      setImportingLocal(false);
    }
  };

  const deleteCustom = async (id: string, name: string) => {
    if (!window.confirm(tx(`Remove saved model "${name}"?`, `确认移除收藏模型「${name}」吗？`))) return;
    try {
      await apiRequest('/api/models/custom/delete', { body: { id } });
      await onRefresh();
      onNotify(tx(`Removed ${name}`, `已移除 ${name}`));
    } catch (err) {
      onNotify(err instanceof Error ? err.message : tx('Failed to remove model', '移除失败'), 'error');
    }
  };

  const q = isRemoteQuery ? '' : trimmedQuery.toLowerCase();
  const localVram = state.local?.vram_gib || 0;

  const validModels = useMemo(
    () => state.catalog.models.filter((m) => !m.deployment_issue),
    [state.catalog.models],
  );
  const customModelsCount = useMemo(
    () => validModels.filter((m) => Boolean(m.custom)).length,
    [validModels],
  );
  const allOllamaModels = state.local?.ollama?.models ?? [];
  const myImportedTotal = customModelsCount + allOllamaModels.length;

  const allLanguageFamilies = useMemo(() => buildLanguageFamilies(validModels, locale), [validModels, locale]);
  const allVisualFamilies = useMemo(
    () => buildVisualFamilies(state.catalog.webapps ?? [], locale),
    [state.catalog.webapps, locale],
  );

  const visibleLanguageFamilies = useMemo(() => {
    if (tab === 'visual') return [];
    return allLanguageFamilies.filter((fam) => {
      if (tab === 'mine' && !fam.isCustom) return false;
      if ((tab === 'all' || tab === 'chat') && !q && fam.isCustom) return false;
      if (!q) return true;
      const haystack = [
        fam.title,
        fam.tag,
        ...fam.variants.map((v) => `${v.model.name} ${v.model.family} ${v.model.source} ${v.model.id} ${v.model.description}`),
      ]
        .join('')
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [allLanguageFamilies, tab, q]);

  const visibleVisualFamilies = useMemo(() => {
    if (tab !== 'all' && tab !== 'visual') return [];
    if (!q) return allVisualFamilies;
    return allVisualFamilies.filter((fam) => {
      const haystack = [
        fam.title,
        fam.tag,
        fam.kind === 'video' ? '视频 video' : '文生图 image comfyui',
        ...fam.variants.map((v) => `${v.pill} ${v.description} ${v.id}`),
      ]
        .join('')
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [allVisualFamilies, tab, q]);

  const visibleOllamaModels = useMemo(() => {
    if (tab !== 'mine' && !(tab === 'all' && q)) return [];
    return allOllamaModels.filter((m) => !q || m.name.toLowerCase().includes(q));
  }, [allOllamaModels, tab, q]);

  const renderLanguageCard = (fam: ModelFamilyCard) => {
    const chosenId = selectedVariants[fam.key] || fam.defaultVariantId;
    const activeVar = fam.variants.find((v) => v.id === chosenId) || fam.variants[0];
    const m = activeVar.model;
    const fitBadge = getFitBadge(m.min_vram_gib, localVram, locale);
    const hasVision = Boolean(m.vision || m.mmproj_filename);
    const localizedDesc = localizeModelDesc(locale, m.id, m.description);
    const tooltipDetail = [
      m.source,
      m.quant ? tx(`Quant ${m.quant}`, `量化 ${m.quant}`) : '',
      m.download_gib ? tx(`~${m.download_gib} GB`, `约 ${m.download_gib} GB`) : '',
      tx(`Max ctx ${formatContext(m.max_context || m.default_context)}`, `上下文上限 ${formatContext(m.max_context || m.default_context)}`),
    ]
      .filter(Boolean)
      .join('·');

    return (
      <article key={fam.key} className="surface-card flex flex-col gap-2.5 px-3.5 py-3 transition-colors">
        <div className="flex items-start gap-2.5">
          <span className="grid size-9 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink-2">
            <BrandLogo text={[fam.title, m.id, m.name, m.source]} fallback={cardIcon(fam)} size={20} />
          </span>
          <div className="min-w-0 flex-1">
            <div className="flex min-w-0 items-center gap-1.5">
              <h3 className="truncate text-[14px] font-semibold leading-tight tracking-tight text-ink" title={tooltipDetail}>
                {fam.title}
              </h3>
              <span className="shrink-0 rounded-md bg-surface-3 px-1.5 py-0.5 text-[11.5px] font-medium leading-none text-ink-2">
                {fam.tag}
              </span>
              {hasVision && !fam.tag.includes('看图') && !fam.tag.includes('Vision') ? (
                <span className="inline-flex shrink-0 items-center gap-0.5 rounded-md bg-ok-soft px-1.5 py-0.5 text-[11.5px] font-medium leading-none text-ok">
                  <HugeiconsIcon icon={EyeIcon} size={11} className="shrink-0" />
                  {tx('Vision', '看图')}
                </span>
              ) : null}
            </div>
            <p className="mt-0.5 truncate font-mono text-[11.5px] leading-snug text-ink-4" title={m.source}>
              {m.source}
            </p>
          </div>
          <span className={`shrink-0 rounded-md px-2 py-0.5 text-[11.5px] font-medium leading-snug ${fitBadge.cls}`}>
            {fitBadge.text}
          </span>
        </div>

        <p className="line-clamp-2 text-[12.5px] leading-[1.45] text-ink-2">
          {fam.isCustom && m.description?.startsWith('来自')
            ? tx(
                `Source ${m.source}${m.download_gib ? ` · ${m.download_gib} GB` : ''} · Up to ${formatContext(m.max_context || m.default_context)} ctx`,
                `来源 ${m.source}${m.download_gib ? ` · 权重 ${m.download_gib} GB` : ''} · 最高 ${formatContext(m.max_context || m.default_context)} 上下文`,
              )
            : localizedDesc ||
              tx(
                `Requires ~${m.min_vram_gib}G VRAM; supports up to ${formatContext(m.max_context || m.default_context)} context.`,
                `约需 ${m.min_vram_gib}G 显存，支持最高 ${formatContext(m.max_context || m.default_context)} 上下文。`,
              )}
        </p>

        <dl className="grid grid-cols-3 gap-x-3 gap-y-1 rounded-md border border-line/70 bg-surface px-2.5 py-1.5">
          {[
            { label: tx('Params', '参数'), value: m.params ? `${m.params}B` : '—' },
            { label: tx('VRAM', '显存'), value: `${m.min_vram_gib}G` },
            { label: tx('Ctx', '上下文'), value: formatContext(m.max_context || m.default_context) },
            { label: tx('Quant', '量化'), value: m.quant || '—' },
            { label: tx('Size', '权重'), value: m.download_gib ? `${m.download_gib} GB` : '—' },
            { label: tx('License', '许可'), value: m.license || '—' },
          ].map((cell) => (
            <div key={cell.label} className="flex min-w-0 items-baseline gap-1.5 text-[11.5px] leading-[1.45]">
              <dt className="shrink-0 text-ink-3">{cell.label}</dt>
              <dd className="min-w-0 truncate font-mono font-medium tabular-nums text-ink" title={cell.value}>
                {cell.value}
              </dd>
            </div>
          ))}
        </dl>

        <div className="mt-auto flex flex-wrap items-center justify-between gap-2 border-t border-line/80 pt-2.5">
          {fam.variants.length > 1 ? (
            <div className="flex flex-wrap items-center gap-1">
              {fam.variants.map((v) => {
                const isSelected = v.id === activeVar.id;
                return (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => setSelectedVariants((prev) => ({ ...prev, [fam.key]: v.id }))}
                    className={`rounded-md px-2 py-0.5 text-[12px] transition-colors ${
                      isSelected
                        ? 'bg-surface-3 font-medium text-ink'
                        : 'text-ink-3 hover:bg-surface-2 hover:text-ink'
                    }`}
                    title={`${v.model.quant || ''} · ~${v.model.download_gib ?? '?'} GB · ${tx('Ctx', '上下文')} ${formatContext(v.model.max_context || v.model.default_context)}`}
                  >
                    {v.pill}
                  </button>
                );
              })}
            </div>
          ) : null}

          <div className="ml-auto flex shrink-0 items-center gap-1.5">
            {fam.isCustom && (
              <button
                type="button"
                onClick={() => void deleteCustom(m.id, m.name)}
                className="rounded-md p-1 text-ink-4 transition-colors hover:bg-err-soft hover:text-err"
                title={tx('Remove saved model', '移除收藏')}
              >
                <HugeiconsIcon icon={Delete02Icon} className="h-3.5 w-3.5" />
              </button>
            )}
            <button
              type="button"
              onClick={() => onDeployModel(m.id)}
              className="inline-flex items-center gap-1 rounded-md border border-line-2 bg-surface px-2.5 py-1 text-[12.5px] font-medium text-ink transition-colors hover:border-ink hover:bg-surface-2"
            >
              <HugeiconsIcon icon={RocketIcon} className="h-3.5 w-3.5" />
              {tx('Deploy', '部署')}
            </button>
          </div>
        </div>
      </article>
    );
  };

  const renderVisualCard = (fam: VisualFamilyCard) => {
    const chosenId = selectedVariants[fam.key] || fam.defaultVariantId;
    const activeVar = fam.variants.find((v) => v.id === chosenId) || fam.variants[0];
    const fitBadge = getFitBadge(activeVar.minVramGib, localVram, locale);
    const Icon = fam.kind === 'video' ? Video01Icon : Image01Icon;

    return (
      <article key={fam.key} className="surface-card flex flex-col gap-2.5 px-3.5 py-3 transition-colors">
        <div className="flex items-start gap-2.5">
          <span className="grid size-9 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink-2">
            <BrandLogo text={[fam.title, activeVar.id]} fallback={Icon} size={20} />
          </span>
          <div className="min-w-0 flex-1">
            <div className="flex min-w-0 items-center gap-1.5">
              <h3 className="truncate text-[14px] font-semibold leading-tight tracking-tight text-ink">{fam.title}</h3>
              <span className="shrink-0 rounded-md bg-surface-3 px-1.5 py-0.5 text-[11.5px] font-medium leading-none text-ink-2">
                {fam.tag}
              </span>
            </div>
            <p className="mt-0.5 truncate font-mono text-[11.5px] leading-snug text-ink-4">{activeVar.id}</p>
          </div>
          <span className={`shrink-0 rounded-md px-2 py-0.5 text-[11.5px] font-medium leading-snug ${fitBadge.cls}`}>
            {fitBadge.text}
          </span>
        </div>

        <p className="line-clamp-2 text-[12.5px] leading-[1.45] text-ink-2">
          {activeVar.description}
        </p>

        <dl className="grid grid-cols-3 gap-x-3 gap-y-1 rounded-md border border-line/70 bg-surface px-2.5 py-1.5">
          {[
            { label: tx('VRAM', '显存'), value: `${activeVar.minVramGib}G` },
            { label: tx('Builds', '版本'), value: String(fam.variants.length) },
            { label: tx('Kind', '类型'), value: fam.kind === 'video' ? tx('Video', '视频') : tx('Image', '图像') },
          ].map((cell) => (
            <div key={cell.label} className="flex min-w-0 items-baseline gap-1.5 text-[11.5px] leading-[1.45]">
              <dt className="shrink-0 text-ink-3">{cell.label}</dt>
              <dd className="min-w-0 truncate font-mono font-medium tabular-nums text-ink">{cell.value}</dd>
            </div>
          ))}
        </dl>

        <div className="mt-auto flex flex-wrap items-center justify-between gap-2 border-t border-line/80 pt-2.5">
          {fam.variants.length > 1 ? (
            <div className="flex flex-wrap items-center gap-1">
              {fam.variants.map((v) => {
                const isSelected = v.id === activeVar.id;
                return (
                  <button
                    key={v.id}
                    type="button"
                    onClick={() => setSelectedVariants((prev) => ({ ...prev, [fam.key]: v.id }))}
                    className={`rounded-md px-2 py-0.5 text-[12px] transition-colors ${
                      isSelected
                        ? 'bg-surface-3 font-medium text-ink'
                        : 'text-ink-3 hover:bg-surface-2 hover:text-ink'
                    }`}
                  >
                    {v.pill}
                  </button>
                );
              })}
            </div>
          ) : null}

          <button
            type="button"
            onClick={() => onDeployModel(activeVar.id)}
            className="ml-auto inline-flex shrink-0 items-center gap-1 rounded-md border border-line-2 bg-surface px-2.5 py-1 text-[12.5px] font-medium text-ink transition-colors hover:border-ink hover:bg-surface-2"
          >
            <HugeiconsIcon icon={RocketIcon} className="h-3.5 w-3.5" />
            {tx('Deploy', '部署')}
          </button>
        </div>
      </article>
    );
  };

  const isEmpty =
    visibleLanguageFamilies.length === 0 &&
    visibleVisualFamilies.length === 0 &&
    visibleOllamaModels.length === 0;

  return (
    <div className="mx-auto max-w-[1060px] space-y-4">
      {/* Unified Omnibar + Intent Tabs */}
      <section className="space-y-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            if (isRemoteQuery || trimmedQuery.startsWith('ollama:')) {
              void inspectRepo();
            }
          }}
          className="flex flex-wrap items-center gap-2"
        >
          <div className="field-block flex min-w-[260px] flex-1 items-center gap-2 py-2 pr-3.5 pl-3.5 transition-colors focus-within:bg-surface">
            {isRemoteQuery ? (
              <HugeiconsIcon icon={Link02Icon} className="h-4 w-4 shrink-0 text-ink" />
            ) : (
              <HugeiconsIcon icon={Search01Icon} className="h-4 w-4 shrink-0 text-ink-4" />
            )}
            <input
              type="text"
              value={queryInput}
              onFocus={() => setSearchFocused(true)}
              onBlur={() => setSearchFocused(false)}
              onChange={(e) => setQueryInput(e.target.value)}
              placeholder={tx('Search models, or paste any Hugging Face / ModelScope repo URL to inspect & deploy', '搜索模型，或粘贴 Hugging Face / 魔搭仓库链接直接解析部署')}
              className="flex-1 bg-transparent text-[14px] text-ink outline-none placeholder:text-ink-4"
            />
            {queryInput && (
              <button
                type="button"
                onClick={() => {
                  setQueryInput('');
                  setInspected(null);
                }}
                className="text-ink-4 hover:text-ink"
                aria-label={tx('Clear', '清空')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
              </button>
            )}
          </div>
          {isRemoteQuery && (
            <>
              <select
                value={mirror}
                onChange={(e) => setMirror(e.target.value as 'auto' | 'mirror' | 'official')}
                className="rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 text-[14px] text-ink-2 outline-none focus:border-ink"
              >
                <option value="auto">{tx('Auto Source', '自动源')}</option>
                <option value="mirror">{tx('CN Mirror', '国内镜像')}</option>
                <option value="official">{tx('Official', '官方源')}</option>
              </select>
              <button
                type="submit"
                disabled={inspecting || !trimmedQuery}
                className="btn btn-primary disabled:opacity-40"
              >
                {inspecting && <HugeiconsIcon icon={Loading03Icon} className="h-3.5 w-3.5 animate-spin" />}
                {tx('Inspect', '解析版本')}
              </button>
            </>
          )}
          <button
            type="button"
            onClick={() => {
              setShowLocalImport((v) => !v);
              setShowHubSettings(false);
            }}
            className={`btn shrink-0 ${showLocalImport ? 'btn-primary' : 'btn-outline'}`}
            title={tx('Import a local .gguf model file directly from disk', '直接导入本机磁盘上的 .gguf 模型文件')}
          >
            <HugeiconsIcon icon={FolderOpenIcon} className="h-3.5 w-3.5" />
            {tx('Local GGUF', '本地 GGUF')}
          </button>
          <button
            type="button"
            onClick={() => {
              setShowHubSettings((v) => !v);
              setShowLocalImport(false);
            }}
            className={`btn relative size-9 shrink-0 p-0 ${showHubSettings ? 'btn-primary' : 'btn-outline'}`}
            title={
              state.hub_tokens?.hf_configured
                ? tx(`Hub tokens & engine settings (HF ${state.hub_tokens.hf_preview})`, `仓库令牌与引擎设置（已配 HF ${state.hub_tokens.hf_preview}）`)
                : tx('Hub access tokens & llama.cpp version settings', '仓库访问令牌与 llama.cpp 版本设置')
            }
            aria-label={tx('Hub access tokens and engine version settings', '仓库访问令牌与引擎版本设置')}
          >
            <HugeiconsIcon icon={SquareLock01Icon} className="h-3.5 w-3.5" />
            {(state.hub_tokens?.hf_configured || state.hub_tokens?.modelscope_configured) && (
              <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full bg-ok ring-2 ring-surface" />
            )}
          </button>
        </form>

        {/* Contextual quick-try repo suggestions only while search input is focused and empty */}
        {searchFocused && !trimmedQuery && (
          <div className="flex flex-wrap items-center gap-1.5 px-1 text-[14px] text-ink-4">
            <span>{tx('Try inspecting:', '示例仓库解析：')}</span>
            {HF_PRESETS.map((repo) => (
              <button
                key={repo}
                type="button"
                onMouseDown={(e) => {
                  e.preventDefault();
                  void inspectRepo(repo);
                }}
                className="rounded-lg bg-surface-3 px-2 py-0.5 font-mono text-[14px] text-ink-2 transition-colors hover:bg-line hover:text-ink"
              >
                {repo.split('/')[1]?.replace(/-GGUF$/i, '') || repo}
              </button>
            ))}
          </div>
        )}

        {showLocalImport && (
          <div className="rounded-lg border border-line bg-surface-2 p-3 text-[14px] space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="font-medium text-ink">
                {tx('Import local .gguf weights directly (served by local llama-server without re-downloading)', '直接导入本机 .gguf 权重文件（本机 llama-server 免下载托管）')}
              </span>
              <button
                type="button"
                onClick={() => setShowLocalImport(false)}
                className="rounded p-0.5 text-ink-4 hover:bg-line/70 hover:text-ink"
                aria-label={tx('Close local import panel', '关闭本地导入面板')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="grid gap-2 sm:grid-cols-2">
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={localGgufPath}
                  onChange={(e) => setLocalGgufPath(e.target.value)}
                  placeholder={tx('Main weight path, e.g. /models/model-Q4_K_M.gguf', '主权重路径，例如 D:/Models/model-Q4_K_M.gguf')}
                  className="min-w-0 flex-1 rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 font-mono text-[14px] text-ink outline-none focus:border-ink"
                />
                <button
                  type="button"
                  disabled={pickingLocal !== null}
                  onClick={() => void pickLocalGgufFile('main')}
                  className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 text-[14px] font-medium text-ink-2 transition-colors hover:border-ink hover:text-ink disabled:opacity-45"
                  title={tx('Open file picker for main .gguf weight', '打开系统文件选择器挑选 .gguf 主权重')}
                >
                  {pickingLocal === 'main' ? <HugeiconsIcon icon={Loading03Icon} className="h-3 w-3 animate-spin" /> : <HugeiconsIcon icon={FolderOpenIcon} className="h-3 w-3" />}
                  {tx('Browse…', '浏览…')}
                </button>
              </div>
              <div className="flex items-center gap-1.5">
                <input
                  type="text"
                  value={localMmprojPath}
                  onChange={(e) => setLocalMmprojPath(e.target.value)}
                  placeholder={tx('Optional: vision projector mmproj .gguf path', '可选：视觉编码器 mmproj-.gguf 路径')}
                  className="min-w-0 flex-1 rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 font-mono text-[14px] text-ink outline-none focus:border-ink"
                />
                <button
                  type="button"
                  disabled={pickingLocal !== null}
                  onClick={() => void pickLocalGgufFile('mmproj')}
                  className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 text-[14px] font-medium text-ink-2 transition-colors hover:border-ink hover:text-ink disabled:opacity-45"
                  title={tx('Optional: select matching mmproj vision file', '可选：选择同目录的视觉编码器 mmproj 文件')}
                >
                  {pickingLocal === 'mmproj' ? <HugeiconsIcon icon={Loading03Icon} className="h-3 w-3 animate-spin" /> : <HugeiconsIcon icon={FolderOpenIcon} className="h-3 w-3" />}
                  {tx('Browse…', '浏览…')}
                </button>
              </div>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-[14px] text-ink-4">{tx('Supports single-file or multi-shard .gguf (first shard) paths', '支持单文件或多片首片 .gguf，也可直接拖拽/粘贴绝对路径')}</span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={!localGgufPath.trim() || importingLocal}
                  onClick={() => void importLocalGguf(false)}
                  className="rounded-lg border border-line bg-surface px-3 py-1 font-medium text-ink-2 hover:bg-surface-2 disabled:opacity-40"
                >
                  {tx('Save Only', '仅导入模型库')}
                </button>
                <button
                  type="button"
                  disabled={!localGgufPath.trim() || importingLocal}
                  onClick={() => void importLocalGguf(true)}
                  className="inline-flex items-center gap-1 rounded-lg solid px-3 py-1 font-medium disabled:opacity-40"
                >
                  {importingLocal && <HugeiconsIcon icon={Loading03Icon} className="h-3 w-3 animate-spin" />}
                  {tx('Import & Deploy', '导入并部署')}
                </button>
              </div>
            </div>
          </div>
        )}

        {showHubSettings && (
          <div className="rounded-lg border border-line bg-surface-2 p-3 text-[14px] space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="font-medium text-ink">
                {tx('Gated Hub Tokens (stored locally in private/, never echoed) & Unified llama.cpp Tag', '受限仓库访问令牌（保存在本机 private/，绝不回显明文）与统一 llama.cpp 版本')}
              </span>
              <button
                type="button"
                onClick={() => setShowHubSettings(false)}
                className="rounded p-0.5 text-ink-4 hover:bg-line/70 hover:text-ink"
                aria-label={tx('Close token and engine settings', '关闭令牌与引擎配置面板')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
              </button>
            </div>
            <div className="grid gap-2.5 sm:grid-cols-3">
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-1 text-[14px] text-ink-3">
                  <span className="inline-flex items-center gap-1.5">
                    <span>Hugging Face Token</span>
                    <span
                      className={`rounded px-1.5 py-0.2 text-[14px] font-medium ${
                        state.hub_tokens?.hf_configured
                          ? 'bg-ok-soft text-ok'
                          : 'bg-line text-ink-3'
                      }`}
                    >
                      {state.hub_tokens?.hf_configured ? tx('Set', '已配置') : tx('Not set', '未配置')}
                    </span>
                  </span>
                  {state.hub_tokens?.hf_configured && (
                    <button type="button" onClick={() => void clearHubToken('hf_token')} className="text-err hover:underline">
                      {tx('Clear', '清除')} ({state.hub_tokens.hf_preview})
                    </button>
                  )}
                </div>
                <input
                  type="password"
                  value={hfTokenInput}
                  onChange={(e) => setHfTokenInput(e.target.value)}
                  placeholder={state.hub_tokens?.hf_configured ? tx('Configured (enter new value to replace)', '已配置（输入新值覆盖）') : tx('hf_... (for gated Llama/Gemma repos)', 'hf_...（解锁 Llama/Gemma 受限仓）')}
                  className="w-full rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 font-mono text-[14px] text-ink outline-none focus:border-ink"
                />
              </div>
              <div className="space-y-1">
                <div className="flex items-center justify-between gap-1 text-[14px] text-ink-3">
                  <span className="inline-flex items-center gap-1.5">
                    <span>{tx('ModelScope Token', '魔搭 ModelScope Token')}</span>
                    <span
                      className={`rounded px-1.5 py-0.2 text-[14px] font-medium ${
                        state.hub_tokens?.modelscope_configured
                          ? 'bg-ok-soft text-ok'
                          : 'bg-line text-ink-3'
                      }`}
                    >
                      {state.hub_tokens?.modelscope_configured ? tx('Set', '已配置') : tx('Not set', '未配置')}
                    </span>
                  </span>
                  {state.hub_tokens?.modelscope_configured && (
                    <button type="button" onClick={() => void clearHubToken('modelscope_token')} className="text-err hover:underline">
                      {tx('Clear', '清除')} ({state.hub_tokens.modelscope_preview})
                    </button>
                  )}
                </div>
                <input
                  type="password"
                  value={msTokenInput}
                  onChange={(e) => setMsTokenInput(e.target.value)}
                  placeholder={state.hub_tokens?.modelscope_configured ? tx('Configured (enter new value to replace)', '已配置（输入新值覆盖）') : tx('Optional: gated ModelScope repos', '可选：访问受限魔搭仓库')}
                  className="w-full rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 font-mono text-[14px] text-ink outline-none focus:border-ink"
                />
              </div>
              <div className="space-y-1">
                <div className="text-[14px] text-ink-3">
                  {tx('Cloud llama.cpp Tag (current', '云端统一 llama.cpp 标签（当前')}
                  <span className="font-mono text-ink">{state.runtime_versions?.llama_cpp_tag || 'b13509'}</span>
                  {tx(')', '）')}
                </div>
                <input
                  type="text"
                  value={llamaTagInput}
                  onChange={(e) => setLlamaTagInput(e.target.value)}
                  placeholder={tx(`Override tag (default ${state.runtime_versions?.llama_cpp_tag || 'b13509'})`, `输入新标签覆盖（默认 ${state.runtime_versions?.llama_cpp_tag || 'b13509'}）`)}
                  className="w-full rounded-lg border border-line-2 bg-surface px-2.5 py-1.5 font-mono text-[14px] text-ink outline-none focus:border-ink"
                />
              </div>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-[14px] text-ink-4">
                {!hfTokenInput.trim() && !msTokenInput.trim() && !llamaTagInput.trim()
                  ? tx('Enter a new token or llama.cpp tag to enable Save', '输入任意新令牌或修改 llama.cpp 标签后即可点击保存')
                  : tx('Click Save to apply immediately', '点击保存将立即更新本机配置')}
              </span>
              <button
                type="button"
                disabled={savingHubSettings || (!hfTokenInput.trim() && !msTokenInput.trim() && !llamaTagInput.trim())}
                onClick={() => void saveHubAndEngineSettings()}
                className="inline-flex items-center gap-1 rounded-lg solid px-3 py-1 font-medium disabled:opacity-40"
              >
                {savingHubSettings && <HugeiconsIcon icon={Loading03Icon} className="h-3 w-3 animate-spin" />}
                {tx('Save', '保存配置')}
              </button>
            </div>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex rounded-lg border border-line bg-surface-2 p-0.5 text-[14px]">
            {(
              [
                ['all', tx('All Curated', '全部推荐')],
                ['chat', tx('Chat & Coding', '对话与编程')],
                ['visual', tx('Image & Video', '图像与视频')],
                ['mine', myImportedTotal > 0 ? tx(`My Imports (${myImportedTotal})`, `我的导入 (${myImportedTotal})`) : tx('My Imports', '我的导入')],
              ] as Array<[CatalogTab, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setTab(id)}
                className={`rounded-lg px-3 py-1 font-medium transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-ink/20 ${
                  tab === id ? 'solid' : 'text-ink-3 hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <span className="text-[14px] text-ink-4">
            {tx('Paste any Hugging Face / ModelScope URL to deploy directly', '支持任意 Hugging Face / 魔搭链接直连部署')}
          </span>
        </div>

        {inspected && (inspected.kind === 'space' || inspected.kind === 'image_model') && (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-surface-2 px-4 py-3 text-[14px]">
            <div className="min-w-0">
              <div className="font-semibold text-ink">
                {tx(
                  `Detected ${inspected.kind === 'space' ? 'Hugging Face Space' : 'Image / Vision Model'}: ${inspected.title || inspected.repository}`,
                  `已识别为${inspected.kind === 'space' ? 'Hugging Face Space 应用' : '视觉 / 文生图模型'}：${inspected.title || inspected.repository}`,
                )}
              </div>
              <p className="mt-0.5 text-[14px] text-ink-3">
                {inspected.description || tx('Click "Deploy" to choose a GPU target.', '点击「去部署」直接选择算力与部署方式。')}
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-1.5">
              <button
                type="button"
                onClick={() => {
                  if (inspected.preset_id) {
                    onDeployModel(inspected.preset_id);
                  } else if (inspected.kind === 'space' && inspected.space_id) {
                    onDeployModel(`space:${inspected.space_id}`);
                  } else if (onOpenLinkDeploy) {
                    onOpenLinkDeploy();
                  }
                }}
                className="inline-flex items-center gap-1 rounded-lg solid px-3 py-1.5 text-[14px] font-medium"
              >
                <HugeiconsIcon icon={RocketIcon} className="h-3.5 w-3.5" />
                {tx('Deploy', '去部署')}
              </button>
              <button
                type="button"
                onClick={() => setInspected(null)}
                className="rounded-lg p-1.5 text-ink-4 hover:bg-line/70 hover:text-ink"
                aria-label={tx('Close inspect result', '关闭解析结果')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        {inspected &&
          (inspected.kind === 'safetensors' || inspected.kind === 'audio' || inspected.kind === 'video_model') && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line bg-surface-2 px-4 py-3 text-[14px]">
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2 font-semibold text-ink">
                  <span className="rounded solid px-1.5 py-0.5 font-mono text-[14px] font-medium">
                    {inspected.engine || 'vllm'}
                  </span>
                  <span className="truncate font-mono">{inspected.repository}</span>
                  {inspected.task && (
                    <span className="rounded bg-info-soft px-1.5 py-0.5 text-[14px] font-medium text-info">
                      {inspected.task.toUpperCase()}
                    </span>
                  )}
                </div>
                <p className="mt-1 text-[14px] text-ink-3">
                  {inspected.description}
                  {inspected.min_vram_gib ? tx(` · ~${inspected.min_vram_gib}G VRAM`, ` · 约需 ${inspected.min_vram_gib}G 显存`) : ''}
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-1.5">
                <button
                  type="button"
                  disabled={addingFile === inspected.repository}
                  onClick={() => void addRepoEngineModel(false)}
                  className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2.5 py-1.5 text-[14px] font-medium text-ink-2 hover:bg-surface-2"
                >
                  <HugeiconsIcon icon={PlusSignIcon} className="h-3.5 w-3.5" />
                  {tx('Save', '收藏')}
                </button>
                <button
                  type="button"
                  disabled={addingFile === inspected.repository}
                  onClick={() => void addRepoEngineModel(true)}
                  className="inline-flex items-center gap-1 rounded-lg solid px-3 py-1.5 text-[14px] font-medium"
                >
                  <HugeiconsIcon icon={RocketIcon} className="h-3.5 w-3.5" />
                  {tx('Deploy Now', '直接部署')}
                </button>
                <button
                  type="button"
                  onClick={() => setInspected(null)}
                  className="rounded-lg p-1.5 text-ink-4 hover:bg-line/70 hover:text-ink"
                  aria-label={tx('Close inspect result', '关闭解析结果')}
                >
                  <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          )}

        {inspected &&
          inspected.kind !== 'space' &&
          inspected.kind !== 'image_model' &&
          inspected.kind !== 'safetensors' &&
          inspected.kind !== 'audio' &&
          inspected.kind !== 'video_model' &&
          Array.isArray(inspected.files) && (
            <div className="overflow-hidden rounded-lg border border-line">
              {inspected.resolved_from && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-ok-line bg-ok-soft/70 px-3.5 py-2 text-[14px] text-ok">
                  <span>
                    {tx('Original repo', '原仓库')}
                    <strong className="font-mono">{inspected.resolved_from}</strong>
                    {tx('has no GGUF; auto-matched', '不含 GGUF，已自动匹配')}
                    <strong className="font-mono">{inspected.repository}</strong>
                  </span>
                  {(inspected.companion_repos?.length || 0) > 1 && (
                    <div className="flex flex-wrap items-center gap-1">
                      {inspected.companion_repos!.map((comp) => (
                        <button
                          key={`${comp.source_platform}:${comp.repository}`}
                          type="button"
                          onClick={() => void inspectRepo(comp.url)}
                          className={`rounded px-1.5 py-0.5 font-mono text-[14px] transition-colors ${
                            comp.repository === inspected.repository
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
              <div className="flex flex-wrap items-center justify-between gap-2 bg-surface-2 px-3.5 py-2 text-[14px]">
                <div className="flex items-center gap-2">
                  <strong className="font-mono text-ink">{inspected.repository}</strong>
                  <span className="font-mono text-[14px] text-ink-3">@{inspected.revision.slice(0, 8)}</span>
                  {inspected.task && inspected.task !== 'chat' && (
                    <span className="rounded bg-info-soft px-1.5 py-0.5 text-[14px] font-medium text-info">
                      {inspected.task === 'embedding' ? tx('Embedding', '向量 Embedding') : tx('Rerank', '重排 Rerank')}
                    </span>
                  )}
                  {inspected.recommended_engine && inspected.recommended_engine.alternatives.length > 1 && (
                    <select
                      value={selectedEngine || inspected.recommended_engine.engine}
                      onChange={(e) => setSelectedEngine(e.target.value)}
                      className="rounded border border-line-2 bg-surface px-1.5 py-0.5 font-mono text-[14px] text-ink outline-none"
                      title={tx('Select inference engine', '选择推理引擎')}
                    >
                      {inspected.recommended_engine.alternatives.map((eng) => (
                        <option key={eng} value={eng}>
                          {tx(`Engine: ${eng}`, `引擎: ${eng}`)}
                        </option>
                      ))}
                    </select>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[14px] text-ink-3">
                    {tx(`${inspected.files.length} GGUF variants · ${inspected.metadata_source}`, `${inspected.files.length} 个 GGUF 版本 · 来源 ${inspected.metadata_source}`)}
                  </span>
                  <button
                    type="button"
                    onClick={() => setInspected(null)}
                    className="rounded p-0.5 text-ink-4 hover:bg-line/70 hover:text-ink"
                    aria-label={tx('Close inspect result', '关闭解析结果')}
                  >
                    <HugeiconsIcon icon={Cancel01Icon} className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
              {inspected.aux_files?.mmproj && inspected.aux_files.mmproj.length > 0 && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line bg-ok-soft/50 px-3.5 py-2 text-[14px] text-ok">
                  <span className="font-medium">{tx('Multimodal vision projector (mmproj) detected — will mount automatically:', '检测到多模态视觉编码器（mmproj），导入时将自动挂载：')}</span>
                  <select
                    value={selectedMmproj}
                    onChange={(e) => setSelectedMmproj(e.target.value)}
                    className="max-w-[340px] rounded-lg border border-ok-line bg-surface px-2 py-1 font-mono text-[14px] text-ink outline-none focus:border-ok"
                  >
                    {inspected.aux_files.mmproj.map((m) => (
                      <option key={m.filename} value={m.filename}>
                        {m.filename} ({m.download_gib} GB)
                      </option>
                    ))}
                    <option value="">{tx('No vision projector (text only)', '不挂载视觉编码器（仅纯文本）')}</option>
                  </select>
                </div>
              )}
              <div className="max-h-64 divide-y divide-surface-3 overflow-y-auto">
                {inspected.files.map((f) => (
                  <div key={f.filename} className="flex flex-wrap items-center justify-between gap-2 px-3.5 py-2.5 text-[14px]">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="rounded solid px-1.5 py-0.5 font-mono text-[14px] font-medium">
                          {f.quant}
                        </span>
                        {f.shard_count && f.shard_count > 1 && (
                          <span className="rounded bg-info-soft px-1.5 py-0.5 text-[14px] font-medium text-info">
                            {tx(`${f.shard_count} shards`, `${f.shard_count} 分片`)}
                          </span>
                        )}
                        <span className="truncate font-mono text-[14px] text-ink">{f.filename}</span>
                      </div>
                      <div className="mt-1 flex items-center gap-3 font-mono text-[14px] text-ink-3">
                        <span>{f.download_gib} GB</span>
                        <span>
                          {f.hybrid_providers?.includes('modelscope-nvidia')
                            ? tx(`~${f.min_vram_gib}G (supports 24G + RAM hybrid offload)`, `约需 ${f.min_vram_gib}G（支持 24G+内存混合卸载）`)
                            : tx(`~${f.min_vram_gib}G VRAM`, `约需 ${f.min_vram_gib}G 显存`)}
                        </span>
                        <span>SHA {f.sha256.slice(0, 10)}</span>
                      </div>
                    </div>
                    <div className="flex shrink-0 items-center gap-1.5">
                      <button
                        type="button"
                        disabled={addingFile === f.filename}
                        onClick={() => void addCustom(f, false)}
                        className="inline-flex items-center gap-1 rounded-lg border border-line px-2.5 py-1 text-[14px] font-medium text-ink-2 hover:bg-surface-2"
                      >
                        <HugeiconsIcon icon={PlusSignIcon} className="h-3 w-3" />
                        {tx('Save', '收藏')}
                      </button>
                      <button
                        type="button"
                        disabled={addingFile === f.filename}
                        onClick={() => void addCustom(f, true)}
                        className="inline-flex items-center gap-1 rounded-lg solid px-2.5 py-1 text-[14px] font-medium"
                      >
                        <HugeiconsIcon icon={RocketIcon} className="h-3 w-3" />
                        {tx('Deploy', '直接部署')}
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
      </section>

      {/* Two-Column Family-Grouped Catalog */}
      {visibleLanguageFamilies.length > 0 && (
        <section className="space-y-2">
          {tab === 'all' && (
            <h2 className="px-0.5 text-[13px] font-semibold text-ink-3">
              {tx('Chat & Multimodal', '对话与多模态')}
            </h2>
          )}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {visibleLanguageFamilies.map(renderLanguageCard)}
          </div>
        </section>
      )}

      {visibleVisualFamilies.length > 0 && (
        <section className="space-y-2">
          {tab === 'all' && (
            <h2 className="px-0.5 text-[13px] font-semibold text-ink-3">
              {tx('Image & Video', '图像与视频创作')}
            </h2>
          )}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {visibleVisualFamilies.map(renderVisualCard)}
          </div>
        </section>
      )}

      {visibleOllamaModels.length > 0 && (
        <section className="space-y-2">
          <h2 className="px-0.5 text-[13px] font-semibold text-ink-3">
            {tx(`Local Ollama (${visibleOllamaModels.length})`, `本机 Ollama (${visibleOllamaModels.length})`)}
          </h2>
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
            {visibleOllamaModels.map((m) => (
              <article
                key={`ollama:${m.name}`}
                className="surface-card flex items-center justify-between gap-3 px-3.5 py-3 transition-colors"
              >
                <div className="flex min-w-0 items-center gap-2.5">
                  <span className="grid size-8 shrink-0 place-items-center rounded-lg border border-line/70 bg-surface-2 text-ink-2">
                    <BrandLogo text={[m.name, 'ollama']} fallback={CpuIcon} size={18} />
                  </span>
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <h3 className="truncate font-mono text-[13.5px] font-semibold text-ink">{m.name}</h3>
                      <span className="rounded-md bg-ok-soft px-1.5 py-0.5 text-[11.5px] font-medium leading-none text-ok">
                        {tx('Local Ollama', '本机 Ollama')}
                      </span>
                    </div>
                    <div className="mt-0.5 flex items-center gap-2 font-mono text-[11.5px] text-ink-3">
                      {m.size_gib && <span>{m.size_gib} GB</span>}
                      {m.parameter_size && <span>· {m.parameter_size}</span>}
                      {m.quantization && <span>· {m.quantization}</span>}
                    </div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => onDeployModel(`ollama:${m.name}`)}
                  className="inline-flex shrink-0 items-center gap-1 rounded-md border border-line-2 bg-surface px-2.5 py-1 text-[12.5px] font-medium text-ink transition-colors hover:border-ink hover:bg-surface-2"
                >
                  <HugeiconsIcon icon={RocketIcon} className="h-3.5 w-3.5" />
                  {tx('Deploy', '部署')}
                </button>
              </article>
            ))}
          </div>
        </section>
      )}

      {isEmpty && (
        <div className="rounded-lg border border-line bg-surface px-6 py-12 text-center">
          {tab === 'mine' && !q ? (
            <div className="mx-auto max-w-md space-y-2.5">
              <div className="text-[14px] font-semibold text-ink">{tx('No imported or saved models yet', '还没有导入或收藏模型')}</div>
              <p className="text-[14px] leading-relaxed text-ink-3">
                {state.local?.ollama?.running
                  ? tx(
                      'Local Ollama is running with no models pulled yet. Import a local .gguf file or paste any Hugging Face / ModelScope link above.',
                      '本机 Ollama 已连接但暂未拉取模型；你可以直接导入本地磁盘的 .gguf 文件，或在上方粘贴 Hugging Face / 魔搭链接收藏模型。',
                    )
                  : tx(
                      'Import local .gguf files from disk, paste any Hugging Face / ModelScope repository link, or start local Ollama to auto-sync models.',
                      '支持直接导入本地磁盘的 .gguf 文件、粘贴任意 Hugging Face / 魔搭仓库链接，或启动本机 Ollama 自动同步本地模型。',
                    )}
              </p>
              <div className="flex items-center justify-center gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => {
                    setShowLocalImport(true);
                    setShowHubSettings(false);
                  }}
                  className="inline-flex items-center gap-1.5 rounded-lg solid px-3.5 py-1.5 text-[14px] font-medium"
                >
                  <HugeiconsIcon icon={FolderOpenIcon} className="h-3.5 w-3.5" />
                  {tx('Import Local GGUF', '导入本地 GGUF')}
                </button>
              </div>
            </div>
          ) : (
            <p className="text-[14px] text-ink-3">
              {tx(
                'No matching models. Paste a Hugging Face / ModelScope repo link above to inspect directly, or click "Local GGUF" to import weights from disk.',
                '没有匹配的模型，可以在上方粘贴 Hugging Face / 魔搭仓库链接直接解析，或点击「本地 GGUF」导入磁盘权重。',
              )}
            </p>
          )}
        </div>
      )}
    </div>
  );
}
