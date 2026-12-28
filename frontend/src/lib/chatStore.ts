import { apiRequest } from './api';
import { txGlobal, type Locale } from './i18n';

export interface ChatMetrics {
  ttft_ms: number;
  elapsed_s: number;
  tps: number;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  reasoning?: string;
  images?: string[];
  metrics?: ChatMetrics;
  finishReason?: string;
}

export interface ChatSettings {
  systemPrompt: string;
  temperature: number;
  maxTokens: number;
  enableThinking: boolean;
}

export interface ChatThread {
  id: string;
  title: string;
  serviceId: string;
  updatedAt: number;
  messages: ChatMessage[];
  settings: ChatSettings;
}

export function getSystemPresets(locale: Locale): Array<{ label: string; prompt: string }> {
  if (locale === 'zh') {
    return [
      { label: '默认助手', prompt: '' },
      {
        label: '精炼直答',
        prompt: '请使用简洁、直接的中文回答，先给结论，再给关键要点，避免客套和废话。',
      },
      {
        label: '全栈工程师',
        prompt: '你是一名资深全栈工程师，给出可直接运行的完整代码与精准排错建议，注明边界条件。',
      },
      {
        label: '中英精译',
        prompt: '你是专业中英双语译者。直接输出自然、地道、忠实原意的译文，保留专有名词与代码原样。',
      },
    ];
  }
  return [
    { label: 'Default', prompt: '' },
    {
      label: 'Concise',
      prompt: 'Answer concisely and directly. Lead with the conclusion, followed by key points, with no filler.',
    },
    {
      label: 'Full-Stack Engineer',
      prompt: 'You are a senior full-stack engineer. Provide complete runnable code, root-cause fixes, and call out edge cases.',
    },
    {
      label: 'Translator',
      prompt: 'You are a professional translator. Output natural, accurate translations while preserving identifiers and code verbatim.',
    },
  ];
}

export const SYSTEM_PRESETS = getSystemPresets('en');

export const DEFAULT_CHAT_SETTINGS: ChatSettings = {
  systemPrompt: '',
  temperature: 0.7,
  maxTokens: 8192,
  enableThinking: false,
};

const STORAGE_KEY = 'aetherhub.chat.threads.v1';
const MAX_THREADS = 40;

export function createThread(serviceId: string, settings?: Partial<ChatSettings>): ChatThread {
  return {
    id: `chat-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    title: txGlobal('New Chat', '新对话'),
    serviceId,
    updatedAt: Date.now(),
    messages: [],
    settings: { ...DEFAULT_CHAT_SETTINGS, ...(settings || {}) },
  };
}

export function loadThreads(): ChatThread[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((t) => t && typeof t.id === 'string' && Array.isArray(t.messages))
      .map((t) => ({
        ...t,
        settings: { ...DEFAULT_CHAT_SETTINGS, ...(t.settings || {}) },
      }))
      .slice(0, MAX_THREADS);
  } catch {
    return [];
  }
}

export function saveThreads(threads: ChatThread[]): void {
  try {
    // Strip heavy base64 images from localStorage (5MB cap) so sessions never silently drop;
    // full multimodal payloads remain persisted on the local server via /api/chat/sessions.
    const compact = [...threads]
      .sort((a, b) => b.updatedAt - a.updatedAt)
      .slice(0, MAX_THREADS)
      .map((t) => ({
        ...t,
        messages: t.messages.map((m) =>
          m.images && m.images.length > 0 ? { ...m, images: undefined } : m,
        ),
      }));
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(compact));
  } catch {
    // ignore quota errors
  }
}

export async function fetchServerThreads(): Promise<ChatThread[] | null> {
  try {
    const res = await apiRequest<{ sessions?: Array<Record<string, unknown>> }>('/api/chat/sessions');
    if (!Array.isArray(res?.sessions)) return null;
    return res.sessions
      .filter((s) => s && typeof s.id === 'string' && Array.isArray(s.messages))
      .map((s) => {
        const rawSettings = (s.settings && typeof s.settings === 'object' ? s.settings : {}) as Partial<ChatSettings>;
        return {
          id: String(s.id),
          title: String(s.title || txGlobal('New Chat', '新对话')),
          serviceId: String(s.serviceId || ''),
          updatedAt: Number(s.updatedAt || Date.now()),
          messages: (s.messages as ChatMessage[]).filter((m) => m && (m.role === 'user' || m.role === 'assistant')),
          settings: {
            ...DEFAULT_CHAT_SETTINGS,
            ...rawSettings,
            systemPrompt:
              typeof s.systemPrompt === 'string'
                ? s.systemPrompt
                : typeof rawSettings.systemPrompt === 'string'
                  ? rawSettings.systemPrompt
                  : '',
          },
        };
      });
  } catch {
    return null;
  }
}

export async function syncThreadToServer(thread: ChatThread): Promise<void> {
  try {
    await apiRequest('/api/chat/sessions', {
      method: 'POST',
      body: {
        id: thread.id,
        title: thread.title,
        serviceId: thread.serviceId,
        systemPrompt: thread.settings?.systemPrompt || '',
        settings: thread.settings,
        messages: thread.messages,
        updatedAt: thread.updatedAt,
      },
    });
  } catch {
    // non-fatal; localStorage still holds the thread
  }
}

export async function deleteServerThread(id: string): Promise<void> {
  try {
    await apiRequest(`/api/chat/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' });
  } catch {
    // ignore
  }
}

export function exportThreadMarkdown(thread: ChatThread, modelTitle?: string): string {
  const lines: string[] = [`# ${thread.title || txGlobal('AetherHub Chat Transcript', 'AetherHub 对话记录')}`];
  if (modelTitle) {
    lines.push('', `> ${txGlobal('Model', '模型')}: ${modelTitle}`);
  }
  if (thread.settings?.systemPrompt?.trim()) {
    lines.push('', `## System Prompt`, '', thread.settings.systemPrompt.trim());
  }
  for (const m of thread.messages) {
    lines.push('', `## ${m.role === 'user' ? 'User' : 'Assistant'}`);
    if (m.images?.length) {
      lines.push('', `*[${txGlobal(`${m.images.length} attached image(s)`, `附带 ${m.images.length} 张图片`)}]*`);
    }
    if (m.reasoning) {
      lines.push('', '<details><summary>Thinking</summary>', '', m.reasoning, '', '</details>');
    }
    lines.push('', m.content || '');
  }
  return lines.join('\n').trim() + '\n';
}
