import { useEffect, useMemo, useRef, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { BrainIcon, Cancel01Icon, Copy01Icon, Delete02Icon, Download01Icon, ImagePlusIcon, Maximize01Icon, MessageSquarePlusIcon, Minimize01Icon, RotateCcwIcon, SentIcon, SidebarLeftIcon, SlidersHorizontalIcon, SquareIcon, Tick02Icon, ZapIcon } from '@hugeicons/core-free-icons';
import type { DeployedService } from '../types';
import { copyToClipboard, formatContext, getCsrfToken } from '../lib/api';
import {
  type ChatMessage,
  type ChatSettings,
  type ChatThread,
  createThread,
  DEFAULT_CHAT_SETTINGS,
  deleteServerThread,
  exportThreadMarkdown,
  fetchServerThreads,
  getSystemPresets,
  loadThreads,
  saveThreads,
  syncThreadToServer,
} from '../lib/chatStore';
import { useI18n } from '../lib/i18n';
import { MarkdownContent } from './MarkdownContent';

interface ChatWorkspaceProps {
  mode: 'workspace' | 'drawer';
  services: DeployedService[];
  healthServices?: Record<string, { ready: boolean; label: string }>;
  initialServiceId?: string;
  initialThreadId?: string;
  wideDrawer?: boolean;
  onToggleWideDrawer?: () => void;
  onExpandToWorkspace?: (serviceId: string, threadId: string) => void;
  onCloseDrawer?: () => void;
  onOpenDeploy?: () => void;
  onNotify?: (msg: string, tone?: 'info' | 'error') => void;
}

const MAX_TOKEN_OPTIONS = [1024, 2048, 4096, 8192, 16384, 32768];

export function ChatWorkspace({
  mode,
  services,
  healthServices,
  initialServiceId,
  initialThreadId,
  wideDrawer,
  onToggleWideDrawer,
  onExpandToWorkspace,
  onCloseDrawer,
  onOpenDeploy,
  onNotify,
}: ChatWorkspaceProps) {
  const { locale, tx } = useI18n();
  const systemPresets = useMemo(() => getSystemPresets(locale), [locale]);
  const languageServices = useMemo(
    () => services.filter((s) => s.kind === 'language' && s.status === 'ready'),
    [services],
  );

  const [threads, setThreads] = useState<ChatThread[]>(() => loadThreads());
  const [activeThreadId, setActiveThreadId] = useState<string>(() => {
    const loaded = loadThreads();
    if (initialThreadId && loaded.some((t) => t.id === initialThreadId)) return initialThreadId;
    if (initialServiceId) {
      const match = loaded.find((t) => t.serviceId === initialServiceId);
      if (match) return match.id;
    }
    return loaded[0]?.id || '';
  });

  const [selectedServiceId, setSelectedServiceId] = useState<string>(
    () => initialServiceId || languageServices[0]?.id || '',
  );
  const [sidebarOpen, setSidebarOpen] = useState(mode === 'workspace');
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [input, setInput] = useState('');
  const [pendingImages, setPendingImages] = useState<string[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState('');
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const pinnedBottomRef = useRef(true);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const hydratedRef = useRef(false);

  // Hydrate server-side persisted sessions on mount (merges with localStorage)
  useEffect(() => {
    if (hydratedRef.current) return;
    hydratedRef.current = true;
    void fetchServerThreads().then((remote) => {
      if (!remote || remote.length === 0) return;
      setThreads((local) => {
        const merged = new Map<string, ChatThread>();
        for (const t of local) merged.set(t.id, t);
        for (const t of remote) {
          const existing = merged.get(t.id);
          if (!existing || t.updatedAt > existing.updatedAt) {
            merged.set(t.id, t);
          }
        }
        return Array.from(merged.values()).sort((a, b) => b.updatedAt - a.updatedAt);
      });
    });
  }, []);

  // Persist threads to localStorage and sync active thread to server when idle
  useEffect(() => {
    if (!streaming) {
      saveThreads(threads);
      const current = threads.find((t) => t.id === activeThreadId);
      if (current && current.messages.length > 0) {
        void syncThreadToServer(current);
      }
    }
  }, [threads, streaming, activeThreadId]);

  // Sync external initialServiceId / initialThreadId when switching from drawer -> workspace or opening a service
  useEffect(() => {
    if (initialThreadId && threads.some((t) => t.id === initialThreadId)) {
      setActiveThreadId(initialThreadId);
    }
  }, [initialThreadId]);

  useEffect(() => {
    if (initialServiceId) {
      setSelectedServiceId(initialServiceId);
    } else if (!selectedServiceId && languageServices[0]) {
      setSelectedServiceId(languageServices[0].id);
    }
  }, [initialServiceId, languageServices, selectedServiceId]);

  // Ensure an active thread always exists once a service is available
  useEffect(() => {
    const targetSvc = selectedServiceId || languageServices[0]?.id || '';
    if (!targetSvc) return;
    if (!activeThreadId || !threads.some((t) => t.id === activeThreadId)) {
      const existing = threads.find((t) => t.serviceId === targetSvc) || threads[0];
      if (existing) {
        setActiveThreadId(existing.id);
      } else {
        const fresh = createThread(targetSvc);
        setThreads([fresh]);
        setActiveThreadId(fresh.id);
      }
    }
  }, [activeThreadId, threads, selectedServiceId, languageServices]);

  const activeThread = useMemo(
    () => threads.find((t) => t.id === activeThreadId) || null,
    [threads, activeThreadId],
  );

  const activeService = useMemo(() => {
    const wantedId = selectedServiceId || activeThread?.serviceId || '';
    return languageServices.find((s) => s.id === wantedId) || languageServices[0] || null;
  }, [languageServices, selectedServiceId, activeThread?.serviceId]);

  // Auto-scroll only when the user is already near the bottom (never hijack scroll-up)
  useEffect(() => {
    const el = listRef.current;
    if (!el || !pinnedBottomRef.current) return;
    el.scrollTo({ top: el.scrollHeight });
  }, [activeThread?.messages, streaming]);

  // Auto-resize textarea height
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = 'auto';
    ta.style.height = `${Math.min(ta.scrollHeight, mode === 'workspace' ? 200 : 140)}px`;
  }, [input, mode]);

  // Cleanup active fetch on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const updateActiveThread = (updater: (t: ChatThread) => ChatThread) => {
    setThreads((prev) => prev.map((t) => (t.id === activeThreadId ? updater(t) : t)));
  };

  const updateSettings = (patch: Partial<ChatSettings>) => {
    if (!activeThread) return;
    updateActiveThread((t) => ({
      ...t,
      settings: { ...t.settings, ...patch },
    }));
  };

  const handleNewThread = () => {
    if (streaming) {
      abortRef.current?.abort();
      setStreaming(false);
    }
    const svcId = activeService?.id || selectedServiceId || '';
    const fresh = createThread(svcId, activeThread?.settings);
    setThreads((prev) => [fresh, ...prev]);
    setActiveThreadId(fresh.id);
    setError('');
    setInput('');
  };

  const handleDeleteThread = (id: string) => {
    if (!window.confirm(tx('Delete this conversation thread?', '确认删除这条历史对话吗？'))) return;
    if (id === activeThreadId && streaming) {
      abortRef.current?.abort();
      setStreaming(false);
    }
    void deleteServerThread(id);
    setThreads((prev) => {
      const next = prev.filter((t) => t.id !== id);
      if (id === activeThreadId) {
        if (next[0]) {
          setActiveThreadId(next[0].id);
        } else if (activeService) {
          const fresh = createThread(activeService.id);
          setActiveThreadId(fresh.id);
          return [fresh];
        } else {
          setActiveThreadId('');
        }
      }
      return next;
    });
  };

  const handleStop = () => {
    abortRef.current?.abort();
  };

  const streamCompletion = async (
    threadId: string,
    history: ChatMessage[],
    settings: ChatSettings,
    options?: { rollbackUserOnPreTokenError?: boolean },
  ) => {
    if (!activeService) return;
    setError('');
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    const defaultTitle = tx('New Chat', '新对话');
    const firstUser = history.find((m) => m.role === 'user')?.content || defaultTitle;
    const derivedTitle = firstUser.replace(/\s+/g, ' ').trim().slice(0, 28) || defaultTitle;

    setThreads((prev) =>
      prev.map((t) =>
        t.id === threadId
          ? {
              ...t,
              title: t.messages.length === 0 || t.title === '新对话' || t.title === 'New Chat' ? derivedTitle : t.title,
              serviceId: activeService.id,
              updatedAt: Date.now(),
              messages: [...history, { role: 'assistant', content: '', reasoning: '' }],
            }
          : t,
      ),
    );

    const wireMessages: Array<{
      role: string;
      content: string | Array<{ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }>;
    }> = [];
    if (settings.systemPrompt.trim()) {
      wireMessages.push({ role: 'system', content: settings.systemPrompt.trim() });
    }
    for (const m of history) {
      if (m.role === 'user' && m.images && m.images.length > 0) {
        const parts: Array<{ type: 'text'; text: string } | { type: 'image_url'; image_url: { url: string } }> = [];
        if (m.content) parts.push({ type: 'text', text: m.content });
        for (const url of m.images) {
          parts.push({ type: 'image_url', image_url: { url } });
        }
        wireMessages.push({ role: 'user', content: parts });
      } else {
        wireMessages.push({ role: m.role, content: m.content });
      }
    }

    let reply = '';
    let reasoning = '';
    let metrics: ChatMessage['metrics'];
    let finishReason: string | undefined;

    try {
      const resp = await fetch('/api/services/chat', {
        method: 'POST',
        signal: controller.signal,
        headers: {
          'Content-Type': 'application/json',
          'X-Workbench-Token': getCsrfToken(),
        },
        body: JSON.stringify({
          service_id: activeService.id,
          messages: wireMessages,
          temperature: settings.temperature,
          max_tokens: settings.maxTokens,
          enable_thinking: settings.enableThinking,
        }),
      });
      if (!resp.ok || !resp.body) {
        const body = await resp.text();
        let errText = `HTTP ${resp.status}`;
        try {
          errText = JSON.parse(body).error || errText;
        } catch {
          // ignore
        }
        throw new Error(errText);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let currentEvent = '';
      let lastPaint = 0;

      const flushAssistantFrame = (force = false) => {
        const now = performance.now();
        if (!force && now - lastPaint < 50) return;
        lastPaint = now;
        setThreads((prev) =>
          prev.map((t) =>
            t.id === threadId
              ? {
                  ...t,
                  updatedAt: Date.now(),
                  messages: [
                    ...history,
                    { role: 'assistant', content: reply, reasoning, metrics, ...(finishReason ? { finishReason } : {}) },
                  ],
                }
              : t,
          ),
        );
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? '';
        for (const line of lines) {
          if (line.startsWith('event:')) {
            currentEvent = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            const raw = line.slice(5).trim();
            if (!raw || raw === '[DONE]') {
              currentEvent = '';
              continue;
            }
            try {
              const parsed = JSON.parse(raw);
              if (currentEvent === 'metrics') {
                metrics = parsed;
              } else if (currentEvent === 'error') {
                setError(parsed.error || tx('Generation interrupted', '生成中断'));
              } else {
                const choice0 = parsed?.choices?.[0];
                if (typeof choice0?.finish_reason === 'string' && choice0.finish_reason) {
                  finishReason = choice0.finish_reason;
                }
                const deltaObj = choice0?.delta || {};
                const deltaReason = deltaObj.reasoning_content || deltaObj.reasoning;
                if (deltaReason) {
                  reasoning += deltaReason;
                }
                if (deltaObj.content) {
                  reply += deltaObj.content;
                }
              }
              flushAssistantFrame(false);
            } catch {
              // skip malformed line
            }
            currentEvent = '';
          }
        }
      }
      flushAssistantFrame(true);
    } catch (err) {
      if (err instanceof DOMException && err.name === 'AbortError') {
        if (!reply && !reasoning) {
          setThreads((prev) => prev.map((t) => (t.id === threadId ? { ...t, messages: history } : t)));
        }
      } else {
        setError(err instanceof Error ? err.message : tx('Chat request failed', '对话请求失败'));
        const canRollbackUser =
          Boolean(options?.rollbackUserOnPreTokenError) &&
          !reply &&
          !reasoning &&
          history.length > 0 &&
          history[history.length - 1].role === 'user';
        if (canRollbackUser) {
          const failedUser = history[history.length - 1];
          const prevHistory = history.slice(0, -1);
          setThreads((prev) => prev.map((t) => (t.id === threadId ? { ...t, messages: prevHistory } : t)));
          setInput((cur) => (cur.trim() ? cur : failedUser.content));
          if (failedUser.images && failedUser.images.length > 0) {
            setPendingImages((cur) => (cur.length > 0 ? cur : failedUser.images || []));
          }
        } else {
          setThreads((prev) => prev.map((t) => (t.id === threadId ? { ...t, messages: history } : t)));
        }
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  };

  const attachImageFiles = (files: FileList | File[]) => {
    const arr = Array.from(files).filter((f) => f.type.startsWith('image/'));
    if (!arr.length) return;
    for (const file of arr.slice(0, 4)) {
      if (file.size > 4 * 1024 * 1024) {
        onNotify?.(tx('Each image must be smaller than 4 MB', '单张图片需小于 4 MB'), 'error');
        continue;
      }
      const reader = new FileReader();
      reader.onload = () => {
        if (typeof reader.result === 'string' && reader.result.startsWith('data:image/')) {
          setPendingImages((prev) => [...prev, reader.result as string].slice(0, 4));
        }
      };
      reader.readAsDataURL(file);
    }
  };

  const handleExportMarkdown = () => {
    if (!activeThread || activeThread.messages.length === 0) return;
    const md = exportThreadMarkdown(activeThread, activeService?.title);
    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${(activeThread.title || 'aetherhub-chat').replace(/[\\/:*?"<>|]/g, '_')}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    onNotify?.(tx('Exported conversation as Markdown', '已导出 Markdown 对话记录'));
  };

  const handleSend = async () => {
    const text = input.trim();
    if ((!text && pendingImages.length === 0) || streaming || !activeService) return;
    let thread = activeThread;
    if (!thread) {
      thread = createThread(activeService.id);
      setThreads((prev) => [thread!, ...prev]);
      setActiveThreadId(thread.id);
    }
    const userMsg: ChatMessage = {
      role: 'user',
      content: text || tx('Please describe this image', '请描述这张图片'),
      ...(pendingImages.length > 0 ? { images: [...pendingImages] } : {}),
    };
    const nextHistory: ChatMessage[] = [...thread.messages, userMsg];
    setInput('');
    setPendingImages([]);
    await streamCompletion(thread.id, nextHistory, thread.settings || DEFAULT_CHAT_SETTINGS, {
      rollbackUserOnPreTokenError: true,
    });
  };

  const handleRegenerate = async (overrideSettings?: Partial<ChatSettings>) => {
    if (streaming || !activeThread || !activeService || activeThread.messages.length === 0) return;
    const msgs = [...activeThread.messages];
    if (msgs[msgs.length - 1].role === 'assistant') {
      msgs.pop();
    }
    if (msgs.length === 0 || msgs[msgs.length - 1].role !== 'user') return;
    const nextSettings: ChatSettings = {
      ...(activeThread.settings || DEFAULT_CHAT_SETTINGS),
      ...(overrideSettings || {}),
    };
    if (overrideSettings) {
      updateSettings(overrideSettings);
    }
    await streamCompletion(activeThread.id, msgs, nextSettings);
  };

  const handleContinueTruncated = async () => {
    if (streaming || !activeThread || !activeService) return;
    const prompt = tx(
      'Please continue right from where you stopped without repeating previous text.',
      '请从刚才中断的地方继续输出，不要重复已写内容。',
    );
    const nextHistory: ChatMessage[] = [...activeThread.messages, { role: 'user', content: prompt }];
    await streamCompletion(activeThread.id, nextHistory, activeThread.settings || DEFAULT_CHAT_SETTINGS, {
      rollbackUserOnPreTokenError: true,
    });
  };

  const handleCopyMsg = async (idx: number, text: string) => {
    if (await copyToClipboard(text)) {
      setCopiedIdx(idx);
      onNotify?.(tx('Copied message', '已复制消息内容'));
      setTimeout(() => setCopiedIdx(null), 1500);
    }
  };

  const settings = activeThread?.settings || DEFAULT_CHAT_SETTINGS;
  const messages = activeThread?.messages || [];

  // Empty state ONLY when there is neither an active model nor any saved history threads
  if (!activeService && threads.every((t) => t.messages.length === 0)) {
    return (
      <div className="mx-auto flex h-full max-w-[680px] flex-col items-center justify-center text-center">
        <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-lg solid">
          <HugeiconsIcon icon={ZapIcon} className="h-5 w-5" />
        </div>
        <h2 className="text-[15px] font-semibold text-ink">{tx('No active text model yet', '暂无运行中的文字模型')}</h2>
        <p className="mt-1.5 text-[14px] text-ink-3">
          {tx(
            'Deploy any language model to connect external clients via the unified gateway or test it right here.',
            '部署任意文字模型后，即可通过统一网关接入外部客户端，或直接在这里试聊验证',
          )}
        </p>
        {onOpenDeploy && (
          <button
            type="button"
            onClick={onOpenDeploy}
            className="mt-5 rounded-lg solid px-4 py-2 text-[14px] font-medium hover:solid"
          >
            {tx('Deploy a Model', '去部署模型')}
          </button>
        )}
      </div>
    );
  }

  return (
    <div
      className={`flex h-full min-h-0 overflow-hidden bg-surface ${
        mode === 'workspace' ? 'rounded-lg border border-line shadow-none' : ''
      }`}
    >
      {/* Collapsible Multi-Thread Sidebar (workspace mode, or wide drawer) */}
      {sidebarOpen && (
        <aside className="flex w-[228px] shrink-0 flex-col border-r border-line bg-surface-3">
          <div className="flex items-center justify-between border-b border-line px-3 py-2.5">
            <span className="text-[14px] font-semibold text-ink-2">{tx(`History (${threads.length})`, `历史会话 (${threads.length})`)}</span>
            <button
              type="button"
              onClick={handleNewThread}
              className="inline-flex items-center gap-1 rounded-lg solid px-2 py-1 text-[14px] font-medium transition hover:solid"
              title={tx('New Chat', '新建对话')}
            >
              <HugeiconsIcon icon={MessageSquarePlusIcon} className="h-3 w-3" />
              {tx('New', '新对话')}
            </button>
          </div>
          <div className="flex-1 space-y-0.5 overflow-y-auto p-2">
            {threads.map((t) => {
              const active = t.id === activeThreadId;
              return (
                <div
                  key={t.id}
                  onClick={() => {
                    if (!streaming) {
                      setActiveThreadId(t.id);
                      if (t.serviceId && languageServices.some((s) => s.id === t.serviceId)) {
                        setSelectedServiceId(t.serviceId);
                      }
                      setError('');
                    }
                  }}
                  className={`group flex cursor-pointer items-center justify-between gap-1.5 rounded-lg px-2.5 py-2 text-[14px] transition ${
                    active
                      ? 'bg-surface font-medium text-ink shadow-none ring-1 ring-line'
                      : 'text-ink-3 hover:bg-black/[0.03] hover:text-ink'
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate">{t.title === '新对话' ? tx('New Chat', '新对话') : t.title}</div>
                    <div className="mt-0.5 font-mono text-[14px] text-ink-4">{tx(`${t.messages.length} msgs`, `${t.messages.length} 条消息`)}</div>
                  </div>
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleDeleteThread(t.id);
                    }}
                    className="rounded p-1 text-ink-4 opacity-0 transition hover:bg-err-soft hover:text-err group-hover:opacity-100"
                    title={tx('Delete conversation', '删除会话')}
                  >
                    <HugeiconsIcon icon={Delete02Icon} className="h-3 w-3" />
                  </button>
                </div>
              );
            })}
          </div>
        </aside>
      )}

      {/* Main Conversation Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-surface px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setSidebarOpen((v) => !v)}
              className={`rounded-lg p-1.5 transition ${
                sidebarOpen ? 'bg-surface-3 text-ink' : 'text-ink-3 hover:bg-surface-3 hover:text-ink'
              }`}
              title={sidebarOpen ? tx('Hide history sidebar', '收起历史会话栏') : tx('Show history sidebar', '展开历史会话栏')}
            >
              <HugeiconsIcon icon={SidebarLeftIcon} className="h-4 w-4" />
            </button>

            <div className="min-w-0">
              <div className="flex items-center gap-1.5">
                {activeService ? (
                  <>
                    {(() => {
                      const probe = healthServices?.[activeService.id];
                      const offline = probe && probe.ready === false;
                      return (
                        <span
                          className={`h-2 w-2 shrink-0 rounded-full ${offline ? 'bg-err' : 'bg-ok'}`}
                          title={probe?.label || tx('Online', '在线')}
                        />
                      );
                    })()}
                    {languageServices.length > 1 ? (
                      <select
                        value={activeService.id}
                        onChange={(e) => setSelectedServiceId(e.target.value)}
                        disabled={streaming}
                        className="max-w-[260px] truncate rounded-lg border border-transparent bg-transparent py-0.5 pr-1 text-[14px] font-semibold text-ink outline-none hover:border-line focus:border-ink"
                      >
                        {languageServices.map((svc) => {
                          const probe = healthServices?.[svc.id];
                          const tag = probe && probe.ready === false ? tx(' [Offline]', ' [失联]') : '';
                          return (
                            <option key={svc.id} value={svc.id}>
                              {svc.title}{tag}
                            </option>
                          );
                        })}
                      </select>
                    ) : (
                      <h2 className="truncate text-[14px] font-semibold text-ink">{activeService.title}</h2>
                    )}
                    {healthServices?.[activeService.id]?.ready === false && (
                      <span className="shrink-0 rounded bg-err-soft px-1.5 py-0.5 text-[14px] font-medium text-err ring-1 ring-err-line">
                        {healthServices[activeService.id].label}
                      </span>
                    )}
                    {activeService.context && (
                      <span className="shrink-0 rounded bg-surface-3 px-1.5 py-0.5 font-mono text-[14px] text-ink-3">
                        {formatContext(activeService.context)}
                      </span>
                    )}
                  </>
                ) : (
                  <span className="inline-flex items-center gap-1.5 text-[14px] font-medium text-ink-3">
                    <span className="h-2 w-2 rounded-full bg-line-2" />
                    {tx('Read-only history (no online model)', '只读历史模式（当前无在线模型）')}
                  </span>
                )}
              </div>
              <p className="truncate font-mono text-[14px] text-ink-4">
                {activeService ? activeService.client_model_id || activeService.id : tx('Deploy a text model to resume chatting', '部署任意文字模型后即可继续对话')}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            {/* Thinking Mode Quick Toggle */}
            <button
              type="button"
              disabled={!activeService}
              onClick={() => updateSettings({ enableThinking: !settings.enableThinking })}
              className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[14px] font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                settings.enableThinking
                  ? 'border-warn-line bg-warn-soft text-warn'
                  : 'border-line bg-surface text-ink-3 hover:bg-surface-2'
              }`}
              title={activeService ? tx('Toggle reasoning / thinking mode (Qwen, DeepSeek, etc.)', '切换深度思考模式（支持 Qwen / DeepSeek 等推理模型）') : tx('Deploy an online model first', '部署在线文字模型后可用')}
            >
              <HugeiconsIcon icon={BrainIcon} className="h-3.5 w-3.5" />
              {tx(`Thinking ${settings.enableThinking ? 'On' : 'Off'}`, `深度思考 ${settings.enableThinking ? '开' : '关'}`)}
            </button>

            <button
              type="button"
              onClick={() => setSettingsOpen((v) => !v)}
              className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 text-[14px] font-medium transition ${
                settingsOpen
                  ? 'border-ink solid'
                  : 'border-line bg-surface text-ink-3 hover:border-ink hover:text-ink'
              }`}
              title={tx('System prompt and sampling parameters', '系统提示词与采样参数')}
            >
              <HugeiconsIcon icon={SlidersHorizontalIcon} className="h-3.5 w-3.5" />
              <span>{tx('Params', '参数')}</span>
            </button>

            <button
              type="button"
              onClick={handleExportMarkdown}
              disabled={!activeThread || activeThread.messages.length === 0}
              className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2 py-1 text-[14px] font-medium text-ink-3 transition hover:border-ink hover:text-ink disabled:cursor-not-allowed disabled:opacity-35"
              title={tx('Export conversation as Markdown', '导出对话为 Markdown')}
            >
              <HugeiconsIcon icon={Download01Icon} className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">{tx('Export', '导出')}</span>
            </button>

            <button
              type="button"
              onClick={handleNewThread}
              className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2 py-1 text-[14px] font-medium text-ink-3 transition hover:border-ink hover:text-ink"
              title={tx('New Chat', '新建对话')}
            >
              <HugeiconsIcon icon={MessageSquarePlusIcon} className="h-3.5 w-3.5" />
              <span className="hidden sm:inline">{tx('New Chat', '新对话')}</span>
            </button>

            {mode === 'drawer' && onToggleWideDrawer && (
              <button
                type="button"
                onClick={onToggleWideDrawer}
                className="rounded-lg p-1.5 text-ink-3 transition hover:bg-surface-3 hover:text-ink"
                title={wideDrawer ? tx('Standard drawer width', '恢复标准抽屉宽度') : tx('Widen drawer', '加宽对话抽屉')}
              >
                {wideDrawer ? <HugeiconsIcon icon={Minimize01Icon} className="h-4 w-4" /> : <HugeiconsIcon icon={Maximize01Icon} className="h-4 w-4" />}
              </button>
            )}

            {mode === 'drawer' && onExpandToWorkspace && activeService && (
              <button
                type="button"
                onClick={() => onExpandToWorkspace(activeService.id, activeThreadId)}
                className="inline-flex items-center gap-1 rounded-lg solid px-2.5 py-1 text-[14px] font-medium transition hover:solid"
                title={tx('Open full-screen chat workspace', '进入全屏快速试聊继续当前会话')}
              >
                {tx('Full Screen', '全屏试聊')}
              </button>
            )}

            {mode === 'drawer' && onCloseDrawer && (
              <button
                type="button"
                onClick={onCloseDrawer}
                className="rounded-lg p-1.5 text-ink-3 hover:bg-surface-3 hover:text-ink"
                title={tx('Close drawer', '关闭抽屉')}
              >
                <HugeiconsIcon icon={Cancel01Icon} className="h-4 w-4" />
              </button>
            )}
          </div>
        </div>

        {/* Collapsible System Prompt & Sampling Settings Bar */}
        {settingsOpen && (
          <div className="space-y-3 border-b border-line bg-surface-3 px-5 py-3.5 text-[14px]">
            <div className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="font-medium text-ink-2">{tx('System Prompt', '系统提示词（System Prompt）')}</span>
                <div className="flex flex-wrap items-center gap-1">
                  {systemPresets.map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      onClick={() => updateSettings({ systemPrompt: p.prompt })}
                      className={`rounded-lg px-2 py-0.5 text-[14px] transition ${
                        settings.systemPrompt === p.prompt
                          ? 'solid'
                          : 'bg-surface text-ink-2 ring-1 ring-line hover:ring-ink'
                      }`}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>
              <textarea
                rows={2}
                value={settings.systemPrompt}
                onChange={(e) => updateSettings({ systemPrompt: e.target.value })}
                placeholder={tx('Optional: set role, style, or formatting constraints', '可选：设定角色、文风或约束（例如：始终用简体中文回答，先给代码再解释）')}
                className="w-full resize-none rounded-lg border border-line-2 bg-surface px-3 py-2 text-[14px] text-ink outline-none focus:border-ink"
              />
            </div>

            <div className="flex flex-wrap items-center gap-5">
              <label className="flex items-center gap-2">
                <span className="text-ink-3">{tx('Temperature', '温度')}</span>
                <input
                  type="range"
                  min={0}
                  max={1.5}
                  step={0.1}
                  value={settings.temperature}
                  onChange={(e) => updateSettings({ temperature: parseFloat(e.target.value) })}
                  className="w-24 accent-ink"
                />
                <span className="w-7 font-mono text-ink">{settings.temperature.toFixed(1)}</span>
              </label>

              <div className="flex items-center gap-1.5">
                <span className="text-ink-3">{tx('Max Output Tokens', '单次输出上限')}</span>
                {MAX_TOKEN_OPTIONS.map((tk) => (
                  <button
                    key={tk}
                    type="button"
                    onClick={() => updateSettings({ maxTokens: tk })}
                    className={`rounded px-2 py-0.5 font-mono text-[14px] transition ${
                      settings.maxTokens === tk
                        ? 'solid'
                        : 'bg-surface text-ink-2 ring-1 ring-line hover:ring-ink'
                    }`}
                  >
                    {tk >= 1024 ? `${tk / 1024}K` : tk}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Message List */}
        <div
          ref={listRef}
          onScroll={(e) => {
            const el = e.currentTarget;
            pinnedBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
          className="flex-1 overflow-y-auto bg-surface-2 px-5 py-6"
        >
          <div className={`mx-auto space-y-5 ${mode === 'workspace' ? 'max-w-[820px]' : 'max-w-[740px]'}`}>
            {messages.length === 0 && (
              <div className="flex flex-col items-center justify-center py-16 text-center">
                <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-lg solid">
                  <HugeiconsIcon icon={ZapIcon} className="h-4.5 w-4.5" />
                </div>
                <p className="text-[14px] font-semibold text-ink">{activeService?.title || tx('Quick Chat', '快速试聊')}</p>
                <p className="mt-1 text-[14px] text-ink-3">
                  {tx(
                    'Markdown rendering, one-click code copy, collapsible reasoning, and multi-thread history.',
                    '支持 Markdown 排版、代码块一键复制、深度思考折叠与多会话自动保存',
                  )}
                </p>
                <div className="mt-5 flex flex-wrap justify-center gap-2">
                  {[
                    tx(
                      'Write an async Python batch HTTP script with concurrency limits and timeouts',
                      '写一个 Python 异步批量请求脚本，带超时与并发限制',
                    ),
                    tx(
                      'Compare MoE vs dense architectures in VRAM usage and inference throughput',
                      '对比一下 Qwen4 MoE 架构和传统稠密模型的显存与推理特点',
                    ),
                    tx(
                      'Turn rough meeting notes into a clean action-item table',
                      '帮我把一段杂乱的会议纪要整理成行动项表格',
                    ),
                  ].map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      disabled={!activeService}
                      onClick={() => setInput(prompt)}
                      className="rounded-lg border border-line bg-surface px-3 py-2 text-left text-[14px] text-ink-2 shadow-none transition-colors hover:border-ink hover:text-ink disabled:cursor-not-allowed disabled:opacity-45 disabled:hover:border-line disabled:hover:text-ink-2"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((m, idx) => {
              const isLast = idx === messages.length - 1;
              const isAssistantStreaming = streaming && isLast && m.role === 'assistant';
              return (
                <div key={idx} className={`group flex flex-col ${m.role === 'user' ? 'items-end' : 'items-start'}`}>
                  {m.role === 'user' ? (
                    <div className="max-w-[82%] space-y-2 rounded-lg solid px-4 py-2.5 text-[14px] leading-relaxed shadow-none">
                      {m.images && m.images.length > 0 && (
                        <div className="flex flex-wrap gap-1.5">
                          {m.images.map((src, i) => (
                            <img
                              key={i}
                              src={src}
                              alt="attachment"
                              className="max-h-36 rounded-lg border border-surface/20 object-cover"
                            />
                          ))}
                        </div>
                      )}
                      <div className="whitespace-pre-wrap">{m.content}</div>
                    </div>
                  ) : (
                    <div className="w-full max-w-full rounded-lg border border-line bg-surface px-4 py-3.5 shadow-none">
                      <MarkdownContent
                        content={m.content}
                        reasoning={m.reasoning}
                        streaming={isAssistantStreaming}
                      />
                      {!isAssistantStreaming && m.finishReason === 'length' && (
                        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-md border border-warn-line bg-warn-soft px-3 py-2 text-[13px] text-warn">
                          <span>
                            {!m.content && m.reasoning
                              ? tx(
                                  `Reasoning used all ${settings.maxTokens} output tokens before writing the final answer.`,
                                  `思考过程已用满单次输出上限（${settings.maxTokens} tokens），尚未输出正文。`,
                                )
                              : tx(
                                  `Output hit the ${settings.maxTokens}-token limit and was truncated.`,
                                  `已达到单次输出上限（${settings.maxTokens} tokens），回答被截断。`,
                                )}
                          </span>
                          {isLast && !streaming && activeService && (
                            <div className="flex items-center gap-1.5">
                              {settings.maxTokens < 32768 && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    const nextLimit =
                                      MAX_TOKEN_OPTIONS.find((tk) => tk > settings.maxTokens) || 32768;
                                    void handleRegenerate({ maxTokens: nextLimit });
                                  }}
                                  className="rounded border border-warn-line bg-surface px-2 py-0.5 text-[12.5px] font-medium text-ink transition hover:border-ink"
                                >
                                  {(() => {
                                    const nextLimit =
                                      MAX_TOKEN_OPTIONS.find((tk) => tk > settings.maxTokens) || 32768;
                                    return tx(
                                      `Retry with ${nextLimit / 1024}K`,
                                      `升到 ${nextLimit / 1024}K 重试`,
                                    );
                                  })()}
                                </button>
                              )}
                              {m.content && (
                                <button
                                  type="button"
                                  onClick={() => void handleContinueTruncated()}
                                  className="rounded border border-warn-line bg-surface px-2 py-0.5 text-[12.5px] font-medium text-ink transition hover:border-ink"
                                >
                                  {tx('Continue', '继续生成')}
                                </button>
                              )}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {/* Per-message telemetry & quick actions */}
                  <div className="mt-1.5 flex items-center gap-2 px-1 text-[14px] text-ink-4">
                    {m.metrics && (
                      <span className="font-mono">
                        TTFT {m.metrics.ttft_ms}ms · {m.metrics.tps} tok/s · {m.metrics.elapsed_s}s
                      </span>
                    )}
                    {!isAssistantStreaming && m.content && (
                      <button
                        type="button"
                        onClick={() => void handleCopyMsg(idx, m.content)}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 opacity-70 transition hover:bg-black/[0.05] hover:text-ink hover:opacity-100"
                        title={tx('Copy message', '复制消息')}
                      >
                        {copiedIdx === idx ? (
                          <HugeiconsIcon icon={Tick02Icon} className="h-3 w-3 text-ok" />
                        ) : (
                          <HugeiconsIcon icon={Copy01Icon} className="h-3 w-3" />
                        )}
                        {tx('Copy', '复制')}
                      </button>
                    )}
                    {m.role === 'assistant' && isLast && !streaming && (
                      <button
                        type="button"
                        disabled={!activeService}
                        onClick={() => void handleRegenerate()}
                        className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 opacity-70 transition hover:bg-black/[0.05] hover:text-ink hover:opacity-100 disabled:cursor-not-allowed disabled:opacity-35 disabled:hover:bg-transparent disabled:hover:text-ink-4"
                        title={activeService ? tx('Regenerate response', '重新生成') : tx('Deploy an online model to regenerate', '当前无在线模型，部署后可重新生成')}
                      >
                        <HugeiconsIcon icon={RotateCcwIcon} className="h-3 w-3" />
                        {tx('Retry', '重试')}
                      </button>
                    )}
                  </div>
                </div>
              );
            })}

            {error && (
              <div className="rounded-lg border border-err-line bg-err-soft px-3.5 py-2.5 text-[14px] text-err">
                {error}
              </div>
            )}
          </div>
        </div>

        {/* Multiline Composer */}
        <div className="border-t border-line bg-surface px-4 py-3">
          <div className={`mx-auto ${mode === 'workspace' ? 'max-w-[820px]' : 'max-w-[740px]'}`}>
            {pendingImages.length > 0 && (
              <div className="mb-2 flex flex-wrap gap-2">
                {pendingImages.map((src, idx) => (
                  <div key={idx} className="relative">
                    <img
                      src={src}
                      alt="preview"
                      className="h-14 w-14 rounded-lg border border-line-2 object-cover"
                    />
                    <button
                      type="button"
                      onClick={() => setPendingImages((prev) => prev.filter((_, i) => i !== idx))}
                      className="absolute -right-1.5 -top-1.5 flex h-4 w-4 items-center justify-center rounded-full solid"
                      title={tx('Remove image', '移除图片')}
                    >
                      <HugeiconsIcon icon={Cancel01Icon} className="h-2.5 w-2.5" />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <div className="flex items-end gap-2 rounded-lg border border-line-2 bg-surface-2 px-3.5 py-2.5 transition focus-within:border-ink focus-within:bg-surface">
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                multiple
                className="hidden"
                onChange={(e) => {
                  if (e.target.files) attachImageFiles(e.target.files);
                  e.target.value = '';
                }}
              />
              <button
                type="button"
                disabled={!activeService || streaming || pendingImages.length >= 4}
                onClick={() => fileInputRef.current?.click()}
                className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-ink-3 transition-colors hover:bg-line/70 hover:text-ink disabled:cursor-not-allowed disabled:opacity-35"
                title={activeService ? tx('Attach images (for vision / mmproj models, or paste via Ctrl+V)', '附加图片（支持视觉 / mmproj 模型，也可直接 Ctrl+V 粘贴）') : tx('No active text model', '无运行中的文字模型')}
              >
                <HugeiconsIcon icon={ImagePlusIcon} className="h-4 w-4" />
              </button>
              <textarea
                ref={textareaRef}
                rows={1}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onPaste={(e) => {
                  const files = e.clipboardData?.files;
                  if (files && files.length > 0) {
                    const hasImg = Array.from(files).some((f) => f.type.startsWith('image/'));
                    if (hasImg) {
                      e.preventDefault();
                      attachImageFiles(files);
                    }
                  }
                }}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                    e.preventDefault();
                    if (activeService && !streaming) void handleSend();
                  }
                }}
                placeholder={
                  activeService
                    ? tx('Type a message or paste an image… (Enter to send, Shift+Enter for newline)', '输入消息或粘贴图片…（Enter 发送，Shift + Enter 换行）')
                    : tx('No active text model (browse and export history only)', '当前无运行中的文字模型（仅可浏览与导出历史记录）')
                }
                disabled={!activeService}
                className="max-h-[200px] flex-1 resize-none bg-transparent text-[14px] leading-relaxed text-ink outline-none placeholder:text-ink-4"
              />
              {streaming ? (
                <button
                  type="button"
                  onClick={handleStop}
                  className="flex h-8 shrink-0 items-center gap-1 rounded-lg bg-err px-3 text-[14px] font-medium text-white transition hover:bg-err"
                  title={tx('Stop generation', '停止生成')}
                >
                  <HugeiconsIcon icon={SquareIcon} className="h-3 w-3 fill-current" />
                  {tx('Stop', '停止')}
                </button>
              ) : !activeService && onOpenDeploy ? (
                <button
                  type="button"
                  onClick={onOpenDeploy}
                  className="flex h-8 shrink-0 items-center gap-1 rounded-lg solid px-3 text-[14px] font-medium transition hover:solid"
                >
                  {tx('Deploy', '去部署')}
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => void handleSend()}
                  disabled={!activeService || (!input.trim() && pendingImages.length === 0)}
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg solid transition hover:solid disabled:opacity-35"
                  title={tx('Send (Enter)', '发送（Enter）')}
                >
                  <HugeiconsIcon icon={SentIcon} className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
