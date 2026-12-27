import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HugeiconsIcon } from '@hugeicons/react';
import { AlertCircleIcon, CancelCircleIcon, CheckmarkCircle02Icon, Clock01Icon, ComputerTerminal01Icon, Copy01Icon, InboxIcon, RefreshIcon, Tick02Icon } from '@hugeicons/core-free-icons';
import type { JobRecord } from '../types';
import { apiRequest, copyToClipboard, formatRelativeTime } from '../lib/api';
import { useI18n } from '../lib/i18n';

interface ActivityViewProps {
  focusJobId?: string;
}

const ACTION_LABELS_ZH: Record<string, string> = {
  release_deploy: '部署模型服务',
  release_stop: '停止模型服务',
  login_language: '更新 Radeon 登录',
  login_image: '更新魔搭登录',
  shutdown_all: '全部安全停机',
  stop_service: '停止模型服务',
  deploy_language: '部署语言模型（历史）',
  connect_language: '切换语言主路由（历史）',
  recover_all: '恢复核心服务（历史）',
  recover_language: '恢复语言模型（历史）',
  recover_image: '恢复生图服务（历史）',
  install_image: '生图试画（历史）',
  verify: '连通性校验（历史）',
  configure_tavern: '客户端同步（历史）',
  stop_module: '停止客户端（历史）',
};

const ACTION_LABELS_EN: Record<string, string> = {
  release_deploy: 'Deploy Model Service',
  release_stop: 'Stop Model Service',
  login_language: 'Refresh Radeon Auth',
  login_image: 'Refresh ModelScope Auth',
  shutdown_all: 'Safe Shutdown All',
  stop_service: 'Stop Model Service',
  deploy_language: 'Deploy Language Model (Legacy)',
  connect_language: 'Switch Primary Route (Legacy)',
  recover_all: 'Recover Core Services (Legacy)',
  recover_language: 'Recover Language Model (Legacy)',
  recover_image: 'Recover Image Service (Legacy)',
  install_image: 'Image Test Run (Legacy)',
  verify: 'Connectivity Check (Legacy)',
  configure_tavern: 'Client Sync (Legacy)',
  stop_module: 'Stop Client (Legacy)',
};

const STATE_STYLES: Record<string, { en: string; zh: string; dot: string; badge: string }> = {
  success: { en: 'Success', zh: '成功', dot: 'bg-ok', badge: 'bg-ok-soft text-ok' },
  running: { en: 'Running', zh: '运行中', dot: 'bg-warn', badge: 'bg-warn-soft text-warn' },
  cancelling: { en: 'Cancelling', zh: '取消中', dot: 'bg-warn', badge: 'bg-warn-soft text-warn' },
  attention: { en: 'Attention', zh: '需处理', dot: 'bg-err', badge: 'bg-err-soft text-err' },
  failed: { en: 'Failed', zh: '失败', dot: 'bg-err', badge: 'bg-err-soft text-err' },
  cancelled: { en: 'Cancelled', zh: '已取消', dot: 'bg-ink-4', badge: 'bg-surface-3 text-ink-3' },
  interrupted: { en: 'Interrupted', zh: '已中断', dot: 'bg-ink-4', badge: 'bg-surface-3 text-ink-3' },
};

export function ActivityView({ focusJobId }: ActivityViewProps) {
  const { isZh, tx } = useI18n();
  const actionLabels = isZh ? ACTION_LABELS_ZH : ACTION_LABELS_EN;
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [selectedId, setSelectedId] = useState(focusJobId || '');
  const [filter, setFilter] = useState<'all' | 'success' | 'failed'>('all');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [copiedLogs, setCopiedLogs] = useState(false);
  const logWrapRef = useRef<HTMLDivElement>(null);

  const load = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    setError('');
    try {
      const res = await apiRequest<{ jobs: JobRecord[] }>('/api/history');
      let list = Array.isArray(res?.jobs) ? res.jobs : [];
      if (focusJobId && !list.some((j) => j.id === focusJobId)) {
        try {
          const exact = await apiRequest<{ jobs: JobRecord[] }>(
            `/api/history?job=${encodeURIComponent(focusJobId)}`,
          );
          if (Array.isArray(exact?.jobs) && exact.jobs.length) {
            list = [...exact.jobs, ...list];
          }
        } catch {
          // ignore missing exact job
        }
      }
      setJobs(list);
      setSelectedId((prev) => {
        if (focusJobId && list.some((j) => j.id === focusJobId)) return focusJobId;
        if (prev && list.some((j) => j.id === prev)) return prev;
        return list[0]?.id || '';
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : tx('Failed to load activity logs', '读取运行记录失败'));
    } finally {
      if (!silent) setLoading(false);
    }
  }, [focusJobId]);

  useEffect(() => {
    void load(false);
  }, [load]);

  const hasRunning = useMemo(
    () => jobs.some((j) => j.state === 'running' || j.state === 'cancelling'),
    [jobs],
  );

  useEffect(() => {
    let timer: number | null = null;
    const es = new EventSource('/api/events');
    es.addEventListener('update', () => {
      if (timer) return;
      timer = window.setTimeout(() => {
        timer = null;
        void load(true);
      }, 450);
    });
    const poll = hasRunning ? window.setInterval(() => void load(true), 2500) : null;
    return () => {
      es.close();
      if (timer) window.clearTimeout(timer);
      if (poll) window.clearInterval(poll);
    };
  }, [load, hasRunning]);

  const filtered = useMemo(() => {
    return jobs.filter((j) => {
      if (filter === 'success') return j.state === 'success';
      if (filter === 'failed') return ['attention', 'failed', 'interrupted', 'cancelled'].includes(j.state);
      return true;
    });
  }, [jobs, filter]);

  const current = filtered.find((j) => j.id === selectedId) || filtered[0] || null;
  const currentStages = Array.isArray(current?.stages) ? current.stages : [];
  const currentLogs = Array.isArray(current?.logs) ? current.logs : [];

  const collapsedLogs = useMemo(() => {
    const out: Array<{ text: string; count: number }> = [];
    const stripTs = (line: string) => line.replace(/^\[?\d{2}:\d{2}:\d{2}(?:\.\d+)?\]?\s*/, '').trim();
    for (const raw of currentLogs) {
      const text = String(raw ?? '');
      const key = stripTs(text);
      const prev = out[out.length - 1];
      if (prev && key && stripTs(prev.text) === key) {
        prev.text = text;
        prev.count += 1;
      } else {
        out.push({ text, count: 1 });
      }
    }
    return out;
  }, [currentLogs]);

  const handleCopyLogs = async () => {
    if (!currentLogs.length) return;
    if (await copyToClipboard(currentLogs.map((l) => String(l ?? '')).join('\n'))) {
      setCopiedLogs(true);
      window.setTimeout(() => setCopiedLogs(false), 1500);
    }
  };

  useEffect(() => {
    if (current?.state === 'running' && logWrapRef.current) {
      logWrapRef.current.scrollTop = logWrapRef.current.scrollHeight;
    }
  }, [currentLogs.length, current?.state]);

  const durationText = (job: JobRecord) => {
    if (!job.started_at || !job.finished_at) return '';
    const sec = Math.max(0, Math.round((Date.parse(job.finished_at) - Date.parse(job.started_at)) / 1000));
    if (!Number.isFinite(sec)) return '';
    return sec >= 60 ? `${Math.floor(sec / 60)}m ${sec % 60}s` : `${sec}s`;
  };

  return (
    <div className="mx-auto flex h-full min-h-[520px] max-w-[1100px] flex-col space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2 text-[14px] text-ink-3">
          <span>
            {filter === 'all'
              ? tx(`${jobs.length} records`, `共 ${jobs.length} 条记录`)
              : tx(`${filtered.length} of ${jobs.length} records`, `筛选 ${filtered.length} / 共 ${jobs.length} 条`)}
          </span>
          {hasRunning && (
            <span className="inline-flex items-center gap-1.5 rounded-full bg-warn-soft px-2 py-0.5 text-[14px] font-medium text-warn">
              <span className="h-1.5 w-1.5 rounded-full bg-warn animate-pulse" />
              {tx('Live updating', '实时刷新中')}
            </span>
          )}
        </div>

        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg border border-line bg-surface p-0.5 text-[14px]">
            {[
              ['all', tx('All', '全部')],
              ['success', tx('Success', '成功')],
              ['failed', tx('Issues', '异常/中断')],
            ].map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFilter(id as typeof filter)}
                className={`rounded-lg px-2.5 py-1 font-medium transition ${
                  filter === id ? 'solid' : 'text-ink-3 hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => void load()}
            className="inline-flex items-center gap-1.5 rounded-lg border border-line bg-surface px-3 py-1.5 text-[14px] font-medium text-ink-2 transition hover:bg-surface-2"
          >
            <HugeiconsIcon icon={RefreshIcon} className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            {tx('Refresh', '刷新')}
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-err-line bg-err-soft px-4 py-2.5 text-[14px] text-err">
          <HugeiconsIcon icon={AlertCircleIcon} className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 md:grid-cols-[320px_1fr]">
        {/* Left Job List */}
        <div className="overflow-y-auto rounded-lg border border-line bg-surface divide-y divide-surface-3">
          {filtered.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center gap-2 p-8 text-center text-ink-4">
              <HugeiconsIcon icon={InboxIcon} className="h-5 w-5" />
              <span className="text-[14px]">{tx('No matching records', '暂无符合条件的记录')}</span>
            </div>
          ) : (
            filtered.map((job) => {
              const st = STATE_STYLES[job.state] || {
                en: job.state || 'Unknown',
                zh: job.state || '未知',
                dot: 'bg-ink-4',
                badge: 'bg-surface-3 text-ink-3',
              };
              const stLabel = isZh ? st.zh : st.en;
              const active = current?.id === job.id;
              const resources = Array.isArray(job.resources) ? job.resources : [];
              const sub = job.deployment?.platform || (resources.length ? resources.join(', ') : job.action || tx('System task', '系统任务'));
              return (
                <button
                  key={job.id}
                  type="button"
                  onClick={() => setSelectedId(job.id)}
                  className={`flex w-full flex-col gap-1 px-3.5 py-3 text-left transition ${
                    active ? 'bg-surface-3' : 'hover:bg-surface-2'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-2 truncate text-[14px] font-medium text-ink">
                      <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${st.dot}`} />
                      <span className="truncate">
                        {job.deployment?.model || actionLabels[job.action] || job.action || tx('Untitled Task', '未命名任务')}
                      </span>
                    </span>
                    <span className="shrink-0 text-[14px] text-ink-4">
                      {formatRelativeTime(job.started_at)}
                    </span>
                  </div>
                  <div className="flex items-center justify-between pl-3.5 text-[14px] text-ink-3">
                    <span className="truncate">{sub}</span>
                    <span className="shrink-0">{stLabel}</span>
                  </div>
                </button>
              );
            })
          )}
        </div>

        {/* Right Detail Panel */}
        <div className="flex min-h-0 flex-col overflow-hidden rounded-lg border border-line bg-surface">
          {!current ? (
            <div className="flex flex-1 flex-col items-center justify-center gap-2 text-ink-4">
              <HugeiconsIcon icon={ComputerTerminal01Icon} className="h-5 w-5" />
              <span className="text-[14px]">{tx('Select a record to inspect stages and logs', '选择左侧记录查看详细阶段与日志')}</span>
            </div>
          ) : (
            <>
              <div className="border-b border-line px-5 py-4 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <h2 className="truncate text-[14px] font-semibold text-ink">
                      {current.deployment?.model || actionLabels[current.action] || current.action}
                    </h2>
                    <span
                      className={`shrink-0 rounded-full px-2 py-0.5 text-[14px] font-medium ${
                        (STATE_STYLES[current.state] || STATE_STYLES.cancelled).badge
                      }`}
                    >
                      {STATE_STYLES[current.state]
                        ? isZh
                          ? STATE_STYLES[current.state].zh
                          : STATE_STYLES[current.state].en
                        : current.state}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 font-mono text-[14px] text-ink-4">
                    {durationText(current) && (
                      <span className="inline-flex items-center gap-1">
                        <HugeiconsIcon icon={Clock01Icon} className="h-3 w-3" />
                        {durationText(current)}
                      </span>
                    )}
                    <code>{(current.id || '').slice(0, 12)}</code>
                    {currentLogs.length > 0 && (
                      <button
                        type="button"
                        onClick={() => void handleCopyLogs()}
                        className="inline-flex items-center gap-1 rounded-lg border border-line bg-surface px-2 py-0.5 font-sans text-[14px] font-medium text-ink-2 transition hover:border-ink hover:text-ink"
                        title={tx('Copy full task logs', '复制当前任务的完整日志')}
                      >
                        {copiedLogs ? (
                          <HugeiconsIcon icon={Tick02Icon} className="h-3 w-3 text-ok" />
                        ) : (
                          <HugeiconsIcon icon={Copy01Icon} className="h-3 w-3" />
                        )}
                        {copiedLogs ? tx('Copied', '已复制') : tx('Copy Logs', '复制日志')}
                      </button>
                    )}
                  </div>
                </div>

                {currentStages.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {currentStages.map((s, sIdx) => {
                      const isIssue = s.state === 'failed' || s.state === 'attention';
                      return (
                        <div
                          key={s.id || sIdx}
                          className={`inline-flex max-w-full items-start gap-1.5 rounded-lg border px-2.5 py-1 text-[14px] ${
                            isIssue
                              ? 'border-err-line bg-err-soft/70 text-err'
                              : 'border-line bg-surface-2 text-ink-2'
                          }`}
                        >
                          <span className="mt-0.5 shrink-0">
                            {s.state === 'success' ? (
                              <HugeiconsIcon icon={CheckmarkCircle02Icon} className="h-3.5 w-3.5 text-ok" />
                            ) : isIssue ? (
                              <HugeiconsIcon icon={CancelCircleIcon} className="h-3.5 w-3.5 text-err" />
                            ) : (
                              <span
                                className={`block h-2 w-2 rounded-full ${
                                  STATE_STYLES[s.state]?.dot || 'bg-ink-4'
                                }`}
                              />
                            )}
                          </span>
                          <span className="min-w-0 whitespace-normal break-words">
                            <span className="font-medium">{s.title || s.id}</span>
                            {s.message && (
                              <span className={isIssue ? 'text-err' : 'text-ink-3'}>
                                {' '}· {s.message}
                              </span>
                            )}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div
                ref={logWrapRef}
                className="min-h-0 flex-1 overflow-auto bg-surface-2 p-4 font-mono text-[14px] leading-relaxed"
              >
                {collapsedLogs.length === 0 ? (
                  <p className="text-ink-4">{tx('No additional log output for this task.', '该任务暂无额外日志输出。')}</p>
                ) : (
                  <div className="space-y-0.5">
                    {collapsedLogs.map((entry, idx) => {
                      const text = entry.text;
                      const isErr = /失败|错误|超时|异常|Error|attention|未完成/i.test(text);
                      const isOk = /成功|通过|就绪|完成|已连接|已验证/.test(text);
                      return (
                        <div
                          key={idx}
                          className={`flex items-start justify-between gap-2 rounded px-2 py-0.5 whitespace-pre-wrap break-all ${
                            isErr
                              ? 'bg-err-soft/70 text-err'
                              : isOk
                                ? 'text-ok'
                                : 'text-ink-2'
                          }`}
                        >
                          <span className="min-w-0 flex-1">{text}</span>
                          {entry.count > 1 && (
                            <span
                              className="shrink-0 rounded-full bg-line px-1.5 py-0.2 text-[14px] font-medium text-ink-2"
                              title={tx(`Repeated ${entry.count} times consecutively (auto-collapsed)`, `连续重复 ${entry.count} 次（已自动折叠）`)}
                            >
                              ×{entry.count}
                            </span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
