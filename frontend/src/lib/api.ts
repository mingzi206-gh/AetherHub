import { txGlobal } from './i18n';

export class ApiError extends Error {
  status: number;
  data: unknown;

  constructor(message: string, status: number, data: unknown) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.data = data;
  }
}

let csrfToken = '';

export function setCsrfToken(token: string) {
  csrfToken = token;
}

export function getCsrfToken(): string {
  return csrfToken;
}

async function refreshCsrfToken(): Promise<string> {
  try {
    const res = await fetch('/api/state', { method: 'GET' });
    if (res.ok) {
      const parsed = (await res.json()) as { csrf?: string };
      if (parsed?.csrf) {
        csrfToken = parsed.csrf;
        return parsed.csrf;
      }
    }
  } catch {
    // ignore
  }
  return '';
}

export async function apiRequest<T = unknown>(
  path: string,
  options?: { method?: string; body?: unknown },
  _retried = false,
): Promise<T> {
  const method = options?.method ?? (options?.body !== undefined ? 'POST' : 'GET');
  const headers: Record<string, string> = {};
  if (method !== 'GET' && method !== 'HEAD') {
    if (!csrfToken) {
      await refreshCsrfToken();
    }
    if (!csrfToken) {
      throw new Error(txGlobal('Session is not ready yet. Please try again.', '会话尚未就绪，请稍候重试。'));
    }
    headers['X-Workbench-Token'] = csrfToken;
    if (options?.body !== undefined) {
      headers['Content-Type'] = 'application/json';
    }
  }
  const resp = await fetch(path, {
    method,
    headers,
    body: options?.body !== undefined ? JSON.stringify(options.body) : undefined,
  });
  if (resp.status === 403 && method !== 'GET' && method !== 'HEAD' && !_retried) {
    const fresh = await refreshCsrfToken();
    if (fresh) {
      return apiRequest<T>(path, options, true);
    }
  }
  const text = await resp.text();
  let data: unknown = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      if (!resp.ok) {
        if (resp.status === 403) {
          throw new Error(txGlobal('Local security session refreshed. Please retry.', '本机安全会话已刷新，请重试操作。'));
        }
        throw new Error(txGlobal(`Local server error (HTTP ${resp.status}).`, `本机服务返回错误（HTTP ${resp.status}）。`));
      }
      throw new Error(txGlobal(`Invalid response format (HTTP ${resp.status}).`, `接口返回了无效格式（HTTP ${resp.status}）。`));
    }
  }
  if (!resp.ok) {
    const errMsg =
      data && typeof data === 'object' && 'error' in data && typeof (data as { error: unknown }).error === 'string'
        ? (data as { error: string }).error
        : txGlobal(`Request failed (HTTP ${resp.status}).`, `请求失败（HTTP ${resp.status}）。`);
    throw new ApiError(errMsg, resp.status, data);
  }
  return data as T;
}

export async function copyToClipboard(text: string): Promise<boolean> {
  if (!text) return false;
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement('textarea');
    area.value = text;
    area.style.position = 'fixed';
    area.style.opacity = '0';
    document.body.appendChild(area);
    area.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(area);
    return ok;
  }
}

export function openExternalUrl(url: string) {
  if (!url) return;
  if (window.pywebview?.api?.open_external) {
    void window.pywebview.api.open_external(url);
    return;
  }
  window.open(url, '_blank', 'noopener,noreferrer');
}

export function formatBytes(bytes: number | null | undefined): string {
  if (bytes == null || !Number.isFinite(bytes) || bytes < 0) return '—';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${bytes} B`;
}

export function formatRelativeTime(iso?: string | null): string {
  if (!iso) return '—';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return '—';
  const diff = Math.max(0, Math.floor((Date.now() - ts) / 1000));
  if (diff < 60) return txGlobal('just now', '刚刚');
  if (diff < 3600) return txGlobal(`${Math.floor(diff / 60)}m ago`, `${Math.floor(diff / 60)} 分钟前`);
  if (diff < 86400) return txGlobal(`${Math.floor(diff / 3600)}h ago`, `${Math.floor(diff / 3600)} 小时前`);
  const d = new Date(ts);
  return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

export function formatContext(ctx?: number | null): string {
  if (!ctx) return '';
  if (ctx >= 1048576) return `${Number((ctx / 1048576).toFixed(1))}M`;
  return ctx >= 1024 ? `${Math.round(ctx / 1024)}K` : String(ctx);
}

export function formatDurationRemaining(sec?: number | null): string {
  if (sec == null || !Number.isFinite(sec) || sec < 0) return '';
  const totalMin = Math.floor(sec / 60);
  if (totalMin < 1) return txGlobal('Expiring soon', '即将到期');
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  if (h > 0) return txGlobal(`${h}h ${m}m left`, `剩 ${h}h ${m}m`);
  return txGlobal(`${m}m left`, `剩 ${m}m`);
}
