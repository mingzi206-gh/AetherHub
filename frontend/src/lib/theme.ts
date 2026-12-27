const STORAGE_KEY = 'aetherhub-theme';

export type ThemeMode = 'auto' | 'light' | 'dark';
export type ResolvedTheme = 'light' | 'dark';

const DARK_QUERY = '(prefers-color-scheme: dark)';

export function getThemeMode(): ThemeMode {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (raw === 'light' || raw === 'dark' || raw === 'auto') return raw;
  } catch {
    // private mode / storage disabled: fall through to auto
  }
  return 'auto';
}

export function systemPrefersDark(): boolean {
  return typeof window.matchMedia === 'function' && window.matchMedia(DARK_QUERY).matches;
}

export function resolveTheme(mode: ThemeMode): ResolvedTheme {
  if (mode === 'auto') return systemPrefersDark() ? 'dark' : 'light';
  return mode;
}

type DesktopThemeBridge = {
  api?: {
    set_native_theme?: (theme: ResolvedTheme) => Promise<boolean> | boolean;
  };
};

let _lastResolved: ResolvedTheme = 'light';
let _readyHookBound = false;

function syncNativeChrome(resolved: ResolvedTheme): void {
  _lastResolved = resolved;
  const w = window as unknown as { pywebview?: DesktopThemeBridge };
  try {
    void w.pywebview?.api?.set_native_theme?.(resolved);
  } catch {
    // ignore outside desktop pywebview shell
  }
  if (!_readyHookBound) {
    _readyHookBound = true;
    window.addEventListener('pywebviewready', () => {
      const bw = window as unknown as { pywebview?: DesktopThemeBridge };
      try {
        void bw.pywebview?.api?.set_native_theme?.(_lastResolved);
      } catch {
        // ignore
      }
    });
  }
}

/** Writes the theme to <html> so the token overrides in index.css apply. */
export function applyTheme(mode: ThemeMode): ResolvedTheme {
  const resolved = resolveTheme(mode);
  document.documentElement.dataset.theme = resolved;
  syncNativeChrome(resolved);
  return resolved;
}

export function setThemeMode(mode: ThemeMode): ResolvedTheme {
  try {
    window.localStorage.setItem(STORAGE_KEY, mode);
  } catch {
    // storage unavailable: the theme still applies for this session
  }
  return applyTheme(mode);
}

/** Calls back when the OS scheme changes, so "auto" can follow it live. */
export function onSystemThemeChange(handler: () => void): () => void {
  if (typeof window.matchMedia !== 'function') return () => {};
  const query = window.matchMedia(DARK_QUERY);
  query.addEventListener('change', handler);
  return () => query.removeEventListener('change', handler);
}
