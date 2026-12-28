"""Standalone AetherHub desktop shell (Windows WebView2 via pywebview + custom brand icon + system tray)."""
import argparse
import asyncio
import ctypes
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
import webbrowser

from aiohttp import web
import requests

import aetherhub_paths
import app as backend_app
from bootstrap import configuration, pick_runtime_port

ROOT = Path(__file__).resolve().parent
APP_USER_MODEL_ID = 'AetherHub.Desktop.v2'


def _make_brand_image(size=256):
    """Draw a high-resolution supersampled geometric AetherHub brand emblem."""
    from PIL import Image, ImageDraw

    hi = max(size * 2, 512)
    img = Image.new('RGBA', (hi, hi), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    pad = int(hi * 0.05)
    radius = int(hi * 0.23)
    # Crisp obsidian squircle base with subtle light inner border (alpha-composited so interior stays 100% opaque)
    draw.rounded_rectangle([pad, pad, hi - pad, hi - pad], radius=radius, fill=(17, 17, 19, 255))
    overlay = Image.new('RGBA', (hi, hi), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.rounded_rectangle(
        [pad + 4, pad + 4, hi - pad - 4, hi - pad - 4],
        radius=max(1, radius - 4),
        outline=(255, 255, 255, 36),
        width=max(2, hi // 128),
    )
    cx, cy = hi / 2, hi / 2
    r = hi * 0.275
    pts = [
        (cx, cy - r),
        (cx + r * 0.866, cy - r * 0.5),
        (cx + r * 0.866, cy + r * 0.5),
        (cx, cy + r),
        (cx - r * 0.866, cy + r * 0.5),
        (cx - r * 0.866, cy - r * 0.5),
    ]
    stroke = max(4, hi // 22)
    # Subtle spokes to center node (composited over #111113 and inset cleanly inside the white hexagon vertices)
    inner_r = r * 0.42
    outer_r = r * 0.88
    for idx in (0, 2, 4):
        px, py = pts[idx]
        vx, vy = px - cx, py - cy
        dist = (vx * vx + vy * vy) ** 0.5
        odraw.line(
            [
                (cx + vx * (inner_r / dist), cy + vy * (inner_r / dist)),
                (cx + vx * (outer_r / dist), cy + vy * (outer_r / dist)),
            ],
            fill=(255, 255, 255, 115),
            width=max(2, stroke // 2),
        )
    img = Image.alpha_composite(img, overlay)
    draw = ImageDraw.Draw(img)
    draw.polygon(pts, outline=(255, 255, 255, 255), width=stroke)
    dot_r = hi * 0.085
    draw.ellipse([cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r], fill=(16, 185, 129, 255))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def _make_tray_icon(size=64):
    return _make_brand_image(size)


def ensure_app_icon(root=ROOT):
    """Generate and persist multi-resolution Windows .ico for taskbar and titlebar."""
    ico_path = Path(root) / 'private/aetherhub.ico'
    ico_path.parent.mkdir(parents=True, exist_ok=True)
    img = _make_brand_image(256)
    img.save(ico_path, format='ICO', sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)])
    return ico_path


def _clamp_child_window_size(width: int, height: int, *, screen_logical: tuple[int, int] | None = None) -> tuple[int, int]:
    """Clamp a platform child window to fit comfortably inside the primary display work area."""
    w = max(800, int(width))
    h = max(600, int(height))
    if screen_logical is None and os.name == 'nt':
        try:
            u32 = ctypes.windll.user32
            sw = int(u32.GetSystemMetrics(0))
            sh = int(u32.GetSystemMetrics(1))
            try:
                dpi = int(u32.GetDpiForSystem())
            except Exception:
                dpi = 96
            scale = max(1.0, dpi / 96.0)
            if sw > 0 and sh > 0:
                screen_logical = (int(sw / scale), int(sh / scale))
        except Exception:
            screen_logical = None
    if screen_logical:
        max_w = max(960, int(screen_logical[0]) - 48)
        max_h = max(640, int(screen_logical[1]) - 64)
        w = min(w, max_w)
        h = min(h, max_h)
    return w, h


def _same_platform_url(current_url: str, target_url: str) -> bool:
    cur_host = (urlsplit(str(current_url or '')).hostname or '').lower().removeprefix('www.')
    tgt_host = (urlsplit(str(target_url or '')).hostname or '').lower().removeprefix('www.')
    if not cur_host or not tgt_host:
        return False
    return cur_host == tgt_host or cur_host.endswith('.' + tgt_host) or tgt_host.endswith('.' + cur_host)


def _should_allow_native_popup(uri: str) -> bool:
    low = str(uri or '').strip().lower()
    if not low or low.startswith('about:'):
        return True
    return any(
        token in low
        for token in (
            'oauth',
            'alipay',
            'taobao',
            'aliyun',
            'qq.com',
            'weixin.qq.com',
            'wechat',
            'github.com/login',
            'accounts.google.com',
            'passport',
        )
    )


_CHILD_BOOT_HTML = (
    '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"></head>'
    '<body style="margin:0;height:100vh;display:flex;align-items:center;justify-content:center;'
    'font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif;background:#fafafa;color:#52525b;font-size:14px;">'
    '正在同步登录状态并打开平台页面…</body></html>'
)


def _configure_edge_child_window(child, target_url: str, seed_cookies: list[dict] | None, logger=None) -> bool:
    """Configure a pywebview EdgeChrome child window on the WinForms UI thread and navigate.

    1) Detaches pywebview's per-resource Pythonnet GIL callbacks so heavy sites load at native Edge speed.
    2) Enables standard browser accelerators (F5/Ctrl+R/Ctrl+0/Alt+Left) and context menus.
    3) Keeps same-platform new-window requests inside the child window (native popup for OAuth).
    4) Pre-seeds AetherHub's saved session cookies & locale cookies via CoreWebView2.CookieManager.
    5) Navigates directly to target_url.
    """
    native = getattr(child, 'native', None)
    wv = getattr(native, 'webview', None)
    browser = getattr(native, 'browser', None)
    if wv is None or os.name != 'nt':
        try:
            child.load_url(target_url)
            return True
        except Exception:
            return False

    done = threading.Event()
    result = {'ok': False}

    def _apply_on_ui():
        try:
            core_wv = wv.CoreWebView2
            if core_wv is None:
                return
            # 1) Remove per-request Pythonnet GIL filter on child browser windows for native load speed.
            try:
                import Microsoft.Web.WebView2.Core as wv2core
                core_wv.RemoveWebResourceRequestedFilter('*', wv2core.CoreWebView2WebResourceContext.All)
            except Exception:
                pass
            if browser is not None:
                for ev_name, handler_name in (
                    ('WebResourceRequested', 'on_web_resource_request'),
                    ('WebResourceResponseReceived', 'on_web_resource_response'),
                ):
                    try:
                        handler = getattr(browser, handler_name, None)
                        if handler is not None:
                            setattr(core_wv, ev_name, getattr(core_wv, ev_name) - handler)
                    except Exception:
                        pass

            # 2) Enable real-browser shortcuts (F5, Ctrl+R, Ctrl+0/+/-, Alt+Left) & context menu.
            try:
                settings = core_wv.Settings
                settings.AreBrowserAcceleratorKeysEnabled = True
                settings.AreDefaultContextMenusEnabled = True
                settings.IsStatusBarEnabled = True
                settings.IsSwipeNavigationEnabled = True
                settings.IsZoomControlEnabled = True
                settings.IsPinchZoomEnabled = True
            except Exception:
                pass

            # 3) Keep target="_blank" links inside the built-in browser instead of kicking out to external Chrome.
            try:
                if browser is not None and hasattr(browser, 'on_new_window_request'):
                    core_wv.NewWindowRequested -= browser.on_new_window_request

                def _on_child_new_window(_sender, args):
                    try:
                        uri = str(getattr(args, 'Uri', '') or '')
                    except Exception:
                        uri = ''
                    if _should_allow_native_popup(uri):
                        # Native WebView2 popup shares the exact same cookie jar & window.opener!
                        try:
                            args.Handled = False
                        except Exception:
                            pass
                        return
                    try:
                        args.Handled = True
                    except Exception:
                        try:
                            args.set_Handled(True)
                        except Exception:
                            pass
                    if uri.startswith(('http://', 'https://')):
                        try:
                            core_wv.Navigate(uri)
                        except Exception:
                            pass

                core_wv.NewWindowRequested += _on_child_new_window
                # Keep a strong reference on the form so .NET delegate is never GC'd.
                setattr(native, '_aetherhub_new_window_handler', _on_child_new_window)
            except Exception:
                pass

            # 4) Pre-seed saved session cookies & locale cookies before first navigation.
            if seed_cookies:
                from System import DateTimeOffset
                cm = core_wv.CookieManager
                for c in seed_cookies:
                    name = str(c.get('name') or '')
                    value = str(c.get('value') or '')
                    domain = str(c.get('domain') or '')
                    path = str(c.get('path') or '/')
                    if not name or not domain:
                        continue
                    try:
                        ck = cm.CreateCookie(name, value, domain, path)
                        ck.IsSecure = bool(
                            c.get('secure', name.startswith('__Host-') or name.startswith('__Secure-'))
                        )
                        ck.IsHttpOnly = bool(c.get('httpOnly', c.get('httponly', False)))
                        exp = c.get('expires')
                        if isinstance(exp, (int, float)) and exp > 0:
                            ck.Expires = DateTimeOffset.FromUnixTimeSeconds(int(exp)).UtcDateTime
                        cm.AddOrUpdateCookie(ck)
                    except Exception:
                        continue

            # 5) Navigate cleanly to the target URL.
            if browser is not None:
                browser.ishtml = False
                browser.url = target_url
            core_wv.Navigate(target_url)
            result['ok'] = True
        except Exception as exc:
            if logger is not None:
                logger.warning('configure_edge_child_window failed: %s', exc)
        finally:
            done.set()

    try:
        from System import Action
        wv.Invoke(Action(_apply_on_ui))
        done.wait(timeout=5.0)
    except Exception as exc:
        if logger is not None:
            logger.warning('webview.Invoke failed for child window: %s', exc)
    if not result['ok']:
        try:
            child.load_url(target_url)
            return True
        except Exception:
            return False
    return True


def _windows_prefers_dark() -> bool:
    """Return True if Windows AppsUseLightTheme registry setting is 0 (dark mode)."""
    if os.name != 'nt':
        return False
    try:
        import winreg
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r'Software\Microsoft\Windows\CurrentVersion\Themes\Personalize',
        ) as key:
            val, _ = winreg.QueryValueEx(key, 'AppsUseLightTheme')
            return int(val) == 0
    except Exception:
        return False


def _apply_win11_chrome(window, ico_path=None, *, dark: bool = False, hwnd: int | None = None):
    """Style Windows 10/11 titlebar to seamlessly match the active Dark/Light UI and enforce brand icon."""
    if os.name != 'nt':
        return
    try:
        target_hwnd = int(hwnd) if hwnd else 0
        if not target_hwnd:
            native = getattr(window, 'native', None)
            if native is None:
                return
            target_hwnd = int(native.Handle.ToInt64())
        hwnd = target_hwnd
        dwmapi = ctypes.windll.dwmapi
        dark_val = ctypes.c_int(1 if dark else 0)
        # DWMWA_USE_IMMERSIVE_DARK_MODE: 20 (Win11 / Win10 20H1+), fallback 19 (Win10 1903-1909)
        dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark_val), ctypes.sizeof(dark_val))
        dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(dark_val), ctypes.sizeof(dark_val))
        if dark:
            # Exact match to CSS --color-paper (#050505), --color-ink (#F5F5F5), --color-line (#262626) (COLORREF BGR)
            caption = ctypes.c_uint(0x00050505)
            text = ctypes.c_uint(0x00F5F5F5)
            border = ctypes.c_uint(0x00262626)
        else:
            # Exact match to CSS --color-paper (#F4F4F5), --color-ink (#111113), --color-line (#E4E4E7) (COLORREF BGR)
            caption = ctypes.c_uint(0x00F5F4F4)
            text = ctypes.c_uint(0x00131111)
            border = ctypes.c_uint(0x00E7E4E4)
        dwmapi.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
        dwmapi.DwmSetWindowAttribute(hwnd, 36, ctypes.byref(text), ctypes.sizeof(text))
        dwmapi.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(border), ctypes.sizeof(border))
        # Enforce both small & big Win32 icons so taskbar & Alt+Tab never fall back to pythonw.exe
        if ico_path and Path(ico_path).is_file():
            user32 = ctypes.windll.user32
            IMAGE_ICON = 1
            LR_LOADFROMFILE = 0x0010
            WM_SETICON = 0x0080
            for icon_type, dim in ((0, 16), (1, 48)):
                hicon = user32.LoadImageW(None, str(ico_path), IMAGE_ICON, dim, dim, LR_LOADFROMFILE)
                if hicon:
                    prev = user32.SendMessageW(hwnd, WM_SETICON, icon_type, hicon)
                    if prev and prev != hicon:
                        try:
                            user32.DestroyIcon(prev)
                        except Exception:
                            pass
        try:
            u32 = ctypes.windll.user32
            SWP_NOMOVE = 0x0002
            SWP_NOSIZE = 0x0001
            SWP_NOZORDER = 0x0004
            SWP_FRAMECHANGED = 0x0020
            u32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED)
        except Exception:
            pass
    except Exception:
        pass


def _apply_win11_light_chrome(window, ico_path):
    """Backwards-compatible wrapper applying initial Win11 chrome matching OS theme."""
    _apply_win11_chrome(window, ico_path, dark=_windows_prefers_dark())


class BackendServer:
    """Runs the aiohttp loopback server on a dedicated background asyncio thread."""

    def __init__(self, config):
        self.config = config
        self.host = config['host']
        self.port = int(config['port'])
        self.loop = None
        self.runner = None
        self.thread = None
        self.ready_event = threading.Event()
        self.error = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name='aetherhub-server', daemon=True)
        self.thread.start()
        self.ready_event.wait(timeout=15)
        if self.error:
            raise self.error
        if not self.ready_event.is_set():
            raise RuntimeError('AetherHub 后台服务启动超时。')

    def _run(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._serve())
        except Exception as exc:
            self.error = exc
            self.ready_event.set()
        finally:
            self.loop.close()

    async def _serve(self):
        application = backend_app.create_app(self.config)
        self.runner = web.AppRunner(application, access_log=None)
        await self.runner.setup()
        site = web.TCPSite(self.runner, self.host, self.port)
        await site.start()
        self.stop_event = asyncio.Event()
        self.ready_event.set()
        await self.stop_event.wait()
        await self.runner.cleanup()

    def stop(self):
        if self.loop and not self.loop.is_closed() and hasattr(self, 'stop_event'):
            self.loop.call_soon_threadsafe(self.stop_event.set)
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=8)


def _probe_existing_aetherhub(config, data_dir=None):
    """Return /api/state JSON if our AetherHub installation is already listening on host:port, else None."""
    host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
    url = f"http://{host}:{config['port']}/api/state"
    resolved_root = Path(data_dir or config.get('workbench_root') or ROOT)
    expected = hashlib.sha256(str(resolved_root.resolve()).casefold().encode()).hexdigest()[:20]
    headers = {}
    tok = _read_admin_token(config, resolved_root)
    if tok:
        headers['X-AetherHub-Admin-Token'] = tok
    try:
        with requests.Session() as s:
            s.trust_env = False
            r = s.get(url, headers=headers, timeout=3.0)
            if r.ok:
                data = r.json()
                if isinstance(data, dict) and data.get('app') in {'aetherhub', 'personal-ai-workbench'} and (
                    data.get('installation') == expected or not config.get('portable')
                ):
                    return data
    except (requests.RequestException, ValueError):
        pass
    return None


def _is_existing_aetherhub(config):
    return _probe_existing_aetherhub(config) is not None


def _existing_server_has_active_work(state: dict | None) -> tuple[bool, list[str]]:
    """Inspect /api/state to see whether an existing AetherHub instance has active models, jobs, or tasks."""
    if not isinstance(state, dict):
        return False, []
    reasons: list[str] = []
    gw = state.get('gateway') or {}
    models = [m for m in (gw.get('models') or []) if isinstance(m, dict)]
    if models:
        reasons.append(f'{len(models)} active model(s)')
    batches = (state.get('release') or {}).get('batches') or []
    active_rows = 0
    for batch in batches:
        if not isinstance(batch, dict):
            continue
        for row in batch.get('rows') or []:
            if isinstance(row, dict) and row.get('state') in {'queued', 'running', 'withdrawing'}:
                active_rows += 1
    if active_rows:
        reasons.append(f'{active_rows} active deployment(s)')
    active_jobs = [
        j for j in (state.get('jobs') or [])
        if isinstance(j, dict) and j.get('state') in {'queued', 'running'}
    ]
    if active_jobs:
        reasons.append(f'{len(active_jobs)} running job(s)')
    active_tasks = [
        t for t in (state.get('cloud_tasks') or [])
        if isinstance(t, dict) and t.get('stage') in {'queued', 'preparing', 'downloading', 'running', 'cancelling'}
    ]
    if active_tasks:
        reasons.append(f'{len(active_tasks)} active cloud task(s)')
    return bool(reasons), reasons


def _port_in_use(host, port):
    with socket.socket() as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, int(port))) == 0


class DesktopBridge:
    """Minimal safe JS <-> Python bridge exposed via window.pywebview.api."""

    def __init__(self, url, on_quit, window_holder=None):
        self.url = url
        self._on_quit = on_quit
        self._window_holder = window_holder if isinstance(window_holder, dict) else {}

    def is_desktop(self):
        return True

    def open_external(self, target_url):
        clean = str(target_url or '').strip()
        parsed = urlsplit(clean)
        if parsed.scheme in {'http', 'https'} and parsed.netloc:
            try:
                from compute import builtin_browser
                match = builtin_browser.is_builtin_platform_url(clean)
                if match and builtin_browser.is_available():
                    win_key, win_title = match
                    if builtin_browser.open_platform_window(win_key, clean, win_title):
                        return True
            except Exception:
                pass
            webbrowser.open(clean)
            return True
        return False

    def pick_gguf_file(self, title='选择本地 GGUF 模型文件'):
        win = self._window_holder.get('win')
        if win is not None:
            try:
                import webview
                dialog_type = getattr(getattr(webview, 'FileDialog', None), 'OPEN', getattr(webview, 'OPEN_DIALOG', 10))
                res = win.create_file_dialog(
                    dialog_type,
                    allow_multiple=False,
                    file_types=('GGUF 模型 (*.gguf)', '所有文件 (*.*)'),
                )
                if res:
                    first = res[0] if isinstance(res, (list, tuple)) else res
                    return str(first or '').strip() or None
                return None
            except Exception:
                pass
        try:
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            try:
                root.attributes('-topmost', True)
            except Exception:
                pass
            try:
                chosen = filedialog.askopenfilename(
                    title=str(title or '选择本地 GGUF 模型文件'),
                    filetypes=[('GGUF 模型文件', '*.gguf'), ('所有文件', '*.*')],
                )
                return str(chosen or '').strip() or None
            finally:
                root.destroy()
        except Exception:
            return None

    def set_native_theme(self, theme):
        win = self._window_holder.get('win')
        hwnd = self._window_holder.get('hwnd')
        if win is None and not hwnd:
            return False
        is_dark = str(theme or '').strip().lower() == 'dark'
        _apply_win11_chrome(win, ico_path=None, dark=is_dark, hwnd=hwnd)
        return True

    def quit_app(self):
        self._on_quit()
        return True


def _win32_kernel32():
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    k32.CreateMutexW.restype = ctypes.c_void_p
    k32.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_bool, ctypes.c_wchar_p]
    k32.CreateEventW.restype = ctypes.c_void_p
    k32.OpenEventW.argtypes = [ctypes.c_uint32, ctypes.c_bool, ctypes.c_wchar_p]
    k32.OpenEventW.restype = ctypes.c_void_p
    k32.SetEvent.argtypes = [ctypes.c_void_p]
    k32.SetEvent.restype = ctypes.c_bool
    k32.ResetEvent.argtypes = [ctypes.c_void_p]
    k32.ResetEvent.restype = ctypes.c_bool
    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.WaitForSingleObject.restype = ctypes.c_uint32
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_bool
    k32.GetCurrentThreadId.argtypes = []
    k32.GetCurrentThreadId.restype = ctypes.c_uint32
    return k32


def _win32_user32():
    u32 = ctypes.WinDLL('user32', use_last_error=True)
    u32.FindWindowW.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p]
    u32.FindWindowW.restype = ctypes.c_void_p
    u32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
    u32.ShowWindow.restype = ctypes.c_bool
    u32.IsIconic.argtypes = [ctypes.c_void_p]
    u32.IsIconic.restype = ctypes.c_bool
    u32.SetWindowPos.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_uint,
    ]
    u32.SetWindowPos.restype = ctypes.c_bool
    u32.SetForegroundWindow.argtypes = [ctypes.c_void_p]
    u32.SetForegroundWindow.restype = ctypes.c_bool
    u32.AllowSetForegroundWindow.argtypes = [ctypes.c_uint32]
    u32.AllowSetForegroundWindow.restype = ctypes.c_bool
    u32.GetThreadDesktop.argtypes = [ctypes.c_uint32]
    u32.GetThreadDesktop.restype = ctypes.c_void_p
    u32.GetUserObjectInformationW.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
    ]
    u32.GetUserObjectInformationW.restype = ctypes.c_bool
    return u32


def _current_desktop_name():
    if os.name != 'nt':
        return ''
    try:
        u32 = _win32_user32()
        k32 = _win32_kernel32()
        hdesk = u32.GetThreadDesktop(k32.GetCurrentThreadId())
        if not hdesk:
            return ''
        buf = ctypes.create_unicode_buffer(256)
        needed = ctypes.c_uint32()
        if u32.GetUserObjectInformationW(hdesk, 2, buf, ctypes.sizeof(buf), ctypes.byref(needed)):
            return buf.value
    except Exception:
        pass
    return ''


def _instance_meta_path(root=ROOT):
    return Path(root) / 'private/desktop-instance.json'


def _write_instance_meta(root=ROOT):
    path = _instance_meta_path(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {'pid': os.getpid(), 'desktop': _current_desktop_name()}
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf8')
        tmp.replace(path)
    except OSError:
        pass


def _read_instance_meta(root=ROOT):
    path = _instance_meta_path(root)
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding='utf8'))
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    return {}


def _clear_instance_meta(root=ROOT):
    path = _instance_meta_path(root)
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding='utf8'))
            if isinstance(data, dict) and data.get('pid') == os.getpid():
                path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _is_different_desktop(recorded_desktop, current_desktop):
    rec = str(recorded_desktop or '').strip().casefold()
    cur = str(current_desktop or '').strip().casefold()
    return bool(rec and cur and rec != cur)


def _bring_hwnd_to_front(hwnd):
    if not hwnd or os.name != 'nt':
        return False
    u32 = _win32_user32()
    SW_SHOW = 5
    SW_RESTORE = 9
    SWP_NOMOVE_NOSIZE = 0x0001 | 0x0002
    HWND_TOPMOST = ctypes.c_void_p(-1)
    HWND_NOTOPMOST = ctypes.c_void_p(-2)
    u32.ShowWindow(hwnd, SW_RESTORE if u32.IsIconic(hwnd) else SW_SHOW)
    u32.SetWindowPos(hwnd, HWND_TOPMOST, 0, 0, 0, 0, SWP_NOMOVE_NOSIZE)
    u32.SetWindowPos(hwnd, HWND_NOTOPMOST, 0, 0, 0, 0, SWP_NOMOVE_NOSIZE)
    u32.SetForegroundWindow(hwnd)
    return True


def _instance_ipc_names(root):
    digest = hashlib.sha256(str(Path(root).resolve()).casefold().encode()).hexdigest()[:16]
    return f'Local\\AetherHubDesktop_{digest}', f'Local\\AetherHubShow_{digest}'


def _stop_event_name(root):
    digest = hashlib.sha256(str(Path(root).resolve()).casefold().encode()).hexdigest()[:16]
    return f'Local\\AetherHubStop_{digest}'


def _create_stop_event(root):
    """Create a manual-reset Windows named event for graceful cross-process `aetherhub stop`."""
    if os.name != 'nt':
        return None
    try:
        k32 = _win32_kernel32()
        handle = k32.CreateEventW(None, True, False, _stop_event_name(root))
        if handle:
            k32.ResetEvent(handle)
        return handle
    except Exception:
        return None


def _signal_existing_stop(root=ROOT):
    """Signal a running AetherHub instance on Windows to shut down cleanly via its named Stop Event."""
    if os.name != 'nt':
        return False
    try:
        k32 = _win32_kernel32()
        EVENT_MODIFY_STATE = 0x0002
        handle = k32.OpenEventW(EVENT_MODIFY_STATE, False, _stop_event_name(root))
        if handle:
            try:
                return bool(k32.SetEvent(handle))
            finally:
                k32.CloseHandle(handle)
    except Exception:
        pass
    return False


def _signal_existing_show(root=ROOT):
    """Signal the running primary AetherHub instance via Windows named event to unhide & focus."""
    if os.name != 'nt':
        return False
    try:
        _, event_name = _instance_ipc_names(root)
        k32 = _win32_kernel32()
        EVENT_MODIFY_STATE = 0x0002
        handle = k32.OpenEventW(EVENT_MODIFY_STATE, False, event_name)
        if handle:
            try:
                try:
                    _win32_user32().AllowSetForegroundWindow(0xFFFFFFFF)
                except Exception:
                    pass
                return bool(k32.SetEvent(handle))
            finally:
                k32.CloseHandle(handle)
    except Exception:
        pass
    return False


def _focus_existing_window(root=ROOT):
    """Bring an already-running AetherHub desktop window (even if hidden in tray) to front."""
    if _signal_existing_show(root):
        return True
    if os.name != 'nt':
        return False
    try:
        hwnd = _win32_user32().FindWindowW(None, 'AetherHub')
        if hwnd:
            return _bring_hwnd_to_front(hwnd)
    except Exception:
        pass
    return False


def _acquire_single_instance_mutex(root):
    """Acquire a Windows named mutex scoped to this installation root."""
    if os.name != 'nt':
        return None, True
    mutex_name, _ = _instance_ipc_names(root)
    k32 = _win32_kernel32()
    handle = k32.CreateMutexW(None, True, mutex_name)
    ERROR_ALREADY_EXISTS = 183
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        if handle:
            k32.CloseHandle(handle)
        return None, False
    return handle, True


def _create_show_event(root):
    """Create an auto-reset Windows named event that wakes the primary window from tray."""
    if os.name != 'nt':
        return None
    _, event_name = _instance_ipc_names(root)
    return _win32_kernel32().CreateEventW(None, False, False, event_name)


def _configure_desktop_log(root=ROOT):
    log_dir = Path(root) / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    target_path = (log_dir / 'desktop.log').resolve()
    logger = logging.getLogger('aetherhub.desktop')
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            try:
                if Path(h.baseFilename).resolve() == target_path:
                    return logger
            except OSError:
                pass
            logger.removeHandler(h)
            try:
                h.close()
            except Exception:
                pass
    handler = logging.FileHandler(target_path, encoding='utf8')
    handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def _close_desktop_log(logger, root=ROOT):
    target_path = (Path(root) / 'logs' / 'desktop.log').resolve()
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            try:
                if Path(h.baseFilename).resolve() == target_path:
                    logger.removeHandler(h)
                    h.close()
            except Exception:
                pass


def _wait_until_stopped(stop_requested: threading.Event, stop_event=None) -> None:
    """Wait until SIGTERM, KeyboardInterrupt, or Windows Stop Event requests graceful shutdown."""
    prev_sigterm = None
    if hasattr(signal, 'SIGTERM') and threading.current_thread() is threading.main_thread():
        def _handle_sigterm(_signum, _frame):
            stop_requested.set()
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        except (ValueError, OSError):
            prev_sigterm = None
    k32 = _win32_kernel32() if (stop_event and os.name == 'nt') else None
    WAIT_OBJECT_0 = 0
    try:
        while not stop_requested.is_set():
            if k32 is not None and stop_event:
                if k32.WaitForSingleObject(stop_event, 250) == WAIT_OBJECT_0:
                    stop_requested.set()
                    break
            else:
                stop_requested.wait(0.5)
    except KeyboardInterrupt:
        stop_requested.set()
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass


def _trim_process_memory(logger=None) -> bool:
    """Force Python GC and ask Windows to trim idle process working set back to the OS."""
    try:
        gc.collect()
    except Exception:
        pass
    if os.name != 'nt':
        return False
    try:
        k32 = _win32_kernel32()
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        k32.SetProcessWorkingSetSize.restype = ctypes.c_int
        handle = k32.GetCurrentProcess()
        return bool(k32.SetProcessWorkingSetSize(handle, ctypes.c_size_t(-1), ctypes.c_size_t(-1)))
    except Exception as exc:
        if logger is not None:
            logger.debug('Working set trim skipped: %s', exc)
        return False


def _try_suspend_edge_webview(window, logger=None) -> bool:
    """Invoke Edge WebView2 CoreWebView2.TrySuspendAsync() on hidden windows to reclaim renderer/GPU RAM."""
    if os.name != 'nt' or window is None:
        return False
    try:
        native = getattr(window, 'native', None)
        wv = getattr(native, 'webview', None) if native is not None else None
        core = getattr(wv, 'CoreWebView2', None) if wv is not None else None
        if core is None or not hasattr(core, 'TrySuspendAsync'):
            return False

        def _invoke_suspend():
            try:
                core.TrySuspendAsync()
            except Exception:
                pass

        if getattr(native, 'InvokeRequired', False) and hasattr(native, 'BeginInvoke'):
            try:
                import System
                native.BeginInvoke(System.Action(_invoke_suspend))
                return True
            except Exception:
                pass
        _invoke_suspend()
        return True
    except Exception as exc:
        if logger is not None:
            logger.debug('CoreWebView2.TrySuspendAsync skipped: %s', exc)
        return False


def _resolve_tray_suspend_sec(config: dict | None = None, *, env: dict | None = None) -> float:
    """Resolve idle delay (seconds) before parking a hidden WebView2 window (0 disables)."""
    env_map = os.environ if env is None else env
    raw = env_map.get('AETHERHUB_TRAY_SUSPEND_SEC')
    if raw is None and isinstance(config, dict):
        raw = config.get('desktop_tray_suspend_sec', 12.0)
    if raw is None:
        return 12.0
    try:
        val = float(raw)
        return max(0.0, min(val, 3600.0))
    except (TypeError, ValueError):
        return 12.0


def _resolve_desktop_mode(
    config: dict | None = None,
    *,
    tray_browser_flag: bool = False,
    native_flag: bool = False,
    env: dict | None = None,
) -> str:
    """Resolve desktop shell mode: `tray_browser` (ultra-light ~45MB) or `native` (pywebview window)."""
    if native_flag:
        return 'native'
    if tray_browser_flag:
        return 'tray_browser'
    env_map = os.environ if env is None else env
    env_mode = str(env_map.get('AETHERHUB_DESKTOP_MODE', '')).strip().lower()
    if env_mode in {'tray', 'tray_browser', 'lite', 'light'}:
        return 'tray_browser'
    if env_mode in {'native', 'window', 'desktop'}:
        return 'native'
    cfg_mode = str((config or {}).get('desktop_mode') or '').strip().lower()
    if cfg_mode in {'tray', 'tray_browser', 'lite', 'light'}:
        return 'tray_browser'
    return 'native'


def save_desktop_mode_preference(
    data_dir: Path | str,
    config: dict,
    mode: str,
    *,
    tray_suspend_sec: float | None = None,
) -> dict:
    """Persist `desktop_mode` (`native` | `tray_browser`) and optional `desktop_tray_suspend_sec` into config.json."""
    norm = 'tray_browser' if str(mode or '').strip().lower() in {'tray', 'tray_browser', 'lite', 'light'} else 'native'
    config['desktop_mode'] = norm
    if tray_suspend_sec is not None:
        config['desktop_tray_suspend_sec'] = max(0.0, min(float(tray_suspend_sec), 3600.0))
    root = Path(data_dir)
    cfg_path = root / 'config.json'
    existing: dict = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding='utf8'))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, ValueError):
            existing = {}
    existing['desktop_mode'] = norm
    if tray_suspend_sec is not None:
        existing['desktop_tray_suspend_sec'] = config['desktop_tray_suspend_sec']
    from gateway import atomic_json
    atomic_json(cfg_path, existing)
    return {
        'desktop_mode': norm,
        'tray_suspend_sec': _resolve_tray_suspend_sec(config),
    }


def collect_desktop_memory_snapshot(data_dir: Path | str, config: dict | None = None) -> dict:
    """Measure live Python host + child WebView2 RSS/private memory via psutil (zero shell calls)."""
    active_meta = _read_server_meta(Path(data_dir))
    active_mode = str(active_meta.get('mode') or ('tray_browser' if _resolve_desktop_mode(config) == 'tray_browser' else 'desktop'))
    result: dict = {
        'desktop_mode': _resolve_desktop_mode(config),
        'active_mode': active_mode,
        'tray_suspend_sec': _resolve_tray_suspend_sec(config),
        'memory_mb': {
            'python_mb': None,
            'webview_mb': 0.0,
            'total_mb': None,
            'webview_processes': 0,
        },
    }
    try:
        import psutil
        proc = psutil.Process(os.getpid())
        mem_info = proc.memory_info()
        py_bytes = getattr(mem_info, 'private', None) or getattr(mem_info, 'uss', None) or mem_info.rss
        py_mb = round(py_bytes / (1024 * 1024), 1)
        wv_bytes = 0
        wv_count = 0
        for child in proc.children(recursive=True):
            try:
                cname = (child.name() or '').lower()
                if 'webview' in cname or 'msedge' in cname or 'webkit' in cname:
                    cm = child.memory_info()
                    wv_bytes += getattr(cm, 'private', None) or getattr(cm, 'uss', None) or cm.rss
                    wv_count += 1
            except Exception:
                continue
        wv_mb = round(wv_bytes / (1024 * 1024), 1)
        result['memory_mb'] = {
            'python_mb': py_mb,
            'webview_mb': wv_mb,
            'total_mb': round(py_mb + wv_mb, 1),
            'webview_processes': wv_count,
        }
    except Exception:
        pass
    return result


def spawn_mode_relaunch(
    data_dir: Path | str,
    config: dict,
    target_mode: str,
    *,
    parent_pid: int | None = None,
    spawn_fn=None,
) -> Path:
    """Spawn a tiny detached self-deleting helper that waits for parent exit and relaunches in target_mode."""
    from compute import update_check as _uc

    root = Path(data_dir).resolve()
    log_dir = root / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    pid = os.getpid() if parent_pid is None else int(parent_pid)
    mode = 'tray_browser' if target_mode == 'tray_browser' else 'native'
    mode_flag = '--tray-browser' if mode == 'tray_browser' else '--native'
    install_mode = _uc.detect_install_mode(code_root=ROOT)
    relaunch_argv, relaunch_cwd, _ = _uc._build_relaunch_spec(
        install_mode,
        data_dir=root,
        code_root=ROOT,
        executable=sys.executable,
        config=config,
        which_fn=__import__('shutil').which,
        headless=False,
    )
    relaunch_argv = [*relaunch_argv, mode_flag]
    script_path = log_dir / f'aetherhub_relaunch_{pid}_{int(time.time() * 1000)}.py'
    cfg_json = json.dumps({
        'parent_pid': pid,
        'relaunch_argv': relaunch_argv,
        'relaunch_cwd': relaunch_cwd,
        'data_dir': str(root),
    }, ensure_ascii=False)
    script_path.write_text(
        'import ctypes, json, os, subprocess, time\n'
        f'CFG = json.loads({cfg_json!r})\n'
        'pid = int(CFG.get("parent_pid") or 0)\n'
        'if pid > 0 and pid != os.getpid():\n'
        '    if os.name == "nt":\n'
        '        try:\n'
        '            k32 = ctypes.windll.kernel32\n'
        '            h = k32.OpenProcess(0x00100000, False, pid)\n'
        '            if h:\n'
        '                try: k32.WaitForSingleObject(h, 15000)\n'
        '                finally: k32.CloseHandle(h)\n'
        '        except Exception:\n'
        '            time.sleep(1.2)\n'
        '    else:\n'
        '        end = time.time() + 15.0\n'
        '        while time.time() < end:\n'
        '            try: os.kill(pid, 0)\n'
        '            except OSError: break\n'
        '            time.sleep(0.2)\n'
        'time.sleep(0.35)\n'
        'env = os.environ.copy()\n'
        'env["AETHERHUB_HOME"] = CFG["data_dir"]\n'
        'kw = {"cwd": CFG["relaunch_cwd"], "env": env, "stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}\n'
        'if os.name == "nt":\n'
        '    kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)\n'
        'else:\n'
        '    kw["start_new_session"] = True\n'
        'try:\n'
        '    subprocess.Popen(CFG["relaunch_argv"], **kw)\n'
        'finally:\n'
        '    try: os.unlink(__file__)\n'
        '    except OSError: pass\n',
        encoding='utf-8',
    )
    cmd = [_uc._console_python_exe(sys.executable), '-B', '-X', 'utf8', str(script_path)]
    if spawn_fn is not None:
        spawn_fn(cmd)
    else:
        kw: dict = {
            'cwd': str(root),
            'stdin': subprocess.DEVNULL,
            'stdout': subprocess.DEVNULL,
            'stderr': subprocess.DEVNULL,
        }
        if os.name == 'nt':
            kw['creationflags'] = (
                getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
                | getattr(subprocess, 'DETACHED_PROCESS', 0)
                | getattr(subprocess, 'CREATE_NO_WINDOW', 0)
            )
        else:
            kw['start_new_session'] = True
        subprocess.Popen(cmd, **kw)
    return script_path


def run_desktop(config, *, headless=False, browser_mode=False, tray_browser=False, data_root=None, explicit_port=False):
    data_dir = Path(data_root or config.get('workbench_root') or ROOT)
    logger = _configure_desktop_log(data_dir)
    if os.name == 'nt':
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except Exception:
            pass

    mutex_handle = None
    show_event = None
    stop_event = None
    if not headless and not browser_mode:
        mutex_handle, is_primary = _acquire_single_instance_mutex(data_dir)
        if not is_primary:
            meta = _read_instance_meta(data_dir)
            cur_desktop = _current_desktop_name()
            if _is_different_desktop(meta.get('desktop'), cur_desktop):
                logger.warning(
                    'Primary AetherHub PID=%s runs on desktop=%s, current=%s; opening browser fallback.',
                    meta.get('pid'), meta.get('desktop'), cur_desktop,
                )
                if _is_existing_aetherhub(config):
                    webbrowser.open(f"http://{config['host']}:{config['port']}")
                return 0
            _focus_existing_window(data_dir)
            return 0
        show_event = _create_show_event(data_dir)
        _write_instance_meta(data_dir)

    owns_server = False
    server = None
    cleanup_done = threading.Event()

    def _shutdown_owned_runtime():
        """Unified main-thread teardown: stops server & managed local GPU children ONLY when owns_server=True."""
        if cleanup_done.is_set():
            return
        cleanup_done.set()
        if not owns_server:
            return
        if server is not None:
            try:
                server.stop()
            except Exception as exc:
                logger.warning('server.stop failed during teardown: %s', exc)
        _cleanup_managed_local_children(config, logger)
        _clear_server_pid(data_dir)
        _clear_server_meta(data_dir)

    def _close_ipc_handles():
        nonlocal show_event, stop_event, mutex_handle
        _clear_instance_meta(data_dir)
        if os.name != 'nt':
            return
        k32 = _win32_kernel32()
        for handle_name in ('stop_event', 'show_event', 'mutex_handle'):
            h = stop_event if handle_name == 'stop_event' else (show_event if handle_name == 'show_event' else mutex_handle)
            if h:
                try:
                    k32.CloseHandle(h)
                except Exception:
                    pass
        stop_event = None
        show_event = None
        mutex_handle = None

    try:
        existing_state = _probe_existing_aetherhub(config, data_dir=data_dir)
        attached_reason = ''
        if existing_state is not None and not headless and not browser_mode:
            server_meta = _read_server_meta(data_dir)
            daemon_pid = server_meta.get('pid') or _read_server_pid(data_dir)
            is_headless_daemon = _is_headless_daemon_target(server_meta, daemon_pid, data_dir)
            has_active, active_reasons = _existing_server_has_active_work(existing_state)
            if is_headless_daemon and not has_active:
                existing_ver = str(existing_state.get('app_version') or 'unknown')
                logger.info(
                    'Detected idle headless AetherHub daemon (PID=%s, v%s); gracefully taking over for native desktop shell.',
                    daemon_pid, existing_ver,
                )
                stop_res = _request_graceful_stop(
                    config,
                    data_dir,
                    pid=daemon_pid,
                    timeout=8.0,
                    allow_force_fallback=False,
                )
                port_freed = bool(stop_res.get('stopped'))
                if port_freed:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and _port_in_use(config['host'], config['port']):
                        time.sleep(0.15)
                    port_freed = not _port_in_use(config['host'], config['port'])
                if port_freed:
                    existing_state = None
                else:
                    attached_reason = 'idle headless daemon did not release port in time'
                    logger.warning(
                        'Idle headless daemon (PID=%s) did not release port %s; attaching safely without ownership.',
                        daemon_pid, config['port'],
                    )
            else:
                attached_reason = (
                    f"active background work ({', '.join(active_reasons)})"
                    if has_active
                    else 'existing external AetherHub server'
                )
                logger.info(
                    'Attaching Desktop shell to existing AetherHub (%s); closing Desktop will keep background GPU services running.',
                    attached_reason,
                )

        if existing_state is None:
            if _port_in_use(config['host'], config['port']):
                if explicit_port:
                    raise RuntimeError(f"端口 {config['port']} 已被其他程序占用，请检查或修改 --port / config.json。")
                fallback_port = pick_runtime_port(config['host'], int(config['port']))
                logger.warning(
                    'Port %s is occupied by another program; falling back to temporary runtime port %s (config.json unchanged).',
                    config['port'], fallback_port,
                )
                config = dict(config, port=fallback_port)
            server = BackendServer(config)
            server.start()
            owns_server = True
            run_mode = (
                'headless'
                if headless
                else ('browser' if browser_mode else ('tray_browser' if tray_browser else 'desktop'))
            )
            _write_server_pid(data_dir)
            _write_server_meta(data_dir, config, run_mode)
            stop_event = _create_stop_event(data_dir)

        base_url = f"http://{config['host']}:{config['port']}"

        if headless:
            print(f'AetherHub v{aetherhub_paths.APP_VERSION} running headless at {base_url} (data: {data_dir})', flush=True)
            _wait_until_stopped(threading.Event(), stop_event)
            return 0

        if browser_mode:
            webbrowser.open(base_url)
            if owns_server and server:
                _wait_until_stopped(threading.Event(), stop_event)
            return 0

        if tray_browser:
            # Ultra-Light Tray Mode: ZERO pywebview / pythonnet / .NET CLR / WebView2 processes (~45 MB total RAM).
            try:
                import pystray
            except ImportError:
                print(
                    f'AetherHub v{aetherhub_paths.APP_VERSION} running in browser mode at {base_url} '
                    '(tip: pip install pystray for ultra-light system tray icon)',
                    flush=True,
                )
                webbrowser.open(base_url)
                if owns_server and server:
                    _wait_until_stopped(threading.Event(), stop_event)
                return 0

            quitting = threading.Event()
            tray_holder = {'icon': None}

            def open_in_browser(*_):
                webbrowser.open(base_url)

            def copy_gw_lite(*_):
                gw = f'{base_url}/v1'
                if os.name == 'nt':
                    subprocess.run(
                        ['clip'],
                        input=gw.encode('utf-16le'),
                        check=False,
                        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                    )

            def quit_lite(*_):
                if quitting.is_set():
                    return
                quitting.set()
                if os.name == 'nt':
                    k32 = _win32_kernel32()
                    for ev_h in (show_event, stop_event):
                        if ev_h:
                            try:
                                k32.SetEvent(ev_h)
                            except Exception:
                                pass
                ic = tray_holder.get('icon')
                if ic is not None:
                    try:
                        ic.stop()
                    except Exception:
                        pass

            def switch_to_native(*_):
                try:
                    save_desktop_mode_preference(data_dir, config, 'native')
                    spawn_mode_relaunch(data_dir, config, 'native')
                except Exception as exc:
                    logger.warning('Switch to native desktop mode failed: %s', exc)
                quit_lite()

            def run_show_ipc_lite():
                if not show_event or os.name != 'nt':
                    return
                k32 = _win32_kernel32()
                while not quitting.is_set():
                    if k32.WaitForSingleObject(show_event, 500) == 0:
                        if not quitting.is_set():
                            open_in_browser()

            def run_stop_ipc_lite():
                if not stop_event or os.name != 'nt':
                    return
                k32 = _win32_kernel32()
                while not quitting.is_set():
                    if k32.WaitForSingleObject(stop_event, 500) == 0:
                        quit_lite()
                        return

            show_t = threading.Thread(target=run_show_ipc_lite, name='aetherhub-lite-show-ipc', daemon=True) if show_event else None
            stop_t = threading.Thread(target=run_stop_ipc_lite, name='aetherhub-lite-stop-ipc', daemon=True) if stop_event else None
            if show_t:
                show_t.start()
            if stop_t:
                stop_t.start()
            webbrowser.open(base_url)
            _trim_process_memory(logger)

            quit_label = '退出 AetherHub' if owns_server else '关闭托盘图标（保留后台服务）'
            menu = pystray.Menu(
                pystray.MenuItem('打开 AetherHub（浏览器）', open_in_browser, default=True),
                pystray.MenuItem(f'复制网关地址 ({base_url}/v1)', copy_gw_lite),
                pystray.MenuItem('切换为独立桌面窗口', switch_to_native),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem(quit_label, quit_lite),
            )
            icon = pystray.Icon('AetherHub', _make_tray_icon(64), 'AetherHub · 极简托盘模式 (~45MB)', menu)
            tray_holder['icon'] = icon
            try:
                icon.run()
            finally:
                quit_lite()
                for t in (show_t, stop_t):
                    if t is not None and t.is_alive():
                        t.join(timeout=2)
            return 0

        try:
            import pystray
            import webview
        except ImportError:
            print(
                f'AetherHub v{aetherhub_paths.APP_VERSION} running in browser mode at {base_url} '
                '(tip: pip install "aetherhub[desktop]" for native desktop shell)',
                flush=True,
            )
            webbrowser.open(base_url)
            if owns_server and server:
                _wait_until_stopped(threading.Event(), stop_event)
            return 0

        ico_path = ensure_app_icon(data_dir)
        quitting = threading.Event()
        tray_holder = {'icon': None}
        window_holder = {'win': None}
        hwnd_holder = {'hwnd': None}
        show_listener_thread = None
        stop_listener_thread = None

        class _BuiltinWebviewHost:
            """Manages on-demand pywebview child windows sharing the desktop WebView2 session."""

            def __init__(self):
                self._lock = threading.RLock()
                self._windows = {}

            def is_alive(self):
                return not quitting.is_set()

            def has_window(self, key):
                with self._lock:
                    return key in self._windows

            def has_any_window(self):
                with self._lock:
                    return bool(self._windows)

            def open_window(self, key, url, title, *, width=1320, height=840, seed_cookies=None):
                with self._lock:
                    existing = self._windows.get(key)
                if existing is not None:
                    try:
                        existing.show()
                        if url:
                            cur = ''
                            try:
                                cur = str(existing.get_current_url() or '')
                            except Exception:
                                cur = ''
                            if not cur or cur.startswith('about:') or not _same_platform_url(cur, url):
                                existing.load_url(url)
                        if os.name == 'nt':
                            native = getattr(existing, 'native', None)
                            if native is not None:
                                _bring_hwnd_to_front(int(native.Handle.ToInt64()))
                        return True
                    except Exception:
                        with self._lock:
                            self._windows.pop(key, None)

                final_w, final_h = _clamp_child_window_size(width, height)
                use_boot_handoff = os.name == 'nt'
                child = webview.create_window(
                    title,
                    url=None if use_boot_handoff else url,
                    html=_CHILD_BOOT_HTML if use_boot_handoff else None,
                    width=final_w,
                    height=final_h,
                    min_size=(800, 600),
                    background_color='#FFFFFF',
                    text_select=True,
                    zoomable=True,
                )
                if child is None:
                    return False

                navigated_lock = threading.Lock()
                navigated = {'done': not use_boot_handoff}
                cookies_copy = list(seed_cookies) if seed_cookies else []

                def _trigger_boot_navigate():
                    with navigated_lock:
                        if navigated['done']:
                            return
                        navigated['done'] = True
                    ok = _configure_edge_child_window(child, url, cookies_copy, logger=logger)
                    if not ok:
                        with navigated_lock:
                            navigated['done'] = False

                def _on_child_shown():
                    _apply_win11_light_chrome(child, ico_path)

                def _on_child_loaded():
                    if not navigated['done']:
                        threading.Thread(
                            target=_trigger_boot_navigate,
                            name=f'aetherhub-child-boot-{key}',
                            daemon=True,
                        ).start()

                def _on_child_closed():
                    with navigated_lock:
                        navigated['done'] = True
                    with self._lock:
                        if self._windows.get(key) is child:
                            self._windows.pop(key, None)

                child.events.shown += _on_child_shown
                if use_boot_handoff:
                    child.events.loaded += _on_child_loaded

                    def _fallback_boot_check(attempt=0):
                        if navigated['done'] or attempt >= 10:
                            return
                        native = getattr(child, 'native', None)
                        if native is not None and getattr(native, 'webview', None) is not None:
                            _trigger_boot_navigate()
                            if navigated['done']:
                                return
                        threading.Timer(0.25, _fallback_boot_check, args=(attempt + 1,)).start()

                    threading.Timer(0.35, _fallback_boot_check).start()
                child.events.closed += _on_child_closed
                with self._lock:
                    self._windows[key] = child
                return True

            def get_cookies(self, key):
                with self._lock:
                    child = self._windows.get(key)
                if child is None:
                    return None
                try:
                    return child.get_cookies()
                except Exception:
                    return None

            def close_window(self, key):
                with self._lock:
                    child = self._windows.pop(key, None)
                if child is None:
                    return False
                try:
                    child.destroy()
                except Exception:
                    pass
                return True

            def close_all(self):
                with self._lock:
                    items = list(self._windows.values())
                    self._windows.clear()
                for child in items:
                    try:
                        child.destroy()
                    except Exception:
                        pass

        subwindow_host = _BuiltinWebviewHost()
        tray_suspend_sec = _resolve_tray_suspend_sec(config)
        park_lock = threading.Lock()
        park_state: dict = {'hidden': False, 'parked': False, 'timer': None}

        def _cancel_park_timer():
            with park_lock:
                t = park_state.get('timer')
                park_state['timer'] = None
            if t is not None:
                try:
                    t.cancel()
                except Exception:
                    pass

        def _park_hidden_webview():
            """Unload React DOM/SSE and suspend Edge WebView2 renderer when hidden in tray to save RAM."""
            with park_lock:
                park_state['timer'] = None
                if quitting.is_set() or not park_state['hidden'] or park_state['parked']:
                    return
                if subwindow_host.has_any_window():
                    return
                park_state['parked'] = True
            win = window_holder.get('win')
            if win is not None:
                try:
                    win.load_url('about:blank')
                except Exception as exc:
                    logger.debug('park load_url(about:blank) skipped: %s', exc)
                _try_suspend_edge_webview(win, logger)
            _trim_process_memory(logger)
            logger.info('Hidden desktop WebView parked to reclaim idle memory.')

        def do_quit(*_):
            """Signal UI shutdown and destroy windows; all server/GPU teardown runs on the main thread."""
            if quitting.is_set():
                return
            quitting.set()
            _cancel_park_timer()
            try:
                from compute import builtin_browser
                builtin_browser.unregister_host()
            except Exception:
                pass
            subwindow_host.close_all()
            if os.name == 'nt':
                k32 = _win32_kernel32()
                for ev_handle in (show_event, stop_event):
                    if ev_handle:
                        try:
                            k32.SetEvent(ev_handle)
                        except Exception:
                            pass
            icon = tray_holder.get('icon')
            if icon is not None:
                try:
                    icon.stop()
                except Exception:
                    pass
            win = window_holder.get('win')
            if win is not None:
                try:
                    win.destroy()
                except Exception:
                    pass

        def show_window(*_):
            _cancel_park_timer()
            with park_lock:
                was_parked = bool(park_state['parked'])
                park_state['hidden'] = False
                park_state['parked'] = False
            win = window_holder.get('win')
            if win is not None:
                try:
                    # Show & focus BEFORE reloading from about:blank so suspended Win11 Edge WebView2
                    # resumes cleanly before processing the navigation.
                    win.show()
                    hwnd = hwnd_holder.get('hwnd')
                    if not hwnd and os.name == 'nt':
                        native = getattr(win, 'native', None)
                        if native is not None:
                            hwnd = int(native.Handle.ToInt64())
                            hwnd_holder['hwnd'] = hwnd
                    if hwnd and os.name == 'nt':
                        if _win32_user32().IsIconic(hwnd):
                            win.restore()
                        _bring_hwnd_to_front(hwnd)
                    else:
                        win.restore()
                    if was_parked:
                        win.load_url(f'{base_url}/?desktop=1')
                except Exception as exc:
                    logger.warning('show_window failed: %s', exc)

        def open_in_external_browser(*_):
            webbrowser.open(base_url)

        def switch_to_tray_browser(*_):
            try:
                save_desktop_mode_preference(data_dir, config, 'tray_browser')
                spawn_mode_relaunch(data_dir, config, 'tray_browser')
            except Exception as exc:
                logger.warning('Switch to ultra-light tray mode failed: %s', exc)
            do_quit()

        def copy_gateway_url(*_):
            gateway = f'{base_url}/v1'
            if os.name == 'nt':
                subprocess.run(
                    ['clip'],
                    input=gateway.encode('utf-16le'),
                    check=False,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                )

        bridge = DesktopBridge(base_url, do_quit, window_holder)
        initial_dark = _windows_prefers_dark()
        window = webview.create_window(
            'AetherHub',
            url=f'{base_url}/?desktop=1',
            width=1260,
            height=820,
            min_size=(960, 640),
            background_color='#050505' if initial_dark else '#F4F4F5',
            text_select=True,
            js_api=bridge,
        )
        window_holder['win'] = window

        def _deferred_hide():
            if not quitting.is_set():
                try:
                    window.hide()
                except Exception as exc:
                    logger.warning('window.hide failed: %s', exc)
                if tray_suspend_sec > 0:
                    _cancel_park_timer()
                    t = threading.Timer(tray_suspend_sec, _park_hidden_webview)
                    t.daemon = True
                    with park_lock:
                        if not quitting.is_set() and park_state['hidden']:
                            park_state['timer'] = t
                            t.start()

        def on_closing():
            if quitting.is_set():
                return True
            with park_lock:
                park_state['hidden'] = True
            threading.Timer(0.05, _deferred_hide).start()
            return False

        def on_shown():
            _apply_win11_light_chrome(window, ico_path)
            if os.name == 'nt':
                try:
                    native = getattr(window, 'native', None)
                    if native is not None:
                        h = int(native.Handle.ToInt64())
                        hwnd_holder['hwnd'] = h
                        window_holder['hwnd'] = h
                except Exception:
                    pass

        window.events.closing += on_closing
        window.events.shown += on_shown

        def run_tray():
            quit_label = '退出 AetherHub' if owns_server else '关闭桌面窗口（保留后台服务）'
            tooltip = (
                'AetherHub · AI 算力中枢'
                if owns_server
                else 'AetherHub · 已附着后台服务（关闭窗口不停止 GPU）'
            )
            menu = pystray.Menu(
                pystray.MenuItem('打开 AetherHub', show_window, default=True),
                pystray.MenuItem('在系统浏览器中打开', open_in_external_browser),
                pystray.MenuItem(f'复制网关地址 ({base_url}/v1)', copy_gateway_url),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem('切换到极简托盘模式（省 ~250MB 内存）', switch_to_tray_browser),
                pystray.MenuItem(quit_label, do_quit),
            )
            icon = pystray.Icon('AetherHub', _make_tray_icon(64), tooltip, menu)
            tray_holder['icon'] = icon
            icon.run()

        def run_show_listener():
            if not show_event or os.name != 'nt':
                return
            k32 = _win32_kernel32()
            WAIT_OBJECT_0 = 0
            while not quitting.is_set():
                if k32.WaitForSingleObject(show_event, 500) == WAIT_OBJECT_0:
                    if not quitting.is_set():
                        show_window()

        def run_stop_listener():
            if not stop_event or os.name != 'nt':
                return
            k32 = _win32_kernel32()
            WAIT_OBJECT_0 = 0
            while not quitting.is_set():
                if k32.WaitForSingleObject(stop_event, 500) == WAIT_OBJECT_0:
                    do_quit()
                    return

        tray_thread = threading.Thread(target=run_tray, name='aetherhub-tray', daemon=True)
        tray_thread.start()
        if show_event:
            show_listener_thread = threading.Thread(
                target=run_show_listener, name='aetherhub-show-ipc', daemon=True
            )
            show_listener_thread.start()
        if stop_event:
            stop_listener_thread = threading.Thread(
                target=run_stop_listener, name='aetherhub-stop-ipc', daemon=True
            )
            stop_listener_thread.start()

        try:
            storage_dir = data_dir / 'private/webview2-data'
            storage_dir.mkdir(parents=True, exist_ok=True)
            from compute import builtin_browser
            builtin_browser.register_host(subwindow_host, config=config)
            webview.start(
                gui='edgechromium' if os.name == 'nt' else None,
                icon=str(ico_path),
                private_mode=False,
                storage_path=str(storage_dir),
                debug=os.environ.get('AETHERHUB_DEVTOOLS') == '1',
            )
        finally:
            do_quit()
            for listener in (show_listener_thread, stop_listener_thread):
                if listener is not None and listener.is_alive():
                    listener.join(timeout=2)
        return 0
    finally:
        _shutdown_owned_runtime()
        _close_ipc_handles()
        _close_desktop_log(logger, data_dir)


def _cleanup_managed_local_children(config, logger=None):
    """Best-effort teardown of locally spawned llama-server processes on explicit desktop quit."""
    base = Path(config.get('workbench_root', ROOT)) / 'private'
    runtime_dirs = [base / 'local-runtimes', base / 'local-runtime']
    try:
        from compute import local as compute_local
    except Exception:
        return
    for runtime_dir in runtime_dirs:
        if not runtime_dir.is_dir():
            continue
        for rec_file in runtime_dir.glob('*.json'):
            try:
                data = json.loads(rec_file.read_text(encoding='utf8'))
                if isinstance(data, dict) and data.get('pid'):
                    compute_local.stop_local_service(
                        config,
                        data.get('identity') or rec_file.stem,
                        {'local_mode': 'llama-server', 'runtime_record': str(rec_file)},
                        lambda *_: None,
                        threading.Event(),
                    )
            except Exception as exc:
                if logger is not None:
                    logger.warning('cleanup local child %s failed: %s', rec_file.name, exc)


def _server_pid_path(root=ROOT):
    return Path(root) / 'private/server.pid'


def _server_meta_path(root=ROOT):
    return Path(root) / 'private/server-meta.json'


def _write_server_pid(root=ROOT):
    path = _server_pid_path(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(os.getpid()), encoding='utf8')
    except OSError:
        pass


def _read_server_pid(root=ROOT) -> int | None:
    path = _server_pid_path(root)
    if not path.is_file():
        return None
    try:
        raw = path.read_text(encoding='utf8').strip()
        pid = int(raw)
        return pid if pid > 1 else None
    except (OSError, ValueError):
        return None


def _clear_server_pid(root=ROOT, *, force: bool = False):
    path = _server_pid_path(root)
    try:
        if path.is_file() and (force or path.read_text(encoding='utf8').strip() == str(os.getpid())):
            path.unlink(missing_ok=True)
    except OSError:
        pass


def _write_server_meta(root, config, mode: str):
    path = _server_meta_path(root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'pid': os.getpid(),
            'mode': str(mode or 'headless'),
            'version': aetherhub_paths.APP_VERSION,
            'host': str((config or {}).get('host') or '127.0.0.1'),
            'port': int((config or {}).get('port') or 18090),
            'started_at': round(time.time(), 2),
        }
        tmp = path.with_name(path.name + '.tmp')
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf8')
        tmp.replace(path)
    except OSError:
        pass


def _read_server_meta(root=ROOT) -> dict:
    path = _server_meta_path(root)
    try:
        if path.is_file():
            data = json.loads(path.read_text(encoding='utf8'))
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    return {}


def _clear_server_meta(root=ROOT, *, force: bool = False):
    path = _server_meta_path(root)
    try:
        if path.is_file():
            if force:
                path.unlink(missing_ok=True)
                return
            data = json.loads(path.read_text(encoding='utf8'))
            if isinstance(data, dict) and data.get('pid') == os.getpid():
                path.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _cmdline_is_aetherhub_server(cmdline: list[str] | tuple[str, ...]) -> bool:
    """Return True strictly when a process command line belongs to an AetherHub server/desktop process."""
    tokens = [str(t or '').strip() for t in (cmdline or []) if str(t or '').strip()]
    if not tokens:
        return False
    low_tokens = [t.replace('\\', '/').lower() for t in tokens]
    # Never treat MCP stdio adapters as the HTTP server daemon.
    if any(tok.rsplit('/', 1)[-1] in {'mcp_server.py', 'aetherhub-mcp', 'aetherhub-mcp.exe'} for tok in low_tokens):
        return False
    exe_name = low_tokens[0].rsplit('/', 1)[-1]
    if exe_name in {'aetherhub', 'aetherhub.exe', 'aetherhub-script.py'}:
        return True
    is_runner = (
        exe_name.startswith(('python', 'pypy'))
        or exe_name in {'uv', 'uv.exe', 'uvx', 'uvx.exe'}
    )
    if not is_runner:
        return False
    for idx, tok in enumerate(low_tokens[1:], start=1):
        base = tok.rsplit('/', 1)[-1]
        if base in {'desktop.py', 'aetherhub', 'aetherhub.exe', 'aetherhub-script.py'}:
            return True
        if tok == '-m' and idx + 1 < len(low_tokens) and low_tokens[idx + 1] in {'desktop', 'aetherhub', 'aetherhub.desktop'}:
            return True
    return False


def _verify_aetherhub_pid(pid: int | None, *, expected_data_dir: Path | None = None) -> tuple[bool, str]:
    """Verify via psutil that PID is alive and its command line genuinely belongs to AetherHub."""
    if not isinstance(pid, int) or pid <= 1:
        return False, 'invalid_pid'
    import psutil
    try:
        proc = psutil.Process(pid)
        if proc.status() == psutil.STATUS_ZOMBIE:
            return False, 'not_running'
        cmdline = proc.cmdline()
        name = proc.name()
    except psutil.NoSuchProcess:
        return False, 'not_running'
    except psutil.ZombieProcess:
        return False, 'not_running'
    except psutil.AccessDenied:
        return False, 'access_denied'
    except psutil.Error as exc:
        return False, f'psutil_error:{exc}'

    if not _cmdline_is_aetherhub_server(cmdline):
        return False, f'unrelated_process:{name or "unknown"}'

    if expected_data_dir is not None:
        exp_resolved = Path(expected_data_dir).resolve()
        for idx, tok in enumerate(cmdline):
            home_arg = None
            if tok == '--home' and idx + 1 < len(cmdline):
                home_arg = cmdline[idx + 1]
            elif tok.startswith('--home='):
                home_arg = tok.split('=', 1)[1]
            if home_arg:
                try:
                    if Path(home_arg).expanduser().resolve() != exp_resolved:
                        return False, 'different_data_root'
                except OSError:
                    pass
    return True, 'ok'


def _is_headless_daemon_target(server_meta: dict | None, pid: int | None, data_dir: Path) -> bool:
    """Return True when the existing AetherHub instance is a headless daemon (safe takeover candidate when idle)."""
    meta = server_meta if isinstance(server_meta, dict) else {}
    mode = str(meta.get('mode') or '').strip().lower()
    if mode == 'headless':
        return True
    if mode in {'desktop', 'browser'}:
        return False
    # Fallback for older daemons written before server-meta.json existed: inspect verified PID cmdline.
    if not isinstance(pid, int) or pid <= 1:
        return False
    desktop_meta = _read_instance_meta(data_dir)
    if desktop_meta.get('pid') == pid:
        return False
    ok, _ = _verify_aetherhub_pid(pid, expected_data_dir=data_dir)
    if not ok:
        return False
    import psutil
    try:
        cmdline = [str(t or '').strip().lower() for t in psutil.Process(pid).cmdline()]
    except psutil.Error:
        return False
    return any(tok in {'serve', '--headless', '--no-open'} for tok in cmdline)


def _installation_fingerprint(data_dir) -> str:
    return hashlib.sha256(str(Path(data_dir).resolve()).casefold().encode()).hexdigest()[:20]


def _effective_shutdown_configs(config, meta: dict | None, data_dir: Path) -> list[dict]:
    """Build ordered candidate configs for loopback shutdown, preferring runtime host/port in server-meta.json."""
    base_cfg = dict(config) if isinstance(config, dict) else {}
    base_cfg.setdefault('host', '127.0.0.1')
    base_cfg.setdefault('workbench_root', str(data_dir))
    candidates: list[dict] = []
    seen: set[tuple[str, int]] = set()

    def _add(host_val, port_val):
        try:
            p = int(port_val)
        except (TypeError, ValueError):
            return
        if not (1 <= p <= 65535):
            return
        h = '127.0.0.1' if host_val in {'0.0.0.0', '::', '', None} else str(host_val).strip()
        key = (h.lower(), p)
        if key in seen:
            return
        seen.add(key)
        c = dict(base_cfg)
        c['host'] = h
        c['port'] = p
        candidates.append(c)

    if isinstance(meta, dict) and meta.get('port'):
        _add(meta.get('host') or base_cfg.get('host'), meta.get('port'))
    if base_cfg.get('port'):
        _add(base_cfg.get('host'), base_cfg.get('port'))
    if not candidates:
        _add(base_cfg.get('host'), 18090)
    return candidates


def _try_http_graceful_shutdown(config, data_dir) -> bool:
    """Attempt loopback graceful shutdown endpoint ONLY when installation fingerprint matches data_dir."""
    if not isinstance(config, dict):
        return False
    resolved_root = Path(data_dir or config.get('workbench_root') or ROOT)
    expected_installation = _installation_fingerprint(resolved_root)
    host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else str(config.get('host') or '127.0.0.1')
    port = int(config.get('port') or 18090)
    base = f'http://{host}:{port}'
    headers = {'Origin': base}
    tok = _read_admin_token(config, resolved_root)
    if tok:
        headers['X-AetherHub-Admin-Token'] = tok
    try:
        with requests.Session() as s:
            s.trust_env = False
            st = s.get(f'{base}/api/state', headers=headers, timeout=2.0)
            if not st.ok:
                return False
            state_data = st.json()
            if not isinstance(state_data, dict):
                return False
            if state_data.get('app') not in {'aetherhub', 'personal-ai-workbench'}:
                return False
            if state_data.get('installation') != expected_installation:
                return False
            csrf = str(state_data.get('csrf') or '').strip()
            if csrf:
                headers['X-Workbench-Token'] = csrf
            resp = s.post(f'{base}/api/internal/shutdown', json={}, headers=headers, timeout=2.5)
            return bool(resp.ok)
    except (requests.RequestException, ValueError):
        return False


def _wait_pid_exit(pid: int, timeout: float = 8.0) -> bool:
    import psutil
    deadline = time.monotonic() + max(0.2, float(timeout))
    while time.monotonic() < deadline:
        try:
            proc = psutil.Process(pid)
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                return True
        except (psutil.NoSuchProcess, psutil.ZombieProcess):
            return True
        except psutil.Error:
            return False
        time.sleep(0.15)
    try:
        proc = psutil.Process(pid)
        return (not proc.is_running()) or proc.status() == psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        return True
    except psutil.Error:
        return False


def _request_graceful_stop(
    config,
    data_dir,
    *,
    pid: int | None = None,
    timeout: float = 8.0,
    allow_force_fallback: bool = True,
) -> dict:
    """Verify target PID belongs to AetherHub and stop it gracefully (HTTP -> Stop Event / SIGTERM -> optional fallback)."""
    root = Path(data_dir)
    meta = _read_server_meta(root)
    target_pid = pid if isinstance(pid, int) else (meta.get('pid') if isinstance(meta.get('pid'), int) else _read_server_pid(root))
    if target_pid is not None:
        ok_pid, reason = _verify_aetherhub_pid(target_pid, expected_data_dir=root)
        if reason == 'not_running':
            _clear_server_pid(root, force=True)
            _clear_server_meta(root, force=True)
            return {'ok': True, 'stopped': True, 'method': 'already_stopped', 'pid': target_pid}
        if not ok_pid:
            _clear_server_pid(root, force=True)
            _clear_server_meta(root, force=True)
            return {'ok': False, 'stopped': False, 'refused': True, 'pid': target_pid, 'reason': reason}

    # 1) Prefer loopback graceful shutdown endpoint (trying runtime host/port from server-meta.json first,
    #    and strictly verifying installation fingerprint before issuing shutdown).
    for candidate_cfg in _effective_shutdown_configs(config, meta, root):
        if _try_http_graceful_shutdown(candidate_cfg, root):
            if target_pid is None or _wait_pid_exit(target_pid, timeout=timeout):
                _clear_server_pid(root, force=True)
                _clear_server_meta(root, force=True)
                return {'ok': True, 'stopped': True, 'method': 'http_shutdown', 'pid': target_pid}
            break

    # 2) On Windows, signal our named Stop Event so server.stop() and local GPU cleanup execute cleanly.
    if os.name == 'nt' and _signal_existing_stop(root):
        if target_pid is None or _wait_pid_exit(target_pid, timeout=timeout):
            _clear_server_pid(root, force=True)
            _clear_server_meta(root, force=True)
            return {'ok': True, 'stopped': True, 'method': 'win32_stop_event', 'pid': target_pid}

    if target_pid is None:
        return {'ok': False, 'stopped': False, 'method': 'none', 'pid': None, 'reason': 'no_pid'}

    # 3) On POSIX, send SIGTERM to the verified AetherHub PID (triggers graceful _handle_sigterm).
    if os.name != 'nt':
        try:
            os.kill(target_pid, signal.SIGTERM)
        except ProcessLookupError:
            _clear_server_pid(root, force=True)
            _clear_server_meta(root, force=True)
            return {'ok': True, 'stopped': True, 'method': 'already_stopped', 'pid': target_pid}
        except OSError as exc:
            return {'ok': False, 'stopped': False, 'method': 'sigterm', 'pid': target_pid, 'reason': str(exc)}
        if _wait_pid_exit(target_pid, timeout=timeout):
            _clear_server_pid(root, force=True)
            _clear_server_meta(root, force=True)
            return {'ok': True, 'stopped': True, 'method': 'sigterm', 'pid': target_pid}

    # 4) Last resort fallback after graceful timeout: re-verify PID identity before terminating.
    if not allow_force_fallback:
        return {'ok': False, 'stopped': False, 'method': 'graceful_timeout', 'pid': target_pid, 'reason': 'graceful_timeout'}

    ok_again, reason_again = _verify_aetherhub_pid(target_pid, expected_data_dir=root)
    if reason_again == 'not_running':
        _clear_server_pid(root, force=True)
        _clear_server_meta(root, force=True)
        return {'ok': True, 'stopped': True, 'method': 'already_stopped', 'pid': target_pid}
    if not ok_again:
        return {'ok': False, 'stopped': False, 'refused': True, 'pid': target_pid, 'reason': reason_again}

    import psutil
    try:
        proc = psutil.Process(target_pid)
        proc.terminate()
        if not _wait_pid_exit(target_pid, timeout=3.0):
            proc.kill()
            _wait_pid_exit(target_pid, timeout=2.0)
    except (psutil.NoSuchProcess, psutil.ZombieProcess):
        pass
    except psutil.Error as exc:
        return {'ok': False, 'stopped': False, 'method': 'terminate_fallback', 'pid': target_pid, 'reason': str(exc)}

    exited = _wait_pid_exit(target_pid, timeout=1.0)
    if exited:
        _clear_server_pid(root, force=True)
        _clear_server_meta(root, force=True)
    return {'ok': exited, 'stopped': exited, 'method': 'terminate_fallback', 'pid': target_pid}


def _read_admin_token(config, data_dir):
    tok = str((config or {}).get('admin_token') or os.environ.get('AETHERHUB_ADMIN_TOKEN') or '').strip()
    if not tok and (Path(data_dir) / 'private/admin-token').is_file():
        tok = (Path(data_dir) / 'private/admin-token').read_text(encoding='utf8').strip()
    return tok


def _cli_status(config, data_dir=ROOT):
    host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
    port = int(config.get('port', 18090))
    url = f'http://{host}:{port}/api/state'
    headers = {}
    tok = _read_admin_token(config, data_dir)
    if tok:
        headers['X-AetherHub-Admin-Token'] = tok
    try:
        s = requests.Session()
        s.trust_env = False
        r = s.get(url, headers=headers, timeout=3.0)
        if r.ok:
            data = r.json()
            gw = data.get('gateway') or {}
            models = [m.get('model') for m in (gw.get('models') or []) if m.get('model')]
            print(json.dumps({
                'running': True,
                'version': data.get('app_version') or aetherhub_paths.APP_VERSION,
                'data_root': data.get('data_root') or str(data_dir),
                'url': f'http://{host}:{port}',
                'gateway': f'http://{host}:{port}/v1',
                'active_models': models,
                'platform': sys.platform,
            }, ensure_ascii=False, indent=2))
            return 0
        print(f'AetherHub responded HTTP {r.status_code} at http://{host}:{port}', file=sys.stderr)
        return 1
    except requests.RequestException:
        print(f'AetherHub is not running on http://{host}:{port}', file=sys.stderr)
        return 1


def _cli_stop(root=ROOT, config=None):
    root_path = Path(root)
    pid_path = _server_pid_path(root_path)
    meta = _read_server_meta(root_path)
    if config is None:
        cfg_file = root_path / 'config.json'
        if cfg_file.is_file():
            try:
                cfg = json.loads(cfg_file.read_text(encoding='utf8'))
            except (OSError, ValueError):
                cfg = {}
        else:
            cfg = {}
    else:
        cfg = dict(config)
    cfg.setdefault('host', '127.0.0.1')
    cfg.setdefault('workbench_root', str(root_path))
    if isinstance(meta.get('port'), int) and 1 <= meta['port'] <= 65535:
        cfg['port'] = meta['port']
        if meta.get('host'):
            cfg['host'] = str(meta['host']).strip()
    else:
        cfg.setdefault('port', 18090)

    if not pid_path.is_file() and not meta:
        if _probe_existing_aetherhub(cfg, data_dir=root_path) is None:
            print('No managed AetherHub background PID file found.')
            return 0
    pid_val = _read_server_pid(root_path)
    if pid_val is None and pid_path.is_file():
        pid_path.unlink(missing_ok=True)
        if not meta:
            print('Removed corrupt AetherHub PID file.')
            return 0

    res = _request_graceful_stop(cfg, root_path, pid=pid_val, timeout=8.0, allow_force_fallback=True)
    if res.get('refused'):
        print(
            f"Refused to stop PID {res.get('pid')}: process does not match AetherHub ({res.get('reason')}); stale PID file removed.",
            file=sys.stderr,
        )
        return 1
    if res.get('stopped'):
        method = res.get('method')
        if method == 'already_stopped':
            print(f"AetherHub PID {res.get('pid')} is already stopped.")
        else:
            print(f"Stopped AetherHub PID {res.get('pid')} cleanly ({method}).")
        return 0
    print(f"Failed to stop AetherHub PID {res.get('pid')}: {res.get('reason') or res.get('method')}", file=sys.stderr)
    return 1


def _cli_login(config, provider, *, cookie_stdin=False, cookie_file='', data_dir=ROOT):
    raw_cookie = ''
    if cookie_file:
        raw_cookie = Path(cookie_file).read_text(encoding='utf8').strip()
    elif cookie_stdin:
        raw_cookie = sys.stdin.read().strip()
    else:
        print('Provide --cookie-stdin or --cookie-file <path> to import credentials without exposing them in argv.', file=sys.stderr)
        return 2
    if provider == 'modelscope':
        from compute import modelscope as compute_modelscope
        res = compute_modelscope.import_modelscope_cookie_header(config, raw_cookie)
        print(json.dumps({'ok': True, 'provider': 'modelscope', 'storage': res.get('storage'), 'message': res.get('message')}, ensure_ascii=False))
        return 0
    if provider == 'radeon':
        from compute import radeon as compute_radeon
        res = compute_radeon.import_radeon_cookie_header(config, raw_cookie, root=data_dir)
        print(json.dumps({'ok': True, 'provider': 'radeon', 'storage': res.get('storage'), 'message': res.get('message')}, ensure_ascii=False))
        return 0
    print(f'Unsupported headless cookie login provider: {provider}', file=sys.stderr)
    return 2


def _cli_doctor(config, data_dir, *, as_json=False):
    import shutil
    from compute import radeon_rcc, update_check as compute_update_check
    from compute.modelscope import secret_store

    asset_dir = aetherhub_paths.asset_root(ROOT)
    web_root = aetherhub_paths.web_dir(ROOT)
    manifest_file = aetherhub_paths.asset_path('model-manifests.json', code_root=ROOT)
    data_path = Path(data_dir)
    writable = False
    try:
        data_path.mkdir(parents=True, exist_ok=True)
        probe_file = data_path / '.doctor_probe'
        probe_file.write_text('ok', encoding='utf8')
        probe_file.unlink(missing_ok=True)
        writable = True
    except OSError:
        writable = False

    host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
    port = int(config.get('port', 18090))
    server_running = False
    try:
        s = requests.Session()
        s.trust_env = False
        r = s.get(f'http://{host}:{port}/api/auth/status', timeout=2.0)
        server_running = r.ok
    except requests.RequestException:
        server_running = False

    from compute import kaggle as compute_kaggle, modelscope as compute_ms
    radeon_rcc_ok = radeon_rcc.has_rcc_credential(config, root=data_path)
    radeon_cookie_ok = secret_store(config, 'radeon').path.is_file()
    ms_token_ok = compute_ms.has_modelscope_access_token(config, root=data_path)
    ms_image_cookie = Path(config.get('image_root') or (data_path / 'private/modelscope-image')) / 'private/modelscope-login.dpapi.json'
    ms_cookie_ok = ms_image_cookie.is_file() or secret_store(config, 'modelscope').path.is_file()
    kaggle_st = compute_kaggle.kaggle_auth_status(config, root=data_path)
    if kaggle_st.get('configured'):
        kaggle_label = 'expired' if kaggle_st.get('expired') else 'configured'
    else:
        kaggle_label = 'unconfigured'
    colab_dir = Path.home() / '.config' / 'colab-cli'
    colab_tokens = sorted(p.name for p in colab_dir.glob('token*.json')) if colab_dir.is_dir() else []

    try:
        import webview  # noqa: F401
        has_desktop_gui = True
    except ImportError:
        has_desktop_gui = False

    update_info = compute_update_check.cached_update_status(data_path, config=config)

    report = {
        'ok': bool((web_root / 'index.html').is_file() and manifest_file.is_file() and writable),
        'version': aetherhub_paths.APP_VERSION,
        'update': update_info,
        'python': sys.version.split()[0],
        'platform': sys.platform,
        'install_mode': 'wheel/site-packages' if aetherhub_paths.is_site_packages_install(ROOT) else 'repo/portable',
        'asset_root': str(asset_dir),
        'web_ui_ready': (web_root / 'index.html').is_file(),
        'catalog_ready': manifest_file.is_file(),
        'data_root': str(data_path),
        'data_writable': writable,
        'desktop_gui_extras': has_desktop_gui,
        'server': {'url': f'http://{host}:{port}', 'gateway': f'http://{host}:{port}/v1', 'running': server_running},
        'local_tools': {
            'nvidia_smi': bool(shutil.which('nvidia-smi')),
            'ollama': bool(shutil.which('ollama')),
            'ssh': bool(shutil.which('ssh')),
        },
        'auth': {
            'radeon': 'rcc' if radeon_rcc_ok else ('cookie' if radeon_cookie_ok else 'unconfigured'),
            'modelscope': 'token (auto-refresh)' if ms_token_ok else ('cookie' if ms_cookie_ok else 'unconfigured'),
            'colab': f'{len(colab_tokens)} account(s)' if colab_tokens else 'unconfigured',
            'kaggle': kaggle_label,
        },
        'mcp_config': {
            'mcpServers': {
                'aetherhub': {
                    'command': 'aetherhub-mcp',
                    'env': {'AETHERHUB_URL': f'http://{host}:{port}'},
                }
            }
        },
    }
    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report['ok'] else 1

    print(f"AetherHub v{report['version']} Doctor ({report['install_mode']}, Python {report['python']})")
    print(f"  Assets : {report['asset_root']} (web={'OK' if report['web_ui_ready'] else 'MISSING'}, catalog={'OK' if report['catalog_ready'] else 'MISSING'})")
    print(f"  Data   : {report['data_root']} ({'writable' if writable else 'NOT WRITABLE'})")
    print(f"  Server : {report['server']['url']} ({'RUNNING' if server_running else 'stopped'}) | Gateway: {report['server']['gateway']}")
    if update_info.get('update_available'):
        print(f"  Update : v{update_info['latest_version']} available (current v{report['version']}). {update_info.get('upgrade_note') or ''}")
    elif update_info.get('latest_version'):
        print(f"  Update : up to date (v{report['version']}, install={update_info.get('install_mode')})")
    else:
        print(f"  Update : v{report['version']} (install={update_info.get('install_mode')}; run 'aetherhub upgrade --check' to query latest)")
    print(f"  Desktop: {'native pywebview available' if has_desktop_gui else 'browser/headless mode (install aetherhub[desktop] for native shell)'}")
    print('  Auth   :')
    print(f"    - Radeon Cloud : {report['auth']['radeon']}  (recommended headless: aetherhub auth radeon)")
    print(f"    - ModelScope   : {report['auth']['modelscope']}  (recommended: aetherhub auth modelscope --token-stdin)")
    print(f"    - Google Colab : {report['auth']['colab']}  (headless: aetherhub auth colab --start)")
    print(f"    - Kaggle       : {report['auth']['kaggle']}  (headless OAuth: aetherhub auth kaggle --start)")
    print('  MCP snippet (Claude Code / Cursor / Codex / Meta Muse):')
    print(json.dumps(report['mcp_config'], ensure_ascii=False, indent=2))
    return 0 if report['ok'] else 1


def _cli_auth(config, target, args, data_dir):
    from compute import auth_concierge, auth_sync, modelscope as compute_ms, radeon_rcc, remote_browser_auth

    provider = (target or '').strip().lower()

    if provider in {'', 'discover', 'all'}:
        res = auth_concierge.discover_providers(config, root=data_dir, auto_refresh_modelscope=True)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    # ModelScope official AccessToken login (PRIMARY path: zero browser, zero slider, zero tunnel, auto-refresh!)
    if provider == 'modelscope' and not any((
        args.web, args.qr, args.setup, args.status, args.stop,
        args.refresh, args.click, args.drag, args.type_text, args.press_key,
    )):
        tok = ''
        if args.token_file:
            raw_tf = Path(args.token_file).read_text(encoding='utf8').strip()
            if raw_tf.startswith('{'):
                parsed_tf = json.loads(raw_tf)
                if isinstance(parsed_tf, dict):
                    for k in ('token', 'access_token', 'AccessToken', 'modelscope_token'):
                        if parsed_tf.get(k):
                            tok = str(parsed_tf[k]).strip()
                            break
            else:
                tok = raw_tf
        elif args.token_stdin:
            tok = sys.stdin.read().strip()
        elif args.token:
            tok = str(args.token).strip()
        else:
            tok = compute_ms.load_modelscope_access_token(config, root=data_dir)

        if not tok:
            print(
                'ModelScope 推荐使用官方访问令牌登录（免 F12 / 免滑块 / 免隧道 / 过期自动续登）：\n'
                '  1. 打开 https://modelscope.cn/my/access/token 复制访问令牌\n'
                '  2. 执行：echo "<TOKEN>" | aetherhub auth modelscope --token-stdin\n'
                '  （或使用 --token-file <path> / 环境变量 MODELSCOPE_API_TOKEN；备用远程登录窗：--web --tunnel --start）',
                file=sys.stderr,
            )
            return 2
        res = compute_ms.login_modelscope_with_token(config, tok, save_token=True, root=data_dir)
        print(json.dumps({'ok': True, **res}, ensure_ascii=False, indent=2))
        return 0

    # Remote browser / Zero-tunnel QR login fallback (Playwright Chromium)
    is_radeon_remote_browser = provider == 'radeon' and (
        args.web or args.qr or args.setup or args.refresh or args.click or args.drag or args.type_text or args.press_key
    )
    if provider == 'modelscope' or is_radeon_remote_browser:
        if args.setup:
            py = remote_browser_auth.ensure_playwright_runtime(
                config,
                root=data_dir,
                progress_cb=lambda m: print(f'[web-auth] {m}', file=sys.stderr, flush=True),
            )
            print(json.dumps({'ok': True, 'provider': provider, 'playwright_python': str(py)}, ensure_ascii=False, indent=2))
            return 0
        if args.stop:
            res = remote_browser_auth.stop_remote_auth_session(config, root=data_dir)
            print(json.dumps({'ok': True, 'provider': provider, **res}, ensure_ascii=False, indent=2))
            return 0
        if args.status:
            if provider == 'modelscope' and not (args.web or args.qr):
                has_tok = compute_ms.has_modelscope_access_token(config, root=data_dir)
                ms_cookie_file = Path(config.get('image_root') or (data_dir / 'private/modelscope-image')) / 'private/modelscope-login.dpapi.json'
                has_cookie = ms_cookie_file.is_file()
                rb = remote_browser_auth.read_remote_auth_status(config, root=data_dir, provider='modelscope')
                if rb.get('status') in {'waiting', 'starting'}:
                    print(json.dumps({'ok': bool(rb.get('authenticated')), **rb}, ensure_ascii=False, indent=2))
                    return 0
                if has_tok or has_cookie:
                    out = {
                        'ok': True,
                        'authenticated': True,
                        'provider': 'modelscope',
                        'auth_mode': 'token' if has_tok else 'cookie',
                        'status': 'authorized',
                    }
                    print(json.dumps(out, ensure_ascii=False, indent=2))
                    return 0
                print(json.dumps({'ok': bool(rb.get('authenticated')), **rb}, ensure_ascii=False, indent=2))
                return 0 if rb.get('authenticated') or rb.get('status') in {'waiting', 'starting', 'idle'} else 1
            res = remote_browser_auth.read_remote_auth_status(config, root=data_dir, provider=provider)
            print(json.dumps({'ok': bool(res.get('authenticated')), **res}, ensure_ascii=False, indent=2))
            return 0 if res.get('authenticated') or res.get('status') in {'waiting', 'starting', 'idle'} else 1
        if args.refresh:
            res = remote_browser_auth.send_remote_auth_action(config, 'refresh', root=data_dir)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get('ok') else 1
        if args.click:
            parts = [p.strip() for p in str(args.click).split(',')]
            if len(parts) != 2:
                print('Usage: --click X,Y (e.g. --click 640,360)', file=sys.stderr)
                return 2
            res = remote_browser_auth.send_remote_auth_action(config, 'click', x=float(parts[0]), y=float(parts[1]), root=data_dir)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get('ok') else 1
        if args.drag:
            parts = [p.strip() for p in str(args.drag).split(',')]
            if len(parts) != 4:
                print('Usage: --drag X1,Y1,X2,Y2 (e.g. --drag 420,460,680,460)', file=sys.stderr)
                return 2
            res = remote_browser_auth.send_remote_auth_action(
                config, 'drag', x=float(parts[0]), y=float(parts[1]), x2=float(parts[2]), y2=float(parts[3]), root=data_dir,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get('ok') else 1
        if args.type_text:
            res = remote_browser_auth.send_remote_auth_action(config, 'type', text=args.type_text, root=data_dir)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get('ok') else 1
        if args.press_key:
            res = remote_browser_auth.send_remote_auth_action(config, 'key', key=args.press_key, root=data_dir)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get('ok') else 1

        run_mode = 'qr' if (args.qr or not args.web) else 'web'
        use_tunnel = False if run_mode == 'qr' else (bool(args.tunnel) or (not args.no_tunnel))
        ttl_sec = int(args.ttl or remote_browser_auth.DEFAULT_TTL_SEC)
        if args.start:
            res = remote_browser_auth.start_remote_auth_daemon(
                config,
                provider,
                mode=run_mode,
                use_tunnel=use_tunnel,
                ttl_sec=ttl_sec,
                root=data_dir,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0 if res.get('ok') else 1
        # Interactive foreground mode: start daemon and print link or QR path immediately, wait until completed/expired
        started = remote_browser_auth.start_remote_auth_daemon(
            config,
            provider,
            mode=run_mode,
            use_tunnel=use_tunnel,
            ttl_sec=ttl_sec,
            root=data_dir,
        )
        if run_mode == 'qr':
            print(f'\n=== {provider} 零隧道扫码登录 (免公网隧道 · 登完自动销毁) ===', flush=True)
            print(f'二维码截图：{started.get("qr_image")}\n整页截图：{started.get("page_image")}\n', flush=True)
        else:
            print(f'\n=== {provider} 一次性安全远程登录窗 (免 F12 · 登完自动销毁) ===', flush=True)
            print(f'请在任意浏览器打开链接完成登录：\n  {started.get("login_url")}\n', flush=True)
        deadline = time.time() + ttl_sec + 5
        try:
            while time.time() < deadline:
                st = remote_browser_auth.read_remote_auth_status(config, root=data_dir)
                if st.get('status') in {'authorized', 'expired', 'cancelled', 'failed'}:
                    print(json.dumps({'ok': st.get('status') == 'authorized', **st}, ensure_ascii=False, indent=2))
                    return 0 if st.get('status') == 'authorized' else 1
                time.sleep(1.5)
        except KeyboardInterrupt:
            remote_browser_auth.stop_remote_auth_session(config, root=data_dir)
            return 130
        return 1

    if provider == 'radeon':
        if args.stop:
            res = remote_browser_auth.stop_remote_auth_session(config, root=data_dir)
            print(json.dumps({'ok': True, 'provider': 'radeon', **res}, ensure_ascii=False, indent=2))
            return 0
        if args.status:
            if radeon_rcc.has_rcc_credential(config, root=data_dir):
                probe = radeon_rcc.rcc_probe_account_and_instance(config, root=data_dir)
                out = {
                    'ok': bool(probe.get('authenticated')),
                    'provider': 'radeon',
                    'auth_mode': 'rcc',
                    'status': 'authorized' if probe.get('authenticated') else str(probe.get('reason') or 'expired'),
                    **probe,
                }
                print(json.dumps(out, ensure_ascii=False, indent=2))
                return 0 if out['ok'] else 1
            from compute import radeon as compute_radeon
            login_state, st_data, _ = compute_radeon.radeon_status_with_refresh(
                config, allow_browser_fallback=False, root=data_dir,
            )
            out = {
                'ok': login_state == 'ready',
                'authenticated': login_state == 'ready',
                'provider': 'radeon',
                'auth_mode': 'cookie' if login_state != 'unconfigured' else 'unconfigured',
                'status': 'authorized' if login_state == 'ready' else login_state,
                'instance': st_data if isinstance(st_data, dict) else {},
            }
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if out['ok'] else 1
        if args.logout:
            res = radeon_rcc.rcc_logout(config, root=data_dir)
            print(json.dumps({'ok': True, 'provider': 'radeon', **res}, ensure_ascii=False, indent=2))
            return 0
        if args.start:
            res = radeon_rcc.start_rcc_auth(config, site=args.site or 'china', root=data_dir)
            print(json.dumps({'ok': True, 'provider': 'radeon', **res}, ensure_ascii=False, indent=2))
            return 0
        if args.poll:
            res = radeon_rcc.poll_rcc_auth(config, transaction_id=args.poll, root=data_dir)
            print(json.dumps({'ok': bool(res.get('authenticated')), 'provider': 'radeon', **res}, ensure_ascii=False, indent=2))
            return 0 if res.get('authenticated') or res.get('status') == 'pending' else 1
        no_display = os.name != 'nt' and sys.platform != 'darwin' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
        should_open = (not args.no_open) and (not args.headless) and (not no_display)
        def _show_url(url, info):
            print('\n=== Radeon Cloud 官方链接授权 (RCC · 免 Cookie) ===', flush=True)
            print(f'请在任意设备浏览器打开以下一次性授权链接：\n  {url}\n', flush=True)
            print('确认授权后本终端将自动保存隔离令牌并继续…', flush=True)
        res = radeon_rcc.authenticate_rcc_blocking(
            config,
            site=args.site or 'china',
            open_browser=should_open,
            on_url=_show_url,
            root=data_dir,
        )
        print(json.dumps({'ok': True, 'provider': 'radeon', **{k: v for k, v in res.items() if k != 'access_token'}}, ensure_ascii=False, indent=2))
        return 0

    if provider == 'colab':
        if args.code:
            res = auth_sync.finish_colab_headless_oauth(
                config,
                args.code,
                root=data_dir,
            )
            print(json.dumps({'ok': True, 'provider': 'colab', **res}, ensure_ascii=False, indent=2))
            return 0
        res = auth_sync.start_colab_headless_oauth(
            config,
            account_label=args.account or 'account1',
            root=data_dir,
        )
        print(json.dumps({'ok': True, 'provider': 'colab', **res}, ensure_ascii=False, indent=2))
        return 0

    if provider == 'kaggle':
        if args.code:
            res = auth_sync.finish_kaggle_headless_oauth(config, args.code, root=data_dir)
            print(json.dumps({'ok': True, 'provider': 'kaggle', **res}, ensure_ascii=False, indent=2))
            return 0
        if args.start or (not args.username and not args.key_file and not args.key_stdin):
            res = auth_sync.start_kaggle_headless_oauth(config, root=data_dir)
            print(json.dumps({'ok': True, 'provider': 'kaggle', **res}, ensure_ascii=False, indent=2))
            return 0
        username = str(args.username or '').strip()
        key = ''
        if args.key_file:
            raw_kf = Path(args.key_file).read_text(encoding='utf8').strip()
            try:
                parsed_kf = json.loads(raw_kf)
                if isinstance(parsed_kf, dict) and parsed_kf.get('key'):
                    username = username or str(parsed_kf.get('username') or '').strip()
                    key = str(parsed_kf['key']).strip()
                else:
                    key = raw_kf
            except ValueError:
                key = raw_kf
        elif args.key_stdin:
            raw_ks = sys.stdin.read().strip()
            try:
                parsed_ks = json.loads(raw_ks)
                if isinstance(parsed_ks, dict) and parsed_ks.get('key'):
                    username = username or str(parsed_ks.get('username') or '').strip()
                    key = str(parsed_ks['key']).strip()
                else:
                    key = raw_ks
            except ValueError:
                key = raw_ks
        if not username or not key:
            print('Usage: aetherhub auth kaggle --start (official OAuth) OR --key-file kaggle.json OR --username <user> --key-stdin', file=sys.stderr)
            return 2
        res = auth_sync.configure_kaggle_headless(username=username, api_key=key)
        print(json.dumps({'ok': True, 'provider': 'kaggle', **res}, ensure_ascii=False, indent=2))
        return 0

    print('Usage: aetherhub auth <modelscope|radeon|colab|kaggle> [options]', file=sys.stderr)
    return 2


def _cli_pair(config, args, data_dir):
    from compute import auth_sync

    if args.tunnel and not args.push:
        from compute.ephemeral_tunnel import EphemeralTunnel
        ttl_sec = max(60, min(900, int(args.ttl or 300)))
        mgr = auth_sync.PairingManager()
        started = mgr.start(ttl_sec=ttl_sec)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_sock:
            s_sock.bind(('127.0.0.1', 0))
            listen_port = int(s_sock.getsockname()[1])

        async def _serve_pair():
            done = asyncio.Event()
            outcome = {'ok': False, 'status': 'expired', 'message': '临时配对接收隧道已超时关闭。'}

            async def _healthz(_req):
                return web.json_response({'ok': True})

            async def _push(req):
                body = await req.json()
                res = await asyncio.to_thread(
                    mgr.consume_push,
                    config,
                    pair_id=str((body or {}).get('pair_id') or ''),
                    code=str((body or {}).get('code') or ''),
                    envelope=(body or {}).get('envelope') or {},
                    root=data_dir,
                )
                outcome.update({'ok': True, 'status': 'imported', **res})
                done.set()
                return web.json_response(res)

            pair_app = web.Application()
            pair_app.router.add_get('/healthz', _healthz)
            pair_app.router.add_post('/api/compute/auth/pair/push', _push)
            runner = web.AppRunner(pair_app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, '127.0.0.1', listen_port)
            await site.start()
            tun = EphemeralTunnel(listen_port, data_root=data_dir, probe_path='/healthz')
            try:
                pub_url, tun_provider = await asyncio.to_thread(tun.start)
                push_cmd = f"aetherhub pair --remote-url {pub_url} --push {started['pair_id']}:{started['code']}"
                print(json.dumps({
                    'ok': True,
                    'status': 'waiting',
                    'pair_id': started['pair_id'],
                    'code': started['code'],
                    'remote_url': pub_url,
                    'tunnel_provider': tun_provider,
                    'expires_in': ttl_sec,
                    'push_command': push_cmd,
                }, ensure_ascii=False, indent=2), flush=True)
                try:
                    await asyncio.wait_for(done.wait(), timeout=ttl_sec)
                except asyncio.TimeoutError:
                    pass
                return outcome
            finally:
                tun.stop()
                await runner.cleanup()

        res = asyncio.run(_serve_pair())
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get('ok') else 1

    if args.push:
        remote_url = str(args.remote_url or '').strip().rstrip('/')
        if not remote_url:
            print('Provide --remote-url <http://host:port> together with --push <PAIR_ID:CODE>.', file=sys.stderr)
            return 2
        raw_push = str(args.push).strip()
        if ':' in raw_push:
            pair_id, code = raw_push.split(':', 1)
        else:
            pair_id, code = str(args.pair_id or '').strip(), raw_push
        if not pair_id or not code:
            print('Provide --push <PAIR_ID:CODE> (or --pair-id <ID> --push <CODE>).', file=sys.stderr)
            return 2
        providers = [p.strip().lower() for p in (args.providers or 'modelscope,radeon').split(',') if p.strip()]
        exported = auth_sync.export_encrypted_sync_bundle(
            config,
            providers=providers,
            passcode=code,
            ttl_sec=int(args.ttl or 300),
            root=data_dir,
        )
        s = requests.Session()
        s.trust_env = False
        r = s.post(
            f'{remote_url}/api/compute/auth/pair/push',
            json={'pair_id': pair_id, 'code': code, 'envelope': exported['envelope']},
            timeout=20,
        )
        try:
            body = r.json()
        except ValueError:
            body = {'status_code': r.status_code, 'text': r.text[:240]}
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return 0 if r.ok else 1

    host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
    base_url = str(args.remote_url or f"http://{host}:{config.get('port', 18090)}").rstrip('/')
    headers = {'Origin': base_url}
    tok = _read_admin_token(config, data_dir)
    if tok:
        headers['X-AetherHub-Admin-Token'] = tok
    s = requests.Session()
    s.trust_env = False
    try:
        st_r = s.get(f'{base_url}/api/state', headers=headers, timeout=8)
        if st_r.ok:
            csrf_tok = str((st_r.json() or {}).get('csrf') or '').strip()
            if csrf_tok:
                headers['X-Workbench-Token'] = csrf_tok
    except Exception:
        pass
    r = s.post(f'{base_url}/api/compute/auth/pair/start', json={'ttl_sec': int(args.ttl or 300)}, headers=headers, timeout=15)
    try:
        body = r.json()
    except ValueError:
        body = {'status_code': r.status_code, 'text': r.text[:240]}
    if r.ok and isinstance(body, dict) and body.get('pair_id') and body.get('code'):
        body['push_command'] = f"aetherhub pair --remote-url {base_url} --push {body['pair_id']}:{body['code']}"
    print(json.dumps(body, ensure_ascii=False, indent=2))
    return 0 if r.ok else 1


def _cli_sync_export(config, args, data_dir):
    from compute import auth_sync

    providers = [p.strip().lower() for p in (args.providers or 'modelscope,radeon').split(',') if p.strip()]
    res = auth_sync.export_encrypted_sync_bundle(
        config,
        providers=providers,
        ttl_sec=int(args.ttl or 900),
        passcode=args.passcode or None,
        root=data_dir,
    )
    out_path = Path(args.out).expanduser() if args.out else (Path.cwd() / 'aetherhub-sync.ahauth')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res['envelope'], ensure_ascii=False, indent=2), encoding='utf8')
    if os.name != 'nt':
        try:
            out_path.chmod(0o600)
        except OSError:
            pass
    print(json.dumps({
        'ok': True,
        'file': str(out_path.resolve()),
        'included': res['included'],
        'passcode': res['passcode'],
        'expires_at': res['expires_at'],
        'import_command': f'aetherhub sync-import "{out_path.name}" --passcode {res["passcode"]}',
    }, ensure_ascii=False, indent=2))
    return 0


def _cli_sync_import(config, target, args, data_dir):
    from compute import auth_sync

    in_path = Path(target or args.out or '').expanduser()
    if not in_path.is_file():
        print(f'Sync bundle file not found: {in_path}', file=sys.stderr)
        return 2
    passcode = str(args.passcode or '').strip()
    if not passcode:
        print('Provide --passcode XXXX-XXXX to decrypt the sync bundle.', file=sys.stderr)
        return 2
    bundle = json.loads(in_path.read_text(encoding='utf8'))
    res = auth_sync.import_encrypted_sync_bundle(config, bundle, passcode, root=data_dir)
    print(json.dumps({'ok': True, **res}, ensure_ascii=False, indent=2))
    return 0


def _call_running_gateway_acquire(config, payload: dict, data_dir) -> dict | None:
    """Call POST /api/compute/acquire on a running local AetherHub gateway, or return None if unreachable."""
    host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else str(config.get('host') or '127.0.0.1')
    port = int(config.get('port', 18090))
    base_url = f'http://{host}:{port}'
    headers = {'Accept': 'application/json', 'Origin': base_url}
    tok = _read_admin_token(config, data_dir)
    if tok:
        headers['X-AetherHub-Admin-Token'] = tok
    try:
        with requests.Session() as s:
            s.trust_env = False
            st = s.get(f'{base_url}/api/state', headers=headers, timeout=2.5)
            if not st.ok:
                return None
            state_data = st.json()
            if not isinstance(state_data, dict) or state_data.get('app') not in {'aetherhub', 'personal-ai-workbench'}:
                return None
            csrf = str(state_data.get('csrf') or '').strip()
            if csrf:
                headers['X-Workbench-Token'] = csrf
            resp = s.post(f'{base_url}/api/compute/acquire', json=payload, headers=headers, timeout=60.0)
            if resp.status_code == 404:
                return None
            try:
                data = resp.json()
                if isinstance(data, dict):
                    return data
            except ValueError:
                pass
            return {'ok': False, 'status': 'error', 'error': f'AetherHub API HTTP {resp.status_code}: {resp.text[:240]}'}
    except (requests.RequestException, ValueError):
        return None


def _format_acquire_human(res: dict) -> str:
    """Format an acquire_compute / POST /api/compute/acquire result for concise terminal display."""
    ok = bool(res.get('ok'))
    status = str(res.get('status') or ('acquired' if ok else 'failed'))
    lines = [f'[AetherHub Acquire] status={status} | ok={ok}']
    target = str(res.get('target') or '').strip()
    provider = str(res.get('provider') or '').strip()
    if target or provider:
        label = f'{target} ({provider})' if (target and provider and provider != target) else (target or provider)
        lines.append(f'  Target      : {label}')
    accel = str(res.get('accelerator') or '').strip()
    vram = res.get('vram_gb')
    ram = res.get('ram_gb')
    tier = str(res.get('precision_tier') or '').strip()
    spec_parts = []
    if accel:
        spec_parts.append(accel)
    if isinstance(vram, (int, float)) and vram > 0:
        spec_parts.append(f'VRAM {int(vram)} GB')
    if isinstance(ram, (int, float)) and ram > 0:
        spec_parts.append(f'RAM {int(ram)} GB')
    if tier:
        spec_parts.append(f'tier={tier}')
    if spec_parts:
        lines.append(f'  Hardware    : {" | ".join(spec_parts)}')
    account = str(res.get('account') or '').strip()
    endpoint = str(res.get('endpoint') or '').strip()
    if account or endpoint:
        lines.append(f'  Runtime     : {" / ".join(p for p in (account, endpoint) if p)}')
    lease = res.get('lease') if isinstance(res.get('lease'), dict) else None
    if lease:
        lease_parts = []
        if lease.get('owner_project'):
            lease_parts.append(f"project={lease['owner_project']}")
        if lease.get('sliding_idle_sec'):
            lease_parts.append(f"idle={int(round(float(lease['sliding_idle_sec']) / 60))}m")
        if lease.get('hard_ttl_at') and lease.get('created_at'):
            hard_m = int(round(max(0.0, float(lease['hard_ttl_at']) - float(lease['created_at'])) / 60))
            lease_parts.append(f'hard_ttl={hard_m}m')
        if lease_parts:
            lines.append(f'  Lease       : {" | ".join(lease_parts)}')
    churn = str(res.get('churn_risk') or '').strip()
    if churn and churn != 'normal':
        lines.append(f'  Churn Risk  : {churn}')
    colab_url = str(res.get('colab_url') or '').strip()
    if colab_url:
        lines.append(f'  Colab URL   : {colab_url}')
    rec_acc = str(res.get('recommended_account') or '').strip()
    if rec_acc:
        lines.append(f'  Account Hint: {rec_acc}')
    next_step = str(res.get('next_step') or '').strip()
    if next_step:
        lines.append(f'  Next Step   : {next_step}')
    err = str(res.get('error') or res.get('reason') or '').strip()
    if err:
        lines.append(f'  Detail      : {err}')
    return '\n'.join(lines)


def _cli_acquire(config, args, data_dir, *, raw_argv=None):
    excludes: list[str] = []
    for raw_ex in (args.exclude or []):
        for part in str(raw_ex).split(','):
            item = part.strip()
            if item and item not in excludes:
                excludes.append(item)
    ladder = [part.strip() for part in str(args.ladder or '').split(',') if part.strip()]
    raw_tokens = list(raw_argv) if raw_argv is not None else list(sys.argv[1:])
    account_explicit = any(tok == '--account' or tok.startswith('--account=') for tok in raw_tokens)

    payload = {
        'min_vram_gb': max(0, int(args.min_vram)),
        'min_ram_gb': max(0, int(args.min_ram)),
        'prefer_warm': not bool(args.no_prefer_warm),
        'allow_paid': bool(args.allow_paid),
        'exclude_accelerators': excludes,
        'ladder': ladder,
        'sliding_idle_minutes': float(args.sliding_idle) if args.sliding_idle >= 0 else 20.0,
        'hard_ttl_minutes': float(args.hard_ttl) if args.hard_ttl >= 0 else 120.0,
        'owner_project': str(args.project or '').strip(),
        'account': str(args.account or '').strip() if account_explicit else '',
        'cdp_url': str(args.cdp_url or '').strip(),
        'ignore_churn_guard': bool(args.ignore_churn_guard),
    }

    res = _call_running_gateway_acquire(config, payload, data_dir)
    if res is None:
        try:
            from compute.colab_acquire import acquire_compute
            res = acquire_compute(
                config,
                min_vram_gb=payload['min_vram_gb'],
                min_ram_gb=payload['min_ram_gb'],
                prefer_warm=payload['prefer_warm'],
                allow_paid=payload['allow_paid'],
                exclude_accelerators=payload['exclude_accelerators'],
                ladder=payload['ladder'] or None,
                sliding_idle_minutes=payload['sliding_idle_minutes'],
                hard_ttl_minutes=payload['hard_ttl_minutes'],
                owner_project=payload['owner_project'],
                account=payload['account'],
                cdp_url=payload['cdp_url'],
                ignore_churn_guard=payload['ignore_churn_guard'],
                root=data_dir,
            )
        except Exception as exc:
            res = {'ok': False, 'status': 'error', 'error': str(exc)}

    if not isinstance(res, dict):
        res = {'ok': False, 'status': 'error', 'error': f'Unexpected acquire response: {res!r}'}

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(_format_acquire_human(res))
    return 0 if res.get('ok') else 1


def _collect_active_workloads(config) -> list[str]:
    """Best-effort query of running local server to avoid interrupting live GPUs/tasks during upgrade."""
    host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
    port = int(config.get('port', 18090))
    headers = {}
    admin_token = str(config.get('admin_token') or os.environ.get('AETHERHUB_ADMIN_TOKEN') or '').strip()
    if admin_token:
        headers['Authorization'] = f'Bearer {admin_token}'
    try:
        s = requests.Session()
        s.trust_env = False
        r = s.get(f'http://{host}:{port}/api/state', headers=headers, timeout=2.0)
        if not r.ok:
            return []
        state = r.json()
    except Exception:
        return []

    if not isinstance(state, dict):
        return []

    active: list[str] = []
    rel = state.get('release') if isinstance(state.get('release'), dict) else {}
    for svc in rel.get('services') or []:
        if isinstance(svc, dict) and svc.get('status') in {'ready', 'running', 'starting', 'reloading'}:
            label = svc.get('title') or svc.get('id') or 'model'
            machine = svc.get('machine') or ''
            active.append(f'service:{label} ({machine})' if machine else f'service:{label}')
    for batch in (rel.get('batches') or [])[:6]:
        for row in (batch.get('rows') or []) if isinstance(batch, dict) else []:
            if isinstance(row, dict) and row.get('state') in {'queued', 'running', 'withdrawing'}:
                active.append(f"deployment:{row.get('title') or row.get('model') or 'pending'}")
    for job in (state.get('jobs') or [])[:10]:
        if isinstance(job, dict) and job.get('state') in {'queued', 'running'}:
            active.append(f"job:{job.get('action') or job.get('id') or 'running'}")
    for task in (state.get('cloud_tasks') or [])[:15]:
        if isinstance(task, dict) and task.get('stage') in {'queued', 'booting', 'downloading', 'running'}:
            active.append(f"cloud_task:{task.get('task_id') or task.get('label') or 'running'}")
    return list(dict.fromkeys(active))


def _cli_upgrade(config, args, data_dir):
    from compute import update_check as compute_update_check

    check_only = bool(getattr(args, 'check', False) or (args.target or '').strip().lower() == 'check')
    force = bool(getattr(args, 'force', False))
    active_work = [] if check_only else _collect_active_workloads(config)
    res = compute_update_check.run_explicit_upgrade(
        data_dir,
        config=config,
        check_only=check_only,
        force=force,
        active_work=active_work,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(res.get('message') or '')
        if res.get('status') == 'manual_required' and res.get('command'):
            print(f"  Command : {res['command']}")
        upd = res.get('update') if isinstance(res.get('update'), dict) else {}
        if upd.get('update_available') and upd.get('release_url'):
            print(f"  Release : {upd['release_url']}")
    return 0 if res.get('ok') else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='aetherhub',
        description='AetherHub 跨平台 AI 算力与模型部署控制台（支持 uvx 一键启动、Windows 桌面端、Linux/Meta Muse 无头服务与 MCP）',
    )
    parser.add_argument('-V', '--version', action='version', version=f'aetherhub {aetherhub_paths.APP_VERSION}')
    parser.add_argument(
        'command',
        nargs='?',
        choices=['up', 'desktop', 'tray', 'serve', 'open', 'status', 'stop', 'login', 'doctor', 'auth', 'pair', 'sync-export', 'sync-import', 'agent', 'run', 'colab', 'task', 'acquire', 'upgrade', 'shortcut'],
        default='up',
        help='Subcommand: up/desktop, tray, serve, open, doctor, auth, pair, sync-export/sync-import, agent, run, colab, task, acquire, upgrade, shortcut, status, stop',
    )
    parser.add_argument('target', nargs='?', default='', help='Target (auth: modelscope/radeon/colab/kaggle; agent: install/uninstall/status; run: claude/codex; colab: list/adopt/lease/unassign; task: submit/status/list/cancel)')
    parser.add_argument('extra', nargs='*', help='Extra positional arguments (e.g. `agent install antigravity` or `run claude -- --help`)')
    parser.add_argument('--home', type=str, default=None, help='数据目录路径（默认：wheel 安装用 ~/.aetherhub，源码/便携包用当前目录）')
    parser.add_argument('--headless', action='store_true', help='仅启动 API 与 /v1 网关，不打开窗口')
    parser.add_argument('--no-open', action='store_true', help='启动服务但不自动打开桌面窗口或浏览器')
    parser.add_argument('--browser', action='store_true', help='使用系统浏览器打开而非独立窗口')
    parser.add_argument('--tray-browser', action='store_true', help='极简托盘模式：仅驻留系统托盘并用系统浏览器打开，零 WebView 进程（约 45MB 内存）')
    parser.add_argument('--native', action='store_true', help='强制使用独立桌面窗口（覆盖已保存的极简托盘偏好）')
    parser.add_argument('--host', type=str, default=None, help='覆盖监听地址（默认 127.0.0.1；远端 Linux/Docker 可用 0.0.0.0）')
    parser.add_argument('--port', type=int, default=None, help='覆盖监听端口（默认 18090）')
    parser.add_argument('--admin-token', type=str, default=None, help='远端访问管理员口令（也支持环境变量 AETHERHUB_ADMIN_TOKEN）')
    parser.add_argument('--daemon', action='store_true', help='在后台以守护进程方式启动（仅 serve/up --no-open 模式）')
    parser.add_argument('--json', action='store_true', help='以 JSON 格式输出（doctor 子命令）')
    parser.add_argument('--cookie-stdin', action='store_true', help='login 模式从标准输入读取 Cookie 请求头或 JSON')
    parser.add_argument('--cookie-file', type=str, default='', help='login 模式从本地文件读取 Cookie 请求头或 JSON')
    # Headless auth & sync options
    parser.add_argument('--site', type=str, default='china', choices=['china', 'global'], help='Radeon Cloud 站点（默认 china）')
    parser.add_argument('--token', type=str, default='', help='auth modelscope 官方 Access Token（更推荐用 --token-stdin 或 --token-file 避免进命令历史）')
    parser.add_argument('--token-stdin', action='store_true', help='auth modelscope 从标准输入读取官方 Access Token')
    parser.add_argument('--token-file', type=str, default='', help='auth modelscope 从本地文件读取官方 Access Token（支持纯文本或 JSON）')
    parser.add_argument('--qr', action='store_true', help='auth 启用零隧道纯对话二维码扫码登录（推荐用于 Meta Muse 等纯 HTTPS 代理沙盒）')
    parser.add_argument('--web', action='store_true', help='auth 启用按需无头 Playwright 远程交互登录窗（免 F12）')
    parser.add_argument('--refresh', action='store_true', help='auth --qr 刷新当前二维码并重新截图')
    parser.add_argument('--click', type=str, default='', help='auth --qr 点击登录页面坐标 X,Y 并重新截图')
    parser.add_argument('--drag', type=str, default='', help='auth --qr 拖拽页面坐标 X1,Y1,X2,Y2（滑块）并重新截图')
    parser.add_argument('--type', dest='type_text', type=str, default='', help='auth --qr 向当前焦点输入框写入文本并重新截图')
    parser.add_argument('--key', dest='press_key', type=str, default='', help='auth --qr 发送按键（如 Enter / Backspace）并重新截图')
    parser.add_argument('--tunnel', action='store_true', help='auth --web 或 pair 自动建立 5 分钟一次性公网 HTTPS 隧道')
    parser.add_argument('--no-tunnel', action='store_true', help='auth --web 仅监听本机回环端口，不开临时公网隧道')
    parser.add_argument('--setup', action='store_true', help='auth --web 仅预安装独立 Playwright + Chromium 运行时')
    parser.add_argument('--status', action='store_true', help='auth --web 查询远程登录窗当前状态（非阻塞）')
    parser.add_argument('--stop', action='store_true', help='auth --web 立即终止并销毁远程登录窗')
    parser.add_argument('--start', action='store_true', help='auth 非交互第 1 步：输出一次性授权/登录链接后立即退出')
    parser.add_argument('--poll', type=str, default='', help='auth radeon 非交互第 2 步：按 transaction_id 轮询一次')
    parser.add_argument('--logout', action='store_true', help='auth radeon 注销本地 RCC 令牌')
    parser.add_argument('--code', type=str, default='', help='auth colab 非交互第 2 步：提交 OAuth 授权码')
    parser.add_argument('--account', type=str, default='account1', help='auth colab 目标账号槽位（默认 account1）')
    parser.add_argument('--username', type=str, default='', help='auth kaggle 用户名')
    parser.add_argument('--key-stdin', action='store_true', help='auth kaggle 从标准输入读取 API Key')
    parser.add_argument('--key-file', type=str, default='', help='auth kaggle 从文件读取 API Key')
    parser.add_argument('--out', type=str, default='', help='sync-export 输出文件路径（默认 ./aetherhub-sync.ahauth）')
    parser.add_argument('--providers', type=str, default='modelscope,radeon', help='同步平台列表（逗号分隔，默认 modelscope,radeon）')
    parser.add_argument('--passcode', type=str, default='', help='sync-export/sync-import 一次性口令（XXXX-XXXX）')
    parser.add_argument('--ttl', type=int, default=0, help='配对码或加密同步包有效期（秒）')
    parser.add_argument('--push', type=str, default='', help='pair 模式：将本机凭证推送到指定一次性配对码（PAIR_ID:CODE）')
    parser.add_argument('--pair-id', type=str, default='', help='pair 模式：可选配对会话 ID')
    parser.add_argument('--remote-url', type=str, default='', help='pair 模式：目标 AetherHub 服务地址')
    parser.add_argument('--model', type=str, default='', help='run 模式：指定模型 ID 或别名（留空自动选首个在线模型）')
    parser.add_argument('--fast-model', type=str, default='', help='run claude 模式：指定轻量快速模型 ID')
    parser.add_argument('--skip-tool-check', action='store_true', help='run 模式：跳过 2 秒 Tool Calling 启动前体检')
    parser.add_argument('--dry-run', action='store_true', help='run 模式：仅打印脱敏启动参数，不实际拉起进程')
    parser.add_argument('--endpoint', type=str, default='', help='colab/task 模式：指定 Colab 运行时 endpoint ID')
    parser.add_argument('--reserve-minutes', type=float, default=0.0, help='colab/task 模式：留座倒计时（分钟），超时未续接自动释放停扣费')
    parser.add_argument('--sliding-idle', type=float, default=-1.0, help='colab/task 模式：Warm Lease v2 滑动空闲窗口（分钟，例如 20）')
    parser.add_argument('--hard-ttl', type=float, default=-1.0, help='colab/task 模式：Warm Lease v2 绝对硬上限死人开关（分钟，例如 105）')
    parser.add_argument('--idle-release', type=int, default=-1, help='colab 模式：空闲自动释放秒数（默认沿用全局配置，0 关闭）')
    parser.add_argument('--project', type=str, default='', help='colab 模式：登记留座归属项目名（如 liyu-shootout）')
    parser.add_argument('--label', type=str, default='', help='colab/task 模式：自定义显示备注')
    parser.add_argument('--no-auto-unassign', action='store_true', help='colab adopt/lease 模式：仅纳管但不自动销毁')
    parser.add_argument('--target', dest='task_target', type=str, default='colab', help='task submit 模式：执行目标（colab 或 ssh:<alias>）')
    parser.add_argument('--cmd', type=str, default='', help='task submit 模式：后台脱壳执行的 shell 命令')
    parser.add_argument('--script-file', type=str, default='', help='task submit 模式：上传并后台执行的本地 Python 脚本路径')
    parser.add_argument('--download', action='append', default=[], help='task submit 模式：通过 aria2c -x16 -s16 预下载的 URL（可重复传参）')
    parser.add_argument('--inject-tokens', type=str, default='', help='task submit 模式：服务端安全注入 Hub 令牌（逗号分隔，如 hf,modelscope）')
    parser.add_argument('--artifact-dir', type=str, default='', help='task submit 模式：监控并上报已完成产物的远端目录')
    parser.add_argument('--artifact-glob', type=str, default='*', help='task submit 模式：产物通配符（如 *.mp4）')
    parser.add_argument('--pull-dir', type=str, default='', help='task submit/pull 模式：增量回传产物的本机目标目录')
    parser.add_argument('--workdir', type=str, default='', help='task submit 模式：远端工作目录（Colab 默认 /content）')
    parser.add_argument('--no-drive-cache', action='store_true', help='task submit 模式：禁用 Google Drive 下载缓存')
    parser.add_argument('--tail', type=int, default=40, help='task status 模式：拉取最新日志行数（默认 40）')
    # Capability-driven acquire options
    parser.add_argument('--min-vram', type=int, default=16, help='acquire 模式：最小显存需求（GB，默认 16）')
    parser.add_argument('--min-ram', type=int, default=0, help='acquire 模式：最小系统内存需求（GB，默认 0）')
    parser.add_argument('--exclude', action='append', default=[], help='acquire 模式：排除的卡型（支持逗号分隔或多次传入，如 --exclude T4）')
    parser.add_argument('--ladder', type=str, default='', help='acquire 模式：自定义硬件阶梯顺序（逗号分隔，如 warm,H100,A100-80G,radeon-48g）')
    parser.add_argument('--allow-paid', action='store_true', help='acquire 模式：显式允许纳入付费 Colab Pro/Pro+ 阶梯')
    parser.add_argument('--no-prefer-warm', action='store_true', help='acquire 模式：关闭优先复用已有热机')
    parser.add_argument('--cdp-url', type=str, default='', help='acquire 模式：可选本机回环 Chrome/Edge CDP 调试地址（127.0.0.1/localhost）')
    parser.add_argument('--ignore-churn-guard', action='store_true', help='acquire 模式：忽略 25 分钟防高频抢放冷却期')
    # Explicit upgrade options
    parser.add_argument('--check', action='store_true', help='upgrade 模式：仅联网检查最新版本与升级指引，不执行升级')
    parser.add_argument('--force', action='store_true', help='upgrade 模式：即使存在运行中的模型/任务或已是最新版仍强制执行升级')
    # Desktop shortcut options
    parser.add_argument('--remove', action='store_true', help='shortcut 模式：移除已创建的桌面与开始菜单快捷方式')
    parser.add_argument('--no-desktop', action='store_true', help='shortcut 模式：跳过创建桌面快捷方式')
    parser.add_argument('--no-start-menu', action='store_true', help='shortcut 模式：跳过创建开始菜单/应用菜单快捷方式')
    args, unknown_extra = parser.parse_known_args(argv)
    if unknown_extra and args.command != 'run':
        parser.error(f"unrecognized arguments: {' '.join(unknown_extra)}")

    if args.home:
        os.environ['AETHERHUB_HOME'] = str(Path(args.home).expanduser())
    data_dir = aetherhub_paths.default_data_root(args.home, code_root=ROOT)
    config = configuration(data_dir)
    env_host = os.environ.get('AETHERHUB_HOST', '').strip()
    if args.host:
        config = dict(config, host=args.host.strip())
    elif env_host:
        config = dict(config, host=env_host)
    if args.port and 1 <= args.port <= 65535:
        config = dict(config, port=args.port)
    if args.admin_token:
        config = dict(config, admin_token=args.admin_token.strip())

    if args.command == 'status':
        return _cli_status(config, data_dir=data_dir)
    if args.command == 'stop':
        return _cli_stop(data_dir, config=config)
    if args.command == 'login':
        return _cli_login(config, (args.target or '').strip().lower(), cookie_stdin=args.cookie_stdin, cookie_file=args.cookie_file, data_dir=data_dir)
    if args.command == 'doctor':
        return _cli_doctor(config, data_dir, as_json=args.json)
    if args.command == 'auth':
        return _cli_auth(config, args.target, args, data_dir)
    if args.command == 'pair':
        return _cli_pair(config, args, data_dir)
    if args.command == 'sync-export':
        return _cli_sync_export(config, args, data_dir)
    if args.command == 'sync-import':
        return _cli_sync_import(config, args.target, args, data_dir)
    if args.command == 'acquire':
        return _cli_acquire(config, args, data_dir, raw_argv=argv)
    if args.command == 'upgrade':
        return _cli_upgrade(config, args, data_dir)
    if args.command == 'shortcut':
        import desktop_shortcut
        sub = (args.target or '').strip().lower()
        if args.status or sub == 'status':
            res = desktop_shortcut.shortcut_status(data_dir)
        elif args.remove or sub in {'remove', 'delete', 'uninstall'}:
            res = desktop_shortcut.remove_shortcuts(data_dir)
        else:
            res = desktop_shortcut.create_shortcuts(
                data_dir,
                desktop=not args.no_desktop,
                start_menu=not args.no_start_menu,
                code_root=ROOT,
            )
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            if args.status or sub == 'status':
                print(f"AetherHub shortcuts ({res.get('platform')}): desktop={res.get('desktop_exists')} start_menu={res.get('start_menu_exists')}")
                if res.get('desktop_path'):
                    print(f"  Desktop   : {res['desktop_path']}")
                if res.get('start_menu_path'):
                    print(f"  StartMenu : {res['start_menu_path']}")
            elif args.remove or sub in {'remove', 'delete', 'uninstall'}:
                removed = res.get('removed') or []
                failed = res.get('failed') or []
                print('Removed shortcuts: ' + (', '.join(removed) if removed else '(none)'))
                if failed:
                    for item in failed:
                        print(f"Failed to remove {item.get('path')}: {item.get('error')}", file=sys.stderr)
            else:
                created = res.get('created') or []
                print('Created shortcuts: ' + (', '.join(created) if created else '(none)'))
        return 0 if res.get('ok', True) else 1
    if args.command == 'agent':
        import agent_bridge
        sub = (args.target or 'status').strip().lower()
        host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
        base_url = f"http://{host}:{int(config.get('port', 18090))}"
        which_target = (args.extra[0] if args.extra else 'all').strip().lower()
        if sub == 'install':
            res = agent_bridge.install_agent(which_target, url=base_url)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if sub == 'uninstall':
            res = agent_bridge.uninstall_agent(which_target)
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        if sub == 'status':
            res = agent_bridge.agent_status()
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return 0
        print('Usage: aetherhub agent <install|uninstall|status> [antigravity|claude|codex|cursor|skills|all]', file=sys.stderr)
        return 2
    if args.command == 'run':
        import agent_bridge
        host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
        base_url = f"http://{host}:{int(config.get('port', 18090))}"
        pass_args = list(args.extra or []) + list(unknown_extra or [])
        if pass_args and pass_args[0] == '--':
            pass_args = pass_args[1:]
        try:
            return agent_bridge.run_coding_agent(
                args.target,
                url=base_url,
                model=args.model,
                fast_model=args.fast_model,
                extra_args=pass_args,
                skip_tool_check=args.skip_tool_check,
                dry_run=args.dry_run,
            )
        except Exception as exc:
            print(f'[AetherHub] {exc}', file=sys.stderr)
            return 1
    if args.command == 'colab':
        import mcp_server
        sub = (args.target or 'list').strip().lower()
        host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
        base_url = f"http://{host}:{int(config.get('port', 18090))}"
        client = mcp_server.AetherHubClient(base_url, auto_start=True)
        srv = mcp_server.AetherHubMcpServer(client)
        call_args: dict = {'action': sub}
        if sub == 'list':
            call_args['refresh'] = bool(args.refresh)
        elif sub in {'adopt', 'lease'}:
            if args.account and args.account != 'account1' or '--account' in (argv if argv is not None else sys.argv[1:]):
                call_args['account'] = args.account
            if args.endpoint:
                call_args['endpoint'] = args.endpoint
            if args.reserve_minutes > 0:
                call_args['reserve_minutes'] = args.reserve_minutes
            if args.sliding_idle >= 0:
                call_args['sliding_idle_minutes'] = args.sliding_idle
            if args.hard_ttl >= 0:
                call_args['hard_ttl_minutes'] = args.hard_ttl
            if args.idle_release >= 0:
                call_args['idle_release_sec'] = args.idle_release
            if args.project:
                call_args['owner_project'] = args.project
            if args.label:
                call_args['label'] = args.label
            call_args['auto_unassign'] = not args.no_auto_unassign
        elif sub == 'unassign':
            if '--account' in (argv if argv is not None else sys.argv[1:]):
                call_args['account'] = args.account
            if args.endpoint:
                call_args['endpoint'] = args.endpoint
            elif args.extra:
                call_args['endpoint'] = args.extra[0]
        else:
            print('Usage: aetherhub colab <list|adopt|lease|unassign> [--account <name>] [--endpoint <id>] [--reserve-minutes <min>] [--project <name>]', file=sys.stderr)
            return 2
        res, is_err = srv.dispatch_tool('aetherhub_colab_runtimes', call_args)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 1 if is_err else 0
    if args.command == 'task':
        import mcp_server
        sub = (args.target or 'list').strip().lower()
        host = '127.0.0.1' if config.get('host') in {'0.0.0.0', '::', ''} else config.get('host', '127.0.0.1')
        base_url = f"http://{host}:{int(config.get('port', 18090))}"
        client = mcp_server.AetherHubClient(base_url, auto_start=True)
        srv = mcp_server.AetherHubMcpServer(client)
        call_args = {'action': sub}
        if sub == 'submit':
            script_text = ''
            if args.script_file:
                script_text = Path(args.script_file).expanduser().read_text(encoding='utf8')
            cmd_text = args.cmd or (' '.join(args.extra) if args.extra else '')
            call_args.update({
                'target': args.task_target or 'colab',
                'command': cmd_text,
                'script': script_text,
                'downloads': [{'url': u} for u in (args.download or []) if str(u).strip()],
                'workdir': args.workdir,
                'label': args.label,
                'use_drive_cache': not args.no_drive_cache,
                'reserve_minutes_after': args.reserve_minutes,
            })
            if args.inject_tokens:
                call_args['inject_tokens'] = [x.strip() for x in args.inject_tokens.split(',') if x.strip()]
            if args.artifact_dir:
                call_args['artifact_dir'] = args.artifact_dir
            if args.artifact_glob and args.artifact_glob != '*':
                call_args['artifact_glob'] = args.artifact_glob
            if args.pull_dir:
                call_args['local_pull_dir'] = args.pull_dir
            if args.sliding_idle >= 0:
                call_args['sliding_idle_minutes'] = args.sliding_idle
            if args.hard_ttl >= 0:
                call_args['hard_ttl_minutes'] = args.hard_ttl
            if '--account' in (argv if argv is not None else sys.argv[1:]):
                call_args['account'] = args.account
            if args.endpoint:
                call_args['endpoint'] = args.endpoint
        elif sub in {'status', 'pull', 'cancel'}:
            tid = args.extra[0] if args.extra else ''
            call_args['task_id'] = tid
            if sub == 'status':
                call_args['tail_lines'] = args.tail
            elif sub == 'pull' and args.pull_dir:
                call_args['dest_dir'] = args.pull_dir
        elif sub == 'list':
            pass
        else:
            print('Usage: aetherhub task <submit|status|pull|list|cancel> [--cmd "..."] [--inject-tokens hf] [--artifact-dir /content/out] [--pull-dir ./out] [task_id]', file=sys.stderr)
            return 2
        res, is_err = srv.dispatch_tool('aetherhub_cloud_task', call_args)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 1 if is_err else 0

    no_linux_display = os.name != 'nt' and sys.platform != 'darwin' and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    headless = args.headless or args.no_open or args.command == 'serve' or (args.command in {'up', 'desktop', 'tray'} and no_linux_display)
    browser_mode = args.browser or args.command == 'open'
    resolved_mode = _resolve_desktop_mode(
        config,
        tray_browser_flag=bool(args.tray_browser or args.command == 'tray'),
        native_flag=bool(args.native),
    )
    use_tray_browser = not headless and not browser_mode and resolved_mode == 'tray_browser'

    if args.daemon and headless:
        import subprocess
        log_dir = data_dir / 'logs'
        log_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, '-B', '-X', 'utf8', str(Path(__file__).resolve()),
            'serve', '--home', str(data_dir), '--host', str(config['host']), '--port', str(config['port']),
        ]
        with (log_dir / 'server-daemon.log').open('ab') as log_f:
            kwargs = {'stdin': subprocess.DEVNULL, 'stdout': log_f, 'stderr': log_f}
            if os.name == 'nt':
                kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'DETACHED_PROCESS', 0)
            else:
                kwargs['start_new_session'] = True
            proc = subprocess.Popen(cmd, **kwargs)
        (_server_pid_path(data_dir)).parent.mkdir(parents=True, exist_ok=True)
        _server_pid_path(data_dir).write_text(str(proc.pid), encoding='utf8')
        print(f"AetherHub v{aetherhub_paths.APP_VERSION} background server started (PID {proc.pid}) at http://{config['host']}:{config['port']} (data: {data_dir})", flush=True)
        return 0

    if headless:
        return run_desktop(
            config,
            headless=True,
            browser_mode=False,
            data_root=data_dir,
            explicit_port=bool(args.port),
        )
    return run_desktop(
        config,
        headless=headless,
        browser_mode=browser_mode,
        tray_browser=use_tray_browser,
        data_root=data_dir,
        explicit_port=bool(args.port),
    )


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        if sys.platform == 'win32':
            ctypes.windll.user32.MessageBoxW(None, str(error), 'AetherHub · 启动失败', 16)
        else:
            raise
