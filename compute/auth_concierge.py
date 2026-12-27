"""Zero-friction Agent-Assisted Auth Concierge for AetherHub v0.4.

Unifies all 4 free cloud GPU providers (Radeon Cloud, Google Colab, Kaggle, ModelScope)
behind a single discover / start / poll / complete state machine:
- Local desktop agents: RFC 8252 loopback OAuth (zero copy-paste for Colab & Kaggle),
  official device link auto-open for Radeon RCC, and a dual-lane localhost secret vault
  (127.0.0.1 only, single-use CSRF nonce, paste-to-auto-submit + optional 1-click
  Desktop WebView2 QR login) for ModelScope so raw secrets NEVER enter LLM chat context.
- Headless Linux / SSH / Meta Muse sandboxes: gracefully degrades to clickable remote
  OAuth URLs, safe stdin CLI instructions, or encrypted pairing sync without breaking.
"""
from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import secrets
import socket
import sys
import threading
import time
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit
import webbrowser

from compute import auth_sync as compute_auth_sync
from compute import builtin_browser
from compute import colab as compute_colab
from compute import modelscope as compute_ms
from compute import radeon_rcc as compute_radeon_rcc
from gateway import Attention

ROOT = Path(__file__).resolve().parent.parent

FLOW_TTL_SEC = 300
MAX_FLOWS = 16
MAX_VAULT_ATTEMPTS = 5
PROVIDER_ORDER = ('radeon', 'colab', 'kaggle', 'modelscope')
PROVIDER_FREE_VRAM_GB = {
    'radeon': 48,
    'colab': 15,
    'kaggle': 30,
    'modelscope': 192,
}


def _data_root(config: dict | None, root: Path | str = ROOT) -> Path:
    return Path((config or {}).get('workbench_root') or root)


def has_local_display() -> bool:
    """Detect whether the current process can open an interactive local desktop browser."""
    if str(os.environ.get('AETHERHUB_HEADLESS') or '').strip().lower() in {'1', 'true', 'yes'}:
        return False
    if str(os.environ.get('CI') or '').strip().lower() in {'1', 'true'}:
        return False
    if os.environ.get('SSH_CONNECTION') or os.environ.get('SSH_TTY'):
        return False
    if os.name == 'nt' or sys.platform == 'darwin':
        return True
    return bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))


def safe_open_browser(url: str) -> bool:
    """Open strictly validated https:// or loopback http:// URLs in the OS default browser."""
    raw = str(url or '').strip()
    if not raw:
        return False
    try:
        parts = urlsplit(raw)
    except ValueError:
        return False
    scheme = (parts.scheme or '').lower()
    host = (parts.hostname or '').lower()
    if scheme == 'https' and host:
        pass
    elif scheme == 'http' and host in {'127.0.0.1', 'localhost'}:
        pass
    else:
        return False
    try:
        return bool(webbrowser.open(raw, new=2))
    except Exception:
        return False


def _render_callback_html(*, ok: bool, title: str, detail: str) -> bytes:
    accent = '#10B981' if ok else '#EF4444'
    badge = 'CONNECTED' if ok else 'AUTH FAILED'
    safe_title = html.escape(title)
    safe_detail = html.escape(detail)
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{safe_title} · AetherHub</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: #070809; color: #F4F4F5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei UI", sans-serif;
  }}
  .card {{
    width: min(460px, 90vw); padding: 32px 28px; border-radius: 18px;
    background: #111316; border: 1px solid #262A30; box-shadow: 0 24px 64px rgba(0,0,0,0.65);
    text-align: center;
  }}
  .pill {{
    display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px;
    background: {accent}22; border: 1px solid {accent}55; color: {accent};
    font: 600 12px/1 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; letter-spacing: 0.08em;
  }}
  .dot {{ width: 7px; height: 7px; border-radius: 99px; background: {accent}; }}
  h1 {{ margin: 18px 0 10px; font-size: 22px; font-weight: 700; color: #FFF; }}
  p {{ margin: 0; font-size: 14px; line-height: 1.6; color: #A1A8B3; }}
</style>
</head>
<body>
  <div class="card">
    <div class="pill"><span class="dot"></span>{badge}</div>
    <h1>{safe_title}</h1>
    <p>{safe_detail}</p>
  </div>
</body>
</html>"""
    return doc.encode('utf-8')


class _LoopbackOAuthServer:
    """Single-use RFC 8252 loopback OAuth callback listener strictly bound to 127.0.0.1."""

    def __init__(
        self,
        *,
        expected_state: str,
        on_code: Callable[[str], tuple[bool, str]],
        preferred_ports: tuple[int, ...] | None = None,
        callback_path: str = '/',
    ) -> None:
        self.expected_state = expected_state
        self.on_code = on_code
        self.callback_path = callback_path
        self._closed = threading.Event()
        self._handled = threading.Event()
        self._lock = threading.Lock()
        self._server = self._bind_server(preferred_ports)
        self.port: int = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._serve, name=f'aetherhub-oauth-{self.port}', daemon=True)
        self._thread.start()

    def _bind_server(self, preferred_ports: tuple[int, ...] | None) -> ThreadingHTTPServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                parts = urlsplit(self.path)
                if parts.path not in {'/', '/callback', outer.callback_path}:
                    self.send_response(404)
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    return
                qs = parse_qs(parts.query)
                got_state = (qs.get('state') or [''])[0]
                got_error = (qs.get('error') or [''])[0]
                got_code = (qs.get('code') or [''])[0]

                with outer._lock:
                    if outer._handled.is_set():
                        body = _render_callback_html(
                            ok=True,
                            title='授权已完成',
                            detail='本次回调已被处理，可直接关闭此标签页并返回 Agent。',
                        )
                        self._write_html(200, body)
                        return
                    if not outer.expected_state or not secrets.compare_digest(got_state, outer.expected_state):
                        body = _render_callback_html(
                            ok=False,
                            title='安全校验未通过',
                            detail='OAuth state 不匹配或会话已过期，请在 Agent 中重新发起登录。',
                        )
                        self._write_html(400, body)
                        return
                    outer._handled.set()

                if got_error:
                    ok, msg = False, f'授权未通过或已取消：{got_error}'
                    try:
                        outer.on_code('')
                    except Exception:
                        pass
                elif not got_code:
                    ok, msg = False, '未收到有效授权码，请重试。'
                    try:
                        outer.on_code('')
                    except Exception:
                        pass
                else:
                    try:
                        ok, msg = outer.on_code(got_code)
                    except Exception as exc:
                        ok, msg = False, str(exc) or '令牌换取失败'

                body = _render_callback_html(
                    ok=ok,
                    title='AetherHub 已连接' if ok else 'AetherHub 授权失败',
                    detail=(msg or '你可以关闭此标签页，返回 Agent 继续使用免费云端 GPU。')
                    if ok
                    else (msg or '请回到 Agent 重新发起授权。'),
                )
                self._write_html(200 if ok else 400, body)
                threading.Thread(target=outer.close, daemon=True).start()

            def _write_html(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        candidates = list(preferred_ports or ())
        if candidates:
            random.shuffle(candidates)
            for p in candidates[:40]:
                try:
                    return ThreadingHTTPServer(('127.0.0.1', int(p)), Handler)
                except OSError:
                    continue
        return ThreadingHTTPServer(('127.0.0.1', 0), Handler)

    def _serve(self) -> None:
        try:
            self._server.serve_forever(poll_interval=0.25)
        except Exception:
            pass
        finally:
            try:
                self._server.server_close()
            except Exception:
                pass

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._server.shutdown()
        except Exception:
            pass


def _has_local_chromium() -> bool:
    if not has_local_display():
        return False
    try:
        from compute.radeon import _find_chromium_browser
        return _find_chromium_browser() is not None
    except Exception:
        return False


def _desktop_qr_available() -> bool:
    return bool(builtin_browser.is_available() or _has_local_chromium())


def _discover_colab_accounts(config: dict, *, root: Path | str = ROOT) -> list[str]:
    accounts: list[str] = []
    seen: set[str] = set()
    dirs: list[Path] = []
    try:
        _, replica_root = compute_colab._replica_venv_python(config, root=root)
        from compute.colab_runtime import resolve_colab_helpers
        settings, _, _, _ = resolve_colab_helpers(str(replica_root))
        cfg_dir = Path(settings.CONFIG_DIR)
        dirs.append(cfg_dir)
    except Exception:
        pass
    dirs.append(Path.home() / '.config' / 'colab-cli')
    dirs.append(_data_root(config, root) / 'private' / 'colab')
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob('token.*.json')):
            if p.is_file() and p.name not in seen:
                seen.add(p.name)
                stem = p.name[len('token.'):-len('.json')]
                accounts.append(stem)
    return accounts


def _discover_kaggle_credential(*, home_dir: Path | None = None) -> tuple[bool, str]:
    target_home = Path(home_dir) if home_dir is not None else Path.home()
    k_dir = target_home / '.kaggle'
    if (k_dir / 'kaggle.json').is_file():
        return True, 'kaggle_json'
    if (k_dir / 'access_token').is_file():
        return True, 'kaggle_oauth'
    if (os.environ.get('KAGGLE_USERNAME') and os.environ.get('KAGGLE_KEY')) or os.environ.get('KAGGLE_API_TOKEN'):
        return True, 'env'
    return False, ''


def discover_providers(
    config: dict,
    *,
    root: Path | str = ROOT,
    auto_refresh_modelscope: bool = False,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    """Safely discover already-configured credentials across all 4 cloud GPU providers."""
    data_dir = _data_root(config, root)
    display_ok = has_local_display()
    webview_ok = builtin_browser.is_available()

    # 1. Radeon Cloud (48GB)
    rad_rcc = compute_radeon_rcc.has_rcc_credential(config, root=data_dir)
    rad_cookie_file = data_dir / 'private' / 'radeon-login.dpapi.json'
    rad_cookie = rad_cookie_file.is_file() and rad_cookie_file.stat().st_size > 2
    rad_ok = bool(rad_rcc or rad_cookie)

    # 2. Google Colab (15GB free T4 + Pro+)
    colab_accounts = _discover_colab_accounts(config, root=data_dir)
    colab_ok = len(colab_accounts) > 0

    # 3. Kaggle (30GB Dual T4)
    kg_ok, kg_via = _discover_kaggle_credential(home_dir=home_dir)

    # 4. ModelScope (192GB AMD + 24GB NVIDIA)
    ms_tok = compute_ms.has_modelscope_access_token(config, root=data_dir)
    ms_cookie_file = Path(config.get('image_root') or (data_dir / 'private' / 'modelscope-image')) / 'private' / 'modelscope-login.dpapi.json'
    ms_cookie = ms_cookie_file.is_file() and ms_cookie_file.stat().st_size > 2
    ms_refreshed = False
    if ms_tok and not ms_cookie and auto_refresh_modelscope:
        ms_refreshed = bool(compute_ms.refresh_modelscope_session_from_token(config, root=data_dir))
        ms_cookie = ms_refreshed
    ms_ok = bool(ms_tok or ms_cookie)

    providers = {
        'radeon': {
            'authenticated': rad_ok,
            'via': 'rcc' if rad_rcc else ('cookie' if rad_cookie else ''),
            'free_vram_gb': PROVIDER_FREE_VRAM_GB['radeon'],
            'recommended_mode': 'device_link',
        },
        'colab': {
            'authenticated': colab_ok,
            'via': 'oauth' if colab_ok else '',
            'accounts': colab_accounts,
            'free_vram_gb': PROVIDER_FREE_VRAM_GB['colab'],
            'recommended_mode': 'loopback' if display_ok else 'remote_code',
        },
        'kaggle': {
            'authenticated': kg_ok,
            'via': kg_via,
            'free_vram_gb': PROVIDER_FREE_VRAM_GB['kaggle'],
            'recommended_mode': 'loopback' if display_ok else 'remote_code',
        },
        'modelscope': {
            'authenticated': ms_ok,
            'via': 'access_token' if ms_tok else ('cookie' if ms_cookie else ''),
            'auto_refreshed': ms_refreshed,
            'free_vram_gb': PROVIDER_FREE_VRAM_GB['modelscope'],
            'recommended_mode': 'local_vault' if display_ok else 'cli_or_qr',
        },
    }
    missing = [p for p in PROVIDER_ORDER if not providers[p]['authenticated']]
    ready = [p for p in PROVIDER_ORDER if providers[p]['authenticated']]

    if not missing:
        next_step = 'All 4 free cloud GPU providers are authenticated. Call aetherhub_compute_status to check live quotas.'
    else:
        first = missing[0]
        next_step = (
            f'Offer to sign in to the remaining free cloud GPU providers ({", ".join(missing)}). '
            f'Start with aetherhub_auth_flow(provider="{first}", action="start", open_browser=true).'
        )

    return {
        'ok': True,
        'action': 'discover',
        'display_available': display_ok,
        'desktop_webview_available': webview_ok,
        'authenticated_count': len(ready),
        'total_providers': len(PROVIDER_ORDER),
        'ready_providers': ready,
        'missing_providers': missing,
        'providers': providers,
        'next_step': next_step,
    }


def render_local_vault_html(
    *,
    session_id: str,
    csrf_token: str,
    provider: str,
    desktop_webview_available: bool,
) -> str:
    """Render sleek, strictly-loopback zero-chat-secret onboarding HTML for ModelScope or Kaggle."""
    safe_sid = html.escape(session_id)
    safe_csrf = html.escape(csrf_token)
    safe_provider = html.escape(provider)
    is_ms = provider == 'modelscope'
    title = '连接魔搭 ModelScope（192G AMD + 24G NVIDIA）' if is_ms else '连接 Kaggle（双 T4 · 30GB）'
    subtitle = (
        '凭据仅直连本机 127.0.0.1 加密落盘，绝不经过大模型聊天窗口或云端日志。'
    )

    if is_ms:
        qr_block = (
            """
            <div class="divider"><span>或使用本机登录窗扫码直登（免找令牌）</span></div>
            <button id="btnDesktopQr" class="btn-secondary" type="button">
              弹出魔搭扫码 / 手机验证码登录窗
            </button>
            <div id="qrHint" class="hint">登录成功后后台会自动检测并同步，无需再手动复制任何内容。</div>
            """
            if desktop_webview_available
            else ''
        )
        form_block = f"""
          <div class="step">
            <div class="step-label">第 1 步 · 打开官方令牌页（未登录时用微信/手机扫码登完会自动跳转至此页）</div>
            <a class="btn-link" href="https://modelscope.cn/my/access/token" target="_blank" rel="noopener noreferrer">
              打开魔搭 Access Token 页面 ↗
            </a>
          </div>
          <div class="step">
            <div class="step-label">第 2 步 · 复制 Access Token 并粘贴到此处（粘贴即自动提交 · 永久自动续登）</div>
            <input id="secretInput" type="password" autocomplete="off" spellcheck="false"
              placeholder="在此 Ctrl+V 粘贴魔搭 Access Token..." autofocus />
          </div>
          <button id="btnSubmit" class="btn-primary" type="button">立即验证并连接魔搭</button>
          {qr_block}
        """
    else:
        form_block = """
          <div class="step">
            <div class="step-label">第 1 步 · 在 Kaggle Settings 创建 API Token</div>
            <a class="btn-link" href="https://www.kaggle.com/settings/account" target="_blank" rel="noopener noreferrer">
              打开 Kaggle Account Settings ↗
            </a>
          </div>
          <div class="step">
            <div class="step-label">第 2 步 · 填写 Kaggle 用户名与 API Key（写入 ~/.kaggle/kaggle.json · 0600）</div>
            <input id="userInput" type="text" autocomplete="off" spellcheck="false" placeholder="Kaggle Username" autofocus />
            <input id="secretInput" type="password" autocomplete="off" spellcheck="false" placeholder="Kaggle API Key" style="margin-top:10px" />
          </div>
          <button id="btnSubmit" class="btn-primary" type="button">验证并保存 Kaggle 凭据</button>
        """

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>{html.escape(title)} · AetherHub</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    background: radial-gradient(circle at 50% 18%, rgba(16,185,129,0.14), #070809 58%);
    color: #F4F4F5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei UI", sans-serif;
    padding: 20px;
  }}
  .card {{
    width: min(500px, 100%); padding: 30px 28px; border-radius: 20px;
    background: #101215; border: 1px solid #262A30; box-shadow: 0 28px 72px rgba(0,0,0,0.72);
  }}
  .pill {{
    display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border-radius: 999px;
    background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.4); color: #34D399;
    font: 600 12px/1 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; letter-spacing: 0.06em;
  }}
  .dot {{ width: 7px; height: 7px; border-radius: 99px; background: #34D399; }}
  h1 {{ margin: 16px 0 8px; font-size: 21px; font-weight: 700; color: #FFF; }}
  .sub {{ margin: 0 0 22px; font-size: 13px; line-height: 1.6; color: #9CA3AF; }}
  .step {{ margin-bottom: 16px; }}
  .step-label {{ font-size: 13px; font-weight: 600; color: #D4D4D8; margin-bottom: 8px; }}
  input {{
    width: 100%; padding: 12px 14px; border-radius: 12px; background: #090B0D;
    border: 1px solid #30363D; color: #FFF; font-size: 14px; outline: none;
  }}
  input:focus {{ border-color: #10B981; box-shadow: 0 0 0 3px rgba(16,185,129,0.18); }}
  .btn-link {{
    display: inline-flex; align-items: center; justify-content: center; width: 100%;
    padding: 11px 16px; border-radius: 12px; text-decoration: none; font-size: 14px; font-weight: 600;
    background: #181C20; border: 1px solid #30363D; color: #F4F4F5;
  }}
  .btn-link:hover {{ border-color: #10B981; color: #34D399; }}
  .btn-primary {{
    width: 100%; padding: 12px 16px; border-radius: 12px; border: none; cursor: pointer;
    background: #10B981; color: #052E1E; font-size: 15px; font-weight: 700; margin-top: 4px;
  }}
  .btn-primary:disabled {{ opacity: 0.55; cursor: not-allowed; }}
  .btn-secondary {{
    width: 100%; padding: 11px 16px; border-radius: 12px; cursor: pointer;
    background: #161A1E; border: 1px solid #30363D; color: #E4E4E7; font-size: 14px; font-weight: 600;
  }}
  .btn-secondary:hover {{ border-color: #34D399; color: #FFF; }}
  .divider {{
    display: flex; align-items: center; gap: 12px; margin: 20px 0 14px; color: #6B7280; font-size: 12px;
  }}
  .divider::before, .divider::after {{ content: ""; flex: 1; height: 1px; background: #262A30; }}
  .hint {{ margin-top: 8px; font-size: 12px; color: #71717A; text-align: center; }}
  .status {{
    margin-top: 16px; padding: 12px 14px; border-radius: 12px; font-size: 13px; line-height: 1.5; display: none;
  }}
  .status.ok {{ display: block; background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.45); color: #34D399; }}
  .status.err {{ display: block; background: rgba(239,68,68,0.14); border: 1px solid rgba(239,68,68,0.45); color: #FCA5A5; }}
</style>
</head>
<body>
  <div class="card">
    <div class="pill"><span class="dot"></span>LOCALHOST ONLY · ZERO CHAT LEAK</div>
    <h1>{html.escape(title)}</h1>
    <p class="sub">{html.escape(subtitle)}</p>
    {form_block}
    <div id="statusBox" class="status"></div>
  </div>
<script>
(() => {{
  const SESSION = "{safe_sid}";
  const CSRF = "{safe_csrf}";
  const PROVIDER = "{safe_provider}";
  const secretEl = document.getElementById("secretInput");
  const userEl = document.getElementById("userInput");
  const btnSubmit = document.getElementById("btnSubmit");
  const btnQr = document.getElementById("btnDesktopQr");
  const statusBox = document.getElementById("statusBox");
  let submitting = false;

  function showStatus(ok, msg) {{
    statusBox.className = "status " + (ok ? "ok" : "err");
    statusBox.textContent = msg;
  }}

  async function submitSecret() {{
    if (submitting) return;
    const secret = (secretEl?.value || "").trim();
    const username = (userEl?.value || "").trim();
    if (!secret) {{ showStatus(false, "请先粘贴凭据后再提交。"); return; }}
    if (PROVIDER === "kaggle" && !username) {{ showStatus(false, "请先填写 Kaggle 用户名。"); return; }}
    submitting = true;
    btnSubmit.disabled = true;
    showStatus(true, "正在本机安全校验并写入加密存储...");
    try {{
      const resp = await fetch("/auth/vault/submit", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ session: SESSION, csrf_token: CSRF, token: secret, username }}),
      }});
      const data = await resp.json();
      if (resp.ok && data.ok) {{
        if (secretEl) secretEl.value = "";
        showStatus(true, "✓ " + (data.message || "连接成功！现在可以直接关闭此页面，回到 Agent 继续。"));
      }} else {{
        showStatus(false, data.error || "校验失败，请检查令牌后重试。");
        btnSubmit.disabled = false;
      }}
    }} catch (err) {{
      showStatus(false, "连接本机服务失败，请确认 AetherHub 正在运行。");
      btnSubmit.disabled = false;
    }} finally {{
      submitting = false;
    }}
  }}

  btnSubmit?.addEventListener("click", submitSecret);
  if (PROVIDER === "modelscope" && secretEl) {{
    secretEl.addEventListener("paste", () => {{ setTimeout(() => {{ if (secretEl.value.trim().length >= 12) submitSecret(); }}, 80); }});
    secretEl.addEventListener("keydown", (e) => {{ if (e.key === "Enter") submitSecret(); }});
  }}
  btnQr?.addEventListener("click", async () => {{
    btnQr.disabled = true;
    showStatus(true, "正在弹出 AetherHub 桌面登录窗，请在窗口内扫码或手机验证码登录...");
    try {{
      const resp = await fetch("/auth/vault/desktop-login", {{
        method: "POST",
        headers: {{ "Content-Type": "application/json" }},
        body: JSON.stringify({{ session: SESSION, csrf_token: CSRF }}),
      }});
      const data = await resp.json();
      if (resp.ok && data.ok) {{
        showStatus(true, data.message || "桌面登录窗已打开，完成登录后可关闭本页并回到 Agent。");
      }} else {{
        showStatus(false, data.error || "无法弹出桌面登录窗。");
        btnQr.disabled = false;
      }}
    }} catch (err) {{
      showStatus(false, "请求桌面登录窗失败。");
      btnQr.disabled = false;
    }}
  }});
}})();
</script>
</body>
</html>"""


class AuthConciergeManager:
    """Stateful manager for zero-friction Agent-assisted authentication across all 4 cloud GPU providers."""

    def __init__(
        self,
        config: dict,
        *,
        root: Path | str = ROOT,
        on_authenticated: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.time,
        open_browser_fn: Callable[[str], bool] | None = None,
        display_fn: Callable[[], bool] | None = None,
    ) -> None:
        self.config = config
        self.root = Path(root)
        self._on_authenticated = on_authenticated
        self._clock = clock
        self._open_browser = open_browser_fn or safe_open_browser
        self._has_display = display_fn or has_local_display
        self._lock = threading.RLock()
        self._flows: dict[str, dict[str, Any]] = {}

    def _notify_authenticated(self, provider: str) -> None:
        if callable(self._on_authenticated):
            try:
                self._on_authenticated(provider)
            except Exception:
                pass

    def _prune_locked(self, now: float | None = None) -> None:
        cur = float(self._clock()) if now is None else float(now)
        expired_ids = [
            fid for fid, entry in self._flows.items()
            if cur >= float(entry.get('expires_at') or 0.0)
        ]
        for fid in expired_ids:
            entry = self._flows.pop(fid, None)
            if entry:
                srv = entry.get('_loopback_server')
                if srv is not None:
                    try:
                        srv.close()
                    except Exception:
                        pass
        while len(self._flows) > MAX_FLOWS:
            oldest_id = min(self._flows.items(), key=lambda kv: float(kv[1].get('created_at') or 0.0))[0]
            old = self._flows.pop(oldest_id, None)
            if old and old.get('_loopback_server') is not None:
                try:
                    old['_loopback_server'].close()
                except Exception:
                    pass

    def shutdown(self) -> None:
        with self._lock:
            for entry in list(self._flows.values()):
                srv = entry.get('_loopback_server')
                if srv is not None:
                    try:
                        srv.close()
                    except Exception:
                        pass
            self._flows.clear()

    def discover(self, *, auto_refresh_modelscope: bool = False) -> dict[str, Any]:
        return discover_providers(
            self.config,
            root=self.root,
            auto_refresh_modelscope=auto_refresh_modelscope,
        )

    def _effective_open_browser(self, open_browser: bool | None) -> bool:
        if open_browser is False:
            return False
        return bool(self._has_display())

    def start(
        self,
        provider: str,
        *,
        mode: str = 'auto',
        open_browser: bool | None = None,
        label: str = 'account1',
        site: str = 'china',
        server_base_url: str = '',
        force: bool = False,
    ) -> dict[str, Any]:
        clean_provider = str(provider or '').strip().lower()
        clean_mode = str(mode or 'auto').strip().lower()
        now = float(self._clock())

        if clean_provider in {'', 'all'}:
            return self.discover(auto_refresh_modelscope=True)

        if clean_provider not in {'radeon', 'colab', 'kaggle', 'modelscope'}:
            raise Attention(f'不支持的认证平台：{clean_provider!r}')

        display_ok = bool(self._has_display())
        should_open = self._effective_open_browser(open_browser)
        data_dir = _data_root(self.config, self.root)
        base_url = str(server_base_url or f"http://127.0.0.1:{int(self.config.get('port') or 18090)}").rstrip('/')

        with self._lock:
            self._prune_locked(now)

        # ---- 1. AMD Radeon Cloud (Official RCC Device Link) ----
        if clean_provider == 'radeon':
            if not force and compute_radeon_rcc.has_rcc_credential(self.config, root=data_dir):
                return {
                    'ok': True,
                    'provider': 'radeon',
                    'action': 'start',
                    'status': 'authenticated',
                    'authenticated': True,
                    'via': 'existing_rcc',
                    'message': 'Radeon Cloud 48GB 已处于登录状态，可直接部署。',
                }
            eff_site = site if site in {'china', 'global'} else 'china'
            res = compute_radeon_rcc.start_rcc_auth(self.config, site=eff_site, root=data_dir)
            tx_id = str(res.get('transaction_id') or '')
            v_url = str(res.get('verification_url') or '')
            opened = self._open_browser(v_url) if (should_open and v_url) else False
            with self._lock:
                self._flows[tx_id] = {
                    'flow_id': tx_id,
                    'provider': 'radeon',
                    'mode': 'device_link',
                    'status': 'pending',
                    'authenticated': False,
                    'transaction_id': tx_id,
                    'created_at': now,
                    'expires_at': now + FLOW_TTL_SEC,
                }
            return {
                'ok': True,
                'provider': 'radeon',
                'action': 'start',
                'mode': 'device_link',
                'status': 'pending',
                'authenticated': False,
                'flow_id': tx_id,
                'transaction_id': tx_id,
                'verification_url': v_url,
                'opened_browser': opened,
                'interval': res.get('interval') or 2,
                'next_step': (
                    'Browser opened to Radeon Cloud approval page. Ask the user to click Approve, '
                    f'then call aetherhub_auth_flow(provider="radeon", action="poll", flow_id="{tx_id}").'
                    if opened
                    else 'Ask the user to open verification_url and approve, '
                    f'then call aetherhub_auth_flow(provider="radeon", action="poll", flow_id="{tx_id}").'
                ),
            }

        # ---- 2. Google Colab (Loopback OAuth zero-paste OR remote_code fallback) ----
        if clean_provider == 'colab':
            use_loopback = (clean_mode == 'loopback') or (clean_mode == 'auto' and display_ok)
            if use_loopback:
                state = secrets.token_urlsafe(20)
                flow_holder: dict[str, str] = {'flow_id': '', 'colab_flow_id': ''}

                def _on_colab_code(code: str) -> tuple[bool, str]:
                    fid = flow_holder['flow_id']
                    cfid = flow_holder['colab_flow_id']
                    if not code:
                        with self._lock:
                            if fid in self._flows:
                                self._flows[fid]['status'] = 'failed'
                                self._flows[fid]['error'] = 'Google 授权被取消或未返回授权码。'
                        return False, 'Google 授权已取消。'
                    try:
                        done = compute_colab.complete_colab_oauth(self.config, cfid, code, root=data_dir)
                    except Exception as exc:
                        err_msg = str(exc)
                        with self._lock:
                            if fid in self._flows:
                                self._flows[fid]['status'] = 'failed'
                                self._flows[fid]['error'] = err_msg
                        return False, err_msg
                    with self._lock:
                        if fid in self._flows:
                            self._flows[fid]['status'] = 'authenticated'
                            self._flows[fid]['authenticated'] = True
                            self._flows[fid]['account'] = done.get('account')
                            self._flows[fid]['label'] = done.get('label')
                            self._flows[fid]['message'] = f'Google Colab 账号 [{done.get("label")}] 已完成授权！'
                    self._notify_authenticated('colab')
                    return True, f'Google Colab 账号 [{done.get("label")}] 已连接，现在可以关闭此标签页回到 Agent。'

                loop_srv = _LoopbackOAuthServer(expected_state=state, on_code=_on_colab_code, callback_path='/')
                redirect_uri = f'http://localhost:{loop_srv.port}/'
                try:
                    res = compute_colab.start_colab_oauth(
                        self.config,
                        label or 'account1',
                        root=data_dir,
                        redirect_uri=redirect_uri,
                        state=state,
                    )
                except Exception:
                    loop_srv.close()
                    raise

                fid = str(res.get('flow_id') or secrets.token_urlsafe(16))
                flow_holder['flow_id'] = fid
                flow_holder['colab_flow_id'] = fid
                auth_url = str(res.get('auth_url') or '')
                opened = self._open_browser(auth_url) if (should_open and auth_url) else False
                with self._lock:
                    self._flows[fid] = {
                        'flow_id': fid,
                        'provider': 'colab',
                        'mode': 'loopback',
                        'status': 'pending',
                        'authenticated': False,
                        'label': res.get('label'),
                        'account': res.get('account'),
                        'created_at': now,
                        'expires_at': now + FLOW_TTL_SEC,
                        '_loopback_server': loop_srv,
                    }
                return {
                    'ok': True,
                    'provider': 'colab',
                    'action': 'start',
                    'mode': 'loopback',
                    'status': 'pending',
                    'authenticated': False,
                    'flow_id': fid,
                    'label': res.get('label'),
                    'auth_url': auth_url,
                    'opened_browser': opened,
                    'interval': 2,
                    'next_step': (
                        'Browser opened to Google OAuth consent page (zero copy-paste loopback enabled). '
                        f'Ask the user to click Allow, then call aetherhub_auth_flow(provider="colab", action="poll", flow_id="{fid}").'
                    ),
                }

            # Remote / headless copy-paste fallback
            res = compute_colab.start_colab_oauth(self.config, label or 'account1', root=data_dir)
            fid = str(res.get('flow_id') or '')
            auth_url = str(res.get('auth_url') or '')
            with self._lock:
                self._flows[fid] = {
                    'flow_id': fid,
                    'provider': 'colab',
                    'mode': 'remote_code',
                    'status': 'pending',
                    'authenticated': False,
                    'label': res.get('label'),
                    'account': res.get('account'),
                    'created_at': now,
                    'expires_at': now + FLOW_TTL_SEC,
                }
            return {
                'ok': True,
                'provider': 'colab',
                'action': 'start',
                'mode': 'remote_code',
                'status': 'pending',
                'authenticated': False,
                'flow_id': fid,
                'label': res.get('label'),
                'auth_url': auth_url,
                'opened_browser': False,
                'next_step': (
                    'Ask the user to open auth_url, approve Google OAuth, and paste the one-time authorization code, '
                    f'then call aetherhub_auth_flow(provider="colab", action="complete", flow_id="{fid}", code=...).'
                ),
            }

        # ---- 3. Kaggle (Auto-reuse -> Official Loopback OAuth -> Local Vault / Remote Fallback) ----
        if clean_provider == 'kaggle':
            kg_ok, kg_via = _discover_kaggle_credential()
            if not force and kg_ok:
                return {
                    'ok': True,
                    'provider': 'kaggle',
                    'action': 'start',
                    'status': 'authenticated',
                    'authenticated': True,
                    'via': kg_via,
                    'message': f'已自动发现本机 Kaggle 凭据（{kg_via}），无需重新登录。',
                }

            use_loopback = (clean_mode == 'loopback') or (clean_mode == 'auto' and display_ok)
            if use_loopback:
                fid = f'kg_{secrets.token_urlsafe(12)}'
                state_holder: dict[str, str] = {'state': ''}

                def _on_kaggle_code(code: str) -> tuple[bool, str]:
                    if not code:
                        with self._lock:
                            if fid in self._flows:
                                self._flows[fid]['status'] = 'failed'
                                self._flows[fid]['error'] = 'Kaggle 授权被取消。'
                        return False, 'Kaggle 授权已取消。'
                    try:
                        done = compute_auth_sync.finish_kaggle_headless_oauth(self.config, code, root=data_dir)
                    except Exception as exc:
                        err_msg = str(exc)
                        with self._lock:
                            if fid in self._flows:
                                self._flows[fid]['status'] = 'failed'
                                self._flows[fid]['error'] = err_msg
                        return False, err_msg
                    with self._lock:
                        if fid in self._flows:
                            self._flows[fid]['status'] = 'authenticated'
                            self._flows[fid]['authenticated'] = True
                            self._flows[fid]['username'] = done.get('username')
                            self._flows[fid]['message'] = done.get('message') or 'Kaggle 授权完成！'
                    self._notify_authenticated('kaggle')
                    return True, f'Kaggle 账号 [{done.get("username")}] 已连接，现在可以关闭此标签页回到 Agent。'

                # Bind 8000..9000 loopback port matching official KaggleOAuth._run_oauth_flow
                loop_srv = _LoopbackOAuthServer(
                    expected_state='__pending__',
                    on_code=_on_kaggle_code,
                    preferred_ports=tuple(range(8000, 9001)),
                    callback_path='/',
                )
                redirect_uri = f'http://localhost:{loop_srv.port}'
                try:
                    res = compute_auth_sync.start_kaggle_headless_oauth(
                        self.config,
                        root=data_dir,
                        redirect_uri=redirect_uri,
                    )
                    loop_srv.expected_state = str(res.get('state') or '')
                    state_holder['state'] = loop_srv.expected_state
                except Attention as exc:
                    loop_srv.close()
                    # If kaggle SDK is not installed, gracefully offer localhost secret vault + CLI fallback
                    if '未安装 kaggle SDK' in str(exc):
                        return self._start_local_vault(
                            provider='kaggle',
                            base_url=base_url,
                            should_open=should_open,
                            now=now,
                            fallback_cmd='aetherhub auth kaggle --start',
                        )
                    raise
                except Exception:
                    loop_srv.close()
                    raise

                auth_url = str(res.get('auth_url') or '')
                opened = self._open_browser(auth_url) if (should_open and auth_url) else False
                with self._lock:
                    self._flows[fid] = {
                        'flow_id': fid,
                        'provider': 'kaggle',
                        'mode': 'loopback',
                        'status': 'pending',
                        'authenticated': False,
                        'created_at': now,
                        'expires_at': now + FLOW_TTL_SEC,
                        '_loopback_server': loop_srv,
                    }
                return {
                    'ok': True,
                    'provider': 'kaggle',
                    'action': 'start',
                    'mode': 'loopback',
                    'status': 'pending',
                    'authenticated': False,
                    'flow_id': fid,
                    'auth_url': auth_url,
                    'opened_browser': opened,
                    'interval': 2,
                    'command': 'aetherhub auth kaggle --start',
                    'next_step': (
                        'Browser opened to Kaggle official OAuth page (zero copy-paste loopback enabled). '
                        f'Ask the user to approve, then call aetherhub_auth_flow(provider="kaggle", action="poll", flow_id="{fid}").'
                    ),
                }

            # Headless Kaggle fallback: try official 2-step OAuth URL, else safe CLI guidance
            try:
                res = compute_auth_sync.start_kaggle_headless_oauth(self.config, root=data_dir)
                fid = f'kg_{secrets.token_urlsafe(12)}'
                with self._lock:
                    self._flows[fid] = {
                        'flow_id': fid,
                        'provider': 'kaggle',
                        'mode': 'remote_code',
                        'status': 'pending',
                        'authenticated': False,
                        'created_at': now,
                        'expires_at': now + FLOW_TTL_SEC,
                    }
                return {
                    'ok': True,
                    'provider': 'kaggle',
                    'action': 'start',
                    'mode': 'remote_code',
                    'status': 'pending',
                    'authenticated': False,
                    'flow_id': fid,
                    'auth_url': res.get('auth_url'),
                    'opened_browser': False,
                    'command': 'aetherhub auth kaggle --start',
                    'next_step': (
                        'Ask the user to open auth_url, approve Kaggle OAuth, and supply the verification code '
                        f'via aetherhub_auth_flow(provider="kaggle", action="complete", flow_id="{fid}", code=...).'
                    ),
                }
            except Attention:
                return {
                    'ok': True,
                    'provider': 'kaggle',
                    'action': 'cli_required',
                    'mode': 'cli',
                    'status': 'cli_required',
                    'authenticated': False,
                    'command': 'aetherhub auth kaggle --start',
                    'note': 'Run the official two-step Kaggle OAuth CLI (or pass --key-file kaggle.json) in your terminal so credentials never enter chat.',
                }

        # ---- 4. ModelScope (Auto-reuse -> Dual-Lane 127.0.0.1 Local Vault -> Headless CLI/QR) ----
        ms_tok = compute_ms.has_modelscope_access_token(self.config, root=data_dir)
        ms_cookie_file = Path(self.config.get('image_root') or (data_dir / 'private' / 'modelscope-image')) / 'private' / 'modelscope-login.dpapi.json'
        ms_cookie = ms_cookie_file.is_file() and ms_cookie_file.stat().st_size > 2
        if not force and (ms_tok or ms_cookie):
            if ms_tok and not ms_cookie:
                compute_ms.refresh_modelscope_session_from_token(self.config, root=data_dir)
            return {
                'ok': True,
                'provider': 'modelscope',
                'action': 'start',
                'status': 'authenticated',
                'authenticated': True,
                'via': 'access_token' if ms_tok else 'cookie',
                'message': '魔搭 ModelScope（192G AMD + 24G NVIDIA）已处于登录状态。',
            }

        use_vault = (clean_mode == 'local_vault') or (clean_mode == 'auto' and display_ok)
        if use_vault:
            return self._start_local_vault(
                provider='modelscope',
                base_url=base_url,
                should_open=should_open,
                now=now,
                fallback_cmd='echo "<TOKEN>" | aetherhub auth modelscope --token-stdin',
            )

        return {
            'ok': True,
            'provider': 'modelscope',
            'action': 'cli_required',
            'mode': 'cli_or_qr',
            'status': 'cli_required',
            'authenticated': False,
            'token_page_url': 'https://modelscope.cn/my/access/token',
            'command': 'echo "<TOKEN>" | aetherhub auth modelscope --token-stdin',
            'qr_command': 'aetherhub auth modelscope --qr',
            'note': 'For security, never paste ModelScope Access Tokens into chat. Run the stdin command directly in your terminal (covers both NVIDIA 24G and AMD 192G with automatic session refresh).',
        }

    def _start_local_vault(
        self,
        *,
        provider: str,
        base_url: str,
        should_open: bool,
        now: float,
        fallback_cmd: str,
    ) -> dict[str, Any]:
        session_id = secrets.token_urlsafe(24)
        csrf_token = secrets.token_urlsafe(24)
        vault_url = f'{base_url}/auth/vault?session={session_id}'
        with self._lock:
            self._flows[session_id] = {
                'flow_id': session_id,
                'provider': provider,
                'mode': 'local_vault',
                'status': 'pending',
                'authenticated': False,
                'csrf_token': csrf_token,
                'attempts': 0,
                'created_at': now,
                'expires_at': now + FLOW_TTL_SEC,
            }
        opened = self._open_browser(vault_url) if should_open else False
        return {
            'ok': True,
            'provider': provider,
            'action': 'start',
            'mode': 'local_vault',
            'status': 'pending',
            'authenticated': False,
            'flow_id': session_id,
            'vault_url': vault_url,
            'token_page_url': 'https://modelscope.cn/my/access/token' if provider == 'modelscope' else 'https://www.kaggle.com/settings/account',
            'desktop_webview_available': builtin_browser.is_available(),
            'opened_browser': opened,
            'interval': 2,
            'command': fallback_cmd,
            'next_step': (
                f'Opened local zero-leak setup page ({vault_url}). Ask the user to paste their token there '
                '(or click the desktop QR login button) — never ask them to paste secrets in chat — '
                f'then call aetherhub_auth_flow(provider="{provider}", action="poll", flow_id="{session_id}").'
            ),
        }

    def get_vault_page(self, session_id: str) -> str:
        sid = str(session_id or '').strip()
        with self._lock:
            self._prune_locked()
            entry = self._flows.get(sid)
            if not entry or entry.get('mode') != 'local_vault':
                raise Attention('该一次性安全登录页已过期或已完成，请在 Agent 中重新发起登录。')
            provider = str(entry['provider'])
            csrf = str(entry['csrf_token'])
        return render_local_vault_html(
            session_id=sid,
            csrf_token=csrf,
            provider=provider,
            desktop_webview_available=(provider == 'modelscope' and _desktop_qr_available()),
        )

    def submit_vault_secret(
        self,
        *,
        session_id: str,
        csrf_token: str,
        token: str,
        username: str = '',
    ) -> dict[str, Any]:
        sid = str(session_id or '').strip()
        csrf = str(csrf_token or '').strip()
        with self._lock:
            self._prune_locked()
            entry = self._flows.get(sid)
            if not entry or entry.get('mode') != 'local_vault':
                raise Attention('安全登录会话已过期或不存在，请重新发起登录。')
            if entry.get('authenticated'):
                return {'ok': True, 'authenticated': True, 'message': '该会话已完成登录。'}
            entry['attempts'] = int(entry.get('attempts') or 0) + 1
            if entry['attempts'] > MAX_VAULT_ATTEMPTS:
                self._flows.pop(sid, None)
                raise Attention('验证失败次数过多，该一次性会话已自动销毁。')
            if not csrf or not secrets.compare_digest(csrf, str(entry.get('csrf_token') or '')):
                raise Attention('安全校验令牌无效，请刷新页面后重试。')
            provider = str(entry['provider'])

        data_dir = _data_root(self.config, self.root)
        if provider == 'modelscope':
            res = compute_ms.login_modelscope_with_token(
                self.config,
                token,
                save_token=True,
                root=data_dir,
            )
            msg = str(res.get('message') or '魔搭已连接，已开启永久自动续登！')
        elif provider == 'kaggle':
            res = compute_auth_sync.configure_kaggle_headless(username, token)
            msg = f'Kaggle 账号 [{res.get("username")}] 凭据已安全写入 ~/.kaggle/kaggle.json！'
        else:
            raise Attention(f'不支持的本地安全录入平台：{provider}')

        with self._lock:
            cur_entry = self._flows.get(sid)
            if cur_entry is not None:
                cur_entry['status'] = 'authenticated'
                cur_entry['authenticated'] = True
                cur_entry['message'] = msg
                cur_entry['via'] = 'local_vault'
                # Invalidate CSRF immediately so single-use submission cannot be replayed
                cur_entry['csrf_token'] = ''
        self._notify_authenticated(provider)
        return {'ok': True, 'authenticated': True, 'provider': provider, 'message': msg}

    def trigger_vault_desktop_login(self, *, session_id: str, csrf_token: str) -> dict[str, Any]:
        sid = str(session_id or '').strip()
        csrf = str(csrf_token or '').strip()
        with self._lock:
            self._prune_locked()
            entry = self._flows.get(sid)
            if not entry or entry.get('mode') != 'local_vault':
                raise Attention('安全登录会话已过期或不存在。')
            if not csrf or not secrets.compare_digest(csrf, str(entry.get('csrf_token') or '')):
                raise Attention('安全校验令牌无效。')
            provider = str(entry['provider'])

        if provider != 'modelscope':
            raise Attention('仅魔搭支持本机扫码登录窗。')
        if not _desktop_qr_available():
            raise Attention('当前环境无可用桌面浏览器窗口，请使用上方的 Access Token 粘贴登录。')

        data_dir = _data_root(self.config, self.root)

        def _on_desktop_saved() -> None:
            with self._lock:
                cur_entry = self._flows.get(sid)
                if cur_entry is not None:
                    cur_entry['status'] = 'authenticated'
                    cur_entry['authenticated'] = True
                    cur_entry['via'] = 'desktop_webview' if builtin_browser.is_available() else 'chromium_qr'
                    cur_entry['message'] = '已通过本机魔搭登录窗完成扫码登录！'
                    cur_entry['csrf_token'] = ''
            self._notify_authenticated('modelscope')

        res = compute_ms.interactive_modelscope_login(
            data_dir,
            self.config,
            on_authenticated=_on_desktop_saved,
        )
        # If running headless daemon (no pywebview), interactive_modelscope_login opened a dedicated
        # Chrome/Edge window with remote-debugging-port=0. Spawn a bounded background watcher so the
        # user never needs a second manual click once QR login finishes!
        if not builtin_browser.is_available() and not res.get('authenticated'):
            def _watch_chromium_login() -> None:
                deadline = time.monotonic() + FLOW_TTL_SEC
                while time.monotonic() < deadline:
                    time.sleep(2.5)
                    with self._lock:
                        cur = self._flows.get(sid)
                        if cur is None or cur.get('authenticated'):
                            return
                    try:
                        chk = compute_ms.interactive_modelscope_login(data_dir, self.config)
                        if chk.get('authenticated'):
                            _on_desktop_saved()
                            return
                    except Exception:
                        continue
            threading.Thread(target=_watch_chromium_login, name='aetherhub-ms-qr-watch', daemon=True).start()
        elif res.get('authenticated'):
            _on_desktop_saved()

        return {
            'ok': bool(res.get('ok', True)),
            'provider': 'modelscope',
            'via': 'desktop_webview' if builtin_browser.is_available() else 'chromium_qr',
            'message': str(res.get('message') or '已弹出魔搭登录窗，完成扫码后 Agent 会自动接通！'),
        }

    def poll(self, flow_id: str, *, provider: str = '') -> dict[str, Any]:
        fid = str(flow_id or '').strip()
        if not fid:
            raise Attention('请提供 flow_id（或 radeon 的 transaction_id）以轮询登录状态。')
        with self._lock:
            self._prune_locked()
            entry = dict(self._flows[fid]) if fid in self._flows else None

        data_dir = _data_root(self.config, self.root)
        eff_provider = str((entry or {}).get('provider') or provider or '').strip().lower()

        if eff_provider == 'radeon':
            res = compute_radeon_rcc.poll_rcc_auth(self.config, transaction_id=fid, root=data_dir)
            authed = bool(res.get('authenticated'))
            if authed:
                with self._lock:
                    if fid in self._flows:
                        self._flows[fid]['status'] = 'authenticated'
                        self._flows[fid]['authenticated'] = True
                self._notify_authenticated('radeon')
            return {
                'ok': True,
                'provider': 'radeon',
                'action': 'poll',
                'flow_id': fid,
                'transaction_id': fid,
                'status': res.get('status') or ('authorized' if authed else 'pending'),
                'authenticated': authed,
                'message': res.get('message') or '',
            }

        if entry is None:
            return {
                'ok': False,
                'provider': eff_provider,
                'action': 'poll',
                'flow_id': fid,
                'status': 'expired',
                'authenticated': False,
                'message': '授权会话已过期或不存在，请重新调用 start。',
            }

        # For ModelScope local_vault, also check if user logged in externally in parallel
        if eff_provider == 'modelscope' and not entry.get('authenticated'):
            if compute_ms.has_modelscope_access_token(self.config, root=data_dir):
                with self._lock:
                    if fid in self._flows:
                        self._flows[fid]['status'] = 'authenticated'
                        self._flows[fid]['authenticated'] = True
                        self._flows[fid]['via'] = 'access_token'
                        entry = dict(self._flows[fid])
                self._notify_authenticated('modelscope')

        return {
            'ok': True,
            'provider': eff_provider,
            'action': 'poll',
            'flow_id': fid,
            'mode': entry.get('mode'),
            'status': entry.get('status') or 'pending',
            'authenticated': bool(entry.get('authenticated')),
            'label': entry.get('label'),
            'account': entry.get('account'),
            'username': entry.get('username'),
            'via': entry.get('via') or entry.get('mode'),
            'message': entry.get('message') or entry.get('error') or '',
        }

    def complete(self, flow_id: str, code: str, *, provider: str = '') -> dict[str, Any]:
        fid = str(flow_id or '').strip()
        clean_code = str(code or '').strip()
        if not fid or not clean_code:
            raise Attention('完成授权需要提供 flow_id 和一次性授权码 code。')
        with self._lock:
            self._prune_locked()
            entry = dict(self._flows[fid]) if fid in self._flows else None
        eff_provider = str((entry or {}).get('provider') or provider or 'colab').strip().lower()
        data_dir = _data_root(self.config, self.root)

        if eff_provider == 'colab':
            res = compute_colab.complete_colab_oauth(self.config, fid, clean_code, root=data_dir)
            with self._lock:
                old = self._flows.pop(fid, None)
                if old and old.get('_loopback_server') is not None:
                    old['_loopback_server'].close()
            self._notify_authenticated('colab')
            return {
                'ok': True,
                'provider': 'colab',
                'action': 'complete',
                'flow_id': fid,
                'authenticated': bool(res.get('ok', True)),
                'label': res.get('label'),
                'account': res.get('account'),
            }

        if eff_provider == 'kaggle':
            res = compute_auth_sync.finish_kaggle_headless_oauth(self.config, clean_code, root=data_dir)
            with self._lock:
                old = self._flows.pop(fid, None)
                if old and old.get('_loopback_server') is not None:
                    old['_loopback_server'].close()
            self._notify_authenticated('kaggle')
            return {
                'ok': True,
                'provider': 'kaggle',
                'action': 'complete',
                'flow_id': fid,
                'authenticated': bool(res.get('ok', True)),
                'username': res.get('username'),
                'message': res.get('message') or '',
            }

        raise Attention(f'{eff_provider} 不支持 action="complete"，请改用 action="poll"。')
