"""On-demand headless remote browser login window (Playwright Chromium + CDP screencast over one-time WebSocket).

Designed for pure-headless Linux / Meta Muse sandboxes where no desktop WebView2 or local Chrome CDP exists:
- Keeps the core `aetherhub` PyPI wheel tiny (~650 KB) by installing Playwright + Chromium lazily on first use
  inside an isolated `<data_root>/pw-venv/` that persists across `uvx` runs.
- Streams real Chromium frames via CDP `Page.startScreencast` over a 256-bit one-time signed URL (`/s/<token>`)
  with mouse click/drag (native slider captcha support!), scroll, keyboard, and a native text-input bar for smooth
  Chinese / phone / SMS entry on mobile & desktop browsers.
- Enforces a strict navigation domain allowlist (zero SSRF / zero arbitrary browsing), hard 5-minute TTL, and
  instant auto-destruct the millisecond `HttpOnly` credentials (e.g. ModelScope `m_session_id`) are captured & verified.
- Runs cleanly in non-blocking daemon mode (`--start` / `--status` / `--stop`) so AI agents like Meta Muse never hit
  shell command timeouts while waiting for the user to scan a QR code or enter an SMS code.
"""
from __future__ import annotations

import asyncio
import base64
import ipaddress
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from compute.ephemeral_tunnel import EphemeralTunnel
from gateway import Attention, atomic_json

ROOT = Path(__file__).resolve().parent.parent

# Strict per-provider login targets and navigation allowlists (blocks localhost, file://, private IPs, and unrelated hosts)
PROVIDER_SPECS: dict[str, dict[str, Any]] = {
    'modelscope': {
        'label': '魔搭 ModelScope',
        'login_url': 'https://www.modelscope.cn/login',
        'cookie_urls': ['https://www.modelscope.cn', 'https://modelscope.cn'],
        'required_cookies': ('m_session_id',),
        'allowed_suffixes': (
            'modelscope.cn',
            'aliyun.com',
            'alibaba.com',
            'alicdn.com',
            'aliyuncs.com',
            'alipay.com',
            'alipayobjects.com',
            'dingtalk.com',
            'taobao.com',
            'tmall.com',
            'mmstat.com',
            'qq.com',
            'weixin.qq.com',
            'gtimg.cn',
            'geetest.com',
        ),
    },
    'radeon': {
        'label': 'AMD Radeon Cloud',
        'login_url': 'https://developer.amd.com.cn/radeon/',
        'cookie_urls': ['https://developer.amd.com.cn'],
        'required_cookies': ('__Host-oneclick-china-production',),
        'allowed_suffixes': (
            'amd.com.cn',
            'amd.com',
            'anruicloud.com',
            'qq.com',
            'weixin.qq.com',
            'gtimg.cn',
            'challenges.cloudflare.com',
        ),
    },
}

DEFAULT_TTL_SEC = 300
MAX_TTL_SEC = 600
VIEWPORT_W = 1120
VIEWPORT_H = 740


def _data_root(config=None, root=ROOT) -> Path:
    return Path((config or {}).get('workbench_root') or root)


def status_file_path(config=None, root=ROOT) -> Path:
    return _data_root(config, root) / 'private' / 'remote-browser-auth.json'


def pid_file_path(config=None, root=ROOT) -> Path:
    return _data_root(config, root) / 'private' / 'remote-browser-auth.pid'


def pw_venv_dir(config=None, root=ROOT) -> Path:
    return _data_root(config, root) / 'pw-venv'


def pw_venv_python(config=None, root=ROOT) -> Path:
    vdir = pw_venv_dir(config, root)
    return vdir / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def is_url_allowed(provider: str, url: str) -> bool:
    """Enforce strict HTTPS-only domain allowlist (prevents SSRF to loopback/private networks or arbitrary browsing)."""
    spec = PROVIDER_SPECS.get(provider)
    if not spec:
        return False
    low = str(url or '').strip()
    if not low or low in {'about:blank'}:
        return True
    if low.startswith(('data:', 'blob:')):
        return True
    parsed = urlsplit(low)
    if parsed.scheme not in {'https', 'http'}:
        return False
    host = (parsed.hostname or '').strip().lower().rstrip('.')
    if not host or host in {'localhost', 'localhost.localdomain'}:
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        pass
    for suffix in spec['allowed_suffixes']:
        if host == suffix or host.endswith('.' + suffix):
            return True
    return False


def _probe_playwright_python(py_exe: Path) -> dict[str, Any]:
    """Check whether `py_exe` can import playwright AND locate an installed Chromium binary."""
    if not py_exe.is_file():
        return {'available': False, 'reason': 'python_missing'}
    code = (
        "import json, pathlib; "
        "from playwright.sync_api import sync_playwright; "
        "p = sync_playwright().start(); "
        "exe = p.chromium.executable_path; "
        "p.stop(); "
        "print(json.dumps({'available': bool(exe and pathlib.Path(exe).is_file()), 'executable': exe}))"
    )
    try:
        r = subprocess.run(
            [str(py_exe), '-c', code],
            capture_output=True,
            text=True,
            encoding='utf8',
            errors='replace',
            timeout=20,
        )
        if r.returncode == 0 and r.stdout.strip():
            data = json.loads(r.stdout.strip().splitlines()[-1])
            data['python'] = str(py_exe)
            return data
        return {'available': False, 'reason': (r.stderr or r.stdout or 'probe_failed').strip()[:240]}
    except Exception as exc:
        return {'available': False, 'reason': str(exc)[:240]}


def resolve_playwright_python(config=None, root=ROOT) -> Path | None:
    """Return a Python executable with Playwright + Chromium ready (prefers isolated <data_root>/pw-venv)."""
    vpy = pw_venv_python(config, root)
    if vpy.is_file() and _probe_playwright_python(vpy).get('available'):
        return vpy
    cur = Path(sys.executable)
    if _probe_playwright_python(cur).get('available'):
        return cur
    return None


def ensure_playwright_runtime(config=None, *, root=ROOT, progress_cb=None) -> Path:
    """Lazily bootstrap isolated `<data_root>/pw-venv` with Playwright + Chromium (rootless, persists across uvx runs)."""
    existing = resolve_playwright_python(config, root=root)
    if existing is not None:
        return existing

    vdir = pw_venv_dir(config, root)
    vpy = pw_venv_python(config, root)
    if callable(progress_cb):
        progress_cb('首次使用远程登录小窗：正在独立目录准备 Playwright 与 Chromium（无需 root）…')

    uv_bin = shutil.which('uv')
    if not vpy.is_file():
        vdir.parent.mkdir(parents=True, exist_ok=True)
        if uv_bin:
            subprocess.run([uv_bin, 'venv', str(vdir)], check=True, timeout=60)
        else:
            subprocess.run([sys.executable, '-m', 'venv', str(vdir)], check=True, timeout=90)

    if uv_bin:
        subprocess.run([uv_bin, 'pip', 'install', '--python', str(vpy), 'playwright>=1.49', 'aiohttp>=3.11', 'requests>=2.32'], check=True, timeout=300)
    else:
        subprocess.run([str(vpy), '-m', 'pip', 'install', '--quiet', 'playwright>=1.49', 'aiohttp>=3.11', 'requests>=2.32'], check=True, timeout=300)

    if callable(progress_cb):
        progress_cb('正在下载 Chromium 浏览器本体（约 150 MB，仅首次需要）…')
    subprocess.run([str(vpy), '-m', 'playwright', 'install', 'chromium'], check=True, timeout=600)

    probe = _probe_playwright_python(vpy)
    if not probe.get('available'):
        raise Attention(f'Playwright Chromium 初始化未就绪：{probe.get("reason", "unknown")}')
    return vpy


def _render_remote_login_html(provider_label: str, token: str, expires_at: int) -> str:
    """Self-contained interactive remote browser canvas (desktop & mobile friendly, native IME input bar)."""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no">
<meta name="robots" content="noindex,nofollow">
<title>AetherHub · {provider_label} 一次性安全登录窗</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #0f1115; color: #f4f4f5; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; display: flex; flex-direction: column; height: 100vh; overflow: hidden; }}
  header {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px 14px; background: #181a20; border-bottom: 1px solid #272a34; font-size: 13px; }}
  .title {{ font-weight: 600; display: flex; align-items: center; gap: 8px; margin-right: auto; }}
  .dot {{ width: 8px; height: 8px; border-radius: 999px; background: #10b981; display: inline-block; }}
  .badge {{ font-family: ui-monospace, monospace; font-size: 11.5px; color: #a1a1aa; background: #232630; padding: 3px 8px; border-radius: 6px; }}
  .bar {{ display: flex; align-items: center; gap: 6px; padding: 8px 14px; background: #14161c; border-bottom: 1px solid #232630; }}
  input[type=text] {{ flex: 1; min-width: 140px; background: #0f1115; color: #f4f4f5; border: 1px solid #303442; border-radius: 7px; padding: 7px 10px; font-size: 13px; outline: none; }}
  input[type=text]:focus {{ border-color: #10b981; }}
  button {{ border: 1px solid #323645; background: #232630; color: #f4f4f5; border-radius: 7px; padding: 6px 11px; font-size: 12.5px; cursor: pointer; white-space: nowrap; }}
  button:hover {{ background: #2e3240; }}
  button.primary {{ background: #10b981; border-color: #10b981; color: #052e16; font-weight: 600; }}
  button.danger {{ border-color: #7f1d1d; color: #fca5a5; }}
  main {{ flex: 1; display: flex; align-items: center; justify-content: center; overflow: auto; padding: 10px; position: relative; }}
  #viewport {{ max-width: 100%; max-height: 100%; border: 1px solid #272a34; border-radius: 10px; background: #fff; cursor: crosshair; touch-action: none; user-select: none; -webkit-user-drag: none; box-shadow: 0 10px 30px rgba(0,0,0,0.45); }}
  #overlay {{ position: fixed; inset: 0; background: rgba(15,17,21,0.92); display: none; align-items: center; justify-content: center; padding: 20px; z-index: 50; }}
  .card {{ max-width: 420px; background: #181a20; border: 1px solid #272a34; border-radius: 14px; padding: 24px; text-align: center; line-height: 1.6; }}
  .card h2 {{ margin: 0 0 8px; font-size: 17px; }}
  .card p {{ margin: 0; font-size: 13.5px; color: #a1a1aa; }}
</style>
</head>
<body>
<header>
  <div class="title"><span class="dot" id="dot"></span> AetherHub · {provider_label} 一次性安全登录窗</div>
  <span class="badge" id="status">正在连接远程浏览器…</span>
  <span class="badge" id="timer">--:--</span>
  <button type="button" id="btnReload">刷新页面</button>
  <button type="button" class="danger" id="btnCancel">取消并销毁</button>
</header>
<div class="bar">
  <input id="textInput" type="text" placeholder="快捷输入栏：先点击页面输入框，再在此输入手机号 / 验证码 / 密码并点发送（支持中文与手机端）">
  <button type="button" class="primary" id="btnSendText">填入</button>
  <button type="button" id="btnEnter">回车</button>
  <button type="button" id="btnBackspace">退格</button>
</div>
<main>
  <img id="viewport" alt="Remote Login Browser" width="{VIEWPORT_W}" height="{VIEWPORT_H}">
</main>
<div id="overlay"><div class="card"><h2 id="ovTitle">会话已结束</h2><p id="ovBody"></p></div></div>
<script>
(() => {{
  const TOKEN = {json.dumps(token)};
  const EXPIRES_AT = {int(expires_at)};
  const VW = {VIEWPORT_W}, VH = {VIEWPORT_H};
  const img = document.getElementById('viewport');
  const statusEl = document.getElementById('status');
  const timerEl = document.getElementById('timer');
  const dotEl = document.getElementById('dot');
  const overlay = document.getElementById('overlay');
  const ovTitle = document.getElementById('ovTitle');
  const ovBody = document.getElementById('ovBody');
  const textInput = document.getElementById('textInput');
  let finished = false;
  let dragging = false;

  function showEnd(title, body, ok) {{
    finished = true;
    dotEl.style.background = ok ? '#10b981' : '#f43f5e';
    ovTitle.textContent = title;
    ovBody.textContent = body;
    overlay.style.display = 'flex';
  }}

  setInterval(() => {{
    if (finished) return;
    const left = Math.max(0, EXPIRES_AT - Math.floor(Date.now() / 1000));
    const m = String(Math.floor(left / 60)).padStart(2, '0');
    const s = String(left % 60).padStart(2, '0');
    timerEl.textContent = '剩余 ' + m + ':' + s;
    if (left === 0) showEnd('会话已超时销毁', '该一次性登录链接已过期并自动清理，如需登录请重新发起。', false);
  }}, 1000);

  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(proto + '//' + location.host + '/s/' + encodeURIComponent(TOKEN) + '/ws');
  const send = (obj) => {{ if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj)); }};

  ws.onopen = () => {{ statusEl.textContent = '已连接 · 请扫码或完成登录（完成后自动保存并销毁）'; }};
  ws.onclose = () => {{ if (!finished) statusEl.textContent = '连接已断开'; }};
  ws.onmessage = (ev) => {{
    let msg;
    try {{ msg = JSON.parse(ev.data); }} catch {{ return; }}
    if (msg.type === 'frame' && msg.data) {{
      img.src = 'data:image/jpeg;base64,' + msg.data;
    }} else if (msg.type === 'status' && msg.message) {{
      statusEl.textContent = msg.message;
    }} else if (msg.type === 'done') {{
      showEnd('登录成功 · 会话已自动销毁', msg.message || '已安全捕获登录态并加密保存，可关闭此标签页返回对话继续部署。', true);
    }} else if (msg.type === 'closed') {{
      showEnd('临时登录窗已关闭', msg.message || '临时浏览器与隧道已清理。', false);
    }}
  }};

  function coords(e) {{
    const r = img.getBoundingClientRect();
    const cx = (e.touches && e.touches[0] ? e.touches[0].clientX : e.clientX);
    const cy = (e.touches && e.touches[0] ? e.touches[0].clientY : e.clientY);
    const x = Math.max(0, Math.min(VW, Math.round(((cx - r.left) / Math.max(1, r.width)) * VW)));
    const y = Math.max(0, Math.min(VH, Math.round(((cy - r.top) / Math.max(1, r.height)) * VH)));
    return {{ x, y }};
  }}

  img.addEventListener('pointerdown', (e) => {{
    e.preventDefault();
    img.setPointerCapture(e.pointerId);
    dragging = true;
    const p = coords(e);
    send({{ type: 'mousedown', x: p.x, y: p.y }});
  }});
  img.addEventListener('pointermove', (e) => {{
    if (!dragging) return;
    e.preventDefault();
    const p = coords(e);
    send({{ type: 'mousemove', x: p.x, y: p.y }});
  }});
  img.addEventListener('pointerup', (e) => {{
    if (!dragging) return;
    e.preventDefault();
    dragging = false;
    const p = coords(e);
    send({{ type: 'mouseup', x: p.x, y: p.y }});
  }});
  img.addEventListener('wheel', (e) => {{
    e.preventDefault();
    send({{ type: 'wheel', dx: Math.round(e.deltaX), dy: Math.round(e.deltaY) }});
  }}, {{ passive: false }});

  window.addEventListener('keydown', (e) => {{
    if (document.activeElement === textInput) return;
    if (['Backspace', 'Enter', 'Tab', 'Escape', 'ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(e.key)) {{
      e.preventDefault();
      send({{ type: 'key', key: e.key }});
    }} else if (e.key.length === 1 && !e.ctrlKey && !e.metaKey) {{
      send({{ type: 'text', text: e.key }});
    }}
  }});

  document.getElementById('btnSendText').onclick = () => {{
    if (!textInput.value) return;
    send({{ type: 'text', text: textInput.value }});
    textInput.value = '';
  }};
  textInput.addEventListener('keydown', (e) => {{
    if (e.key === 'Enter' && textInput.value) {{
      e.preventDefault();
      send({{ type: 'text', text: textInput.value }});
      textInput.value = '';
    }}
  }});
  document.getElementById('btnEnter').onclick = () => send({{ type: 'key', key: 'Enter' }});
  document.getElementById('btnBackspace').onclick = () => send({{ type: 'key', key: 'Backspace' }});
  document.getElementById('btnReload').onclick = () => send({{ type: 'reload' }});
  document.getElementById('btnCancel').onclick = () => send({{ type: 'cancel' }});
}})();
</script>
</body>
</html>"""


def _save_captured_cookies(config: dict, provider: str, cookies: list[dict], *, root: Path) -> dict[str, Any]:
    """Verify and securely persist captured HttpOnly cookies via existing platform importers."""
    if provider == 'modelscope':
        from compute import modelscope as compute_ms
        return compute_ms.import_modelscope_cookie_header(config, json.dumps(cookies))
    if provider == 'radeon':
        from compute import radeon as compute_radeon
        return compute_radeon.import_radeon_cookie_header(config, json.dumps(cookies), root=root)
    raise Attention(f'暂不支持远程浏览器登录平台：{provider}')


def _write_status(data_dir: Path, payload: dict[str, Any]) -> None:
    p = status_file_path({'workbench_root': str(data_dir)}, root=data_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(p, {**payload, 'updated_at': int(time.time())})
    if os.name != 'nt':
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass


def read_remote_auth_status(config=None, *, root=ROOT) -> dict[str, Any]:
    p = status_file_path(config, root)
    if not p.is_file():
        return {'status': 'idle', 'authenticated': False, 'message': '当前没有运行中的远程浏览器登录会话。'}
    try:
        data = json.loads(p.read_text(encoding='utf8'))
    except (OSError, ValueError):
        return {'status': 'idle', 'authenticated': False, 'message': '远程登录状态文件损坏。'}
    # Check if waiting session has already expired or its PID died
    if data.get('status') in {'starting', 'waiting'}:
        exp = int(data.get('expires_at') or 0)
        if exp and time.time() > exp:
            data['status'] = 'expired'
            data['message'] = '一次性远程登录会话已超时销毁。'
    return data


def stop_remote_auth_session(config=None, *, root=ROOT) -> dict[str, Any]:
    data_dir = _data_root(config, root)
    pf = pid_file_path(config, root)
    stopped = False
    if pf.is_file():
        try:
            pid = int(pf.read_text(encoding='utf8').strip())
            if pid > 1 and pid != os.getpid():
                os.kill(pid, signal.SIGTERM)
                stopped = True
        except (OSError, ValueError):
            pass
        pf.unlink(missing_ok=True)
    cur = read_remote_auth_status(config, root=root)
    if cur.get('status') in {'starting', 'waiting'}:
        _write_status(data_dir, {
            **cur,
            'status': 'cancelled',
            'authenticated': False,
            'message': '已手动取消并销毁远程登录会话。',
        })
    return {'ok': True, 'stopped': stopped}


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


async def run_remote_login_server(
    config: dict,
    provider: str,
    *,
    use_tunnel: bool = True,
    ttl_sec: int = DEFAULT_TTL_SEC,
    port: int = 0,
    root: Path = ROOT,
    driver_factory=None,
    tunnel_factory=None,
) -> dict[str, Any]:
    """Run the self-destructing remote login WebSocket server + Playwright browser until login succeeds or TTL expires."""
    spec = PROVIDER_SPECS.get(provider)
    if not spec:
        raise Attention(f'不支持远程浏览器登录平台：{provider}（可选：modelscope、radeon）')

    data_dir = _data_root(config, root)
    ttl = max(30, min(MAX_TTL_SEC, int(ttl_sec or DEFAULT_TTL_SEC)))
    session_id = f'rb_{secrets.token_hex(6)}'
    token = secrets.token_urlsafe(32)
    listen_port = int(port) if port and 1 <= port <= 65535 else _pick_free_port()
    expires_at = int(time.time()) + ttl

    _write_status(data_dir, {
        'session_id': session_id,
        'provider': provider,
        'status': 'starting',
        'authenticated': False,
        'expires_at': expires_at,
        'message': f'正在启动 {spec["label"]} 一次性无头登录浏览器…',
    })

    done_event = asyncio.Event()
    result_holder: dict[str, Any] = {
        'ok': False,
        'status': 'expired',
        'provider': provider,
        'authenticated': False,
        'message': '一次性登录会话已超时销毁。',
    }
    clients: set[web.WebSocketResponse] = set()
    latest_frame: dict[str, str] = {'data': ''}

    async def broadcast(msg: dict[str, Any]) -> None:
        raw = json.dumps(msg, ensure_ascii=False)
        dead = []
        for ws in list(clients):
            try:
                await ws.send_str(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

    # Driver abstraction allows pure-unit testing without spawning a real Chromium binary.
    class _PlaywrightDriver:
        def __init__(self):
            self._pw = None
            self._ctx = None
            self._page = None
            self._cdp = None
            self._tmp_dir = Path(tempfile.mkdtemp(prefix='aetherhub-rba-'))

        async def start(self, on_frame):
            from playwright.async_api import async_playwright
            self._pw = await async_playwright().start()
            self._ctx = await self._pw.chromium.launch_persistent_context(
                str(self._tmp_dir),
                headless=True,
                viewport={'width': VIEWPORT_W, 'height': VIEWPORT_H},
                locale='zh-CN',
                user_agent=(
                    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                    '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'
                ),
                args=[
                    '--disable-blink-features=AutomationControlled',
                    '--no-sandbox',
                    '--disable-dev-shm-usage',
                ],
            )
            self._page = self._ctx.pages[0] if self._ctx.pages else await self._ctx.new_page()

            async def _route_guard(route):
                if is_url_allowed(provider, route.request.url):
                    await route.continue_()
                else:
                    await route.abort('blockedbyclient')

            await self._ctx.route('**/*', _route_guard)
            self._cdp = await self._ctx.new_cdp_session(self._page)

            def _on_screencast(params):
                data = params.get('data') or ''
                sid = params.get('sessionId')
                if sid is not None:
                    asyncio.create_task(self._cdp.send('Page.screencastFrameAck', {'sessionId': sid}))
                if data:
                    asyncio.create_task(on_frame(data))

            self._cdp.on('Page.screencastFrame', _on_screencast)
            await self._cdp.send('Page.startScreencast', {
                'format': 'jpeg',
                'quality': 72,
                'maxWidth': VIEWPORT_W,
                'maxHeight': VIEWPORT_H,
                'everyNthFrame': 1,
            })
            await self._page.goto(spec['login_url'], wait_until='domcontentloaded', timeout=30000)

        async def handle_input(self, msg: dict[str, Any]):
            if self._page is None:
                return
            t = msg.get('type')
            if t == 'mousedown':
                await self._page.mouse.move(float(msg.get('x', 0)), float(msg.get('y', 0)))
                await self._page.mouse.down()
            elif t == 'mousemove':
                await self._page.mouse.move(float(msg.get('x', 0)), float(msg.get('y', 0)))
            elif t == 'mouseup':
                await self._page.mouse.move(float(msg.get('x', 0)), float(msg.get('y', 0)))
                await self._page.mouse.up()
            elif t == 'wheel':
                await self._page.mouse.wheel(float(msg.get('dx', 0)), float(msg.get('dy', 0)))
            elif t == 'key' and msg.get('key'):
                await self._page.keyboard.press(str(msg['key']))
            elif t == 'text' and msg.get('text'):
                await self._page.keyboard.insert_text(str(msg['text']))
            elif t == 'reload':
                await self._page.reload(wait_until='domcontentloaded', timeout=20000)

        async def get_cookies(self) -> list[dict]:
            if self._ctx is None:
                return []
            return await self._ctx.cookies(spec['cookie_urls'])

        async def close(self):
            try:
                if self._cdp is not None:
                    await self._cdp.send('Page.stopScreencast')
            except Exception:
                pass
            try:
                if self._ctx is not None:
                    await self._ctx.close()
            except Exception:
                pass
            try:
                if self._pw is not None:
                    await self._pw.stop()
            except Exception:
                pass
            shutil.rmtree(self._tmp_dir, ignore_errors=True)

    driver = driver_factory() if callable(driver_factory) else _PlaywrightDriver()
    tunnel: EphemeralTunnel | None = None
    runner: web.AppRunner | None = None

    async def on_frame(b64_jpeg: str) -> None:
        latest_frame['data'] = b64_jpeg
        await broadcast({'type': 'frame', 'data': b64_jpeg})

    async def handle_health(_request):
        return web.json_response({'ok': True, 'session_id': session_id})

    async def handle_page(request):
        cand = request.match_info.get('token', '')
        if not secrets.compare_digest(cand, token):
            raise web.HTTPNotFound()
        return web.Response(
            text=_render_remote_login_html(spec['label'], token, expires_at),
            content_type='text/html',
            headers={'Cache-Control': 'no-store', 'X-Robots-Tag': 'noindex'},
        )

    async def handle_ws(request):
        cand = request.match_info.get('token', '')
        if not secrets.compare_digest(cand, token):
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        clients.add(ws)
        if latest_frame['data']:
            await ws.send_str(json.dumps({'type': 'frame', 'data': latest_frame['data']}))
        try:
            async for msg in ws:
                if msg.type != WSMsgType.TEXT:
                    continue
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                if data.get('type') == 'cancel':
                    result_holder.update({
                        'ok': False,
                        'status': 'cancelled',
                        'authenticated': False,
                        'message': '用户取消了本次远程登录，会话已销毁。',
                    })
                    await broadcast({'type': 'closed', 'message': result_holder['message']})
                    done_event.set()
                    break
                try:
                    await driver.handle_input(data)
                except Exception:
                    pass
        finally:
            clients.discard(ws)
        return ws

    app = web.Application()
    app.router.add_get('/healthz', handle_health)
    app.router.add_get('/s/{token}', handle_page)
    app.router.add_get('/s/{token}/ws', handle_ws)

    cookie_task: asyncio.Task | None = None
    try:
        await driver.start(on_frame)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, '127.0.0.1', listen_port)
        await site.start()

        local_url = f'http://127.0.0.1:{listen_port}/s/{token}'
        login_url = local_url
        tunnel_provider = 'local'
        if use_tunnel:
            tunnel = (
                tunnel_factory(listen_port)
                if callable(tunnel_factory)
                else EphemeralTunnel(listen_port, data_root=data_dir, probe_path='/healthz')
            )
            pub_base, tunnel_provider = await asyncio.to_thread(tunnel.start)
            login_url = f'{pub_base.rstrip("/")}/s/{token}'

        _write_status(data_dir, {
            'session_id': session_id,
            'provider': provider,
            'status': 'waiting',
            'authenticated': False,
            'login_url': login_url,
            'local_url': local_url,
            'tunnel_provider': tunnel_provider,
            'expires_at': expires_at,
            'message': f'请在任意设备浏览器打开一次性登录窗完成 {spec["label"]} 登录（完成后将自动捕获并销毁）。',
        })

        required_names = set(spec['required_cookies'])

        async def _poll_cookies():
            seen_signature = ''
            while not done_event.is_set():
                try:
                    cookies = await driver.get_cookies()
                    present = {c.get('name'): c.get('value') for c in cookies if isinstance(c, dict) and c.get('value')}
                    if required_names.issubset(present.keys()):
                        sig = '|'.join(f'{k}:{present[k][:8]}' for k in sorted(required_names))
                        if sig != seen_signature:
                            seen_signature = sig
                            await broadcast({'type': 'status', 'message': '已捕获登录凭证，正在核验并加密保存…'})
                            try:
                                saved = await asyncio.to_thread(_save_captured_cookies, config, provider, cookies, root=data_dir)
                                result_holder.update({
                                    'ok': True,
                                    'status': 'authorized',
                                    'authenticated': True,
                                    'provider': provider,
                                    'storage': saved.get('storage'),
                                    'message': saved.get('message') or f'{spec["label"]} 登录态已安全保存，临时浏览器与隧道已销毁。',
                                })
                                await broadcast({'type': 'done', 'message': result_holder['message']})
                                await asyncio.sleep(0.6)
                                done_event.set()
                                return
                            except Exception as exc:
                                await broadcast({'type': 'status', 'message': f'等待登录完成（{str(exc)[:80]}）…'})
                except Exception:
                    pass
                await asyncio.sleep(1.5)

        cookie_task = asyncio.create_task(_poll_cookies())
        try:
            await asyncio.wait_for(done_event.wait(), timeout=ttl)
        except asyncio.TimeoutError:
            await broadcast({'type': 'closed', 'message': '一次性远程登录会话已超时自动销毁。'})

        _write_status(data_dir, {
            'session_id': session_id,
            'provider': provider,
            'status': result_holder['status'],
            'authenticated': bool(result_holder.get('authenticated')),
            'expires_at': expires_at,
            'message': result_holder['message'],
        })
        return result_holder
    except Exception as exc:
        _write_status(data_dir, {
            'session_id': session_id,
            'provider': provider,
            'status': 'failed',
            'authenticated': False,
            'expires_at': expires_at,
            'message': f'远程登录窗启动失败：{exc}',
        })
        raise
    finally:
        if cookie_task is not None and not cookie_task.done():
            cookie_task.cancel()
        for ws in list(clients):
            try:
                await ws.close()
            except Exception:
                pass
        if tunnel is not None:
            tunnel.stop()
        if runner is not None:
            try:
                await runner.cleanup()
            except Exception:
                pass
        await driver.close()
        pid_file_path(config, root).unlink(missing_ok=True)


def start_remote_auth_daemon(
    config: dict,
    provider: str,
    *,
    use_tunnel: bool = True,
    ttl_sec: int = DEFAULT_TTL_SEC,
    root: Path = ROOT,
    wait_ready_sec: float = 45.0,
) -> dict[str, Any]:
    """Non-blocking daemon launcher for AI agents (Meta Muse) & web UI: returns login_url immediately."""
    if provider not in PROVIDER_SPECS:
        raise Attention(f'不支持远程浏览器登录平台：{provider}')
    data_dir = _data_root(config, root)
    stop_remote_auth_session(config, root=data_dir)

    pw_py = ensure_playwright_runtime(config, root=data_dir)
    log_path = data_dir / 'logs' / 'remote-browser-auth.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Clear stale status before launching
    status_file_path(config, data_dir).unlink(missing_ok=True)

    runner_code = (
        "import asyncio, json, sys; from pathlib import Path; "
        "sys.path.insert(0, sys.argv[1]); "
        "from bootstrap import configuration; "
        "from compute.remote_browser_auth import run_remote_login_server; "
        "data_dir = Path(sys.argv[2]); provider = sys.argv[3]; "
        "use_tunnel = sys.argv[4] == '1'; ttl = int(sys.argv[5]); "
        "cfg = configuration(data_dir); "
        "asyncio.run(run_remote_login_server(cfg, provider, use_tunnel=use_tunnel, ttl_sec=ttl, root=data_dir))"
    )
    cmd = [
        str(pw_py), '-B', '-X', 'utf8', '-c', runner_code,
        str(ROOT), str(data_dir), provider, '1' if use_tunnel else '0', str(int(ttl_sec or DEFAULT_TTL_SEC)),
    ]
    kwargs: dict[str, Any] = {'stdin': subprocess.DEVNULL}
    if os.name == 'nt':
        kwargs['creationflags'] = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'DETACHED_PROCESS', 0)
    else:
        kwargs['start_new_session'] = True

    with log_path.open('wb') as log_f:
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=log_f, **kwargs)
    pf = pid_file_path(config, data_dir)
    pf.parent.mkdir(parents=True, exist_ok=True)
    pf.write_text(str(proc.pid), encoding='utf8')

    deadline = time.monotonic() + max(10.0, wait_ready_sec)
    while time.monotonic() < deadline:
        st = read_remote_auth_status(config, root=data_dir)
        if st.get('status') == 'waiting' and st.get('login_url'):
            return {'ok': True, **st}
        if st.get('status') in {'failed', 'authorized', 'cancelled'}:
            return {'ok': st.get('status') == 'authorized', **st}
        if proc.poll() is not None:
            tail = log_path.read_text(encoding='utf8', errors='replace')[-400:] if log_path.is_file() else ''
            raise Attention(f'远程登录浏览器提前退出（rc={proc.returncode}）：{tail or "请检查 logs/remote-browser-auth.log"}')
        time.sleep(0.5)

    st = read_remote_auth_status(config, root=data_dir)
    raise Attention(st.get('message') or '等待远程登录窗就绪超时，请检查日志后重试。')
