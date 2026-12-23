"""Lightweight aiohttp WebUI & API wrapper around nihui/h3-ncnn-vulkan + pi-H3 2/4-step LoRA."""
import asyncio
import json
import os
from pathlib import Path
import time
import uuid

from aiohttp import web

ROOT = Path(__file__).resolve().parent


def build_h3_command(
    runtime_cfg: dict,
    *,
    prompt: str,
    mode: str = 't2va',
    preset: str = 'pi-h3-4step',
    size: str = '640,352',
    frames: int = 124,
    rough_mode: int = 0,
    seed: int = -1,
    vram_budget_mib: int | None = None,
    ram_budget_mib: int | None = None,
    output_path: str = 'output.webm',
    first_frame: str | None = None,
    last_frame: str | None = None,
):
    cmd = [
        runtime_cfg['binary'],
        '-g', '0',
        '-m', runtime_cfg['models_dir'],
        '-p', prompt.strip(),
        '-s', size,
        '-f', str(int(frames)),
    ]
    if mode == 'fl2va' and first_frame:
        cmd.extend(['-t', 'fl2va', '-i', first_frame])
        if last_frame:
            cmd.extend(['--last-image', last_frame])
    if int(rough_mode) > 0:
        cmd.extend(['--rough-mode', str(int(rough_mode))])
    if int(seed) >= 0:
        cmd.extend(['-r', str(int(seed))])

    if vram_budget_mib is None:
        vram_budget_mib = int(runtime_cfg.get('default_vram_budget_mib', 32768))
    if ram_budget_mib is None:
        ram_budget_mib = int(runtime_cfg.get('default_ram_budget_mib', 24576))
    if int(ram_budget_mib) > 0:
        cmd.extend(['--ram-budget', str(int(ram_budget_mib))])
    if int(vram_budget_mib) > 0:
        cmd.extend(['--vram-budget', str(int(vram_budget_mib))])

    loras = Path(runtime_cfg['loras_dir'])
    if preset == 'pi-h3-2step':
        cmd.extend(['--lora', str(loras / 'pi_h3_2step_adapter/diffusion_pytorch_model.safetensors')])
    elif preset == 'pi-h3-4step':
        cmd.extend(['--lora', str(loras / 'pi_h3_4step_adapter/diffusion_pytorch_model.safetensors')])
    cmd.extend(['-o', output_path])
    return cmd


INDEX_HTML = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>MiniMax-H3 · ncnn Vulkan + pi-H3 加速</title>
<style>
  :root{--bg:#0b0c10;--card:#14161d;--line:#262936;--fg:#f4f5f7;--muted:#8d93a5;--acc:#10b981;}
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
  .wrap{max-width:1120px;margin:0 auto;padding:24px;display:grid;grid-template-columns:420px 1fr;gap:20px}
  @media(max-width:900px){.wrap{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}
  h1{margin:0 0 6px;font-size:18px;display:flex;align-items:center;gap:8px}
  .pill{font-size:11px;padding:2px 8px;border-radius:99px;background:#10b98122;color:var(--acc);border:1px solid #10b98144}
  label{display:block;font-size:12px;color:var(--muted);margin:12px 0 6px}
  textarea,select,input{width:100%;background:#0e1016;color:var(--fg);border:1px solid var(--line);border-radius:9px;padding:9px 11px;font:inherit}
  textarea{min-height:92px;resize:vertical}
  .row{display:grid;grid-template-columns:1fr 1fr;gap:10px}
  button{width:100%;margin-top:16px;padding:11px;border:0;border-radius:10px;background:var(--acc);color:#04120c;font-weight:600;cursor:pointer;font-size:14px}
  button:disabled{opacity:.45;cursor:not-allowed}
  video{width:100%;border-radius:10px;background:#000;max-height:460px}
  pre{background:#090a0e;border:1px solid var(--line);border-radius:10px;padding:12px;font:12px/1.45 ui-monospace,Consolas,monospace;color:#b8c0d4;max-height:260px;overflow:auto;white-space:pre-wrap}
  .sub{font-size:12px;color:var(--muted);margin:0 0 12px}
  .dl{display:inline-block;margin-top:10px;color:var(--acc);text-decoration:none;font-size:13px}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>MiniMax-H3 ncnn <span class="pill">Vulkan + pi-H3</span></h1>
    <p class="sub">文生视频+立体声音频 · 支持首尾帧与 2/4 步加速 LoRA</p>
    <label>提示词 (Prompt)</label>
    <textarea id="prompt" placeholder="A red ceramic teapot with steam rising in warm morning sunlight, soft ambient kitchen sound."></textarea>
    <div class="row">
      <div>
        <label>推理加速模式</label>
        <select id="preset">
          <option value="pi-h3-4step" selected>pi-H3 4步加速（推荐）</option>
          <option value="pi-h3-2step">pi-H3 2步极速</option>
          <option value="base-50step">原版 50步 BF16</option>
        </select>
      </div>
      <div>
        <label>任务类型</label>
        <select id="mode">
          <option value="t2va" selected>文生视频+音频 (T2VA)</option>
          <option value="fl2va">首尾帧生视频 (FL2VA)</option>
        </select>
      </div>
    </div>
    <div id="frames-box" style="display:none">
      <div class="row">
        <div><label>首帧图片 (PNG/JPG)</label><input id="firstFrame" type="file" accept="image/*"/></div>
        <div><label>尾帧图片 (可选)</label><input id="lastFrame" type="file" accept="image/*"/></div>
      </div>
    </div>
    <div class="row">
      <div>
        <label>分辨率</label>
        <select id="size">
          <option value="640,352" selected>640 × 352（快）</option>
          <option value="832,480">832 × 480（均衡）</option>
          <option value="1280,736">1280 × 736（720p）</option>
          <option value="1920,1088">1920 × 1088（1080p）</option>
        </select>
      </div>
      <div>
        <label>帧数 (24 fps)</label>
        <select id="frames">
          <option value="56">56 帧 (2.3s)</option>
          <option value="73">73 帧 (3.0s)</option>
          <option value="124" selected>124 帧 (5.2s)</option>
          <option value="243">243 帧 (10.1s)</option>
        </select>
      </div>
    </div>
    <div class="row">
      <div>
        <label>Rough Mode (KV 复用加速)</label>
        <select id="rough">
          <option value="0" selected>0（无损）</option>
          <option value="1">1（轻度加速）</option>
          <option value="2">2（中度加速）</option>
          <option value="3">3（最快）</option>
        </select>
      </div>
      <div>
        <label>Seed (-1 随机)</label>
        <input id="seed" type="number" value="-1"/>
      </div>
    </div>
    <label>显存 / 内存预算（Radeon 48GB 容器防抖）</label>
    <select id="budget">
      <option value="32768,24576" selected>稳态推荐 · 32G VRAM / 24G RAM（零磁盘交换）</option>
      <option value="36864,24576">高性能 · 36G VRAM / 24G RAM</option>
      <option value="24576,24576">高余量 · 24G VRAM / 24G RAM</option>
      <option value="0,0">自动探测（不限制）</option>
    </select>
    <button id="go">生成视频 + 音频</button>
  </div>
  <div class="card">
    <h1 style="font-size:15px">输出结果与实时日志</h1>
    <p id="status" class="sub">就绪，等待提交任务</p>
    <div id="videoWrap"></div>
    <label>终端实时日志</label>
    <pre id="logs">等待运行…</pre>
  </div>
</div>
<script>
const modeEl = document.getElementById('mode');
const fbox = document.getElementById('frames-box');
modeEl.onchange = () => { fbox.style.display = modeEl.value === 'fl2va' ? 'block' : 'none'; };
const go = document.getElementById('go');
const statusEl = document.getElementById('status');
const logsEl = document.getElementById('logs');
const vwrap = document.getElementById('videoWrap');

go.onclick = async () => {
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) { alert('请输入提示词'); return; }
  go.disabled = true; statusEl.textContent = '正在提交任务…'; logsEl.textContent = ''; vwrap.innerHTML = '';
  try {
    const fd = new FormData();
    fd.append('prompt', prompt);
    fd.append('preset', document.getElementById('preset').value);
    fd.append('mode', modeEl.value);
    fd.append('size', document.getElementById('size').value);
    fd.append('frames', document.getElementById('frames').value);
    fd.append('rough_mode', document.getElementById('rough').value);
    fd.append('seed', document.getElementById('seed').value);
    const [vb, rb] = document.getElementById('budget').value.split(',');
    fd.append('vram_budget_mib', vb);
    fd.append('ram_budget_mib', rb);
    const ff = document.getElementById('firstFrame').files[0];
    const lf = document.getElementById('lastFrame').files[0];
    if (ff) fd.append('first_frame', ff);
    if (lf) fd.append('last_frame', lf);
    const res = await fetch('/api/generate', { method: 'POST', body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || '提交失败');
    const id = data.id;
    while (true) {
      await new Promise(r => setTimeout(r, 1500));
      const jr = await (await fetch('/api/jobs/' + id)).json();
      statusEl.textContent = `状态：${jr.state} · 用时 ${jr.elapsed_s}s` + (jr.error ? ` · ${jr.error}` : '');
      logsEl.textContent = (jr.logs || []).join('\n') || '运行中…';
      logsEl.scrollTop = logsEl.scrollHeight;
      if (jr.state === 'done') {
        vwrap.innerHTML = `<video controls autoplay loop src="/api/outputs/${jr.output}"></video><a class="dl" download="${jr.output}" href="/api/outputs/${jr.output}">下载 ${jr.output}</a>`;
        break;
      }
      if (jr.state === 'failed') break;
    }
  } catch (e) {
    statusEl.textContent = '失败：' + e.message;
  } finally {
    go.disabled = false;
  }
};
</script>
</body>
</html>'''


def create_server_app(runtime_cfg: dict):
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app['cfg'] = runtime_cfg
    app['jobs'] = {}
    app['lock'] = asyncio.Lock()

    async def index(request):
        return web.Response(text=INDEX_HTML, content_type='text/html')

    async def health(request):
        return web.json_response({
            'status': 'ok',
            'engine': 'h3-ncnn-vulkan',
            'models_dir': runtime_cfg['models_dir'],
            'busy': app['lock'].locked(),
        })

    async def generate(request):
        reader = await request.multipart()
        fields = {}
        uploads = {}
        tmp_dir = Path(runtime_cfg['tmp_dir'])
        tmp_dir.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex[:12]
        while part := await reader.next():
            if part.filename:
                ext = Path(part.filename).suffix or '.png'
                dst = tmp_dir / f'{job_id}_{part.name}{ext}'
                with dst.open('wb') as f:
                    while chunk := await part.read_chunk():
                        f.write(chunk)
                uploads[part.name] = str(dst)
            else:
                fields[part.name] = (await part.text()).strip()

        prompt = fields.get('prompt', '')
        if not prompt:
            return web.json_response({'error': '请输入提示词'}, status=400)

        out_name = f'h3_{job_id}.webm'
        out_path = str(Path(runtime_cfg['out_dir']) / out_name)
        vram_raw = fields.get('vram_budget_mib', '')
        ram_raw = fields.get('ram_budget_mib', '')
        cmd = build_h3_command(
            runtime_cfg,
            prompt=prompt,
            mode=fields.get('mode', 't2va'),
            preset=fields.get('preset', 'pi-h3-4step'),
            size=fields.get('size', '640,352'),
            frames=int(fields.get('frames', '124')),
            rough_mode=int(fields.get('rough_mode', '0')),
            seed=int(fields.get('seed', '-1')),
            vram_budget_mib=int(vram_raw) if vram_raw != '' else None,
            ram_budget_mib=int(ram_raw) if ram_raw != '' else None,
            output_path=out_path,
            first_frame=uploads.get('first_frame'),
            last_frame=uploads.get('last_frame'),
        )
        job = {
            'id': job_id,
            'state': 'queued',
            'started_at': time.monotonic(),
            'elapsed_s': 0.0,
            'output': out_name,
            'cmd': cmd,
            'logs': [],
            'error': '',
        }
        app['jobs'][job_id] = job

        async def runner():
            async with app['lock']:
                job['state'] = 'running'
                env = dict(os.environ, H3_WEIGHT_TMPDIR=runtime_cfg['tmp_dir'])
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                )
                assert proc.stdout is not None
                while line := await proc.stdout.readline():
                    text = line.decode('utf8', errors='replace').rstrip()
                    if text:
                        job['logs'].append(text)
                        if len(job['logs']) > 300:
                            job['logs'] = job['logs'][-300:]
                    job['elapsed_s'] = round(time.monotonic() - job['started_at'], 1)
                rc = await proc.wait()
                job['elapsed_s'] = round(time.monotonic() - job['started_at'], 1)
                if rc == 0 and Path(out_path).is_file():
                    job['state'] = 'done'
                else:
                    job['state'] = 'failed'
                    job['error'] = f'h3-ncnn-vulkan 退出码 {rc}'

        asyncio.create_task(runner())
        return web.json_response({'id': job_id})

    async def job_status(request):
        job = app['jobs'].get(request.match_info['id'])
        if not job:
            return web.json_response({'error': 'not found'}, status=404)
        if job['state'] in ('queued', 'running'):
            job['elapsed_s'] = round(time.monotonic() - job['started_at'], 1)
        return web.json_response({k: v for k, v in job.items() if k != 'started_at'})

    async def get_output(request):
        name = Path(request.match_info['name']).name
        target = Path(runtime_cfg['out_dir']) / name
        if not target.is_file():
            return web.json_response({'error': 'not found'}, status=404)
        return web.FileResponse(target)

    app.router.add_get('/', index)
    app.router.add_get('/health', health)
    app.router.add_post('/api/generate', generate)
    app.router.add_get('/api/jobs/{id}', job_status)
    app.router.add_get('/api/outputs/{name}', get_output)
    return app


def main():
    cfg = json.loads((ROOT / 'runtime-config.json').read_text(encoding='utf8'))
    web.run_app(create_server_app(cfg), host='127.0.0.1', port=int(cfg.get('port', 18195)), access_log=None)


if __name__ == '__main__':
    main()
