"""Ideogram 4.6 dev Studio Web UI for Radeon 48G (AOTriton ROCm accel, async jobs, gallery, drag-drop & comparison)."""
import base64
import gc
import io
import os
from pathlib import Path
import random
import secrets
import threading
import time

os.environ.setdefault('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '1')
os.environ.setdefault('MALLOC_ARENA_MAX', '2')
os.environ.setdefault('PYTORCH_HIP_ALLOC_CONF', 'expandable_segments:True,garbage_collection_threshold:0.7')

from aiohttp import web
from PIL import Image
import torch

from ideogram4 import (
    Ideogram4_6Pipeline,
    Ideogram4_6PipelineConfig,
    PRESETS_4_6,
    Qwen3VlLoraMagicPrompt,
    aspect_ratio_from_size,
    resolve_lora_dir,
)

WEIGHTS_DIR = os.environ.get('IDEOGRAM_WEIGHTS_DIR', '/workspace/models/Ideogram-4.6-dev')
OUT_DIR = Path(os.environ.get('IDEOGRAM_OUT_DIR', '/workspace/ideogram4.6/outputs'))
PORT = int(os.environ.get('IDEOGRAM_PORT', '18205'))

_lock = threading.Lock()
_state = {'pipe': None, 'magic': None, 'loading': False, 'error': ''}
_jobs: dict[str, dict] = {}


def _weights_ready() -> bool:
    root = Path(WEIGHTS_DIR)
    return (
        (root / 'text_encoder/model.safetensors').is_file()
        and (root / 'transformer/diffusion_pytorch_model-00001-of-00002.safetensors').is_file()
        and (root / 'transformer/diffusion_pytorch_model-00002-of-00002.safetensors').is_file()
    )


def _ensure_loaded(need_magic: bool = False):
    if _state['pipe'] is None:
        if not _weights_ready():
            raise RuntimeError('权重尚未全部下载完成，请稍候。')
        _state['loading'] = True
        try:
            cfg = Ideogram4_6PipelineConfig()
            cfg.weights_repo = WEIGHTS_DIR
            pipe = Ideogram4_6Pipeline.from_pretrained(config=cfg, device='cuda', dtype=torch.bfloat16)
            _state['pipe'] = pipe
            _state['error'] = ''
        except Exception as exc:
            _state['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            _state['loading'] = False
    if need_magic and _state['magic'] is None:
        lora_dir = resolve_lora_dir(WEIGHTS_DIR)
        _state['magic'] = Qwen3VlLoraMagicPrompt.from_pipeline(_state['pipe'], lora_dir, seed=0)
    return _state['pipe'], _state['magic']


def _run_job(job_id: str, payload: dict):
    job = _jobs[job_id]
    try:
        with _lock:
            prompt = str(payload.get('prompt') or '').strip()
            if not prompt:
                raise ValueError('请输入提示词')
            use_magic = bool(payload.get('magic_prompt', False))
            snapback = bool(payload.get('snapback', True))
            raw_seed = payload.get('seed')
            seed = random.randint(1, 2_147_483_647) if (raw_seed is None or int(raw_seed) < 0) else int(raw_seed)
            raw_refs = payload.get('reference_images') or []
            refs = []
            for data_url in raw_refs[:4]:
                if isinstance(data_url, str) and ',' in data_url:
                    b64 = data_url.split(',', 1)[1]
                    refs.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert('RGB'))

            width = payload.get('width')
            height = payload.get('height')
            if refs and (not width or not height):
                width = None
                height = None
            else:
                width = int(width or 1024)
                height = int(height or 1024)
                if width * height > 2048 * 2048 or max(width, height) > 2560:
                    raise ValueError(f'AetherHub Radeon OOM Guard：分辨率 {width}×{height} 超过安全上限（最大 2048×2048），已拦截以防容器 OOM 销毁。')

            job['stage'] = '加载 35GB 模型权重到显存…' if _state['pipe'] is None else '准备推理…'
            pipe, magic = _ensure_loaded(need_magic=use_magic)

            t0 = time.perf_counter()
            final_prompt = prompt
            if use_magic and magic is not None:
                job['stage'] = '本地 Magic Prompt 扩写中（较慢）…'
                ar = '1:1' if width is None else aspect_ratio_from_size(width, height)
                final_prompt = magic.expand(prompt, aspect_ratio=ar, reference_images=refs)

            preset = PRESETS_4_6['V4_6_TURBO_12']
            num_steps = max(4, min(int(payload.get('steps') or preset.num_steps), 30))
            job['stage'] = f'正在扩散出图（{num_steps} 步 Turbo · AOTriton）…'
            print(f'[ideogram] start job={job_id} size={width}x{height} steps={num_steps} refs={len(refs)} magic={use_magic}', flush=True)
            images = pipe(
                final_prompt,
                reference_images=[refs],
                height=height,
                width=width,
                num_steps=num_steps,
                mu=preset.mu,
                std=preset.std,
                alpha=preset.alpha,
                seed=seed,
                raise_on_caption_issues=False,
                snapback=snapback,
            )
            out_img = images[0]
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            fname = f'{int(time.time())}_{job_id}.png'
            out_img.save(OUT_DIR / fname, format='PNG')
            buf = io.BytesIO()
            out_img.save(buf, format='PNG')
            elapsed = round(time.perf_counter() - t0, 2)
            print(f'[ideogram] done job={job_id} {out_img.width}x{out_img.height} in {elapsed}s', flush=True)
            job.update(
                status='done',
                stage='生成完成',
                image='data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode('ascii'),
                filename=fname,
                width=out_img.width,
                height=out_img.height,
                seed=seed,
                steps=num_steps,
                elapsed_s=elapsed,
                prompt=prompt,
                expanded_prompt=final_prompt if use_magic else '',
            )
    except Exception as exc:
        print(f'[ideogram] error job={job_id}: {type(exc).__name__}: {exc}', flush=True)
        job.update(status='error', stage='生成失败', error=f'{type(exc).__name__}: {exc}')
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


HTML_PAGE = r'''<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Ideogram 4.6 dev · Radeon 48G Studio</title>
<style>
  *{box-sizing:border-box} body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#F5F6F8;color:#111113}
  .wrap{max-width:1280px;margin:0 auto;padding:18px;display:grid;grid-template-columns:390px 1fr;gap:18px}
  @media(max-width:960px){.wrap{grid-template-columns:1fr}}
  .card{background:#fff;border:1px solid #E6E8EC;border-radius:14px;padding:18px;box-shadow:0 1px 3px rgba(0,0,0,.03)}
  h1{margin:0;font-size:17px} .sub{color:#646873;font-size:12px;margin:4px 0 12px}
  label{display:block;font-size:12px;font-weight:600;color:#3F434D;margin:12px 0 6px}
  textarea,input{width:100%;border:1px solid #DCDFE5;border-radius:10px;padding:9px 11px;font-size:13px;background:#FAFAFA;outline:none;font-family:inherit}
  textarea:focus,input:focus{border-color:#111113;background:#fff}
  .pills{display:flex;flex-wrap:wrap;gap:6px}
  .pill{padding:6px 10px;border:1px solid #DCDFE5;border-radius:8px;background:#fff;font-size:12px;color:#3F434D;cursor:pointer}
  .pill.active{background:#111113;color:#fff;border-color:#111113;font-weight:600}
  .dropzone{border:1.5px dashed #CFD4DC;border-radius:10px;padding:12px;text-align:center;font-size:12px;color:#646873;background:#FAFAFA;cursor:pointer;transition:.15s}
  .dropzone:hover,.dropzone.over{border-color:#111113;background:#F3F4F6;color:#111113}
  .refs{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
  .ref-item{position:relative} .ref-item img{width:64px;height:64px;object-fit:cover;border-radius:8px;border:1px solid #DCDFE5}
  .ref-del{position:absolute;top:-6px;right:-6px;width:18px;height:18px;border-radius:50%;border:none;background:#111113;color:#fff;font-size:11px;cursor:pointer}
  .row{display:flex;gap:10px;align-items:center} .row>*{flex:1}
  .chk{display:flex;align-items:center;gap:6px;font-size:12.5px;color:#3F434D;margin-top:8px;cursor:pointer}
  .chk input{width:auto}
  .btn{width:100%;margin-top:14px;padding:11px;border:none;border-radius:10px;background:#111113;color:#fff;font-size:13.5px;font-weight:600;cursor:pointer}
  .btn:disabled{opacity:.45;cursor:not-allowed}
  .btn-sec{padding:6px 11px;border:1px solid #DCDFE5;border-radius:8px;background:#fff;color:#111113;font-size:12px;font-weight:500;cursor:pointer;text-decoration:none}
  .btn-sec:hover{background:#F4F5F7}
  .preview{min-height:480px;display:flex;flex-direction:column;align-items:center;justify-content:center;background:#FAFAFA;border:1px dashed #DCDFE5;border-radius:12px;padding:14px}
  .preview img{max-width:100%;max-height:660px;border-radius:10px;box-shadow:0 4px 16px rgba(0,0,0,.08)}
  .badge{display:inline-block;padding:3px 9px;border-radius:999px;font-size:11.5px;background:#ECFDF5;color:#065F46;font-weight:600}
  .err{margin-top:10px;padding:9px 11px;border-radius:9px;background:#FEF2F2;border:1px solid #FECACA;color:#B91C1C;font-size:12.5px}
  .gallery{display:flex;gap:8px;overflow-x:auto;padding-top:12px;margin-top:12px;border-top:1px solid #EFEFF2}
  .thumb{width:72px;height:72px;object-fit:cover;border-radius:8px;border:2px solid transparent;cursor:pointer;flex-shrink:0}
  .thumb.active{border-color:#111113}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center">
      <h1>Ideogram 4.6 dev Studio</h1>
      <span id="st" class="badge">检查中…</span>
    </div>
    <p class="sub">Radeon 48G · AOTriton 加速 · Ctrl+Enter 快捷出图</p>

    <label>提示词（英文效果最佳，支持引号内精准排版文字）</label>
    <textarea id="prompt" rows="4" placeholder="例如：Minimalist Swiss poster with bold sans-serif text 'FORM & VOID'"></textarea>

    <label>参考图（拖拽 / 点击上传 / Ctrl+V 粘贴，最多 4 张）</label>
    <div id="dropzone" class="dropzone">点击或拖入参考图进行多轮编辑（留空则为文生图）</div>
    <input id="fileInput" type="file" accept="image/*" multiple style="display:none" />
    <div id="refs" class="refs"></div>

    <label>画幅尺寸</label>
    <div id="sizePills" class="pills">
      <button type="button" class="pill active" data-v="1024x1024">1:1 (1024)</button>
      <button type="button" class="pill" data-v="1280x720">16:9</button>
      <button type="button" class="pill" data-v="720x1280">9:16</button>
      <button type="button" class="pill" data-v="1024x1280">4:5</button>
      <button type="button" class="pill" data-v="auto">跟随原图</button>
    </div>

    <div class="row">
      <div>
        <label>步数 (Turbo 默认 12)</label>
        <input id="steps" type="number" min="4" max="30" value="12" />
      </div>
      <div>
        <label>种子 (-1 为随机)</label>
        <input id="seed" type="number" value="-1" />
      </div>
    </div>

    <label class="chk"><input id="snapback" type="checkbox" checked /> Snapback（多轮编辑锁定未修改区域）</label>
    <label class="chk"><input id="magic" type="checkbox" /> 本地 Magic Prompt（较慢，会额外跑 Qwen3-VL 扩写）</label>

    <button id="genBtn" class="btn">开始生成（Ctrl + Enter）</button>
    <div id="err" class="err" style="display:none"></div>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px">
      <span id="meta" style="font-size:12.5px;color:#646873">等待生成…</span>
      <div style="display:flex;gap:8px">
        <button id="useAsRef" class="btn-sec" style="display:none">设为下轮编辑原图</button>
        <a id="dlBtn" class="btn-sec" style="display:none" download="ideogram-4.6.png">下载 PNG</a>
      </div>
    </div>
    <div id="preview" class="preview">
      <span style="color:#8A8F98;font-size:13px">输入提示词后按 Ctrl + Enter 或点击「开始生成」</span>
    </div>
    <pre id="expanded" style="display:none;margin-top:10px;padding:10px;background:#F4F5F7;border-radius:8px;font-size:11.5px;white-space:pre-wrap;max-height:140px;overflow:auto"></pre>
    <div id="gallery" class="gallery" style="display:none"></div>
  </div>
</div>
<script>
const refs = [];
const history = [];
let selectedSize = '1024x1024';
let lastImg = '';
const refsEl = document.getElementById('refs');
const stEl = document.getElementById('st');
const errEl = document.getElementById('err');
const genBtn = document.getElementById('genBtn');
const metaEl = document.getElementById('meta');
const galEl = document.getElementById('gallery');

document.querySelectorAll('#sizePills .pill').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#sizePills .pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedSize = btn.dataset.v;
  };
});

function renderRefs(){
  refsEl.innerHTML = '';
  refs.forEach((src, i) => {
    const d = document.createElement('div'); d.className = 'ref-item';
    d.innerHTML = `<img src="${src}"/><button class="ref-del" title="移除">×</button>`;
    d.querySelector('button').onclick = () => { refs.splice(i, 1); renderRefs(); };
    refsEl.appendChild(d);
  });
}
function addFiles(files){
  [...files].filter(f => f.type.startsWith('image/')).slice(0, 4).forEach(f => {
    const r = new FileReader();
    r.onload = () => { if (refs.length < 4) { refs.push(r.result); renderRefs(); } };
    r.readAsDataURL(f);
  });
}
const dz = document.getElementById('dropzone');
const fi = document.getElementById('fileInput');
dz.onclick = () => fi.click();
fi.onchange = e => { addFiles(e.target.files); e.target.value = ''; };
dz.ondragover = e => { e.preventDefault(); dz.classList.add('over'); };
dz.ondragleave = () => dz.classList.remove('over');
dz.ondrop = e => { e.preventDefault(); dz.classList.remove('over'); if (e.dataTransfer?.files?.length) addFiles(e.dataTransfer.files); };
window.addEventListener('paste', e => { if (e.clipboardData?.files?.length) addFiles(e.clipboardData.files); });

function showResult(item){
  lastImg = item.image;
  document.getElementById('preview').innerHTML = `<img src="${item.image}" />`;
  metaEl.textContent = `${item.width}×${item.height} · ${item.steps}步 · Seed ${item.seed} · 耗时 ${item.elapsed_s}s`;
  document.getElementById('useAsRef').style.display = 'inline-block';
  const dl = document.getElementById('dlBtn'); dl.href = item.image; dl.download = item.filename || 'ideogram-4.6.png'; dl.style.display = 'inline-block';
  const exp = document.getElementById('expanded');
  if (item.expanded_prompt) { exp.textContent = item.expanded_prompt; exp.style.display = 'block'; }
  else { exp.style.display = 'none'; }
}

function renderGallery(){
  if (!history.length) return;
  galEl.style.display = 'flex';
  galEl.innerHTML = '';
  history.forEach((item, idx) => {
    const img = document.createElement('img');
    img.src = item.image; img.className = 'thumb' + (idx === 0 ? ' active' : '');
    img.title = `${item.width}×${item.height} · Seed ${item.seed}`;
    img.onclick = () => {
      document.querySelectorAll('.thumb').forEach(t => t.classList.remove('active'));
      img.classList.add('active');
      showResult(item);
    };
    galEl.appendChild(img);
  });
}

async function pollHealth(){
  try {
    const d = await (await fetch('/health')).json();
    stEl.textContent = d.loaded ? '模型已加载 · 就绪' : (d.loading ? '正在加载显存…' : (d.weights_ready ? '权重就绪 · 按需加载' : '权重下载中…'));
  } catch { stEl.textContent = '连接断开'; }
}
pollHealth(); setInterval(pollHealth, 5000);

document.getElementById('useAsRef').onclick = () => {
  if (!lastImg) return;
  refs.length = 0; refs.push(lastImg); renderRefs();
  document.querySelectorAll('#sizePills .pill').forEach(b => b.classList.toggle('active', b.dataset.v === 'auto'));
  selectedSize = 'auto';
};

async function pollJob(jobId){
  let transientErrs = 0;
  while (true) {
    await new Promise(r => setTimeout(r, 2000));
    try {
      const res = await fetch('/api/job/' + encodeURIComponent(jobId));
      const data = await res.json();
      transientErrs = 0;
      if (data.status === 'running') {
        metaEl.textContent = `${data.stage || '处理中…'}（已耗时 ${data.elapsed_s || 0}s）`;
        continue;
      }
      if (data.status === 'done') return data;
      throw new Error(data.error || '生成失败');
    } catch (e) {
      transientErrs += 1;
      if (transientErrs >= 6) throw e;
    }
  }
}

async function submitGen(){
  if (genBtn.disabled) return;
  errEl.style.display = 'none';
  const prompt = document.getElementById('prompt').value.trim();
  if (!prompt) { errEl.textContent = '请输入提示词'; errEl.style.display = 'block'; return; }
  let width = null, height = null;
  if (selectedSize !== 'auto') { const [w, h] = selectedSize.split('x').map(Number); width = w; height = h; }
  genBtn.disabled = true; genBtn.textContent = '生成中…';
  metaEl.textContent = '已提交任务到 Radeon 48G…';
  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        prompt,
        reference_images: refs,
        width, height,
        steps: Number(document.getElementById('steps').value || 12),
        seed: Number(document.getElementById('seed').value),
        magic_prompt: document.getElementById('magic').checked,
        snapback: document.getElementById('snapback').checked,
      }),
    });
    const startData = await res.json();
    if (!res.ok || !startData.job_id) throw new Error(startData.error || ('HTTP ' + res.status));
    const data = await pollJob(startData.job_id);
    history.unshift(data);
    if (history.length > 20) history.pop();
    showResult(data);
    renderGallery();
    pollHealth();
  } catch (e) {
    errEl.textContent = e.message || String(e); errEl.style.display = 'block';
  } finally {
    genBtn.disabled = false; genBtn.textContent = '开始生成（Ctrl + Enter）';
  }
}
genBtn.onclick = submitGen;
document.getElementById('prompt').onkeydown = e => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); void submitGen(); } };
</script>
</body>
</html>'''


async def index(request):
    return web.Response(text=HTML_PAGE, content_type='text/html')


async def health(request):
    return web.json_response({
        'ok': True,
        'loaded': _state['pipe'] is not None,
        'loading': _state['loading'],
        'weights_ready': _weights_ready(),
        'error': _state['error'],
    })


async def generate(request):
    try:
        payload = await request.json()
        job_id = secrets.token_hex(8)
        _jobs[job_id] = {'status': 'running', 'stage': '排队启动…', 'started_at': time.perf_counter()}
        if len(_jobs) > 16:
            for old_k in list(_jobs.keys())[:-16]:
                _jobs.pop(old_k, None)
        threading.Thread(target=_run_job, args=(job_id, payload), daemon=True).start()
        return web.json_response({'ok': True, 'job_id': job_id})
    except Exception as exc:
        return web.json_response({'ok': False, 'error': f'{type(exc).__name__}: {exc}'}, status=500)


async def job_status(request):
    job_id = request.match_info.get('job_id', '')
    job = _jobs.get(job_id)
    if not job:
        return web.json_response({'status': 'error', 'error': '任务不存在或已过期'}, status=404)
    out = dict(job)
    if out.get('status') == 'running':
        out['elapsed_s'] = round(time.perf_counter() - float(out.pop('started_at', time.perf_counter())), 1)
    else:
        out.pop('started_at', None)
    return web.json_response(out)


def main():
    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.router.add_get('/', index)
    app.router.add_get('/health', health)
    app.router.add_post('/api/generate', generate)
    app.router.add_get('/api/job/{job_id}', job_status)
    web.run_app(app, host='127.0.0.1', port=PORT, access_log=None)


if __name__ == '__main__':
    main()
