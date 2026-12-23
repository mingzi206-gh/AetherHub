"""OpenAI /v1/images/generations & /v1/images/edits adapter + chat capability inspector."""
import asyncio
import base64
import json
from pathlib import Path
import secrets
import time

from aiohttp import ClientError

FAILOVER_STATUSES = {502, 503, 504, 522, 524, 530}


def inspect_chat_requirements(payload: dict, *, anthropic: bool = False) -> tuple[int, bool]:
    """Estimate (min_context_tokens, require_vision) from an OpenAI or Anthropic chat request."""
    if not isinstance(payload, dict):
        return 0, False
    char_count = 0
    require_vision = False

    if anthropic:
        sys_val = payload.get('system')
        if isinstance(sys_val, str):
            char_count += len(sys_val)
        elif isinstance(sys_val, list):
            char_count += len(json.dumps(sys_val, ensure_ascii=False))

    messages = payload.get('messages')
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get('content')
            if isinstance(content, str):
                char_count += len(content)
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    ptype = part.get('type')
                    if ptype == 'text':
                        char_count += len(str(part.get('text') or ''))
                    elif ptype in {'image_url', 'image'}:
                        require_vision = True
                        char_count += 3000  # ~1000 vision tokens heuristic
                    else:
                        char_count += len(json.dumps(part, ensure_ascii=False))

    tools = payload.get('tools')
    if isinstance(tools, list) and tools:
        char_count += len(json.dumps(tools, ensure_ascii=False))

    est_prompt_tokens = max(1, char_count // 3)
    raw_max = payload.get('max_tokens') or payload.get('max_completion_tokens') or 0
    try:
        out_budget = min(max(int(raw_max), 0), 16384)
    except (TypeError, ValueError):
        out_budget = 0
    # Only enforce min_context threshold when estimated footprint exceeds 4096 tokens
    total_est = est_prompt_tokens + out_budget
    return (total_est if total_est > 4096 else 0), require_vision


def _parse_dimensions(size_val, width_val, height_val, *, has_refs: bool = False):
    if isinstance(width_val, int) and isinstance(height_val, int) and width_val > 0 and height_val > 0:
        return max(256, min(width_val, 2048)), max(256, min(height_val, 2048))
    if isinstance(size_val, str):
        clean = size_val.strip().lower()
        if clean == 'auto':
            return (None, None) if has_refs else (1024, 1024)
        if 'x' in clean:
            parts = clean.split('x', 1)
            try:
                w = max(256, min(int(parts[0]), 2048))
                h = max(256, min(int(parts[1]), 2048))
                return w, h
            except ValueError:
                pass
    if has_refs and width_val is None and height_val is None and size_val is None:
        return None, None
    return 1024, 1024


def _normalize_data_url(raw, mime='image/png') -> str | None:
    if isinstance(raw, (bytes, bytearray)):
        if not raw:
            return None
        return f'data:{mime};base64,' + base64.b64encode(bytes(raw)).decode('ascii')
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return None
        if s.startswith('data:image/') and ',' in s:
            return s
        # Raw base64 string without data URL prefix
        return f'data:{mime};base64,' + s
    return None


async def parse_image_request(request, *, is_edit: bool = False) -> dict:
    """Parse JSON or multipart/form-data OpenAI image generation/edit request."""
    ctype = (request.headers.get('Content-Type') or '').lower()
    payload = {}
    refs = []

    if 'multipart/form-data' in ctype:
        reader = await request.multipart()
        while True:
            part = await reader.next()
            if part is None:
                break
            name = part.name or ''
            if name in {'image', 'image[]', 'reference_images', 'reference_images[]'}:
                data = await part.read(decode=False)
                part_mime = part.headers.get('Content-Type') or 'image/png'
                if not part_mime.startswith('image/'):
                    part_mime = 'image/png'
                url = _normalize_data_url(data, part_mime)
                if url and len(refs) < 4:
                    refs.append(url)
            elif name == 'mask':
                # Consume mask bytes gracefully so multipart stream advances cleanly
                await part.read(decode=False)
            else:
                text = (await part.text()).strip()
                payload[name] = text
    else:
        payload = await request.json()
        if not isinstance(payload, dict):
            raise ValueError('Invalid JSON object')

    for key in ('reference_images', 'images', 'image'):
        val = payload.get(key)
        if isinstance(val, list):
            for item in val:
                url = _normalize_data_url(item)
                if url and url not in refs and len(refs) < 4:
                    refs.append(url)
        elif isinstance(val, str):
            url = _normalize_data_url(val)
            if url and url not in refs and len(refs) < 4:
                refs.append(url)

    requested_model = str(payload.get('model') or '').strip()
    prompt = str(payload.get('prompt') or '').strip()
    if not prompt:
        raise ValueError('prompt is required')
    if is_edit and not refs:
        raise ValueError('At least one image / reference_images entry is required for /v1/images/edits')

    try:
        n = max(1, min(int(payload.get('n') or 1), 4))
    except (TypeError, ValueError):
        n = 1

    raw_steps = payload.get('steps')
    steps = None
    if raw_steps is not None and str(raw_steps).strip() != '':
        try:
            steps = max(2, min(int(raw_steps), 50))
        except (TypeError, ValueError):
            steps = None
    elif str(payload.get('quality') or '').lower() in {'hd', 'high'}:
        steps = 16

    raw_seed = payload.get('seed')
    seed = None
    if raw_seed is not None and str(raw_seed).strip() != '':
        try:
            seed = int(raw_seed)
        except (TypeError, ValueError):
            seed = None

    raw_w = payload.get('width')
    raw_h = payload.get('height')
    try:
        w_int = int(raw_w) if raw_w is not None else None
    except (TypeError, ValueError):
        w_int = None
    try:
        h_int = int(raw_h) if raw_h is not None else None
    except (TypeError, ValueError):
        h_int = None

    width, height = _parse_dimensions(payload.get('size'), w_int, h_int, has_refs=bool(refs))
    magic_val = payload.get('magic_prompt')
    if isinstance(magic_val, str):
        magic_prompt = magic_val.lower() in {'1', 'true', 'yes', 'on'}
    else:
        magic_prompt = bool(magic_val) or str(payload.get('style') or '').lower() == 'vivid'

    snap_val = payload.get('snapback', True)
    if isinstance(snap_val, str):
        snapback = snap_val.lower() not in {'0', 'false', 'no', 'off'}
    else:
        snapback = bool(snap_val)

    resp_fmt = str(payload.get('response_format') or 'b64_json').strip().lower()
    if resp_fmt not in {'b64_json', 'url', 'data_url'}:
        resp_fmt = 'b64_json'

    return {
        'requested_model': requested_model,
        'prompt': prompt,
        'negative_prompt': str(payload.get('negative_prompt') or '').strip(),
        'width': width,
        'height': height,
        'n': n,
        'steps': steps,
        'seed': seed,
        'magic_prompt': magic_prompt,
        'snapback': snapback,
        'response_format': resp_fmt,
        'reference_images': refs,
    }


def _format_image_item(b64_str: str, spec: dict, *, revised_prompt: str = '', seed=None, width=None, height=None) -> dict:
    item = {'b64_json': b64_str}
    if spec['response_format'] in {'url', 'data_url'}:
        item['url'] = 'data:image/png;base64,' + b64_str
    item['revised_prompt'] = revised_prompt or spec['prompt']
    if width is not None:
        item['width'] = width
    if height is not None:
        item['height'] = height
    if seed is not None:
        item['seed'] = seed
    return item


async def _run_studio_job(http_client, base: str, spec: dict, timeout_s: float) -> tuple[int, dict | str]:
    items = []
    for idx in range(spec['n']):
        seed_i = (spec['seed'] + idx) if (isinstance(spec['seed'], int) and spec['seed'] >= 0) else None
        job_req = {
            'prompt': spec['prompt'],
            'magic_prompt': spec['magic_prompt'],
            'snapback': spec['snapback'],
            'reference_images': spec['reference_images'],
        }
        if spec['width'] is not None:
            job_req['width'] = spec['width']
        if spec['height'] is not None:
            job_req['height'] = spec['height']
        if spec['steps'] is not None:
            job_req['steps'] = spec['steps']
        if seed_i is not None:
            job_req['seed'] = seed_i

        async with http_client.post(base + '/api/generate', json=job_req, allow_redirects=False) as resp:
            if resp.status == 404:
                return 404, 'Studio /api/generate endpoint not found'
            if not 200 <= resp.status < 300:
                return resp.status, f'Visual service returned HTTP {resp.status}'
            start_data = await resp.json(content_type=None)

        if not isinstance(start_data, dict) or not start_data.get('ok'):
            err = start_data.get('error') if isinstance(start_data, dict) else 'Failed to start image job'
            return 502, str(err or 'Failed to start image job')

        # Synchronous image response support if upstream already returned base64 image directly
        if isinstance(start_data.get('image'), str):
            raw_img = start_data['image']
            b64 = raw_img.split(',', 1)[1] if ',' in raw_img else raw_img
            items.append(_format_image_item(
                b64,
                spec,
                revised_prompt=start_data.get('expanded_prompt') or spec['prompt'],
                seed=start_data.get('seed', seed_i),
                width=start_data.get('width', spec['width']),
                height=start_data.get('height', spec['height']),
            ))
            continue

        job_id = start_data.get('job_id')
        if not isinstance(job_id, str) or not job_id:
            return 502, 'Visual service did not return a valid job_id'

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            await asyncio.sleep(0.25)
            async with http_client.get(base + f'/api/job/{job_id}', allow_redirects=False) as poll_resp:
                if poll_resp.status in FAILOVER_STATUSES:
                    return poll_resp.status, f'Visual service lost during generation (HTTP {poll_resp.status})'
                if not 200 <= poll_resp.status < 300:
                    return 502, f'Visual job poll returned HTTP {poll_resp.status}'
                jdata = await poll_resp.json(content_type=None)
            status = jdata.get('status') if isinstance(jdata, dict) else None
            if status == 'done':
                raw_img = str(jdata.get('image') or '')
                b64 = raw_img.split(',', 1)[1] if ',' in raw_img else raw_img
                if not b64:
                    return 502, 'Visual service returned empty image payload'
                items.append(_format_image_item(
                    b64,
                    spec,
                    revised_prompt=str(jdata.get('expanded_prompt') or spec['prompt']),
                    seed=jdata.get('seed', seed_i),
                    width=jdata.get('width', spec['width']),
                    height=jdata.get('height', spec['height']),
                ))
                break
            if status in {'error', 'failed'}:
                return 502, str(jdata.get('error') or 'Image generation failed')
        else:
            return 504, 'Timed out waiting for image generation job'

    return 200, {
        'created': int(time.time()),
        'model': spec['requested_model'],
        'data': items,
    }


async def _run_comfy_qwen_image(http_client, base: str, spec: dict, root: Path, timeout_s: float) -> tuple[int, dict | str]:
    wf_path = root / 'recipes/qwen-image/workflow-api.json'
    if not wf_path.is_file():
        return 502, 'Missing recipes/qwen-image/workflow-api.json'
    template = json.loads(wf_path.read_text(encoding='utf8'))
    width = spec['width'] or 1024
    height = spec['height'] or 1024
    items = []

    for idx in range(spec['n']):
        graph = json.loads(json.dumps(template))
        seed_i = (
            (spec['seed'] + idx)
            if (isinstance(spec['seed'], int) and spec['seed'] >= 0)
            else secrets.randbelow(2**50)
        )
        if '452' in graph and isinstance(graph['452'].get('inputs'), dict):
            graph['452']['inputs']['prompt'] = spec['prompt']
            if spec['negative_prompt']:
                graph['452']['inputs']['negative_prompt'] = spec['negative_prompt']
            graph['452']['inputs']['resolution'] = max(width, height)
        if '456' in graph and isinstance(graph['456'].get('inputs'), dict):
            graph['456']['inputs']['width'] = width
            graph['456']['inputs']['height'] = height
        if '488' in graph and isinstance(graph['488'].get('inputs'), dict):
            graph['488']['inputs']['noise_seed'] = seed_i

        async with http_client.post(base + '/prompt', json={'prompt': graph}, allow_redirects=False) as resp:
            if not 200 <= resp.status < 300:
                return resp.status, f'ComfyUI /prompt returned HTTP {resp.status}'
            pdata = await resp.json(content_type=None)
        prompt_id = pdata.get('prompt_id') if isinstance(pdata, dict) else None
        if not isinstance(prompt_id, str) or not prompt_id:
            return 502, 'ComfyUI did not return a prompt_id'

        deadline = time.monotonic() + timeout_s
        found_b64 = None
        while time.monotonic() < deadline:
            await asyncio.sleep(0.35)
            async with http_client.get(base + f'/history/{prompt_id}', allow_redirects=False) as hresp:
                if hresp.status in FAILOVER_STATUSES:
                    return hresp.status, f'ComfyUI lost during generation (HTTP {hresp.status})'
                if not 200 <= hresp.status < 300:
                    return 502, f'ComfyUI /history returned HTTP {hresp.status}'
                hdata = await hresp.json(content_type=None)
            entry = hdata.get(prompt_id, {}) if isinstance(hdata, dict) else {}
            if entry.get('status', {}).get('status_str') == 'error':
                return 502, 'ComfyUI workflow execution error'
            for out_node in (entry.get('outputs') or {}).values():
                images = out_node.get('images') if isinstance(out_node, dict) else None
                if images:
                    img_meta = images[0]
                    async with http_client.get(base + '/view', params=img_meta, allow_redirects=False) as vresp:
                        if not 200 <= vresp.status < 300:
                            return 502, f'ComfyUI /view returned HTTP {vresp.status}'
                        raw_png = await vresp.read()
                    found_b64 = base64.b64encode(raw_png).decode('ascii')
                    break
            if found_b64:
                items.append(_format_image_item(found_b64, spec, seed=seed_i, width=width, height=height))
                break
        else:
            return 504, 'Timed out waiting for ComfyUI image output'

    return 200, {
        'created': int(time.time()),
        'model': spec['requested_model'],
        'data': items,
    }


async def generate_on_service(http_client, service: dict, spec: dict, root: Path, timeout_s: float = 300.0) -> tuple[int, dict | str]:
    """Dispatch an OpenAI image generation/edit spec to a ready AetherHub visual service."""
    base = str(service.get('bridge_base') or service.get('ui_url') or service.get('base_url') or '').rstrip('/')
    if not base:
        return 502, 'Visual service missing local bridge URL'

    is_comfy = (
        service.get('kind') == 'image'
        or str(service.get('health_path') or '') == '/system_stats'
        or 'comfy' in str(service.get('preset_id') or '').lower()
    )
    try:
        if is_comfy:
            return await _run_comfy_qwen_image(http_client, base, spec, root, timeout_s)

        status, result = await _run_studio_job(http_client, base, spec, timeout_s)
        if status == 404:
            # Fallback for visual backends that natively expose OpenAI /v1/images/generations
            oai_body = {
                'model': service.get('preset_id') or service.get('id'),
                'prompt': spec['prompt'],
                'n': spec['n'],
                'size': f"{spec['width'] or 1024}x{spec['height'] or 1024}",
                'response_format': 'b64_json',
            }
            endpoint = '/v1/images/generations' if not base.endswith('/v1') else '/images/generations'
            async with http_client.post(base + endpoint, json=oai_body, allow_redirects=False) as resp:
                if not 200 <= resp.status < 300:
                    return resp.status, f'Visual service returned HTTP {resp.status}'
                data = await resp.json(content_type=None)
                if isinstance(data, dict):
                    data['model'] = spec['requested_model']
                return 200, data
        return status, result
    except (ClientError, TimeoutError, ValueError) as exc:
        return 502, f'Visual service unavailable ({type(exc).__name__})'
