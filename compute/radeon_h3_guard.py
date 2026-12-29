"""Model-agnostic pre-flight cgroup OOM guard for ComfyUI prompts on Radeon Cloud 48GB (55 GiB cgroup RAM).

Radeon Cloud containers cap host RAM at 55.0 GiB cgroup (including ROCm GTT spill & page cache).
Three tiers of ComfyUI workloads are protected automatically (not just MiniMax-H3):
1. Heavyweight MiniMax-H3 (~63.5 GiB weights): <= 480x832 / 832x480 (399,360 px, long edge <= 832),
   length <= 141 frames, ref_image_size != 'max'.
2. Any other ComfyUI video diffusion model (Wan 2.1/2.2, HunyuanVideo, LTX-Video, Mochi, CogVideoX,
   Cosmos, SkyReels, or future unknown nodes with width + height + length/num_frames/frames):
   <= 720x1280 (921,600 px), width*height*batch_size <= 921,600, total pixel-frames <= 720*1280*121.
3. Any ComfyUI image/latent generator (Flux, Qwen-Image, SDXL, SD3, etc. with width + height + batch):
   width*height*batch_size <= 2048*2048 (4,194,304 px, e.g. 1024x1024 x 4 or 2048x2048 x 1).

Runs in two places for defense in depth:
- Local AetherHub Radeon loopback bridge (`compute/radeon_webapp_bridge.py`) on `POST /prompt`.
- In-container ComfyUI custom node (`aetherhub_radeon_oom_guard`) on `POST /prompt` whenever
  the container's cgroup RAM limit is <= 64 GiB.
"""
from __future__ import annotations

import copy
import math
import os
from typing import Any

# Tier 1: MiniMax-H3 (~63.5 GiB total weights)
RADEON_H3_MAX_PIXELS = 480 * 832  # 399,360 px (480x832 portrait or 832x480 landscape)
RADEON_H3_MAX_LONG_EDGE = 832
RADEON_H3_MAX_FRAMES = 141  # 17k+5 grid up to ~5.8s
RADEON_H3_CANVAS_MULTIPLE = 32

# Tier 2: Generic video diffusion models (Wan / HunyuanVideo / LTX / Mochi / CogVideoX / future models)
RADEON_GENERIC_VIDEO_MAX_PIXELS = 720 * 1280  # 921,600 px
RADEON_GENERIC_VIDEO_MAX_LONG_EDGE = 1280
RADEON_GENERIC_VIDEO_MAX_PIXEL_FRAMES = 720 * 1280 * 121  # ~111.5M pixel-frames
RADEON_GENERIC_VIDEO_MAX_FRAMES = 241

# Tier 3: Generic image diffusion models (Flux / Qwen-Image / SDXL / SD3 / etc.)
RADEON_GENERIC_IMAGE_MAX_BATCH_PIXELS = 2048 * 2048  # 4,194,304 px (1024x1024x4 or 2048x2048x1)
RADEON_GENERIC_IMAGE_MAX_EDGE = 2560

RADEON_H3_VIDEO_NODES = frozenset({
    'MiniMaxH3ImageToVideo',
    'EmptyMiniMaxH3LatentAV',
    'MiniMaxH3ReferenceToVideo',
})
RADEON_H3_UPSCALE_NODES = frozenset({
    'MiniMaxH3LatentUpscaleWithModel',
})
RADEON_H3_GUARDED_NODES = RADEON_H3_VIDEO_NODES | RADEON_H3_UPSCALE_NODES

_VIDEO_FRAME_KEYS = ('length', 'num_frames', 'frames', 'video_length', 'frame_count')
_BATCH_KEYS = ('batch_size', 'batch')
_PRIMITIVE_INT_KEYS = ('value', 'int', 'number', 'a', 'x')
_IMAGE_NODE_HINTS = ('latent', 'image', 'empty', 'sampler', 'flux', 'sd3', 'sdxl', 'qwen', 'wan', 'video', 'ltx', 'hunyuan', 'mochi', 'cogvideo', 'cosmos')
_NON_GENERATION_NODE_HINTS = ('crop', 'resize', 'scale', 'pad', 'preview', 'save', 'load', 'mask', 'bbox', 'region', 'text', 'font', 'overlay', 'composite')


def _truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    return str(val or '').strip().lower() in {'1', 'true', 'yes', 'on'}


def _parse_int_env(env: dict[str, str], key: str, default: int) -> int:
    raw = str(env.get(key, '') or '').strip()
    if not raw:
        return default
    try:
        parsed = int(raw)
        return parsed if parsed > 0 else default
    except ValueError:
        return default


def resolve_guard_mode(payload: dict[str, Any] | None, *, env: dict[str, str] | None = None) -> str:
    """Resolve guard mode: 'block' (default), 'clamp', or 'off'."""
    env_map = env if env is not None else os.environ
    extra = payload.get('extra_data') if isinstance(payload, dict) else None
    if isinstance(extra, dict):
        if _truthy(extra.get('aetherhub_allow_unsafe_oom')):
            return 'off'
        req_mode = str(extra.get('aetherhub_oom_guard') or '').strip().lower()
        if req_mode in {'block', 'clamp', 'off'}:
            return req_mode
    env_mode = str(env_map.get('AETHERHUB_RADEON_H3_GUARD') or env_map.get('AETHERHUB_RADEON_OOM_GUARD') or '').strip().lower()
    if env_mode in {'block', 'clamp', 'off'}:
        return env_mode
    return 'block'


def safe_clamped_dims(
    width: int,
    height: int,
    *,
    max_pixels: int = RADEON_H3_MAX_PIXELS,
    max_long_edge: int = RADEON_H3_MAX_LONG_EDGE,
    multiple: int = RADEON_H3_CANVAS_MULTIPLE,
) -> tuple[int, int]:
    """Scale (width, height) into the Radeon 55 GiB safe box preserving orientation and grid alignment."""
    w = max(multiple, int(width))
    h = max(multiple, int(height))
    if w * h <= max_pixels and max(w, h) <= max_long_edge:
        return w, h

    scale_area = math.sqrt(max_pixels / float(w * h))
    scale_edge = max_long_edge / float(max(w, h))
    scale = min(1.0, scale_area, scale_edge)

    tw = max(multiple, int(round((w * scale) / multiple)) * multiple)
    th = max(multiple, int(round((h * scale) / multiple)) * multiple)
    if tw > max_long_edge:
        tw = (max_long_edge // multiple) * multiple
    if th > max_long_edge:
        th = (max_long_edge // multiple) * multiple

    while tw * th > max_pixels and (tw > multiple or th > multiple):
        if tw >= th and tw > multiple:
            tw -= multiple
        elif th > multiple:
            th -= multiple
        else:
            break
    return max(multiple, tw), max(multiple, th)


def _resolve_int_input(prompt: dict[str, Any], raw: Any, *, _depth: int = 0) -> tuple[int | None, str | None]:
    """Resolve an integer widget value or 1-hop primitive node link [node_id, slot]."""
    if isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float)):
        return int(raw), None
    if isinstance(raw, str):
        try:
            return int(float(raw.strip())), None
        except ValueError:
            return None, None
    if _depth < 2 and isinstance(raw, list) and len(raw) >= 1:
        src_id = str(raw[0])
        src_node = prompt.get(src_id)
        if isinstance(src_node, dict):
            src_inputs = src_node.get('inputs')
            if isinstance(src_inputs, dict):
                for key in _PRIMITIVE_INT_KEYS:
                    if key in src_inputs:
                        val, _ = _resolve_int_input(prompt, src_inputs[key], _depth=_depth + 1)
                        if val is not None:
                            return val, src_id
    return None, None


def _classify_comfy_node(cls_type: str, inputs: dict[str, Any]) -> tuple[str | None, str | None]:
    """Classify a ComfyUI node into ('h3_video'|'h3_upscale'|'generic_video'|'generic_image'|None, frame_key)."""
    if cls_type in RADEON_H3_VIDEO_NODES:
        return 'h3_video', 'length'
    if cls_type in RADEON_H3_UPSCALE_NODES:
        return 'h3_upscale', None
    if 'width' not in inputs or 'height' not in inputs:
        return None, None

    low = cls_type.lower()
    frame_key = next((k for k in _VIDEO_FRAME_KEYS if k in inputs), None)
    if frame_key is not None:
        return 'generic_video', frame_key
    if 'video' in low and any(tok in low for tok in ('latent', 'i2v', 't2v', 'img2vid', 'wan', 'ltx', 'hunyuan', 'mochi', 'cogvideo', 'cosmos')):
        return 'generic_video', None

    # Generic image/latent generators (skip non-generation utility nodes like ImageCrop/ImageScale/SaveImage)
    if any(tok in low for tok in _NON_GENERATION_NODE_HINTS) and 'latent' not in low:
        return None, None
    if 'batch_size' in inputs or any(tok in low for tok in _IMAGE_NODE_HINTS):
        return 'generic_image', None
    return None, None


def inspect_h3_prompt(
    payload: Any,
    *,
    mode: str | None = None,
    env: dict[str, str] | None = None,
    cgroup_limit_gib: float = 55.0,
) -> dict[str, Any]:
    """Inspect ANY ComfyUI `/prompt` payload for Radeon 55 GiB cgroup OOM hazards (MiniMax-H3 + generic video/image)."""
    if not isinstance(payload, dict):
        return {'action': 'allow'}
    prompt = payload.get('prompt')
    if not isinstance(prompt, dict):
        return {'action': 'allow'}

    env_map = env if env is not None else os.environ
    active_mode = mode if mode in {'block', 'clamp', 'off'} else resolve_guard_mode(payload, env=env_map)
    if active_mode == 'off':
        return {'action': 'allow'}

    h3_max_pixels = _parse_int_env(env_map, 'AETHERHUB_RADEON_H3_MAX_PIXELS', RADEON_H3_MAX_PIXELS)
    h3_max_long_edge = _parse_int_env(env_map, 'AETHERHUB_RADEON_H3_MAX_LONG_EDGE', RADEON_H3_MAX_LONG_EDGE)
    h3_max_frames = _parse_int_env(env_map, 'AETHERHUB_RADEON_H3_MAX_FRAMES', RADEON_H3_MAX_FRAMES)

    vid_max_pixels = _parse_int_env(env_map, 'AETHERHUB_RADEON_VIDEO_MAX_PIXELS', RADEON_GENERIC_VIDEO_MAX_PIXELS)
    vid_max_long_edge = _parse_int_env(env_map, 'AETHERHUB_RADEON_VIDEO_MAX_LONG_EDGE', RADEON_GENERIC_VIDEO_MAX_LONG_EDGE)
    vid_max_pixel_frames = _parse_int_env(env_map, 'AETHERHUB_RADEON_VIDEO_MAX_PIXEL_FRAMES', RADEON_GENERIC_VIDEO_MAX_PIXEL_FRAMES)
    vid_max_frames = _parse_int_env(env_map, 'AETHERHUB_RADEON_VIDEO_MAX_FRAMES', RADEON_GENERIC_VIDEO_MAX_FRAMES)

    img_max_batch_pixels = _parse_int_env(env_map, 'AETHERHUB_RADEON_IMAGE_MAX_BATCH_PIXELS', RADEON_GENERIC_IMAGE_MAX_BATCH_PIXELS)
    img_max_edge = _parse_int_env(env_map, 'AETHERHUB_RADEON_IMAGE_MAX_EDGE', RADEON_GENERIC_IMAGE_MAX_EDGE)

    violations: list[dict[str, Any]] = []
    node_errors: dict[str, dict[str, Any]] = {}
    clamped_payload = copy.deepcopy(payload) if active_mode == 'clamp' else None
    clamped_prompt = clamped_payload.get('prompt') if isinstance(clamped_payload, dict) else None
    adjustments: list[str] = []

    def _add_node_err(nid: str, cls_type: str, input_name: str, msg: str, details: str, value: Any):
        entry = node_errors.setdefault(
            nid,
            {'errors': [], 'dependent_outputs': [], 'class_type': cls_type},
        )
        entry['errors'].append({
            'type': 'aetherhub_radeon_oom_guard',
            'message': msg,
            'details': details,
            'extra_info': {'input_name': input_name, 'received_value': value},
        })

    for raw_nid, node in prompt.items():
        if not isinstance(node, dict):
            continue
        cls_type = str(node.get('class_type') or '').strip()
        inputs = node.get('inputs')
        if not cls_type or not isinstance(inputs, dict):
            continue
        tier, frame_key = _classify_comfy_node(cls_type, inputs)
        if tier is None:
            continue
        nid = str(raw_nid)

        w, _ = _resolve_int_input(prompt, inputs.get('width'))
        h, _ = _resolve_int_input(prompt, inputs.get('height'))
        batch_key = next((k for k in _BATCH_KEYS if k in inputs), None)
        batch_sz = 1
        if batch_key is not None:
            b_val, _ = _resolve_int_input(prompt, inputs.get(batch_key))
            if b_val is not None and b_val > 1:
                batch_sz = b_val

        # --- Tier 1: MiniMax-H3 (~63.5 GiB weights) ---
        if tier in ('h3_video', 'h3_upscale'):
            if w is not None and h is not None and w > 0 and h > 0:
                pixels = w * h
                if pixels > h3_max_pixels or max(w, h) > h3_max_long_edge:
                    safe_w, safe_h = safe_clamped_dims(w, h, max_pixels=h3_max_pixels, max_long_edge=h3_max_long_edge)
                    if active_mode == 'clamp' and isinstance(clamped_prompt, dict):
                        clamped_prompt[raw_nid]['inputs']['width'] = safe_w
                        clamped_prompt[raw_nid]['inputs']['height'] = safe_h
                        adjustments.append(f'node #{nid} ({cls_type}): {w}x{h} -> {safe_w}x{safe_h}')
                    else:
                        msg = (
                            f'分辨率 {w}×{h}（{pixels:,} px）超过 Radeon {cgroup_limit_gib:.0f} GiB 容器 MiniMax-H3 安全上限 '
                            f'480×832 / 832×480（{h3_max_pixels:,} px）'
                        )
                        details = f'继续执行会撞穿容器内存上限导致实例 OOM 销毁并退回排队；请改为 {safe_w}×{safe_h} 出片后再后期放大。'
                        violations.append({
                            'node_id': nid, 'class_type': cls_type, 'tier': tier, 'kind': 'resolution',
                            'width': w, 'height': h, 'recommended': [safe_w, safe_h], 'message': msg,
                        })
                        _add_node_err(nid, cls_type, 'width', msg, details, [w, h])

            if tier == 'h3_video':
                length, _ = _resolve_int_input(prompt, inputs.get('length'))
                if length is not None and length > h3_max_frames:
                    if active_mode == 'clamp' and isinstance(clamped_prompt, dict):
                        clamped_prompt[raw_nid]['inputs']['length'] = h3_max_frames
                        adjustments.append(f'node #{nid} ({cls_type}): length {length} -> {h3_max_frames}')
                    else:
                        msg = f'帧数 length={length} 超过 Radeon {cgroup_limit_gib:.0f} GiB 容器安全上限（最大 {h3_max_frames} 帧）'
                        details = f'请将 length 控制在 {h3_max_frames} 以内（推荐 73~124 帧）以防容器 OOM 销毁。'
                        violations.append({
                            'node_id': nid, 'class_type': cls_type, 'tier': tier, 'kind': 'length',
                            'length': length, 'max_frames': h3_max_frames, 'message': msg,
                        })
                        _add_node_err(nid, cls_type, 'length', msg, details, length)

                if cls_type == 'MiniMaxH3ReferenceToVideo':
                    ref_sz = str(inputs.get('ref_image_size') or '').strip().lower()
                    if ref_sz == 'max':
                        if active_mode == 'clamp' and isinstance(clamped_prompt, dict):
                            clamped_prompt[raw_nid]['inputs']['ref_image_size'] = 'match'
                            adjustments.append(f"node #{nid} ({cls_type}): ref_image_size 'max' -> 'match'")
                        else:
                            msg = "参考图尺寸模式 ref_image_size='max'（2048px）会撑爆 Radeon 55 GiB 容器内存"
                            details = "请将 ref_image_size 设为 'match'。"
                            violations.append({
                                'node_id': nid, 'class_type': cls_type, 'tier': tier, 'kind': 'ref_image_size', 'message': msg,
                            })
                            _add_node_err(nid, cls_type, 'ref_image_size', msg, details, ref_sz)
            continue

        # --- Tier 2: Universal ComfyUI Video Diffusion (Wan / Hunyuan / LTX / Mochi / CogVideoX / unknown) ---
        if tier == 'generic_video':
            eff_w, eff_h = w, h
            if w is not None and h is not None and w > 0 and h > 0:
                pixels = w * h
                if pixels > vid_max_pixels or max(w, h) > vid_max_long_edge or (pixels * batch_sz) > vid_max_pixels:
                    safe_w, safe_h = safe_clamped_dims(
                        w, h,
                        max_pixels=max(32 * 32, vid_max_pixels // max(1, batch_sz)),
                        max_long_edge=vid_max_long_edge,
                        multiple=16,
                    )
                    if active_mode == 'clamp' and isinstance(clamped_prompt, dict):
                        clamped_prompt[raw_nid]['inputs']['width'] = safe_w
                        clamped_prompt[raw_nid]['inputs']['height'] = safe_h
                        if batch_key and batch_sz > 1:
                            clamped_prompt[raw_nid]['inputs'][batch_key] = 1
                        eff_w, eff_h, batch_sz = safe_w, safe_h, 1
                        adjustments.append(f'node #{nid} ({cls_type}): {w}x{h}xB{batch_sz} -> {safe_w}x{safe_h}')
                    else:
                        msg = (
                            f'视频节点 {cls_type} 分辨率 {w}×{h}'
                            + (f' (batch={batch_sz})' if batch_sz > 1 else '')
                            + f' 超过 Radeon {cgroup_limit_gib:.0f} GiB 容器通用视频安全上限（<= 720×1280 单批）'
                        )
                        details = f'避免撞穿容器 cgroup 内存导致热卡 OOM 销毁；建议降至 {safe_w}×{safe_h}（batch=1）出片后再后期放大。'
                        violations.append({
                            'node_id': nid, 'class_type': cls_type, 'tier': tier, 'kind': 'resolution',
                            'width': w, 'height': h, 'batch_size': batch_sz, 'recommended': [safe_w, safe_h], 'message': msg,
                        })
                        _add_node_err(nid, cls_type, 'width', msg, details, [w, h, batch_sz])

            frames_val = None
            if frame_key is not None:
                frames_val, _ = _resolve_int_input(prompt, inputs.get(frame_key))
            if frames_val is not None and frames_val > 0 and eff_w and eff_h:
                pixel_frames = eff_w * eff_h * frames_val * batch_sz
                if frames_val > vid_max_frames or pixel_frames > vid_max_pixel_frames:
                    safe_frames = min(vid_max_frames, max(17, vid_max_pixel_frames // max(1, eff_w * eff_h * batch_sz)))
                    if active_mode == 'clamp' and isinstance(clamped_prompt, dict) and frame_key:
                        clamped_prompt[raw_nid]['inputs'][frame_key] = safe_frames
                        adjustments.append(f'node #{nid} ({cls_type}): {frame_key} {frames_val} -> {safe_frames}')
                    else:
                        msg = (
                            f'视频节点 {cls_type} 时空负载 {eff_w}×{eff_h}×{frames_val}帧 超过 Radeon {cgroup_limit_gib:.0f} GiB 容器安全预算'
                        )
                        details = f'请降低分辨率或将 {frame_key} 控制在 {safe_frames} 帧以内以防 OOM。'
                        violations.append({
                            'node_id': nid, 'class_type': cls_type, 'tier': tier, 'kind': 'video_budget',
                            'frames': frames_val, 'safe_frames': safe_frames, 'message': msg,
                        })
                        _add_node_err(nid, cls_type, frame_key or 'length', msg, details, frames_val)
            continue

        # --- Tier 3: Universal ComfyUI Image/Latent Generation (Flux / Qwen-Image / SDXL / SD3 / unknown) ---
        if tier == 'generic_image' and w is not None and h is not None and w > 0 and h > 0:
            batch_pixels = w * h * batch_sz
            if batch_pixels > img_max_batch_pixels or max(w, h) > img_max_edge:
                safe_b = batch_sz
                if w * h <= img_max_batch_pixels and max(w, h) <= img_max_edge and batch_sz > 1:
                    safe_b = max(1, img_max_batch_pixels // (w * h))
                    safe_w, safe_h = w, h
                else:
                    safe_b = 1
                    safe_w, safe_h = safe_clamped_dims(
                        w, h, max_pixels=img_max_batch_pixels, max_long_edge=img_max_edge, multiple=16,
                    )
                if active_mode == 'clamp' and isinstance(clamped_prompt, dict):
                    clamped_prompt[raw_nid]['inputs']['width'] = safe_w
                    clamped_prompt[raw_nid]['inputs']['height'] = safe_h
                    if batch_key:
                        clamped_prompt[raw_nid]['inputs'][batch_key] = safe_b
                    adjustments.append(f'node #{nid} ({cls_type}): {w}x{h}xB{batch_sz} -> {safe_w}x{safe_h}xB{safe_b}')
                else:
                    msg = (
                        f'生图节点 {cls_type} 像素总量 {w}×{h}×batch {batch_sz}（{batch_pixels:,} px）'
                        f'超过 Radeon {cgroup_limit_gib:.0f} GiB 容器单次生图安全上限（{img_max_batch_pixels:,} px）'
                    )
                    details = f'请降至 {safe_w}×{safe_h}（batch={safe_b}）以避免容器 OOM 销毁。'
                    violations.append({
                        'node_id': nid, 'class_type': cls_type, 'tier': tier, 'kind': 'image_budget',
                        'width': w, 'height': h, 'batch_size': batch_sz, 'recommended': [safe_w, safe_h, safe_b], 'message': msg,
                    })
                    _add_node_err(nid, cls_type, 'width', msg, details, [w, h, batch_sz])

    if active_mode == 'clamp':
        if adjustments and clamped_payload is not None:
            return {'action': 'clamp', 'payload': clamped_payload, 'adjustments': adjustments}
        return {'action': 'allow'}

    if not violations:
        return {'action': 'allow'}

    first = violations[0]
    if first.get('tier') in ('h3_video', 'h3_upscale'):
        hint = '请将 MiniMax-H3 锁定在 480×832（竖屏）或 832×480（横屏）以内，出片后再做 1080×1920 后期放大，避免容器 OOM 销毁退回排队。'
    else:
        hint = '已提前拦截以防撞穿 55 GiB cgroup 导致容器销毁退回排队；请下调分辨率/帧数/批大小后重试。'
    summary_msg = f'AetherHub Radeon OOM 红线拦截：{first["message"]}。{hint}'
    summary_details = (
        '; '.join(f"node #{v['node_id']} ({v['class_type']}): {v['message']}" for v in violations)
        + " | 如需自动缩放可在 extra_data 设置 aetherhub_oom_guard='clamp'；确需放行可设 aetherhub_allow_unsafe_oom=true。"
    )
    return {
        'action': 'block',
        'status': 400,
        'violations': violations,
        'body': {
            'error': {
                'type': 'aetherhub_radeon_oom_guard',
                'message': summary_msg,
                'details': summary_details,
                'extra_info': {
                    'guard': 'radeon_cgroup_oom',
                    'cgroup_limit_gib': cgroup_limit_gib,
                    'h3_max_pixels': h3_max_pixels,
                    'h3_max_long_edge': h3_max_long_edge,
                    'h3_max_frames': h3_max_frames,
                    'video_max_pixels': vid_max_pixels,
                    'image_max_batch_pixels': img_max_batch_pixels,
                    'recommended_vertical': [480, 832],
                    'recommended_landscape': [832, 480],
                },
            },
            'node_errors': node_errors,
        },
    }


# Alias for callers referencing the model-agnostic guard name directly.
inspect_radeon_comfy_prompt = inspect_h3_prompt
