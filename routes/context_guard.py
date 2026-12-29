"""Context-overflow defense, dynamic max_tokens clamping, token estimation, and loop guard for Agent traffic."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import threading

DEFAULT_GATEWAY_SETTINGS = {
    'fallback_enabled': False,
    'fallback_main': '',
    'fallback_fast': '',
    'context_guard_mode': 'clamp_only',  # 'off' | 'clamp_only' | 'safe'
    'compact_tools_on_pressure': False,
    'loop_guard_enabled': True,
    'auto_requeue_radeon': False,
    'radeon_min_credits_floor': 5.0,
    'radeon_idle_stop_sec': 3600,
}

_THINK_TAG_RE = re.compile(r'<think>.*?</think>\s*', re.DOTALL | re.IGNORECASE)
_LIGHTWEIGHT_MODEL_HINTS = ('haiku', 'mini', 'nano', 'flash', 'lite', 'small', 'fast', 'instant')
_BORDER_ONLY_CHARS = frozenset('|-=_+*#~` \t\r\n:')
_MAX_SESSION_ANCHORS = 256
_ANCHOR_LOCK = threading.Lock()
_SESSION_ANCHORS: dict[str, dict] = {}


def reset_session_anchors() -> None:
    """Clear all locked safe-mode compaction anchors (useful in tests)."""
    with _ANCHOR_LOCK:
        _SESSION_ANCHORS.clear()


def normalize_gateway_settings(raw: dict | None) -> dict:
    """Return a validated gateway settings dictionary merged with defaults."""
    out = dict(DEFAULT_GATEWAY_SETTINGS)
    if not isinstance(raw, dict):
        return out
    if isinstance(raw.get('fallback_enabled'), bool):
        out['fallback_enabled'] = raw['fallback_enabled']
    for key in ('fallback_main', 'fallback_fast'):
        val = raw.get(key)
        if isinstance(val, str):
            clean = ''.join(ch for ch in val.strip() if ord(ch) >= 32)[:128]
            out[key] = clean
    mode = raw.get('context_guard_mode')
    if isinstance(mode, str) and mode in {'off', 'clamp_only', 'safe'}:
        out['context_guard_mode'] = mode
    if isinstance(raw.get('compact_tools_on_pressure'), bool):
        out['compact_tools_on_pressure'] = raw['compact_tools_on_pressure']
    if isinstance(raw.get('loop_guard_enabled'), bool):
        out['loop_guard_enabled'] = raw['loop_guard_enabled']
    if isinstance(raw.get('auto_requeue_radeon'), bool):
        out['auto_requeue_radeon'] = raw['auto_requeue_radeon']
    raw_floor = raw.get('radeon_min_credits_floor')
    if isinstance(raw_floor, (int, float)) and not isinstance(raw_floor, bool):
        out['radeon_min_credits_floor'] = round(max(0.0, min(float(raw_floor), 10000.0)), 2)
    raw_qtimeout = raw.get('radeon_queue_timeout_sec')
    if isinstance(raw_qtimeout, (int, float)) and not isinstance(raw_qtimeout, bool):
        fval = float(raw_qtimeout)
        if math.isfinite(fval):
            if fval <= 0:
                out['radeon_queue_timeout_sec'] = 0
            else:
                out['radeon_queue_timeout_sec'] = int(round(max(60.0, min(fval, 86400.0))))
    raw_idle = raw.get('radeon_idle_stop_sec')
    if isinstance(raw_idle, (int, float)) and not isinstance(raw_idle, bool):
        ival = float(raw_idle)
        if math.isfinite(ival):
            if ival <= 0:
                out['radeon_idle_stop_sec'] = 0
            else:
                out['radeon_idle_stop_sec'] = int(round(max(300.0, min(ival, 86400.0))))
    return out


def is_lightweight_model_name(model_name: str) -> bool:
    low = str(model_name or '').strip().lower()
    if not low:
        return False
    return any(hint in low for hint in _LIGHTWEIGHT_MODEL_HINTS)


def estimate_tokens_text(text: str) -> int:
    """Fast deterministic token estimator calibrated for mixed CJK, English, and JSON/code."""
    if not text:
        return 0
    cjk = 0
    for ch in text:
        code = ord(ch)
        if 0x3000 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF or 0xF900 <= code <= 0xFAFF:
            cjk += 1
    other = len(text) - cjk
    est = int(cjk * 0.72 + other * 0.28)
    return max(1, est)


def _estimate_content_tokens(content) -> int:
    if isinstance(content, str):
        return estimate_tokens_text(content)
    if isinstance(content, list):
        total = 0
        for part in content:
            if not isinstance(part, dict):
                total += estimate_tokens_text(str(part))
                continue
            ptype = part.get('type')
            if ptype in {'text', 'input_text', 'output_text'}:
                total += estimate_tokens_text(str(part.get('text') or ''))
            elif ptype in {'image_url', 'image', 'input_image'}:
                total += 1000
            elif ptype == 'thinking':
                total += estimate_tokens_text(str(part.get('thinking') or ''))
            else:
                total += estimate_tokens_text(json.dumps(part, ensure_ascii=False))
        return total
    if content is None:
        return 0
    return estimate_tokens_text(str(content))


def estimate_openai_request_tokens(payload: dict) -> int:
    """Estimate total input tokens for an OpenAI Chat Completions payload."""
    if not isinstance(payload, dict):
        return 0
    total = 4
    for msg in payload.get('messages') or []:
        if not isinstance(msg, dict):
            continue
        total += 4
        total += _estimate_content_tokens(msg.get('content'))
        reasoning = msg.get('reasoning_content') or msg.get('reasoning')
        if isinstance(reasoning, str) and reasoning:
            total += estimate_tokens_text(reasoning)
        if msg.get('tool_calls'):
            total += estimate_tokens_text(json.dumps(msg['tool_calls'], ensure_ascii=False))
    tools = payload.get('tools')
    if isinstance(tools, list) and tools:
        total += estimate_tokens_text(json.dumps(tools, ensure_ascii=False))
    return total


def estimate_anthropic_input_tokens(payload: dict) -> int:
    """Estimate total input tokens for an Anthropic /v1/messages or /count_tokens payload."""
    if not isinstance(payload, dict):
        return 0
    total = 4
    sys_val = payload.get('system')
    if isinstance(sys_val, str):
        total += estimate_tokens_text(sys_val) + 4
    elif isinstance(sys_val, list):
        total += _estimate_content_tokens(sys_val) + 4
    for msg in payload.get('messages') or []:
        if not isinstance(msg, dict):
            continue
        total += 4
        total += _estimate_content_tokens(msg.get('content'))
    tools = payload.get('tools')
    if isinstance(tools, list) and tools:
        total += estimate_tokens_text(json.dumps(tools, ensure_ascii=False))
    return total


def _strip_thinking_from_message(msg: dict) -> bool:
    changed = False
    for k in ('reasoning_content', 'reasoning'):
        if msg.get(k):
            msg.pop(k, None)
            changed = True
    content = msg.get('content')
    if isinstance(content, str) and '<think>' in content.lower():
        cleaned = _THINK_TAG_RE.sub('', content).strip()
        if cleaned != content:
            msg['content'] = cleaned
            changed = True
    return changed


def _fold_tool_text(text: str, head: int = 1200, tail: int = 1200) -> tuple[str, bool]:
    if len(text) <= head + tail + 240:
        return text, False
    omitted = len(text) - head - tail
    folded = (
        f'{text[:head]}\n\n'
        f'...[已由 AetherHub 上下文卫士折叠 {omitted:,} 字符历史工具输出]...\n\n'
        f'{text[-tail:]}'
    )
    return folded, True


def _compact_tools_schema(tools: list) -> tuple[list, bool]:
    """Trim verbose tool descriptions while preserving every parameter key, type, enum, and required field."""
    changed = False
    out = []
    for item in tools:
        if not isinstance(item, dict):
            out.append(item)
            continue
        tcopy = copy.deepcopy(item)
        fn = tcopy.get('function') if isinstance(tcopy.get('function'), dict) else tcopy
        desc = fn.get('description')
        if isinstance(desc, str) and len(desc) > 220:
            first_line = desc.strip().splitlines()[0].strip()
            short = first_line[:200] if len(first_line) >= 30 else ' '.join(desc.split())[:200]
            fn['description'] = short + '…'
            changed = True
        params = fn.get('parameters')
        if isinstance(params, dict) and isinstance(params.get('properties'), dict):
            for prop in params['properties'].values():
                if isinstance(prop, dict) and isinstance(prop.get('description'), str) and len(prop['description']) > 120:
                    prop['description'] = ' '.join(prop['description'].split())[:100] + '…'
                    changed = True
        out.append(tcopy)
    return out, changed


def _group_atomic_units(messages: list[dict]) -> list[list[dict]]:
    """Group messages into atomic units so assistant(tool_calls) and its tool replies are never split."""
    units: list[list[dict]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if msg.get('role') == 'assistant' and msg.get('tool_calls'):
            unit = [msg]
            i += 1
            while i < n and messages[i].get('role') == 'tool':
                unit.append(messages[i])
                i += 1
            units.append(unit)
        else:
            units.append([msg])
            i += 1
    return units


def _digest_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)
    return hashlib.sha256(raw.encode('utf8')).hexdigest()[:24]


def _session_anchor_key(payload: dict, context_limit: int) -> str:
    msgs = [m for m in (payload.get('messages') or []) if isinstance(m, dict)]
    sys_head = []
    idx = 0
    while idx < len(msgs) and msgs[idx].get('role') == 'system':
        sys_head.append(msgs[idx])
        idx += 1
    first_non_sys = msgs[idx] if idx < len(msgs) else None
    key_obj = {
        'model': str(payload.get('model') or ''),
        'context_limit': int(context_limit),
        'sys_head': sys_head,
        'first_msg': first_non_sys,
        'tools_digest': _digest_obj(payload.get('tools')) if payload.get('tools') else '',
    }
    return _digest_obj(key_obj)


def _get_session_anchor(key: str) -> dict | None:
    with _ANCHOR_LOCK:
        anchor = _SESSION_ANCHORS.get(key)
        return dict(anchor) if isinstance(anchor, dict) else None


def _set_session_anchor(key: str, anchor: dict) -> None:
    with _ANCHOR_LOCK:
        if key in _SESSION_ANCHORS:
            _SESSION_ANCHORS.pop(key, None)
        elif len(_SESSION_ANCHORS) >= _MAX_SESSION_ANCHORS:
            oldest = next(iter(_SESSION_ANCHORS))
            _SESSION_ANCHORS.pop(oldest, None)
        _SESSION_ANCHORS[key] = dict(anchor)


def _merge_omission_into_system(sys_msgs: list[dict], notice: str) -> list[dict]:
    """Attach omission note into the leading system message (never injecting a user message)."""
    out = copy.deepcopy(sys_msgs)
    if not out:
        return [{'role': 'system', 'content': notice}]
    first = out[0]
    content = first.get('content')
    if isinstance(content, str):
        first['content'] = (content.rstrip() + '\n\n' + notice) if content.strip() else notice
    elif isinstance(content, list):
        first['content'] = list(content) + [{'type': 'text', 'text': '\n\n' + notice}]
    else:
        first['content'] = notice
    return out


def _compose_safe_messages(
    sys_msgs: list[dict],
    body_units: list[list[dict]],
    *,
    pinned_user_idx: int | None,
    drop_end: int,
    dropped_turns: int,
    context_limit: int,
) -> list[dict]:
    if dropped_turns > 0:
        notice = (
            f'[AetherHub 上下文卫士：为防止超出 {context_limit:,} 上下文上限，'
            f'已安全省略早期 {dropped_turns} 轮历史对话]'
        )
        result = _merge_omission_into_system(sys_msgs, notice)
    else:
        result = copy.deepcopy(sys_msgs)
    if pinned_user_idx is not None and 0 <= pinned_user_idx < len(body_units) and pinned_user_idx < drop_end:
        result.extend(copy.deepcopy(body_units[pinned_user_idx]))
    for unit in body_units[drop_end:]:
        result.extend(copy.deepcopy(unit))
    return result


def _apply_pre_anchor_reclaim(
    messages: list[dict],
    limit_idx: int,
    *,
    strip_thinking: bool = True,
    fold_tools: bool = True,
) -> tuple[int, int]:
    """Strip old reasoning and optionally fold oversized old tool outputs strictly before limit_idx."""
    trimmed_thinking = 0
    folded_tools = 0
    bound = max(0, min(int(limit_idx), len(messages)))
    for idx in range(0, bound):
        m = messages[idx]
        if not isinstance(m, dict):
            continue
        if strip_thinking and m.get('role') == 'assistant':
            if _strip_thinking_from_message(m):
                trimmed_thinking += 1
        elif fold_tools and m.get('role') == 'tool' and isinstance(m.get('content'), str):
            folded, did_fold = _fold_tool_text(m['content'])
            if did_fold:
                m['content'] = folded
                folded_tools += 1
    return trimmed_thinking, folded_tools


def _next_drop_step(
    body_units: list[list[dict]],
    *,
    pinned_user_idx: int | None,
    drop_end: int,
    protected_tail_units: int,
) -> tuple[int | None, int, int] | None:
    """Advance drop cursor by one role-safe step without ever producing consecutive user turns or orphan tools.

    Returns (new_pinned_user_idx, new_drop_end, turns_delta) or None if no further safe drop exists.
    """
    n = len(body_units)
    tail_start = max(0, n - protected_tail_units)
    if drop_end >= tail_start:
        return None

    if pinned_user_idx is not None and 0 <= pinned_user_idx < n and body_units[pinned_user_idx][0].get('role') == 'user':
        cur_role = body_units[drop_end][0].get('role')
        next_idx = drop_end + 1
        next_role = body_units[next_idx][0].get('role') if next_idx < n else None

        # Multi-step agent loop under pinned user: [U, A0(+T), A1(+T), ...] -> drop A0(+T), keep U
        if cur_role == 'assistant' and next_role == 'assistant':
            return pinned_user_idx, drop_end + 1, 1

        # Single assistant reply between pinned user and next user: [U, A(+T), U_next, ...] -> drop U + A(+T), pin U_next
        if cur_role == 'assistant' and next_role == 'user':
            return next_idx, next_idx + 1, 1

        # Adjacent user right after pinned user -> drop old pinned user and advance to cur user
        if cur_role == 'user':
            return drop_end, drop_end + 1, 1

        return None

    # No pinned user: if cur is user, pin it and step past its first following unit or drop cleanly
    cur_role = body_units[drop_end][0].get('role')
    if cur_role == 'user':
        next_idx = drop_end + 1
        if next_idx < n and body_units[next_idx][0].get('role') == 'user':
            return next_idx, next_idx + 1, 1
        if next_idx < tail_start and body_units[next_idx][0].get('role') == 'assistant':
            after_idx = next_idx + 1
            after_role = body_units[after_idx][0].get('role') if after_idx < n else None
            if after_role == 'assistant':
                return drop_end, after_idx, 1
            if after_role == 'user':
                return after_idx, after_idx + 1, 1
        return None

    # Unusual input not starting with user: drop oldest single unit
    return None, drop_end + 1, 1


def apply_context_guard(
    payload: dict,
    *,
    context_limit: int | None,
    settings: dict | None = None,
) -> tuple[dict, dict]:
    """Protect an OpenAI-formatted request from overflowing upstream n_ctx.

    Design goals:
    - Default mode is 'clamp_only': never silently rewrite history so native client /compact works.
    - Auto-clamp overly large max_tokens / max_completion_tokens to prevent spurious 400 errors.
    - In 'safe' mode, lock a per-session compaction anchor so subsequent turns below 85% keep an
      identical KV-cache prefix instead of drifting on every turn:
      1) Strip old reasoning / <think> blocks (before locked watermark)
      2) Fold oversized historical tool outputs (never touching the active turn)
      3) Never mutate tools schema mid-conversation (preserves KV cache from token 0)
      4) Atomically drop oldest turns (assistant(tool_calls)+tool intact), merge omission note
         into system prompt, and strictly preserve role alternation (zero consecutive user msgs)
    - Preserve initial_estimated_input (untrimmed token estimate) in report for client /compact.
    - Never silently truncate the system prompt: if irreducible prompt still exceeds context_limit,
      return an explicit overflow_error for standard context_length_exceeded reporting.
    """
    cfg = normalize_gateway_settings(settings)
    mode = cfg['context_guard_mode']
    initial_est_in = estimate_openai_request_tokens(payload)
    est_in = initial_est_in
    report = {
        'mode': mode,
        'context_limit': context_limit,
        'initial_estimated_input': initial_est_in,
        'untrimmed_estimated_input': initial_est_in,
        'estimated_input': est_in,
        'clamped_max_tokens': None,
        'trimmed_thinking': 0,
        'folded_tool_results': 0,
        'compacted_tools': False,
        'dropped_turns': 0,
        'anchor_reused': False,
        'intervened': False,
        'overflow_error': None,
    }

    if mode == 'off' or not isinstance(context_limit, int) or context_limit < 1024:
        return payload, report

    out = copy.deepcopy(payload)
    safety_margin = max(128, min(512, context_limit // 32))
    high_water = int(context_limit * 0.85)
    target_water = int(context_limit * 0.65)

    if mode == 'safe' and est_in >= high_water:
        raw_messages = out.get('messages')
        if isinstance(raw_messages, list) and len(raw_messages) > 2:
            msgs = [m for m in raw_messages if isinstance(m, dict)]
            sys_end = 0
            while sys_end < len(msgs) and msgs[sys_end].get('role') == 'system':
                sys_end += 1
            sys_msgs = msgs[:sys_end]
            raw_body_units = _group_atomic_units(msgs[sys_end:])

            # Find protected tail start so we never fold/strip the active latest turn.
            protected_tail_start = max(sys_end, len(msgs) - 2)
            while protected_tail_start > sys_end and msgs[protected_tail_start].get('role') == 'tool':
                protected_tail_start -= 1
            if protected_tail_start > sys_end and msgs[protected_tail_start - 1].get('role') == 'assistant' and msgs[protected_tail_start - 1].get('tool_calls'):
                # Do not split active assistant(tool_calls) from its tool reply
                if protected_tail_start < len(msgs) and msgs[protected_tail_start].get('role') == 'tool':
                    protected_tail_start -= 1

            sess_key = _session_anchor_key(payload, context_limit)
            anchor = _get_session_anchor(sess_key)

            anchor_applied = False
            cur_pinned_user: int | None = 0 if (raw_body_units and raw_body_units[0][0].get('role') == 'user') else None
            cur_drop_end = 1 if cur_pinned_user == 0 else 0
            cur_dropped_turns = 0
            cur_mutate_limit = 0

            # 1) Try replaying locked session anchor first to preserve KV cache prefix stability.
            if anchor is not None:
                a_drop_end = int(anchor.get('drop_end', 0))
                a_pinned = anchor.get('pinned_user_idx')
                if a_pinned is not None:
                    a_pinned = int(a_pinned)
                a_dropped = int(anchor.get('dropped_turns', 0))
                a_mutate_limit = int(anchor.get('mutate_before_msg_idx', 0))
                a_strip_thinking = bool(anchor.get('strip_thinking', True))
                a_fold_tools = bool(anchor.get('fold_tools', True))
                a_digest = str(anchor.get('anchor_digest') or '')

                valid_anchor = False
                if a_dropped > 0 and a_drop_end <= len(raw_body_units):
                    anchor_idx = a_drop_end if a_drop_end < len(raw_body_units) else a_pinned
                    if anchor_idx is not None and 0 <= anchor_idx < len(raw_body_units):
                        if _digest_obj(raw_body_units[anchor_idx]) == a_digest:
                            valid_anchor = True
                elif a_dropped == 0 and 0 < a_mutate_limit <= len(msgs):
                    if _digest_obj(msgs[a_mutate_limit - 1]) == a_digest:
                        valid_anchor = True

                if valid_anchor:
                    working_msgs = copy.deepcopy(msgs)
                    t_cnt, f_cnt = _apply_pre_anchor_reclaim(
                        working_msgs,
                        a_mutate_limit,
                        strip_thinking=a_strip_thinking,
                        fold_tools=a_fold_tools,
                    )
                    w_sys = working_msgs[:sys_end]
                    w_units = _group_atomic_units(working_msgs[sys_end:])
                    candidate = _compose_safe_messages(
                        w_sys,
                        w_units,
                        pinned_user_idx=a_pinned,
                        drop_end=a_drop_end,
                        dropped_turns=a_dropped,
                        context_limit=context_limit,
                    )
                    out['messages'] = candidate
                    est_in = estimate_openai_request_tokens(out)
                    report['trimmed_thinking'] = t_cnt
                    report['folded_tool_results'] = f_cnt
                    report['dropped_turns'] = a_dropped
                    cur_pinned_user = a_pinned
                    cur_drop_end = a_drop_end
                    cur_dropped_turns = a_dropped
                    cur_mutate_limit = a_mutate_limit
                    if est_in < high_water:
                        report['anchor_reused'] = True
                        anchor_applied = True

            # 2) If no locked anchor or anchored prompt crossed 85% high watermark again, advance epoch down to 65%.
            if not anchor_applied:
                working_msgs = copy.deepcopy(msgs)
                mutate_limit = max(cur_mutate_limit, protected_tail_start)
                # Stage 1: Strip old assistant thinking/reasoning blocks up to protected_tail_start.
                t_cnt = 0
                for idx in range(sys_end, mutate_limit):
                    m = working_msgs[idx]
                    if m.get('role') == 'assistant' and _strip_thinking_from_message(m):
                        t_cnt += 1
                report['trimmed_thinking'] = t_cnt

                w_sys = working_msgs[:sys_end]
                w_units = _group_atomic_units(working_msgs[sys_end:])
                out['messages'] = _compose_safe_messages(
                    w_sys,
                    w_units,
                    pinned_user_idx=cur_pinned_user,
                    drop_end=cur_drop_end,
                    dropped_turns=cur_dropped_turns,
                    context_limit=context_limit,
                )
                est_in = estimate_openai_request_tokens(out)

                # Stage 2: Fold oversized historical tool outputs (strictly older than active turn).
                f_cnt = 0
                did_run_fold = False
                if est_in > target_water:
                    did_run_fold = True
                    for idx in range(sys_end, mutate_limit):
                        m = working_msgs[idx]
                        if m.get('role') == 'tool' and isinstance(m.get('content'), str):
                            folded, did_fold = _fold_tool_text(m['content'])
                            if did_fold:
                                m['content'] = folded
                                f_cnt += 1
                    report['folded_tool_results'] = f_cnt
                    w_units = _group_atomic_units(working_msgs[sys_end:])
                    out['messages'] = _compose_safe_messages(
                        w_sys,
                        w_units,
                        pinned_user_idx=cur_pinned_user,
                        drop_end=cur_drop_end,
                        dropped_turns=cur_dropped_turns,
                        context_limit=context_limit,
                    )
                    est_in = estimate_openai_request_tokens(out)

                # Stage 3 intentionally disabled: never mutate `tools` mid-conversation (preserves KV cache).

                # Stage 4: Atomically drop oldest turns while preserving system + strict role alternation.
                protected_tail_units = 2
                if est_in > target_water and len(w_units) > protected_tail_units:
                    while est_in > target_water:
                        step = _next_drop_step(
                            w_units,
                            pinned_user_idx=cur_pinned_user,
                            drop_end=cur_drop_end,
                            protected_tail_units=protected_tail_units,
                        )
                        if step is None:
                            break
                        cur_pinned_user, cur_drop_end, turns_delta = step
                        cur_dropped_turns += turns_delta
                        out['messages'] = _compose_safe_messages(
                            w_sys,
                            w_units,
                            pinned_user_idx=cur_pinned_user,
                            drop_end=cur_drop_end,
                            dropped_turns=cur_dropped_turns,
                            context_limit=context_limit,
                        )
                        est_in = estimate_openai_request_tokens(out)
                    report['dropped_turns'] = cur_dropped_turns

                # Lock the new session anchor for KV cache prefix stability on subsequent turns.
                if cur_dropped_turns > 0 and cur_drop_end <= len(raw_body_units):
                    anchor_idx = cur_drop_end if cur_drop_end < len(raw_body_units) else cur_pinned_user
                    if anchor_idx is not None and 0 <= anchor_idx < len(raw_body_units):
                        _set_session_anchor(
                            sess_key,
                            {
                                'pinned_user_idx': cur_pinned_user,
                                'drop_end': cur_drop_end,
                                'dropped_turns': cur_dropped_turns,
                                'mutate_before_msg_idx': mutate_limit,
                                'strip_thinking': True,
                                'fold_tools': did_run_fold,
                                'anchor_digest': _digest_obj(raw_body_units[anchor_idx]),
                            },
                        )
                elif (report['trimmed_thinking'] or report['folded_tool_results']) and 0 < mutate_limit <= len(msgs):
                    _set_session_anchor(
                        sess_key,
                        {
                            'pinned_user_idx': cur_pinned_user,
                            'drop_end': cur_drop_end,
                            'dropped_turns': 0,
                            'mutate_before_msg_idx': mutate_limit,
                            'strip_thinking': True,
                            'fold_tools': did_run_fold,
                            'anchor_digest': _digest_obj(msgs[mutate_limit - 1]),
                        },
                    )

    report['estimated_input'] = est_in
    if report['trimmed_thinking'] or report['folded_tool_results'] or report['compacted_tools'] or report['dropped_turns']:
        report['intervened'] = True

    # Stage 5: Hard irreducible overflow check (never silently chop system prompt).
    available_out = context_limit - est_in - safety_margin
    if available_out < 64:
        report['overflow_error'] = (
            f'输入内容过长（估算约 {est_in:,} tokens），超出当前节点上下文上限（{context_limit:,} tokens）。'
            '建议在部署工作台调大上下文（接 Agent 建议 ≥64K）、切换更大显存节点，或减少已挂载的 MCP/工具数量。'
        )
        return out, report

    # Dynamic max_tokens / max_completion_tokens auto-clamp.
    for key in ('max_completion_tokens', 'max_tokens'):
        raw_val = out.get(key)
        if raw_val is not None:
            try:
                req_max = int(raw_val)
            except (TypeError, ValueError):
                continue
            if req_max > available_out:
                out[key] = available_out
                report['clamped_max_tokens'] = available_out
                report['intervened'] = True

    return out, report


def _is_low_entropy_border(pattern: str) -> bool:
    """Return True for pure markdown table dividers / decorative rules so prose tables don't false-trip."""
    stripped = pattern.strip()
    if not stripped:
        return True
    return all(ch in _BORDER_ONLY_CHARS for ch in stripped)


class StreamLoopGuard:
    """Lightweight sliding-window repetition detector covering text, reasoning, and tool_calls.arguments."""

    def __init__(self, *, enabled: bool = True, max_buf: int = 2000, allow_short_json_loops: bool = False):
        self.enabled = bool(enabled)
        self.max_buf = max_buf
        self.allow_short_json_loops = bool(allow_short_json_loops)
        self._buf = ''
        self._since_check = 0
        self.triggered = False
        self._tool_guards: dict[str, StreamLoopGuard] = {}

    def feed(self, text: str) -> bool:
        """Feed a generated delta. Returns True if a repetition loop is detected."""
        if not self.enabled or not text or self.triggered:
            return self.triggered
        self._buf += text
        if len(self._buf) > self.max_buf:
            self._buf = self._buf[-self.max_buf:]
        self._since_check += len(text)
        check_step = 48 if self.allow_short_json_loops else 96
        if self._since_check < check_step:
            return False
        self._since_check = 0

        tail = self._buf
        tlen = len(tail)
        anchor_len = 24 if self.allow_short_json_loops else 32
        if tlen < anchor_len * 5:
            return False
        anchor = tail[-anchor_len:]
        if not anchor.strip():
            return False
        search_end = tlen - anchor_len
        for _ in range(10 if self.allow_short_json_loops else 6):
            prev = tail.rfind(anchor, 0, search_end)
            if prev == -1:
                break
            period = (tlen - anchor_len) - prev
            if self.allow_short_json_loops and 3 <= period < anchor_len:
                repeats = max(5, (120 + period - 1) // period)
                if tlen >= period * repeats:
                    pattern = tail[-period:]
                    if pattern.strip() and tail[-period * repeats:] == pattern * repeats:
                        self.triggered = True
                        return True
            if anchor_len <= period <= 320 and tlen >= period * 5:
                pattern = tail[-period:]
                if pattern.strip() and tail[-period * 5:] == pattern * 5:
                    if not self.allow_short_json_loops and _is_low_entropy_border(pattern):
                        pass
                    else:
                        self.triggered = True
                        return True
            if prev == 0:
                break
            search_end = prev
        return False

    def feed_tool_arguments(self, arguments: str, *, slot: int | str = 0) -> bool:
        """Feed a tool_calls.function.arguments JSON delta for a given tool slot."""
        if not self.enabled or not arguments or self.triggered:
            return self.triggered
        key = str(slot)
        sub = self._tool_guards.get(key)
        if sub is None:
            sub = StreamLoopGuard(enabled=True, max_buf=self.max_buf, allow_short_json_loops=True)
            self._tool_guards[key] = sub
        if sub.feed(arguments):
            self.triggered = True
            return True
        return False

    def feed_delta(self, delta: dict) -> bool:
        """Inspect an OpenAI SSE choice delta (content, reasoning, and tool_calls.arguments)."""
        if not self.enabled or not isinstance(delta, dict) or self.triggered:
            return self.triggered
        for field in ('content', 'reasoning_content', 'reasoning'):
            piece = delta.get(field)
            if isinstance(piece, str) and piece:
                if self.feed(piece):
                    return True
        for idx, tc in enumerate(delta.get('tool_calls') or []):
            if not isinstance(tc, dict):
                continue
            fn = tc.get('function')
            if not isinstance(fn, dict):
                continue
            arg_piece = fn.get('arguments')
            if isinstance(arg_piece, str) and arg_piece:
                slot = tc.get('index', tc.get('id', idx))
                if self.feed_tool_arguments(arg_piece, slot=slot):
                    return True
        return False
