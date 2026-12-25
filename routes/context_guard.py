"""Context-overflow defense, dynamic max_tokens clamping, token estimation, and loop guard for Agent traffic."""
from __future__ import annotations

import copy
import json
import re

DEFAULT_GATEWAY_SETTINGS = {
    'fallback_enabled': False,
    'fallback_main': '',
    'fallback_fast': '',
    'context_guard_mode': 'safe',  # 'off' | 'clamp_only' | 'safe'
    'compact_tools_on_pressure': True,
    'loop_guard_enabled': True,
    'auto_requeue_radeon': False,
    'radeon_min_credits_floor': 5.0,
}

_THINK_TAG_RE = re.compile(r'<think>.*?</think>\s*', re.DOTALL | re.IGNORECASE)
_LIGHTWEIGHT_MODEL_HINTS = ('haiku', 'mini', 'nano', 'flash', 'lite', 'small', 'fast', 'instant')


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


def apply_context_guard(
    payload: dict,
    *,
    context_limit: int | None,
    settings: dict | None = None,
) -> tuple[dict, dict]:
    """Protect an OpenAI-formatted request from overflowing upstream n_ctx.

    Design goals:
    - Preserve KV prompt cache on normal turns (zero mutation below 85% high watermark).
    - Auto-clamp overly large max_tokens / max_completion_tokens to prevent spurious 400 errors.
    - When crossing 85% of context_limit in 'safe' mode, batch-reclaim down to ~65% so subsequent
      turns regain KV cache locality:
      1) Strip old reasoning / <think> blocks
      2) Fold oversized historical tool outputs (never touching the latest turn)
      3) Optionally compress verbose tool descriptions
      4) Drop oldest middle atomic turns (preserving system, first user goal, and recent turns)
    - Never silently truncate the system prompt: if irreducible prompt still exceeds context_limit,
      return an explicit overflow_error for standard context_length_exceeded reporting.
    """
    cfg = normalize_gateway_settings(settings)
    mode = cfg['context_guard_mode']
    est_in = estimate_openai_request_tokens(payload)
    report = {
        'mode': mode,
        'context_limit': context_limit,
        'initial_estimated_input': est_in,
        'estimated_input': est_in,
        'clamped_max_tokens': None,
        'trimmed_thinking': 0,
        'folded_tool_results': 0,
        'compacted_tools': False,
        'dropped_turns': 0,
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
        messages = out.get('messages')
        if isinstance(messages, list) and len(messages) > 2:
            # Find index of the latest non-tool turn boundary so we never fold active turn results.
            protected_tail_start = max(0, len(messages) - 2)
            while protected_tail_start > 0 and messages[protected_tail_start].get('role') == 'tool':
                protected_tail_start -= 1

            # Stage 1: Strip old assistant thinking/reasoning blocks.
            for idx in range(0, protected_tail_start):
                m = messages[idx]
                if isinstance(m, dict) and m.get('role') == 'assistant':
                    if _strip_thinking_from_message(m):
                        report['trimmed_thinking'] += 1
            est_in = estimate_openai_request_tokens(out)

            # Stage 2: Fold oversized historical tool outputs (older than active turn).
            if est_in > target_water:
                for idx in range(0, protected_tail_start):
                    m = messages[idx]
                    if isinstance(m, dict) and m.get('role') == 'tool' and isinstance(m.get('content'), str):
                        folded, did_fold = _fold_tool_text(m['content'])
                        if did_fold:
                            m['content'] = folded
                            report['folded_tool_results'] += 1
                est_in = estimate_openai_request_tokens(out)

        # Stage 3: Compress verbose tool descriptions under high pressure.
        if est_in > target_water and cfg.get('compact_tools_on_pressure') and isinstance(out.get('tools'), list):
            compacted, did_compact = _compact_tools_schema(out['tools'])
            if did_compact:
                out['tools'] = compacted
                report['compacted_tools'] = True
                est_in = estimate_openai_request_tokens(out)

        # Stage 4: Atomically drop oldest middle turns while keeping system + first user goal + recent turns.
        if est_in > target_water and isinstance(out.get('messages'), list):
            msgs = [m for m in out['messages'] if isinstance(m, dict)]
            lead_end = 0
            while lead_end < len(msgs) and msgs[lead_end].get('role') == 'system':
                lead_end += 1
            if lead_end < len(msgs) and msgs[lead_end].get('role') == 'user':
                lead_end += 1
            head_msgs = msgs[:lead_end]
            rest_units = _group_atomic_units(msgs[lead_end:])
            keep_tail_units = 2
            if len(rest_units) > keep_tail_units:
                middle_units = rest_units[:-keep_tail_units]
                tail_units = rest_units[-keep_tail_units:]
                dropped = 0
                while middle_units and est_in > target_water:
                    middle_units.pop(0)
                    dropped += 1
                    candidate_msgs = list(head_msgs)
                    if dropped > 0:
                        candidate_msgs.append({
                            'role': 'user',
                            'content': f'[AetherHub 上下文卫士：为防止超出 {context_limit:,} 上下文上限，已安全省略早期 {dropped} 轮历史对话]',
                        })
                    for u in middle_units:
                        candidate_msgs.extend(u)
                    for u in tail_units:
                        candidate_msgs.extend(u)
                    out['messages'] = candidate_msgs
                    est_in = estimate_openai_request_tokens(out)
                report['dropped_turns'] = dropped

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


class StreamLoopGuard:
    """Lightweight sliding-window repetition detector to stop runaway open-model loops."""

    def __init__(self, *, enabled: bool = True, max_buf: int = 2000):
        self.enabled = bool(enabled)
        self.max_buf = max_buf
        self._buf = ''
        self._since_check = 0
        self.triggered = False

    def feed(self, text: str) -> bool:
        """Feed a generated delta. Returns True if a repetition loop is detected."""
        if not self.enabled or not text or self.triggered:
            return self.triggered
        self._buf += text
        if len(self._buf) > self.max_buf:
            self._buf = self._buf[-self.max_buf:]
        self._since_check += len(text)
        if self._since_check < 96:
            return False
        self._since_check = 0

        tail = self._buf
        tlen = len(tail)
        anchor_len = 32
        if tlen < anchor_len * 5:
            return False
        anchor = tail[-anchor_len:]
        if not anchor.strip():
            return False
        search_end = tlen - anchor_len
        for _ in range(6):
            prev = tail.rfind(anchor, 0, search_end)
            if prev == -1:
                break
            period = (tlen - anchor_len) - prev
            if anchor_len <= period <= 320 and tlen >= period * 5:
                pattern = tail[-period:]
                if pattern.strip() and tail[-period * 5:] == pattern * 5:
                    self.triggered = True
                    return True
            if prev == 0:
                break
            search_end = prev
        return False
