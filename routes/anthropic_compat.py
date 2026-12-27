"""Anthropic Messages API (/v1/messages) compatibility layer over OpenAI /chat/completions."""
import json
import secrets
import time

from aiohttp import ClientError

from routes.context_guard import StreamLoopGuard


class UpstreamStreamError(ClientError):
    """Raised when an upstream SSE stream aborts or ends before [DONE] / finish_reason."""

    def __init__(self, message: str, *, emitted: bool = False):
        super().__init__(message)
        self.emitted = emitted


_STOP_REASON_MAP = {
    'stop': 'end_turn',
    'length': 'max_tokens',
    'tool_calls': 'tool_use',
    'function_call': 'tool_use',
    'content_filter': 'end_turn',
}


def _flatten_system(system):
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts = []
        for item in system:
            if isinstance(item, dict) and item.get('type') == 'text':
                parts.append(str(item.get('text') or ''))
            elif isinstance(item, str):
                parts.append(item)
        return '\n'.join(p for p in parts if p)
    return ''


def _convert_content_blocks(role, content):
    """Convert Anthropic message content (str or blocks) into OpenAI message(s)."""
    if isinstance(content, str):
        return [{'role': role, 'content': content}]
    if not isinstance(content, list):
        return [{'role': role, 'content': str(content or '')}]

    if role == 'assistant':
        text_parts = []
        tool_calls = []
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get('type')
            if btype == 'text':
                text_parts.append(str(block.get('text') or ''))
            elif btype == 'tool_use':
                args = block.get('input')
                args_str = json.dumps(args if args is not None else {}, ensure_ascii=False)
                tool_calls.append({
                    'id': str(block.get('id') or f'call_{secrets.token_hex(6)}'),
                    'type': 'function',
                    'function': {'name': str(block.get('name') or ''), 'arguments': args_str},
                })
        msg = {'role': 'assistant', 'content': ''.join(text_parts) if text_parts else None}
        if tool_calls:
            msg['tool_calls'] = tool_calls
        elif msg['content'] is None:
            msg['content'] = ''
        return [msg]

    # user role: two-phase conversion — emit ALL tool_result blocks first as role="tool"
    # (preserving OpenAI/Jinja adjacency after assistant tool_calls), then aggregate any remaining
    # text/image blocks (including images extracted from tool_result) into a single user message.
    tool_msgs = []
    user_parts = []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get('type')
        if btype == 'tool_result':
            raw_res = block.get('content')
            tool_images = []
            if isinstance(raw_res, list):
                text_items = []
                for item in raw_res:
                    if not isinstance(item, dict):
                        continue
                    itype = item.get('type')
                    if itype == 'text':
                        text_items.append(str(item.get('text') or ''))
                    elif itype == 'image':
                        src = item.get('source') or {}
                        if src.get('type') == 'base64' and src.get('data'):
                            media_type = str(src.get('media_type') or 'image/png')
                            tool_images.append({
                                'type': 'image_url',
                                'image_url': {'url': f'data:{media_type};base64,{src["data"]}'},
                            })
                        elif src.get('type') == 'url' and src.get('url'):
                            tool_images.append({'type': 'image_url', 'image_url': {'url': str(src['url'])}})
                user_parts.extend(tool_images)
                res_text = '\n'.join(text_items) or ('[image attached]' if tool_images else '')
            elif raw_res is None:
                res_text = ''
            else:
                res_text = str(raw_res)
            if bool(block.get('is_error')):
                if res_text:
                    if not res_text.startswith('[TOOL_ERROR]'):
                        res_text = f'[TOOL_ERROR] {res_text}'
                else:
                    res_text = '[TOOL_ERROR]'
            tool_msgs.append({
                'role': 'tool',
                'tool_call_id': str(block.get('tool_use_id') or ''),
                'content': res_text,
            })
        elif btype == 'text':
            user_parts.append({'type': 'text', 'text': str(block.get('text') or '')})
        elif btype == 'image':
            source = block.get('source') or {}
            if source.get('type') == 'base64' and source.get('data'):
                media_type = str(source.get('media_type') or 'image/png')
                user_parts.append({
                    'type': 'image_url',
                    'image_url': {'url': f'data:{media_type};base64,{source["data"]}'},
                })
            elif source.get('type') == 'url' and source.get('url'):
                user_parts.append({'type': 'image_url', 'image_url': {'url': str(source['url'])}})

    out = list(tool_msgs)
    if user_parts:
        out.append({
            'role': 'user',
            'content': user_parts if any(p['type'] != 'text' for p in user_parts) else ''.join(p['text'] for p in user_parts),
        })
    return out or [{'role': role, 'content': ''}]


def anthropic_to_openai_request(payload: dict, upstream_model: str) -> dict:
    messages = []
    sys_text = _flatten_system(payload.get('system'))
    if sys_text:
        messages.append({'role': 'system', 'content': sys_text})
    for msg in payload.get('messages') or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get('role')
        if role not in {'user', 'assistant'}:
            continue
        messages.extend(_convert_content_blocks(role, msg.get('content')))

    stream = bool(payload.get('stream', False))
    req = {
        'model': upstream_model,
        'messages': messages,
        'stream': stream,
    }
    if stream:
        req['stream_options'] = {'include_usage': True}
    if payload.get('max_tokens') is not None:
        req['max_tokens'] = int(payload['max_tokens'])
    if payload.get('temperature') is not None:
        req['temperature'] = float(payload['temperature'])
    if payload.get('top_p') is not None:
        req['top_p'] = float(payload['top_p'])
    if isinstance(payload.get('stop_sequences'), list) and payload['stop_sequences']:
        req['stop'] = [str(s) for s in payload['stop_sequences']]

    thinking = payload.get('thinking')
    if isinstance(thinking, dict):
        import model_capabilities
        cap = model_capabilities.resolve_capabilities(name_hint=upstream_model)
        if thinking.get('type') == 'disabled':
            model_capabilities.apply_thinking(req, cap, enable=False)
        elif thinking.get('type') in {'enabled', 'adaptive'}:
            model_capabilities.apply_thinking(req, cap, enable=True)

    tools = payload.get('tools')
    if isinstance(tools, list) and tools:
        oai_tools = []
        for t in tools:
            if not isinstance(t, dict) or not t.get('name'):
                continue
            oai_tools.append({
                'type': 'function',
                'function': {
                    'name': str(t['name']),
                    'description': str(t.get('description') or ''),
                    'parameters': t.get('input_schema') or {'type': 'object', 'properties': {}},
                },
            })
        if oai_tools:
            req['tools'] = oai_tools

    tool_choice = payload.get('tool_choice')
    if isinstance(tool_choice, dict):
        tc_type = tool_choice.get('type')
        if tc_type == 'auto':
            req['tool_choice'] = 'auto'
        elif tc_type == 'none':
            req['tool_choice'] = 'none'
        elif tc_type == 'any':
            req['tool_choice'] = 'required'
        elif tc_type == 'tool' and tool_choice.get('name'):
            req['tool_choice'] = {'type': 'function', 'function': {'name': str(tool_choice['name'])}}

    return req


def openai_to_anthropic_response(data: dict, requested_model: str) -> dict:
    choices = data.get('choices') or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice.get('message') or {}
    content_blocks = []

    reasoning = msg.get('reasoning_content') or msg.get('reasoning')
    if isinstance(reasoning, str) and reasoning:
        content_blocks.append({'type': 'thinking', 'thinking': reasoning})

    text = msg.get('content')
    if isinstance(text, str) and text:
        content_blocks.append({'type': 'text', 'text': text})

    for tc in msg.get('tool_calls') or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get('function') or {}
        raw_args = fn.get('arguments') or '{}'
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except ValueError:
            parsed_args = {'raw': str(raw_args)}
        content_blocks.append({
            'type': 'tool_use',
            'id': str(tc.get('id') or f'toolu_{secrets.token_hex(6)}'),
            'name': str(fn.get('name') or ''),
            'input': parsed_args if isinstance(parsed_args, dict) else {'value': parsed_args},
        })

    if not content_blocks:
        content_blocks.append({'type': 'text', 'text': ''})

    usage = data.get('usage') or {}
    finish_reason = choice.get('finish_reason') or 'stop'
    stop_reason = _STOP_REASON_MAP.get(finish_reason, 'end_turn')
    if any(b.get('type') == 'tool_use' for b in content_blocks) and stop_reason == 'end_turn':
        stop_reason = 'tool_use'
    return {
        'id': str(data.get('id') or f'msg_{secrets.token_hex(10)}'),
        'type': 'message',
        'role': 'assistant',
        'model': requested_model,
        'content': content_blocks,
        'stop_reason': stop_reason,
        'stop_sequence': None,
        'usage': {
            'input_tokens': int(usage.get('prompt_tokens') or 0),
            'output_tokens': int(usage.get('completion_tokens') or 0),
        },
    }


async def _write_sse(response, event: str, data: dict):
    payload = f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'.encode('utf8')
    await response.write(payload)


async def stream_openai_to_anthropic(
    upstream,
    response,
    requested_model: str,
    started: float,
    *,
    est_input_tokens: int = 0,
    loop_guard_enabled: bool = True,
):
    """Stream OpenAI SSE chunks as Anthropic Messages SSE events. Returns (ttft_ms, tps)."""
    msg_id = f'msg_{secrets.token_hex(10)}'
    input_tokens = int(est_input_tokens or 0)
    await _write_sse(
        response,
        'message_start',
        {
            'type': 'message_start',
            'message': {
                'id': msg_id,
                'type': 'message',
                'role': 'assistant',
                'model': requested_model,
                'content': [],
                'stop_reason': None,
                'stop_sequence': None,
                'usage': {'input_tokens': input_tokens, 'output_tokens': 0},
            },
        },
    )

    block_index = -1
    active_kind = None  # 'thinking' | 'text' | 'tool_use'
    active_tool_slot = None
    tool_slots: dict[int, dict] = {}
    has_tool_use = False
    stop_reason = 'end_turn'
    output_tokens = 0
    first_token = None
    chunks = 0
    saw_done = False
    saw_finish_reason = False
    loop_tripped = False
    upstream_error_msg = ''
    guard = StreamLoopGuard(enabled=loop_guard_enabled)

    async def close_block():
        nonlocal active_kind, active_tool_slot
        if active_kind is not None:
            await _write_sse(response, 'content_block_stop', {'type': 'content_block_stop', 'index': block_index})
            if active_kind == 'tool_use' and active_tool_slot in tool_slots:
                tool_slots[active_tool_slot]['closed'] = True
            active_kind = None
            active_tool_slot = None

    async def open_tool_slot(tc_slot: int):
        nonlocal block_index, active_kind, active_tool_slot, has_tool_use
        slot = tool_slots[tc_slot]
        await close_block()
        block_index += 1
        slot['block_index'] = block_index
        slot['started'] = True
        has_tool_use = True
        active_kind = 'tool_use'
        active_tool_slot = tc_slot
        call_id = slot['id'] or f'toolu_{secrets.token_hex(6)}'
        slot['id'] = call_id
        await _write_sse(
            response,
            'content_block_start',
            {
                'type': 'content_block_start',
                'index': block_index,
                'content_block': {
                    'type': 'tool_use',
                    'id': call_id,
                    'name': slot['name'],
                    'input': {},
                },
            },
        )
        if slot['pending_args']:
            for partial in slot['pending_args']:
                await _write_sse(
                    response,
                    'content_block_delta',
                    {
                        'type': 'content_block_delta',
                        'index': block_index,
                        'delta': {'type': 'input_json_delta', 'partial_json': partial},
                    },
                )
            slot['pending_args'].clear()

    async def emit_error_event(message: str):
        try:
            await _write_sse(
                response,
                'error',
                {
                    'type': 'error',
                    'error': {
                        'type': 'api_error',
                        'message': message,
                    },
                },
            )
        except Exception:
            pass

    async def _iter_lines(stream, max_line_bytes=8 * 1024 * 1024):
        try:
            buf = bytearray()
            async for chunk in stream.iter_any():
                if not chunk:
                    continue
                buf.extend(chunk)
                if len(buf) > max_line_bytes:
                    raise ValueError('SSE line exceeded maximum buffer size')
                while True:
                    idx = buf.find(b'\n')
                    if idx == -1:
                        break
                    line = bytes(buf[:idx + 1])
                    del buf[:idx + 1]
                    yield line
            if buf:
                yield bytes(buf)
        except (ClientError, TimeoutError, ValueError, OSError) as exc:
            raise UpstreamStreamError(f'Upstream stream interrupted ({type(exc).__name__})', emitted=False) from exc

    try:
        async for raw_line in _iter_lines(upstream.content):
            if not raw_line.startswith(b'data:'):
                continue
            data_str = raw_line[5:].strip()
            if not data_str:
                continue
            if data_str == b'[DONE]':
                saw_done = True
                break
            try:
                part = json.loads(data_str)
            except ValueError:
                continue
            if isinstance(part, dict) and part.get('error') and not part.get('choices'):
                err_val = part.get('error')
                if isinstance(err_val, dict):
                    upstream_error_msg = str(err_val.get('message') or err_val.get('type') or 'Upstream error')[:240]
                else:
                    upstream_error_msg = str(err_val)[:240]
                continue
            usage = part.get('usage')
            if isinstance(usage, dict):
                if usage.get('prompt_tokens'):
                    input_tokens = int(usage['prompt_tokens'])
                if usage.get('completion_tokens'):
                    output_tokens = int(usage['completion_tokens'])

            choices = part.get('choices') or []
            if not choices or not isinstance(choices[0], dict):
                continue
            choice = choices[0]
            if choice.get('finish_reason'):
                saw_finish_reason = True
                stop_reason = _STOP_REASON_MAP.get(choice['finish_reason'], 'end_turn')
            delta = choice.get('delta') or {}

            reasoning_delta = delta.get('reasoning_content') or delta.get('reasoning')
            if isinstance(reasoning_delta, str) and reasoning_delta:
                if first_token is None:
                    first_token = time.perf_counter()
                chunks += 1
                if active_kind != 'thinking':
                    await close_block()
                    block_index += 1
                    active_kind = 'thinking'
                    await _write_sse(
                        response,
                        'content_block_start',
                        {'type': 'content_block_start', 'index': block_index, 'content_block': {'type': 'thinking', 'thinking': ''}},
                    )
                await _write_sse(
                    response,
                    'content_block_delta',
                    {'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'thinking_delta', 'thinking': reasoning_delta}},
                )
                if guard.feed(reasoning_delta):
                    stop_reason = 'max_tokens'
                    loop_tripped = True
                    break

            text_delta = delta.get('content')
            if isinstance(text_delta, str) and text_delta:
                if first_token is None:
                    first_token = time.perf_counter()
                chunks += 1
                if active_kind != 'text':
                    await close_block()
                    block_index += 1
                    active_kind = 'text'
                    await _write_sse(
                        response,
                        'content_block_start',
                        {'type': 'content_block_start', 'index': block_index, 'content_block': {'type': 'text', 'text': ''}},
                    )
                await _write_sse(
                    response,
                    'content_block_delta',
                    {'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'text_delta', 'text': text_delta}},
                )
                if guard.feed(text_delta):
                    stop_reason = 'max_tokens'
                    loop_tripped = True
                    break

            for tc in delta.get('tool_calls') or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get('function') or {}
                raw_idx = tc.get('index')
                if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                    tc_slot = raw_idx
                else:
                    tc_id = str(tc.get('id') or '')
                    if tc_id and tool_slots and all(s.get('id') != tc_id for s in tool_slots.values()):
                        tc_slot = max(tool_slots.keys()) + 1
                    elif active_tool_slot is not None:
                        tc_slot = active_tool_slot
                    elif tool_slots:
                        tc_slot = max(tool_slots.keys())
                    else:
                        tc_slot = 0

                slot = tool_slots.get(tc_slot)
                if slot is None:
                    slot = {
                        'id': '',
                        'name': '',
                        'pending_args': [],
                        'started': False,
                        'closed': False,
                        'block_index': None,
                    }
                    tool_slots[tc_slot] = slot

                if tc.get('id') and not slot['id']:
                    slot['id'] = str(tc['id'])
                raw_name = fn.get('name')
                if isinstance(raw_name, str) and raw_name.strip() and not slot['name']:
                    slot['name'] = raw_name

                arg_delta = fn.get('arguments')
                has_arg = isinstance(arg_delta, str) and bool(arg_delta)
                if has_arg:
                    if first_token is None:
                        first_token = time.perf_counter()
                    chunks += 1

                if slot['closed']:
                    # Never emit content_block_delta to an already-closed block index.
                    continue

                if slot['started']:
                    if active_kind == 'tool_use' and active_tool_slot == tc_slot and has_arg:
                        await _write_sse(
                            response,
                            'content_block_delta',
                            {
                                'type': 'content_block_delta',
                                'index': slot['block_index'],
                                'delta': {'type': 'input_json_delta', 'partial_json': arg_delta},
                            },
                        )
                    continue

                if has_arg:
                    slot['pending_args'].append(arg_delta)

                if slot['name'] and active_kind != 'tool_use':
                    await open_tool_slot(tc_slot)
    except UpstreamStreamError as exc:
        await emit_error_event(str(exc))
        raise UpstreamStreamError(str(exc), emitted=True) from exc

    if not (saw_done or saw_finish_reason or loop_tripped):
        err_msg = upstream_error_msg or 'Upstream stream ended prematurely before completion'
        await emit_error_event(err_msg)
        raise UpstreamStreamError(err_msg, emitted=True)

    await close_block()

    # Sequentially open, flush, and close any buffered parallel tool_use slots in slot-index order.
    for tc_slot in sorted(tool_slots.keys()):
        slot = tool_slots[tc_slot]
        if slot['started'] or slot['closed'] or not slot['name']:
            continue
        await open_tool_slot(tc_slot)
        await close_block()

    if has_tool_use and stop_reason == 'end_turn':
        stop_reason = 'tool_use'

    await _write_sse(
        response,
        'message_delta',
        {
            'type': 'message_delta',
            'delta': {'stop_reason': stop_reason, 'stop_sequence': None},
            'usage': {'input_tokens': input_tokens, 'output_tokens': output_tokens or chunks},
        },
    )
    await _write_sse(response, 'message_stop', {'type': 'message_stop'})

    elapsed = max(time.perf_counter() - started, 0.001)
    ttft_ms = round((first_token - started) * 1000) if first_token else round(elapsed * 1000)
    tps = round(chunks / max(elapsed - ((first_token - started) if first_token else 0), 0.05), 1) if chunks else None
    return ttft_ms, tps
