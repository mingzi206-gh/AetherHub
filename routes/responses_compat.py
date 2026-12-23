"""OpenAI Responses API (/v1/responses) compatibility layer over OpenAI /chat/completions.

Enables OpenAI Codex CLI and OpenAI Agents SDK to connect directly to AetherHub without
legacy wire_api downgrades.
"""
from __future__ import annotations

import json
import secrets
import time

from routes.context_guard import StreamLoopGuard


def _content_parts_to_oai(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or '')
    parts = []
    for item in content:
        if isinstance(item, str):
            parts.append({'type': 'text', 'text': item})
            continue
        if not isinstance(item, dict):
            continue
        ptype = item.get('type')
        if ptype in {'input_text', 'output_text', 'text'}:
            parts.append({'type': 'text', 'text': str(item.get('text') or '')})
        elif ptype == 'input_image':
            img_url = item.get('image_url')
            if isinstance(img_url, dict):
                img_url = img_url.get('url')
            if isinstance(img_url, str) and img_url:
                parts.append({'type': 'image_url', 'image_url': {'url': img_url}})
        elif ptype == 'image_url':
            img = item.get('image_url')
            if isinstance(img, dict) and img.get('url'):
                parts.append({'type': 'image_url', 'image_url': {'url': str(img['url'])}})
            elif isinstance(img, str) and img:
                parts.append({'type': 'image_url', 'image_url': {'url': img}})
    if not parts:
        return ''
    if all(p.get('type') == 'text' for p in parts):
        return ''.join(p['text'] for p in parts)
    return parts


def inspect_responses_requirements(payload: dict) -> tuple[int, bool]:
    """Estimate (min_context_tokens, require_vision) from a /v1/responses payload."""
    if not isinstance(payload, dict):
        return 0, False
    req = responses_to_openai_request(payload, str(payload.get('model') or 'model'))
    from routes import images_compat
    return images_compat.inspect_chat_requirements(req, anthropic=False)


def responses_to_openai_request(payload: dict, upstream_model: str) -> dict:
    """Translate an OpenAI /v1/responses payload into /v1/chat/completions format."""
    messages: list[dict] = []
    instructions = payload.get('instructions')
    if isinstance(instructions, str) and instructions.strip():
        messages.append({'role': 'system', 'content': instructions})

    raw_input = payload.get('input')
    if isinstance(raw_input, str):
        messages.append({'role': 'user', 'content': raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                messages.append({'role': 'user', 'content': item})
                continue
            if not isinstance(item, dict):
                continue
            itype = item.get('type')
            if itype == 'function_call':
                call_id = str(item.get('call_id') or item.get('id') or f'call_{secrets.token_hex(6)}')
                name = str(item.get('name') or '')
                args = item.get('arguments')
                args_str = args if isinstance(args, str) else json.dumps(args if args is not None else {}, ensure_ascii=False)
                tc_obj = {
                    'id': call_id,
                    'type': 'function',
                    'function': {'name': name, 'arguments': args_str},
                }
                if messages and messages[-1].get('role') == 'assistant' and messages[-1].get('tool_calls') is not None:
                    messages[-1]['tool_calls'].append(tc_obj)
                else:
                    messages.append({'role': 'assistant', 'content': None, 'tool_calls': [tc_obj]})
            elif itype == 'function_call_output':
                call_id = str(item.get('call_id') or '')
                output = item.get('output')
                out_str = output if isinstance(output, str) else json.dumps(output if output is not None else '', ensure_ascii=False)
                messages.append({'role': 'tool', 'tool_call_id': call_id, 'content': out_str})
            elif itype == 'reasoning':
                continue
            else:
                role = str(item.get('role') or 'user').lower()
                if role == 'developer':
                    role = 'system'
                if role not in {'system', 'user', 'assistant'}:
                    continue
                content = _content_parts_to_oai(item.get('content'))
                messages.append({'role': role, 'content': content})

    if not messages:
        messages.append({'role': 'user', 'content': ''})

    stream = bool(payload.get('stream', False))
    req: dict = {
        'model': upstream_model,
        'messages': messages,
        'stream': stream,
    }
    if stream:
        req['stream_options'] = {'include_usage': True}
    if payload.get('max_output_tokens') is not None:
        req['max_tokens'] = int(payload['max_output_tokens'])
    elif payload.get('max_tokens') is not None:
        req['max_tokens'] = int(payload['max_tokens'])
    if payload.get('temperature') is not None:
        req['temperature'] = float(payload['temperature'])
    if payload.get('top_p') is not None:
        req['top_p'] = float(payload['top_p'])

    reasoning = payload.get('reasoning')
    if isinstance(reasoning, dict):
        import model_capabilities
        cap = model_capabilities.resolve_capabilities(name_hint=upstream_model)
        effort = str(reasoning.get('effort') or '').lower()
        if effort == 'none':
            model_capabilities.apply_thinking(req, cap, enable=False)
        elif effort in {'low', 'medium', 'high'}:
            model_capabilities.apply_thinking(req, cap, enable=True)

    tools = payload.get('tools')
    if isinstance(tools, list) and tools:
        oai_tools = []
        for t in tools:
            if not isinstance(t, dict):
                continue
            if t.get('type') != 'function':
                continue
            if isinstance(t.get('function'), dict) and t['function'].get('name'):
                oai_tools.append({'type': 'function', 'function': t['function']})
            elif t.get('name'):
                oai_tools.append({
                    'type': 'function',
                    'function': {
                        'name': str(t['name']),
                        'description': str(t.get('description') or ''),
                        'parameters': t.get('parameters') or {'type': 'object', 'properties': {}},
                    },
                })
        if oai_tools:
            req['tools'] = oai_tools

    tool_choice = payload.get('tool_choice')
    if isinstance(tool_choice, str) and tool_choice in {'auto', 'none', 'required'}:
        req['tool_choice'] = tool_choice
    elif isinstance(tool_choice, dict) and tool_choice.get('type') == 'function' and tool_choice.get('name'):
        req['tool_choice'] = {'type': 'function', 'function': {'name': str(tool_choice['name'])}}

    return req


def openai_to_responses_response(data: dict, requested_model: str, *, est_input_tokens: int = 0) -> dict:
    """Convert a non-streaming /chat/completions JSON body into a /v1/responses object."""
    choices = data.get('choices') or []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = choice.get('message') or {}
    finish_reason = choice.get('finish_reason') or 'stop'

    output = []
    reasoning = msg.get('reasoning_content') or msg.get('reasoning')
    if isinstance(reasoning, str) and reasoning:
        output.append({
            'id': f'rs_{secrets.token_hex(8)}',
            'type': 'reasoning',
            'status': 'completed',
            'summary': [{'type': 'summary_text', 'text': reasoning}],
        })

    text = msg.get('content')
    output_text = text if isinstance(text, str) else ''
    if output_text or not msg.get('tool_calls'):
        output.append({
            'id': f'msg_{secrets.token_hex(8)}',
            'type': 'message',
            'status': 'completed',
            'role': 'assistant',
            'content': [{'type': 'output_text', 'text': output_text, 'annotations': []}],
        })

    for tc in msg.get('tool_calls') or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get('function') or {}
        call_id = str(tc.get('id') or f'call_{secrets.token_hex(6)}')
        raw_args = fn.get('arguments')
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args if raw_args is not None else {}, ensure_ascii=False)
        output.append({
            'id': f'fc_{secrets.token_hex(8)}',
            'type': 'function_call',
            'status': 'completed',
            'call_id': call_id,
            'name': str(fn.get('name') or ''),
            'arguments': args_str,
        })

    usage = data.get('usage') or {}
    in_tok = int(usage.get('prompt_tokens') or est_input_tokens or 0)
    out_tok = int(usage.get('completion_tokens') or 0)
    status = 'incomplete' if finish_reason == 'length' else 'completed'
    resp_obj = {
        'id': f'resp_{secrets.token_hex(10)}',
        'object': 'response',
        'created_at': int(time.time()),
        'status': status,
        'model': requested_model,
        'output': output,
        'output_text': output_text,
        'usage': {
            'input_tokens': in_tok,
            'output_tokens': out_tok,
            'total_tokens': in_tok + out_tok,
        },
    }
    if status == 'incomplete':
        resp_obj['incomplete_details'] = {'reason': 'max_output_tokens'}
    return resp_obj


async def _write_sse(response, event: str, data: dict):
    payload = f'event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'.encode('utf8')
    await response.write(payload)


async def stream_openai_to_responses(
    upstream,
    response,
    requested_model: str,
    started: float,
    *,
    est_input_tokens: int = 0,
    loop_guard_enabled: bool = True,
):
    """Stream OpenAI /chat/completions SSE chunks as OpenAI Responses API SSE events."""
    resp_id = f'resp_{secrets.token_hex(10)}'
    created_at = int(time.time())
    seq = 0

    async def emit(event: str, payload: dict):
        nonlocal seq
        body = dict(payload, type=event, sequence_number=seq)
        seq += 1
        await _write_sse(response, event, body)

    base_resp = {
        'id': resp_id,
        'object': 'response',
        'created_at': created_at,
        'status': 'in_progress',
        'model': requested_model,
        'output': [],
    }
    await emit('response.created', {'response': dict(base_resp)})
    await emit('response.in_progress', {'response': dict(base_resp)})

    output_items: list[dict] = []
    reasoning_idx: int | None = None
    reasoning_id = ''
    reasoning_buf = ''
    msg_idx: int | None = None
    msg_id = ''
    msg_buf = ''
    tool_state: dict[int, dict] = {}

    input_tokens = int(est_input_tokens or 0)
    output_tokens = 0
    finish_reason = 'stop'
    first_token = None
    chunks = 0
    guard = StreamLoopGuard(enabled=loop_guard_enabled)

    async def _iter_lines(stream, max_line_bytes=8 * 1024 * 1024):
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

    async for raw_line in _iter_lines(upstream.content):
        if not raw_line.startswith(b'data:'):
            continue
        data_str = raw_line[5:].strip()
        if not data_str:
            continue
        if data_str == b'[DONE]':
            break
        try:
            part = json.loads(data_str)
        except ValueError:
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
            finish_reason = str(choice['finish_reason'])
        delta = choice.get('delta') or {}

        r_delta = delta.get('reasoning_content') or delta.get('reasoning')
        if isinstance(r_delta, str) and r_delta:
            if first_token is None:
                first_token = time.perf_counter()
            chunks += 1
            if reasoning_idx is None:
                reasoning_idx = len(output_items)
                reasoning_id = f'rs_{secrets.token_hex(8)}'
                item = {'id': reasoning_id, 'type': 'reasoning', 'status': 'in_progress', 'summary': []}
                output_items.append(item)
                await emit('response.output_item.added', {'output_index': reasoning_idx, 'item': dict(item)})
            reasoning_buf += r_delta
            await emit(
                'response.reasoning_summary_text.delta',
                {'item_id': reasoning_id, 'output_index': reasoning_idx, 'summary_index': 0, 'delta': r_delta},
            )
            if guard.feed(r_delta):
                finish_reason = 'length'
                break

        t_delta = delta.get('content')
        if isinstance(t_delta, str) and t_delta:
            if first_token is None:
                first_token = time.perf_counter()
            chunks += 1
            if msg_idx is None:
                msg_idx = len(output_items)
                msg_id = f'msg_{secrets.token_hex(8)}'
                item = {'id': msg_id, 'type': 'message', 'status': 'in_progress', 'role': 'assistant', 'content': []}
                output_items.append(item)
                await emit('response.output_item.added', {'output_index': msg_idx, 'item': dict(item)})
                await emit(
                    'response.content_part.added',
                    {
                        'item_id': msg_id,
                        'output_index': msg_idx,
                        'content_index': 0,
                        'part': {'type': 'output_text', 'text': '', 'annotations': []},
                    },
                )
            msg_buf += t_delta
            await emit(
                'response.output_text.delta',
                {'item_id': msg_id, 'output_index': msg_idx, 'content_index': 0, 'delta': t_delta},
            )
            if guard.feed(t_delta):
                finish_reason = 'length'
                break

        for tc in delta.get('tool_calls') or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get('function') or {}
            tc_slot = int(tc.get('index', 0)) if isinstance(tc.get('index'), int) else 0
            if tc_slot not in tool_state:
                out_idx = len(output_items)
                fc_id = f'fc_{secrets.token_hex(8)}'
                call_id = str(tc.get('id') or f'call_{secrets.token_hex(6)}')
                name = str(fn.get('name') or 'tool')
                item = {
                    'id': fc_id,
                    'type': 'function_call',
                    'status': 'in_progress',
                    'call_id': call_id,
                    'name': name,
                    'arguments': '',
                }
                output_items.append(item)
                tool_state[tc_slot] = {'out_idx': out_idx, 'item': item, 'args': ''}
                await emit('response.output_item.added', {'output_index': out_idx, 'item': dict(item)})
            elif fn.get('name') and not tool_state[tc_slot]['item'].get('name'):
                tool_state[tc_slot]['item']['name'] = str(fn['name'])

            arg_delta = fn.get('arguments')
            if isinstance(arg_delta, str) and arg_delta:
                if first_token is None:
                    first_token = time.perf_counter()
                chunks += 1
                st = tool_state[tc_slot]
                st['args'] += arg_delta
                await emit(
                    'response.function_call_arguments.delta',
                    {'item_id': st['item']['id'], 'output_index': st['out_idx'], 'delta': arg_delta},
                )

    # Finalize open items in order.
    if reasoning_idx is not None:
        done_item = {
            'id': reasoning_id,
            'type': 'reasoning',
            'status': 'completed',
            'summary': [{'type': 'summary_text', 'text': reasoning_buf}],
        }
        output_items[reasoning_idx] = done_item
        await emit(
            'response.reasoning_summary_text.done',
            {'item_id': reasoning_id, 'output_index': reasoning_idx, 'summary_index': 0, 'text': reasoning_buf},
        )
        await emit('response.output_item.done', {'output_index': reasoning_idx, 'item': done_item})

    if msg_idx is not None:
        part_done = {'type': 'output_text', 'text': msg_buf, 'annotations': []}
        done_item = {
            'id': msg_id,
            'type': 'message',
            'status': 'completed',
            'role': 'assistant',
            'content': [part_done],
        }
        output_items[msg_idx] = done_item
        await emit(
            'response.output_text.done',
            {'item_id': msg_id, 'output_index': msg_idx, 'content_index': 0, 'text': msg_buf},
        )
        await emit(
            'response.content_part.done',
            {'item_id': msg_id, 'output_index': msg_idx, 'content_index': 0, 'part': part_done},
        )
        await emit('response.output_item.done', {'output_index': msg_idx, 'item': done_item})

    for st in tool_state.values():
        done_item = dict(st['item'], status='completed', arguments=st['args'])
        output_items[st['out_idx']] = done_item
        await emit(
            'response.function_call_arguments.done',
            {'item_id': done_item['id'], 'output_index': st['out_idx'], 'arguments': st['args']},
        )
        await emit('response.output_item.done', {'output_index': st['out_idx'], 'item': done_item})

    out_tok = output_tokens or chunks
    status = 'incomplete' if finish_reason == 'length' else 'completed'
    final_resp = {
        'id': resp_id,
        'object': 'response',
        'created_at': created_at,
        'status': status,
        'model': requested_model,
        'output': output_items,
        'output_text': msg_buf,
        'usage': {
            'input_tokens': input_tokens,
            'output_tokens': out_tok,
            'total_tokens': input_tokens + out_tok,
        },
    }
    if status == 'incomplete':
        final_resp['incomplete_details'] = {'reason': 'max_output_tokens'}
    await emit('response.incomplete' if status == 'incomplete' else 'response.completed', {'response': final_resp})

    elapsed = max(time.perf_counter() - started, 0.001)
    ttft_ms = round((first_token - started) * 1000) if first_token else round(elapsed * 1000)
    tps = round(chunks / max(elapsed - ((first_token - started) if first_token else 0), 0.05), 1) if chunks else None
    return ttft_ms, tps
