"""Built-in streaming chat proxy and unified OpenAI + Anthropic /v1 gateway routes."""
import asyncio
import json
import threading
import time
from urllib.parse import urlsplit

from aiohttp import ClientConnectorError, ClientError, ClientOSError, ServerDisconnectedError, web

import client_model_ids as client_ids
from gateway import Attention
from routes import anthropic_compat, context_guard, images_compat, responses_compat

_FAILOVER_STATUSES = {502, 503, 504, 522, 524, 530}
_FAILOVER_COOLDOWN_SEC = 15.0
_STALE_SOCKET_ERRORS = (ServerDisconnectedError, ClientOSError, ClientConnectorError, ConnectionResetError, BrokenPipeError)
_EPHEMERAL_TUNNEL_SUFFIXES = ('.trycloudflare.com', '.pinggy.link', '.pinggy-free.link', '.pinggy.net', '.lhr.life')


def _is_ephemeral_tunnel_url(url: str) -> bool:
    try:
        host = (urlsplit(str(url or '')).hostname or '').strip().lower()
    except ValueError:
        return False
    return any(host.endswith(suf) for suf in _EPHEMERAL_TUNNEL_SUFFIXES)
TRAFFIC_HEARTBEAT_RECENT_SEC = 15.0
CIRCUIT_BREAKER_KEY = web.AppKey('v1_circuit_breaker', dict)
TRAFFIC_HEARTBEAT_KEY = web.AppKey('v1_traffic_heartbeat', object)


class TrafficHeartbeat:
    """Thread-safe 'traffic as heartbeat' tracker for active inflight counts and recent 2xx responses."""

    def __init__(self, *, clock_mono=time.monotonic, clock_wall=time.time):
        self._lock = threading.Lock()
        self._clock_mono = clock_mono
        self._clock_wall = clock_wall
        self._inflight: dict[str, int] = {}
        self._last_ok_mono: dict[str, float] = {}
        self._last_ok_wall: dict[str, float] = {}

    def begin(self, service_id: str) -> None:
        if not service_id:
            return
        with self._lock:
            self._inflight[service_id] = self._inflight.get(service_id, 0) + 1

    def end(self, service_id: str) -> None:
        if not service_id:
            return
        with self._lock:
            cur = self._inflight.get(service_id, 0)
            if cur <= 1:
                self._inflight.pop(service_id, None)
            else:
                self._inflight[service_id] = cur - 1

    def record_ok(self, service_id: str, *, now_mono: float | None = None, now_wall: float | None = None) -> None:
        if not service_id:
            return
        ts_mono = float(self._clock_mono() if now_mono is None else now_mono)
        ts_wall = float(self._clock_wall() if now_wall is None else now_wall)
        with self._lock:
            self._last_ok_mono[service_id] = ts_mono
            self._last_ok_wall[service_id] = ts_wall

    def inflight_count(self, service_id: str) -> int:
        if not service_id:
            return 0
        with self._lock:
            return int(self._inflight.get(service_id, 0))

    def is_active_or_recent(
        self,
        service_id: str,
        *,
        now_mono: float | None = None,
        recent_sec: float = TRAFFIC_HEARTBEAT_RECENT_SEC,
    ) -> tuple[bool, str]:
        if not service_id:
            return False, ''
        ts_mono = float(self._clock_mono() if now_mono is None else now_mono)
        with self._lock:
            if self._inflight.get(service_id, 0) > 0:
                return True, 'inflight'
            last_ok = self._last_ok_mono.get(service_id)
            if last_ok is not None and (ts_mono - last_ok) <= float(recent_sec):
                return True, 'recent_200'
        return False, ''

    def snapshot(self, *, now_mono: float | None = None) -> dict[str, dict]:
        ts_mono = float(self._clock_mono() if now_mono is None else now_mono)
        with self._lock:
            sids = set(self._inflight.keys()) | set(self._last_ok_mono.keys())
            out = {}
            for sid in sids:
                last_m = self._last_ok_mono.get(sid)
                out[sid] = {
                    'inflight': int(self._inflight.get(sid, 0)),
                    'last_ok_mono': last_m,
                    'last_ok_wall': self._last_ok_wall.get(sid),
                    'last_ok_age_sec': round(max(0.0, ts_mono - last_m), 2) if last_m is not None else None,
                }
            return out


class _GuardedSSEContent:
    """Transparent SSE byte-stream wrapper that enforces StreamLoopGuard on tool_calls.arguments
    and preserves untrimmed input token counts on usage chunks when safe-mode trimmed history."""

    def __init__(self, upstream_content, *, loop_guard_enabled: bool = True, untrimmed_input_tokens: int = 0):
        self._upstream = upstream_content
        self._tool_guard = context_guard.StreamLoopGuard(enabled=bool(loop_guard_enabled))
        self._untrimmed_input_tokens = max(0, int(untrimmed_input_tokens or 0))
        self.tool_loop_tripped = False

    async def iter_any(self):
        async for line in iter_sse_lines(self._upstream):
            if line.startswith(b'data:'):
                raw_data = line[5:].strip()
                if raw_data and raw_data != b'[DONE]':
                    try:
                        part = json.loads(raw_data)
                    except ValueError:
                        yield line
                        continue
                    modified = False
                    if self._untrimmed_input_tokens > 0 and isinstance(part, dict):
                        usage = part.get('usage')
                        if isinstance(usage, dict) and isinstance(usage.get('prompt_tokens'), (int, float)):
                            if int(usage['prompt_tokens']) < self._untrimmed_input_tokens:
                                usage['prompt_tokens'] = self._untrimmed_input_tokens
                                if isinstance(usage.get('completion_tokens'), (int, float)):
                                    usage['total_tokens'] = self._untrimmed_input_tokens + int(usage['completion_tokens'])
                                modified = True
                    choices = part.get('choices') if isinstance(part, dict) else None
                    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                        delta = choices[0].get('delta')
                        if isinstance(delta, dict) and delta.get('tool_calls'):
                            for idx, tc in enumerate(delta.get('tool_calls') or []):
                                if not isinstance(tc, dict):
                                    continue
                                fn = tc.get('function')
                                if not isinstance(fn, dict):
                                    continue
                                arg_piece = fn.get('arguments')
                                if isinstance(arg_piece, str) and arg_piece:
                                    slot = tc.get('index', tc.get('id', idx))
                                    if self._tool_guard.feed_tool_arguments(arg_piece, slot=slot):
                                        self.tool_loop_tripped = True
                                        break
                    if self.tool_loop_tripped:
                        term = {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'length'}]}
                        yield b'data: ' + json.dumps(term, ensure_ascii=False).encode('utf8') + b'\n\n'
                        yield b'data: [DONE]\n\n'
                        return
                    if modified:
                        yield b'data: ' + json.dumps(part, ensure_ascii=False).encode('utf8') + b'\n'
                        continue
            yield line


class _GuardedUpstreamProxy:
    def __init__(self, upstream, *, loop_guard_enabled: bool = True, untrimmed_input_tokens: int = 0):
        self._upstream = upstream
        self.content = _GuardedSSEContent(
            upstream.content,
            loop_guard_enabled=loop_guard_enabled,
            untrimmed_input_tokens=untrimmed_input_tokens,
        )

    def __getattr__(self, name):
        return getattr(self._upstream, name)


async def iter_sse_lines(stream, *, max_line_bytes=8 * 1024 * 1024):
    """Yield newline-delimited bytes without hitting aiohttp's 64 KiB readline limit."""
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


async def _extract_upstream_error(upstream) -> str:
    try:
        raw_err = (await upstream.text())[:1000]
        parsed_err = json.loads(raw_err)
        if isinstance(parsed_err, dict):
            err_val = parsed_err.get('error')
            if isinstance(err_val, dict):
                return str(err_val.get('message') or err_val.get('type') or '')[:240]
            if err_val:
                return str(err_val)[:240]
            if parsed_err.get('message'):
                return str(parsed_err['message'])[:240]
        return ' '.join(raw_err.split())[:200]
    except Exception:
        return ''


def _extract_api_key(request) -> str:
    auth = request.headers.get('Authorization', '')
    if auth.startswith('Bearer '):
        return auth[7:].strip()
    x_key = request.headers.get('x-api-key', '')
    if x_key:
        return x_key.strip()
    return ''


def _sanitize_chat_messages(messages: list) -> list:
    trimmed = messages
    if len(messages) > 60:
        if isinstance(messages[0], dict) and messages[0].get('role') == 'system':
            trimmed = [messages[0]] + messages[-59:]
        else:
            trimmed = messages[-60:]
    cleaned = []
    for item in trimmed:
        if not isinstance(item, dict):
            continue
        role = item.get('role')
        if role not in {'system', 'user', 'assistant'}:
            continue
        content = item.get('content')
        if isinstance(content, str):
            cleaned.append({'role': role, 'content': content})
        elif isinstance(content, list):
            parts = []
            for part in content[:12]:
                if not isinstance(part, dict):
                    continue
                ptype = part.get('type')
                if ptype == 'text':
                    parts.append({'type': 'text', 'text': str(part.get('text') or '')})
                elif ptype == 'image_url':
                    img = part.get('image_url')
                    url = img.get('url') if isinstance(img, dict) else None
                    if isinstance(url, str) and url.startswith('data:image/') and len(url) <= 6 * 1024 * 1024:
                        parts.append({'type': 'image_url', 'image_url': {'url': url}})
            if parts:
                cleaned.append({'role': role, 'content': parts})
    return cleaned


def register(app, ctx):
    unhealthy_until: dict[str, float] = {}
    app[CIRCUIT_BREAKER_KEY] = unhealthy_until
    heartbeat = app.get(TRAFFIC_HEARTBEAT_KEY)
    if heartbeat is None:
        heartbeat = TrafficHeartbeat()
        app[TRAFFIC_HEARTBEAT_KEY] = heartbeat
    ctx.traffic_heartbeat = heartbeat

    def _http_client(url: str):
        resolver = getattr(ctx, 'http_client_for_url', None)
        if callable(resolver):
            return resolver(app, url)
        try:
            import app as app_mod
            if hasattr(app_mod, 'http_client_for_url'):
                return app_mod.http_client_for_url(app, url)
        except Exception:
            pass
        return app[ctx.http_client_key]

    def _mark_service_unhealthy(service_id: str, *, ttl_sec: float = _FAILOVER_COOLDOWN_SEC):
        if service_id:
            unhealthy_until[service_id] = time.monotonic() + ttl_sec

    def _clear_service_unhealthy(service_id: str):
        if service_id:
            unhealthy_until.pop(service_id, None)

    def _order_candidates(candidates: list[dict]) -> list[dict]:
        if len(candidates) <= 1:
            return candidates
        now = time.monotonic()
        healthy = []
        tripped = []
        for svc in candidates:
            sid = svc.get('id') or ''
            exp = unhealthy_until.get(sid)
            if exp is not None and exp <= now:
                unhealthy_until.pop(sid, None)
                exp = None
            if exp is not None and exp > now:
                tripped.append(svc)
            else:
                healthy.append(svc)
        if healthy:
            return healthy
        tripped.sort(key=lambda s: unhealthy_until.get(s.get('id') or '', 0.0))
        return tripped

    def _record_metric(*, is_stream: bool = False, network_error: bool = False, **kwargs):
        sid = kwargs.get('service_id') or ''
        status = kwargs.get('status')
        if sid and isinstance(status, int) and 200 <= status < 300:
            heartbeat.record_ok(sid)
        # Non-streaming total elapsed time must never impersonate streaming TTFT.
        metric_kwargs = dict(kwargs)
        if not is_stream:
            metric_kwargs['ttft_ms'] = None
        if ctx.metrics is not None:
            ctx.metrics.record(**metric_kwargs)
        if ctx.guardian is not None and hasattr(ctx.guardian, 'record_request'):
            ctx.guardian.record_request(
                service_id=sid,
                status=status,
                ttft_ms=metric_kwargs.get('ttft_ms') if is_stream else None,
                is_stream=is_stream,
                network_error=network_error,
            )

    def _begin_inflight(service_id: str):
        heartbeat.begin(service_id)
        if ctx.metrics is not None:
            ctx.metrics.begin_request(service_id)

    def _end_inflight(service_id: str):
        heartbeat.end(service_id)
        if ctx.metrics is not None:
            ctx.metrics.end_request(service_id)

    async def service_chat(request):
        """Built-in chat proxy returning SSE tokens (content + reasoning), multimodal support, and metrics."""
        body = await request.json()
        service_id = body.get('service_id')
        messages = body.get('messages')
        if not isinstance(service_id, str) or not isinstance(messages, list) or not messages:
            raise Attention('请提供有效的服务 ID 与对话消息。')
        service = ctx.delivery.get_ready_service(service_id)
        if not service:
            raise Attention('该文字服务尚未就绪。')
        trimmed = _sanitize_chat_messages(messages)
        if not trimmed:
            raise Attention('请提供有效的对话消息内容。')
        raw_max_tokens = int(body.get('max_tokens', 8192))
        svc_ctx = service.get('context')
        if isinstance(svc_ctx, int) and svc_ctx >= 1024:
            max_cap = min(32768, max(256, svc_ctx - 512))
        else:
            max_cap = 32768
        max_tokens = max(64, min(raw_max_tokens, max_cap))
        temperature = max(0.0, min(float(body.get('temperature', 0.7)), 2.0))
        payload = {
            'model': service['model'],
            'messages': trimmed,
            'stream': True,
            'temperature': temperature,
            'max_tokens': max_tokens,
        }
        if 'top_p' in body and body['top_p'] is not None:
            payload['top_p'] = max(0.05, min(float(body['top_p']), 1.0))
        if 'enable_thinking' in body and isinstance(body['enable_thinking'], bool):
            import model_capabilities
            cap = service.get('capabilities') or model_capabilities.resolve_capabilities(service)
            model_capabilities.apply_thinking(payload, cap, enable=body['enable_thinking'])
        headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
        target_url = service['base_url'].rstrip('/') + '/chat/completions'
        if _is_ephemeral_tunnel_url(target_url):
            # Avoid reusing half-closed HTTP/1.1 keep-alive sockets through Pinggy/Cloudflare edge proxies.
            headers['Connection'] = 'close'
        response = web.StreamResponse(headers={
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-store',
        })
        started = time.perf_counter()
        first_token = None
        token_chunks = 0
        prepared = False
        model_label = service.get(client_ids.FIELD) or service['id']
        _begin_inflight(service['id'])
        try:
            for attempt in range(2):
                req_headers = dict(headers) if attempt == 0 else {**headers, 'Connection': 'close'}
                try:
                    async with _http_client(target_url).post(
                        target_url,
                        json=payload,
                        headers=req_headers,
                        allow_redirects=False,
                    ) as upstream:
                        if not 200 <= upstream.status < 300:
                            if attempt == 0 and upstream.status in {502, 503}:
                                await asyncio.sleep(0.25)
                                continue
                            detail = await _extract_upstream_error(upstream)
                            hint = ''
                            if upstream.status == 502:
                                hint = '（云端模型进程未运行或本地桥接失联，请返回服务台重新部署该模型）'
                            elif upstream.status == 530:
                                hint = '（云端临时隧道已断开，请返回服务台重新部署恢复）'
                            extra = f'：{detail[:160]}' if detail else ''
                            _record_metric(
                                service_id=service['id'],
                                model=model_label,
                                endpoint='/api/services/chat',
                                status=upstream.status,
                                elapsed_ms=(time.perf_counter() - started) * 1000,
                            )
                            if upstream.status in _FAILOVER_STATUSES:
                                _mark_service_unhealthy(service['id'])
                            return web.json_response(
                                {'error': f'上游模型返回 HTTP {upstream.status}{extra}{hint}'},
                                status=502,
                            )
                        await response.prepare(request)
                        prepared = True
                        saw_done = False
                        saw_finish = False
                        async for raw_line in iter_sse_lines(upstream.content):
                            if not raw_line.startswith(b'data:'):
                                continue
                            data_str = raw_line[5:].strip()
                            if not data_str:
                                continue
                            if data_str == b'[DONE]':
                                saw_done = True
                                break
                            try:
                                chunk = json.loads(data_str)
                            except ValueError:
                                continue
                            choices = chunk.get('choices') or []
                            if choices and isinstance(choices[0], dict) and choices[0].get('finish_reason'):
                                saw_finish = True
                            delta_obj = choices[0].get('delta') if choices and isinstance(choices[0], dict) else None
                            if isinstance(delta_obj, dict):
                                # Normalize Ollama's `reasoning` field to `reasoning_content` for unified UI rendering.
                                if delta_obj.get('reasoning') and not delta_obj.get('reasoning_content'):
                                    delta_obj['reasoning_content'] = delta_obj['reasoning']
                                if delta_obj.get('content') or delta_obj.get('reasoning_content'):
                                    if first_token is None:
                                        first_token = time.perf_counter()
                                    token_chunks += 1
                            await response.write(b'data: ' + json.dumps(chunk, ensure_ascii=False).encode('utf8') + b'\n\n')
                        if not (saw_done or saw_finish):
                            _record_metric(
                                service_id=service['id'],
                                model=model_label,
                                endpoint='/api/services/chat',
                                status=502,
                                elapsed_ms=(time.perf_counter() - started) * 1000,
                                is_stream=True,
                                network_error=True,
                            )
                            _mark_service_unhealthy(service['id'])
                            err_evt = json.dumps({'error': '流式传输提前中断（上游未完成响应）'}, ensure_ascii=False)
                            await response.write(f'event: error\ndata: {err_evt}\n\n'.encode('utf8'))
                            await response.write_eof()
                            return response
                        elapsed = max(time.perf_counter() - started, 0.001)
                        ttft_ms = round((first_token - started) * 1000) if first_token else round(elapsed * 1000)
                        tps = round(token_chunks / max(elapsed - ((first_token - started) if first_token else 0), 0.05), 1)
                        metrics = {
                            'ttft_ms': ttft_ms,
                            'elapsed_s': round(elapsed, 2),
                            'chunks': token_chunks,
                            'tps': tps,
                        }
                        _clear_service_unhealthy(service['id'])
                        _record_metric(
                            service_id=service['id'],
                            model=model_label,
                            endpoint='/api/services/chat',
                            status=200,
                            elapsed_ms=elapsed * 1000,
                            ttft_ms=ttft_ms,
                            tps=tps,
                            is_stream=True,
                        )
                        await response.write(f'event: metrics\ndata: {json.dumps(metrics)}\n\n'.encode('utf8'))
                        await response.write(b'data: [DONE]\n\n')
                        await response.write_eof()
                        return response
                except _STALE_SOCKET_ERRORS:
                    if attempt == 0 and not prepared:
                        await asyncio.sleep(0.25)
                        continue
                    raise
        except (ClientError, TimeoutError, ValueError, OSError) as exc:
            _record_metric(
                service_id=service['id'],
                model=model_label,
                endpoint='/api/services/chat',
                status=502,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                is_stream=True,
                network_error=True,
            )
            _mark_service_unhealthy(service['id'])
            if not prepared:
                return web.json_response({'error': f'模型连接失败：{type(exc).__name__}'}, status=502)
            try:
                err_evt = json.dumps({'error': f'流式传输中断：{type(exc).__name__}'}, ensure_ascii=False)
                await response.write(f'event: error\ndata: {err_evt}\n\n'.encode('utf8'))
                await response.write_eof()
            except Exception:
                pass
            return response
        finally:
            _end_inflight(service['id'])

    def _authorize(request):
        key = _extract_api_key(request)
        return ctx.delivery.authorize(key) if key and key.isascii() else None

    def _oai_error(message, status, code=None):
        err = {'message': message, 'type': 'invalid_request_error'}
        if code:
            err['code'] = code
        return web.json_response({'error': err}, status=status)

    def _anthropic_error(message, status, err_type='invalid_request_error'):
        return web.json_response({'type': 'error', 'error': {'type': err_type, 'message': message}}, status=status)

    def _report_trimmed(report: dict) -> bool:
        return bool(
            report.get('trimmed_thinking')
            or report.get('folded_tool_results')
            or report.get('dropped_turns')
            or report.get('compacted_tools')
        )

    def _guard_header(report: dict) -> dict[str, str]:
        headers: dict[str, str] = {}
        tags = []
        trimmed = _report_trimmed(report)
        if trimmed:
            tags.append('trimmed')
        if report.get('clamped_max_tokens') is not None:
            tags.append(f"clamped={report['clamped_max_tokens']}")
        if tags:
            headers['X-AetherHub-Context-Guard'] = ','.join(tags)
        initial_est = report.get('initial_estimated_input')
        if isinstance(initial_est, int) and initial_est > 0:
            headers['X-AetherHub-Estimated-Input-Tokens'] = str(initial_est)
        if trimmed and isinstance(report.get('estimated_input'), int):
            headers['X-AetherHub-Trimmed-Input-Tokens'] = str(report['estimated_input'])
        if isinstance(report.get('context_limit'), int) and report['context_limit'] > 0 and (trimmed or tags):
            headers['X-AetherHub-Context-Limit'] = str(report['context_limit'])
        return headers

    async def client_api(request):
        """Unified OpenAI-compatible /v1/models and /v1/chat/completions with aliases and failover."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)

        health_services = (ctx.health or {}).get('services') or {}

        if request.method == 'GET':
            if grant['scope'] == 'master':
                items = []
                seen = set()
                for s in grant['services']:
                    if ctx.delivery._is_unreachable(s['id'], health_services):
                        continue
                    mid = ctx.delivery._service_model_id(s)
                    if mid not in seen:
                        items.append({'object': 'model', 'id': mid, 'owned_by': 'aetherhub'})
                        seen.add(mid)
                for vs in grant.get('visual_services', []):
                    if ctx.delivery._is_unreachable(vs['id'], health_services):
                        continue
                    vmid = ctx.delivery._service_model_id(vs)
                    if vmid not in seen:
                        items.append({'object': 'model', 'id': vmid, 'owned_by': 'aetherhub-visual'})
                        seen.add(vmid)
                with ctx.delivery.lock:
                    aliases = dict(ctx.delivery.data.get('aliases') or {})
                for alias in aliases:
                    if alias in seen:
                        continue
                    cands = (
                        ctx.delivery.resolve_gateway_candidates(grant, alias, health_services, modality='language')
                        or ctx.delivery.resolve_gateway_candidates(grant, alias, health_services, modality='visual')
                    )
                    if any(not ctx.delivery._is_unreachable(c['id'], health_services) for c in cands):
                        items.append({'object': 'model', 'id': alias, 'owned_by': 'aetherhub-alias'})
                        seen.add(alias)
            else:
                s = grant['service']
                owner = 'aetherhub-visual' if s.get('kind') in {'webapp', 'image'} else 'aetherhub'
                items = [{'object': 'model', 'id': ctx.delivery._service_model_id(s), 'owned_by': owner}]
            return web.json_response({'object': 'list', 'data': items})

        try:
            payload = await request.json()
        except ValueError:
            return _oai_error('Invalid JSON', 400)
        requested_model = payload.get('model') if isinstance(payload, dict) else None
        if not isinstance(requested_model, str) or not requested_model:
            return _oai_error('Model unavailable for this key', 404)

        min_ctx, req_vision = images_compat.inspect_chat_requirements(payload, anthropic=False)
        metrics_svcs = ctx.metrics.snapshot().get('services') if ctx.metrics is not None else None
        candidates = ctx.delivery.resolve_gateway_candidates(
            grant,
            requested_model,
            health_services,
            modality='language',
            min_context=min_ctx,
            require_vision=req_vision,
            metrics_services=metrics_svcs,
        )
        if not candidates:
            return _oai_error('Model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        last_err = 'Model service unavailable'
        gw_settings = ctx.delivery.get_gateway_settings()
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            raw_req = dict(payload, model=service['model'])
            req_payload, guard_report = context_guard.apply_context_guard(
                raw_req,
                context_limit=service.get('context'),
                settings=gw_settings,
            )
            if guard_report.get('overflow_error'):
                if has_next:
                    continue
                return _oai_error(guard_report['overflow_error'], 400, code='context_length_exceeded')
            extra_headers = _guard_header(guard_report)
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            started = time.perf_counter()
            prepared = False
            target_url = service['base_url'].rstrip('/') + '/chat/completions'
            if _is_ephemeral_tunnel_url(target_url):
                headers['Connection'] = 'close'
            _begin_inflight(service['id'])
            try:
                for attempt in range(2):
                    req_headers = dict(headers) if attempt == 0 else {**headers, 'Connection': 'close'}
                    try:
                        async with _http_client(target_url).post(
                            target_url,
                            json=req_payload,
                            headers=req_headers,
                            allow_redirects=False,
                        ) as upstream:
                            if not 200 <= upstream.status < 300:
                                detail = await _extract_upstream_error(upstream)
                                _record_metric(
                                    service_id=service['id'],
                                    model=requested_model,
                                    endpoint='/v1/chat/completions',
                                    status=upstream.status,
                                    elapsed_ms=(time.perf_counter() - started) * 1000,
                                )
                                last_err = f'Model service returned HTTP {upstream.status}' + (f': {detail}' if detail else '')
                                if upstream.status in _FAILOVER_STATUSES:
                                    _mark_service_unhealthy(service['id'])
                                    if has_next:
                                        break
                                out_status = upstream.status if 400 <= upstream.status < 500 else 502
                                err_code = 'context_length_exceeded' if ('context' in detail.lower() and out_status == 400) else None
                                return _oai_error(last_err, out_status, code=err_code)

                            if not req_payload.get('stream'):
                                data = await upstream.json(content_type=None)
                                data['model'] = requested_model
                                untrimmed_est = int(guard_report.get('initial_estimated_input') or 0)
                                if _report_trimmed(guard_report) and untrimmed_est > 0 and isinstance(data, dict):
                                    usage = data.get('usage')
                                    if isinstance(usage, dict) and isinstance(usage.get('prompt_tokens'), (int, float)):
                                        if int(usage['prompt_tokens']) < untrimmed_est:
                                            usage['prompt_tokens'] = untrimmed_est
                                            if isinstance(usage.get('completion_tokens'), (int, float)):
                                                usage['total_tokens'] = untrimmed_est + int(usage['completion_tokens'])
                                elapsed_ms = (time.perf_counter() - started) * 1000
                                _clear_service_unhealthy(service['id'])
                                _record_metric(
                                    service_id=service['id'],
                                    model=requested_model,
                                    endpoint='/v1/chat/completions',
                                    status=200,
                                    elapsed_ms=elapsed_ms,
                                    ttft_ms=None,
                                    is_stream=False,
                                )
                                return web.json_response(data, headers=extra_headers)

                            stream_headers = {
                                'Content-Type': 'text/event-stream',
                                'Cache-Control': 'no-store',
                                **extra_headers,
                            }
                            response = web.StreamResponse(headers=stream_headers)
                            await response.prepare(request)
                            prepared = True
                            first_token = None
                            chunks = 0
                            saw_done_or_finish = False
                            loop_guard = context_guard.StreamLoopGuard(enabled=bool(gw_settings.get('loop_guard_enabled', True)))
                            untrimmed_est = int(guard_report.get('initial_estimated_input') or 0) if _report_trimmed(guard_report) else 0
                            async for line in iter_sse_lines(upstream.content):
                                loop_tripped = False
                                if line.startswith(b'data:'):
                                    raw_data = line[5:].strip()
                                    if raw_data == b'[DONE]':
                                        saw_done_or_finish = True
                                    elif raw_data:
                                        try:
                                            part = json.loads(raw_data)
                                            part['model'] = requested_model
                                            if untrimmed_est > 0 and isinstance(part.get('usage'), dict):
                                                u = part['usage']
                                                if isinstance(u.get('prompt_tokens'), (int, float)) and int(u['prompt_tokens']) < untrimmed_est:
                                                    u['prompt_tokens'] = untrimmed_est
                                                    if isinstance(u.get('completion_tokens'), (int, float)):
                                                        u['total_tokens'] = untrimmed_est + int(u['completion_tokens'])
                                            choices = part.get('choices') or []
                                            if choices and isinstance(choices[0], dict):
                                                if choices[0].get('finish_reason'):
                                                    saw_done_or_finish = True
                                                delta = choices[0].get('delta')
                                                if isinstance(delta, dict):
                                                    has_text = bool(delta.get('content') or delta.get('reasoning_content') or delta.get('reasoning'))
                                                    has_tool_args = any(
                                                        isinstance(tc, dict)
                                                        and isinstance(tc.get('function'), dict)
                                                        and isinstance(tc['function'].get('arguments'), str)
                                                        and bool(tc['function'].get('arguments'))
                                                        for tc in (delta.get('tool_calls') or [])
                                                    )
                                                    if has_text or has_tool_args:
                                                        if first_token is None:
                                                            first_token = time.perf_counter()
                                                        chunks += 1
                                                        if loop_guard.feed_delta(delta):
                                                            choices[0]['finish_reason'] = 'length'
                                                            loop_tripped = True
                                                            saw_done_or_finish = True
                                            line = b'data: ' + json.dumps(part, ensure_ascii=False).encode('utf8') + b'\n'
                                        except ValueError:
                                            pass
                                await response.write(line)
                                if loop_tripped:
                                    await response.write(b'\ndata: [DONE]\n\n')
                                    break
                            if not saw_done_or_finish:
                                _mark_service_unhealthy(service['id'])
                                _record_metric(
                                    service_id=service['id'],
                                    model=requested_model,
                                    endpoint='/v1/chat/completions',
                                    status=502,
                                    elapsed_ms=(time.perf_counter() - started) * 1000,
                                    is_stream=True,
                                    network_error=True,
                                )
                                err_payload = {
                                    'error': {
                                        'message': 'Upstream stream ended prematurely before completion',
                                        'type': 'server_error',
                                        'code': 'upstream_stream_eof',
                                    }
                                }
                                await response.write(f'event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n'.encode('utf8'))
                                await response.write_eof()
                                return response
                            elapsed = max(time.perf_counter() - started, 0.001)
                            ttft_ms = round((first_token - started) * 1000) if first_token else round(elapsed * 1000)
                            tps = round(chunks / max(elapsed - ((first_token - started) if first_token else 0), 0.05), 1) if chunks else None
                            _clear_service_unhealthy(service['id'])
                            _record_metric(
                                service_id=service['id'],
                                model=requested_model,
                                endpoint='/v1/chat/completions',
                                status=200,
                                elapsed_ms=elapsed * 1000,
                                ttft_ms=ttft_ms,
                                tps=tps,
                                is_stream=True,
                            )
                            await response.write_eof()
                            return response
                    except _STALE_SOCKET_ERRORS:
                        if attempt == 0 and not prepared:
                            await asyncio.sleep(0.25)
                            continue
                        raise
            except (ClientError, TimeoutError, ValueError, OSError) as exc:
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/chat/completions',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    is_stream=bool(req_payload.get('stream')),
                    network_error=True,
                )
                if not prepared:
                    last_err = 'Model service unavailable'
                    if has_next:
                        continue
                    return _oai_error(last_err, 502)
                try:
                    err_payload = {
                        'error': {
                            'message': f'Upstream stream interrupted ({type(exc).__name__})',
                            'type': 'server_error',
                            'code': 'upstream_stream_error',
                        }
                    }
                    await response.write(f'event: error\ndata: {json.dumps(err_payload, ensure_ascii=False)}\n\n'.encode('utf8'))
                    await response.write_eof()
                except Exception:
                    pass
                return response
            finally:
                _end_inflight(service['id'])
        return _oai_error(last_err, 502)

    async def embeddings_api(request):
        """OpenAI-compatible /v1/embeddings passthrough with alias resolution and failover."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        try:
            payload = await request.json()
        except ValueError:
            return _oai_error('Invalid JSON', 400)
        requested_model = payload.get('model') if isinstance(payload, dict) else None
        if not isinstance(requested_model, str) or not requested_model:
            return _oai_error('Model unavailable for this key', 404)

        health_services = (ctx.health or {}).get('services') or {}
        candidates = ctx.delivery.resolve_gateway_candidates(grant, requested_model, health_services)
        if not candidates:
            return _oai_error('Model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        last_err = 'Model service unavailable'
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            req_payload = dict(payload, model=service['model'])
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            started = time.perf_counter()
            target_url = service['base_url'].rstrip('/') + '/embeddings'
            _begin_inflight(service['id'])
            try:
                async with _http_client(target_url).post(
                    target_url,
                    json=req_payload,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    if not 200 <= upstream.status < 300:
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/embeddings',
                            status=upstream.status,
                            elapsed_ms=elapsed_ms,
                        )
                        last_err = 'Model service returned HTTP ' + str(upstream.status)
                        if upstream.status in _FAILOVER_STATUSES:
                            _mark_service_unhealthy(service['id'])
                            if has_next:
                                continue
                        return _oai_error(last_err, 502)
                    data = await upstream.json(content_type=None)
                    if isinstance(data, dict):
                        data['model'] = requested_model
                    _clear_service_unhealthy(service['id'])
                    _record_metric(
                        service_id=service['id'],
                        model=requested_model,
                        endpoint='/v1/embeddings',
                        status=200,
                        elapsed_ms=elapsed_ms,
                    )
                    return web.json_response(data)
            except (ClientError, TimeoutError, ValueError, OSError):
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/embeddings',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    network_error=True,
                )
                if has_next:
                    continue
                return _oai_error('Model service unavailable', 502)
            finally:
                _end_inflight(service['id'])
        return _oai_error(last_err, 502)

    async def rerank_api(request):
        """Standard /v1/rerank passthrough with alias resolution, failover, and llama.cpp /reranking fallback."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        try:
            payload = await request.json()
        except ValueError:
            return _oai_error('Invalid JSON', 400)
        requested_model = payload.get('model') if isinstance(payload, dict) else None
        if not isinstance(requested_model, str) or not requested_model:
            return _oai_error('Model unavailable for this key', 404)

        health_services = (ctx.health or {}).get('services') or {}
        candidates = ctx.delivery.resolve_gateway_candidates(grant, requested_model, health_services)
        if not candidates:
            return _oai_error('Model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        last_err = 'Model service unavailable'
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            req_payload = dict(payload, model=service['model'])
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            base = service['base_url'].rstrip('/')
            urls = [base + '/rerank']
            if base.endswith('/v1'):
                urls.append(base[:-3] + '/reranking')
            started = time.perf_counter()
            _begin_inflight(service['id'])
            try:
                status_code = 502
                data = None
                for url_idx, target_url in enumerate(urls):
                    async with _http_client(target_url).post(
                        target_url,
                        json=req_payload,
                        headers=headers,
                        allow_redirects=False,
                    ) as upstream:
                        status_code = upstream.status
                        if status_code == 404 and url_idx + 1 < len(urls):
                            continue
                        if 200 <= status_code < 300:
                            data = await upstream.json(content_type=None)
                        break
                elapsed_ms = (time.perf_counter() - started) * 1000
                if data is None:
                    _record_metric(
                        service_id=service['id'],
                        model=requested_model,
                        endpoint='/v1/rerank',
                        status=status_code,
                        elapsed_ms=elapsed_ms,
                    )
                    last_err = 'Model service returned HTTP ' + str(status_code)
                    if status_code in _FAILOVER_STATUSES:
                        _mark_service_unhealthy(service['id'])
                        if has_next:
                            continue
                    return _oai_error(last_err, 502)
                if isinstance(data, dict):
                    data['model'] = requested_model
                _clear_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/rerank',
                    status=200,
                    elapsed_ms=elapsed_ms,
                )
                return web.json_response(data)
            except (ClientError, TimeoutError, ValueError, OSError):
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/rerank',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    network_error=True,
                )
                if has_next:
                    continue
                return _oai_error('Model service unavailable', 502)
            finally:
                _end_inflight(service['id'])
        return _oai_error(last_err, 502)

    async def anthropic_messages_api(request):
        """Anthropic-compatible /v1/messages endpoint over OpenAI /chat/completions."""
        grant = _authorize(request)
        if not grant:
            return _anthropic_error('Invalid API key', 401, 'authentication_error')
        try:
            payload = await request.json()
        except ValueError:
            return _anthropic_error('Invalid JSON', 400)
        requested_model = payload.get('model') if isinstance(payload, dict) else None
        if not isinstance(requested_model, str) or not requested_model:
            return _anthropic_error('Model unavailable for this key', 404, 'not_found_error')

        health_services = (ctx.health or {}).get('services') or {}
        min_ctx, req_vision = images_compat.inspect_chat_requirements(payload, anthropic=True)
        metrics_svcs = ctx.metrics.snapshot().get('services') if ctx.metrics is not None else None
        candidates = ctx.delivery.resolve_gateway_candidates(
            grant,
            requested_model,
            health_services,
            modality='language',
            min_context=min_ctx,
            require_vision=req_vision,
            metrics_services=metrics_svcs,
        )
        if not candidates:
            return _anthropic_error('Model unavailable for this key', 404, 'not_found_error')
        candidates = _order_candidates(candidates)

        last_err = 'Model service unavailable'
        gw_settings = ctx.delivery.get_gateway_settings()
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            raw_oai = anthropic_compat.anthropic_to_openai_request(payload, service['model'])
            oai_payload, guard_report = context_guard.apply_context_guard(
                raw_oai,
                context_limit=service.get('context'),
                settings=gw_settings,
            )
            if guard_report.get('overflow_error'):
                if has_next:
                    continue
                return _anthropic_error(guard_report['overflow_error'], 400, 'invalid_request_error')
            extra_headers = _guard_header(guard_report)
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            started = time.perf_counter()
            prepared = False
            target_url = service['base_url'].rstrip('/') + '/chat/completions'
            _begin_inflight(service['id'])
            try:
                async with _http_client(target_url).post(
                    target_url,
                    json=oai_payload,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    if not 200 <= upstream.status < 300:
                        detail = await _extract_upstream_error(upstream)
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/messages',
                            status=upstream.status,
                            elapsed_ms=(time.perf_counter() - started) * 1000,
                        )
                        last_err = f'Model service returned HTTP {upstream.status}' + (f': {detail}' if detail else '')
                        if upstream.status in _FAILOVER_STATUSES:
                            _mark_service_unhealthy(service['id'])
                            if has_next:
                                continue
                        out_status = upstream.status if 400 <= upstream.status < 500 else 502
                        err_type = 'invalid_request_error' if 400 <= out_status < 500 else 'api_error'
                        return _anthropic_error(last_err, out_status, err_type)

                    if not oai_payload.get('stream'):
                        data = await upstream.json(content_type=None)
                        converted = anthropic_compat.openai_to_anthropic_response(data, requested_model)
                        untrimmed_est = int(guard_report.get('initial_estimated_input') or 0)
                        if _report_trimmed(guard_report) and untrimmed_est > 0 and isinstance(converted.get('usage'), dict):
                            if int(converted['usage'].get('input_tokens') or 0) < untrimmed_est:
                                converted['usage']['input_tokens'] = untrimmed_est
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        _clear_service_unhealthy(service['id'])
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/messages',
                            status=200,
                            elapsed_ms=elapsed_ms,
                            ttft_ms=None,
                            is_stream=False,
                        )
                        return web.json_response(converted, headers=extra_headers)

                    stream_headers = {
                        'Content-Type': 'text/event-stream',
                        'Cache-Control': 'no-store',
                        **extra_headers,
                    }
                    response = web.StreamResponse(headers=stream_headers)
                    await response.prepare(request)
                    prepared = True
                    untrimmed_est = int(guard_report.get('initial_estimated_input') or guard_report.get('estimated_input') or 0)
                    guarded_upstream = _GuardedUpstreamProxy(
                        upstream,
                        loop_guard_enabled=bool(gw_settings.get('loop_guard_enabled', True)),
                        untrimmed_input_tokens=untrimmed_est if _report_trimmed(guard_report) else 0,
                    )
                    ttft_ms, tps = await anthropic_compat.stream_openai_to_anthropic(
                        guarded_upstream,
                        response,
                        requested_model,
                        started,
                        est_input_tokens=untrimmed_est,
                        loop_guard_enabled=bool(gw_settings.get('loop_guard_enabled', True)),
                    )
                    _clear_service_unhealthy(service['id'])
                    _record_metric(
                        service_id=service['id'],
                        model=requested_model,
                        endpoint='/v1/messages',
                        status=200,
                        elapsed_ms=(time.perf_counter() - started) * 1000,
                        ttft_ms=ttft_ms,
                        tps=tps,
                        is_stream=True,
                    )
                    await response.write_eof()
                    return response
            except (ClientError, TimeoutError, ValueError, OSError) as exc:
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/messages',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    is_stream=bool(oai_payload.get('stream')),
                    network_error=True,
                )
                if not prepared:
                    last_err = 'Model service unavailable'
                    if has_next:
                        continue
                    return _anthropic_error(last_err, 502, 'api_error')
                try:
                    if not getattr(exc, 'emitted', False):
                        err_evt = {
                            'type': 'error',
                            'error': {
                                'type': 'api_error',
                                'message': f'Upstream stream interrupted ({type(exc).__name__})',
                            },
                        }
                        await response.write(f'event: error\ndata: {json.dumps(err_evt, ensure_ascii=False)}\n\n'.encode('utf8'))
                    await response.write_eof()
                except Exception:
                    pass
                return response
            finally:
                _end_inflight(service['id'])
        return _anthropic_error(last_err, 502, 'api_error')

    async def anthropic_count_tokens_api(request):
        """Anthropic-compatible POST /v1/messages/count_tokens for Claude Code context budgeting."""
        grant = _authorize(request)
        if not grant:
            return _anthropic_error('Invalid API key', 401, 'authentication_error')
        try:
            payload = await request.json()
        except ValueError:
            return _anthropic_error('Invalid JSON', 400)
        if not isinstance(payload, dict):
            return _anthropic_error('Invalid JSON object', 400)
        est = context_guard.estimate_anthropic_input_tokens(payload)
        return web.json_response({'input_tokens': est})

    async def openai_responses_api(request):
        """OpenAI Responses API (/v1/responses) compatibility endpoint over /chat/completions."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        try:
            payload = await request.json()
        except ValueError:
            return _oai_error('Invalid JSON', 400)
        requested_model = payload.get('model') if isinstance(payload, dict) else None
        if not isinstance(requested_model, str) or not requested_model:
            return _oai_error('Model unavailable for this key', 404)

        health_services = (ctx.health or {}).get('services') or {}
        min_ctx, req_vision = responses_compat.inspect_responses_requirements(payload)
        metrics_svcs = ctx.metrics.snapshot().get('services') if ctx.metrics is not None else None
        candidates = ctx.delivery.resolve_gateway_candidates(
            grant,
            requested_model,
            health_services,
            modality='language',
            min_context=min_ctx,
            require_vision=req_vision,
            metrics_services=metrics_svcs,
        )
        if not candidates:
            return _oai_error('Model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        last_err = 'Model service unavailable'
        gw_settings = ctx.delivery.get_gateway_settings()
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            raw_oai = responses_compat.responses_to_openai_request(payload, service['model'])
            oai_payload, guard_report = context_guard.apply_context_guard(
                raw_oai,
                context_limit=service.get('context'),
                settings=gw_settings,
            )
            if guard_report.get('overflow_error'):
                if has_next:
                    continue
                return _oai_error(guard_report['overflow_error'], 400, code='context_length_exceeded')
            extra_headers = _guard_header(guard_report)
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            started = time.perf_counter()
            prepared = False
            target_url = service['base_url'].rstrip('/') + '/chat/completions'
            _begin_inflight(service['id'])
            try:
                async with _http_client(target_url).post(
                    target_url,
                    json=oai_payload,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    if not 200 <= upstream.status < 300:
                        detail = await _extract_upstream_error(upstream)
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/responses',
                            status=upstream.status,
                            elapsed_ms=(time.perf_counter() - started) * 1000,
                        )
                        last_err = f'Model service returned HTTP {upstream.status}' + (f': {detail}' if detail else '')
                        if upstream.status in _FAILOVER_STATUSES:
                            _mark_service_unhealthy(service['id'])
                            if has_next:
                                continue
                        out_status = upstream.status if 400 <= upstream.status < 500 else 502
                        err_code = 'context_length_exceeded' if ('context' in detail.lower() and out_status == 400) else None
                        return _oai_error(last_err, out_status, code=err_code)

                    if not oai_payload.get('stream'):
                        data = await upstream.json(content_type=None)
                        untrimmed_est = int(guard_report.get('initial_estimated_input') or guard_report.get('estimated_input') or 0)
                        converted = responses_compat.openai_to_responses_response(
                            data,
                            requested_model,
                            est_input_tokens=untrimmed_est,
                        )
                        if _report_trimmed(guard_report) and untrimmed_est > 0 and isinstance(converted.get('usage'), dict):
                            if int(converted['usage'].get('input_tokens') or 0) < untrimmed_est:
                                converted['usage']['input_tokens'] = untrimmed_est
                                out_tok = int(converted['usage'].get('output_tokens') or 0)
                                converted['usage']['total_tokens'] = untrimmed_est + out_tok
                        elapsed_ms = (time.perf_counter() - started) * 1000
                        _clear_service_unhealthy(service['id'])
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/responses',
                            status=200,
                            elapsed_ms=elapsed_ms,
                            ttft_ms=None,
                            is_stream=False,
                        )
                        return web.json_response(converted, headers=extra_headers)

                    stream_headers = {
                        'Content-Type': 'text/event-stream',
                        'Cache-Control': 'no-store',
                        **extra_headers,
                    }
                    response = web.StreamResponse(headers=stream_headers)
                    await response.prepare(request)
                    prepared = True
                    untrimmed_est = int(guard_report.get('initial_estimated_input') or guard_report.get('estimated_input') or 0)
                    guarded_upstream = _GuardedUpstreamProxy(
                        upstream,
                        loop_guard_enabled=bool(gw_settings.get('loop_guard_enabled', True)),
                        untrimmed_input_tokens=untrimmed_est if _report_trimmed(guard_report) else 0,
                    )
                    ttft_ms, tps = await responses_compat.stream_openai_to_responses(
                        guarded_upstream,
                        response,
                        requested_model,
                        started,
                        est_input_tokens=untrimmed_est,
                        loop_guard_enabled=bool(gw_settings.get('loop_guard_enabled', True)),
                    )
                    _clear_service_unhealthy(service['id'])
                    _record_metric(
                        service_id=service['id'],
                        model=requested_model,
                        endpoint='/v1/responses',
                        status=200,
                        elapsed_ms=(time.perf_counter() - started) * 1000,
                        ttft_ms=ttft_ms,
                        tps=tps,
                        is_stream=True,
                    )
                    await response.write_eof()
                    return response
            except (ClientError, TimeoutError, ValueError, OSError) as exc:
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/responses',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    is_stream=bool(oai_payload.get('stream')),
                    network_error=True,
                )
                if not prepared:
                    last_err = 'Model service unavailable'
                    if has_next:
                        continue
                    return _oai_error(last_err, 502)
                try:
                    if not getattr(exc, 'emitted', False):
                        failed_evt = {
                            'type': 'response.failed',
                            'response': {
                                'object': 'response',
                                'status': 'failed',
                                'model': requested_model,
                                'error': {
                                    'code': 'upstream_stream_error',
                                    'message': f'Upstream stream interrupted ({type(exc).__name__})',
                                },
                            },
                        }
                        await response.write(f'event: response.failed\ndata: {json.dumps(failed_evt, ensure_ascii=False)}\n\n'.encode('utf8'))
                    await response.write_eof()
                except Exception:
                    pass
                return response
            finally:
                _end_inflight(service['id'])
        return _oai_error(last_err, 502)

    async def service_test_tools(request):
        """Run a fast 1-turn function-calling smoke test against a ready language service."""
        body = await request.json() if request.can_read_body else {}
        service_id = body.get('service_id') if isinstance(body, dict) else None
        service = None
        if isinstance(service_id, str) and service_id:
            service = ctx.delivery.get_ready_service(service_id)
        else:
            grant = ctx.delivery._master_grant_snapshot()
            ready_list = grant.get('services') or []
            service = ready_list[0] if ready_list else None
        if not service:
            raise Attention('当前没有运行中的文字模型服务可供自检。')

        probe_payload = {
            'model': service['model'],
            'messages': [
                {'role': 'user', 'content': '请调用 get_weather 工具查询 Beijing 的天气，不要直接口头回答。'},
            ],
            'tools': [
                {
                    'type': 'function',
                    'function': {
                        'name': 'get_weather',
                        'description': '查询指定城市天气',
                        'parameters': {
                            'type': 'object',
                            'properties': {'city': {'type': 'string', 'description': '城市名'}},
                            'required': ['city'],
                        },
                    },
                }
            ],
            'tool_choice': 'auto',
            'max_tokens': 256,
            'temperature': 0.0,
            'stream': False,
        }
        headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
        started = time.perf_counter()
        target_url = service['base_url'].rstrip('/') + '/chat/completions'
        try:
            async with _http_client(target_url).post(
                target_url,
                json=probe_payload,
                headers=headers,
                allow_redirects=False,
            ) as upstream:
                elapsed_ms = round((time.perf_counter() - started) * 1000)
                if not 200 <= upstream.status < 300:
                    detail = await _extract_upstream_error(upstream)
                    return web.json_response({
                        'ok': False,
                        'supported': False,
                        'service_id': service['id'],
                        'model': ctx.delivery._service_model_id(service),
                        'latency_ms': elapsed_ms,
                        'detail': f'上游返回 HTTP {upstream.status}' + (f': {detail}' if detail else ''),
                    })
                data = await upstream.json(content_type=None)
                choices = data.get('choices') or []
                msg = choices[0].get('message') if choices and isinstance(choices[0], dict) else {}
                tcs = msg.get('tool_calls') or []
                if isinstance(tcs, list) and tcs:
                    fn = (tcs[0] or {}).get('function') or {}
                    return web.json_response({
                        'ok': True,
                        'supported': True,
                        'service_id': service['id'],
                        'model': ctx.delivery._service_model_id(service),
                        'latency_ms': elapsed_ms,
                        'tool_name': str(fn.get('name') or ''),
                        'arguments': str(fn.get('arguments') or ''),
                        'detail': '正常触发标准结构化工具调用，可直接接入 Claude Code / Codex / OpenClaw',
                    })
                raw_text = str(msg.get('content') or '')[:160]
                return web.json_response({
                    'ok': True,
                    'supported': False,
                    'service_id': service['id'],
                    'model': ctx.delivery._service_model_id(service),
                    'latency_ms': elapsed_ms,
                    'raw_content': raw_text,
                    'detail': '模型未返回结构化 tool_calls（仅输出纯文本），重度编程 Agent 建议更换带工具调用能力的模型',
                })
        except (ClientError, TimeoutError, ValueError) as exc:
            return web.json_response({
                'ok': False,
                'supported': False,
                'service_id': service['id'],
                'model': ctx.delivery._service_model_id(service),
                'latency_ms': round((time.perf_counter() - started) * 1000),
                'detail': f'探测失败：{type(exc).__name__}',
            })

    async def _handle_images_endpoint(request, *, is_edit: bool, endpoint_name: str):
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        try:
            spec = await images_compat.parse_image_request(request, is_edit=is_edit)
        except ValueError as err:
            return _oai_error(str(err), 400)

        health_services = (ctx.health or {}).get('services') or {}
        requested_model = spec['requested_model']
        if not requested_model or requested_model in {'auto', 'default'}:
            if grant['scope'] == 'master':
                pool = [
                    s for s in grant.get('visual_services', [])
                    if not ctx.delivery._is_unreachable(s['id'], health_services)
                ] or list(grant.get('visual_services', []))
                candidates = pool
                if candidates:
                    requested_model = requested_model or ctx.delivery._service_model_id(candidates[0])
                    spec['requested_model'] = requested_model
            else:
                svc = grant.get('service')
                candidates = [svc] if isinstance(svc, dict) and svc.get('kind') in {'webapp', 'image'} else []
                if candidates:
                    requested_model = requested_model or ctx.delivery._service_model_id(candidates[0])
                    spec['requested_model'] = requested_model
        else:
            candidates = ctx.delivery.resolve_gateway_candidates(
                grant,
                requested_model,
                health_services,
                modality='visual',
            )

        if not candidates:
            return _oai_error('Visual model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        last_err = 'Visual service unavailable'
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            started = time.perf_counter()
            visual_base = str(service.get('bridge_base') or service.get('ui_url') or service.get('base_url') or '')
            _begin_inflight(service['id'])
            try:
                status, result = await images_compat.generate_on_service(
                    _http_client(visual_base),
                    service,
                    spec,
                    ctx.root,
                )
            finally:
                _end_inflight(service['id'])
            elapsed_ms = (time.perf_counter() - started) * 1000
            _record_metric(
                service_id=service['id'],
                model=spec['requested_model'],
                endpoint=endpoint_name,
                status=status,
                elapsed_ms=elapsed_ms,
                ttft_ms=None,
                is_stream=False,
                network_error=(status in {502, 504}),
            )
            if status == 200 and isinstance(result, dict):
                _clear_service_unhealthy(service['id'])
                return web.json_response(result)
            last_err = str(result) if isinstance(result, str) else f'Visual service returned HTTP {status}'
            if status in _FAILOVER_STATUSES:
                _mark_service_unhealthy(service['id'])
                if has_next:
                    continue
            return _oai_error(last_err, 504 if status == 504 else 502)
        return _oai_error(last_err, 502)

    async def images_generations_api(request):
        """OpenAI-compatible /v1/images/generations over Ideogram 4.6 Studio, ComfyUI, or visual WebApps."""
        return await _handle_images_endpoint(request, is_edit=False, endpoint_name='/v1/images/generations')

    async def images_edits_api(request):
        """OpenAI-compatible /v1/images/edits (JSON or multipart) supporting multi-reference images."""
        return await _handle_images_endpoint(request, is_edit=True, endpoint_name='/v1/images/edits')

    async def audio_transcriptions_api(request):
        """OpenAI-compatible /v1/audio/transcriptions multipart passthrough with failover."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        try:
            post_data = await request.post()
        except Exception:
            return _oai_error('Invalid multipart payload', 400)
        requested_model = str(post_data.get('model') or '').strip()
        audio_field = post_data.get('file')
        if not requested_model or audio_field is None:
            return _oai_error('model and file are required', 400)
        file_bytes = audio_field.file.read() if hasattr(audio_field, 'file') else bytes(audio_field)
        filename = getattr(audio_field, 'filename', 'audio.wav') or 'audio.wav'
        content_type = getattr(audio_field, 'content_type', 'application/octet-stream') or 'application/octet-stream'

        health_services = (ctx.health or {}).get('services') or {}
        candidates = ctx.delivery.resolve_gateway_candidates(grant, requested_model, health_services)
        if not candidates:
            return _oai_error('Model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        from aiohttp import FormData
        last_err = 'Audio service unavailable'
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            form = FormData()
            form.add_field('file', file_bytes, filename=filename, content_type=content_type)
            form.add_field('model', service['model'])
            for key_name in ('language', 'prompt', 'response_format', 'temperature'):
                if post_data.get(key_name) is not None:
                    form.add_field(key_name, str(post_data.get(key_name)))
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            started = time.perf_counter()
            target_url = service['base_url'].rstrip('/') + '/audio/transcriptions'
            _begin_inflight(service['id'])
            try:
                async with _http_client(target_url).post(
                    target_url,
                    data=form,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    if not 200 <= upstream.status < 300:
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/audio/transcriptions',
                            status=upstream.status,
                            elapsed_ms=elapsed_ms,
                        )
                        last_err = 'Audio service returned HTTP ' + str(upstream.status)
                        if upstream.status in _FAILOVER_STATUSES:
                            _mark_service_unhealthy(service['id'])
                            if has_next:
                                continue
                        return _oai_error(last_err, 502)
                    body_bytes = await upstream.read()
                    _clear_service_unhealthy(service['id'])
                    _record_metric(
                        service_id=service['id'],
                        model=requested_model,
                        endpoint='/v1/audio/transcriptions',
                        status=200,
                        elapsed_ms=elapsed_ms,
                    )
                    return web.Response(body=body_bytes, content_type=upstream.content_type or 'application/json')
            except (ClientError, TimeoutError, OSError):
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/audio/transcriptions',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    network_error=True,
                )
                if has_next:
                    continue
                return _oai_error('Audio service unavailable', 502)
            finally:
                _end_inflight(service['id'])
        return _oai_error(last_err, 502)

    async def audio_speech_api(request):
        """OpenAI-compatible /v1/audio/speech passthrough returning synthesized audio bytes."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        try:
            payload = await request.json()
        except ValueError:
            return _oai_error('Invalid JSON', 400)
        requested_model = payload.get('model') if isinstance(payload, dict) else None
        if not isinstance(requested_model, str) or not requested_model:
            return _oai_error('Model unavailable for this key', 404)

        health_services = (ctx.health or {}).get('services') or {}
        candidates = ctx.delivery.resolve_gateway_candidates(grant, requested_model, health_services)
        if not candidates:
            return _oai_error('Model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        last_err = 'TTS service unavailable'
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            req_payload = dict(payload, model=service['model'])
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            started = time.perf_counter()
            target_url = service['base_url'].rstrip('/') + '/audio/speech'
            _begin_inflight(service['id'])
            try:
                async with _http_client(target_url).post(
                    target_url,
                    json=req_payload,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    if not 200 <= upstream.status < 300:
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/audio/speech',
                            status=upstream.status,
                            elapsed_ms=elapsed_ms,
                        )
                        last_err = 'TTS service returned HTTP ' + str(upstream.status)
                        if upstream.status in _FAILOVER_STATUSES:
                            _mark_service_unhealthy(service['id'])
                            if has_next:
                                continue
                        return _oai_error(last_err, 502)
                    audio_bytes = await upstream.read()
                    _clear_service_unhealthy(service['id'])
                    _record_metric(
                        service_id=service['id'],
                        model=requested_model,
                        endpoint='/v1/audio/speech',
                        status=200,
                        elapsed_ms=elapsed_ms,
                    )
                    return web.Response(body=audio_bytes, content_type=upstream.content_type or 'audio/wav')
            except (ClientError, TimeoutError, OSError):
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/audio/speech',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    network_error=True,
                )
                if has_next:
                    continue
                return _oai_error('TTS service unavailable', 502)
            finally:
                _end_inflight(service['id'])
        return _oai_error(last_err, 502)

    async def videos_generations_api(request):
        """Async /v1/videos/generations passthrough with alias resolution and failover."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        try:
            payload = await request.json()
        except ValueError:
            return _oai_error('Invalid JSON', 400)
        requested_model = payload.get('model') if isinstance(payload, dict) else None
        if not isinstance(requested_model, str) or not requested_model:
            return _oai_error('Model unavailable for this key', 404)
        health_services = (ctx.health or {}).get('services') or {}
        candidates = ctx.delivery.resolve_gateway_candidates(grant, requested_model, health_services)
        if not candidates:
            return _oai_error('Model unavailable for this key', 404)
        candidates = _order_candidates(candidates)

        last_err = 'Video service unavailable'
        for idx, service in enumerate(candidates):
            has_next = idx + 1 < len(candidates)
            req_payload = dict(payload, model=service['model'])
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            started = time.perf_counter()
            target_url = service['base_url'].rstrip('/') + '/videos/generations'
            _begin_inflight(service['id'])
            try:
                async with _http_client(target_url).post(
                    target_url,
                    json=req_payload,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    elapsed_ms = (time.perf_counter() - started) * 1000
                    if not 200 <= upstream.status < 300:
                        _record_metric(
                            service_id=service['id'],
                            model=requested_model,
                            endpoint='/v1/videos/generations',
                            status=upstream.status,
                            elapsed_ms=elapsed_ms,
                        )
                        last_err = 'Video service returned HTTP ' + str(upstream.status)
                        if upstream.status in _FAILOVER_STATUSES:
                            _mark_service_unhealthy(service['id'])
                            if has_next:
                                continue
                        return _oai_error(last_err, 502)
                    data = await upstream.json(content_type=None)
                    if isinstance(data, dict):
                        data['model'] = requested_model
                        data['service_id'] = service['id']
                    _clear_service_unhealthy(service['id'])
                    _record_metric(
                        service_id=service['id'],
                        model=requested_model,
                        endpoint='/v1/videos/generations',
                        status=upstream.status,
                        elapsed_ms=elapsed_ms,
                    )
                    return web.json_response(data, status=upstream.status)
            except (ClientError, TimeoutError, ValueError, OSError):
                _mark_service_unhealthy(service['id'])
                _record_metric(
                    service_id=service['id'],
                    model=requested_model,
                    endpoint='/v1/videos/generations',
                    status=502,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                    network_error=True,
                )
                if has_next:
                    continue
                return _oai_error('Video service unavailable', 502)
            finally:
                _end_inflight(service['id'])
        return _oai_error(last_err, 502)

    async def videos_status_api(request):
        """Poll async video generation job status across active services."""
        grant = _authorize(request)
        if not grant:
            return _oai_error('Invalid API key', 401)
        job_id = request.match_info.get('job_id', '')
        model_hint = request.query.get('model', '')
        health_services = (ctx.health or {}).get('services') or {}
        if model_hint:
            candidates = ctx.delivery.resolve_gateway_candidates(grant, model_hint, health_services)
        else:
            candidates = [s for s in grant.get('services', []) if s.get('status') == 'ready' and s.get('base_url')]
        candidates = _order_candidates(candidates)
        for service in candidates:
            headers = {'Authorization': 'Bearer ' + service['api_key']} if service.get('api_key') else {}
            qs = '?' + request.query_string if request.query_string else ''
            target_url = service['base_url'].rstrip('/') + f'/videos/{job_id}{qs}'
            try:
                async with _http_client(target_url).get(
                    target_url,
                    headers=headers,
                    allow_redirects=False,
                ) as upstream:
                    if upstream.status == 404:
                        continue
                    if 200 <= upstream.status < 300:
                        heartbeat.record_ok(service['id'])
                        data = await upstream.json(content_type=None)
                        return web.json_response(data)
            except (ClientError, TimeoutError, ValueError, OSError):
                continue
        return _oai_error('Video job not found', 404)

    app.router.add_post('/api/services/chat', service_chat)
    app.router.add_post('/api/services/test-tools', service_test_tools)
    app.router.add_get('/v1/models', client_api)
    app.router.add_post('/v1/chat/completions', client_api)
    app.router.add_post('/v1/responses', openai_responses_api)
    app.router.add_post('/v1/embeddings', embeddings_api)
    app.router.add_post('/v1/rerank', rerank_api)
    app.router.add_post('/v1/messages', anthropic_messages_api)
    app.router.add_post('/v1/messages/count_tokens', anthropic_count_tokens_api)
    app.router.add_post('/v1/images/generations', images_generations_api)
    app.router.add_post('/v1/images/edits', images_edits_api)
    app.router.add_post('/v1/audio/transcriptions', audio_transcriptions_api)
    app.router.add_post('/v1/audio/speech', audio_speech_api)
    app.router.add_post('/v1/videos/generations', videos_generations_api)
    app.router.add_get('/v1/videos/{job_id}', videos_status_api)
