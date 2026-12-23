"""Server-side persistent chat session storage under private/chat_sessions.json."""
import asyncio
import json
from pathlib import Path
import re
import threading
import time

from aiohttp import web

from gateway import Attention, atomic_json

_ID_RE = re.compile(r'^[a-zA-Z0-9._-]{1,80}$')
_MAX_SESSIONS = 60
_MAX_MESSAGES = 200


class ChatSessionStore:
    def __init__(self, root: Path):
        self.path = Path(root) / 'private/chat_sessions.json'
        self.lock = threading.RLock()

    def _load_locked(self) -> list[dict]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text('utf8'))
        except (OSError, ValueError, TypeError):
            return []
        if isinstance(raw, dict) and isinstance(raw.get('sessions'), list):
            return [s for s in raw['sessions'] if isinstance(s, dict) and isinstance(s.get('id'), str)]
        if isinstance(raw, list):
            return [s for s in raw if isinstance(s, dict) and isinstance(s.get('id'), str)]
        return []

    def _save_locked(self, sessions: list[dict]):
        sessions.sort(key=lambda s: float(s.get('updatedAt') or 0), reverse=True)
        trimmed = sessions[:_MAX_SESSIONS]
        atomic_json(self.path, {'version': 1, 'sessions': trimmed})
        return trimmed

    def list_sessions(self) -> list[dict]:
        with self.lock:
            sessions = self._load_locked()
            sessions.sort(key=lambda s: float(s.get('updatedAt') or 0), reverse=True)
            return sessions[:_MAX_SESSIONS]

    def upsert_session(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise Attention('会话数据格式无效。')
        sid = body.get('id')
        if not isinstance(sid, str) or not _ID_RE.fullmatch(sid):
            raise Attention('会话 ID 格式无效。')
        now_ms = int(time.time() * 1000)
        messages = body.get('messages')
        if not isinstance(messages, list):
            messages = []
        clean_messages = []
        for item in messages[-_MAX_MESSAGES:]:
            if not isinstance(item, dict):
                continue
            role = item.get('role')
            if role not in {'user', 'assistant', 'system'}:
                continue
            msg = {
                'id': str(item.get('id') or f'm_{len(clean_messages)}'),
                'role': role,
                'content': str(item.get('content') or ''),
            }
            if isinstance(item.get('reasoning'), str) and item['reasoning']:
                msg['reasoning'] = item['reasoning']
            if isinstance(item.get('images'), list) and item['images']:
                # Keep up to 4 bounded data-URL image attachments per message
                imgs = [str(u) for u in item['images'][:4] if isinstance(u, str) and u.startswith('data:image/') and len(u) <= 4 * 1024 * 1024]
                if imgs:
                    msg['images'] = imgs
            if isinstance(item.get('metrics'), dict):
                msg['metrics'] = item['metrics']
            if isinstance(item.get('timestamp'), (int, float)):
                msg['timestamp'] = item['timestamp']
            clean_messages.append(msg)

        raw_settings = body.get('settings') if isinstance(body.get('settings'), dict) else {}
        clean_settings = {}
        if isinstance(raw_settings.get('temperature'), (int, float)):
            clean_settings['temperature'] = max(0.0, min(float(raw_settings['temperature']), 2.0))
        if isinstance(raw_settings.get('maxTokens'), int):
            clean_settings['maxTokens'] = max(64, min(raw_settings['maxTokens'], 16384))
        if isinstance(raw_settings.get('enableThinking'), bool):
            clean_settings['enableThinking'] = raw_settings['enableThinking']

        record = {
            'id': sid,
            'title': str(body.get('title') or '新对话')[:120],
            'serviceId': str(body.get('serviceId') or '')[:120],
            'systemPrompt': str(body.get('systemPrompt') or '')[:8000],
            'settings': clean_settings,
            'messages': clean_messages,
            'createdAt': int(body.get('createdAt') or now_ms),
            'updatedAt': int(body.get('updatedAt') or now_ms),
        }
        with self.lock:
            sessions = [s for s in self._load_locked() if s.get('id') != sid]
            sessions.insert(0, record)
            self._save_locked(sessions)
        return record

    def delete_session(self, sid: str) -> bool:
        if not isinstance(sid, str) or not _ID_RE.fullmatch(sid):
            raise Attention('会话 ID 格式无效。')
        with self.lock:
            sessions = self._load_locked()
            remaining = [s for s in sessions if s.get('id') != sid]
            removed = len(remaining) != len(sessions)
            if removed:
                self._save_locked(remaining)
        return removed


def register(app, ctx):
    store = ChatSessionStore(Path(ctx.config.get('workbench_root', ctx.root)))

    async def list_sessions(request):
        sessions = await asyncio.to_thread(store.list_sessions)
        return web.json_response({'sessions': sessions})

    async def upsert_session(request):
        body = await request.json()
        saved = await asyncio.to_thread(store.upsert_session, body)
        return web.json_response({'session': saved})

    async def delete_session(request):
        sid = request.match_info.get('session_id', '')
        removed = await asyncio.to_thread(store.delete_session, sid)
        return web.json_response({'deleted': removed, 'id': sid})

    app.router.add_get('/api/chat/sessions', list_sessions)
    app.router.add_post('/api/chat/sessions', upsert_session)
    app.router.add_delete('/api/chat/sessions/{session_id}', delete_session)
