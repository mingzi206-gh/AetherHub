"""Loopback HTTP/WebSocket reverse proxy for the owner's authenticated ComfyUI."""
import asyncio
import json
import logging
import os
from pathlib import Path
import ssl
from urllib.parse import urlsplit
from aiohttp import ClientSession,ClientTimeout,CookieJar,TCPConnector,WSMsgType,web
from yarl import URL

ROOT=Path(__file__).parent
CONFIG=ROOT/'private/connection.json'
HOP={'connection','keep-alive','proxy-authenticate','proxy-authorization','te','trailer','transfer-encoding','upgrade','host','cookie','origin','content-length'}
_ENV_PROXY_KEYS=('HTTPS_PROXY','https_proxy','HTTP_PROXY','http_proxy','ALL_PROXY','all_proxy')
_LOOPBACK_HOSTS={'127.0.0.1','localhost','::1'}
refresh_lock=asyncio.Lock()
log=logging.getLogger('comfy-bridge')

def _has_explicit_env_proxy():
    return any(bool(os.environ.get(k,'').strip()) for k in _ENV_PROXY_KEYS)

async def setup(app):
    c=json.loads(CONFIG.read_text(encoding='utf8'))
    state=json.loads(Path(c['gateway_session']).read_text(encoding='utf8'))
    app['config']=c;app['state']=state
    app['runtime']={'state_stamp':Path(c['gateway_session']).stat().st_mtime_ns}
    api_host=(urlsplit(str(state.get('api') or '')).hostname or '').strip().lower()
    is_loopback=api_host in _LOOPBACK_HOSTS
    use_proxy=(not is_loopback) and _has_explicit_env_proxy()
    connector=None
    if not is_loopback:
        ssl_ca=os.environ.get('SSL_CERT_FILE','').strip()
        if ssl_ca and Path(ssl_ca).is_file():
            connector=TCPConnector(ssl=ssl.create_default_context(cafile=ssl_ca))
    app['http']=ClientSession(cookies=state['cookies'],cookie_jar=CookieJar(unsafe=True),
                              connector=connector,trust_env=use_proxy,
                              timeout=ClientTimeout(total=None,sock_connect=15,sock_read=900),auto_decompress=False)
    yield
    await app['http'].close()

async def refresh(app):
    async with refresh_lock:
        c=app['config'];state=app['state'];entry=json.loads(Path(c['token_entry']).read_text(encoding='utf8'))
        token=entry['tokenResponse']['Data']['Result']['Token']
        async with app['http'].get(state['api']+'gateway-login',params={'token':token},allow_redirects=False) as r:
            if r.status!=204:return False
        state['cookies']={cookie.key:cookie.value for cookie in app['http'].cookie_jar}
        dest=Path(c['gateway_session']);tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(state),encoding='utf8');tmp.replace(dest)
        return True

def allowed(request):
    port=request.app['config']['local_port']
    if request.host not in {f'127.0.0.1:{port}',f'localhost:{port}'}:return False
    origin=request.headers.get('Origin')
    return not origin or origin in {f'http://127.0.0.1:{port}',f'http://localhost:{port}'}

async def forward(request):
    if not allowed(request):return web.json_response({'error':'Unexpected local host or origin'},status=403)
    if request.path=='/__bridge/workflow.json':return web.FileResponse(ROOT/'workflow-ui.json')
    c=request.app['config'];path=Path(c['gateway_session']);stamp=path.stat().st_mtime_ns
    if request.app['runtime']['state_stamp']!=stamp:
        new_state=json.loads(path.read_text(encoding='utf8'))
        request.app['state'].clear();request.app['state'].update(new_state)
        request.app['runtime']['state_stamp']=stamp
        request.app['http'].cookie_jar.clear();request.app['http'].cookie_jar.update_cookies(new_state['cookies'])
    state=request.app['state'];c=request.app['config'];session=request.app['http']
    # Jupyter's proxy decodes the captured path once before forwarding it.
    # Preserve encoded separators used by ComfyUI's saved-workflow API.
    remote_path=request.rel_url.raw_path.replace('%','%25')
    query=('?'+request.rel_url.raw_query_string) if request.rel_url.raw_query_string else ''
    target=URL(state['api']+'proxy/'+str(c['remote_port'])+remote_path+query,encoded=True)
    headers={k:v for k,v in request.headers.items() if k.lower() not in HOP}
    xsrf=next((x.value for x in session.cookie_jar if x.key=='_xsrf'),None)
    if xsrf:headers['X-XSRFToken']=xsrf
    if request.headers.get('Upgrade','').lower()=='websocket':
        try:
            upstream=await session.ws_connect(target,headers=headers,autoping=True,max_msg_size=64*1024*1024)
        except Exception as e:
            log.warning('WebSocket connection failed: %s',type(e).__name__)
            return web.json_response({'error':'GPU WebSocket unavailable'},status=502)
        downstream=web.WebSocketResponse(autoping=True,max_msg_size=64*1024*1024)
        await downstream.prepare(request)
        async def relay(source,dest):
            async for message in source:
                if message.type==WSMsgType.TEXT:await dest.send_str(message.data)
                elif message.type==WSMsgType.BINARY:await dest.send_bytes(message.data)
                elif message.type in {WSMsgType.CLOSE,WSMsgType.CLOSED,WSMsgType.ERROR}:break
        tasks=[asyncio.create_task(relay(downstream,upstream)),asyncio.create_task(relay(upstream,downstream))]
        try:
            await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in tasks:task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            await upstream.close();await downstream.close()
        return downstream
    try:
        body=await request.read()
        response=await session.request(request.method,target,headers=headers,data=body if body else None,allow_redirects=False)
        if response.status in {302,401,403}:
            response.release()
            if not await refresh(request.app):return web.json_response({'error':'GPU login expired; refresh the connection'},status=502)
            response=await session.request(request.method,target,headers=headers,data=body if body else None,allow_redirects=False)
        async with response:
            if response.status in {301,302,303,307,308}:return web.json_response({'error':'GPU proxy unavailable'},status=502)
            response_headers={k:v for k,v in response.headers.items() if k.lower() not in HOP|{'set-cookie'}}
            result=web.StreamResponse(status=response.status,headers=response_headers)
            await result.prepare(request)
            async for chunk in response.content.iter_chunked(64*1024):await result.write(chunk)
            await result.write_eof()
            return result
    except (ConnectionResetError,asyncio.CancelledError):raise
    except Exception as e:
        log.warning('GPU request failed: %s',type(e).__name__)
        return web.json_response({'error':'GPU connection failed; check the ModelScope instance'},status=502)

if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    c=json.loads(CONFIG.read_text(encoding='utf8'))
    app=web.Application(client_max_size=64*1024*1024)
    app.cleanup_ctx.append(setup);app.router.add_route('*','/{path:.*}',forward)
    web.run_app(app,host='127.0.0.1',port=c['local_port'],print=lambda value:log.info('%s',value),access_log=None)
