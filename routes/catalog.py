"""Model catalog inspection and custom Hugging Face / ModelScope model management routes."""
import asyncio

from aiohttp import web

from gateway import Attention
import deployment_planner
import engines
import hf_hub
import model_catalog


def _pick_local_gguf_win32(title: str) -> str:
    import ctypes
    from ctypes import wintypes

    class OPENFILENAMEW(ctypes.Structure):
        _fields_ = [
            ('lStructSize', wintypes.DWORD),
            ('hwndOwner', wintypes.HWND),
            ('hInstance', wintypes.HINSTANCE),
            ('lpstrFilter', wintypes.LPCWSTR),
            ('lpstrCustomFilter', wintypes.LPWSTR),
            ('nMaxCustFilter', wintypes.DWORD),
            ('nFilterIndex', wintypes.DWORD),
            ('lpstrFile', wintypes.LPWSTR),
            ('nMaxFile', wintypes.DWORD),
            ('lpstrFileTitle', wintypes.LPWSTR),
            ('nMaxFileTitle', wintypes.DWORD),
            ('lpstrInitialDir', wintypes.LPCWSTR),
            ('lpstrTitle', wintypes.LPCWSTR),
            ('Flags', wintypes.DWORD),
            ('nFileOffset', wintypes.WORD),
            ('nFileExtension', wintypes.WORD),
            ('lpstrDefExt', wintypes.LPCWSTR),
            ('lCustData', wintypes.LPARAM),
            ('lpfnHook', ctypes.c_void_p),
            ('lpTemplateName', wintypes.LPCWSTR),
            ('pvReserved', ctypes.c_void_p),
            ('dwReserved', wintypes.DWORD),
            ('FlagsEx', wintypes.DWORD),
        ]

    buf = ctypes.create_unicode_buffer(32768)
    ofn = OPENFILENAMEW()
    ofn.lStructSize = ctypes.sizeof(OPENFILENAMEW)
    ofn.lpstrFilter = 'GGUF 模型文件 (*.gguf)\0*.gguf\0所有文件 (*.*)\0*.*\0\0'
    ofn.lpstrFile = ctypes.cast(buf, wintypes.LPWSTR)
    ofn.nMaxFile = len(buf)
    ofn.lpstrTitle = str(title or '选择本地 GGUF 模型文件')
    # OFN_PATHMUSTEXIST (0x800) | OFN_FILEMUSTEXIST (0x1000) | OFN_NOCHANGEDIR (0x8)
    ofn.Flags = 0x00001808
    comdlg32 = ctypes.WinDLL('comdlg32', use_last_error=True)
    comdlg32.GetOpenFileNameW.argtypes = [ctypes.POINTER(OPENFILENAMEW)]
    comdlg32.GetOpenFileNameW.restype = wintypes.BOOL
    if comdlg32.GetOpenFileNameW(ctypes.byref(ofn)):
        return str(buf.value or '').strip()
    return ''


def _pick_local_gguf_sync(title: str = '选择本地 GGUF 模型文件') -> str:
    import os
    if os.name == 'nt':
        try:
            return _pick_local_gguf_win32(title)
        except Exception:
            pass
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise Attention(f'当前环境不支持系统文件选择器，请手动粘贴路径：{exc}') from exc
    root = None
    try:
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes('-topmost', True)
        except Exception:
            pass
        chosen = filedialog.askopenfilename(
            title=title or '选择本地 GGUF 模型文件',
            filetypes=[('GGUF 模型文件', '*.gguf'), ('所有文件', '*.*')],
        )
        return str(chosen or '').strip()
    except Exception as exc:
        raise Attention(f'无法打开系统文件选择框，请直接粘贴 .gguf 文件路径：{exc}') from exc
    finally:
        if root is not None:
            try:
                root.destroy()
            except Exception:
                pass


def register(app, ctx):
    async def hf_inspect(request):
        body = await request.json()
        repo = body.get('repo', '')
        mirror = body.get('mirror', 'auto')
        if mirror not in {'auto', 'mirror', 'official'}:
            mirror = 'auto'
        result = await asyncio.to_thread(hf_hub.inspect_hf_url, repo, mirror, None, ctx.config)
        return web.json_response(result)

    async def custom_model_add(request):
        body = await request.json()
        with ctx.manager.lock:
            if ctx.manager.blocks({'catalog'}):
                raise Attention('工作台正在执行全局任务，请稍后添加模型。')
            added = hf_hub.add_custom_model(ctx.config, body)
            pub = model_catalog.public(ctx.config)
        ctx.broadcast('state')
        return web.json_response({'model': added, 'catalog': pub})

    async def local_gguf_add(request):
        body = await request.json()
        with ctx.manager.lock:
            if ctx.manager.blocks({'catalog'}):
                raise Attention('工作台正在执行全局任务，请稍后添加模型。')
            added = await asyncio.to_thread(hf_hub.add_local_gguf_model, ctx.config, body)
            pub = model_catalog.public(ctx.config)
        ctx.broadcast('state')
        return web.json_response({'model': added, 'catalog': pub})

    async def local_gguf_pick(request):
        try:
            body = await request.json()
        except Exception:
            body = {}
        title = str((body or {}).get('title') or '选择本地 GGUF 模型文件').strip()
        chosen = await asyncio.to_thread(_pick_local_gguf_sync, title)
        return web.json_response({'path': chosen, 'cancelled': not bool(chosen)})

    async def custom_model_delete(request):
        body = await request.json()
        with ctx.manager.lock:
            if ctx.manager.blocks({'global'}):
                raise Attention('全局任务执行中，请稍后移除模型。')
            removed = hf_hub.remove_custom_model(ctx.config, body.get('id'))
            pub = model_catalog.public(ctx.config)
        ctx.broadcast('state')
        return web.json_response({**removed, 'catalog': pub})

    async def deploy_plan(request):
        body = await request.json()
        if not isinstance(body, dict):
            raise Attention('请求格式有误。')
        catalog_pub = model_catalog.public(ctx.config)
        local_snap = await ctx.refresh_local(force=False)
        release_snap = ctx.delivery.snapshot()
        inspected = body.get('inspected') if isinstance(body.get('inspected'), dict) else None
        model_id = body.get('model') if isinstance(body.get('model'), str) else None
        req_ctx = body.get('context') if type(body.get('context')) is int and body.get('context') >= 1024 else None

        files = inspected.get('files') if inspected and isinstance(inspected.get('files'), list) else None
        arch_spec = inspected.get('arch') if inspected and isinstance(inspected.get('arch'), dict) else None
        model_info = None
        if not files and model_id:
            model_info = next((m for m in catalog_pub.get('models', []) if m.get('id') == model_id), None)
            if model_info and not arch_spec:
                arch_spec = deployment_planner.extract_architecture_spec(
                    params_b=model_info.get('params') or 7.0,
                    name_hint=f"{model_info.get('name', '')} {model_info.get('family', '')}",
                )

        result = deployment_planner.plan_deployment(
            files=files,
            model_info=model_info,
            arch_spec=arch_spec,
            providers_catalog=catalog_pub.get('providers', []),
            platform_snapshots=ctx.compute.platforms,
            local_snapshot=local_snap,
            ssh_machines=release_snap.get('machines', []),
            requested_context=req_ctx,
        )
        return web.json_response(result)

    async def engines_list(request):
        return web.json_response({'engines': engines.list_engines()})

    app.router.add_get('/api/engines', engines_list)
    app.router.add_post('/api/hf/inspect', hf_inspect)
    app.router.add_post('/api/deploy/plan', deploy_plan)
    app.router.add_post('/api/models/custom', custom_model_add)
    app.router.add_post('/api/models/local-gguf', local_gguf_add)
    app.router.add_post('/api/models/pick-local-gguf', local_gguf_pick)
    app.router.add_post('/api/models/custom/delete', custom_model_delete)
