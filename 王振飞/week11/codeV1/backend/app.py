import asyncio
import contextlib
import hmac
import json
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from urllib.parse import urlparse
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.cors import CORSMiddleware
from .config import Config, ROOT
from .embedding import Embedder
from .store import Store, AppError, is_uuid, uid
from .bizcode import ARTIFACT_ROOT
from .agent import run_agent, persistent_turn, validate_messages, dumps

def create_app(config=None, supplied_store=None, transport=None):
    config = config or Config()
    active, rates, tasks = set(), {}, set()

    @asynccontextmanager
    async def lifespan(app):
        store = supplied_store
        if store is None and config.memory_enabled:
            store = Store(config, Embedder(config))
            await asyncio.to_thread(store.init)
        app.state.store = store
        worker = None
        if store:
            async def index_loop():
                ticks = 0
                while True:
                    try:
                        await asyncio.to_thread(store.index_pending)
                        ticks += 1
                        if ticks % 1200 == 0:
                            await asyncio.to_thread(store.cleanup)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        pass
                    await asyncio.sleep(3)
            worker = asyncio.create_task(index_loop())
        try:
            yield
        finally:
            for task in list(tasks):
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            if worker:
                worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await worker
            if store and supplied_store is None:
                await asyncio.to_thread(store.close)

    app = FastAPI(title='寻知 Python Agent', lifespan=lifespan, docs_url=None, redoc_url=None)
    origins = ['http://127.0.0.1:5173', 'http://localhost:5173']
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=['GET','POST','PATCH','DELETE'], allow_headers=['Content-Type','Authorization'])

    @app.middleware('http')
    async def protection(request, call_next):
        path = request.url.path
        owner = request.cookies.get('seek-owner')
        new_owner = not is_uuid(owner)
        if new_owner:
            owner = uid()
        request.state.owner = owner
        try:
            if path.startswith('/api/') and path != '/api/health' and request.method != 'OPTIONS':
                actual = request.headers.get('authorization', '').encode()
                if config.access_token and not hmac.compare_digest(actual, f'Bearer {config.access_token}'.encode()):
                    raise AppError(401, '请填写正确的访问口令')
                origin = request.headers.get('origin')
                if origin and origin not in origins and urlparse(origin).netloc != request.headers.get('host'):
                    raise AppError(403, '不允许跨站请求')
                if request.headers.get('sec-fetch-site') == 'cross-site':
                    raise AppError(403, '不允许跨站请求')
            if request.method in ('POST','PATCH'):
                if not request.headers.get('content-type','').startswith('application/json'):
                    raise AppError(415, '请使用 JSON 请求')
                chunks, size = [], 0
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > 256000:
                        raise AppError(413, '请求体过大')
                    chunks.append(chunk)
                request._body = b''.join(chunks)
            response = await call_next(request)
        except AppError as e:
            response = JSONResponse({'error':e.message}, status_code=e.status)
        except Exception:
            response = JSONResponse({'error':'数据库或服务暂不可用，请稍后重试'}, status_code=500)
        if new_owner and path.startswith('/api/'):
            response.set_cookie('seek-owner', owner, httponly=True, samesite='strict', max_age=31536000)
        response.headers.update({'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Cache-Control':'no-store','Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self' http://127.0.0.1:3001 http://localhost:3001; img-src 'self' data:; frame-ancestors 'none'; base-uri 'self'"})
        return response

    @app.exception_handler(AppError)
    async def app_error(request, error):
        return JSONResponse({'error':error.message},status_code=error.status)

    async def data(request):
        try:
            value=await request.json()
            if not isinstance(value,dict):
                raise ValueError()
            return value
        except Exception:
            raise AppError(400,'JSON 格式无效') from None

    def store_of(request):
        store = request.app.state.store
        if not store:
            raise AppError(503,'未启用数据库记忆')
        return store

    @app.get('/api/health')
    async def health(request: Request):
        store = request.app.state.store
        return dict(runtime='python', configured=bool(config.api_key) or config.demo,demo=config.demo,authRequired=bool(config.access_token),model=config.model,skills=['bizcode-sql-sync'] if config.bizcode_root else [],memory=await asyncio.to_thread(store.health) if store else dict(enabled=False),limits=dict(steps=config.max_agent_steps,model=config.max_model_calls,tool=config.max_tool_calls,timeoutMs=int(config.turn_timeout*1000)))

    @app.get('/api/conversations')
    async def chats(request: Request):
        return dict(conversations=await asyncio.to_thread(store_of(request).list_chats,request.state.owner))

    @app.post('/api/conversations/import')
    async def import_chats(request: Request):
        return await asyncio.to_thread(store_of(request).import_chats,request.state.owner,(await data(request)).get('conversations'))

    @app.get('/api/conversations/{chat_id}')
    async def get_chat(chat_id:str,request:Request):
        return dict(conversation=await asyncio.to_thread(store_of(request).get_chat,request.state.owner,chat_id))

    @app.delete('/api/conversations/{chat_id}')
    async def delete_chat(chat_id:str,request:Request):
        await asyncio.to_thread(store_of(request).delete_chat,request.state.owner,chat_id)
        return dict(deleted=True)

    @app.get('/api/memories')
    async def memories(request:Request):
        return dict(memories=await asyncio.to_thread(store_of(request).list_memories,request.state.owner))

    @app.post('/api/memories')
    async def save_memory(request:Request):
        return JSONResponse(jsonable_encoder(dict(memory=await asyncio.to_thread(store_of(request).save_memory,request.state.owner,await data(request)))),status_code=201)

    @app.post('/api/memories/search')
    async def search_memories(request:Request):
        args=await data(request)
        return await asyncio.to_thread(store_of(request).search,request.state.owner,args.get('query'),args.get('limit',5))

    @app.patch('/api/memories/{memory_id}')
    async def update_memory(memory_id:str,request:Request):
        return dict(memory=await asyncio.to_thread(store_of(request).update_memory,request.state.owner,memory_id,(await data(request)).get('content')))

    @app.delete('/api/memories/{memory_id}')
    async def delete_memory(memory_id:str,request:Request):
        await asyncio.to_thread(store_of(request).delete_memory,request.state.owner,memory_id)
        return dict(deleted=True)

    @app.get('/api/bizcode/artifacts/{artifact_id}')
    async def artifact(artifact_id:str,request:Request):
        if not is_uuid(artifact_id):
            raise AppError(404,'文件不存在')
        path=ARTIFACT_ROOT / request.state.owner / f'{artifact_id}.sql'
        if not path.is_file():
            raise AppError(404,'SQL文件不存在或不属于当前用户')
        return FileResponse(path,media_type='application/sql; charset=utf-8',filename=f'bizcode-{artifact_id}.sql')

    @app.post('/api/chat')
    async def chat(request:Request):
        now=time.monotonic()
        for address in list(rates):
            if now-rates[address][0]>60:
                del rates[address]
        address=request.client.host if request.client else 'local'
        record=rates.setdefault(address,[now,0])
        record[1]+=1
        if record[1]>20:
            raise AppError(429,'请求过于频繁，请一分钟后重试')
        if len(active)>=config.max_concurrent_turns:
            raise AppError(429,'服务忙，请稍后重试')
        store=request.app.state.store
        args=await data(request)
        # Reserve capacity before the first await that can race with other requests.
        ticket=uid()
        active.add(ticket)
        try:
            turn=await asyncio.to_thread(store.begin_turn,request.state.owner,args) if store else None
            messages=validate_messages(args.get('messages')) if not store else None
        except BaseException:
            active.discard(ticket)
            raise
        queue=asyncio.Queue()
        disconnected=asyncio.Event()
        async def emit(event):
            if not disconnected.is_set():
                await queue.put(event)
        async def work():
            try:
                if turn and 'replay' in turn:
                    await emit(dict(type='done',**turn['replay'],persisted=True,replay=True))
                elif store:
                    await emit(dict(type='accepted',**{k:turn[k] for k in ('conversationId','userId','assistantId','runId')}))
                    await persistent_turn(store,request.state.owner,turn,config,emit,transport)
                else:
                    result=await run_agent(messages,config,emit,owner=request.state.owner,transport=transport)
                    await emit(dict(type='done',**result))
            except Exception:
                await emit(dict(type='error',error='服务内部异常，请稍后重试'))
            finally:
                active.discard(ticket)
                await queue.put(None)
        task=asyncio.create_task(work())
        tasks.add(task)
        task.add_done_callback(tasks.discard)
        async def stream():
            try:
                while True:
                    try:
                        event=await asyncio.wait_for(queue.get(),timeout=10)
                    except TimeoutError:
                        yield '\n'
                        continue
                    if event is None:
                        break
                    yield dumps(jsonable_encoder(event))+'\n'
            finally:
                disconnected.set()
                if not task.done():
                    task.cancel()
        return StreamingResponse(stream(),media_type='application/x-ndjson',headers={'X-Accel-Buffering':'no'})

    @app.api_route('/api/{path:path}', methods=['GET','POST','DELETE','PATCH'])
    async def missing(path:str):
        raise AppError(404,'接口不存在')

    app.mount('/',StaticFiles(directory=ROOT/'web',html=True),name='web')
    return app

app=create_app()
