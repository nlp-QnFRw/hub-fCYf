"""本地 HTML 演示台；SSE 实时展示 ReAct 事件。"""
import asyncio
from contextlib import asynccontextmanager
import logging
from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time
from typing import Literal

from markdown_it import MarkdownIt
from uuid import UUID
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import ROOT, index_root
from harness.react import run
from harness import memory
from tools.tcm import search_tcm
from tools import registry


def warmup():
    try:
        from knowledge.retrieve import get_retriever
        get_retriever().search('知识库', mode='hybrid', top_k=1)
        app.state.warmup = 'ready'
    except Exception:
        app.state.warmup = 'failed'
        logging.getLogger('uvicorn.error').exception('预热失败，实际请求时将重试')


@asynccontextmanager
async def lifespan(app):
    app.state.warmup = 'off'
    if os.getenv('TCM_PRELOAD') == '1':
        app.state.warmup = 'loading'
        _POOL.submit(warmup)
    yield


app = FastAPI(lifespan=lifespan, title='岐黄 · 中医知识库 ReAct 工作台')
_BUSY = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix='tcm')


# 只解析主代理最终回答。知识库原文、工具参数和错误消息保留原样。
_MARKDOWN = MarkdownIt('commonmark', {'html': False, 'breaks': True}).enable(
    ['table', 'strikethrough']).disable('image')


def format_event(event):
    if event['type'] != 'final' or not event['result']['ok']:
        return event
    answer = event['result']['answer']
    # 以独立字段传递渲染结果，保留原始 Markdown 和代理上下文。
    return {**event, 'answer_html': _MARKDOWN.render(answer)}


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal['vector', 'bm25', 'hybrid'] = 'hybrid'
    top_k: int = Field(default=5, ge=1, le=10)
    max_steps: int = Field(default=4, ge=1, le=8)
    stream_answer: bool = False
    search_only: bool = False
    allow_subagent: bool = False
    session_id: UUID | None = None


class SessionNote(BaseModel):
    note: str = Field(max_length=1000)


@app.get('/api/sessions')
def session_list(x_workspace: UUID = Header()):
    return memory.sessions(str(x_workspace))


@app.get('/api/sessions/{sid}')
def session_detail(sid: UUID, x_workspace: UUID = Header()):
    result = memory.transcript(str(x_workspace), str(sid))
    if result is None:
        raise HTTPException(404, '会话不存在')
    return result


@app.get('/api/sessions/{sid}/turns/{turn}')
def turn_detail(sid: UUID, turn: int, x_workspace: UUID = Header()):
    record = memory.replay(str(x_workspace), str(sid), turn)
    if record is None:
        raise HTTPException(404, '未找到记录')
    direct, events = record
    return events if direct else [format_event(event) for event in events]


def edit_session(owner, sid, note):
    if not _BUSY.acquire(blocking=False):
        raise HTTPException(409, '请等待当前查询结束')
    try:
        if not memory.edit(str(owner), str(sid), note):
            raise HTTPException(404, '会话不存在')
        return {'ok': True}
    finally:
        _BUSY.release()


@app.put('/api/sessions/{sid}/note')
def update_note(sid: UUID, body: SessionNote, x_workspace: UUID = Header()):
    return edit_session(x_workspace, sid, body.note)


@app.delete('/api/sessions/{sid}')
def delete_session(sid: UUID, x_workspace: UUID = Header()):
    return edit_session(x_workspace, sid, None)


@app.get('/')
def home():
    return FileResponse(ROOT / 'service/static/index.html')


@app.get('/api/status')
def status():
    root = index_root()
    meta, error = None, None
    try:
        generation = (root / 'CURRENT').read_text(encoding='ascii').strip()
        import re
        if not re.fullmatch('[0-9a-f]{32}', generation):
            raise ValueError('索引版本指针不合法')
        meta = json.loads((root / 'generations' / generation / 'meta.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        error = str(exc)
    progress = None
    checkpoints = list((root / 'generations').glob('*/checkpoint.json'))
    if checkpoints:
        latest = max(checkpoints, key=lambda p: p.stat().st_mtime)
        if meta is None or latest.parent.name != meta['generation']:
            try:
                state = json.loads(latest.read_text(encoding='utf-8'))
                progress = dict(generation=latest.parent.name, chunks=state['chunks'],
                                records=state['processed_records'], shards=len(state['shards']),
                                updated_at=latest.stat().st_mtime)
            except (OSError, ValueError, KeyError):
                pass
    return dict(tools=registry.catalog(), warmup=getattr(app.state, "warmup", "off"),
                session_memory=True, subagent_concurrency=registry.MAX_DELEGATIONS, index_ready=meta is not None, meta=meta, error=error, build_progress=progress,
                model=os.getenv('LLM_MODEL', 'deepseek-chat'),
                llm_configured=bool(os.getenv('LLM_API_KEY') or os.getenv('DEEPSEEK_API_KEY')),
                busy=_BUSY.locked())


@app.post('/api/ask')
async def ask(body: Question, x_workspace: UUID | None = Header(default=None)):
    if body.session_id and not x_workspace:
        raise HTTPException(400, '保存会话需要工作区标识')
    owner, sid = str(x_workspace), str(body.session_id)
    captured = []
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue()

    def send(event):
        if not disconnected.is_set() and not loop.is_closed():
            loop.call_soon_threadsafe(queue.put_nowait, event)

    def stream_text(step, text):
        send(dict(type='answer_delta', step=step, text=text))

    disconnected = threading.Event()

    started = time.perf_counter()

    def publish(event):
        if body.search_only:
            event = dict(event, elapsed_ms=int((time.perf_counter() - started) * 1000))
        if body.session_id:
            captured.append(event)
            if event['type'] == 'final':
                try:
                    turn = memory.save(owner, sid, body.question, body.search_only, captured)
                    event = dict(event, saved_turn=turn)
                except Exception:
                    event = dict(event, save_error='本轮未写入本地数据库，请检查磁盘空间和权限')
        send(event)

    def worker():
        if not _BUSY.acquire(blocking=False):
            publish(dict(type='error', message='已有查询正在执行，请稍后重试。'))
            send(None)
            return
        try:
            if body.search_only:
                publish(dict(type='start', question=body.question, retrieval_mode=body.mode))
                publish(dict(type='tool_start', name='search_tcm', call_id='direct',
                             arguments=dict(query=body.question, mode=body.mode, top_k=body.top_k)))
                result = search_tcm(body.question, body.mode, body.top_k)
                publish(dict(type='tool_end', name='search_tcm', call_id='direct', result=result))
                publish(dict(type='final', result=dict(ok=result['ok'], answer=result['content'],
                             usage=dict(prompt=0, completion=0, total=0), total_ms=result['latency_ms'],
                             tool_calls=[dict(name='search_tcm', result=result)])))
            else:
                run(body.question, body.mode, body.top_k, body.max_steps, emit=publish,
                    allow_subagent=body.allow_subagent,
                    stream_text=stream_text if body.stream_answer else None,
                    memory=memory.recall(owner, sid, body.question) if body.session_id else None)
        except Exception as exc:
            publish(dict(type='error', message=f'{type(exc).__name__}: {exc}'))
        finally:
            _BUSY.release()
            send(None)

    _POOL.submit(worker)

    async def stream():
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=10)
                except asyncio.TimeoutError:
                    yield ': heartbeat\n\n'
                    continue
                if event is None:
                    break
                if not body.search_only:
                    event = format_event(event)
                yield 'data: ' + json.dumps(event, ensure_ascii=False) + '\n\n'
        finally:
            disconnected.set()

    return StreamingResponse(stream(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
