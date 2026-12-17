"""本地 HTML 演示台；SSE 实时展示 ReAct 事件。"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
from queue import Queue, Empty
import threading
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from config import ROOT, index_root
from harness.react import run
from tools.tcm import search_tcm

app = FastAPI(title='岐黄 · 中医知识库 ReAct 工作台')
_BUSY = threading.Lock()
_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix='tcm')


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    mode: Literal['vector', 'bm25', 'hybrid'] = 'hybrid'
    top_k: int = Field(default=5, ge=1, le=10)
    max_steps: int = Field(default=4, ge=1, le=8)
    search_only: bool = False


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
    return dict(index_ready=meta is not None, meta=meta, error=error, build_progress=progress,
                model=os.getenv('LLM_MODEL', 'deepseek-chat'),
                llm_configured=bool(os.getenv('LLM_API_KEY') or os.getenv('DEEPSEEK_API_KEY')),
                busy=_BUSY.locked())


@app.post('/api/ask')
async def ask(body: Question):
    queue = Queue()
    disconnected = threading.Event()

    def publish(event):
        if not disconnected.is_set():
            queue.put(event)

    def worker():
        if not _BUSY.acquire(blocking=False):
            publish(dict(type='error', message='已有查询正在执行，请稍后重试。'))
            queue.put(None)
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
                run(body.question, body.mode, body.top_k, body.max_steps, emit=publish)
        except Exception as exc:
            publish(dict(type='error', message=f'{type(exc).__name__}: {exc}'))
        finally:
            _BUSY.release()
            queue.put(None)

    _POOL.submit(worker)

    async def stream():
        try:
            while True:
                try:
                    event = queue.get_nowait()
                except Empty:
                    yield ': heartbeat\n\n'
                    await asyncio.sleep(0.2)
                    continue
                if event is None:
                    break
                yield 'data: ' + json.dumps(event, ensure_ascii=False) + '\n\n'
        finally:
            disconnected.set()

    return StreamingResponse(stream(), media_type='text/event-stream',
                             headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
