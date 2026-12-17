"""
轻量 Web 演示台：一个输入框 + 实时轨迹，只用标准库（不引入 Web 框架）。

启动：
    python service/app.py            # http://127.0.0.1:8000
    python service/app.py --port 8123

接口：
    GET  /                   页面
    GET  /api/health         配置状态（是否配了 Key、搜索后端、本地年报语料）
    POST /api/chat           {question, max_steps, mock} → {job_id}
    GET  /api/chat/<job_id>  SSE 事件流：start / tool_start / step / final / error

为什么用 SSE 而不是等一个完整 JSON：现场演示时「看着它一步步搜、一步步读」
和最后蹦出一个答案是完全不同的观感。agent.loop.run_agent 的 emit 回调
正好就是事件源，这里只是把它接到 HTTP 上。
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.llm import LLMConfigError, get_model  # noqa: E402
from agent.loop import run_agent  # noqa: E402
from agent.mock_llm import ScriptedLLM  # noqa: E402
from tools import local_kb  # noqa: E402
from tools.registry import FunctionCallProvider  # noqa: E402
from tools.web_search import _PROVIDER_LABEL, provider_chain  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
JOBS: dict[str, queue.Queue] = {}
JOBS_LOCK = threading.Lock()


def _run_job(job_id: str, payload: dict) -> None:
    q = JOBS[job_id]
    try:
        provider = FunctionCallProvider()
        llm = None
        if payload.get("mock"):
            provider.name = "mock"
            llm = ScriptedLLM(payload["question"])
        run_agent(
            payload["question"],
            provider,
            max_steps=max(1, min(int(payload.get("max_steps") or 8), 15)),
            emit=q.put,
            llm=llm,
        )
    except LLMConfigError as e:
        q.put({"type": "error", "message": str(e)})
    except Exception as e:  # 模型网络错误等：把原因送到前端，而不是只打日志
        q.put({"type": "error", "message": f"{type(e).__name__}: {e}"})


def health() -> dict:
    chain = provider_chain()
    return {
        "llm_configured": bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")),
        "model": get_model(),
        "search_backend": _PROVIDER_LABEL.get(chain[0], chain[0]),
        "search_chain": chain,
        "kb": local_kb.corpus_summary(),
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "WebAgent/1.0"

    def log_message(self, fmt: str, *args) -> None:
        if self.path.startswith("/api/chat") and self.command == "POST":
            sys.stderr.write("[http] " + fmt % args + "\n")

    # ------------------------------------------------------------ helpers
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        ctype = "text/html; charset=utf-8" if path.suffix == ".html" else "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------ GET
    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send_file(STATIC_DIR / "index.html")
        if path == "/api/health":
            return self._send_json(health())
        if path.startswith("/api/chat/"):
            job_id = path.rsplit("/", 1)[-1]
            if job_id not in JOBS:
                return self._send_json({"error": "任务不存在或已过期"}, 404)
            return self._stream(job_id)
        self.send_error(404)

    def _stream(self, job_id: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        q = JOBS[job_id]
        try:
            while True:
                try:
                    event = q.get(timeout=15)
                except queue.Empty:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    continue
                self.wfile.write(f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()
                if event.get("type") in ("final", "error"):
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with JOBS_LOCK:
                JOBS.pop(job_id, None)

    # ------------------------------------------------------------ POST
    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/api/chat":
            return self._send_json({"error": "not found"}, 404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(length, 64 * 1024)) if length else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, UnicodeDecodeError):
            return self._send_json({"error": "请求体不是合法 JSON"}, 400)

        question = str(payload.get("question") or "").strip()
        if not question:
            return self._send_json({"error": "question 不能为空"}, 400)
        if len(question) > 2000:
            return self._send_json({"error": "问题太长（上限 2000 字）"}, 400)
        payload["question"] = question

        job_id = uuid.uuid4().hex[:12]
        with JOBS_LOCK:
            JOBS[job_id] = queue.Queue()
        threading.Thread(target=_run_job, args=(job_id, payload), daemon=True).start()
        return self._send_json({"job_id": job_id})


def main() -> int:
    parser = argparse.ArgumentParser(description="联网调研 Agent · Web 演示台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    info = health()
    print(f"联网调研 Agent 演示台：http://{args.host}:{args.port}")
    print(f"  LLM：{'已配置 ' + info['model'] if info['llm_configured'] else '未配置 Key（页面上可切到 mock 演示模式）'}")
    print(f"  搜索：{' → '.join(info['search_chain'])}")
    print(f"  年报：{info['kb']}")
    print("  Ctrl+C 退出")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
