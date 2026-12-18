"""Mini Harness Web 服务。

设计：
- 每个浏览器会话是一个 ChatSession，持有自己的 Harness 历史和 EventLog；
- 一条用户消息启动一个后台线程跑的 run，HTTP 立即返回，前端轮询事件；
- 前端只渲染事件日志，因此刷新页面/重连也能看到完整步骤；
- 静态页面无需构建，直接由标准库 http.server 提供。
"""
from __future__ import annotations

import argparse
import json
import mimetypes
from pathlib import Path
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import config
from harness import EventLog, Harness, make_event_emitter
from runtime import build_components


WEB_DIR = Path(__file__).resolve().parent / "web"
_SESSION_PATTERN = re.compile(r"^/api/sessions/([A-Za-z0-9_-]+)$")
_MESSAGES_PATTERN = re.compile(r"^/api/sessions/([A-Za-z0-9_-]+)/messages$")


class ChatSession:
    """一个网页聊天会话。"""

    def __init__(
        self,
        session_id: str,
        llm: Any,
        registry: Any,
        *,
        mode: str,
        model: str,
        enable_web_search: bool = False,
        system_prompt: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.llm = llm
        self.registry = registry
        self.mode = mode
        self.model = model
        self.enable_web_search = enable_web_search
        self.system_prompt = system_prompt or config.SYSTEM_PROMPT
        self.harness = Harness(
            llm,
            registry,
            system_prompt=self.system_prompt,
            max_rounds=config.MAX_ROUNDS,
            enable_web_search=enable_web_search,
        )
        self.log = EventLog()
        self._lock = threading.Lock()
        self.running = False
        self.active_run_id: str | None = None
        self.last_error: str | None = None
        self.updated_at = time.time()

    def start_message(self, text: str) -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("消息不能为空")
        text = text.strip()
        if len(text) > 8000:
            raise ValueError("消息过长（最多 8000 字符）")
        with self._lock:
            if self.running:
                raise RuntimeError("这个会话上一条消息还在运行，请等待完成后再发送")
            self.running = True
            self.last_error = None
            run_id = uuid.uuid4().hex[:12]
            self.active_run_id = run_id
            self.updated_at = time.time()

        thread = threading.Thread(
            target=self._run_in_background,
            args=(text, run_id),
            name=f"harness-{self.session_id[:8]}-{run_id[:6]}",
            daemon=True,
        )
        thread.start()
        return run_id

    def _run_in_background(self, text: str, run_id: str) -> None:
        started = time.perf_counter()
        self.log.append("user.message", run_id, {"content": text})
        self.log.append(
            "run.started",
            run_id,
            {
                "message": text,
                "model": self.model,
                "mode": self.mode,
                "tools": self.registry.list_tools(),
                "web_search": self.enable_web_search,
                "key_source": config.API_KEY_SOURCE,
            },
        )
        emit = make_event_emitter(self.log, run_id)
        try:
            answer = self.harness.run(text, emit=emit, run_id=run_id)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            # @doc ** 先写 run.completed，再在 finally 里把 running 置 False；
            # 反过来会让前端看到“空闲”时漏掉最后一条完成事件。
            self.log.append(
                "run.completed",
                run_id,
                {
                    "answer": answer,
                    "elapsed_ms": elapsed_ms,
                    "rounds": self.harness.last_rounds,
                    "tool_calls": self.harness.last_tool_calls,
                },
            )
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            error = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self.last_error = error
            self.log.append(
                "run.error",
                run_id,
                {"error": error, "elapsed_ms": elapsed_ms},
            )
        finally:
            with self._lock:
                self.running = False
                self.updated_at = time.time()

    def snapshot(self, after_seq: int = 0) -> dict[str, Any]:
        with self._lock:
            running = self.running
            active_run_id = self.active_run_id
            last_error = self.last_error
            updated_at = self.updated_at
        events = [event.to_dict() for event in self.log.after(after_seq)]
        return {
            "session_id": self.session_id,
            "running": running,
            "active_run_id": active_run_id,
            "last_error": last_error,
            "updated_at": updated_at,
            "mode": self.mode,
            "model": self.model,
            "tools": self.registry.list_tools(),
            "web_search_enabled": self.enable_web_search,
            "key_source": config.API_KEY_SOURCE,
            "search_backend": config.SEARCH_BACKEND,
            "search_key_source": config.DEEPSEEK_KEY_SOURCE,
            "events": events,
        }


class SessionManager:
    def __init__(
        self,
        llm: Any,
        registry: Any,
        *,
        mode: str,
        model: str,
        enable_web_search: bool = False,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.mode = mode
        self.model = model
        self.enable_web_search = enable_web_search
        self.system_prompt = system_prompt
        self._sessions: dict[str, ChatSession] = {}
        self._lock = threading.Lock()

    def create(self) -> ChatSession:
        session_id = uuid.uuid4().hex
        session = ChatSession(
            session_id,
            self.llm,
            self.registry,
            mode=self.mode,
            model=self.model,
            enable_web_search=self.enable_web_search,
            system_prompt=self.system_prompt,
        )
        with self._lock:
            self._sessions[session_id] = session
        return session

    def get(self, session_id: str) -> ChatSession | None:
        with self._lock:
            return self._sessions.get(session_id)


@dataclass
class AppState:
    sessions: SessionManager
    mode: str
    model: str
    api_key_configured: bool
    key_source: str
    web_search_enabled: bool
    search_backend: str
    search_key_source: str
    ready: bool = True


class HarnessRequestHandler(BaseHTTPRequestHandler):
    app: AppState
    server_version = "MiniHarness/1.0"

    # ---------- 基础工具 ----------
    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("[http] " + (format % args) + "\n")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, relative: str) -> None:
        try:
            target = (WEB_DIR / relative).resolve()
            if not target.is_relative_to(WEB_DIR.resolve()) or not target.is_file():
                self._send_json(404, {"error": "文件不存在"})
                return
            body = target.read_bytes()
        except Exception as exc:
            self._send_json(500, {"error": f"读取静态文件失败: {exc}"})
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if target.suffix in {".html", ".css", ".js"}:
            content_type += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Content-Length 不合法") from exc
        if length <= 0:
            return {}
        if length > 1_000_000:
            raise ValueError("请求体过大")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("请求体不是合法 UTF-8 JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    # ---------- 路由 ----------
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path in {"/", "/index.html"}:
            self._send_file("index.html")
            return
        if path.startswith("/static/"):
            self._send_file(path[len("/static/") :])
            return
        if path == "/api/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "mode": self.app.mode,
                    "model": self.app.model,
                    "tools": self.app.sessions.registry.list_tools(),
                    "api_key_configured": self.app.api_key_configured,
                    "key_source": self.app.key_source,
                    "web_search_enabled": self.app.web_search_enabled,
                    "search_backend": self.app.search_backend,
                    "search_key_source": self.app.search_key_source,
                    "ready": self.app.ready,
                },
            )
            return

        match = _SESSION_PATTERN.match(path)
        if match:
            session = self.app.sessions.get(match.group(1))
            if session is None:
                self._send_json(404, {"error": "会话不存在"})
                return
            query = parse_qs(parsed.query)
            after_raw = (query.get("after") or ["0"])[0]
            try:
                after = max(0, int(after_raw))
            except ValueError:
                after = 0
            self._send_json(200, session.snapshot(after))
            return

        self._send_json(404, {"error": "未找到接口"})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/sessions":
            session = self.app.sessions.create()
            self._send_json(
                201,
                {
                    "session_id": session.session_id,
                    "mode": session.mode,
                    "model": session.model,
                    "tools": session.registry.list_tools(),
                    "web_search_enabled": session.enable_web_search,
                    "key_source": self.app.key_source,
                    "search_backend": self.app.search_backend,
                    "search_key_source": self.app.search_key_source,
                    "events": [],
                    "running": False,
                },
            )
            return

        match = _MESSAGES_PATTERN.match(path)
        if match:
            if not self.app.ready:
                self._send_json(
                    400,
                    {
                        "error": "未配置可用的火山方舟 API Key，无法运行真实对话。请设置 ARK_API_KEY / 完整 HSYQ_KEY，或登录 Ark CLI 后重启；也可使用 --demo 模式。"
                    },
                )
                return
            session = self.app.sessions.get(match.group(1))
            if session is None:
                self._send_json(404, {"error": "会话不存在"})
                return
            try:
                payload = self._read_json()
                message = payload.get("message")
                run_id = session.start_message(message)  # type: ignore[arg-type]
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except RuntimeError as exc:
                self._send_json(409, {"error": str(exc)})
                return
            self._send_json(202, {"session_id": session.session_id, "run_id": run_id, "running": True})
            return

        self._send_json(404, {"error": "未找到接口"})


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    demo: bool = False,
    model: str | None = None,
) -> tuple[ThreadingHTTPServer, AppState]:
    """构建服务器，便于测试时传 port=0。"""
    spec = build_components(demo, model)
    model_name = getattr(spec.llm, "model", model or config.MODEL)
    app = AppState(
        sessions=SessionManager(
            spec.llm,
            spec.registry,
            mode=spec.mode,
            model=model_name,
            enable_web_search=spec.enable_web_search,
            system_prompt=spec.system_prompt,
        ),
        mode=spec.mode,
        model=model_name,
        api_key_configured=bool(config.API_KEY),
        key_source=config.API_KEY_SOURCE,
        web_search_enabled=spec.enable_web_search,
        search_backend=config.SEARCH_BACKEND,
        search_key_source=config.DEEPSEEK_KEY_SOURCE,
        ready=True,
    )
    handler = type("BoundHarnessRequestHandler", (HarnessRequestHandler,), {"app": app})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server, app


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Harness Web 服务")
    parser.add_argument("--demo", action="store_true", help="使用离线演示 LLM 和搜索，不访问网络")
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--model", default=None, help="覆盖 ARK_MODEL")
    args = parser.parse_args()

    if not args.demo and not config.API_KEY:
        print(
            "[错误] 未找到可用的火山方舟 API Key，真实模式无法启动。\n"
            "  可设置 ARK_API_KEY / 完整 HSYQ_KEY，或先用 `arkcli auth login` 登录平台账号；\n"
            "  或先运行离线演示: python server.py --demo",
            file=sys.stderr,
        )
        sys.exit(1)

    server, app = create_http_server(args.host, args.port, demo=args.demo, model=args.model)
    host, port = server.server_address[:2]
    # server_address 对 IPv4 是 (host, port)，对 IPv6 可能是四元组。
    base_url = f"http://{host}:{port}"
    print(
        f"[Mini Harness] 模式: {app.mode}；模型: {app.model}；"
        f"内置联网: {'开' if app.web_search_enabled else '关'}；本地工具: {app.sessions.registry.list_tools()}"
    )
    if app.mode == "live":
        print(f"[Mini Harness] API Key 来源: {app.key_source or '未知'}")
        print(f"[Mini Harness] 搜索方式: {app.search_backend}；搜索 Key 来源: {app.search_key_source or '未知'}")
    print(f"[Mini Harness] Web UI: {base_url}")
    if app.mode == "demo":
        print("[Mini Harness] 当前为离线演示模式，不会访问火山方舟 API。")
    print("按 Ctrl+C 停止。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Mini Harness] 正在停止...")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
