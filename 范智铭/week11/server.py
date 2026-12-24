"""Mini Harness Web 服务（week11：加载每日新闻技能并观察每一步）。

设计（复用 week10）：
- 每个浏览器会话是一个 ChatSession，持有自己的 Harness 历史和 EventLog；
- 一条用户消息启动一个后台线程跑的 run，HTTP 立即返回，前端轮询事件；
- 前端只渲染事件日志，因此刷新页面/重连也能看到完整步骤；
- 静态页面无需构建，直接由标准库 http.server 提供。

本周新增：会话共享同一个 SkillRegistry（技能目录扫描结果），
snapshot / health 暴露技能公共元数据；事件里多了 skill.index / skill.match / skill.load。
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
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

import config
from harness import EventLog, Harness, SkillRegistry, make_event_emitter
from runtime import RuntimeSpec, build_components


WEB_DIR = Path(__file__).resolve().parent / "web"
_SESSION_PATTERN = re.compile(r"^/api/sessions/([A-Za-z0-9_-]+)$")
_MESSAGES_PATTERN = re.compile(r"^/api/sessions/([A-Za-z0-9_-]+)/messages$")


def _public_skills(skill_registry: SkillRegistry) -> list[dict[str, Any]]:
    return [skill.to_public_dict() for skill in skill_registry.list_skills()]


class ChatSession:
    """一个网页聊天会话。"""

    def __init__(
        self,
        session_id: str,
        llm: Any,
        registry: Any,
        skill_registry: SkillRegistry,
        *,
        mode: str,
        model: str,
        system_prompt: str | None = None,
    ) -> None:
        self.session_id = session_id
        self.llm = llm
        self.registry = registry
        self.skill_registry = skill_registry
        self.mode = mode
        self.model = model
        self.system_prompt = system_prompt or config.SYSTEM_PROMPT
        self.harness = Harness(
            llm,
            registry,
            system_prompt=self.system_prompt,
            max_rounds=config.MAX_ROUNDS,
            skill_registry=skill_registry,
            skill_auto_load=True,
            skill_auto_load_max=config.SKILL_AUTO_LOAD_MAX,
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
                "web_search": False,
                "key_source": config.API_KEY_SOURCE,
                "skills": _public_skills(self.skill_registry),
                "skill_index_chars": len(self.skill_registry.index_block()),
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
                    "skills": list(self.harness.last_skills_loaded),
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
            "skills": _public_skills(self.skill_registry),
            "skill_index_chars": len(self.skill_registry.index_block()),
            "web_search_enabled": False,
            "key_source": config.API_KEY_SOURCE,
            "search_key_source": config.DEEPSEEK_KEY_SOURCE,
            "events": events,
        }


class SessionManager:
    def __init__(
        self,
        llm: Any,
        registry: Any,
        skill_registry: SkillRegistry,
        *,
        mode: str,
        model: str,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.skill_registry = skill_registry
        self.mode = mode
        self.model = model
        self.system_prompt = system_prompt
        self._sessions: dict[str, ChatSession] = {}
        self._lock = threading.Lock()

    def create(self) -> ChatSession:
        session_id = uuid.uuid4().hex
        session = ChatSession(
            session_id,
            self.llm,
            self.registry,
            self.skill_registry,
            mode=self.mode,
            model=self.model,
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
    search_key_source: str
    warnings: list[str] = field(default_factory=list)
    web_search_enabled: bool = False
    ready: bool = True


class HarnessRequestHandler(BaseHTTPRequestHandler):
    app: AppState
    server_version = "MiniHarness/2.0"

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

    def _skill_fields(self) -> dict[str, Any]:
        registry = self.app.sessions.skill_registry
        return {
            "skills": _public_skills(registry),
            "skill_index_chars": len(registry.index_block()),
        }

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
            payload = {
                "ok": True,
                "mode": self.app.mode,
                "model": self.app.model,
                "tools": self.app.sessions.registry.list_tools(),
                "api_key_configured": self.app.api_key_configured,
                "key_source": self.app.key_source,
                "web_search_enabled": self.app.web_search_enabled,
                "search_key_source": self.app.search_key_source,
                "warnings": list(self.app.warnings),
                "ready": self.app.ready,
            }
            payload.update(self._skill_fields())
            self._send_json(200, payload)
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
            payload = {
                "session_id": session.session_id,
                "mode": session.mode,
                "model": session.model,
                "tools": session.registry.list_tools(),
                "web_search_enabled": False,
                "key_source": self.app.key_source,
                "search_key_source": self.app.search_key_source,
                "events": [],
                "running": False,
            }
            payload.update(self._skill_fields())
            self._send_json(201, payload)
            return

        match = _MESSAGES_PATTERN.match(path)
        if match:
            # 先读完请求体再判断会话是否存在：Windows 上未读完 body 就回 404，
            # 客户端（urllib）可能收到 WinError 10053 连接中止而不是 404。
            try:
                payload = self._read_json()
                message = payload.get("message")
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            if not self.app.ready:
                self._send_json(
                    400,
                    {
                        "error": "后端尚未就绪，无法运行对话。请检查模型/搜索 Key 配置后重启服务。"
                    },
                )
                return
            session = self.app.sessions.get(match.group(1))
            if session is None:
                self._send_json(404, {"error": "会话不存在"})
                return
            try:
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
    model: str | None = None,
    spec: RuntimeSpec | None = None,
) -> tuple[ThreadingHTTPServer, AppState]:
    """构建服务器，便于测试时传 port=0 与注入假 LLM 的 RuntimeSpec。"""
    explicit_spec = spec is not None
    if spec is None:
        spec = build_components(model)
    model_name = getattr(spec.llm, "model", model or config.MODEL)
    app = AppState(
        sessions=SessionManager(
            spec.llm,
            spec.registry,
            spec.skill_registry,
            mode=spec.mode,
            model=model_name,
            system_prompt=spec.system_prompt,
        ),
        mode=spec.mode,
        model=model_name,
        api_key_configured=bool(config.API_KEY) if not explicit_spec else True,
        key_source=config.API_KEY_SOURCE,
        search_key_source=config.DEEPSEEK_KEY_SOURCE,
        warnings=list(spec.warnings),
        web_search_enabled=False,
        ready=True,
    )
    handler = type("BoundHarnessRequestHandler", (HarnessRequestHandler,), {"app": app})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server, app


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Harness Web 服务（技能 + 每日新闻）")
    parser.add_argument("--host", default=config.HOST)
    parser.add_argument("--port", type=int, default=config.PORT)
    parser.add_argument("--model", default=None, help="覆盖 ARK_MODEL")
    args = parser.parse_args()

    if not config.API_KEY:
        print(
            "[错误] 未找到可用的火山方舟 API Key，无法启动真实模式。\n"
            "  可设置 ARK_API_KEY / 完整 HSYQ_KEY，或先用 `arkcli auth login` 登录平台账号。",
            file=sys.stderr,
        )
        sys.exit(1)

    server, app = create_http_server(args.host, args.port, model=args.model)
    host, port = server.server_address[:2]
    # server_address 对 IPv4 是 (host, port)，对 IPv6 可能是四元组。
    base_url = f"http://{host}:{port}"
    skills = app.sessions.skill_registry.list_skills()
    print(
        f"[Mini Harness] 模式: {app.mode}；模型: {app.model}；"
        f"本地工具: {app.sessions.registry.list_tools()}"
    )
    print(
        "[Mini Harness] 技能: "
        + ("、".join(skill.name for skill in skills) if skills else "无")
        + f"（索引 {len(app.sessions.skill_registry.index_block())} 字）"
    )
    print(f"[Mini Harness] API Key 来源: {app.key_source or '未知'}；"
          f"搜索 Key 来源: {app.search_key_source or '未知'}")
    for warning in app.warnings:
        print(f"[提示] {warning}")
    print(f"[Mini Harness] Web UI: {base_url}")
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
