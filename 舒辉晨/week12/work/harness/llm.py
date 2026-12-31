"""Ollama 客户端：只走本机 /api/chat（支持 tools 与 thinking），不引入 openai SDK。"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import requests

from .config import DEFAULT_MODEL, NUM_CTX, OLLAMA_HOST


class OllamaError(RuntimeError):
    pass


@dataclass
class Reply:
    content: str = ""
    thinking: str = ""
    tool_calls: list[dict] = field(default_factory=list)   # [{"name": str, "arguments": dict}]
    prompt_tokens: int | None = None                       # 实测：Ollama 的 prompt_eval_count
    completion_tokens: int | None = None
    duration_ms: int = 0


def _normalize_calls(raw: list | None) -> list[dict]:
    calls = []
    for c in raw or []:
        fn = c.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                args = {}
        calls.append({"name": fn.get("name", ""), "arguments": args if isinstance(args, dict) else {}})
    return calls


class OllamaClient:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = OLLAMA_HOST,
        num_ctx: int = NUM_CTX,
        think: bool = False,
        timeout: int = 300,
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.think = think
        self.timeout = timeout

    # ---- 环境检查 --------------------------------------------------------
    def available_models(self) -> list[str]:
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=5)
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]
        except Exception as exc:  # noqa: BLE001
            raise OllamaError(
                f"连不上 Ollama（{self.host}）：{exc}。先确认服务在跑：ollama serve"
            ) from exc

    def ensure_model(self) -> None:
        names = self.available_models()
        if self.model not in names:
            raise OllamaError(
                f"本机没有模型 {self.model!r}。已安装：{', '.join(names) or '（无）'}。"
                f"换模型用 --model，或先 ollama pull {self.model}"
            )

    # ---- 一次请求 --------------------------------------------------------
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> Reply:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "think": self.think,
            "options": {"num_ctx": self.num_ctx, "temperature": 0.2},
        }
        if tools:
            payload["tools"] = tools
        t0 = time.perf_counter()
        try:
            r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise OllamaError(f"请求 Ollama 失败（{self.host}）：{exc}") from exc
        if r.status_code != 200:
            raise OllamaError(f"Ollama 返回 {r.status_code}：{r.text[:300]}")
        data = r.json()
        msg = data.get("message") or {}
        return Reply(
            content=msg.get("content") or "",
            thinking=msg.get("thinking") or "",
            tool_calls=_normalize_calls(msg.get("tool_calls")),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
