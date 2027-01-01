"""OpenAI 兼容 Chat Completions 客户端（默认对接火山引擎方舟）。

只负责 HTTP 与响应解析，不参与 Agent 的工具循环：
- 输入 messages / tools / web_search；
- 输出 LLMResponse(message, finish_reason, usage)；
- 所有网络/协议错误统一抛 LLMError；
- HTTP 429（TPM/RPM 限流）默认等待后重试：一次真实运行要连续发多轮请求，
  单分钟 token 配额很容易在第二轮撞线；等一个窗口再重发同一请求，比整轮重跑便宜。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Optional

import requests

from .urls import chat_completions_url


class LLMError(RuntimeError):
    """大模型调用失败。"""


@dataclass
class LLMResponse:
    message: dict[str, Any]
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _error_detail(response: Any) -> str:
    """尽量从错误响应里取 error.message，取不到就截断原文。"""
    try:
        data = response.json()
        if isinstance(data, dict):
            error = data.get("error")
            if isinstance(error, dict) and error.get("message"):
                return str(error["message"])
            if error:
                return str(error)
    except Exception:
        pass
    text = getattr(response, "text", "") or ""
    return text[:500] if text else "（无错误详情）"


class LLMClient:
    """OpenAI 兼容 Chat Completions 客户端；默认服务端为火山引擎方舟。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        timeout: float = 120,
        temperature: float = 0.3,
        http_post: Optional[Callable[..., Any]] = None,
        max_retries_429: int = 2,
        rate_limit_wait_seconds: float = 65.0,
        sleep: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.endpoint = chat_completions_url(base_url)
        self._http_post = http_post or requests.post
        self.max_retries_429 = max(0, int(max_retries_429))
        self.rate_limit_wait_seconds = float(rate_limit_wait_seconds)
        self._sleep = sleep or time.sleep
        self.last_retry_waits: list[float] = []

    def _rate_limit_wait(self, response: Any) -> float:
        """429 后等待秒数：优先 Retry-After，其次配置值；限制在 [1, 120] 秒。"""
        wait = self.rate_limit_wait_seconds
        try:
            headers = getattr(response, "headers", None) or {}
            raw = headers.get("Retry-After") or headers.get("retry-after")
            if raw is not None and str(raw).strip():
                wait = float(str(raw).strip())
        except (TypeError, ValueError, AttributeError):
            pass
        return max(1.0, min(120.0, wait))

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        *,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: Optional[float] = None,
        web_search: bool = False,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMError(
                "未配置火山方舟 API Key。请设置 ARK_API_KEY，或使用 Ark CLI 已登录的平台账号。"
            )
        # @doc ** 方舟 Chat API 里 tools 与 web_search_options 同时传入时，
        # 只有自定义 tools 生效；这里 fail-fast，避免以为内置搜索还在工作。
        if web_search and tools:
            # 方舟文档：tools 与 web_search_options 同时传入时只会执行自定义工具，联网搜索不生效。
            raise LLMError("web_search_options 不能和自定义 tools 同时传入")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature is None else temperature,
        }
        if tools:
            payload["tools"] = tools
        if web_search:
            payload["web_search_options"] = {}
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        self.last_retry_waits = []
        response = None
        for attempt in range(self.max_retries_429 + 1):
            try:
                response = self._http_post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                raise LLMError(f"请求 Chat Completions 失败: {type(exc).__name__}: {exc}") from exc
            if response.status_code == 429 and attempt < self.max_retries_429:
                # 限流不是请求本身有问题：等一个配额窗口后原样重发这一轮，工具结果/历史都不丢。
                wait = self._rate_limit_wait(response)
                self.last_retry_waits.append(wait)
                self._sleep(wait)
                continue
            break

        if response.status_code >= 400:
            raise LLMError(
                f"Chat Completions 返回 HTTP {response.status_code}: {_error_detail(response)}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("Chat Completions 返回的不是合法 JSON") from exc

        if not isinstance(data, dict):
            raise LLMError("Chat Completions 响应格式错误：顶层不是对象")
        if data.get("error") and not data.get("choices"):
            raise LLMError(f"Chat Completions 返回错误: {data['error']}")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMError("Chat Completions 响应缺少 choices")

        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message")
        if not isinstance(message, dict):
            raise LLMError("Chat Completions 响应缺少 choices[0].message")

        usage = data.get("usage")
        return LLMResponse(
            message=message,
            finish_reason=choice.get("finish_reason"),
            usage=usage if isinstance(usage, dict) else {},
            raw=data,
        )
