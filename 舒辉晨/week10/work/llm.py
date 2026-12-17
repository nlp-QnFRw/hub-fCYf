"""OpenAI 兼容的对话补全客户端（Chat Completions + function calling）。

只依赖 requests，不需要安装 openai SDK。
"""
from __future__ import annotations

import time

import requests

from config import LLMConfig


class LLMError(RuntimeError):
    """模型调用失败（配置、网络或接口错误）。"""


class LLMClient:
    def __init__(self, config: LLMConfig):
        self.config = config

    # ------------------------------------------------------------------ 内部
    def _headers(self) -> dict:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        headers.update(self.config.extra_headers)
        return headers

    def _post(self, payload: dict) -> dict:
        url = self.config.display_url
        last_error: Exception | None = None
        for attempt in range(2):  # 仅对 429 / 5xx / 网络抖动重试一次
            try:
                resp = requests.post(
                    url, headers=self._headers(), json=payload, timeout=self.config.timeout
                )
            except requests.Timeout as exc:
                last_error = LLMError(f"模型接口超时（>{self.config.timeout:.0f}s）：{url}")
                _ = exc
                continue
            except requests.RequestException as exc:
                last_error = LLMError(f"无法连接模型接口 {url}：{exc}")
                time.sleep(1.5)
                continue

            if resp.status_code == 429 or resp.status_code >= 500:
                detail = _safe_detail(resp)
                last_error = LLMError(f"模型接口暂时不可用 HTTP {resp.status_code}：{detail}")
                time.sleep(2.0 * (attempt + 1))
                continue

            if resp.status_code >= 400:
                detail = _safe_detail(resp)
                hint = ""
                if resp.status_code in (401, 403):
                    hint = "（请检查 LLM_API_KEY 是否正确、是否有该模型权限）"
                elif resp.status_code == 404:
                    hint = "（请检查 LLM_BASE_URL 与 LLM_MODEL 是否正确）"
                raise LLMError(f"模型接口返回 HTTP {resp.status_code}：{detail}{hint}")

            try:
                data = resp.json()
            except ValueError as exc:
                raise LLMError(f"模型接口返回了非 JSON 内容：{resp.text[:200]}") from exc
            if not data.get("choices"):
                raise LLMError(f"模型接口返回异常（无 choices）：{str(data)[:300]}")
            return data

        raise last_error or LLMError("模型调用失败")

    # ------------------------------------------------------------------ 公开
    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        max_tokens: int | None = None,
    ) -> dict:
        """返回 assistant message 字典（含 content / tool_calls），并附带 usage。"""
        payload: dict = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if max_tokens:
            payload["max_tokens"] = max_tokens

        data = self._post(payload)
        message = data["choices"][0].get("message") or {}
        # 只保留标准字段，避免把 reasoning_content 等非标准字段回传导致部分网关报错
        clean = {
            "role": "assistant",
            "content": message.get("content") or "",
        }
        if message.get("tool_calls"):
            clean["tool_calls"] = message["tool_calls"]
        clean["_usage"] = data.get("usage") or {}
        return clean


def _safe_detail(resp: requests.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)[:300]
        if err:
            return str(err)[:300]
        return str(body)[:300]
    except ValueError:
        return (resp.text or "").strip()[:300]
