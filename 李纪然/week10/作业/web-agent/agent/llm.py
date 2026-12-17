"""
统一的 LLM 客户端：只认 OpenAI 兼容接口，配置全部走环境变量。

环境变量：
  LLM_API_KEY          必填；也接受 DEEPSEEK_API_KEY 作为别名
  LLM_BASE_URL         默认 https://api.deepseek.com（任意 OpenAI 兼容网关都行）
  LLM_MODEL            默认 deepseek-v4-flash
  LLM_EXTRA_HEADERS    可选，JSON 字符串，个别网关需要的额外请求头
  LLM_DISABLE_THINKING 设为 1 时关闭思考模式（避免思考 token 吃光 max_tokens）
  LLM_TIMEOUT          单次请求超时秒数，默认 90
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段就暴露，而不是变成难懂的 401。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client():
    # 延迟导入：没有 openai 包时，--mock 与工具单测仍然能跑
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover - 取决于本机环境
        raise LLMConfigError(
            "未安装 openai 依赖，请先执行：pip install -r requirements.txt"
        ) from e

    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）环境变量后重试；"
            "想先看工具链路可以加 --mock 参数（不调用大模型，工具仍然真实联网）。"
        )

    extra_headers: dict = {}
    raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw:
        try:
            extra_headers = json.loads(raw)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    try:
        timeout = float(os.getenv("LLM_TIMEOUT", "90"))
    except ValueError:
        timeout = 90.0

    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        default_headers=extra_headers or None,
        timeout=timeout,
        max_retries=1,
    )


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def build_extra_body() -> dict:
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    """单次对话调用，返回 (message, usage)。temperature 默认 0，结果可复现。"""
    client = get_client()
    kwargs: dict = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    resp = client.chat.completions.create(**kwargs)

    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise RuntimeError(f"模型返回异常：{reason}")

    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
