"""
统一的 LLM 客户端（DeepSeek flash / OpenAI 兼容协议）。

设计对齐 code/common/llm_client.py：
  1. 只依赖 OpenAI 兼容接口，base_url / api_key / model 全部走环境变量；
  2. 默认就是官方地址与 deepseek flash 模型，配好 key 即可运行；
  3. 缺 key 时抛 LLMConfigError，让错误在启动阶段就暴露，而不是变成难懂的 401。

环境变量：
  LLM_API_KEY        必填；也接受 DEEPSEEK_API_KEY 作为别名
  LLM_BASE_URL       默认 https://api.deepseek.com
  HARNESS_MODEL      模型名，默认 deepseek-v4-flash（兼容读取 LLM_MODEL）
  LLM_EXTRA_HEADERS  可选，JSON 字符串，部分网关需要的额外请求头
  LLM_DISABLE_THINKING  设为 1 时关闭推理模型的思考模式
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from openai import OpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash"


class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def get_model() -> str:
    return os.getenv("HARNESS_MODEL") or os.getenv("LLM_MODEL") or DEFAULT_MODEL


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）环境变量后重试。"
        )

    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)

    # 额外请求头用 JSON 传入而不是硬编码：不同网关的鉴权/路由头各不相同。
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def ensure_configured() -> None:
    """启动前预检：没有 key 就立刻报错，而不是在十几层调用栈之后才炸。"""
    get_client()


def _extra_body() -> dict:
    """关闭部分推理模型的思考模式，避免思考 token 吃光 max_tokens、正文变空。"""
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, timeout: float | None = None,
         model: str | None = None):
    """单次对话调用。返回 (message, usage)。

    temperature 默认 0：同一个问题、同一条轨迹，演示结果稳定。
    timeout：秒。给摘要、收尾这类附带调用设上限时传来，避免网关抖动卡住整轮。
    """
    client = get_client()
    kwargs = {
        "model": model or get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if timeout:
        kwargs["timeout"] = timeout

    extra_body = _extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    resp = client.chat.completions.create(**kwargs)

    # 网关偶发返回 200 但 choices 为空（限流 / 内容审核 / 上游抖动）。
    # 宁可抛带原文的错误，也不要让上层收到看不出原因的 NoneType 下标错误。
    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise RuntimeError(f"模型返回异常：{reason}")

    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
