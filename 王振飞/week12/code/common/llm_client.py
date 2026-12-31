"""
统一的 LLM 客户端。

设计原则：
  1. 只依赖 OpenAI 兼容接口，base_url / api_key / model 全部走环境变量，
     这样换服务商（官方 DeepSeek、自建 vLLM、任意兼容网关）不需要改一行代码；
  2. 默认值就是官方地址，交付给学生时开箱即用；
  3. 额外请求头（部分网关需要）通过 LLM_EXTRA_HEADERS 以 JSON 注入，
     不写死在代码里，避免把私有环境信息带进交付物。

环境变量：
  LLM_API_KEY        必填。也接受 DEEPSEEK_API_KEY 作为别名，方便直接复用官方习惯
  LLM_BASE_URL       默认 https://api.deepseek.com
  LLM_MODEL          默认 deepseek-v4-flash
  LLM_EXTRA_HEADERS  可选，JSON 字符串，如 '{"X-Model-Provider-Id":"deepseek"}'
  LLM_DISABLE_THINKING  设为 1 时关闭部分推理模型的思考模式（避免思考 token 吃掉 max_tokens）
"""

import json
import os
from functools import lru_cache

from openai import OpenAI, BadRequestError
from types import SimpleNamespace


class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段就暴露，而不是在调用的地方变成难懂的 401。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）环境变量后重试。"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")

    # 额外请求头用 JSON 传入而不是硬编码：不同网关的鉴权/路由头各不相同，
    # 写死在代码里会让交付物带上私有环境信息。
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None,
                  timeout=float(os.getenv('LLM_TIMEOUT', '120')), max_retries=1)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-chat")


def build_extra_body() -> dict:
    """
    构造请求的 extra_body。

    推理模型（如开启思考的 Qwen3 / deepseek 系列）会先输出一大段思考 token；
    max_tokens 给小了会被思考吃光、正文变空。演示场景里关掉更省时省钱。
    """
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0, *, on_text=None):
    """
    单次对话调用。返回 (message, usage)。

    temperature 默认 0：这一讲要演示「同一个问题、同一条轨迹」，
    用默认温度会让演示结果在课堂上飘，学生以为是 bug。
    """
    client = get_client()
    kwargs = {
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

    if on_text is not None:
        try:
            stream = client.chat.completions.create(**kwargs, stream=True, stream_options={'include_usage': True})
        except BadRequestError as exc:
            if 'stream_options' not in str(exc):
                raise
            stream = client.chat.completions.create(**kwargs, stream=True)
        with stream:
            return read_stream(stream, on_text)

    resp = client.chat.completions.create(**kwargs)

    # 网关偶发返回 200 但 choices 为空（限流 / 内容审核 / 上游抖动）。
    # 不在这里拦，上层会收到 `'NoneType' object is not subscriptable`——
    # 一个看不出原因的 TypeError。宁可抛带原文的错误，让人知道是返回体不对。
    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise RuntimeError(f"模型返回异常：{reason}")

    return resp.choices[0].message, usage_dict(resp.usage)


def usage_dict(usage):
    return dict(prompt=getattr(usage, 'prompt_tokens', 0) or 0,
                completion=getattr(usage, 'completion_tokens', 0) or 0,
                total=getattr(usage, 'total_tokens', 0) or 0,
                details=usage.model_dump() if usage else {})


def read_stream(stream, on_text):
    """累积公开正文及按 index 分片的函数调用，忽略推理字段。"""
    text, calls = [], {}
    usage = finish = None
    for chunk in stream:
        if getattr(chunk, 'usage', None) is not None:
            usage = chunk.usage
        if not chunk.choices:
            continue
        choice = chunk.choices[0]
        finish = choice.finish_reason or finish
        delta = choice.delta
        if not delta:
            continue
        for part in delta.tool_calls or []:
            call = calls.setdefault(part.index, SimpleNamespace(
                id='', function=SimpleNamespace(name='', arguments='')))
            if part.id:
                call.id = part.id
            if part.function:
                call.function.name += part.function.name or ''
                call.function.arguments += part.function.arguments or ''
        if delta.content:
            text.append(delta.content)
            if not calls:
                on_text(delta.content)
    if finish not in ('stop', 'tool_calls') or not (text or calls):
        raise RuntimeError(f'模型流未完整返回：{finish or "连接中断"}')
    ordered = [calls[i] for i in sorted(calls)]
    if any(not c.id or not c.function.name for c in ordered):
        raise RuntimeError('模型返回的工具调用缺少 ID 或名称')
    return SimpleNamespace(content=''.join(text), tool_calls=ordered), usage_dict(usage)
