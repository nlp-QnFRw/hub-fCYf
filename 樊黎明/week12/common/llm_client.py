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
  LLM_MODEL          默认 deepseek-flash（DeepSeek 联网工具要求使用该模型）
  LLM_EXTRA_HEADERS  可选，JSON 字符串，如 '{"X-Model-Provider-Id":"deepseek"}'
  LLM_DISABLE_THINKING  设为 1 时关闭部分推理模型的思考模式（避免思考 token 吃掉 max_tokens）
  LLM_WEB_SEARCH     设为 0 时关闭 DeepSeek 服务端联网搜索，默认开启（用于「不联网」对照实验）

除了环境变量，还会读取项目根目录的 .env（存在时）。优先级：真实环境变量 > .env > 代码默认值。
"""

import json
import os
from functools import lru_cache
from pathlib import Path

from openai import OpenAI

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv() -> None:
    """
    读取项目根目录 .env 的最小实现。

    不引入第三方库：格式只需要 KEY=VALUE 这一种，十几行就够。
    关键规则是「已存在的环境变量优先」——命令行临时设置的值不能被 .env 覆盖，
    否则调试时改环境变量会莫名不生效。
    """
    path = _PROJECT_ROOT / ".env"
    if not path.exists():
        return
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export "):].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        # 空值视为未配置，方便直接留空模板
        if key and value and key not in os.environ:
            os.environ[key] = value


_load_dotenv()


class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段就暴露，而不是在调用的地方变成难懂的 401。"""


# DeepSeek 的服务端联网工具：在 tools 里声明即可，搜索与网页抓取都在服务端完成，
# 客户端不需要执行任何东西。它和本地函数工具共用一个 tools 数组，但不走 tool_calls 回填。
SERVER_TOOL_SPECS = [{"type": "deepseek_web_search"}]
SERVER_TOOL_NAMES = {"deepseek_web_search", "deepseek_read_url"}


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def web_search_enabled() -> bool:
    """联网搜索默认开启；LLM_WEB_SEARCH=0 时关闭，方便做「不联网」对照实验。"""
    return _env_flag("LLM_WEB_SEARCH", default=True)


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

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def get_model() -> str:
    # 联网工具要求 deepseek-flash（V4.1-Flash 的 API 模型名），换别的模型会 400。
    return os.getenv("LLM_MODEL", "deepseek-flash")


def message_extra(message, key: str):
    """
    读取 Chat Completions 响应里的 DeepSeek 扩展字段。

    server_tool_calls / annotations / reasoning_content 不在 OpenAI 标准 schema 里，
    SDK 会把它们收进 model_extra；再 getattr 兜底，兼容网关直接返回普通 dict 的情况。
    """
    extra = getattr(message, "model_extra", None) or {}
    if key in extra:
        return extra[key]
    return getattr(message, key, None)


def build_extra_body() -> dict:
    """
    构造请求的 extra_body。

    推理模型（如开启思考的 Qwen3 / deepseek 系列）会先输出一大段思考 token；
    max_tokens 给小了会被思考吃光、正文变空。演示场景里关掉更省时省钱。
    """
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    server_tools: bool = False,
):
    """
    单次对话调用。返回 (message, usage)。

    temperature 默认 0：这一讲要演示「同一个问题、同一条轨迹」，
    用默认温度会让演示结果在课堂上飘，学生以为是 bug。

    server_tools=True 时在 tools 里追加 DeepSeek 服务端联网工具：
    模型自己决定搜不搜，搜索在服务端完成，客户端不执行、也不回填 tool 消息。
    """
    client = get_client()
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }

    request_tools = list(tools or [])
    if server_tools:
        request_tools.extend(SERVER_TOOL_SPECS)
    if request_tools:
        # tool_choice 不能指定服务端工具名，auto 才合法；required 会被按 auto 处理。
        kwargs["tools"] = request_tools
        kwargs["tool_choice"] = "auto"

    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    resp = client.chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
