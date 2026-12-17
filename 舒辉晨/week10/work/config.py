"""配置加载：环境变量 + 可选 .env 文件。

大模型接口采用 OpenAI 兼容协议，任何兼容服务（DeepSeek / OpenAI / vLLM / 通义等）均可，
只需修改 LLM_BASE_URL 与 LLM_MODEL。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent / ".env"


def load_env_file(path: Path = ENV_FILE) -> None:
    """读取 .env（KEY=VALUE），不覆盖已存在的环境变量。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _first_env(*names: str) -> str:
    for name in names:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    timeout: float
    extra_headers: dict

    @property
    def display_url(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"


def get_llm_config() -> LLMConfig | None:
    """没有配置 Key 时返回 None。"""
    load_env_file()
    api_key = _first_env("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY")
    if not api_key:
        return None

    base_url = _first_env("LLM_BASE_URL", "OPENAI_BASE_URL") or "https://api.deepseek.com/v1"
    model = _first_env("LLM_MODEL") or "deepseek-chat"

    try:
        timeout = float(_first_env("LLM_TIMEOUT") or "90")
    except ValueError:
        timeout = 90.0

    extra_headers = {}
    raw_headers = _first_env("LLM_EXTRA_HEADERS")
    if raw_headers:
        try:
            parsed = json.loads(raw_headers)
            if isinstance(parsed, dict):
                extra_headers = {str(k): str(v) for k, v in parsed.items()}
        except json.JSONDecodeError:
            pass  # 非法 JSON 忽略，避免启动失败

    return LLMConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        timeout=timeout,
        extra_headers=extra_headers,
    )
