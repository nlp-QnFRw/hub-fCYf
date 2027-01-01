"""DeepSeek API 地址拼接，兼容用户传入根地址或 /v1 地址。"""
from __future__ import annotations


def _base(base_url: str) -> str:
    return base_url.rstrip("/")


def chat_completions_url(base_url: str) -> str:
    base = _base(base_url)
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def search_url(base_url: str) -> str:
    base = _base(base_url)
    if base.endswith("/v1/tools/search"):
        return base
    if base.endswith("/v1/tools"):
        return f"{base}/search"
    if base.endswith("/v1"):
        return f"{base}/tools/search"
    return f"{base}/v1/tools/search"
