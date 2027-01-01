"""Token 估算：与本周课程同一口径（无真实 tokenizer 时按字数折算）。

CJK 字符按 1.39 字/token，其余字符按 2.86 字/token，结果取整并至少为 1。
页面与轨迹中所有 token 数都标 `估算`，不冒充真实 tokenizer 结果。
"""
from __future__ import annotations

import json

CJK_PER_TOKEN = 1.39
ASCII_PER_TOKEN = 2.86


def count(text: str) -> int:
    """估算一段文本的 token 数。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk / CJK_PER_TOKEN + other / ASCII_PER_TOKEN))


def count_json(value) -> int:
    """估算 JSON 序列化后的 token 数（保留中文不转义）。"""
    return count(json.dumps(value, ensure_ascii=False))
