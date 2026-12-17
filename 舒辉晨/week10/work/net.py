"""HTTP 基础封装：统一请求头、超时设置。"""
from __future__ import annotations

import requests

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


def http_get(url: str, *, params=None, timeout: float = 15.0, headers=None):
    """GET 请求，默认带浏览器 UA。异常交给调用方处理。"""
    merged = dict(DEFAULT_HEADERS)
    if headers:
        merged.update(headers)
    return requests.get(url, params=params, headers=merged, timeout=timeout)
