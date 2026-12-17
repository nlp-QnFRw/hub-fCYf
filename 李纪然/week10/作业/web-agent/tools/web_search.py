"""
联网搜索：把「搜索引擎」包装成一个对模型稳定的工具。

后端分两类，按环境变量自动选：
  · 免 Key 网页解析：Bing（HTML / RSS）、DuckDuckGo（HTML）
  · 需要 Key 的搜索 API：Tavily、Brave、Serper

默认不配任何 Key 也能用（Bing 网页版），配了 Key 则优先用 API——
API 返回的是结构化 JSON，稳定性和速度都比解析 HTML 好。

为什么要做多后端降级：
  网页版接口没有契约，改版、风控、地区限制随时会让解析结果变空。
  主后端解析出 0 条时自动换 RSS 后端，而不是把「空结果」直接甩给模型。
"""

from __future__ import annotations

import json
import os
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import parse_qs, unquote, urlparse

from bs4 import BeautifulSoup

from . import net
from .result import fail, fail_block, ok

PROVIDER_CHOICES = ("auto", "bing", "bing_rss", "duckduckgo", "tavily", "brave", "serper")

BING_SEARCH_URL = "https://www.bing.com/search"
DDG_HTML_URL = "https://html.duckduckgo.com/html/"
TAVILY_URL = "https://api.tavily.com/search"
BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
SERPER_URL = "https://google.serper.dev/search"

_DATE_PREFIX = (
    # 2026年11月13日 ·   /   3 天之前 ·   /   2026-11-13 ·
    r"^(?:\d{4}年\d{1,2}月\d{1,2}日|\d{4}-\d{1,2}-\d{1,2}|\d+\s*(?:天|小时|分钟|周|个月)之前|昨天|今天)"
    r"\s*[·\-—]\s*"
)


def _norm_item(title: str, url: str, snippet: str, date: str = "", source: str = "") -> dict | None:
    url = (url or "").strip()
    if not url.startswith(("http://", "https://")):
        return None
    title = net.clean_text(title)[:150]
    snippet = net.clean_text(snippet)
    m = re.match(_DATE_PREFIX, snippet)
    if m and not date:
        date = m.group(0).strip(" ·-—")
        snippet = snippet[m.end():]
    return {
        "title": title or url,
        "url": url,
        "snippet": snippet[:220],
        "date": net.clean_text(date)[:40],
        "source": source or (urlparse(url).hostname or ""),
    }


def _dedupe(items: list[dict], top_k: int) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for it in items:
        if it["url"] in seen:
            continue
        seen.add(it["url"])
        out.append(it)
        if len(out) >= top_k:
            break
    return out


# ---------------------------------------------------------------- 解析器（可单测）

def _parse_bing_html(html: str, top_k: int) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    items: list[dict] = []
    for li in soup.select("li.b_algo"):
        a = li.select_one("h2 a[href]") or li.select_one("a.tilk[href]")
        if not a:
            continue
        href = a.get("href") or ""
        title = a.get_text(" ", strip=True)
        cap = li.select_one(".b_caption p") or li.select_one(".b_caption .b_lineclamp2") or li.select_one("p")
        snippet = cap.get_text(" ", strip=True) if cap else ""
        date = ""
        dt = li.select_one(".news_dt")
        if dt:
            date = dt.get_text(" ", strip=True)
        it = _norm_item(title, href, snippet, date)
        if it:
            items.append(it)
    return _dedupe(items, top_k)


def _parse_bing_rss(xml_text: str, top_k: int) -> list[dict]:
    root = ET.fromstring(xml_text)
    items: list[dict] = []
    for node in root.findall(".//item"):
        it = _norm_item(
            node.findtext("title") or "",
            node.findtext("link") or "",
            node.findtext("description") or "",
            node.findtext("pubDate") or "",
        )
        if it:
            items.append(it)
    return _dedupe(items, top_k)


def _unwrap_ddg_href(href: str) -> str:
    """DuckDuckGo 的结果链接是跳转链接（//duckduckgo.com/l/?uddg=...），要拆出真实地址。"""
    if href.startswith("//"):
        href = "https:" + href
    if "duckduckgo.com/l/" in href:
        q = parse_qs(urlparse(href).query).get("uddg")
        if q:
            return unquote(q[0])
    return href


def _parse_ddg_html(html: str, top_k: int) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    items: list[dict] = []
    for res in soup.select("div.result"):
        a = res.select_one("a.result__a[href]")
        if not a:
            continue
        sn = res.select_one(".result__snippet")
        it = _norm_item(
            a.get_text(" ", strip=True),
            _unwrap_ddg_href(a.get("href") or ""),
            sn.get_text(" ", strip=True) if sn else "",
        )
        if it:
            items.append(it)
    return _dedupe(items, top_k)


# ---------------------------------------------------------------- 各后端

def _bing_html(query: str, top_k: int) -> tuple[list[dict], net.HttpResult | None]:
    r = net.request(
        "GET",
        BING_SEARCH_URL,
        params={"q": query, "count": top_k, "setlang": "zh-CN"},
        headers={"Accept": "text/html,application/xhtml+xml", "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"},
        timeout=10.0,
    )
    if not r.ok:
        return [], r
    return _parse_bing_html(r.text, top_k), r


def _bing_rss(query: str, top_k: int) -> tuple[list[dict], net.HttpResult | None]:
    r = net.request(
        "GET",
        BING_SEARCH_URL,
        params={"q": query, "format": "rss", "count": top_k},
        headers={"Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.5"},
        timeout=10.0,
    )
    if not r.ok:
        return [], r
    try:
        return _parse_bing_rss(r.text, top_k), r
    except ET.ParseError:
        return [], r


def _duckduckgo(query: str, top_k: int) -> tuple[list[dict], net.HttpResult | None]:
    r = net.request(
        "POST",
        DDG_HTML_URL,
        data={"q": query, "kl": "wt-wt"},
        headers={
            "Accept": "text/html",
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
        timeout=10.0,
    )
    if not r.ok:
        return [], r
    return _parse_ddg_html(r.text, top_k), r


def _tavily(query: str, top_k: int) -> tuple[list[dict], str | None, str]:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return [], "args_error", "未配置 TAVILY_API_KEY"
    r = net.request(
        "POST",
        TAVILY_URL,
        json={"api_key": key, "query": query, "max_results": top_k, "search_depth": "basic"},
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        timeout=15.0,
    )
    if not r.ok:
        return [], r.error_type or "network_error", r.error
    try:
        payload = json.loads(r.text)
    except json.JSONDecodeError:
        return [], "empty", "Tavily 返回的不是合法 JSON"
    items = [
        _norm_item(x.get("title") or "", x.get("url") or "", x.get("content") or "")
        for x in payload.get("results") or []
    ]
    return [x for x in items if x][:top_k], None, ""


def _brave(query: str, top_k: int) -> tuple[list[dict], str | None, str]:
    key = os.getenv("BRAVE_API_KEY", "").strip()
    if not key:
        return [], "args_error", "未配置 BRAVE_API_KEY"
    r = net.request(
        "GET",
        BRAVE_URL,
        params={"q": query, "count": top_k},
        headers={"X-Subscription-Token": key, "Accept": "application/json"},
        timeout=15.0,
    )
    if not r.ok:
        return [], r.error_type or "network_error", r.error
    try:
        payload = json.loads(r.text)
    except json.JSONDecodeError:
        return [], "empty", "Brave 返回的不是合法 JSON"
    items = [
        _norm_item(x.get("title") or "", x.get("url") or "", x.get("description") or "")
        for x in ((payload.get("web") or {}).get("results") or [])
    ]
    return [x for x in items if x][:top_k], None, ""


def _serper(query: str, top_k: int) -> tuple[list[dict], str | None, str]:
    key = os.getenv("SERPER_API_KEY", "").strip()
    if not key:
        return [], "args_error", "未配置 SERPER_API_KEY"
    r = net.request(
        "POST",
        SERPER_URL,
        json={"q": query, "num": top_k},
        headers={"X-API-KEY": key, "Content-Type": "application/json"},
        timeout=15.0,
    )
    if not r.ok:
        return [], r.error_type or "network_error", r.error
    try:
        payload = json.loads(r.text)
    except json.JSONDecodeError:
        return [], "empty", "Serper 返回的不是合法 JSON"
    items = [
        _norm_item(x.get("title") or "", x.get("link") or "", x.get("snippet") or "")
        for x in payload.get("organic") or []
    ]
    return [x for x in items if x][:top_k], None, ""


def provider_chain(provider: str | None = None) -> list[str]:
    """
    决定这次用哪些后端、按什么顺序。

    auto 的规则：配了哪个搜索 API 的 Key 就用哪个；一个都没有就用免 Key 的
    Bing 网页版，失败再降级到 Bing RSS。DuckDuckGo 在部分网络环境下连不上，
    所以不进默认链路，需要的人可以显式指定。
    """
    p = (provider or os.getenv("WEB_SEARCH_PROVIDER", "") or "auto").strip().lower()
    if p in ("", "auto"):
        if os.getenv("TAVILY_API_KEY", "").strip():
            return ["tavily"]
        if os.getenv("SERPER_API_KEY", "").strip():
            return ["serper"]
        if os.getenv("BRAVE_API_KEY", "").strip():
            return ["brave"]
        return ["bing", "bing_rss"]
    if p == "bing":
        return ["bing", "bing_rss"]
    if p not in PROVIDER_CHOICES:
        return ["bing", "bing_rss"]
    return [p]


_PROVIDER_LABEL = {
    "bing": "Bing 网页", "bing_rss": "Bing RSS", "duckduckgo": "DuckDuckGo",
    "tavily": "Tavily", "brave": "Brave", "serper": "Serper",
}


def format_items(items: list[dict], label: str) -> str:
    lines = [f"搜索结果（{label}，{len(items)} 条）："]
    for i, it in enumerate(items, 1):
        lines.append(f"{i}. {it['title']}")
        lines.append(f"   {it['url']}")
        if it.get("date"):
            lines.append(f"   日期：{it['date']}")
        if it.get("snippet"):
            lines.append(f"   摘要：{it['snippet']}")
    lines.append("提示：摘要只够判断相关性；引用原文细节或数字前，请先用 web_fetch 打开对应链接核对。")
    return "\n".join(lines)


def web_search(query: str, top_k: int = 5, provider: str | None = None) -> dict:
    """联网搜索。返回 {ok, content, error_type, latency_ms, data}。"""
    started = time.perf_counter()
    query = (query or "").strip()
    if not query:
        return fail("args_error", fail_block(
            "web_search", "query 不能为空。",
            ["传入要搜索的关键词或问句"],
        ))
    try:
        top_k = max(1, min(int(top_k or 5), 10))
    except (TypeError, ValueError):
        top_k = 5

    attempts: list[str] = []
    last_err = "empty"
    for name in provider_chain(provider):
        if name in ("bing", "bing_rss", "duckduckgo"):
            fn = {"bing": _bing_html, "bing_rss": _bing_rss, "duckduckgo": _duckduckgo}[name]
            items, http_res = fn(query, top_k)
            if http_res is not None and not http_res.ok:
                last_err = http_res.error_type or "network_error"
                attempts.append(f"{name}: {last_err}（{http_res.error[:60]}）")
                continue
        else:
            fn = {"tavily": _tavily, "brave": _brave, "serper": _serper}[name]
            items, err, detail = fn(query, top_k)
            if err:
                last_err = err
                attempts.append(f"{name}: {err}（{detail[:60]}）")
                continue

        if not items:
            last_err = "empty"
            attempts.append(f"{name}: 返回 0 条结果")
            continue

        label = _PROVIDER_LABEL.get(name, name)
        latency = int((time.perf_counter() - started) * 1000)
        return ok(format_items(items, label), data={"provider": name, "items": items}, latency_ms=latency)

    latency = int((time.perf_counter() - started) * 1000)
    return fail(
        last_err,
        fail_block(
            "web_search",
            f"搜索「{query}」没有拿到结果（尝试了 {' → '.join(provider_chain(provider))}；{'；'.join(attempts)}）。",
            [
                "把关键词换短、换通用词（如「DeepSeek 发布」而不是整句问句）",
                "去掉过于具体的限定词（年份、人名）再试一次",
                "如果连续失败，说明当前网络/搜索源不可用，请如实告诉用户查不到，不要编造",
            ],
        ),
        latency_ms=latency,
    )
