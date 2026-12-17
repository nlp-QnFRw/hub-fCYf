"""
网页抓取：把搜索结果里的一个链接，变成模型能读的正文。

搜索只给摘要，摘要可能是搜索引擎截出来的半句话——
「2025 年营收同比增长 12.3%」这种数字，模型必须看原文才敢引用。
所以「搜索」和「抓取」是两个工具、两步调用，而不是把摘要硬塞给模型。

边界：
  · 只抓公网 http/https（拦内网地址，避免变成 SSRF 入口）；
  · 单页最多读 2 MB，正文默认截到 6000 字——工具返回是进上下文的，不裁剪会挤爆窗口；
  · 不支持 PDF/图片/压缩包，遇到就明确告诉模型换一个网页来源。
"""

from __future__ import annotations

import time

from . import net
from .result import fail, fail_block, ok

SUPPORTED_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml")
MAX_CHARS_LIMIT = 20000


def _is_text_type(ctype: str) -> bool:
    ctype = (ctype or "").lower()
    if not ctype:  # 很多接口不返回 Content-Type，按 HTML 试一把
        return True
    return any(ctype.startswith(t) for t in SUPPORTED_TEXT_TYPES)


def web_fetch(url: str, max_chars: int = 6000) -> dict:
    """抓取一个网页并返回可读正文。返回 {ok, content, error_type, latency_ms, data}。"""
    started = time.perf_counter()
    url = (url or "").strip().strip("<>").strip()
    if not url:
        return fail("args_error", fail_block("web_fetch", "url 不能为空。", ["传入 web_search 返回的链接"]))
    if url.startswith("www."):
        url = "https://" + url
    if not url.startswith(("http://", "https://")):
        return fail("args_error", fail_block(
            "web_fetch", f"「{url[:80]}」不是合法链接。",
            ["只接受以 http:// 或 https:// 开头的完整链接", "如果只有标题没有链接，回到 web_search 重新搜索"],
        ))
    try:
        max_chars = max(500, min(int(max_chars or 6000), MAX_CHARS_LIMIT))
    except (TypeError, ValueError):
        max_chars = 6000

    reason = net.check_public_url(url)
    if reason:
        return fail("unsupported", fail_block(
            "web_fetch", f"无法抓取该链接：{reason}。",
            ["换一个公开网站上的链接"],
        ), latency_ms=int((time.perf_counter() - started) * 1000))

    r = net.request(
        "GET",
        url,
        headers={
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,application/json;q=0.8,*/*;q=0.5",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        },
        timeout=15.0,
        retries=1,
        max_bytes=2_000_000,
    )
    latency = int((time.perf_counter() - started) * 1000)
    if not r.ok:
        etype = r.error_type or "network_error"
        hint = {
            "timeout": "页面响应太慢，可以换一条搜索结果再试",
            "http_error": f"对方服务器返回了 {r.error}", 
            "network_error": "连接失败（证书/网络/DNS 问题）",
        }.get(etype, "网络异常")
        return fail(etype, fail_block(
            "web_fetch", f"打开 {url} 失败：{hint}。",
            ["换一个来源（web_search 的其它结果）", "如果所有来源都打不开，就让用户自己点开链接，或如实说明只拿到摘要"],
        ), latency_ms=latency)

    ctype = r.content_type or ""
    title = ""
    if _is_text_type(ctype):
        if "html" in ctype.lower() or not ctype:
            parsed = net.extract_readable(r.text, max_chars)
            title, text = parsed["title"], parsed["text"]
            total, truncated = parsed["total_chars"], parsed["truncated"]
        else:
            text = r.text.strip()
            total = len(text)
            truncated = total > max_chars
            text = text[:max_chars]
    else:
        return fail("unsupported", fail_block(
            "web_fetch",
            f"{url} 返回的是 {ctype}，不是网页正文（暂不支持 PDF / 图片 / 压缩包 / 二进制文件）。",
            ["换一个网页版的来源（新闻、公告页、百科、博客等）", "如果只有 PDF，请让用户自己打开该链接"],
        ), latency_ms=latency)

    if len(text) < 40:
        return fail("empty", fail_block(
            "web_fetch", f"打开 {url} 成功，但没读到正文（需要登录 / 靠 JavaScript 渲染 / 被反爬拦截）。",
            ["换一个来源", "如果其它来源也这样，告诉用户该页面无法直接读取"],
        ), latency_ms=latency)

    head = [f"标题：{title or '（无标题）'}", f"链接：{r.url}"]
    if truncated:
        head.append(f"正文（全文 {total} 字，仅显示前 {len(text)} 字）：")
    else:
        head.append(f"正文（{total} 字）：")
    content = "\n".join(head) + "\n" + text
    return ok(content, data={
        "url": r.url, "title": title, "total_chars": total,
        "truncated": truncated, "content_type": ctype,
    }, latency_ms=latency)
