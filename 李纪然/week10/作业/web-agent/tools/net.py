"""
网络层的公共设施：连接复用、超时重试、编码探测、正文抽取、内网地址拦截。

单独一层的理由：联网工具（搜索、抓取）都要面对同一批问题——
超时怎么办、返回 GBK 怎么解码、大页面怎么截断、链接指向 127.0.0.1 要不要拦。
如果每个工具各写一遍，失败处理就会各错一遍。
"""

from __future__ import annotations

import ipaddress
import re
import socket
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

DEFAULT_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# 复用连接：搜索与抓取反复访问少数几个域名，每次重建 TCP+TLS 会让首次调用慢很多
_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": DEFAULT_UA, "Connection": "keep-alive"})


@dataclass
class HttpResult:
    ok: bool
    status: int = 0
    text: str = ""
    content_type: str = ""
    url: str = ""
    error_type: str | None = None
    error: str = ""
    latency_ms: int = 0


def _decode(raw: bytes, content_type: str, encoding: str | None = None) -> str:
    """按 显式编码 → 响应头 → 页面 meta → 常见中文编码 的顺序解码。"""
    candidates: list[str] = []
    if encoding:
        candidates.append(encoding)
    m = re.search(r"charset=([\w\-]+)", content_type or "", re.I)
    if m:
        candidates.append(m.group(1))
    m = re.search(rb'charset=["\']?([\w\-]+)', raw[:4096], re.I)
    if m:
        candidates.append(m.group(1).decode("ascii", "ignore"))
    candidates.extend(["utf-8", "gb18030"])

    seen: set[str] = set()
    for enc in candidates:
        enc = enc.strip().lower()
        if not enc or enc in seen:
            continue
        seen.add(enc)
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def request(
    method: str,
    url: str,
    *,
    params: dict | None = None,
    data: dict | None = None,
    json: dict | None = None,
    headers: dict | None = None,
    timeout: float = 10.0,
    retries: int = 1,
    max_bytes: int = 2_000_000,
    encoding: str | None = None,
) -> HttpResult:
    """
    发一个请求，把各种失败收敛成有限的几种类型。

    - timeout      ：连接或读取超时（重试后仍超时）
    - network_error：连接被拒、DNS 失败、TLS 失败、代理错误
    - http_error   ：服务器返回非 2xx（429/5xx 会重试一次，4xx 不重试）
    - 空结果不做判断：是否算「没搜到」由业务层决定（搜索空结果正常，抓取空正文是失败）
    """
    merged = {}
    if headers:
        merged.update(headers)
    started = time.perf_counter()
    last = HttpResult(ok=False)

    for attempt in range(retries + 1):
        try:
            resp = _SESSION.request(
                method,
                url,
                params=params,
                data=data,
                json=json,
                headers=merged or None,
                timeout=timeout,
                stream=True,
            )
        except requests.Timeout as e:
            last = HttpResult(ok=False, error_type="timeout", error=str(e))
        except requests.RequestException as e:
            last = HttpResult(ok=False, error_type="network_error", error=str(e))
        else:
            with resp:
                raw = b""
                try:
                    for chunk in resp.iter_content(65536):
                        raw += chunk
                        if len(raw) >= max_bytes:
                            break
                except requests.RequestException as e:
                    last = HttpResult(ok=False, error_type="network_error", error=str(e))
                    continue

                status = resp.status_code
                ctype = resp.headers.get("Content-Type", "")
                if status >= 400:
                    retryable = status in (429, 500, 502, 503, 504)
                    if retryable and attempt < retries:
                        time.sleep(0.5 * (attempt + 1))
                        continue
                    return HttpResult(
                        ok=False,
                        status=status,
                        content_type=ctype,
                        url=resp.url,
                        error_type="http_error",
                        error=f"HTTP {status}",
                        latency_ms=int((time.perf_counter() - started) * 1000),
                    )
                return HttpResult(
                    ok=True,
                    status=status,
                    text=_decode(raw, ctype, encoding),
                    content_type=ctype,
                    url=resp.url,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                )

        if attempt < retries:
            time.sleep(0.4 * (attempt + 1))

    last.latency_ms = int((time.perf_counter() - started) * 1000)
    return last


def check_public_url(url: str) -> str | None:
    """
    只允许抓公网 http/https 地址。

    模型生成的链接会来自搜索结果，理论上可能指向内网（云元数据、路由器后台、
    本机服务）。如果不拦，web_fetch 就成了一个 SSRF 入口。返回 None 表示通过。
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return "链接格式不合法"
    if parsed.scheme not in ("http", "https"):
        return "只支持 http/https 链接"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return "链接缺少主机名"
    if host in {"localhost", "localhost.localdomain", "0.0.0.0"} or host.endswith(".local"):
        return f"拒绝访问本机地址：{host}"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        return f"域名解析失败：{host}"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global or ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            return f"拒绝访问内网或保留地址：{host} → {ip}"
    return None


_DROP_TAGS = (
    "script", "style", "noscript", "template", "svg", "canvas", "iframe",
    "form", "nav", "header", "footer", "aside", "button", "select",
)


def extract_readable(html: str, max_chars: int = 6000) -> dict:
    """
    从 HTML 里取出「人读的正文」：去标签、去导航/脚本/样式，优先正文容器。

    没有用 readability/trafilatura：多一个重依赖，而且中文站点的抽取效果
    主要取决于「有没有把 script/style 去掉、有没有优先 article/main」。
    这里选 article / main / body 中文本最长的那个——有些站点 article 里只有评论，
    无脑取 article 反而会把正文丢掉。
    """
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    og = soup.find("meta", attrs={"property": "og:title"}) or soup.find("meta", attrs={"name": "title"})
    if og and og.get("content"):
        title = og["content"].strip()
    if soup.title and soup.title.string:
        title = title or soup.title.string.strip()

    for tag in soup(_DROP_TAGS):
        tag.decompose()

    best = ""
    for node in (soup.find("article"), soup.find("main"), soup.find("body"), soup):
        if node is None:
            continue
        text = node.get_text("\n", strip=True)
        if len(text) > len(best):
            best = text

    lines = [ln.strip() for ln in best.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    total = len(text)
    return {
        "title": re.sub(r"\s+", " ", title)[:200],
        "text": text[:max_chars],
        "total_chars": total,
        "truncated": total > max_chars,
    }


def clean_text(text: str) -> str:
    """折叠空白（摘要、标题这类单行文本用）。"""
    return re.sub(r"\s+", " ", (text or "")).strip()
