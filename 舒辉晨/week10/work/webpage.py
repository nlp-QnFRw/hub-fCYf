"""网页抓取与正文抽取（仅用标准库 HTMLParser，不依赖 bs4 / lxml）。

- is_safe_url：拒绝内网/回环地址，避免被诱导访问本地服务
- extract_text：去掉脚本、样式、导航、页眉页脚等噪声，保留正文行
- fetch_page：抓取 + 解码 + 按 focus 关键词挑选相关段落 + 长度截断
"""
from __future__ import annotations

import ipaddress
import re
from html.parser import HTMLParser
from urllib.parse import urlparse

from net import http_get

MAX_FETCH_CHARS = 8000


class _TextExtractor(HTMLParser):
    SKIP_TAGS = {
        "script", "style", "noscript", "svg", "canvas", "iframe", "nav",
        "header", "footer", "aside", "form", "button", "select", "textarea",
        "template", "object", "embed",
    }
    BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table",
        "section", "article", "h1", "h2", "h3", "h4", "h5", "h6",
        "dl", "dt", "dd", "blockquote", "pre", "hr", "main", "figure",
        "figcaption", "details", "summary",
    }
    INLINE_SPACE_TAGS = {"span", "em", "strong", "b", "a", "i", "font", "label", "small", "sup", "sub"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._parts: list[str] = []
        self._last_char = ""

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = True
        elif tag in self.BLOCK_TAGS:
            self._newline()

    def handle_startendtag(self, tag, attrs):
        tag = tag.lower()
        if self._skip or tag in self.SKIP_TAGS:
            return
        if tag in self.BLOCK_TAGS:
            self._newline()

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            if self._skip:
                self._skip -= 1
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = False
        elif tag in self.BLOCK_TAGS:
            self._newline()
        elif tag in self.INLINE_SPACE_TAGS:
            # 避免 <span>Hello</span><span>world</span> 粘连；中文不受影响
            if self._last_char and self._last_char.isascii() and self._last_char.isalnum():
                self._parts.append(" ")

    def _newline(self):
        self._parts.append("\n")
        self._last_char = "\n"

    def handle_data(self, data):
        if self._in_title and not self._skip:
            self._title_parts.append(data)
            return
        if self._skip or not data:
            return
        if (
            self._parts
            and self._last_char
            and self._last_char.isascii()
            and self._last_char.isalnum()
            and data[0].isascii()
            and data[0].isalnum()
        ):
            self._parts.append(" ")
        self._parts.append(data)
        stripped = data.rstrip()
        if stripped:
            self._last_char = stripped[-1]

    def result(self) -> tuple[str, str]:
        title = re.sub(r"\s+", " ", "".join(self._title_parts)).strip()
        raw = "".join(self._parts)
        lines, seen = [], set()
        for line in raw.split("\n"):
            line = re.sub(r"[ \t\u3000\xa0]+", " ", line).strip()
            line = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", line).strip()  # 清除控制字符
            if len(line) < 4 or line in seen:
                continue
            seen.add(line)
            lines.append(line)
        return title, "\n".join(lines)


def extract_text(html_text: str) -> tuple[str, str]:
    """返回 (title, text)。"""
    parser = _TextExtractor()
    try:
        parser.feed(html_text or "")
        parser.close()
    except Exception:  # noqa: BLE001 - 畸形 HTML 尽量返回已解析部分
        pass
    return parser.result()


def is_safe_url(url: str) -> bool:
    """只允许公网 http/https 地址。"""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower().strip(".")
    if not host or "." not in host or host == "localhost":
        return False
    if host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_global
    except ValueError:
        return True  # 域名交由 DNS 解析，不在此处阻断


def _decode(resp) -> str:
    ctype = resp.headers.get("Content-Type", "")
    m = re.search(r"charset=([\w-]+)", ctype, re.I)
    declared = m.group(1).lower() if m else ""
    raw = resp.content
    candidates = []
    if declared and declared not in ("iso-8859-1", "latin-1", "latin1"):
        candidates.append(declared)
    candidates.extend(["utf-8", resp.apparent_encoding, "gb18030"])
    for enc in candidates:
        if not enc:
            continue
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="ignore")


def select_by_focus(text: str, focus: str, max_chars: int) -> tuple[str, bool]:
    """若正文超长且给了 focus，按关键词相关度挑选段落（保持原文顺序）。"""
    if len(text) <= max_chars:
        return text, False
    if not focus or not focus.strip():
        return text[:max_chars], True

    keywords = [k for k in re.split(r"[\s,，、;；/]+", focus.strip()) if len(k) >= 2]
    grams: set[str] = set()
    for word in keywords:
        if re.search(r"[\u4e00-\u9fff]", word):
            if len(word) <= 2:
                grams.add(word)
            else:
                grams.update(word[i : i + 2] for i in range(len(word) - 1))
        else:
            grams.add(word.lower())
    if not grams:
        return text[:max_chars], True

    lines = text.split("\n")
    scored = []
    for idx, line in enumerate(lines):
        low = line.lower()
        hits = sum(low.count(g) for g in grams)
        if hits:
            scored.append((hits, idx))
    if not scored:
        return text[:max_chars], True

    chosen: set[int] = set()
    total = 0
    for _, idx in sorted(scored, key=lambda x: (-x[0], x[1])):
        add = len(lines[idx]) + 1
        if chosen and total + add > max_chars:
            continue
        chosen.add(idx)
        total += add
        if total >= max_chars * 0.92:
            break
    if not chosen:
        return text[:max_chars], True
    selected = [lines[i] for i in sorted(chosen)]
    return "\n".join(selected)[:max_chars], True


def fetch_page(url: str, focus: str = "", max_chars: int = 5000, timeout: float = 15.0) -> dict:
    """抓取网页并抽取正文。focus 用于在超长页面中挑选相关段落。"""
    url = str(url or "").strip()
    if not is_safe_url(url):
        return {"ok": False, "url": url, "error": "不支持的链接（仅允许公网 http/https 地址）"}

    try:
        resp = http_get(url, timeout=timeout, headers={"Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5"})
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "url": url, "error": f"抓取失败：{type(exc).__name__}: {exc}"}

    if resp.status_code != 200:
        return {"ok": False, "url": url, "error": f"抓取失败：HTTP {resp.status_code}"}

    ctype = resp.headers.get("Content-Type", "").lower()
    if "pdf" in ctype or url.lower().endswith(".pdf"):
        return {"ok": False, "url": url, "error": "该链接是 PDF 文件，暂不支持抽取正文（可参考搜索摘要或换其他来源）"}
    if ctype and not any(k in ctype for k in ("html", "text/plain", "xml", "text")):
        return {"ok": False, "url": url, "error": f"不支持的页面类型：{ctype}"}

    html_text = _decode(resp)
    title, text = extract_text(html_text)
    if len(text) < 60:
        return {"ok": False, "url": url, "error": "未抽取到有效正文（页面可能需要浏览器渲染或存在反爬限制）"}

    # 软 404 / 已下线页面：标题或开头就是「页面不存在」之类的提示，属于无效内容
    head = (title or "") + " " + text[:200]
    if re.search(
        r"页面不存在|内容不存在|页面已失效|找不到(该|此)?页面|您(所)?访问的页面|"
        r"404\s*Not\s*Found|Page\s*Not\s*Found|该内容已被删除",
        head,
        re.I,
    ):
        return {"ok": False, "url": url, "error": "页面不存在或已下线"}

    max_chars = max(500, min(int(max_chars), MAX_FETCH_CHARS))
    selected, truncated = select_by_focus(text, focus, max_chars)
    return {
        "ok": True,
        "url": getattr(resp, "url", url),
        "requested_url": url,
        "title": title,
        "text": selected,
        "chars": len(selected),
        "page_chars": len(text),
        "truncated": truncated,
    }
