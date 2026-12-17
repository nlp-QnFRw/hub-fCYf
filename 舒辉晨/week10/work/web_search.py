"""联网搜索：360 搜索（主）+ 必应（备），带权威医学域名加权与结果缓存。

不依赖任何搜索 API Key。返回统一结构：
    {"ok": True, "engine": "360", "query": ..., "count": n,
     "results": [{"title","url","snippet","domain"}, ...]}
"""
from __future__ import annotations

import copy
import html
import re
from urllib.parse import quote_plus, urlparse

from net import http_get

# ---------------------------------------------------------------------------
# 权威来源加权：对更可信的医学/卫生机构域名提高排序；对 UGC、短视频类站点降权
# ---------------------------------------------------------------------------
AUTHORITY_BOOST = {
    "msdmanuals.cn": 3.0,
    "msdmanuals.com": 3.0,
    "who.int": 3.0,
    "nhs.uk": 3.0,
    "mayoclinic.org": 3.0,
    "medlineplus.gov": 3.0,
    "cdc.gov": 3.0,
    "nhc.gov.cn": 3.0,
    "nmpa.gov.cn": 3.0,
    "cma.org.cn": 2.5,
    "yiigle.com": 2.5,
    "dxy.com": 2.2,
    "yixue.com": 2.0,
    "youlai.cn": 2.0,
    "medlive.cn": 2.0,
    "dingxiangyuan.com": 2.0,
    "jbk.39.net": 2.0,
    "39.net": 1.5,
    "familydoctor.com.cn": 1.5,
    "drugs.dxy.cn": 2.2,
}

LOW_QUALITY_PENALTY = {
    "zhihu.com": 1.2,
    "baijiahao.baidu.com": 1.2,
    "toutiao.com": 1.2,
    "douyin.com": 1.8,
    "xiaohongshu.com": 1.8,
    "bilibili.com": 1.2,
    "wenku.so.com": 2.5,
    "sohu.com": 0.8,
    "163.com": 0.8,
    "sina.com.cn": 0.8,
    "qq.com": 0.8,
    "baike.baidu.com": 0.4,
    "douban.com": 1.0,
    "weibo.com": 1.5,
    "csdn.net": 1.0,
    "zdic.net": 3.0,
    "hanyu.baidu.com": 3.0,
}

_EXCLUDED_HOSTS = (
    "info.so.com",
    "image.so.com",
    "wenku.so.com",
    "tv.so.com",
    "tv.360kan.com",
    "hao.360.com",
    "www.so.com",
    "so.com",
    "example.com",
)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_SCRIPT_RE = re.compile(r"<script.*?</script>|<style.*?</style>", re.S | re.I)

_CACHE: dict[tuple, dict] = {}
_CACHE_LIMIT = 128


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def domain_of(url: str) -> str:
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def _is_excluded(url: str) -> bool:
    host = domain_of(url)
    if not host:
        return True
    if "so.com/link" in url:
        return True
    return any(host == h or host.endswith("." + h) for h in _EXCLUDED_HOSTS)


def _clean(fragment: str) -> str:
    """去标签 + 反转义 + 压缩空白。"""
    fragment = re.sub(r"</?em[^>]*>", "", fragment, flags=re.I)
    text = html.unescape(_TAG_RE.sub("", fragment))
    return _WS_RE.sub(" ", text).strip()


def _trim_snippet(text: str, limit: int = 180) -> str:
    text = re.sub(r"\s*(?:反馈|举报)\s*$", "", text).strip()
    if len(text) <= limit:
        return text
    head = text[:limit]
    cut = max(head.rfind(p) for p in "。！？；")
    if cut >= int(limit * 0.6):
        return head[: cut + 1]
    return head + "…"


def authority_score(domain: str) -> float:
    """域名权威分：正数为权威来源，负数为降权来源。"""
    host = (domain or "").lower().strip()
    if host.startswith("www."):
        host = host[4:]
    score = 0.0
    for suffix, boost in AUTHORITY_BOOST.items():
        if host == suffix or host.endswith("." + suffix):
            score = max(score, boost)
    for suffix, penalty in LOW_QUALITY_PENALTY.items():
        if host == suffix or host.endswith("." + suffix):
            score -= penalty
    return score


def authority_rank(results: list[dict], max_results: int = 6) -> list[dict]:
    """按「原始顺序 + 权威加权 - 低质降权」重排，并限制同域名条数。"""
    scored = []
    for idx, item in enumerate(results):
        host = item.get("domain") or domain_of(item.get("url", ""))
        score = authority_score(host)
        scored.append((idx - 1.3 * score, idx, item))

    scored.sort(key=lambda x: (x[0], x[1]))
    chosen, per_host = [], {}
    for _, _, item in scored:
        host = item.get("domain") or domain_of(item.get("url", ""))
        if per_host.get(host, 0) >= 2:  # 同一站点最多保留两条，保证多样性
            continue
        chosen.append(item)
        per_host[host] = per_host.get(host, 0) + 1
        if len(chosen) >= max_results:
            break
    return chosen


# ---------------------------------------------------------------------------
# 引擎 1：360 搜索
# ---------------------------------------------------------------------------
def parse_so_results(page: str, limit: int = 10) -> list[dict]:
    doc = _SCRIPT_RE.sub("", page)
    matches = list(re.finditer(r"<h3[^>]*>(.*?)</h3>", doc, flags=re.S))
    results, seen = [], set()

    for i, m in enumerate(matches):
        block = m.group(1)
        anchor = re.search(r'<a[^>]*?href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.S)
        if not anchor:
            continue
        href = html.unescape(anchor.group(1))
        md = re.search(r'data-mdurl="([^"]+)"', block)
        url = html.unescape(md.group(1)) if md else href
        title = _clean(anchor.group(2))
        if not title or title in {"反馈", "更多", "查看全部", "网页"}:
            continue
        if not url.startswith("http") or _is_excluded(url):
            continue

        next_start = matches[i + 1].start() if i + 1 < len(matches) else len(doc)
        tail = doc[m.end() : min(next_start, m.end() + 2600)]
        snippet = _trim_snippet(_clean(tail), 180)
        if url in seen:
            continue
        seen.add(url)
        results.append(
            {"title": title, "url": url, "snippet": snippet, "domain": domain_of(url)}
        )
        if len(results) >= limit:
            break

    # 兜底：部分版式没有 h3，直接抓带 data-mdurl 的链接
    if not results:
        for m in re.finditer(r'data-mdurl="([^"]+)"[^>]*>(.*?)</a>', doc, flags=re.S):
            url = html.unescape(m.group(1))
            title = _clean(m.group(2))
            if not title or not url.startswith("http") or _is_excluded(url) or url in seen:
                continue
            seen.add(url)
            results.append(
                {"title": title, "url": url, "snippet": "", "domain": domain_of(url)}
            )
            if len(results) >= limit:
                break
    return results


def _search_so(query: str, timeout: float = 15.0) -> list[dict]:
    url = "https://www.so.com/s?q=" + quote_plus(query)
    resp = http_get(url, timeout=timeout)
    resp.encoding = resp.apparent_encoding if not resp.encoding else resp.encoding
    if resp.status_code != 200:
        raise RuntimeError(f"360 HTTP {resp.status_code}")
    return parse_so_results(resp.text, limit=10)


# ---------------------------------------------------------------------------
# 引擎 2：必应（兜底）
# ---------------------------------------------------------------------------
def parse_bing_results(page: str, limit: int = 10) -> list[dict]:
    results, seen = [], set()
    for chunk in page.split('class="b_algo"')[1:]:
        chunk = chunk[:6000]
        m = re.search(
            r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', chunk, flags=re.S
        )
        if not m:
            continue
        url = html.unescape(m.group(1))
        title = _clean(m.group(2))
        if not url.startswith("http") or not title or _is_excluded(url) or url in seen:
            continue
        if "bing.com/search" in url or "bing.com/dict" in url:
            continue
        p = re.search(r"<p[^>]*>(.*?)</p>", chunk, flags=re.S)
        snippet = _trim_snippet(_clean(p.group(1))) if p else ""
        seen.add(url)
        results.append(
            {"title": title, "url": url, "snippet": snippet, "domain": domain_of(url)}
        )
        if len(results) >= limit:
            break
    return results


def _search_bing(query: str, timeout: float = 15.0) -> list[dict]:
    url = "https://cn.bing.com/search?q=" + quote_plus(query) + "&setlang=zh-cn&count=10"
    resp = http_get(url, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Bing HTTP {resp.status_code}")
    return parse_bing_results(resp.text, limit=10)


# ---------------------------------------------------------------------------
# 对外入口
# ---------------------------------------------------------------------------
def search(query: str, max_results: int = 6, timeout: float = 15.0) -> dict:
    """搜索并返回加权排序后的结果。失败时 ok=False 且 error 说明原因。"""
    query = " ".join(str(query).split())[:120]
    max_results = max(1, min(int(max_results or 6), 10))
    if not query:
        return {"ok": False, "query": query, "error": "搜索关键词为空", "results": []}

    key = (query, max_results)
    if key in _CACHE:
        return copy.deepcopy(_CACHE[key])

    errors = []
    for engine, fn in (("360", _search_so), ("bing", _search_bing)):
        try:
            raw = fn(query, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - 引擎失败则换下一个
            errors.append(f"{engine}: {type(exc).__name__}: {exc}")
            continue
        if raw:
            ranked = authority_rank(raw, max_results)
            payload = {
                "ok": True,
                "engine": engine,
                "query": query,
                "count": len(ranked),
                "results": ranked,
            }
            if len(_CACHE) >= _CACHE_LIMIT:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = copy.deepcopy(payload)
            return payload
        errors.append(f"{engine}: 未解析到结果")

    return {
        "ok": False,
        "query": query,
        "error": "; ".join(errors) or "未检索到结果",
        "results": [],
    }
