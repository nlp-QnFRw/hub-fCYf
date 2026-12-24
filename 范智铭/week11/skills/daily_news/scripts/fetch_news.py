#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""每日新闻素材抓取脚本（daily_news 技能）。

职责：并发抓取 `sources.json` 里的 RSS 2.0 / Atom 源 -> 清洗归一化 -> 按
Asia/Shanghai 自然日窗口过滤 -> 跨源去重 -> 按栏目排序选出候选 -> 输出
可直接阅读的 digest（stdout）并原子写入 JSON（--out）。

设计要点（对应 references/pitfalls.md）：
- 时区固定用 timezone(timedelta(hours=8))，不依赖 tzdata / 系统时区；
- 窗口是左闭右开 [date 00:00, date+1 00:00)，边界用 >= 和 < 判断；
- pubDate 优先 email.utils.parsedate_to_datetime；Atom 用 ISO 8601；少数源
  （环球网体育）用毫秒时间戳；无时区的时间按北京时间（+08:00）处理；
- 无法解析时间的条目丢弃并计数，不猜时间；
- 单源失败（超时/HTTP 错误/XML 坏掉）只影响该源，不拖垮整次抓取；
- 去重：标题归一后完全相同，或字符 bigram Jaccard >= 阈值（默认 0.62）即
  视为同一件事；保留权重高（同权重则更早发布）的为主条，其余来源记入
  also_from；跨频道重复也在这个阶段合并；
- 选条：按栏目分组，组内 (weight 降序, published_at 降序, id 升序) 稳定排序，
  取每栏目前 --per-category 条；digest 超长时先压缩摘要、再减条数，并在末尾注明。

用法（在项目根 week11 下）：
    python -X utf8 skills/daily_news/scripts/fetch_news.py --date 2026-12-24
    python -X utf8 skills/daily_news/scripts/fetch_news.py --date 2026-12-24 --format json
退出码：0 成功；2 全部源失败（或配置/参数问题）；3 源抓取成功但窗口内 0 条。
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import html
import json
import os
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence
from urllib.parse import urljoin

import requests

# ---------------------------------------------------------------------------
# 路径与常量
# ---------------------------------------------------------------------------
# 本文件位于 week11/skills/daily_news/scripts/fetch_news.py；用自身路径推出
# 技能目录与 week11 项目根，保证由 harness（cwd=week11）或任意目录直接执行都一致。
SKILL_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SKILL_DIR.parents[1]  # week11
DEFAULT_SOURCES_PATH = SKILL_DIR / "scripts" / "sources.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs" / "news" / "raw"

TZ = timezone(timedelta(hours=8))  # 固定 UTC+08:00，不读系统时区 / tzdata
TZ_NAME = "Asia/Shanghai"
UTC_OFFSET = "+08:00"

# 栏目展示顺序（sources.json 里的 category 必须是其中之一）
CATEGORY_ORDER: tuple[str, ...] = ("国内要闻", "国际动态", "财经商业", "科技与AI", "生活与体育")

SUMMARY_MAX_CHARS = 140          # 摘要目标长度（约 120–160 字），超出加省略号
SUMMARY_MIN_DESC_CHARS = 30      # description 短于此且正文更长时，改用 content 生成摘要
DEDUPE_THRESHOLD = 0.62          # 标题 bigram Jaccard 去重阈值，可用 --dedupe-threshold 调
DIGEST_MAX_CHARS = 18000         # digest 总长硬上限（含统计头尾）；实际目标 < 18000
SUMMARY_LIMITS_FOR_BUDGET = (140, 100, 70)  # 超长时依次尝试的摘要上限
MAX_WORKERS = 8                  # 并发抓取线程数

# 用真实浏览器 UA，并标明技能名，方便源站识别；不带任何密钥
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 DailyNewsSkill/1.0"
    ),
    "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
}

STATUS_OK = "ok"
STATUS_EMPTY = "empty"
STATUS_STALE = "stale"
STATUS_ERROR = "error"


class FeedParseError(ValueError):
    """feed XML 无法解析或结构不是 RSS/Atom。"""


@dataclass
class FetchResult:
    """单个源的抓取原始结果（尚未解析）。"""

    source: dict[str, Any]
    raw: bytes | None
    http_status: int | None
    error: str | None
    elapsed_ms: int


# ---------------------------------------------------------------------------
# 日期 / 时间
# ---------------------------------------------------------------------------
def now_shanghai() -> datetime:
    """当前北京时间（固定 +08:00）。测试里可 monkeypatch 这个函数。"""
    return datetime.now(TZ)


def parse_date(raw: str) -> date:
    """严格解析 YYYY-MM-DD；不合法抛 ValueError（给 CLI 和测试复用）。"""
    text = (raw or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"日期格式应为 YYYY-MM-DD，收到：{raw!r}")
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"不是合法日期：{raw!r}（{exc}）") from exc


def resolve_target_date(raw: str | None, now: datetime | None = None) -> date:
    """--date 优先；缺省取 Asia/Shanghai 的今天（不是 UTC 今天）。"""
    if raw is None or str(raw).strip() == "":
        current = now if now is not None else now_shanghai()
        if current.tzinfo is None:
            current = current.replace(tzinfo=TZ)
        return current.astimezone(TZ).date()
    return parse_date(str(raw))


def day_window(target: date) -> tuple[datetime, datetime]:
    """返回目标日期在 Asia/Shanghai 的 [00:00, 次日 00:00) 窗口。"""
    start = datetime(target.year, target.month, target.day, tzinfo=TZ)
    return start, start + timedelta(days=1)


def format_dt(value: datetime) -> str:
    """统一成 ISO 8601 +08:00（秒精度），例如 2026-12-24T11:45:20+08:00。"""
    return value.astimezone(TZ).isoformat(timespec="seconds")


def weekday_cn(target: date) -> str:
    return "星期" + "一二三四五六日"[target.weekday()]


def parse_published(raw: str) -> datetime | None:
    """把 feed 里的时间字符串解析成 +08:00 的 aware datetime；解析失败返回 None。

    顺序：RSS 的 RFC 2822（email.utils.parsedate_to_datetime）→ ISO 8601（Atom）
    → 10/13 位纯数字时间戳（环球网体育用毫秒）。无时区的时间按 +08:00 处理。
    """
    text = (raw or "").strip()
    if not text:
        return None

    dt: datetime | None = None
    try:
        dt = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        dt = None

    if dt is None:
        iso_text = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
        try:
            dt = datetime.fromisoformat(iso_text)
        except ValueError:
            dt = None

    if dt is None and re.fullmatch(r"\d{10,13}", text):
        try:
            stamp = int(text)
            if len(text) == 13:  # 毫秒
                stamp = stamp / 1000.0
            dt = datetime.fromtimestamp(stamp, TZ)
        except (OverflowError, OSError, ValueError):
            dt = None

    if dt is None:
        return None
    if dt.tzinfo is None:  # 无时区按北京时间，不按服务器本地时区
        dt = dt.replace(tzinfo=TZ)
    return dt.astimezone(TZ)


# ---------------------------------------------------------------------------
# 数据源配置
# ---------------------------------------------------------------------------
def load_sources(path: str | Path | None = None) -> list[dict[str, Any]]:
    """读取并校验 sources.json，返回清洗后的源列表（保持文件顺序）。"""
    source_path = Path(path) if path is not None else DEFAULT_SOURCES_PATH
    try:
        raw_text = source_path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"无法读取数据源配置 {source_path}：{exc}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"sources.json 不是合法 JSON：{exc}") from exc
    if not isinstance(data, list) or not data:
        raise ValueError("sources.json 顶层必须是非空数组（每个元素一个源）")

    required = ("id", "name", "url", "category", "weight", "lang")
    seen: set[str] = set()
    sources: list[dict[str, Any]] = []
    for index, entry in enumerate(data):
        where = f"sources.json 第 {index + 1} 项"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} 必须是对象")
        missing = [key for key in required if key not in entry or str(entry[key]).strip() == ""]
        if missing:
            raise ValueError(f"{where} 缺少必填字段：{', '.join(missing)}")
        source_id = str(entry["id"]).strip()
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,40}", source_id):
            raise ValueError(f"{where} 的 id 不合法：{source_id!r}")
        if source_id in seen:
            raise ValueError(f"{where} 的 id 重复：{source_id!r}")
        seen.add(source_id)
        url = str(entry["url"]).strip()
        if not url.lower().startswith(("http://", "https://")):
            raise ValueError(f"{where}（{source_id}）的 url 必须以 http(s):// 开头")
        category = str(entry["category"]).strip()
        if category not in CATEGORY_ORDER:
            raise ValueError(
                f"{where}（{source_id}）的 category={category!r} 不在栏目表 {list(CATEGORY_ORDER)} 中"
            )
        try:
            weight = float(entry["weight"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{where}（{source_id}）的 weight 必须是数字") from exc
        sources.append(
            {
                "id": source_id,
                "name": str(entry["name"]).strip(),
                "url": url,
                "category": category,
                "weight": weight,
                "lang": str(entry["lang"]).strip() or "zh",
            }
        )
    return sources


# ---------------------------------------------------------------------------
# 抓取（并发、单源隔离）
# ---------------------------------------------------------------------------
def _short_error(value: object, limit: int = 160) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def fetch_source(source: dict[str, Any], timeout: float) -> FetchResult:
    """抓取单个源；任何网络/HTTP 异常都收敛到 FetchResult.error，不向上抛。"""
    started = time.monotonic()
    http_status: int | None = None
    try:
        response = requests.get(source["url"], headers=REQUEST_HEADERS, timeout=timeout)
        http_status = response.status_code
        if response.status_code != 200:
            return FetchResult(source, None, http_status, f"HTTP {response.status_code}", _elapsed_ms(started))
        return FetchResult(source, response.content, http_status, None, _elapsed_ms(started))
    except requests.Timeout:
        return FetchResult(source, None, http_status, f"请求超时（>{timeout:g}s）", _elapsed_ms(started))
    except requests.RequestException as exc:
        return FetchResult(source, None, http_status, f"网络错误（{type(exc).__name__}）：{_short_error(exc)}", _elapsed_ms(started))
    except Exception as exc:  # 兜底：任何意外都只让这一个源失败
        return FetchResult(source, None, http_status, f"抓取异常（{type(exc).__name__}）：{_short_error(exc)}", _elapsed_ms(started))


def _elapsed_ms(started: float) -> int:
    return max(0, int((time.monotonic() - started) * 1000))


def fetch_all(sources: Sequence[dict[str, Any]], timeout: float) -> list[FetchResult]:
    """线程池并发抓取；返回顺序与 sources 一致（便于稳定复现）。"""
    if not sources:
        return []
    workers = min(MAX_WORKERS, len(sources))

    def _one(src: dict[str, Any]) -> FetchResult:
        return fetch_source(src, timeout)

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="news-fetch") as pool:
        return list(pool.map(_one, sources))


# ---------------------------------------------------------------------------
# Feed 解析（RSS 2.0 + Atom）
# ---------------------------------------------------------------------------
def _local_name(tag: Any) -> str:
    """去掉 XML 命名空间，取小写本地名：{http://...}entry -> entry。"""
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(element: ET.Element, local_names: Sequence[str]) -> str:
    """取第一个本地名命中的子元素的全部文本（兼容 CDATA / 嵌套标签 / 命名空间）。"""
    for child in element:
        if _local_name(child.tag) in local_names:
            text = "".join(child.itertext()).strip()
            if text:
                return text
    return ""


def _atom_link(entry: ET.Element) -> str:
    """Atom 的链接在 <link rel="alternate" href="..."> 属性里。"""
    fallback = ""
    for child in entry:
        if _local_name(child.tag) != "link":
            continue
        href = (child.attrib.get("href") or "").strip()
        if not href:
            continue
        rel = (child.attrib.get("rel") or "alternate").strip().lower()
        if rel == "alternate":
            return href
        if not fallback and rel in ("", "self", "canonical"):
            fallback = href
    return fallback


def _make_entry(title: str, link: str, description: str, content: str, date_raw: str) -> dict[str, Any]:
    return {
        "title": title,
        "link": link,
        "description": description,
        "content": content,
        "published_at": parse_published(date_raw),
        "published_raw": date_raw,
    }


def _parse_rss_item(item: ET.Element) -> dict[str, Any]:
    title = _child_text(item, ("title",))
    link = _child_text(item, ("link",))
    if not link:
        # 少数 feed 的 <link> 为空，用 <guid> 兜底（必须是 http(s) URL）
        guid = _child_text(item, ("guid",))
        if guid.lower().startswith(("http://", "https://")):
            link = guid
    description = _child_text(item, ("description", "summary"))
    content = _child_text(item, ("encoded", "content"))
    date_raw = _child_text(item, ("pubdate", "date", "published", "updated"))
    return _make_entry(title, link, description, content, date_raw)


def _parse_atom_entry(entry: ET.Element) -> dict[str, Any]:
    title = _child_text(entry, ("title",))
    link = _atom_link(entry)
    if not link:
        ident = _child_text(entry, ("id",))
        if ident.lower().startswith(("http://", "https://")):
            link = ident
    description = _child_text(entry, ("summary", "description"))
    content = _child_text(entry, ("content", "encoded"))
    date_raw = _child_text(entry, ("published", "updated", "date", "pubdate"))
    return _make_entry(title, link, description, content, date_raw)


def parse_feed(raw: bytes | str) -> list[dict[str, Any]]:
    """解析 RSS 2.0 / Atom 为统一 entry 列表。

    返回的 entry 保留原始 title / description / content（后续再清洗），但
    published_at 已解析为 +08:00 的 datetime 或 None（None 表示时间不可解析）。
    合法 XML 但没有条目返回 []；XML 坏掉或结构不认识抛 FeedParseError。
    """
    if isinstance(raw, str):
        data = raw.encode("utf-8")
    elif isinstance(raw, (bytes, bytearray)):
        data = bytes(raw)
    else:
        raise FeedParseError("feed 内容必须是 bytes 或 str")
    data = data.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not data:
        raise FeedParseError("响应内容为空")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FeedParseError(f"XML 解析失败：{_short_error(exc, 120)}") from exc

    rss_items = [node for node in root.iter() if _local_name(node.tag) == "item"]
    if rss_items:
        return [_parse_rss_item(node) for node in rss_items]

    atom_entries = [node for node in root.iter() if _local_name(node.tag) == "entry"]
    if atom_entries:
        return [_parse_atom_entry(node) for node in atom_entries]

    root_name = _local_name(root.tag)
    if root_name in ("rss", "feed", "rdf"):  # 合法 feed 但当天/当前没有任何条目
        return []
    raise FeedParseError(f"无法识别的 feed 结构（根节点 <{root_name or '?'}>，既无 item 也无 entry）")


# ---------------------------------------------------------------------------
# 清洗 / 归一化
# ---------------------------------------------------------------------------
_SCRIPT_STYLE_RE = re.compile(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>")
_COMMENT_RE = re.compile(r"(?s)<!--.*?-->")
_TAG_RE = re.compile(r"(?s)</?[A-Za-z][^>]*>")
_WS_RE = re.compile(r"\s+")


def clean_text(raw: Any) -> str:
    """去 HTML 标签 / 实体 / 多余空白，得到适合展示的单行纯文本。"""
    if raw is None:
        return ""
    text = html.unescape(str(raw))
    text = _SCRIPT_STYLE_RE.sub(" ", text)
    text = _COMMENT_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)  # 处理二次转义（&amp;lt;p&amp;gt; 这类）
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    text = text.replace("\u200b", "").replace("\ufeff", "")
    return _WS_RE.sub(" ", text).strip()


def normalize_title(raw: Any) -> str:
    """标题归一：去 HTML/空白/标点/符号 + NFKC + 小写，只保留字母与数字（含中文）。"""
    text = unicodedata.normalize("NFKC", clean_text(raw)).casefold()
    return "".join(ch for ch in text if unicodedata.category(ch)[0] in ("L", "N"))


@lru_cache(maxsize=4096)
def _bigrams(normalized_title: str) -> frozenset[str]:
    if not normalized_title:
        return frozenset()
    if len(normalized_title) < 2:
        return frozenset(normalized_title)
    return frozenset(normalized_title[i : i + 2] for i in range(len(normalized_title) - 1))


def title_jaccard(norm_a: str, norm_b: str) -> float:
    """两个归一标题的字符 bigram Jaccard 相似度；完全相同为 1.0。"""
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    a, b = _bigrams(norm_a), _bigrams(norm_b)
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def make_item_id(norm_title: str) -> str:
    """由归一标题生成稳定 id（同一条新闻在不同频道得到同一个 id）。"""
    digest = hashlib.sha1(norm_title.encode("utf-8")).hexdigest()[:12]
    return f"n{digest}"


def truncate_summary(text: str, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    """截断摘要到约 max_chars 字（加省略号后最多 max_chars+1），尽量断在句末/词边界。"""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    candidate = cut.rstrip()

    # 优先在最后 24 字内找句末标点，避免把句子拦腰截断
    tail = cut[-24:]
    sentence_positions = [m.end() for m in re.finditer(r"[。！？；!?;.]", tail)]
    if sentence_positions:
        pos = len(cut) - len(tail) + sentence_positions[-1]
        if pos >= max_chars * 0.55:
            candidate = cut[:pos].rstrip()
    else:
        # 英文没有句末标点时按空格断词
        space = cut.rfind(" ")
        if space >= max_chars * 0.55:
            candidate = cut[:space].rstrip()

    candidate = candidate.rstrip("，,、：:；;。.!！?？ \t")
    if not candidate:
        candidate = cut.rstrip()
    return candidate + "…"


def build_summary(description: Any, content: Any, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    """从 description / content 生成去 HTML 的摘要；description 太短时用长正文。"""
    desc = clean_text(description)
    body = clean_text(content)
    if len(desc) >= SUMMARY_MIN_DESC_CHARS or len(desc) >= len(body):
        text = desc or body
    else:
        text = body
    return truncate_summary(text, max_chars)


def normalize_items(
    entries: Iterable[dict[str, Any]],
    source: dict[str, Any],
    window_start: datetime,
    window_end: datetime,
    summary_max_chars: int = SUMMARY_MAX_CHARS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """把 parse_feed 的原始 entry 归一化成 JSON item，并按窗口过滤、统计丢弃原因。

    丢弃顺序：缺标题/链接 -> 时间无法解析 -> 不在窗口。三者互斥计数：
    items_total = items_bad_fields + items_bad_time + 窗口内 + 窗口外（不单列）。
    """
    entry_list = list(entries)
    counts = {
        "items_total": len(entry_list),
        "items_bad_fields": 0,
        "items_bad_time": 0,
        "items_in_window": 0,
    }
    items: list[dict[str, Any]] = []
    for entry in entry_list:
        title = clean_text(entry.get("title"))
        link = str(entry.get("link") or "").strip()
        if link.startswith("//"):
            link = "https:" + link
        if link and not link.lower().startswith(("http://", "https://")):
            link = urljoin(source["url"], link)
        if not title or not link.lower().startswith(("http://", "https://")):
            counts["items_bad_fields"] += 1
            continue

        published_at = entry.get("published_at")
        if published_at is None:
            counts["items_bad_time"] += 1
            continue
        if published_at.tzinfo is None:  # 兜底：直接传进来的 naive 时间按北京时间
            published_at = published_at.replace(tzinfo=TZ)
        published_at = published_at.astimezone(TZ)
        if not (window_start <= published_at < window_end):
            continue

        norm_title = normalize_title(title)
        if not norm_title:  # 标题只有符号/表情，无法归一也无法去重
            counts["items_bad_fields"] += 1
            continue

        items.append(
            {
                "id": make_item_id(norm_title),
                "title": title,
                "url": link,
                "source_id": source["id"],
                "source_name": source["name"],
                "category": source["category"],
                "published_at": format_dt(published_at),
                "summary": build_summary(entry.get("description"), entry.get("content"), summary_max_chars),
                "also_from": [],
                "weight": source["weight"],
                "selected": False,
                "lang": source.get("lang", "zh"),
            }
        )
    counts["items_in_window"] = len(items)
    return items, counts


# ---------------------------------------------------------------------------
# 去重 / 排序 / 选条
# ---------------------------------------------------------------------------
def _published_stamp(item: dict[str, Any]) -> float:
    return datetime.fromisoformat(item["published_at"]).timestamp()


def dedupe_items(
    items: Sequence[dict[str, Any]],
    threshold: float = DEDUPE_THRESHOLD,
    source_rank: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """跨源去重：归一标题完全相同或 bigram Jaccard >= threshold 视为同一事件。

    先按「主条优先级」排序（weight 降序 -> published_at 升序 -> 源顺序 -> id），
    再逐个归簇：与簇内任一成员达到阈值就并入（处理 A~B~C 链式重复）。
    主条保持自己的标题/链接/栏目/权重；重复源的名字并入 also_from；主条没有
    摘要时借用重复条目的摘要。返回每个簇的主条（顺序为主条优先级）。
    """
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"threshold 必须在 0 到 1 之间，收到 {threshold!r}")
    if not items:
        return []
    rank = source_rank or {}
    ordered = sorted(
        items,
        key=lambda it: (
            -float(it["weight"]),
            _published_stamp(it),
            rank.get(it["source_id"], 10**6),
            it["id"],
        ),
    )

    # 每个簇：主条 + 成员（归一标题, bigram 集合），用于链式重复判断
    clusters: list[dict[str, Any]] = []
    exact_index: dict[str, int] = {}

    for item in ordered:
        norm = normalize_title(item["title"])
        grams = _bigrams(norm)
        matched: int | None = exact_index.get(norm)
        if matched is None:
            for idx, cluster in enumerate(clusters):
                if any(title_jaccard(norm, member_norm) >= threshold for member_norm in cluster["norms"]):
                    matched = idx
                    break

        if matched is None:
            clusters.append({"primary": item, "norms": {norm}, "grams": {grams}})
            exact_index[norm] = len(clusters) - 1
            continue

        cluster = clusters[matched]
        primary = cluster["primary"]
        # 记录其他来源：重复条目自己的来源名 + 它之前合并过的来源
        for name in [item["source_name"], *item.get("also_from", [])]:
            if name and name != primary["source_name"] and name not in primary["also_from"]:
                primary["also_from"].append(name)
        # 主条摘要为空（如图片稿）时，借用重复条目的摘要，避免有文却空着
        if not primary["summary"] and item["summary"]:
            primary["summary"] = item["summary"]
        cluster["norms"].add(norm)
        cluster["grams"].add(grams)
        exact_index.setdefault(norm, matched)

    return [cluster["primary"] for cluster in clusters]


def select_items(
    items: Sequence[dict[str, Any]],
    per_category: int = 8,
    categories: Sequence[str] = CATEGORY_ORDER,
) -> list[dict[str, Any]]:
    """按栏目分组排序并标记 selected；返回按栏目顺序重排后的全部 items。

    组内排序键：(-weight, -published_at, id)。取每栏目前 per_category 条为
    digest 候选（selected=True）；其余保留在 JSON 里但 selected=False。
    """
    if per_category < 0:
        raise ValueError("per_category 不能为负数")
    all_items = [dict(it) for it in items]  # 浅拷贝，避免改调用方对象
    for it in all_items:
        it["selected"] = False

    def _sort_group(group: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(group, key=lambda it: (-float(it["weight"]), -_published_stamp(it), it["id"]))

    order = list(categories)
    extra = sorted({it["category"] for it in all_items} - set(order))
    order.extend(extra)

    ordered: list[dict[str, Any]] = []
    for cat in order:
        group = _sort_group([it for it in all_items if it["category"] == cat])
        for it in group[:per_category]:
            it["selected"] = True
        ordered.extend(group)
    return ordered


# ---------------------------------------------------------------------------
# 单源分析 / 统计
# ---------------------------------------------------------------------------
def analyze_source(
    source: dict[str, Any],
    fetched: FetchResult,
    window_start: datetime,
    window_end: datetime,
    summary_max_chars: int = SUMMARY_MAX_CHARS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """把单个源的抓取结果转成 (items, report)；任何一步坏掉都收敛为 status=error。"""
    report: dict[str, Any] = {
        "id": source["id"],
        "name": source["name"],
        "url": source["url"],
        "category": source["category"],
        "weight": source["weight"],
        "lang": source["lang"],
        "status": STATUS_ERROR,
        "http_status": fetched.http_status,
        "items_total": 0,
        "items_in_window": 0,
        "items_bad_time": 0,
        "items_bad_fields": 0,
        "latest": None,
        "error": None,
        "elapsed_ms": fetched.elapsed_ms,
    }
    if fetched.error or fetched.raw is None:
        report["error"] = fetched.error or "响应为空"
        return [], report

    try:
        entries = parse_feed(fetched.raw)
    except FeedParseError as exc:
        report["error"] = _short_error(exc, 200)
        return [], report
    except Exception as exc:  # 解析器意外错误也只影响该源
        report["error"] = _short_error(f"解析异常（{type(exc).__name__}）：{exc}", 200)
        return [], report

    if not entries:
        report["status"] = STATUS_EMPTY
        return [], report

    items, counts = normalize_items(entries, source, window_start, window_end, summary_max_chars)
    report.update(
        items_total=counts["items_total"],
        items_bad_fields=counts["items_bad_fields"],
        items_bad_time=counts["items_bad_time"],
        items_in_window=counts["items_in_window"],
    )

    dates = [entry["published_at"] for entry in entries if entry.get("published_at") is not None]
    if dates:
        report["latest"] = format_dt(max(dates))

    if counts["items_in_window"] > 0:
        report["status"] = STATUS_OK
    elif not dates:
        report["status"] = STATUS_ERROR
        report["error"] = f"{len(entries)} 条条目均无法解析发布时间"
    else:
        report["status"] = STATUS_STALE  # 最新条目不在窗口内（源陈旧或抓的是旧闻）
    return items, report


def build_stats(reports: Sequence[dict[str, Any]], items: Sequence[dict[str, Any]]) -> dict[str, int]:
    """汇总 stats；sources_failed 只计真正出错的源，另列 empty / stale。"""
    by_status = {status: 0 for status in (STATUS_OK, STATUS_ERROR, STATUS_EMPTY, STATUS_STALE)}
    for report in reports:
        by_status[report["status"]] = by_status.get(report["status"], 0) + 1
    return {
        "sources_total": len(reports),
        "sources_ok": by_status[STATUS_OK],
        "sources_failed": by_status[STATUS_ERROR],
        "sources_empty": by_status[STATUS_EMPTY],
        "sources_stale": by_status[STATUS_STALE],
        "items_total": sum(int(r["items_total"]) for r in reports),
        "items_bad_fields": sum(int(r["items_bad_fields"]) for r in reports),
        "items_bad_time": sum(int(r["items_bad_time"]) for r in reports),
        "items_in_window": sum(int(r["items_in_window"]) for r in reports),
        "items_after_dedupe": len(items),
        "selected": sum(1 for it in items if it["selected"]),
    }


# ---------------------------------------------------------------------------
# digest 渲染
# ---------------------------------------------------------------------------
def _display_time(iso_text: str | None) -> str:
    """2026-12-24T11:45:20+08:00 -> 2026-12-24 11:45；None/异常原样返回。"""
    if not iso_text:
        return "未知"
    text = str(iso_text)
    if len(text) >= 19 and text[10] == "T":
        return f"{text[:10]} {text[11:16]}"
    return text


def render_digest(
    payload: dict[str, Any],
    summary_limit: int | None = None,
    note: str | None = None,
    categories: Sequence[str] = CATEGORY_ORDER,
) -> str:
    """把 payload 渲染成给模型直接读的 digest 文本（只含 selected=True 的候选）。"""
    stats = payload["stats"]
    sources = payload["sources"]
    items = payload["items"]
    target_date = payload["target_date"]
    try:
        weekday = weekday_cn(date.fromisoformat(target_date))
    except ValueError:
        weekday = ""

    limit = SUMMARY_MAX_CHARS if summary_limit is None else int(summary_limit)
    lines: list[str] = []
    lines.append(f"每日新闻素材包 · {target_date}（{weekday}）")
    lines.append(
        f"时区：{payload.get('timezone', TZ_NAME)}（UTC{payload.get('utc_offset', UTC_OFFSET)}）"
        f"｜窗口：[{_display_time(payload['window_start'])}, {_display_time(payload['window_end'])})"
    )
    lines.append(f"抓取时间：{_display_time(payload['generated_at'])}（{payload.get('timezone', TZ_NAME)}）")
    lines.append(
        f"来源：{stats['sources_total']} 个｜成功 {stats['sources_ok']}｜失败 {stats['sources_failed']}"
        f"｜空 {stats.get('sources_empty', 0)}｜陈旧 {stats.get('sources_stale', 0)}"
    )
    lines.append(
        f"条目：原始 {stats['items_total']} 条｜窗口内 {stats['items_in_window']} 条"
        f"｜去重后 {stats['items_after_dedupe']} 条｜本包候选 {stats['selected']} 条"
    )

    failed = [r for r in sources if r["status"] == STATUS_ERROR]
    stale = [r for r in sources if r["status"] == STATUS_STALE]
    empty = [r for r in sources if r["status"] == STATUS_EMPTY]
    if failed:
        lines.append("失败源：" + "；".join(f"{r['name']}（{r.get('error') or '未知错误'}）" for r in failed))
    else:
        lines.append("失败源：无")
    if stale:
        lines.append("陈旧源（最新条目不在窗口内）：" + "；".join(f"{r['name']}（最新 {_display_time(r.get('latest'))}）" for r in stale))
    if empty:
        lines.append("空源（feed 正常但没有条目）：" + "；".join(r["name"] for r in empty))

    lines.append("")
    lines.append("说明：以下为脚本抓取的候选素材（不是最终简报）；按栏目分组、组内已按权重与时间排序，组稿时请筛选约 12–16 条。")

    selected = [it for it in items if it.get("selected")]
    extra = sorted({it["category"] for it in selected} - set(categories))
    for cat in [*categories, *extra]:
        group = [it for it in selected if it["category"] == cat]
        lines.append("")
        lines.append(f"## {cat}（{len(group)} 条）")
        if not group:
            lines.append("（本栏目当日无窗口内候选；组稿时请跳过或如实说明）")
            continue
        for it in group:
            hhmm = str(it["published_at"])[11:16] if len(str(it["published_at"])) >= 16 else "--:--"
            lines.append(f"[{hhmm}] {it['title']}｜{it['source_name']}")
            summary = it["summary"] if it["summary"] else "（原文未提供摘要，只能引用标题与链接）"
            if len(summary) > limit + 1:
                summary = truncate_summary(summary, limit)
            if it.get("also_from"):
                summary = f"{summary}（另见：{'、'.join(it['also_from'])}）"
            lines.append(f"摘要：{summary}")
            lines.append(it["url"])

    lines.append("")
    lines.append("---")
    lines.append(
        "使用提示：只能依据以上素材写简报，不得编造标题、摘要、时间、链接；要补全或核验可调用 web_search"
        "（最多 2 次，并在条目中注明「补充检索」）；失败源/陈旧源/空栏目请在「来源与时效」如实说明。"
    )
    if note:
        lines.append(f"篇幅说明：{note}")
    return "\n".join(lines)


def fit_digest_budget(
    payload: dict[str, Any],
    max_chars: int | None = None,
    categories: Sequence[str] = CATEGORY_ORDER,
) -> str:
    """保证 digest 总长 < max_chars；必要时压缩摘要、再减少候选，并同步 selected/stats。

    1. 依次用 140 / 100 / 70 字摘要上限渲染，第一个 < max_chars 的即采用；
    2. 仍超长则从「当前入选最多的栏目」末尾逐条去掉候选（并列时先砍靠后的栏目），
       直到放得下；被去掉的条目 selected 置 False、stats.selected 同步更新；
    3. 任何调整都会在 digest 末尾以「篇幅说明」注明。
    返回最终 digest，并把 {"chars", "summary_limit", "note"} 写入 payload["digest"]。
    """
    budget = DIGEST_MAX_CHARS if max_chars is None else int(max_chars)
    original_selected = sum(1 for it in payload["items"] if it.get("selected"))
    payload["stats"]["selected"] = original_selected

    base_limit = SUMMARY_LIMITS_FOR_BUDGET[0]
    for limit in SUMMARY_LIMITS_FOR_BUDGET:
        digest = render_digest(payload, summary_limit=limit, note=None, categories=categories)
        if len(digest) < budget:
            note = None if limit == base_limit else f"为控制在 {budget} 字符内，摘要已压缩至 {limit} 字"
            if note:
                digest = render_digest(payload, summary_limit=limit, note=note, categories=categories)
            payload["digest"] = {"chars": len(digest), "summary_limit": limit, "note": note}
            return digest

    # 摘要已压到最短仍超长：逐条减少候选
    shortest = SUMMARY_LIMITS_FOR_BUDGET[-1]
    dropped = 0
    while True:
        selected = [it for it in payload["items"] if it.get("selected")]
        if not selected:
            break
        counts = {cat: sum(1 for it in selected if it["category"] == cat) for cat in categories}
        # 入选最多的栏目先减；并列时选靠后的栏目（生活与体育 -> ... -> 国内要闻）
        victim_cat = max(categories, key=lambda c: (counts.get(c, 0), list(categories).index(c)))
        victim = [it for it in payload["items"] if it.get("selected") and it["category"] == victim_cat][-1]
        victim["selected"] = False
        dropped += 1
        payload["stats"]["selected"] = original_selected - dropped
        note = (
            f"为控制在 {budget} 字符内，摘要已压缩至 {shortest} 字，"
            f"候选由 {original_selected} 条减至 {original_selected - dropped} 条"
        )
        digest = render_digest(payload, summary_limit=shortest, note=note, categories=categories)
        if len(digest) < budget:
            payload["digest"] = {"chars": len(digest), "summary_limit": shortest, "note": note}
            return digest

    note = f"为控制在 {budget} 字符内，候选由 {original_selected} 条减至 0 条"
    digest = render_digest(payload, summary_limit=shortest, note=note, categories=categories)
    payload["digest"] = {"chars": len(digest), "summary_limit": shortest, "note": note}
    return digest


# ---------------------------------------------------------------------------
# JSON 原子写入
# ---------------------------------------------------------------------------
_JSON_REQUIRED_KEYS = ("target_date", "timezone", "window_start", "window_end", "generated_at", "stats", "sources", "items")


def write_json(path: str | Path, payload: dict[str, Any]) -> Path:
    """先序列化并校验完整性，再写临时文件 + os.replace 原子落盘（UTF-8 无 BOM）。"""
    target = Path(path)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    parsed = json.loads(text)  # 校验：能完整 round-trip 才落盘
    missing = [key for key in _JSON_REQUIRED_KEYS if key not in parsed]
    if missing:
        raise ValueError(f"JSON 缺少必填字段，拒绝写入：{', '.join(missing)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _arg_date(raw: str) -> date:
    try:
        return parse_date(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _positive_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"需要正整数，收到 {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"需要正整数，收到 {raw!r}")
    return value


def _positive_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"需要正数，收到 {raw!r}") from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(f"需要正数，收到 {raw!r}")
    return value


def _threshold(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"需要 0~1 之间的小数，收到 {raw!r}") from exc
    if not (0.0 <= value <= 1.0):
        raise argparse.ArgumentTypeError(f"需要 0~1 之间的小数，收到 {raw!r}")
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fetch_news.py",
        description="每日新闻素材抓取：并发抓取 RSS/Atom -> 清洗 -> 窗口过滤 -> 去重 -> 按栏目选候选 -> digest / JSON。",
    )
    parser.add_argument("--date", type=_arg_date, default=None, metavar="YYYY-MM-DD", help="目标日期（默认 Asia/Shanghai 今天）")
    parser.add_argument("--per-category", type=_positive_int, default=8, metavar="N", help="每栏目进入 digest 的候选条数（默认 8）")
    parser.add_argument("--out", default=None, metavar="PATH", help="JSON 输出路径；默认 outputs/news/raw/<date>.json（相对 week11 项目根）")
    parser.add_argument("--timeout", type=_positive_float, default=12.0, metavar="SECONDS", help="单源请求超时秒数（默认 12）")
    parser.add_argument("--format", choices=("digest", "json"), default="digest", help="stdout 格式（默认 digest）；--out 两种格式都会写")
    parser.add_argument("--source", action="append", default=None, metavar="ID", help="调试：只抓指定源，可重复或逗号分隔")
    parser.add_argument("--dedupe-threshold", type=_threshold, default=DEDUPE_THRESHOLD, metavar="X", help="标题 bigram Jaccard 去重阈值（默认 0.62）")
    parser.add_argument("--sources", default=None, metavar="PATH", help="调试：自定义 sources.json 路径（默认技能内置）")
    return parser


def resolve_out_path(raw: str | None, target_date: date) -> Path:
    """--out 为相对路径时按 week11 项目根解析；缺省 outputs/news/raw/<date>.json。"""
    if raw is None or str(raw).strip() == "":
        return DEFAULT_OUT_DIR / f"{target_date.isoformat()}.json"
    path = Path(str(raw)).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _select_sources(sources: list[dict[str, Any]], wanted_args: list[str] | None) -> tuple[list[dict[str, Any]], list[str]]:
    if not wanted_args:
        return sources, []
    wanted: list[str] = []
    for chunk in wanted_args:
        wanted.extend(part.strip() for part in str(chunk).split(",") if part.strip())
    known = [s["id"] for s in sources]
    unknown = [sid for sid in wanted if sid not in known]
    chosen = [s for s in sources if s["id"] in set(wanted)]
    return chosen, unknown


def _error_payload(code: int, message: str, target_date: date, generated_at: datetime, stats: dict[str, int], reports: list[dict[str, Any]]) -> dict[str, Any]:
    """失败时的结构化 JSON（stdout 在 --format json 时仍保证是合法 JSON）。"""
    start, end = day_window(target_date)
    return {
        "target_date": target_date.isoformat(),
        "timezone": TZ_NAME,
        "utc_offset": UTC_OFFSET,
        "window_start": format_dt(start),
        "window_end": format_dt(end),
        "generated_at": format_dt(generated_at),
        "error": {"exit_code": code, "message": message},
        "stats": stats,
        "sources": reports,
        "items": [],
    }


def _failure_text(code: int, message: str, reports: list[dict[str, Any]]) -> str:
    lines = [message]
    if code == 3:
        stale = [r for r in reports if r["status"] == STATUS_STALE]
        if stale:
            lines.append("窗口内有更新但最新条目已过期：" + "；".join(f"{r['name']}（最新 {_display_time(r.get('latest'))}）" for r in stale))
    if reports:
        lines.append("各源状态：")
        for r in reports:
            detail = r.get("error") or (f"最新 {_display_time(r.get('latest'))}" if r.get("latest") else "")
            lines.append(f"  - {r['name']}（{r['id']}）：{r['status']}" + (f"｜{detail}" if detail else ""))
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口：返回退出码（0 成功 / 2 全失败或配置参数问题 / 3 窗口内 0 条 / 1 写文件失败）。"""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    target_date = args.date if args.date is not None else now_shanghai().astimezone(TZ).date()
    window_start, window_end = day_window(target_date)

    sources_path = Path(args.sources).expanduser() if args.sources else DEFAULT_SOURCES_PATH
    try:
        all_sources = load_sources(sources_path)
    except ValueError as exc:
        message = f"配置错误：{exc}"
        print(message, file=sys.stderr)
        if args.format == "json":
            print(json.dumps({"error": {"exit_code": 2, "message": message}}, ensure_ascii=False, indent=2))
        return 2

    source_rank = {s["id"]: idx for idx, s in enumerate(all_sources)}
    sources, unknown = _select_sources(all_sources, args.source)
    if unknown:
        message = f"未知的源 id：{', '.join(unknown)}；可选：{', '.join(source_rank)}"
        print(message, file=sys.stderr)
        if args.format == "json":
            print(json.dumps({"error": {"exit_code": 2, "message": message}}, ensure_ascii=False, indent=2))
        return 2

    # 1) 并发抓取  2) 逐源解析/归一化（坏源隔离）  3) 去重  4) 按栏目选候选
    fetched_results = fetch_all(sources, args.timeout)
    collected: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for fetched in fetched_results:
        items, report = analyze_source(fetched.source, fetched, window_start, window_end)
        collected.extend(items)
        reports.append(report)

    deduped = dedupe_items(collected, threshold=args.dedupe_threshold, source_rank=source_rank)
    items = select_items(deduped, per_category=args.per_category)
    stats = build_stats(reports, items)
    generated_at = now_shanghai()

    payload: dict[str, Any] = {
        "target_date": target_date.isoformat(),
        "weekday": weekday_cn(target_date),
        "timezone": TZ_NAME,
        "utc_offset": UTC_OFFSET,
        "window_start": format_dt(window_start),
        "window_end": format_dt(window_end),
        "generated_at": format_dt(generated_at),
        "stats": stats,
        "sources": reports,
        "items": items,
    }

    # 失败路径：不写 --out（避免用空结果覆盖已有好数据），诊断走 stderr + 可读 stdout
    fetch_succeeded = any(r["status"] in (STATUS_OK, STATUS_EMPTY, STATUS_STALE) for r in reports)
    if stats["items_in_window"] == 0:
        code = 3 if fetch_succeeded else 2
        if not fetch_succeeded:
            message = (
                f"抓取失败：{target_date.isoformat()} 的 {len(reports)} 个数据源全部不可用（超时/网络错误/HTTP 错误/XML 解析失败）。"
                "请检查网络后重试一次；不要编造新闻。"
            )
        else:
            message = (
                f"无可用新闻：{target_date.isoformat()} 窗口 [{_display_time(format_dt(window_start))}, {_display_time(format_dt(window_end))}) "
                f"内 0 条；{len(reports)} 个源中成功抓取 {stats['sources_ok'] + stats['sources_stale'] + stats['sources_empty']} 个"
                f"（陈旧 {stats['sources_stale']}、空 {stats['sources_empty']}）。请确认日期是否正确，或稍后重试一次/换前一天。"
            )
        print(_failure_text(code, message, reports), file=sys.stderr)
        if args.format == "json":
            print(json.dumps(_error_payload(code, message, target_date, generated_at, stats, reports), ensure_ascii=False, indent=2))
        else:
            print(_failure_text(code, message, reports))
        return code

    # 5) 渲染 digest（必要时压摘要/减条数，保证 < 18000 字符）  6) 原子写 JSON  7) 输出
    digest = fit_digest_budget(payload)

    try:
        out_path = write_json(resolve_out_path(args.out, target_date), payload)
    except (OSError, ValueError) as exc:
        message = f"写入 JSON 失败：{exc}"
        print(message, file=sys.stderr)
        if args.format == "json":
            print(json.dumps({"error": {"exit_code": 1, "message": message}}, ensure_ascii=False, indent=2))
        return 1

    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(digest)
    # 落盘路径提示走 stderr，不污染 stdout（stdout 可能被 harness 当作工具结果/JSON）
    print(f"[daily_news] JSON 已写入：{out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
