"""
本地年报知识库检索（自选能力）。

和联网搜索是一对互补能力：
  · 网上搜不到「萤石网络 2024 年营业收入是多少」这种只在年报里的数字；
  · 年报里也不可能有时效性的新闻和行情。
所以 Agent 需要知道「什么问题该查哪里」。

实现刻意从简：纯 Python BM25，不依赖向量库和 embedding 模型。
  · 中文用「字二元组」切分（萤石 → 萤石/石网/网络），免去 jieba 依赖；
  · 语料是第 10 周年报流水线的产物（data/kb/*.json），带公司/年份/页码；
  · 返回给模型时只取 Top-K，每段截 420 字，并带出处（公司 + 年份 + 页码），
    引用要能对得上原文。
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path

from .result import fail, fail_block, ok

DEFAULT_KB_DIR = Path(__file__).resolve().parent.parent / "data" / "kb"

_WORD_RE = re.compile(r"[a-z0-9]+(?:[._\-][a-z0-9]+)*")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
SNIPPET_CHARS = 420

_CACHE: dict = {"key": None, "docs": None, "index": None}


def kb_dir() -> Path:
    return Path(os.getenv("WEB_AGENT_KB_DIR") or DEFAULT_KB_DIR)


def tokenize(text: str) -> list[str]:
    """中文按字二元组、英文数字按词切分。例：「萤石网络营收」 → 萤石/石网/网络/络营/营收"""
    text = (text or "").lower()
    tokens = _WORD_RE.findall(text)
    for seg in _CJK_RE.findall(text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return tokens


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs)
        self.tf: list[Counter] = []
        self.lengths: list[int] = []
        df: Counter = Counter()
        for text in docs:
            toks = tokenize(text)
            tf = Counter(toks)
            self.tf.append(tf)
            self.lengths.append(len(toks))
            for tok in tf:
                df[tok] += 1
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 0.0
        self.idf = {
            tok: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
            for tok, c in df.items()
        }

    def search(self, query: str, top_k: int = 5, allowed: set[int] | None = None) -> list[tuple[float, int]]:
        if not self.n:
            return []
        q_tokens = [t for t in tokenize(query) if t in self.idf]
        scored: list[tuple[float, int]] = []
        for i in range(self.n):
            if allowed is not None and i not in allowed:
                continue
            score = 0.0
            for tok in q_tokens:
                f = self.tf[i].get(tok, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                score += self.idf[tok] * f * (self.k1 + 1) / denom
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[:top_k]


def _load() -> tuple[list[dict], BM25Index] | None:
    directory = kb_dir()
    if not directory.is_dir():
        return None
    files = sorted(directory.glob("*.json"))
    if not files:
        return None
    key = tuple((str(p), p.stat().st_mtime_ns) for p in files)
    if _CACHE["key"] == key and _CACHE["docs"] is not None:
        return _CACHE["docs"], _CACHE["index"]

    docs: list[dict] = []
    for path in files:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        chunks = raw.get("chunks", []) if isinstance(raw, dict) else raw
        for c in chunks or []:
            if not isinstance(c, dict) or not c.get("content"):
                continue
            docs.append({
                "company": str(c.get("company_name") or c.get("company") or "").strip(),
                "year": str(c.get("year") or "").strip(),
                "page": c.get("page_num") or c.get("page") or "",
                "section": str(c.get("section") or "").strip(),
                "content": str(c["content"]),
                "file": path.name,
            })

    index = BM25Index([d["section"] + "\n" + d["content"] for d in docs])
    _CACHE.update({"key": key, "docs": docs, "index": index})
    return docs, index


def corpus_summary() -> str:
    """给工具描述用的一句话：现在本地收录了哪些资料、多少片段。"""
    loaded = _load()
    if not loaded:
        return "本地未收录年报语料"
    docs, _ = loaded
    items: dict[tuple[str, str], int] = {}
    for d in docs:
        k = (d["company"], d["year"])
        items[k] = items.get(k, 0) + 1
    parts = [f"{c}{y}年报" for (c, y) in sorted(items, key=lambda x: (x[0], x[1])) if c or y]
    return f"收录 {('、'.join(parts))}，共 {len(docs)} 个片段"


def local_kb_search(query: str, company: str = "", year: str = "", top_k: int = 5) -> dict:
    """在本地年报片段里做 BM25 检索。返回 {ok, content, error_type, latency_ms, data}。"""
    started = time.perf_counter()
    query = (query or "").strip()
    if not query:
        return fail("args_error", fail_block("local_kb_search", "query 不能为空。", ["传入要查的问题，如「2024年营业收入」"]))

    loaded = _load()
    if not loaded:
        return fail("empty", fail_block(
            "local_kb_search", f"本地知识库目录为空或不存在：{kb_dir()}。",
            ["用 web_search 联网查", "检查 data/kb/ 下是否有年报片段 JSON"],
        ))
    docs, index = loaded

    try:
        top_k = max(1, min(int(top_k or 5), 10))
    except (TypeError, ValueError):
        top_k = 5
    company = (company or "").strip()
    year = str(year or "").strip()

    allowed = {
        i for i, d in enumerate(docs)
        if (not company or company in d["company"] or d["company"] in company)
        and (not year or d["year"] == year)
    }
    if not allowed:
        return fail("empty", fail_block(
            "local_kb_search",
            f"本地知识库里没有「{company or '全部公司'} {year or '全部年份'}」的资料。",
            ["去掉 company / year 过滤条件再查一次", "改用 web_search 联网搜索"],
        ), latency_ms=int((time.perf_counter() - started) * 1000))

    hits = index.search(query, top_k=top_k, allowed=allowed)
    latency = int((time.perf_counter() - started) * 1000)
    if not hits:
        return fail("empty", fail_block(
            "local_kb_search", f"本地年报里没有检索到与「{query}」相关的片段。",
            ["换更短的关键词（如把问句换成「营业收入」）", "去掉公司/年份过滤再试", "如果年报里确实没有，改用 web_search"],
        ), latency_ms=latency)

    lines = [f"本地年报片段（BM25，Top {len(hits)}）："]
    results = []
    for rank, (score, i) in enumerate(hits, 1):
        d = docs[i]
        body = re.sub(r"\n{2,}", "\n", d["content"])[:SNIPPET_CHARS]
        if len(d["content"]) > SNIPPET_CHARS:
            body += "…"
        head = f"{d['company']} {d['year']} 年报 · 第 {d['page']} 页"
        if d["section"]:
            head += f" · {d['section'][:40]}"
        lines.append(f"[{rank}] {head}（相关度 {score:.1f}）")
        lines.append(body)
        results.append({
            "company": d["company"], "year": d["year"], "page": d["page"],
            "section": d["section"], "score": round(score, 2), "content": d["content"],
        })
    lines.append("提示：以上来自本地年报语料。引用时写清「公司 年份 第 N 页」；年报没有的时效信息请用 web_search。")
    return ok("\n".join(lines), data=results, latency_ms=latency)
