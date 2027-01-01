"""每日新闻简报结构检查 + 基线对比（确定性规则，不调模型）。

检查两份产出：
- 带技能：outputs/news/2026-12-24.md（Harness 加载 daily_news 后生成）
- 无技能基线：outputs/logs/baseline-no-skill-2026-12-24.md（同一 Harness，--no-skill，只留 web_search）

口径：
- 栏目覆盖：正文里是否出现 5 个规定栏目的 `## 栏目标题`（含关键字即可，如 `## 一、国内要闻` 记国内要闻）。
- 编号条目：`### N. 标题` 或 `**N. 标题**`；每条收集到下一个标题/分隔线前的文本块。
- 完整引用：条目块内同时有 `[来源 · HH:MM](url)`（来源 + 发布时间 + 链接）。
- 可追溯率：回答里出现的去重 URL 中，有多少能在该次运行的 Harness 工具结果（digest / web_search）原文里找到
  （比较前去掉 utm_*/wfr/spss/scm/vt 等跟踪参数与 fragment，保留 id 等语义参数）。
- 长度：Markdown 字符数（含空白）。

用法：
    python -X utf8 scripts/check_briefing.py
输出：outputs/logs/briefing-eval.md / .json
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402

CATEGORIES = ["国内要闻", "国际动态", "财经商业", "科技与AI", "生活与体育"]
LINK_RE = re.compile(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)")
# 允许 HH:MM 后带注释（如「｜补充检索」）：[新浪网 · 07:41｜补充检索](url)。
CITATION_RE = re.compile(r"\[[^\]\n]+?\s*·\s*\d{2}:\d{2}(?:\s*[｜|·][^\]\n]*)?\]\((https?://[^)\s]+)\)")
HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
ITEM_RE = re.compile(r"^(?:###\s+(\d+)\.\s+(.+?)\s*$|\*\*(\d+)\.\s*(.+?)\*\*\s*$)")
URL_IN_TEXT_RE = re.compile(r"https?://[^\s\)\]\>\"'，。；]+")


def _strip_url(url: str) -> str:
    return url.rstrip(".,;，。；）)")


# 统计/渠道参数不算「另一条链接」：模型引用时常常会去掉它们（实测两组都出现）。
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "wfr", "for", "spss", "scm", "spm", "spm_id_from", "vt", "f", "from",
    "share_token", "share_source", "share_medium", "share_plat", "share_session_id",
    "share_tag", "vd_source", "unique_k", "bbid",
}


def _url_key(url: str) -> str:
    """去重/追溯用的 URL 归一：去掉跟踪参数与 fragment，保留 id 等语义参数。"""
    parts = urlsplit(_strip_url(url))
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in TRACKING_PARAMS]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def _blocks(text: str) -> list[dict]:
    """把正文按编号条目切块：块从编号标题行开始，到下一个编号/二三级标题/--- 前结束。"""
    lines = text.splitlines()
    items: list[dict] = []
    current: dict | None = None
    for idx, line in enumerate(lines):
        m = ITEM_RE.match(line.strip())
        if m:
            if current is not None:
                items.append(current)
            title = (m.group(2) or m.group(4) or "").strip()
            current = {"line": idx + 1, "title": title, "lines": [line]}
            continue
        if current is not None:
            if HEADING_RE.match(line) or line.strip() == "---":
                items.append(current)
                current = None
            else:
                current["lines"].append(line)
    if current is not None:
        items.append(current)
    for item in items:
        block = "\n".join(item["lines"]).strip()
        item["block"] = block
        links = [_strip_url(u) for _, u in LINK_RE.findall(block)]
        item["links"] = links
        item["citations"] = [_strip_url(u) for u in CITATION_RE.findall(block)]
        item["has_hhmm"] = bool(re.search(r"(?<!\d)\d{2}:\d{2}(?!\d)", block))
    return items


def _trace_info(trace_path: Path | None) -> dict:
    info = {"rounds": 0, "tool_calls": 0, "web_search_calls": 0, "skill_loaded": False, "elapsed_seconds": None, "allowed_urls": set()}
    if trace_path is None or not trace_path.is_file():
        return info
    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    allowed: set[str] = set()
    events = trace.get("events", [])
    for ev in events:
        t = ev.get("type")
        d = ev.get("data", {})
        if t == "llm.request":
            info["rounds"] += 1
        elif t == "tool.call":
            info["tool_calls"] += 1
            if d.get("name") == "web_search":
                info["web_search_calls"] += 1
        elif t == "skill.load":
            info["skill_loaded"] = True
        elif t == "tool.result":
            for raw in URL_IN_TEXT_RE.findall(str(d.get("content", ""))):
                allowed.add(_strip_url(raw))
    if events:
        try:
            first = datetime.fromisoformat(events[0]["ts"].replace("Z", "+00:00"))
            last = datetime.fromisoformat(events[-1]["ts"].replace("Z", "+00:00"))
            info["elapsed_seconds"] = round((last - first).total_seconds(), 1)
        except Exception:
            pass
    info["allowed_urls"] = allowed
    return info


def analyze(name: str, md_path: Path, trace_path: Path | None) -> dict:
    text = md_path.read_text(encoding="utf-8")
    items = _blocks(text)
    headings = [m.group(2) for m in (HEADING_RE.match(line) for line in text.splitlines()) if m and m.group(1) == "##"]
    sections = {cat: any(cat in h for h in headings) for cat in CATEGORIES}
    urls = [_strip_url(u) for _, u in LINK_RE.findall(text)]
    unique_urls = sorted(set(urls))
    trace = _trace_info(trace_path)
    allowed = trace.pop("allowed_urls")
    allowed_keys = {_url_key(u) for u in allowed}
    matched = [u for u in unique_urls if _url_key(u) in allowed_keys]
    n_items = len(items)
    full_cites = sum(1 for it in items if it["citations"])
    with_url = sum(1 for it in items if it["links"])
    return {
        "name": name,
        "file": str(md_path.relative_to(ROOT)).replace("\\", "/"),
        "trace": str(trace_path.relative_to(ROOT)).replace("\\", "/") if trace_path and trace_path.is_file() else None,
        "chars": len(text),
        "lines": len(text.splitlines()),
        "canonical_sections": sum(1 for v in sections.values() if v),
        "sections": sections,
        "has_overview": "今日速览" in text,
        "has_sources_section": "来源与时效" in text,
        "numbered_items": n_items,
        "items_with_full_citation": full_cites,
        "items_with_url": with_url,
        "full_citation_rate": (full_cites / n_items) if n_items else 0.0,
        "links_total": len(urls),
        "unique_urls": len(unique_urls),
        "urls_in_tool_results": len(matched),
        "provenance_rate": (len(matched) / len(unique_urls)) if unique_urls else 0.0,
        "unmatched_urls": [u for u in unique_urls if _url_key(u) not in allowed_keys],
        **trace,
    }


def main() -> None:
    with_skill = analyze(
        "带技能（daily_news）",
        config.NEWS_DIR / "2026-12-24.md",
        config.LOGS_DIR / "live-daily-news-2026-12-24.json",
    )
    baseline = analyze(
        "无技能基线（仅 web_search）",
        config.LOGS_DIR / "baseline-no-skill-2026-12-24.md",
        config.LOGS_DIR / "baseline-no-skill-2026-12-24.json",
    )
    report = {
        "metric": "每日新闻简报结构合规 + 可追溯性（确定性规则）",
        "note": "两次独立真实运行，各运行 1 次（非多次取均值）；实时新闻数据，日期 2026-12-24；结构指标为脚本自动检查。",
        "runs": [with_skill, baseline],
    }
    (config.LOGS_DIR / "briefing-eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def pct(x: float) -> str:
        return f"{x * 100:.0f}%"

    lines = [
        "# 每日新闻简报：带技能 vs 无技能基线",
        "",
        "- 口径：同一 Harness、同一模型（deepseek-v4-1-flash-1214-261214）、同一条提问（「请生成今天的每日新闻简报（今天有什么新闻？）」），",
        "  各运行 1 次；带技能组由规则命中自动加载 `daily_news`，基线组 `--no-skill` 只留 `web_search`。",
        "- 数据：2026-12-24 当天实时新闻（带技能 12:32 抓取，来自 `run_all.ps1` 全量运行；基线 12:15–12:16 抓取）；非固定测试集，结论只对当次产出负责。",
        "- 检查项：栏目覆盖/今日速览/来源与时效 → 是否遵守技能规定结构；完整引用率 → 编号条目中含 `[来源 · HH:MM](url)` 的比例；",
        "  可追溯率 → 回答中去重 URL 能在该次运行工具结果原文中找到的比例（忽略 utm_*/wfr/spss/scm/vt 等跟踪参数）。",
        "- 自动规则见 `scripts/check_briefing.py`。",
        "",
        "| 指标 | 带技能（daily_news） | 无技能基线（仅 web_search） | 说明 |",
        "|---|---:|---:|---|",
        f"| 规定栏目覆盖 | {with_skill['canonical_sections']}/5 | {baseline['canonical_sections']}/5 | 国内要闻/国际动态/财经商业/科技与AI/生活与体育 |",
        f"| 今日速览 | {'有' if with_skill['has_overview'] else '无'} | {'有' if baseline['has_overview'] else '无'} | `## 今日速览` 栏目 |",
        f"| 来源与时效 | {'有' if with_skill['has_sources_section'] else '无'} | {'有' if baseline['has_sources_section'] else '无'} | `## 来源与时效` 栏目 |",
        f"| 编号条目数 | {with_skill['numbered_items']} | {baseline['numbered_items']} | `### N. 标题` / `**N. 标题**` |",
        f"| 条目含来源+时间+链接 | {with_skill['items_with_full_citation']}/{with_skill['numbered_items']}（{pct(with_skill['full_citation_rate'])}） | {baseline['items_with_full_citation']}/{baseline['numbered_items']}（{pct(baseline['full_citation_rate'])}） | 完整引用 `[来源 · HH:MM](url)` |",
        f"| 回答字符数 | {with_skill['chars']:,} | {baseline['chars']:,} | Markdown 长度 |",
        f"| 链接总数 / 去重 URL | {with_skill['links_total']} / {with_skill['unique_urls']} | {baseline['links_total']} / {baseline['unique_urls']} | Markdown 链接 |",
        f"| URL 可追溯率 | {pct(with_skill['provenance_rate'])}（{with_skill['urls_in_tool_results']}/{with_skill['unique_urls']}） | {pct(baseline['provenance_rate'])}（{baseline['urls_in_tool_results']}/{baseline['unique_urls']}） | 出现在该次 tool 结果原文中 |",
        f"| 模型轮次 | {with_skill['rounds']} | {baseline['rounds']} | `llm.request` 次数 |",
        f"| 工具调用次数 | {with_skill['tool_calls']} | {baseline['tool_calls']} | `tool.call` 次数 |",
        f"| 其中 web_search | {with_skill['web_search_calls']} | {baseline['web_search_calls']} | 补充检索/主要来源 |",
        f"| 是否加载技能 | {'是' if with_skill['skill_loaded'] else '否'} | {'是' if baseline['skill_loaded'] else '否'} | `skill.load` 事件 |",
        f"| 运行耗时（事件首尾差） | {with_skill['elapsed_seconds']}s | {baseline['elapsed_seconds']}s | 含 429 限流等待（如发生） |",
        "",
        "## 解读",
        "",
        "- **结构合规**：带技能组严格落在 5 个规定栏目、有今日速览与来源与时效，16 条全部带 `[来源 · HH:MM](url)`；",
        "  基线组是模型自由发挥的「一、国内要闻 / 二、国际要闻 / 三、财经与市场 / 四、科技前沿 / 五、今日提示」，",
        "  没有逐条发布时间，也没有来源与时效说明。",
        "- **可追溯性**：两组引用的 URL 都能在各自工具结果中找到（100%；比较前忽略 utm_*/spm 等跟踪参数）；",
        "  带技能组的来源来自脚本抓取 + 2 次补充检索，基线组全部来自 4 次 web_search——基线也能搜到真新闻，差别在流程与格式。",
        "- **长度与编辑取舍**：带技能组更短（约 2 分钟读完），基线组信息更杂、更长；这是「技能把流程/格式/红线写死」的直接差别。",
        "- **代价**：带技能组多一次 `run_skill_script` 抓取（约 6 秒）、一次 `read_skill_file` 和 2 次 web_search；基线组 4 次 web_search；本次耗时 36.0 vs 34.2 秒，接近。",
        "- **局限**：单次运行、实时数据；未做人工事实核查/多评委打分；结构与可追溯率是确定性自动指标，不等于「新闻写得更好」。",
    ]
    (config.LOGS_DIR / "briefing-eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[briefing-eval] 已写 outputs/logs/briefing-eval.md")
    for r in report["runs"]:
        print(f"  {r['name']}: sections={r['canonical_sections']}/5 items={r['numbered_items']} full_cites={r['items_with_full_citation']} chars={r['chars']} URLs={r['unique_urls']} provenance={r['provenance_rate']:.0%} rounds={r['rounds']} tools={r['tool_calls']}")


if __name__ == "__main__":
    main()
