"""
子代理（研究员）：一张独立的小图，负责「一家公司」的检索与取数。

这就是「subagent」在 LangGraph 里的第一层含义：
    子代理自己是一张 StateGraph（有自己的状态、自己的节点、自己的边），
    编译后作为一个「节点」挂进父图。父图只关心它「交回什么结果」，
    不关心它内部有几个节点、怎么跑。

本子代理内部两个节点：
    retrieve → analyze
  - retrieve：按行项目查年报（RAG）+ 查图谱（KG），只把「结论 + 出处」写进 local_evidence；
  - analyze ：按表头精确取数，再算同一家公司内部的派生值（比率、跨年同比）。

跨公司的派生值（倍数、百分点差）子代理算不了——它只看得到自己这一家，
所以留在父图的汇总者（synthesize）里做。这是一个很好的分工例子：
「子代理做局部的、能独立完成的活；需要全局视野的活留给父图」。
"""

from __future__ import annotations

import re

from langgraph.graph import END, START, StateGraph

from common import corpus
from tools import calc_tool, graph_tools, report_tools

from .state import ResearcherState

MAX_EVIDENCE = 12      # 每路子代理最多留几条证据

# 同一家公司同一年，两个行项目算一个比率：(说明, 分子, 分母, 单位)
RATIOS = [
    ("研发投入占营业收入比例（计算）", "研发投入金额", "营业收入", "%"),
    ("归母净利率（计算）", "归母净利润", "营业收入", "%"),
    ("研发投入资本化率（计算）", "研发投入资本化金额", "研发投入金额", "%"),
]


# ---------------------------------------------------------------- 小工具

def _unit(value: str, label: str) -> str:
    if value.endswith("%"):
        return ""
    if "（元/股）" in label:
        return "元/股"
    return "元" if "（元）" in label else ""


def _fmt(value: str, unit: str) -> str:
    return f"{value}{unit}" if unit == "%" else (f"{value} {unit}" if unit else value)


def _num(value: str) -> str:
    """把「7,836,223,365.82」「7.53%」变成计算器能吃的数字串。"""
    return value.replace(",", "").rstrip("%")


def _best_line(text: str, query: str) -> str:
    """从一段原文里挑出最能回答 query 的那一行（命中最多、覆盖够才留）。"""
    q = {t for t in corpus.tokenize(query) if len(t) >= 2}
    lines = [l.strip() for part in text.split("\n")
             for l in re.split(r"(?<=[。；])", part) if l.strip()]
    best, hits = "", 0
    for l in lines:
        n = sum(1 for t in q if t in corpus.tokenize(l))
        if n > hits or (n == hits and n and len(l) < len(best)):
            best, hits = l, n
    if hits < 2 or hits / max(1, len(q)) < 0.3:
        return ""
    return best[:90] + ("…" if len(best) > 90 else "")


# ---------------------------------------------------------------- 子代理节点

def _retrieve(state: ResearcherState) -> dict:
    """一路检索：按派给我的行项目查这家公司的年报，再查它的图谱关系。"""
    company = state["company"]
    years = state["years"]
    line_items = state["line_items"]
    question = state["task_question"]

    evidence, rag_seen, kg_seen = [], set(), set()

    for item in line_items:
        for year in years:
            res = report_tools.search_report(query=item, company=company, year=year, top_k=3)
            for hit in res.get("data", [])[:2]:
                text = _best_line(hit["text"], item)
                key = (hit["company"], hit["year"], hit["page"], text)
                if not text or key in rag_seen:
                    continue
                rag_seen.add(key)
                evidence.append({
                    "source": "rag", "company": hit["company"], "year": hit["year"],
                    "page": hit["page"], "section": hit["section"], "text": text,
                })

    # 问题可能只说「两家公司」：把公司名补进去，图谱的实体才认得出来。
    text = question + " " + company
    for year in years:
        res = graph_tools.query_graph(question=text, year=year)
        for e in res.get("data", []):
            key = (e["src"], e["rel"], e["dst"], e["year"])
            if key in kg_seen:
                continue
            kg_seen.add(key)
            evidence.append({
                "source": "graph", "company": e["doc"], "year": e["year"], "page": e["page"],
                "section": e["rel"], "rel": e["rel"], "src": e["src"], "dst": e["dst"],
                "text": f"{e['src']} -[{e['rel']}]-> {e['dst']}；证据：{e['evidence'][:60]}",
            })

    return {"local_evidence": evidence[:MAX_EVIDENCE]}


def _derived_within(company: str, items: list[dict], years: list[str]) -> list[dict]:
    """一家公司内部能算的派生值：同公司同年的比率 + 同公司跨年的同比/百分点差。"""
    idx = {(i["company"], i["year"], i["name"]): i for i in items}
    names = list(dict.fromkeys(i["name"] for i in items))
    calcs = []

    def cite(*rows: dict) -> str:
        return "、".join(f"{r['company']} {r['year']} 年报第{r['page']}页" for r in rows)

    def add(desc: str, expr: str, unit: str, sources: str) -> None:
        res = calc_tool.calculate(expr)
        if res["ok"]:
            calcs.append({"desc": desc, "expr": expr, "value": f"{float(res['content']):.2f}",
                          "unit": unit, "sources": sources})

    # 1) 同公司同一年：固定组合算比率
    for (_c, year, name), it in list(idx.items()):
        for desc, numerator, denominator, unit in RATIOS:
            den = idx.get((_c, year, denominator))
            if name == numerator and den:
                add(f"{_c} {year} 年{desc}", f"{_num(it['value'])} / {_num(den['value'])} * 100",
                    unit, cite(it, den))

    # 2) 同公司跨年：金额算同比增减，比例算差值（百分点）
    for name in names:
        got = [idx[(company, y, name)] for y in years if (company, y, name) in idx]
        if len(got) < 2:
            continue
        prev, cur = got[0], got[-1]         # years 是升序的
        if prev["value"].endswith("%"):
            add(f"{company} {cur['year']} 年{name}比 {prev['year']} 年",
                f"{_num(cur['value'])} - {_num(prev['value'])}", "个百分点", cite(prev, cur))
        elif float(_num(prev["value"])) > 0 and float(_num(cur["value"])) > 0:
            add(f"{company} {cur['year']} 年{name}同比",
                f"({_num(cur['value'])} - {_num(prev['value'])}) / {_num(prev['value'])} * 100",
                "%", cite(prev, cur))
    return calcs


def _analyze(state: ResearcherState) -> dict:
    """按表头精确取数，算内部派生值，然后把「这家公司的汇报」交给父图。"""
    company = state["company"]
    years = state["years"]
    line_items = state["line_items"]

    items, lookup_evidence, missing = [], [], []
    for name in line_items:
        for year in years:
            found = corpus.lookup_item(company, year, name)
            if not found:
                missing.append(f"{company} {year} 年的{name}")
                continue
            items.append({
                "company": company, "year": year, "name": name, "label": found["label"],
                "value": found["value"], "unit": _unit(found["value"], found["label"]),
                "page": found["page"],
            })
            lookup_evidence.append({
                "source": "lookup", "company": company, "year": year, "page": found["page"],
                "section": found["label"], "text": f"{found['label']}：{found['value']}",
            })

    calcs = _derived_within(company, items, years)
    result = {
        "company": company,
        "items": items,
        "calcs": calcs,
        "evidence": state["local_evidence"] + lookup_evidence,
        "missing": missing,
    }
    log = (f"子代理[{company}]：取到 {len(items)} 个数字，算出 {len(calcs)} 个派生值"
           if line_items else f"子代理[{company}]：没有要取的行项目")
    # results / log 是父图的键（子代理状态里没有），LangGraph 会把它们原样带回父图；
    # local_numbers 是子代理私有字段，父图里没有同名键，会被忽略。
    return {"local_numbers": {"items": items, "calcs": calcs},
            "results": [result], "log": [log]}


# ---------------------------------------------------------------- 子代理图

def build_researcher():
    """返回编译好的子代理（子图）。父图会把它当做一个节点挂上去。"""
    g = StateGraph(ResearcherState)
    g.add_node("retrieve", _retrieve)
    g.add_node("analyze", _analyze)
    g.add_edge(START, "retrieve")
    g.add_edge("retrieve", "analyze")
    g.add_edge("analyze", END)
    return g.compile()
