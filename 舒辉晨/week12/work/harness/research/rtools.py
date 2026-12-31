"""投研工具函数（移植自 ../code/tools/）：统一返回 {ok, content, error_type, data?}。

与 harness 工具层（tools.py）的区别：这里是纯函数，给团队流程代码直接调用；
tools.py 里的同名工具只是把 content 包一层给模型看。两边共用同一份实现。
"""
from __future__ import annotations

import ast
import operator
import time

from . import corpus


def _ok(content: str, t0: float, **extra) -> dict:
    return {"ok": True, "content": content, "error_type": None,
            "latency_ms": int((time.perf_counter() - t0) * 1000), **extra}


def _err(content: str, error_type: str, t0: float) -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": int((time.perf_counter() - t0) * 1000)}


def search_report(query: str, company: str = "", year: str = "", top_k: int = 5) -> dict:
    """年报关键词检索：返回带 company/year/page/section/literal/score/text 的 data 列表。"""
    t0 = time.perf_counter()
    if not (query or "").strip():
        return _err("query 不能为空", "bad_args", t0)
    hits = corpus.search(query, company=company, year=str(year or ""), top_k=top_k)
    if not hits:
        return _ok(f"查不到与「{query}」相关的段落（company={company or '全部'}，year={year or '全部'}）。"
                   "请如实说明查不到，不要用记忆补充。", t0, data=[])
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"[{i}] {h['company']} {h['year']}年 第{h['page']}页 · {h['section']}\n    {h['text']}")
    return _ok("\n".join(lines), t0, data=hits)


def query_graph(question: str, year: str = "") -> dict:
    """图谱一跳查询：返回与问句中实体直接相连的边。"""
    t0 = time.perf_counter()
    if not (question or "").strip():
        return _err("question 不能为空", "bad_args", t0)
    edges = corpus.query_graph(question, year=str(year or ""))
    if not edges:
        return _ok("图谱里没有与问句中实体直接相连的边（实体没认出来，或该年份没有披露）。", t0, data=[])
    lines = []
    for e in edges:
        page = f"第{e['page']}页" if e["page"] else "页码未定位"
        y = e["year"] or "年份未标注"
        lines.append(f"{e['src']} -[{e['rel']}]-> {e['dst']}（{e['doc']} {y}，{page}）"
                     f"\n    证据：{e['evidence']}")
    return _ok("\n".join(lines), t0, data=edges)


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError(f"不支持的表达式元素：{type(node).__name__}")


def calculate(expression: str) -> dict:
    """安全计算器：ast 白名单，只放行数字与 + - * / // % **。"""
    t0 = time.perf_counter()
    try:
        value = _eval(ast.parse(expression or "", mode="eval"))
    except ZeroDivisionError:
        return _err("除数为 0", "exec_error", t0)
    except (SyntaxError, ValueError) as e:
        return _err(f"表达式不合法：{e}（只支持数字与 + - * / // % **）", "bad_args", t0)
    return _ok(f"{value:.6g}", t0, value=value)


def lookup_item_text(company: str, year: str, name: str) -> str:
    """给人/模型看的行项目取数结果（带页码，或说明为什么取不到）。"""
    if name not in corpus.LINE_ITEMS:
        return (f"菜单里没有「{name}」。可选（11 项）：" + "、".join(corpus.LINE_ITEMS)
                + "。请从菜单里原样选名。")
    if company not in corpus.companies():
        return f"语料里没有公司「{company}」。只有：{'、'.join(corpus.companies())}。"
    if str(year) not in corpus.years():
        return f"语料里没有 {year} 年的年报。只有：{'、'.join(corpus.years())} 年。"
    hit = corpus.lookup_item(company, str(year), name)
    if not hit:
        return (f"没取到：{company} {year} 年的「{name}」没有匹配到（该年可取的有："
                f"{'、'.join(corpus.available_items(company, str(year))) or '无'}）。如实说明缺口，不要补数字。")
    unit = "%" if hit["value"].endswith("%") else ""
    return (f"{company} {year} 年 {hit['name']} = {hit['value']}{unit}"
            f"（年报标签：{hit['label']}，第 {hit['page']} 页，块类型 {hit['block_type']}）")


def available_items_text(company: str, year: str) -> str:
    if company not in corpus.companies():
        return f"语料里没有公司「{company}」。只有：{'、'.join(corpus.companies())}。"
    if str(year) not in corpus.years():
        return f"语料里没有 {year} 年的年报。只有：{'、'.join(corpus.years())} 年。"
    got = corpus.available_items(company, str(year))
    miss = [n for n in corpus.LINE_ITEMS if n not in got]
    line = f"{company} {year} 年可取 {len(got)}/{len(corpus.LINE_ITEMS)} 项：{'、'.join(got)}"
    if miss:
        line += f"；取不到：{'、'.join(miss)}"
    return line


def overview_text() -> str:
    """演示语料总览：公司、年份、菜单、每个公司×年份的可取项（规划者/分析师开局用）。"""
    lines = [
        f"公司：{'、'.join(corpus.companies())}；年份：{'、'.join(corpus.years())} 年",
        f"行项目菜单（{len(corpus.LINE_ITEMS)} 项）：{'、'.join(corpus.LINE_ITEMS)}",
    ]
    for company in corpus.companies():
        for year in corpus.years():
            lines.append("  " + available_items_text(company, year))
    return "\n".join(lines)
