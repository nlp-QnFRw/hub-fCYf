"""投研规则与确定性角色逻辑（移植自 ../code/multi_agent/nodes.py 的非 LLM 部分）。

这里只放「不调模型」的东西：范围判定、关键词挑项、精确取数与派生值、离线撰稿模板、四条审查规则。
需要模型的三处（规划、挑行项目、撰稿）在团队流程里通过 dispatch 子代理完成，见 team.py。
"""
from __future__ import annotations

import re

from . import corpus, rtools

MAX_LOOPS = 2          # 审查最多退回几次
MAX_ITEMS = 5          # 一次最多取几个行项目
MAX_EVIDENCE = 12      # 每路检索最多留几条

# 离线挑行项目：显示名 -> (命中词, 排除词)
ITEM_KEYWORDS = {
    "营业收入": (("营业收入", "营收", "收入"), ()),
    "归母净利润": (("净利润", "盈利"), ()),
    "扣非归母净利润": (("扣非",), ()),
    "总资产": (("总资产", "资产规模"), ()),
    "归母净资产": (("净资产",), ("净资产收益率",)),
    "经营活动现金流净额": (("现金流", "经营活动"), ()),
    "研发投入金额": (("研发投入", "研发"), ()),
    "研发投入占营业收入比例": (("研发", "占比", "比例"), ()),
    "研发投入资本化金额": (("资本化",), ()),
    "基本每股收益": (("每股收益", "EPS"), ()),
    "加权平均净资产收益率": (("净资产收益率", "ROE"), ()),
}

# 同一家公司同一年，两个行项目算一个比率：(说明, 分子, 分母, 单位)
RATIOS = [
    ("研发投入占营业收入比例（计算）", "研发投入金额", "营业收入", "%"),
    ("归母净利率（计算）", "归母净利润", "营业收入", "%"),
    ("研发投入资本化率（计算）", "研发投入资本化金额", "研发投入金额", "%"),
]

RELATION_HINTS = ("关系", "控股", "实际控制", "集团", "背景", "母公司", "股东", "谁控制")
COMPARE_HINTS = ("对比", "比较", "相比", "哪家", "谁")
GENERIC_COMPANY = ("公司", "两家", "各自", "它们", "双方", "哪家")
# 前瞻性表述：规划阶段据此拒答，审查阶段据此退回——材料里只有历史数据。
FORWARD_WORDS = ("预计", "预测", "明年", "未来", "将会", "有望")

# 稿子里要核验的数字：带小数点的数值（金额 / 每股收益 / 百分比），含负号；整数（年份）不查
_NUMBER = re.compile(r"-?\d[\d,]*\.\d+%?")


# ---------------------------------------------------------------- 格式化与解析

def unit_of(value: str, label: str) -> str:
    if value.endswith("%"):
        return ""
    if "（元/股）" in label:
        return "元/股"
    return "元" if "（元）" in label else ""


def fmt(value: str, unit: str) -> str:
    return f"{value}{unit}" if unit == "%" else (f"{value} {unit}" if unit else value)


def num(value: str) -> str:
    """把「7,836,223,365.82」「7.53%」变成计算器能吃的数字串。"""
    return value.replace(",", "").rstrip("%")


def parse_json(text: str | None) -> dict | None:
    """取第一个 { 到最后一个 } 之间的部分再解析；失败返回 None。"""
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    import json
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def best_line(text: str, query: str) -> str:
    """从一段原文里挑出最能回答 query 的那一行（只留结论，不把原文整段塞进状态）。"""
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


# ---------------------------------------------------------------- 规划（范围判定）

def unsupported_reasons(question: str, detected: list[str]) -> list[str]:
    """问题要的东西材料里没有的：年份、股票代码、没点名公司、前瞻性判断。"""
    out = []
    for y in re.findall(r"20\d{2}", question):
        if y not in corpus.years() and f"{y} 年" not in out:
            out.append(f"{y} 年")
    codes = {d["meta"]["stock_code"] for d in corpus.load_corpus()}
    for code in re.findall(r"(?<!\d)\d{6}(?!\d)", question):
        if code not in codes and f"{code}（材料里没有）" not in out:
            out.append(f"{code}（材料里没有）")
    if not detected and not any(w in question for w in GENERIC_COMPANY):
        out.append("问题没有点名材料里的公司")
    if any(w in question for w in FORWARD_WORDS):
        out.append("前瞻性判断（材料只有历史数据）")
    return out


def detect_scope(question: str) -> dict:
    """从问题里认出公司与年份；没提年份按最新一年；同时算出覆盖不到的原因。"""
    companies = corpus.detect_companies(question)
    years = corpus.detect_years(question)
    return {
        "companies": companies or corpus.companies(),
        "years": years or [corpus.years()[-1]],
        "unsupported": unsupported_reasons(question, companies),
    }


def match_company_name(name: str) -> str | None:
    """把模型给的公司名对到语料里的公司：全名、代码、或简称前缀。"""
    if len(name) < 2:
        return None
    for doc in corpus.load_corpus():
        meta = doc["meta"]
        if name in (meta["company_name"], meta["stock_code"]) or meta["company_name"].startswith(name):
            return meta["company_name"]
    return None


def merge_scope(scope: dict, data: dict) -> dict:
    """模型给的公司/年份先对齐到语料，对不上的记进 unsupported。"""
    unsupported = list(scope["unsupported"])
    companies = []
    for raw in data.get("companies") or []:
        name = str(raw).strip()
        hit = match_company_name(name)
        if hit and hit not in companies:
            companies.append(hit)
        elif not hit and name:
            unsupported.append(f"{name}（材料里没有）")
    years = []
    for raw in data.get("years") or []:
        found = re.findall(r"20\d{2}", str(raw))
        y = found[0] if found else ""
        if y in corpus.years() and y not in years:
            years.append(y)
        elif y:
            unsupported.append(f"{y} 年")
    return {"companies": companies or scope["companies"], "years": sorted(years) or scope["years"],
            "unsupported": list(dict.fromkeys(unsupported))}


def wants_relation(question: str, scope: dict) -> bool:
    if any(w in question for w in RELATION_HINTS):
        return True
    return len(scope["companies"]) > 1 and any(w in question for w in COMPARE_HINTS)


def menu(scope: dict) -> list[str]:
    """范围内能取到的行项目名（给模型看的菜单，顺序固定）。"""
    got = set()
    for company in scope["companies"]:
        for year in scope["years"]:
            got.update(corpus.available_items(company, year))
    return [n for n in corpus.LINE_ITEMS if n in got]


# ---------------------------------------------------------------- 挑行项目

def _hit(question: str, words: tuple, exclude: tuple) -> bool:
    return any(w in question for w in words) and not any(w in question for w in exclude)


def pick_items_offline(question: str, scope: dict) -> tuple[list[str], str]:
    """离线挑项：关键词命中 + 排除词。返回 (名字列表, 怎么挑的)。"""
    items_menu = menu(scope)
    names = [n for n in corpus.LINE_ITEMS if n in items_menu and _hit(question, *ITEM_KEYWORDS[n])]
    return names[:MAX_ITEMS], "按关键词挑行项目"


def heuristic_plan(question: str, scope: dict) -> list[str]:
    names = pick_items_offline(question, scope)[0]
    plan = [f"各自的{n}是多少？" for n in names[:2]]
    if wants_relation(question, scope):
        plan.append("这些公司之间是什么关系？")
    return plan


def normalize_model_items(raw_items, items_menu: list[str]) -> list[str] | None:
    """把模型选的行项目对齐到菜单：支持显示名或年报标签原文，去重并截到 MAX_ITEMS。

    模型返回的不是列表时返回 None（调用方决定是否退回关键词兜底）。
    """
    if not isinstance(raw_items, list):
        return None
    by_label = {label: name for name, label in corpus.LINE_ITEMS.items()}
    names = []
    for n in raw_items:
        key = n if n in items_menu else by_label.get(str(n).strip())
        names.append(key if key in items_menu else None)
    return list(dict.fromkeys(n for n in names if n))[:MAX_ITEMS]


# ---------------------------------------------------------------- 取数与派生值

def derive(items: list[dict], scope: dict) -> list[dict]:
    """用计算器算派生值：同公司同年比率、两家公司同年倍数/差值、同公司跨年同比。"""
    idx = {(i["company"], i["year"], i["name"]): i for i in items}
    names = list(dict.fromkeys(i["name"] for i in items))
    calcs = []

    def cite(*rows: dict) -> str:
        return "、".join(f"{r['company']} {r['year']} 年报第{r['page']}页" for r in rows)

    def add(desc: str, expr: str, unit: str, sources: str) -> None:
        res = rtools.calculate(expr)
        if res["ok"]:
            calcs.append({"desc": desc, "expr": expr, "value": f"{float(res['content']):.2f}",
                          "unit": unit, "sources": sources})

    # 1) 同公司同年比率
    for (company, year, name), it in list(idx.items()):
        for desc, numerator, denominator, unit in RATIOS:
            den = idx.get((company, year, denominator))
            if name == numerator and den:
                add(f"{company} {year} 年{desc}", f"{num(it['value'])} / {num(den['value'])} * 100",
                    unit, cite(it, den))

    # 2) 两家公司同年：金额算倍数，比例算差值（百分点）
    if len(scope["companies"]) > 1:
        a, b = scope["companies"][:2]
        for year in scope["years"]:
            for name in names:
                x, y = idx.get((a, year, name)), idx.get((b, year, name))
                if not (x and y):
                    continue
                if x["value"].endswith("%"):
                    add(f"{year} 年{name}：{b} 比 {a} 高", f"{num(y['value'])} - {num(x['value'])}",
                        "个百分点", cite(x, y))
                elif float(num(x["value"])) and float(num(y["value"])):
                    add(f"{year} 年{name}：{b} 约为 {a} 的倍数", f"{num(y['value'])} / {num(x['value'])}",
                        "倍", cite(x, y))

    # 3) 同公司跨年：金额算同比，比例算差值（百分点）
    for company in scope["companies"]:
        for name in names:
            got = [idx[(company, y, name)] for y in scope["years"] if (company, y, name) in idx]
            if len(got) < 2:
                continue
            prev, cur = got[0], got[-1]
            if prev["value"].endswith("%"):
                add(f"{company} {cur['year']} 年{name}比 {prev['year']} 年",
                    f"{num(cur['value'])} - {num(prev['value'])}", "个百分点", cite(prev, cur))
            elif float(num(prev["value"])) > 0 and float(num(cur["value"])) > 0:
                add(f"{company} {cur['year']} 年{name}同比",
                    f"({num(cur['value'])} - {num(prev['value'])}) / {num(prev['value'])} * 100",
                    "%", cite(prev, cur))
    return calcs


def collect_numbers(names: list[str], scope: dict) -> tuple[list[dict], list[dict], list[str]]:
    """按菜单精确取数：返回 (numbers.items, 新增 lookup 证据, missing 列表)。"""
    items, evidence, missing = [], [], []
    for name in names:
        for company in scope["companies"]:
            for year in scope["years"]:
                found = corpus.lookup_item(company, year, name)
                if not found:
                    missing.append(f"{company} {year} 年的{name}")
                    continue
                items.append({
                    "company": company, "year": year, "name": name, "label": found["label"],
                    "value": found["value"], "unit": unit_of(found["value"], found["label"]),
                    "page": found["page"],
                })
                evidence.append({
                    "source": "lookup", "company": company, "year": year, "page": found["page"],
                    "section": found["label"], "text": f"{found['label']}：{found['value']}",
                })
    return items, evidence, missing


# ---------------------------------------------------------------- 撰稿与拒答

def refusal_reason(state: dict) -> str:
    scope = state["scope"]
    if scope["unsupported"]:
        return (f"演示材料只有 {'、'.join(corpus.companies())} 的 {'、'.join(corpus.years())} 年年报，"
                f"覆盖不到：{'、'.join(scope['unsupported'])}。")
    if not state["numbers"]["items"]:
        return f"材料里没有能回答这个问题的行项目（能取的只有：{'、'.join(menu(scope))}）。"
    return ""


def relation_line(evidence: list[dict], scope: dict) -> str:
    edges = [e for e in evidence if e.get("source") == "graph"]
    parts, ultimate = [], set()
    for company in scope["companies"]:
        for rel, word in (("CONTROL", "控股股东"), ("ULTIMATE_CONTROL", "实际控制人")):
            hit = next((e for e in edges if e.get("company") == company and e.get("rel") == rel), None)
            if hit:
                parts.append(f"{company}的{word}为{hit['src']}")
                if rel == "ULTIMATE_CONTROL":
                    ultimate.add(hit["src"])
    if not parts:
        return ""
    head = f"两家公司同属{ultimate.pop()}体系，" if len(ultimate) == 1 and len(scope["companies"]) > 1 else ""
    return f"- 关系：{head}{'，'.join(parts)}。（来源：图谱）"


def offline_draft(state: dict) -> str:
    """离线撰稿：第 1 稿故意犯两个错（删出处 + 编造毛利率），第 2 稿补齐。"""
    scope, numbers = state["scope"], state["numbers"]
    title = f"# {'、'.join(scope['companies'])} {'、'.join(scope['years'])} 年报数据"
    item_lines = []
    for name in state["analysis"]["items"]:
        rows = [it for it in numbers["items"] if it["name"] == name]
        if not rows:
            continue
        body = "；".join(f"{r['company']} {r['year']} 年 {fmt(r['value'], r['unit'])}" for r in rows)
        src = "；".join(f"{r['company']} {r['year']} 年报第{r['page']}页" for r in rows)
        item_lines.append(f"- {name}：{body}。（来源：{src}）")

    if state["loop_count"] == 0:
        made_up = "30.00%" + (" 与 25.00%" if len(scope["companies"]) > 1 else "")
        first = item_lines[0].split("（来源：")[0] + "。"
        return "\n".join([title, "", first, *item_lines[1:],
                          f"- 补充结论：{'、'.join(scope['companies'])}的毛利率为{made_up}。"])

    lines = []
    if wants_relation(state["question"], scope):
        relation = relation_line(state["evidence"], scope)
        if relation:
            lines.append(relation)
    lines += item_lines
    lines += [f"- {c['desc']}：{fmt(c['value'], c['unit'])}。（来源：{c['sources']}）"
              for c in numbers["calcs"]]
    missing = state["analysis"].get("missing") or []
    if missing:
        lines.append(f"- 缺口：{'、'.join(missing)}在演示语料里没取到。（来源：演示语料）")
    return "\n".join([title, "", *lines])


def reviewer_rules(draft: str, scope: dict, evidence: list[dict], numbers: dict) -> dict:
    """四条确定性规则：数值可追溯、结论带出处、有数的公司被提到、无前瞻性词。"""
    refusal = draft.strip().startswith("无法回答")

    texts = [e["text"] for e in evidence]
    texts += [it["value"] for it in numbers["items"]]
    texts += [c["value"] + ("%" if c["unit"] == "%" else "") for c in numbers["calcs"]]
    known = set(_NUMBER.findall(" ".join(texts)))

    issues = [f"数字 {m.group(0)} 在证据里找不到" for m in _NUMBER.finditer(draft)
              if m.group(0) not in known]
    issues += [f"这条结论没有出处：{line.strip()[:24]}…" for line in draft.splitlines()
               if line.strip().startswith("- ") and "来源" not in line]
    if not refusal:
        covered = {it["company"] for it in numbers["items"]}
        issues += [f"没有提到 {c}" for c in scope["companies"] if c in covered and c not in draft]
    issues += [f"出现前瞻性表述「{w}」，材料里只有历史数据" for w in FORWARD_WORDS if w in draft]
    return {"passed": not issues, "issues": issues}


def route_after_review(review: dict, loop_count: int) -> str:
    if review.get("passed") or loop_count >= MAX_LOOPS:
        return "end"
    return "writer"
