"""
汇总者（synthesize）+ 审查者（reviewer）。

汇总者是父图里的「收尾角色」：
  - 它等所有子代理都跑完（图上用 add_edge("researcher", "synthesize") 保证这一点），
    然后把各子代理的汇报拍平成一份全局证据/数字清单；
  - 跨公司的派生值（倍数、百分点差）在这里算——因为子代理只看得到自己那一家；
  - 最后按离线模板 / 真模型两种方式撰稿。

审查者复用母版的四条确定性规则：数字有出处、结论带来源、公司覆盖、无前瞻性表述。
不通过就退回汇总者重写（loop_count 加 1，有上限，防死循环）。
"""

from __future__ import annotations

import re

from common import corpus, llm_client
from tools import calc_tool

MAX_LOOPS = 2          # 审查最多退回几次
FORWARD_WORDS = ("预计", "预测", "明年", "未来", "将会", "有望")

# 稿子里要核验的数字：带小数点的数值（金额 7,836,223,365.82、EPS 1.297、百分比 7.53%），含负号。
_NUMBER = re.compile(r"-?\d[\d,]*\.\d+%?")

RELATION_HINTS = ("关系", "控股", "实际控制", "集团", "背景", "母公司", "股东", "谁控制")
COMPARE_HINTS = ("对比", "比较", "相比", "哪家", "谁")

WRITER_PROMPT = """你是投研小组的撰稿人。写一段结论，严格遵守：
1. 只用「数字」里给出的数值，原样写，不要换算单位（如亿元）、不要补充别的数字；
2. 每条结论单独一行，以「- 」开头，行尾用「（来源：…）」标注出处
   （公司 年份 年报第N页，或「图谱」，或「按上表数字计算」）；
3. 不写预计、预测、明年这类前瞻性判断；
4. 材料答不了时只输出一行「无法回答：<原因>」，不写任何数字。"""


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
    return value.replace(",", "").rstrip("%")


def _wants_relation(question: str, scope: dict) -> bool:
    if any(w in question for w in RELATION_HINTS):
        return True
    return len(scope["companies"]) > 1 and any(w in question for w in COMPARE_HINTS)


# ---------------------------------------------------------------- 拍平 + 跨公司派生值

def _flatten(results: list[dict], scope: dict) -> dict:
    """把各子代理的汇报拍平成全局清单，再补算跨公司派生值。"""
    evidence, items, calcs, missing = [], [], [], []
    for r in results:
        evidence += r["evidence"]
        items += r["items"]
        calcs += r["calcs"]
        missing += r["missing"]
    calcs = calcs + _derived_cross(items, scope)
    return {"evidence": evidence, "numbers": {"items": items, "calcs": calcs}, "missing": missing}


def _derived_cross(items: list[dict], scope: dict) -> list[dict]:
    """跨公司的派生值：两家公司同一年，金额算倍数、比例算差值（百分点）。"""
    if len(scope["companies"]) < 2:
        return []
    a, b = scope["companies"][:2]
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

    for year in scope["years"]:
        for name in names:
            x, y = idx.get((a, year, name)), idx.get((b, year, name))
            if not (x and y):
                continue
            if x["value"].endswith("%"):
                add(f"{year} 年{name}：{b} 比 {a} 高", f"{_num(y['value'])} - {_num(x['value'])}",
                    "个百分点", cite(x, y))
            elif float(_num(x["value"])) and float(_num(y["value"])):
                add(f"{year} 年{name}：{b} 约为 {a} 的倍数", f"{_num(y['value'])} / {_num(x['value'])}",
                    "倍", cite(x, y))
    return calcs


# ---------------------------------------------------------------- 拒答 + 撰稿

def _menu(scope: dict) -> list[str]:
    """范围内能取到的行项目名（给拒答话术列菜单用）。"""
    got = set()
    for company in scope["companies"]:
        for year in scope["years"]:
            got.update(corpus.available_items(company, year))
    return [n for n in corpus.LINE_ITEMS if n in got]


def _refusal_reason(scope: dict, numbers: dict) -> str:
    if scope["unsupported"]:
        return (f"演示材料只有 {'、'.join(corpus.companies())} 的 {'、'.join(corpus.years())} 年年报，"
                f"覆盖不到：{'、'.join(scope['unsupported'])}。")
    if not numbers["items"]:
        return f"材料里没有能回答这个问题的行项目（能取的只有：{'、'.join(_menu(scope))}）。"
    return ""


def _relation_line(evidence: list[dict], scope: dict) -> str:
    edges = [e for e in evidence if e["source"] == "graph"]
    parts, ultimate = [], set()
    for company in scope["companies"]:
        for rel, word in (("CONTROL", "控股股东"), ("ULTIMATE_CONTROL", "实际控制人")):
            hit = next((e for e in edges if e["company"] == company and e["rel"] == rel), None)
            if hit:
                parts.append(f"{company}的{word}为{hit['src']}")
                if rel == "ULTIMATE_CONTROL":
                    ultimate.add(hit["src"])
    if not parts:
        return ""
    head = f"两家公司同属{ultimate.pop()}体系，" if len(ultimate) == 1 and len(scope["companies"]) > 1 else ""
    return f"- 关系：{head}{'，'.join(parts)}。（来源：图谱）"


def _offline_draft(state: dict, numbers: dict, evidence: list[dict], missing: list[str]) -> str:
    """离线模板撰稿：第一稿故意犯错演示退回，第二稿补齐出处与派生值。"""
    scope = state["scope"]
    line_items = scope["line_items"]
    title = f"# {'、'.join(scope['companies'])} {'、'.join(scope['years'])} 年报数据"
    item_lines = []
    for name in line_items:
        rows = [it for it in numbers["items"] if it["name"] == name]
        if not rows:
            continue
        body = "；".join(f"{r['company']} {r['year']} 年 {_fmt(r['value'], r['unit'])}" for r in rows)
        src = "；".join(f"{r['company']} {r['year']} 年报第{r['page']}页" for r in rows)
        item_lines.append(f"- {name}：{body}。（来源：{src}）")

    if state["loop_count"] == 0:
        made_up = "30.00%" + (" 与 25.00%" if len(scope["companies"]) > 1 else "")
        first = item_lines[0].split("（来源：")[0] + "。"
        return "\n".join([title, "", first, *item_lines[1:],
                          f"- 补充结论：{'、'.join(scope['companies'])}的毛利率为{made_up}。"])

    lines = []
    if _wants_relation(state["question"], scope):
        relation = _relation_line(evidence, scope)
        if relation:
            lines.append(relation)
    lines += item_lines
    lines += [f"- {c['desc']}：{_fmt(c['value'], c['unit'])}。（来源：{c['sources']}）"
              for c in numbers["calcs"]]
    if missing:
        lines.append(f"- 缺口：{'、'.join(missing)}在演示语料里没取到。（来源：演示语料）")
    return "\n".join([title, "", *lines])


def _model_draft(state: dict, numbers: dict, evidence: list[dict], missing: list[str]) -> str:
    evidence_txt = "\n".join(f"- [{e['source']}] {e['company']} {e['year']} 第{e['page']}页：{e['text']}"
                             for e in evidence)
    numbers_txt = "\n".join(f"- {it['company']} {it['year']} {it['name']}：{_fmt(it['value'], it['unit'])}"
                            f"（{it['label']}，第{it['page']}页）" for it in numbers["items"])
    calcs_txt = "\n".join(f"- {c['desc']}：{_fmt(c['value'], c['unit'])}（算式 {c['expr']}）"
                          for c in numbers["calcs"])
    issues = state.get("review", {}).get("issues") or []
    fix = ("\n上一稿被退回，必须逐条修正：\n" + "\n".join(f"- {i}" for i in issues)) if issues else ""
    gap = ("\n下面这些行项目在材料里没取到，结论里要如实说明，不要补数字：\n"
           + "\n".join(f"- {m}" for m in missing)) if missing else ""
    msg, _ = llm_client.chat([
        {"role": "system", "content": WRITER_PROMPT},
        {"role": "user", "content": f"问题：{state['question']}\n\n证据：\n{evidence_txt}\n\n"
                                    f"数字：\n{numbers_txt}\n{calcs_txt}{gap}{fix}"},
    ])
    return (msg.content or "").strip()


def make_synthesize(offline: bool):
    def synthesize(state: dict) -> dict:
        """等所有子代理跑完后，把结果拍平、补跨公司派生值、撰稿。"""
        flat = _flatten(state["results"], state["scope"])
        evidence, numbers, missing = flat["evidence"], flat["numbers"], flat["missing"]
        reason = _refusal_reason(state["scope"], numbers)
        if reason:
            draft = f"无法回答：{reason}"
            log = [f"汇总：合并 {len(state['results'])} 个子代理的汇报，按规则拒答"]
        else:
            draft = (_offline_draft(state, numbers, evidence, missing) if offline
                     else _model_draft(state, numbers, evidence, missing))
            log = [f"汇总：合并 {len(state['results'])} 个子代理的汇报，第 {state['loop_count'] + 1} 稿"]
        return {"evidence": evidence, "numbers": numbers, "draft": draft, "log": log}

    return synthesize


# ---------------------------------------------------------------- 审查

def reviewer(state: dict) -> dict:
    """四条确定性规则。与母版一致，只是证据/数字已是汇总者拍平后的全局清单。"""
    draft = state["draft"]
    refusal = draft.strip().startswith("无法回答")

    texts = [e["text"] for e in state["evidence"]]
    texts += [it["value"] for it in state["numbers"]["items"]]
    texts += [c["value"] + ("%" if c["unit"] == "%" else "") for c in state["numbers"]["calcs"]]
    known = set(_NUMBER.findall(" ".join(texts)))

    issues = [f"数字 {m.group(0)} 在证据里找不到" for m in _NUMBER.finditer(draft)
              if m.group(0) not in known]
    issues += [f"这条结论没有出处：{line.strip()[:24]}…" for line in draft.splitlines()
               if line.strip().startswith("- ") and "来源" not in line]
    if not refusal:
        covered = {it["company"] for it in state["numbers"]["items"]}
        issues += [f"没有提到 {c}" for c in state["scope"]["companies"] if c in covered and c not in draft]
    issues += [f"出现前瞻性表述「{w}」，材料里只有历史数据" for w in FORWARD_WORDS if w in draft]

    passed = not issues
    loop_count = state["loop_count"] + (0 if passed else 1)
    verdict = "通过" if passed else f"退回（{len(issues)} 条问题）"
    return {"review": {"passed": passed, "issues": issues}, "loop_count": loop_count,
            "log": [f"审查：{verdict}"]}


def route_after_review(state: dict) -> str:
    """条件边：审查通过或退回次数用完就结束，否则回到汇总者重写。"""
    if state["review"]["passed"] or state["loop_count"] >= MAX_LOOPS:
        return "end"
    return "synthesize"
