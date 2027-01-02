"""
派发者（supervisor）：读问题 → 定范围 → 拆任务 → 用 Send 把任务派发给子代理。

这是「派发 subagent」的第二层含义，也是最关键的一步：
    supervisor 节点本身不写结论，它只产出「要派几个任务、每个任务派给谁」，
    然后由一条条件边把任务「派发」出去——每个任务变成一个 Send，指向子代理节点。

LangGraph 的 Send 会做两件事：
    1. 按任务数量动态生成 N 个并行的子代理实例（这里是一家公司一个）；
    2. 每个实例只拿到「自己那一份」输入（company 不同），互不干扰。

离线 / 真模型两处可切换：范围识别（公司、年份）始终用确定性规则，
行项目挑选在真模型模式下交给模型（从菜单里选），离线用关键词。
"""

from __future__ import annotations

import re

try:                                  # langgraph 1.x 里 Send 在 langgraph.types
    from langgraph.types import Send
except ImportError:                    # 0.x 里在 langgraph.constants
    from langgraph.constants import Send  # type: ignore

from common import corpus, llm_client

MAX_ITEMS = 5          # 一次最多取几个行项目

# 关键词 → 行项目名。离线靠它挑；真模型从菜单里挑。每项 (命中词, 排除词)。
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

GENERIC_COMPANY = ("公司", "两家", "各自", "它们", "双方", "哪家")
FORWARD_WORDS = ("预计", "预测", "明年", "未来", "将会", "有望")

ITEMS_PROMPT = """你是投研小组的分析师。回答问题需要哪些行项目，只能从下面的菜单里选：
{menu}
只输出 JSON，不要解释：{{"items": ["行项目名", ...]}}
名字必须原样输出；菜单里没有能回答问题的项时输出 {{"items": []}}；最多选 {max_items} 项。"""


# ---------------------------------------------------------------- 范围识别

def _unsupported(question: str, detected: list[str]) -> list[str]:
    """问题要的东西，材料里没有的：年份、公司、前瞻性判断。"""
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


def _detect_scope(question: str) -> dict:
    """从问题里认出公司与年份（确定性）。没提年份按最新一年，没提公司默认两家都要。"""
    companies = corpus.detect_companies(question)
    years = corpus.detect_years(question)
    return {
        "companies": companies or corpus.companies(),
        "years": years or [corpus.years()[-1]],
        "unsupported": _unsupported(question, companies),
    }


def _menu(scope: dict) -> list[str]:
    """范围内能取到的行项目名（给模型看的菜单，顺序固定）。"""
    got = set()
    for company in scope["companies"]:
        for year in scope["years"]:
            got.update(corpus.available_items(company, year))
    return [n for n in corpus.LINE_ITEMS if n in got]


def _hit(question: str, words: tuple, exclude: tuple) -> bool:
    return any(w in question for w in words) and not any(w in question for w in exclude)


def _parse_json(text: str | None) -> dict | None:
    if not text:
        return None
    import json as _json
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = _json.loads(text[start:end + 1])
    except _json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _pick_items(question: str, scope: dict, offline: bool) -> tuple[list[str], str]:
    """挑要取的行项目。返回 (名字列表, 怎么挑的)。模型只能从菜单里挑，挑不到就空。"""
    menu = _menu(scope)
    if not offline:
        msg, _ = llm_client.chat([
            {"role": "system", "content": ITEMS_PROMPT.format(menu="、".join(menu), max_items=MAX_ITEMS)},
            {"role": "user", "content": question},
        ])
        data = _parse_json(msg.content)
        if data is not None and isinstance(data.get("items"), list):
            by_label = {label: name for name, label in corpus.LINE_ITEMS.items()}
            names = [n if n in menu else by_label.get(n) for n in data["items"]]
            return list(dict.fromkeys(n for n in names if n in menu))[:MAX_ITEMS], "模型从菜单里挑行项目"
    names = [n for n in corpus.LINE_ITEMS if n in menu and _hit(question, *ITEM_KEYWORDS[n])]
    return names[:MAX_ITEMS], "按关键词挑行项目"


# ---------------------------------------------------------------- 派发

def make_supervisor(offline: bool):
    def supervisor(state: dict) -> dict:
        """读问题、定范围、拆任务。这里不写结论，只决定「派几个、派给谁」。"""
        question = state["question"].strip()
        scope = _detect_scope(question)
        if scope["unsupported"]:
            line_items, how = [], "材料覆盖不到，子代理不取数（由汇总者拒答）"
        else:
            line_items, how = _pick_items(question, scope, offline)
        scope["line_items"] = line_items
        # 一家公司一个任务：每个任务都会派发一个子代理实例去跑。
        # 范围不符时也照派（行项目为空），拒答交给汇总者——拓扑保持不变，便于讲解。
        tasks = [{"company": c, "years": scope["years"], "line_items": line_items}
                 for c in scope["companies"]]
        log = [f"派发：{how}，拆成 {len(tasks)} 个任务（每家公司派一个子代理）"]
        if scope["unsupported"]:
            log.append(f"派发：材料覆盖不到 {'、'.join(scope['unsupported'])}")
        return {"scope": scope, "tasks": tasks, "log": log}

    return supervisor


def route_tasks(state: dict) -> list[Send]:
    """条件边：把 tasks 里每个任务变成一个 Send，派发到 researcher 子代理。

    返回一个 Send 列表 → LangGraph 会并行启动对应数量的子代理实例，
    每个实例只拿到自己那份 company，最后等全部跑完才继续下一步（汇总）。
    """
    base = {"task_question": state["question"],
            "years": state["scope"]["years"],
            "line_items": state["scope"]["line_items"]}
    return [Send("researcher", {**base, "company": t["company"]}) for t in state["tasks"]]
