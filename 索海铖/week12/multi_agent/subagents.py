"""动态 Send 分派：按公司×年份（及关系查询）拆成独立检索 subagent。

planner 决定委派后，条件边把任务列表交给 LangGraph 的 Send，每个任务
各自执行一次 subagent_research；它们只写带 operator.add 的 evidence/log，
汇合后交给同一个 analyst，避免并行分支互相覆盖。
"""

from __future__ import annotations

from .nodes import MAX_EVIDENCE, retriever_kg, retriever_rag, wants_relation

SUBAGENT_NODE = "subagent_research"
MAX_SUBAGENTS = 4  # 与 dispatch.DEFAULT_PROFILE["max_subagents"] 保持一致


def _split_groups(units: list[dict], groups: int) -> list[list[dict]]:
    """把任务按顺序尽量均分成 groups 组，返回的组数不超过任务数。"""
    groups = max(1, min(groups, len(units)))
    size, extra = divmod(len(units), groups)
    out, start = [], 0
    for i in range(groups):
        end = start + size + (1 if i < extra else 0)
        out.append(units[start:end])
        start = end
    return out


def build_subagent_tasks(question: str, scope: dict, plan: list[str],
                         max_subagents: int = MAX_SUBAGENTS) -> list[dict]:
    """拆出可并行任务；超过上限时把若干公司×年份合并给同一个 subagent。"""
    companies = scope.get("companies") or []
    years = scope.get("years") or []
    if not companies or not years:
        return []
    units = [{"company": company, "year": year} for company in companies for year in years]
    needs_relation = wants_relation(question + " " + " ".join(plan), scope)
    rag_budget = max(1, max_subagents - (1 if needs_relation else 0))
    groups = _split_groups(units, rag_budget)
    base, extra = divmod(MAX_EVIDENCE, len(groups))
    tasks = []
    for index, group in enumerate(groups, 1):
        label = "、".join(f"{u['company']} {u['year']}" for u in group)
        tasks.append({"id": f"rag-{index}", "kind": "rag", "label": label, "units": group,
                      "max_evidence": base + (1 if index <= extra else 0)})
    if needs_relation:
        tasks.append({"id": "kg-1", "kind": "kg", "label": "控股关系", "units": []})
    return tasks


def subagent_research(payload: dict) -> dict:
    """一个检索 subagent：只查自己的任务，只回结论与出处。"""
    task = payload["task"]
    plan = payload.get("plan") or []
    if task["kind"] == "kg":
        delta = retriever_kg({"question": payload["question"], "scope": payload["scope"], "plan": plan})
    else:
        units = task["units"]
        partial_scope = {
            "companies": list(dict.fromkeys(u["company"] for u in units)),
            "years": list(dict.fromkeys(u["year"] for u in units)),
            "unsupported": [],
        }
        delta = retriever_rag({"question": payload["question"], "scope": partial_scope,
                               "plan": plan, "units": units})
    evidence = delta.get("evidence", [])[:task.get("max_evidence", MAX_EVIDENCE)]
    if task["kind"] == "kg":
        detail = f"图谱检索：拿到 {len(evidence)} 条关系边"
    else:
        detail = f"年报检索：拿到 {len(evidence)} 条片段（只留结论与出处）"
    return {"evidence": evidence,
            "log": [f"检索 subagent〔{task['label']}〕：{detail}"]}
