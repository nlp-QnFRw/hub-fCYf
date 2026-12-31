"""主 Agent 的自动调度决策与路由：评估后实际选择直接执行或委派检索 subagent。

语义范围与子问题仍由原 planner 生成；这里只用代码计算复杂度、预估耗时和
最终选择，避免让模型预测毫秒数。Profile 已按第 6 步离线对照的热调用实测校准。
"""

from __future__ import annotations

import math
from functools import wraps
from typing import Callable

from langgraph.types import Send

from .subagents import SUBAGENT_NODE, build_subagent_tasks


# 单位均为毫秒。按第 6 步离线对照校准：search_report 中位约 0.5ms，query_graph 约 0.1ms，
# Send 额外调度开销约 2.5ms（随分支数增长）；换机器或远端检索后应重新测量。
DEFAULT_PROFILE = {
    "name": "measured_local_v2",
    "rag_call_ms": 0.5,
    "graph_call_ms": 0.1,
    "subagent_overhead_ms": 2.5,
    "live_llm_call_ms": 3000,
    "complexity_threshold": 6,
    "min_saving_ms": 1,
    "max_subagents": 4,
}

_COMPARE_WORDS = ("对比", "比较", "相比", "哪家", "谁", "同比", "增长", "更快", "更高")


def evaluate_dispatch(question: str, scope: dict, plan: list[str], offline: bool,
                      profile: dict | None = None) -> dict:
    """根据规划结果给出 direct/delegate 建议；返回值全部是 JSON 可序列化数据。"""
    settings = {**DEFAULT_PROFILE, **(profile or {})}
    companies = scope.get("companies") or []
    years = scope.get("years") or []
    unsupported = scope.get("unsupported") or []
    company_count, year_count = len(companies), len(years)
    subquestion_count = len(plan)

    workload = company_count * year_count * max(1, subquestion_count)
    comparison = (company_count > 1 or year_count > 1) and any(w in question for w in _COMPARE_WORDS)
    score = workload + (2 if comparison else 0)
    independent_tasks = company_count * year_count
    branch_count = max(1, min(independent_tasks, settings["max_subagents"]))

    # 假设直接路径串行做工具调用；subagent 按公司×年份均衡并行，模型调用数不变。
    rag_calls = subquestion_count * company_count * year_count
    graph_calls = year_count
    remaining_llm_calls = 0 if offline or unsupported else 2
    llm_ms = remaining_llm_calls * settings["live_llm_call_ms"]
    direct_tool_ms = (rag_calls * settings["rag_call_ms"]
                      + graph_calls * settings["graph_call_ms"])
    subagent_tool_ms = (math.ceil(rag_calls / branch_count) * settings["rag_call_ms"]
                        + math.ceil(graph_calls / branch_count) * settings["graph_call_ms"])
    direct_ms = direct_tool_ms + llm_ms
    subagent_ms = subagent_tool_ms + settings["subagent_overhead_ms"] + llm_ms
    saving_ms = direct_ms - subagent_ms

    if unsupported:
        delegate = False
        reason_code, reason = "unsupported", "材料覆盖不到，沿用现有拒答流程"
    elif independent_tasks < 2:
        delegate = False
        reason_code, reason = "not_parallelizable", "只有一个公司×年份任务，没有并行拆分收益"
    elif score < settings["complexity_threshold"]:
        delegate = False
        reason_code, reason = "complexity_below_threshold", "复杂度低于自动委派阈值"
    elif saving_ms < settings["min_saving_ms"]:
        delegate = False
        reason_code, reason = "insufficient_saving", "预计并行收益不足以覆盖调度开销"
    else:
        delegate = True
        reason_code, reason = "parallel_speedup", "任务可独立拆分，且预计并行收益达到阈值"

    return {
        "mode": "active",
        "action": "delegate" if delegate else "direct",
        "would_delegate": delegate,
        "reason_code": reason_code,
        "reason": reason,
        "complexity": {
            "score": score,
            "workload": workload,
            "companies": company_count,
            "years": year_count,
            "subquestions": subquestion_count,
            "requires_comparison": comparison,
            "independent_tasks": independent_tasks,
        },
        "estimate": {
            "profile": settings["name"],
            "direct_ms": direct_ms,
            "subagent_ms": subagent_ms,
            "saving_ms": saving_ms,
            "remaining_llm_calls": remaining_llm_calls,
            "candidate_subagents": branch_count,
            "assumptions": settings,
        },
    }


def route_after_planner(state: dict):
    """委派时用 Send 动态分派多个检索 subagent；否则只走主 Agent 的直接检索节点。"""
    dispatch = state.get("dispatch", {})
    tasks = dispatch.get("subagent_tasks") or []
    if not dispatch.get("would_delegate") or not tasks:
        return ["direct_research"]
    base = {"question": state["question"], "plan": state.get("plan", []),
            "scope": state.get("scope", {})}
    return [Send(SUBAGENT_NODE, {**base, "task": task}) for task in tasks]


def with_dispatch_decision(planner: Callable, offline: bool, strategy: str = "auto") -> Callable:
    """在原 planner 的增量里追加 dispatch 和一句调度日志，不改 scope/plan。"""
    if strategy not in ("auto", "direct", "delegate"):
        raise ValueError(f"未知的调度策略：{strategy}")

    @wraps(planner)
    def wrapped(state: dict) -> dict:
        delta = planner(state)
        scope = delta.get("scope", state.get("scope", {}))
        plan = delta.get("plan", state.get("plan", []))
        decision = evaluate_dispatch(state["question"], scope, plan, offline)
        would_delegate = decision["would_delegate"] if strategy == "auto" else strategy == "delegate"
        tasks = (build_subagent_tasks(state["question"], scope, plan,
                                      decision["estimate"]["assumptions"]["max_subagents"])
                 if would_delegate else [])
        if strategy != "auto":
            if strategy == "delegate" and not tasks:
                would_delegate = False
            decision["action"] = "delegate" if would_delegate else "direct"
            decision["would_delegate"] = would_delegate
            decision["mode"] = "forced"
            decision["reason_code"] = "forced_delegate" if would_delegate else "forced_direct"
            decision["reason"] = "对照实验强制委派" if would_delegate else "对照实验强制直接执行"
        decision["subagent_tasks"] = tasks
        target = (f"委派 {len(tasks)} 个检索 subagent（Send 动态分派）" if would_delegate
                  else "主 Agent 直接执行")
        return {**delta, "dispatch": decision,
                "log": [*delta.get("log", []), f"调度：{target}；{decision['reason']}"]}

    return wrapped
