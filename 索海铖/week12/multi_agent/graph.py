"""
把节点连成一张图。

边决定「谁读完谁接着跑」：
   planner → 主 Agent 直接检索，或用 Send 动态分派多个检索 subagent
   → analyst → writer → reviewer
   reviewer 之后是条件边：通过去 END，不通过回 writer。

动态分派时，一个节点会被 Send 唤醒多次并行执行；analyst 等所有分支完成才跑——
这是 LangGraph 自动保证的：框架会等同一并行层全部完成再进入下游节点。
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from common.observability import observe_node
from .dispatch import route_after_planner, with_dispatch_decision
from .nodes import (make_analyst, make_planner, make_writer, reviewer,
                    route_after_review)
from .research import direct_research
from .state import TeamState
from .subagents import SUBAGENT_NODE, subagent_research

# 给页面画图用的拓扑（节点名与 add_node 的名字一一对应）
GRAPH_SPEC = {
    "nodes": [
        {"id": "planner", "label": "规划", "desc": "拆解问题并决定直接执行或 Send 动态委派"},
        {"id": "direct_research", "label": "直接检索", "desc": "简单任务由主 Agent 直接检索"},
        {"id": SUBAGENT_NODE, "label": "检索 subagent", "desc": "Send 动态分派：每个 subagent 只查自己的公司×年份"},
        {"id": "analyst", "label": "分析", "desc": "按表头取数并计算"},
        {"id": "writer", "label": "撰稿", "desc": "写结论，每条带出处"},
        {"id": "reviewer", "label": "审查", "desc": "规则核对，不通过就退回"},
    ],
    "edges": [
        {"from": START, "to": "planner"},
        {"from": "planner", "to": "direct_research", "label": "直接执行"},
        {"from": "planner", "to": SUBAGENT_NODE, "label": "Send 委派"},
        {"from": "direct_research", "to": "analyst"},
        {"from": SUBAGENT_NODE, "to": "analyst"},
        {"from": "analyst", "to": "writer"},
        {"from": "writer", "to": "reviewer"},
        {"from": "reviewer", "to": END, "label": "通过"},
        {"from": "reviewer", "to": "writer", "label": "退回"},
    ],
}


def build_graph(offline: bool = True, observer=None, strategy: str = "auto"):
    """返回编译好的图。offline=True 时需要模型的节点用预设结果；strategy 仅供对照实验覆盖自动调度。"""
    g = StateGraph(TeamState)
    planner = with_dispatch_decision(make_planner(offline), offline, strategy)
    g.add_node("planner", observe_node(observer, "planner", planner))
    g.add_node("direct_research", observe_node(observer, "direct_research", direct_research))
    g.add_node(SUBAGENT_NODE, observe_node(observer, SUBAGENT_NODE, subagent_research))
    g.add_node("analyst", observe_node(observer, "analyst", make_analyst(offline)))
    g.add_node("writer", observe_node(observer, "writer", make_writer(offline)))
    g.add_node("reviewer", observe_node(observer, "reviewer", reviewer))

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", route_after_planner)
    g.add_edge("direct_research", "analyst")
    g.add_edge(SUBAGENT_NODE, "analyst")
    g.add_edge("analyst", "writer")
    g.add_edge("writer", "reviewer")
    g.add_conditional_edges("reviewer", route_after_review, {"end": END, "writer": "writer"})

    # 检查点：每跑完一个节点存一次。同一个 thread_id 可以取回任意时刻的状态，也能断点续跑。
    return g.compile(checkpointer=MemorySaver())
