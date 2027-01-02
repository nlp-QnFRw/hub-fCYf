"""
父图：把派发者、子代理、汇总者、审查者连成一张图。

拓扑（对比母版的「六节点平铺图」，这里多了一层「派发」）：

    START → supervisor ──(条件边：每个任务一个 Send)──▶ researcher（子代理，N 个并行）
                                   │
                                   └──────────────────────────▶ synthesize → reviewer
                                                                       │（不通过）│
                                                                       └── 回 synthesize

要点：
  1. add_node("researcher", build_researcher()) —— 子代理是一张编译好的子图，
     被当成一个节点挂进父图，这是「subagent」最直接的一种形态；
  2. add_conditional_edges("supervisor", route_tasks, ["researcher"]) —— supervisor 之后
     不是固定边，而是一条条件边：route_tasks 返回几个 Send，就并行派发几个子代理实例；
  3. add_edge("researcher", "synthesize") —— 汇总者等「所有」被派发的子代理都跑完才执行，
     这是 LangGraph 的 Pregel 调度保证的：一个节点有多条入边（这里是有多个并行前驱）时，
     等它们全到齐才触发。
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .researcher import build_researcher
from .state import TeamState
from .supervisor import make_supervisor, route_tasks
from .synthesizer import make_synthesize, reviewer, route_after_review

# 给页面/文档画图用的拓扑（节点名与 add_node 的名字一一对应）
GRAPH_SPEC = {
    "nodes": [
        {"id": "supervisor", "label": "派发者", "desc": "拆任务，决定派几个子代理"},
        {"id": "researcher", "label": "子代理（×N）", "desc": "每家公司一个，独立小图：检索→取数"},
        {"id": "synthesize", "label": "汇总者", "desc": "合并子代理结果，补跨公司派生值，撰稿"},
        {"id": "reviewer", "label": "审查者", "desc": "规则核对，不通过就退回"},
    ],
    "edges": [
        {"from": START, "to": "supervisor"},
        {"from": "supervisor", "to": "researcher", "label": "Send 派发"},
        {"from": "researcher", "to": "synthesize", "label": "全部完成"},
        {"from": "synthesize", "to": "reviewer"},
        {"from": "reviewer", "to": END, "label": "通过"},
        {"from": "reviewer", "to": "synthesize", "label": "退回"},
    ],
}


def build_graph(offline: bool = True):
    """返回编译好的父图。offline=True 时，需要模型的节点用预设结果。"""
    g = StateGraph(TeamState)
    g.add_node("supervisor", make_supervisor(offline))
    g.add_node("researcher", build_researcher())        # 子代理 = 编译好的子图，当成一个节点
    g.add_node("synthesize", make_synthesize(offline))
    g.add_node("reviewer", reviewer)

    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", route_tasks, ["researcher"])   # 关键：这里「派发」子代理
    g.add_edge("researcher", "synthesize")               # 等所有子代理跑完再汇总
    g.add_edge("synthesize", "reviewer")
    g.add_conditional_edges("reviewer", route_after_review, {"end": END, "synthesize": "synthesize"})

    return g.compile(checkpointer=MemorySaver())
