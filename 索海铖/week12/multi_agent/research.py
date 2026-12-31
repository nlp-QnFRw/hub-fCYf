"""主 Agent 的直接检索路径：简单任务自己调用需要的检索工具，不唤醒检索 subagent。

复杂任务由条件边用 Send 动态分派多个 subagent_research；两条路径最终都汇入 analyst，
共用同一套取数、计算、撰稿和审查，避免出现两套口径或绕过核验。
"""

from __future__ import annotations

from .nodes import retriever_kg, retriever_rag, wants_relation


def direct_research(state: dict) -> dict:
    """只做当前问题需要的检索；材料不支持时直接跳过，交给后续节点拒答。"""
    scope = state.get("scope", {})
    if scope.get("unsupported"):
        return {"log": ["主 Agent：材料覆盖不到，跳过检索"]}

    plan = state.get("plan") or []
    deltas = []
    if plan:
        deltas.append(retriever_rag(state))
    # 判断是否查关系与写稿一致，避免简单比较题漏掉关系证据。
    if wants_relation(state["question"] + " " + " ".join(plan), scope):
        deltas.append(retriever_kg(state))

    if not deltas:
        return {"log": ["主 Agent：当前问题无需检索"]}
    evidence = [item for delta in deltas for item in delta.get("evidence", [])]
    logs = [f"主 Agent：{line}" for delta in deltas for line in delta.get("log", [])]
    return {"evidence": evidence, "log": logs}
