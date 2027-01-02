"""
共享状态：父图状态 + 子代理状态。

LangGraph 的核心就两样：状态（大家往同一份字典里写）和图（谁读完谁接着跑）。
「派发 subagent」要解决的新问题是：

  1. 父图与子代理各有一份状态，子代理只关心「派给我的任务」；
  2. 多个子代理并行跑，各自汇报，结果要「拼接」而不是互相覆盖——
     所以父图的 results 用 Annotated[list, operator.add]。

子代理内部还有自己的私有字段（local_evidence / local_numbers），
这两个字段不进父图状态，避免并行子代理写父图同名键时互相覆盖。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class TeamState(TypedDict):
    """父图状态：派发者（supervisor）、子代理们、汇总者（synthesize）、审查者共用。"""

    question: str                                   # 用户问题原文
    scope: dict                                     # {"companies","years","unsupported","line_items"}
    tasks: list[dict]                               # 派发者拆出的任务（每个任务派给一个子代理）
    results: Annotated[list[dict], operator.add]    # 子代理的汇报，并行结果拼接合并
    evidence: list[dict]                            # 汇总者把各子代理证据拍平后的列表
    numbers: dict                                   # 汇总者拍平后的 {"items", "calcs"}
    draft: str                                      # 最终稿 / 拒答稿
    review: dict                                    # {"passed": bool, "issues": [...]}
    loop_count: int                                 # 退回次数（防死循环）
    log: Annotated[list[str], operator.add]         # 每个节点一句话，方便回看


class ResearcherState(TypedDict):
    """子代理（研究员）自己的状态：只关心「派给我的这一家公司」的检索与取数。

    local_evidence / local_numbers 是子代理私有的中间字段，不进父图状态：
    父图里已经有 evidence / numbers（由汇总者写），如果子代理也写同名键，
    多个子代理并行跑会互相覆盖，最后只剩一家公司的结果。

    注意 task_question 特意不叫 question：question 是父图的键，子代理并行写回时
    会和父图同名键冲突（「Can receive only one value per step」）。
    子代理的输入键名一律避开父图键名，写回时才会被安全地忽略。
    """

    task_question: str
    company: str
    years: list[str]
    line_items: list[str]
    local_evidence: list[dict]      # 子代理内部：检索回来的证据（rag + graph + lookup）
    local_numbers: dict             # 子代理内部：{"items", "calcs"}
    # 子代理要写回父图的两个键，必须在子代理状态里也声明（否则 langgraph 会静默丢弃）：
    # 同名、同 reducer，子代理跑完时才会拼进父图的 results / log。
    results: Annotated[list[dict], operator.add]
    log: Annotated[list[str], operator.add]
