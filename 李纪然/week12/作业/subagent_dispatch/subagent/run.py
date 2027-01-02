"""
本作业的入口：跑一遍「派发 subagent」的父图，逐节点打印，写一份可回看的记录。

与母版 run_team.py 的差别只在图结构：
    母版是六节点平铺图；这里是「派发者 →（Send 并行派发）子代理×N → 汇总 → 审查」，
    结果与母版一致（默认题同样退回 1 次、最终通过），但组织方式不同。

使用方式（在 subagent_dispatch/ 目录下）：
    python subagent/run.py                        # 离线：需要模型的节点用启发式
    python subagent/run.py --live                 # 真模型（需配置 LLM_API_KEY）
    python subagent/run.py --question "..."       # 换个问题
    python subagent/run.py --json                 # 输出 JSON
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 直接 `python subagent/run.py` 时，脚本不会以包的身份运行，先补上作业根目录并注册包名，
# 让相对导入可用；`python -m subagent.run` 时这里什么都不用改。
if __package__ in (None, ""):
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    __package__ = "subagent"

from . import LOGS  # noqa: E402

DEFAULT_QUESTION = "对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，给出结论并标注出处。"

# 与母版一致的示例问题。answer = 材料答得了，refuse = 应该拒答。
SAMPLE_QUESTIONS = [
    {"label": "营收与研发占比", "expect": "answer", "question": DEFAULT_QUESTION},
    {"label": "跨年研发投入", "expect": "answer",
     "question": "两家公司 2023 年和 2024 年的研发投入金额分别是多少？谁的研发投入增长更快？"},
    {"label": "单家资产与每股收益", "expect": "answer",
     "question": "海康威视 2024 年的总资产、归母净资产和基本每股收益是多少？"},
    {"label": "研发资本化", "expect": "answer", "question": "两家公司的研发投入资本化情况如何？"},
    {"label": "应拒答：2025 年", "expect": "refuse", "question": "太极股份 2025 年的营业收入是多少？"},
    {"label": "应拒答：预测明年", "expect": "refuse", "question": "哪家公司明年的营收增长更快？"},
    {"label": "应拒答：市盈率", "expect": "refuse", "question": "海康威视 2024 年的市盈率是多少？"},
]


def _jsonable(value):
    """LangGraph 返回的状态里可能有元组等类型，统一转成能写 JSON 的形状。"""
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def run_team(*, live: bool = False, question: str = DEFAULT_QUESTION) -> dict:
    # 懒加载：langgraph 首次 import 可能较慢，放到真跑图时再 import。
    from .graph import GRAPH_SPEC, build_graph

    question = (question or "").strip() or DEFAULT_QUESTION
    graph = build_graph(offline=not live)
    config = {"configurable": {"thread_id": "dispatch-demo-1"}}
    inputs = {"question": question, "scope": {}, "tasks": [], "results": [],
              "evidence": [], "numbers": {"items": [], "calcs": []}, "draft": "",
              "review": {}, "loop_count": 0, "log": []}

    updates = []
    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node, delta in chunk.items():
            updates.append({
                "node": node,
                "delta": _jsonable(delta),
                "state": _jsonable(graph.get_state(config).values),
            })

    final = _jsonable(graph.get_state(config).values)
    record = {"question": question, "mode": "live" if live else "offline",
              "graph": GRAPH_SPEC, "updates": updates, "final": final}
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "dispatch_run.json").write_text(json.dumps(record, ensure_ascii=False, indent=1),
                                            encoding="utf-8")
    return record


def print_record(record: dict) -> None:
    print(f"问题：{record['question']}\n模式：{record['mode']}\n")
    for i, u in enumerate(record["updates"], 1):
        print(f"第 {i} 步  [{u['node']}]")
        for line in u["delta"].get("log", []):
            print(f"    {line}")
    final = record["final"]
    verdict = "通过" if final["review"].get("passed") else "未通过"
    print(f"\n退回次数：{final['loop_count']}  审查：{verdict}")
    print("\n----- 最终稿 -----")
    print(final["draft"])


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph 派发 subagent 演示")
    parser.add_argument("--live", action="store_true", help="用真模型（默认离线）")
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="要问小组的问题")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    args = parser.parse_args()
    record = run_team(live=args.live, question=args.question)
    if args.json:
        print(json.dumps(record, ensure_ascii=False))
    else:
        print_record(record)
        print("\n记录已写入 outputs/logs/dispatch_run.json")


if __name__ == "__main__":
    main()
