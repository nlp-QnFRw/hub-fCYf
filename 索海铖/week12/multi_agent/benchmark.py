"""第 6 步性能对照：同一组题分别强制 direct 与 Send 动态 delegate，统计耗时与正确性。

教学重点是「如实测量」：
- 离线路径的本地检索本身是毫秒级，delegate 不一定比 direct 快，甚至可能多出调度开销；
- 因此除了墙钟耗时，还记录节点/工具/模型耗时、subagent 数、工具调用与审查结果；
- 通过 --slow-tools-ms 可模拟慢检索，观察什么条件下动态 subagent 才有并行收益。

用法（项目根目录）：
   python multi_agent/benchmark.py                       # 离线对照，默认 30 轮
   python multi_agent/benchmark.py --repeats 50          # 更多轮次
   python multi_agent/benchmark.py --slow-tools-ms 50    # 追加慢工具模拟场景
   python multi_agent/benchmark.py --live --repeats 3    # 真模型对照（需配置 API Key）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import tempfile
import time
from datetime import datetime
from functools import wraps
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import corpus  # noqa: E402
from common.paths import LOGS  # noqa: E402
import multi_agent.run_team as run_team_module  # noqa: E402
from multi_agent.dispatch import DEFAULT_PROFILE  # noqa: E402
from multi_agent.run_team import SAMPLE_QUESTIONS  # noqa: E402

# 只选材料覆盖得到的题做 direct/delegate 配对；拒答题不拿来强制造派。
QUESTIONS = [
    *[{"label": s["label"], "question": s["question"]}
      for s in SAMPLE_QUESTIONS if s["expect"] == "answer"],
    {"label": "单公司跨年", "question": "海康威视 2023 年和 2024 年的营业收入分别是多少？"},
]


def _sha(value) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _numbers_sig(final: dict) -> str:
    numbers = final.get("numbers", {})
    items = sorted(numbers.get("items", []), key=lambda x: _sha(x))
    calcs = sorted(numbers.get("calcs", []), key=lambda x: _sha(x))
    return _sha({"items": items, "calcs": calcs})


def _evidence_sig(final: dict) -> str:
    return _sha(sorted(final.get("evidence", []), key=lambda x: _sha(x)))


def _evidence_counts(final: dict) -> dict:
    counts = {"rag": 0, "graph": 0, "lookup": 0}
    for item in final.get("evidence", []):
        counts[item["source"]] = counts.get(item["source"], 0) + 1
    return counts


def _one_run(question: str, strategy: str, live: bool) -> dict:
    started = time.perf_counter()
    record = run_team_module.run_team(live=live, question=question, strategy=strategy)
    outer_ms = (time.perf_counter() - started) * 1000
    summary = record["observability"]["summary"]
    final = record["final"]
    nodes = [u["node"] for u in record["updates"]]
    dispatch = final.get("dispatch", {})
    tasks = dispatch.get("subagent_tasks", [])
    return {
        "action": dispatch.get("action"),
        "reason_code": dispatch.get("reason_code"),
        "wall_ms": summary["wall_latency_ms"],
        "outer_ms": round(outer_ms, 3),
        "node_ms": summary["latency_ms_by_kind"]["node"],
        "tool_ms": summary["latency_ms_by_kind"]["tool"],
        "llm_ms": summary["latency_ms_by_kind"]["llm"],
        "node_executions": summary["node_executions"],
        "subagent_executions": nodes.count("subagent_research"),
        "subagent_tasks": len(tasks),
        "tool_calls": summary["tool_calls"],
        "llm_calls": summary["llm_calls"],
        "llm_usage": summary["llm_usage"],
        "error_count": summary["error_count"],
        "review_passed": bool(final.get("review", {}).get("passed")),
        "loop_count": final.get("loop_count", 0),
        "numbers_sig": _numbers_sig(final),
        "evidence_sig": _evidence_sig(final),
        "evidence_counts": _evidence_counts(final),
        "draft_sig": hashlib.sha256((final.get("draft") or "").encode("utf-8")).hexdigest()[:12],
    }


def _stats(values: list[float]) -> dict:
    ordered = sorted(values)
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 3),
        "median": round(statistics.median(values), 3),
        "p95": round(ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)], 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "stdev": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
    }


def _summarize(runs: list[dict]) -> dict:
    fields = ("wall_ms", "outer_ms", "node_ms", "tool_ms", "llm_ms", "node_executions",
              "subagent_executions", "subagent_tasks", "tool_calls", "llm_calls")
    summary = {field: _stats([run[field] for run in runs]) for field in fields}
    summary["review_pass_rate"] = round(
        sum(run["review_passed"] for run in runs) / len(runs), 3)
    summary["error_total"] = sum(run["error_count"] for run in runs)
    summary["llm_tokens"] = {
        key: sum(run["llm_usage"].get(key, 0) for run in runs)
        for key in ("prompt", "completion", "total")
    }
    summary["numbers_sigs"] = sorted({run["numbers_sig"] for run in runs})
    summary["evidence_sigs"] = sorted({run["evidence_sig"] for run in runs})
    summary["draft_sigs"] = sorted({run["draft_sig"] for run in runs})
    summary["evidence_counts"] = sorted(
        {json.dumps(run["evidence_counts"], ensure_ascii=False, sort_keys=True) for run in runs})
    return summary


class SlowTools:
    """仅在基准进程内给语料检索加固定延迟，模拟远端慢 IO；不改生产工具。"""

    def __init__(self, delay_ms: float) -> None:
        self.delay = max(0.0, delay_ms) / 1000
        self._search = None
        self._graph = None

    def __enter__(self) -> "SlowTools":
        if self.delay <= 0:
            return self
        self._search, self._graph = corpus.search, corpus.query_graph

        @wraps(self._search)
        def slow_search(*args, **kwargs):
            time.sleep(self.delay)
            return self._search(*args, **kwargs)

        @wraps(self._graph)
        def slow_graph(*args, **kwargs):
            time.sleep(self.delay)
            return self._graph(*args, **kwargs)

        corpus.search, corpus.query_graph = slow_search, slow_graph
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.delay > 0:
            corpus.search, corpus.query_graph = self._search, self._graph


def _compare(direct: dict, delegate: dict) -> dict:
    correct = (direct["review_pass_rate"] == 1 and delegate["review_pass_rate"] == 1
               and direct["numbers_sigs"] == delegate["numbers_sigs"])
    return {
        "direct_review_pass_rate": direct["review_pass_rate"],
        "delegate_review_pass_rate": delegate["review_pass_rate"],
        "numbers_match": direct["numbers_sigs"] == delegate["numbers_sigs"],
        "draft_match": direct["draft_sigs"] == delegate["draft_sigs"],
        "evidence_set_match": direct["evidence_sigs"] == delegate["evidence_sigs"],
        "evidence_counts_direct": direct["evidence_counts"],
        "evidence_counts_delegate": delegate["evidence_counts"],
        "core_ok": correct,
    }


def _run_scenario(repeats: int, live: bool, slow_ms: float) -> dict:
    """每道题做 direct/delegate 配对并交替先后顺序；每轮新建图与检查点。"""
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        old_logs = run_team_module.LOGS
        run_team_module.LOGS = Path(tmp)          # 基准期间别覆盖项目真实日志
        try:
            with SlowTools(slow_ms):
                if not live:                        # 离线预热：语料缓存、图编译与线程池
                    for strategy in ("auto", "direct", "delegate"):
                        run_team_module.run_team(live=False, question=QUESTIONS[0]["question"],
                                                 strategy=strategy)
                for item in QUESTIONS:
                    auto_record = run_team_module.run_team(
                        live=live, question=item["question"], strategy="auto")
                    direct_runs, delegate_runs = [], []
                    for index in range(repeats):
                        order = ("direct", "delegate") if index % 2 == 0 else ("delegate", "direct")
                        for strategy in order:
                            run = _one_run(item["question"], strategy, live)
                            (direct_runs if strategy == "direct" else delegate_runs).append(run)
                    direct = _summarize(direct_runs)
                    delegate = _summarize(delegate_runs)
                    d_med, g_med = direct["wall_ms"]["median"], delegate["wall_ms"]["median"]
                    results[item["label"]] = {
                        "question": item["question"],
                        "auto_action": auto_record["final"]["dispatch"]["action"],
                        "auto_reason_code": auto_record["final"]["dispatch"]["reason_code"],
                        "repeats": repeats,
                        "direct": direct,
                        "delegate": delegate,
                        "delta": {
                            "wall_median_ms": round(g_med - d_med, 3),
                            "speedup_direct_over_delegate": round(d_med / g_med, 3) if g_med else None,
                            "node_executions_median_delta": (
                                delegate["node_executions"]["median"] - direct["node_executions"]["median"]),
                            "subagent_executions_median_delegate": delegate["subagent_executions"]["median"],
                        },
                        "correctness": _compare(direct, delegate),
                    }
        finally:
            run_team_module.LOGS = old_logs
    return results


def _overall(results: dict) -> dict:
    def median_of(strategy: str, field: str) -> float:
        return round(statistics.median([
            item[strategy][field]["median"] for item in results.values()]), 3)

    direct, delegate = median_of("direct", "wall_ms"), median_of("delegate", "wall_ms")
    return {
        "direct_wall_median_ms": direct,
        "delegate_wall_median_ms": delegate,
        "delta_wall_median_ms": round(delegate - direct, 3),
        "speedup_direct_over_delegate": round(direct / delegate, 3) if delegate else None,
        "core_ok_all": all(item["correctness"]["core_ok"] for item in results.values()),
    }


def _print_table(name: str, results: dict) -> None:
    print(f"\n场景：{name}")
    print(f"{'题目':<14} {'auto':<9} {'direct中位ms':>12} {'delegate中位ms':>14} "
          f"{'差值ms':>9} {'提速':>6} {'subagent':>8} {'核心正确':>8}")
    for label, item in results.items():
        direct = item["direct"]["wall_ms"]["median"]
        delegate = item["delegate"]["wall_ms"]["median"]
        delta = item["delta"]["wall_median_ms"]
        speedup = item["delta"]["speedup_direct_over_delegate"]
        subagents = item["delta"]["subagent_executions_median_delegate"]
        ok = "OK" if item["correctness"]["core_ok"] else "FAIL"
        print(f"{label:<14} {item['auto_action']:<9} {direct:>12.1f} {delegate:>14.1f} "
              f"{delta:>9.1f} {str(speedup):>6} {subagents:>8.1f} {ok:>8}")


def main() -> None:
    parser = argparse.ArgumentParser(description="direct 与 Send 动态 delegate 性能对照")
    parser.add_argument("--repeats", type=int, default=None,
                        help="每道题每种策略的重复次数（离线默认 30，真模型默认 3）")
    parser.add_argument("--live", action="store_true", help="用真模型对照（需配置 API Key）")
    parser.add_argument("--slow-tools-ms", type=float, default=0.0,
                        help="追加慢工具模拟场景：每次 search_report/query_graph 增加该毫秒延迟")
    parser.add_argument("--slow-repeats", type=int, default=None,
                        help="慢工具场景的重复次数（离线默认 15，真模型默认 2）")
    parser.add_argument("--output", default=str(LOGS / "dispatch_benchmark.json"),
                        help="结果 JSON 写入路径")
    args = parser.parse_args()

    base_repeats = args.repeats or (3 if args.live else 30)
    scenarios = [("baseline", 0.0, base_repeats)]
    if args.slow_tools_ms > 0:
        slow_repeats = args.slow_repeats or (2 if args.live else 15)
        scenarios.append((f"slow_tools_{args.slow_tools_ms:g}ms", args.slow_tools_ms, slow_repeats))

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "live" if args.live else "offline",
        "slow_tools_note": "slow_tools 场景仅在基准进程内给 corpus.search/query_graph 注入 sleep，不代表真实检索耗时",
        "definitions": {
            "wall_ms": "RunObserver 计时：含每次新建图编译与整图执行，不含日志写盘",
            "outer_ms": "基准外层墙钟：含日志写盘",
            "core_ok": "两策略 review 全部通过，且最终数字集合一致",
        },
        "questions": [item["label"] for item in QUESTIONS],
        "profile": dict(DEFAULT_PROFILE),
        "scenarios": {},
    }
    try:
        for name, delay_ms, repeats in scenarios:
            print(f"\n开始场景 {name}：repeats={repeats}，mode={payload['mode']}，"
                  f"slow_tools_ms={delay_ms:g}")
            results = _run_scenario(repeats, args.live, delay_ms)
            payload["scenarios"][name] = {
                "slow_tools_ms": delay_ms,
                "repeats": repeats,
                "questions": results,
                "overall": _overall(results),
            }
            _print_table(name, results)
            print(f"汇总：{payload['scenarios'][name]['overall']}")
    finally:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\n结果已写入 {output}")


if __name__ == "__main__":
    main()
