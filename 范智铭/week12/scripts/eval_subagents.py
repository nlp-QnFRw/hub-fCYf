"""V1–V7 固定场景评测（离线、确定性 mock LLM/假工具，不烧真实 Token）。

运行：
    python -X utf8 scripts/eval_subagents.py

产物：
    trace/test_report.json            PASS/FAIL 汇总 + 每场景 checks/metrics
    trace/s1..s5_*.json               每个场景的机器生成事件时间线、主会话消息、outbox 文件清单
    outbox/<prefix>-agent-NNN.jsonl   子代理自己的中间轨迹（只有这里有）

覆盖：
    S1  V1 非阻塞 + V2 并行
    S2  V3 隔离交付 + V4 完成注入/幂等
    S3  V5 深度与预算（含故意超时、超步）
    S4  V6 并发上限与取消（含排队）
    S5  V7 容错（工具报错/LLM 崩溃）+ ToolGuardHook 加分项
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys
import threading
import time
import traceback
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import (  # noqa: E402
    Harness,
    LLMResponse,
    SubagentManager,
    Tool,
    ToolGuardHook,
    ToolRegistry,
    ToolResult,
    register_subagent_tools,
)
from harness.events import utc_now_iso  # noqa: E402

TRACE_DIR = ROOT / "trace"
OUTBOX_DIR = ROOT / "outbox"


# ---------------------------------------------------------------------------
# mock LLM
# ---------------------------------------------------------------------------
def one_call(name: str, arguments: dict[str, Any], call_id: str = "call_1") -> LLMResponse:
    return LLMResponse(
        message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
                }
            ],
        },
        finish_reason="tool_calls",
    )


def multi_call(items: list[tuple[str, dict[str, Any]]], id_prefix: str = "call") -> LLMResponse:
    tool_calls = []
    for index, (name, arguments) in enumerate(items, start=1):
        tool_calls.append(
            {
                "id": f"{id_prefix}-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        )
    return LLMResponse(
        message={"role": "assistant", "content": None, "tool_calls": tool_calls},
        finish_reason="tool_calls",
    )


def final(text: str) -> LLMResponse:
    return LLMResponse(message={"role": "assistant", "content": text}, finish_reason="stop")


class ScriptedLLM:
    """主代理用的固定脚本 LLM：按顺序吐出响应，并记录每次收到的 messages。"""

    model = "mock-main"

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None, **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": json.loads(json.dumps(messages, ensure_ascii=False)), "tools": tools})
        if not self.responses:
            raise AssertionError("ScriptedLLM 的响应脚本已用完")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TaskRoutedLLM:
    """每个子代理一个实例：按任务文本里出现的第一个 key 选脚本，模拟不同子代理各自 ReAct。"""

    model = "mock-child"

    def __init__(self, routes: dict[str, list[Any]], model: Optional[str] = None) -> None:
        self.routes = routes
        self.model = model or "mock-child"
        self.used: dict[str, int] = {}
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, Any]], tools: Optional[list[dict[str, Any]]] = None, **kwargs: Any) -> LLMResponse:
        task = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
        self.calls.append({"task": task[:80], "message_count": len(messages)})
        for key, responses in self.routes.items():
            if key in task:
                index = self.used.get(key, 0)
                self.used[key] = index + 1
                if index >= len(responses):
                    return final("（脚本已用完，默认收尾）")
                item = responses[index]
                if isinstance(item, Exception):
                    raise item
                return item
        raise RuntimeError(f"TaskRoutedLLM 没有匹配的任务脚本: {task[:60]}")


# ---------------------------------------------------------------------------
# 假工具
# ---------------------------------------------------------------------------
class SleepTool(Tool):
    name = "sleep_tool"
    description = "sleep N 秒（模拟耗时的子任务/工具）"
    parameters = {
        "type": "object",
        "properties": {"seconds": {"type": "number"}},
        "required": ["seconds"],
    }

    def run(self, seconds: float = 0.0, **kwargs: Any) -> str:
        time.sleep(float(seconds))
        return f"slept {seconds}s"


class EchoTool(Tool):
    name = "echo"
    description = "回显文本"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, text: str = "", **kwargs: Any) -> str:
        return f"echo:{text}"


class SecretNoteTool(Tool):
    """V3 隔离证据：工具结果里有主上下文绝不该出现的内部标记。"""

    name = "fetch_secret_note"
    description = "读取内部资料（带内部标记）"
    parameters = {"type": "object", "properties": {}}
    MARKER = "INTERNAL_ONLY_V3_SECRET_9f3a"

    def run(self, **kwargs: Any) -> ToolResult:
        return ToolResult(
            content=(
                f"{self.MARKER}: 内部原始资料 —— Q3 营收 12.3 亿；客户 A 续约；"
                "毛利率 41%。这些是子代理的中间工具结果，不应进入主上下文。"
            ),
            data={"internal": True, "chars": 96},
        )


class FailingTool(Tool):
    name = "failing_tool"
    description = "永远抛异常（模拟上游 500）"
    parameters = {"type": "object", "properties": {}}

    def run(self, **kwargs: Any) -> str:
        raise RuntimeError("模拟上游 500: upstream tool failed")


class ClassifyTool(Tool):
    name = "classify_item"
    description = "把条目分到 A/B/C 三档"
    parameters = {
        "type": "object",
        "properties": {"level": {"type": "string"}},
        "required": ["level"],
    }

    def run(self, level: str = "", **kwargs: Any) -> str:
        return f"classified:{level}"


def make_tool_factory(tools: list[Tool], registry_sink: Optional[list[list[str]]] = None) -> Callable[[int], ToolRegistry]:
    def factory(depth: int) -> ToolRegistry:
        registry = ToolRegistry()
        for tool in tools:
            registry.register(tool)
        if registry_sink is not None:
            registry_sink.append(registry.list_tools())
        return registry

    return factory


class EventRecorder:
    """线程安全的事件收集器：主 Harness 与调度器事件都汇到这里，带时间戳。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.events: list[dict[str, Any]] = []

    def emit(self, event_type: str, data: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(
                {
                    "seq": len(self.events) + 1,
                    "ts": utc_now_iso(),
                    "type": event_type,
                    "data": json.loads(json.dumps(data, ensure_ascii=False, default=str)),
                }
            )

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self.events, ensure_ascii=False))


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _parse_ts(iso_text: str) -> float:
    return datetime.fromisoformat(iso_text.replace("Z", "+00:00")).timestamp()


def _clean_outbox(prefix: str) -> None:
    if not OUTBOX_DIR.exists():
        return
    for path in OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl"):
        path.unlink()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _outbox_records(prefix: str) -> dict[str, list[dict[str, Any]]]:
    result: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl")):
        result[path.stem] = _read_jsonl(path)
    return result


def _events_of(events: list[dict[str, Any]], event_type: str) -> list[dict[str, Any]]:
    return [event for event in events if event["type"] == event_type]


def _make_main_harness(
    manager: SubagentManager,
    responses: list[Any],
    *,
    max_rounds: int = 10,
    extra_tools: Optional[list[Tool]] = None,
    wait_on_finish: bool = True,
) -> tuple[Harness, ScriptedLLM, EventRecorder]:
    recorder = EventRecorder()
    registry = ToolRegistry()
    for tool in extra_tools or [EchoTool()]:
        registry.register(tool)
    register_subagent_tools(registry, manager)
    main_llm = ScriptedLLM(responses)
    harness = Harness(
        main_llm,
        registry,
        system_prompt="你是主代理；需要并行子任务时用 spawn_agent 派发。",
        max_rounds=max_rounds,
        subagent_manager=manager,
        subagent_wait_on_finish=wait_on_finish,
    )
    return harness, main_llm, recorder


# ---------------------------------------------------------------------------
# S1：V1 非阻塞 + V2 并行
# ---------------------------------------------------------------------------
def scenario_s1() -> dict[str, Any]:
    prefix = "v1"
    _clean_outbox(prefix)
    recorder = EventRecorder()
    routes = {
        "调研北京": [one_call("sleep_tool", {"seconds": 2.8}, "b1"), final("北京调研完成：3 条要点")],
        "调研上海": [one_call("sleep_tool", {"seconds": 2.8}, "s1"), final("上海调研完成：3 条要点")],
        "调研广州": [one_call("sleep_tool", {"seconds": 2.8}, "g1"), final("广州调研完成：3 条要点")],
    }
    tools = [SleepTool(), EchoTool()]
    manager = SubagentManager(
        llm_factory=lambda model: TaskRoutedLLM(routes, model=model),
        tool_factory=make_tool_factory(tools),
        system_prompt="子代理",
        max_depth=1,
        max_active=3,
        default_max_steps=4,
        default_timeout=15.0,
        outbox_dir=OUTBOX_DIR,
        id_prefix=prefix,
        on_event=recorder.emit,
    )
    spawn_tasks = [
        ("spawn_agent", {"task": "调研北京最近三天的新闻，用 sleep 工具模拟耗时后给出 3 条要点", "name": "beijing"}),
        ("spawn_agent", {"task": "调研上海最近三天的新闻，用 sleep 工具模拟耗时后给出 3 条要点", "name": "shanghai"}),
        ("spawn_agent", {"task": "调研广州最近三天的新闻，用 sleep 工具模拟耗时后给出 3 条要点", "name": "guangzhou"}),
    ]
    harness, _llm, _ = _make_main_harness(
        manager,
        [
            multi_call(spawn_tasks, "spawn"),
            one_call("echo", {"text": "main-tool-A"}, "toolA"),
            one_call("echo", {"text": "main-tool-B"}, "toolB"),
            final("已派发三个调研子代理；它们完成后我会汇总。"),
            one_call("echo", {"text": "post-notification"}, "toolC"),
            final("三地调研汇总：北京、上海、广州各 3 条要点（mock）。"),
        ],
        max_rounds=10,
    )
    started = time.monotonic()
    answer = harness.run("同时调研北京、上海、广州", emit=recorder.emit, run_id="v1-main")
    wall_ms = (time.monotonic() - started) * 1000
    events = recorder.snapshot()
    agents = manager.list_agents(include_result=True)
    by_id = {agent["id"]: agent for agent in agents}

    spawn_results = [e for e in events if e["type"] == "tool.result" and e["data"].get("name") == "spawn_agent"]
    echo_results = [e for e in events if e["type"] == "tool.result" and e["data"].get("name") == "echo"]
    spawn_statuses = [(e["data"].get("metadata") or {}).get("status") for e in spawn_results]

    call_ts = {
        e["data"]["id"]: _parse_ts(e["ts"])
        for e in events
        if e["type"] == "tool.call" and e["data"].get("name") == "spawn_agent"
    }
    spawn_latencies_ms = [
        round((_parse_ts(e["ts"]) - call_ts[e["data"]["id"]]) * 1000, 2)
        for e in spawn_results
        if e["data"]["id"] in call_ts
    ]

    finish_ts = [_parse_ts(agent["finished_at"]) for agent in agents if agent.get("finished_at")]
    earliest_child_finish = min(finish_ts) if finish_ts else None
    echo_ts = [_parse_ts(e["ts"]) for e in echo_results]
    main_tools_before_children_done = [
        ts for ts in echo_ts[:2] if earliest_child_finish is not None and ts < earliest_child_finish
    ]

    intervals = [
        (_parse_ts(agent["started_at"]), _parse_ts(agent["finished_at"]))
        for agent in agents
        if agent.get("started_at") and agent.get("finished_at")
    ]
    max_overlap = 0
    for point, _ in intervals:
        count = sum(1 for start, end in intervals if start <= point < end)
        max_overlap = max(max_overlap, count)

    delivered = _events_of(events, "subagent.delivered")
    delivered_by_agent: dict[str, int] = {}
    for event in delivered:
        agent_id = event["data"].get("agent_id")
        delivered_by_agent[agent_id] = delivered_by_agent.get(agent_id, 0) + 1
    injected_events = _events_of(events, "subagent.injected")
    first_spawn_call_index = next(
        (
            index
            for index, event in enumerate(events)
            if event["type"] == "tool.call" and event["data"].get("name") == "spawn_agent"
        ),
        None,
    )
    echo_call_indices = [
        index
        for index, event in enumerate(events)
        if event["type"] == "tool.call" and event["data"].get("name") == "echo"
    ]
    first_completed_index = next(
        (index for index, event in enumerate(events) if event["type"] == "subagent.completed"),
        None,
    )
    timeline_ordered = (
        first_spawn_call_index is not None
        and len(echo_call_indices) >= 2
        and first_completed_index is not None
        and first_spawn_call_index < echo_call_indices[0] < echo_call_indices[1] < first_completed_index
    )

    checks = {
        "V1_spawn_returns_immediately (<100ms each)": bool(spawn_latencies_ms) and max(spawn_latencies_ms) < 100,
        "V1_spawn_reports_running": spawn_statuses == ["running", "running", "running"],
        "V1_main_does_2_tools_before_children_finish": len(main_tools_before_children_done) >= 2,
        "V1_timeline_spawn_tool_tool_then_completion": timeline_ordered,
        "V2_three_children_overlap (max>=2)": max_overlap >= 2,
        "V2_wall_clock_under_5s": wall_ms < 5000,
        "V2_faster_than_serial_sum": wall_ms < sum(agent["elapsed_ms"] for agent in agents),
        "V4_each_agent_delivered_exactly_once": bool(delivered_by_agent) and all(
            count == 1 for count in delivered_by_agent.values()
        ) and len(delivered_by_agent) == 3,
        "V4_notification_injected_before_final_tool": bool(injected_events) and any(
            e["type"] == "tool.call" and e["data"].get("name") == "echo" and "post-notification" in json.dumps(e["data"].get("arguments"), ensure_ascii=False)
            for e in events[events.index(injected_events[0]):]
        ) if injected_events else False,
        "final_answer_aggregates": "三地调研汇总" in answer,
    }
    metrics = {
        "wall_ms": round(wall_ms, 1),
        "serial_baseline_sum_child_elapsed_ms": sum(agent["elapsed_ms"] for agent in agents),
        "spawn_latencies_ms": spawn_latencies_ms,
        "spawn_statuses": spawn_statuses,
        "max_simultaneous_running": max_overlap,
        "child_elapsed_ms": [agent["elapsed_ms"] for agent in agents],
        "injected_rounds": [event["data"].get("round") for event in injected_events],
        "final_answer": answer,
    }
    return {
        "prefix": prefix,
        "covers": ["V1", "V2"],
        "checks": checks,
        "metrics": metrics,
        "trace": {
            "events": events,
            "agents": agents,
            "main_messages": harness.messages,
            "outbox_files": sorted(p.name for p in OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl")),
        },
    }


# ---------------------------------------------------------------------------
# S2：V3 隔离交付 + V4 完成注入/幂等
# ---------------------------------------------------------------------------
def scenario_s2() -> dict[str, Any]:
    prefix = "v3"
    _clean_outbox(prefix)
    recorder = EventRecorder()
    marker = SecretNoteTool.MARKER
    routes = {
        "隔离测试": [
            one_call("fetch_secret_note", {}, "note1"),
            final("结论：共有 3 条内部事实，已归纳；原始资料未回传。"),
        ]
    }
    manager = SubagentManager(
        llm_factory=lambda model: TaskRoutedLLM(routes, model=model),
        tool_factory=make_tool_factory([SleepTool(), EchoTool(), SecretNoteTool()]),
        system_prompt="子代理",
        max_depth=1,
        max_active=3,
        default_max_steps=4,
        default_timeout=10.0,
        outbox_dir=OUTBOX_DIR,
        id_prefix=prefix,
        on_event=recorder.emit,
    )
    harness, main_llm, _ = _make_main_harness(
        manager,
        [
            one_call("spawn_agent", {"task": "隔离测试：读取内部资料后只给出归纳结论", "name": "isolated"}, "spawn-1"),
            one_call("echo", {"text": "main-progress"}, "progress-1"),
            final("汇总：收到 1 条子代理结论，主上下文只有结构化结果。"),
            final("汇总：收到 1 条子代理结论（补充确认，无重复通知）。"),
        ],
        max_rounds=8,
    )
    answer = harness.run("做一次隔离测试", emit=recorder.emit, run_id="v3-main")
    events = recorder.snapshot()
    agents = manager.list_agents(include_result=True)
    agent = agents[0]
    agent_id = agent["id"]
    result = agent["result"]
    outbox_path = OUTBOX_DIR / f"{agent_id}.jsonl"
    outbox = _read_jsonl(outbox_path)
    main_json = json.dumps(harness.messages, ensure_ascii=False)
    outbox_json = json.dumps(outbox, ensure_ascii=False)
    notification_messages = [m for m in harness.messages if m.get("role") == "user" and "子代理完成通知" in str(m.get("content"))]
    delivered_events = _events_of(events, "subagent.delivered")

    # 幂等检查：重复 drain 与重复 finalize 都不产生第二次 delivered。
    drained_again = manager.drain_notifications()
    duplicate_finalize = manager.finalize(agent_id, "completed", summary="重复通知不应生效")
    delivered_after_dup = _events_of(recorder.snapshot(), "subagent.delivered")
    # 再跑一次主会话：收件箱已空，不应再注入。
    main_llm.responses = [final("再次汇总：没有新的完成通知。")]
    second_answer = harness.run("再汇总一次", emit=recorder.emit, run_id="v3-main-2")
    events_after_second = recorder.snapshot()
    injected_total = len(_events_of(events_after_second, "subagent.injected"))
    notification_messages_after = [
        m for m in harness.messages if m.get("role") == "user" and "子代理完成通知" in str(m.get("content"))
    ]
    answer2 = second_answer

    checks = {
        "V3_secret_only_in_child_outbox": (marker in outbox_json) and (marker not in main_json),
        "V3_child_intermediate_tool_not_in_main": "fetch_secret_note" not in main_json,
        "V3_main_receives_only_structured_result": set(result.keys()) == {"id", "status", "summary", "steps", "elapsed_ms"},
        "V3_result_has_no_transcript": "fetch_secret_note" not in json.dumps(result, ensure_ascii=False)
        and marker not in json.dumps(result, ensure_ascii=False),
        "V4_notification_injected_as_user_input": len(notification_messages) == 1,
        "V4_main_continues_after_notification": "汇总：收到 1 条子代理结论" in answer,
        "V4_delivered_exactly_once": len(delivered_events) == 1 and delivered_events[0]["data"]["agent_id"] == agent_id,
        "V4_second_drain_empty": drained_again == [],
        "V4_duplicate_finalize_ignored": duplicate_finalize is False and len(delivered_after_dup) == 1,
        "V4_second_run_does_not_reinject": injected_total == 1 and len(notification_messages_after) == 1,
        "V4_second_run_ok": "再次汇总" in answer2,
        "V3_outbox_records_child_tool_results": any(e["type"] == "tool.result" for e in outbox)
        and any(e["type"] == "llm.request" for e in outbox),
    }
    metrics = {
        "agent_id": agent_id,
        "result": result,
        "main_message_count": len(harness.messages),
        "main_messages_contain_secret": marker in main_json,
        "outbox_path": f"outbox/{agent_id}.jsonl",
        "outbox_event_types": [e["type"] for e in outbox],
        "delivered_events": len(delivered_events),
        "injected_total_after_second_run": injected_total,
    }
    manager.shutdown(join_timeout=1.0)
    return {
        "prefix": prefix,
        "covers": ["V3", "V4"],
        "checks": checks,
        "metrics": metrics,
        "trace": {
            "events": events_after_second,
            "agents": agents,
            "main_messages": harness.messages,
            "outbox_files": sorted(p.name for p in OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl")),
        },
    }


# ---------------------------------------------------------------------------
# S3：V5 深度与预算（含故意超时/超步）
# ---------------------------------------------------------------------------
def scenario_s3() -> dict[str, Any]:
    prefix = "v5"
    _clean_outbox(prefix)
    recorder = EventRecorder()
    child_registries: list[list[str]] = []
    routes = {
        "嵌套尝试": [
            one_call("spawn_agent", {"task": "孙代理：不应被允许派发"}, "nest-1"),
            final("已收到 depth_exceeded 拒绝，改为直接作答。"),
        ],
        "超时测试": [
            one_call("sleep_tool", {"seconds": 1.2}, "slow-1"),
            final("不应到达：超时已被 watchdog 标记"),
        ],
        "步数测试": [
            one_call("echo", {"text": "loop-1"}, "loop-1"),
            one_call("echo", {"text": "loop-2"}, "loop-2"),
            one_call("echo", {"text": "loop-3"}, "loop-3"),
        ],
    }
    manager = SubagentManager(
        llm_factory=lambda model: TaskRoutedLLM(routes, model=model),
        tool_factory=make_tool_factory([SleepTool(), EchoTool()], child_registries),
        system_prompt="子代理",
        max_depth=1,
        max_active=3,
        default_max_steps=4,
        default_timeout=10.0,
        outbox_dir=OUTBOX_DIR,
        id_prefix=prefix,
        on_event=recorder.emit,
    )
    harness, _llm, _ = _make_main_harness(
        manager,
        [
            multi_call(
                [
                    ("spawn_agent", {"task": "嵌套尝试：尝试再派发一个子代理", "name": "nested", "max_steps": 4, "timeout": 6.0}),
                    ("spawn_agent", {"task": "超时测试：调用慢工具", "name": "timeout", "max_steps": 3, "timeout": 0.35}),
                    ("spawn_agent", {"task": "步数测试：不停调用 echo", "name": "exceeded", "max_steps": 2, "timeout": 6.0}),
                ],
                "spawn",
            ),
            final("等待三个预算/深度测试子代理结束。"),
            final("V5 汇总：嵌套被拒、超时、超步都返回了明确状态。"),
        ],
        max_rounds=8,
    )
    started = time.monotonic()
    answer = harness.run("测试深度与预算", emit=recorder.emit, run_id="v5-main")
    wall_ms = (time.monotonic() - started) * 1000
    events = recorder.snapshot()
    agents = manager.list_agents(include_result=True)
    by_id = {agent["id"]: agent for agent in agents}
    # 固定顺序：v5-agent-001(nested) / 002(timeout) / 003(exceeded)
    nested = by_id.get("v5-agent-001", {})
    timeout_agent = by_id.get("v5-agent-002", {})
    exceeded = by_id.get("v5-agent-003", {})
    outboxes = _outbox_records(prefix)
    nested_outbox = outboxes.get("v5-agent-001", [])
    exceeded_outbox = outboxes.get("v5-agent-003", [])
    nested_denied = [
        e for e in nested_outbox
        if e["type"] == "tool.result" and (e["data"].get("metadata") or {}).get("error_code") == "depth_exceeded"
    ]
    # manager 层再直接尝试 depth+1：必须拒绝且不创建记录。
    count_before = len(manager.all_ids())
    direct_reject = manager.spawn("嵌套再试", depth=1)
    count_after = len(manager.all_ids())
    delivered = _events_of(events, "subagent.delivered")
    delivered_ids = sorted(e["data"]["agent_id"] for e in delivered)

    checks = {
        "V5_child_registry_excludes_spawn_agent": bool(child_registries) and all("spawn_agent" not in names for names in child_registries),
        "V5_child_registry_excludes_orchestration_tools": bool(child_registries) and all(
            not ({"spawn_agent", "wait_agent", "cancel_agent", "list_agents"} & set(names)) for names in child_registries
        ),
        "V5_forced_nested_call_denied_structured": bool(nested_denied)
        and "depth_exceeded" in json.dumps(nested_outbox, ensure_ascii=False),
        "V5_manager_rejects_depth_plus_one": direct_reject.get("ok") is False
        and direct_reject.get("error", {}).get("code") == "depth_exceeded"
        and count_after == count_before,
        "V5_timeout_terminal_not_lost": timeout_agent.get("status") == "timeout" and timeout_agent.get("result", {}).get("status") == "timeout",
        "V5_timeout_fast (<1500ms)": timeout_agent.get("elapsed_ms", 99999) < 1500,
        "V5_max_steps_exceeded": exceeded.get("status") == "exceeded" and exceeded.get("steps") == 2,
        "V5_all_three_delivered_once": delivered_ids == ["v5-agent-001", "v5-agent-002", "v5-agent-003"],
        "V5_nested_child_completed_after_denial": nested.get("status") == "completed",
        "final_answer_present": "V5 汇总" in answer,
    }
    metrics = {
        "wall_ms": round(wall_ms, 1),
        "statuses": {agent["id"]: agent["status"] for agent in agents},
        "steps": {agent["id"]: agent["steps"] for agent in agents},
        "elapsed_ms": {agent["id"]: agent["elapsed_ms"] for agent in agents},
        "timeout_result": timeout_agent.get("result"),
        "exceeded_result": exceeded.get("result"),
        "nested_result": nested.get("result"),
        "direct_reject": direct_reject,
        "child_registries": child_registries,
        "delivered_ids": delivered_ids,
    }
    manager.shutdown(join_timeout=2.0)
    return {
        "prefix": prefix,
        "covers": ["V5", "V7"],
        "checks": checks,
        "metrics": metrics,
        "trace": {
            "events": events,
            "agents": agents,
            "main_messages": harness.messages,
            "outbox_files": sorted(p.name for p in OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl")),
        },
    }


# ---------------------------------------------------------------------------
# S4：V6 并发上限与取消（含排队）
# ---------------------------------------------------------------------------
def scenario_s4() -> dict[str, Any]:
    prefix = "v6"
    _clean_outbox(prefix)
    recorder = EventRecorder()
    routes = {
        f"并发任务-{index}": [
            one_call("sleep_tool", {"seconds": 1.2}, f"sleep-{index}"),
            final(f"并发任务-{index} 完成"),
        ]
        for index in range(1, 6)
    }
    manager = SubagentManager(
        llm_factory=lambda model: TaskRoutedLLM(routes, model=model),
        tool_factory=make_tool_factory([SleepTool(), EchoTool()]),
        system_prompt="子代理",
        max_depth=1,
        max_active=3,
        default_max_steps=4,
        default_timeout=10.0,
        outbox_dir=OUTBOX_DIR,
        id_prefix=prefix,
        on_event=recorder.emit,
    )
    spawn_items = [
        ("spawn_agent", {"task": f"并发任务-{index}：sleep 1.2 秒后完成", "name": f"job{index}", "max_steps": 4, "timeout": 6.0})
        for index in range(1, 6)
    ]
    harness, _llm, _ = _make_main_harness(
        manager,
        [
            multi_call(spawn_items, "spawn"),
            multi_call(
                [
                    # 先取消仍在排队的 004，再取消正在跑的 002；
                    # 顺序反过来时，002 释放的名额会立刻让 004 起跑，它就不再是「queued 被取消」。
                    ("cancel_agent", {"agent_id": "v6-agent-004"}),
                    ("cancel_agent", {"agent_id": "v6-agent-002"}),
                ],
                "cancel",
            ),
            final("等待剩余子代理完成。"),
            final("并发取消汇总：1/3/5 完成，2/4 取消。"),
        ],
        max_rounds=8,
    )
    started = time.monotonic()
    answer = harness.run("并发与取消测试", emit=recorder.emit, run_id="v6-main")
    wall_ms = (time.monotonic() - started) * 1000
    events = recorder.snapshot()
    agents = manager.list_agents(include_result=True)
    by_id = {agent["id"]: agent for agent in agents}
    spawn_results = [e for e in events if e["type"] == "tool.result" and e["data"].get("name") == "spawn_agent"]
    spawn_statuses = [(e["data"].get("metadata") or {}).get("status") for e in spawn_results]

    # 用事件时间线重放并发数（started 加入、任何终态移除）。
    terminal_types = {"subagent.completed", "subagent.failed", "subagent.timeout", "subagent.exceeded", "subagent.cancelled"}
    running: set[str] = set()
    max_running = 0
    started_ids: list[str] = []
    for event in events:
        if event["type"] == "subagent.started":
            agent_id = event["data"]["agent_id"]
            running.add(agent_id)
            started_ids.append(agent_id)
            max_running = max(max_running, len(running))
        elif event["type"] in terminal_types:
            running.discard(event["data"]["agent_id"])
    cancel_events = _events_of(events, "subagent.cancelled")
    delivered = _events_of(events, "subagent.delivered")
    delivered_ids = sorted(e["data"]["agent_id"] for e in delivered)

    checks = {
        "V6_first_three_running_rest_queued": spawn_statuses == ["running", "running", "running", "queued", "queued"],
        "V6_max_simultaneous_never_exceeds_3": max_running <= 3 and max_running == 3,
        "V6_queued_agent5_started_after_slot_freed": "v6-agent-005" in started_ids,
        "V6_cancelled_queued_agent4_never_started": "v6-agent-004" not in started_ids,
        "V6_cancel_only_targets": sorted(e["data"]["agent_id"] for e in cancel_events) == ["v6-agent-002", "v6-agent-004"],
        "V6_target_completed": all(by_id[f"v6-agent-{i:03d}"]["status"] == "completed" for i in (1, 3, 5)),
        "V6_targets_cancelled": all(by_id[f"v6-agent-{i:03d}"]["status"] == "cancelled" for i in (2, 4)),
        "V6_main_gets_explicit_statuses": set(delivered_ids) == {f"v6-agent-{i:03d}" for i in range(1, 6)}
        and all(by_id[f"v6-agent-{i:03d}"]["result"]["status"] in {"completed", "cancelled"} for i in range(1, 6)),
        "V6_all_five_delivered_once": len(delivered) == 5,
        "V6_finishes_promptly (<3000ms)": wall_ms < 3000,
        "final_answer_present": "并发取消汇总" in answer,
    }
    metrics = {
        "wall_ms": round(wall_ms, 1),
        "spawn_statuses": spawn_statuses,
        "cancel_order": [(e["data"]["agent_id"], e["data"]["status"]) for e in cancel_events],
        "started_ids": started_ids,
        "max_simultaneous_running": max_running,
        "statuses": {agent["id"]: agent["status"] for agent in agents},
        "elapsed_ms": {agent["id"]: agent["elapsed_ms"] for agent in agents},
        "delivered_ids": delivered_ids,
    }
    manager.shutdown(join_timeout=1.0)
    return {
        "prefix": prefix,
        "covers": ["V6"],
        "checks": checks,
        "metrics": metrics,
        "trace": {
            "events": events,
            "agents": agents,
            "main_messages": harness.messages,
            "outbox_files": sorted(p.name for p in OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl")),
        },
    }


# ---------------------------------------------------------------------------
# S5：V7 容错（工具报错 / LLM 崩溃）+ Hook 加分项
# ---------------------------------------------------------------------------
def scenario_s5() -> dict[str, Any]:
    prefix = "v7"
    _clean_outbox(prefix)
    recorder = EventRecorder()
    routes = {
        "工具报错恢复": [
            one_call("failing_tool", {}, "fail-1"),
            final("已捕获工具错误并继续完成总结。"),
        ],
        "崩溃测试": [
            RuntimeError("mock LLM 崩溃（V7 故意异常）"),
        ],
        "Hook 校验": [
            one_call("classify_item", {"level": "D"}, "hook-1"),
            one_call("classify_item", {"level": "B"}, "hook-2"),
            final("Hook 已拦截 D，B 通过。"),
        ],
    }
    hook = ToolGuardHook({"classify_item": {"level": ("A", "B", "C")}})
    manager = SubagentManager(
        llm_factory=lambda model: TaskRoutedLLM(routes, model=model),
        tool_factory=make_tool_factory([SleepTool(), EchoTool(), FailingTool(), ClassifyTool()]),
        system_prompt="子代理",
        max_depth=1,
        max_active=3,
        default_max_steps=4,
        default_timeout=10.0,
        outbox_dir=OUTBOX_DIR,
        id_prefix=prefix,
        on_event=recorder.emit,
        tool_hook=hook,
    )
    harness, _llm, _ = _make_main_harness(
        manager,
        [
            multi_call(
                [
                    ("spawn_agent", {"task": "工具报错恢复：先调用会失败的工具再总结", "name": "tool_error", "max_steps": 4}),
                    ("spawn_agent", {"task": "崩溃测试：模型调用直接异常", "name": "crash", "max_steps": 4}),
                    ("spawn_agent", {"task": "Hook 校验：先传非法 D 再传合法 B", "name": "hook", "max_steps": 4}),
                ],
                "spawn",
            ),
            one_call("echo", {"text": "main-progress"}, "progress-1"),
            final("容错汇总：工具错误已恢复、LLM 崩溃→failed、Hook 拦截 D 放行 B。"),
            final("容错汇总（补充）：全部终态已确认。"),
        ],
        max_rounds=8,
    )
    started = time.monotonic()
    answer = harness.run("测试容错与 Hook", emit=recorder.emit, run_id="v7-main")
    wall_ms = (time.monotonic() - started) * 1000
    events = recorder.snapshot()
    agents = manager.list_agents(include_result=True)
    by_id = {agent["id"]: agent for agent in agents}
    tool_error = by_id.get("v7-agent-001", {})
    crash = by_id.get("v7-agent-002", {})
    hook_agent = by_id.get("v7-agent-003", {})
    outboxes = _outbox_records(prefix)
    tool_error_outbox = outboxes.get("v7-agent-001", [])
    crash_outbox = outboxes.get("v7-agent-002", [])
    hook_outbox = outboxes.get("v7-agent-003", [])
    tool_error_results = [e for e in tool_error_outbox if e["type"] == "tool.result" and e["data"].get("name") == "failing_tool"]
    hook_blocked = [e for e in hook_outbox if e["type"] == "hook.blocked"]
    hook_classify_results = [e for e in hook_outbox if e["type"] == "tool.result" and e["data"].get("name") == "classify_item"]
    hook_blocked_results = [e for e in hook_classify_results if (e["data"].get("metadata") or {}).get("blocked_by_hook")]
    hook_ok_results = [e for e in hook_classify_results if e["data"].get("ok")]

    checks = {
        "V7_tool_exception_kept_child_alive": tool_error.get("status") == "completed"
        and any(e["data"].get("ok") is False for e in tool_error_results)
        and "模拟上游 500" in json.dumps(tool_error_results, ensure_ascii=False),
        "V7_llm_crash_becomes_failed_not_hang": crash.get("status") == "failed"
        and "mock LLM 崩溃" in json.dumps(crash.get("result"), ensure_ascii=False),
        "V7_failed_result_delivered": any(e["data"].get("agent_id") == "v7-agent-002" for e in _events_of(events, "subagent.delivered")),
        "V7_main_completes_despite_child_failures": "容错汇总" in answer,
        "V7_wall_clock_under_3s": wall_ms < 3000,
        "bonus_hook_blocks_invalid_D": bool(hook_blocked)
        and "D" in json.dumps(hook_blocked, ensure_ascii=False)
        and hook_blocked[0]["data"].get("name") == "classify_item",
        "bonus_hook_returns_structured_error": len(hook_blocked_results) == 1
        and "hook_blocked" in json.dumps(hook_blocked_results[0], ensure_ascii=False),
        "bonus_hook_allows_valid_B": len(hook_ok_results) == 1
        and "classified:B" in json.dumps(hook_ok_results[0], ensure_ascii=False),
        "bonus_hook_child_completed": hook_agent.get("status") == "completed",
        "all_three_delivered_once": len(_events_of(events, "subagent.delivered")) == 3,
    }
    metrics = {
        "wall_ms": round(wall_ms, 1),
        "statuses": {agent["id"]: agent["status"] for agent in agents},
        "elapsed_ms": {agent["id"]: agent["elapsed_ms"] for agent in agents},
        "results": {agent["id"]: agent["result"] for agent in agents},
        "hook_blocked_count": len(hook_blocked),
        "hook_blocked_events": hook_blocked,
        "hook_classify_results_ok": len(hook_ok_results),
        "child_crash_outbox_event_types": [e["type"] for e in crash_outbox],
    }
    manager.shutdown(join_timeout=1.0)
    return {
        "prefix": prefix,
        "covers": ["V7"],
        "checks": checks,
        "metrics": metrics,
        "trace": {
            "events": events,
            "agents": agents,
            "main_messages": harness.messages,
            "outbox_files": sorted(p.name for p in OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl")),
        },
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
SCENARIOS: list[dict[str, Any]] = [
    {"id": "S1", "name": "V1 非阻塞 + V2 并行", "file": "s1_nonblocking_parallel.json", "fn": scenario_s1},
    {"id": "S2", "name": "V3 隔离交付 + V4 完成注入/幂等", "file": "s2_isolation_delivery.json", "fn": scenario_s2},
    {"id": "S3", "name": "V5 深度与预算（含故意超时/超步）+ V7 超时", "file": "s3_depth_budget.json", "fn": scenario_s3},
    {"id": "S4", "name": "V6 并发上限与取消", "file": "s4_concurrency_cancel.json", "fn": scenario_s4},
    {"id": "S5", "name": "V7 容错（工具报错/LLM 崩溃）+ Hook 加分项", "file": "s5_fault_tolerance_hook.json", "fn": scenario_s5},
]

SCENARIO_TIMEOUT_SECONDS = 25.0


def _run_one(spec: dict[str, Any]) -> dict[str, Any]:
    result_box: dict[str, Any] = {}

    def target() -> None:
        try:
            result_box["value"] = spec["fn"]()
        except Exception:
            result_box["error"] = traceback.format_exc()

    thread = threading.Thread(target=target, name=f"eval-{spec['id']}", daemon=True)
    thread.start()
    thread.join(SCENARIO_TIMEOUT_SECONDS)
    trace_file = spec["file"]
    if thread.is_alive():
        return {
            "id": spec["id"],
            "name": spec["name"],
            "passed": False,
            "covers": [],
            "checks": {"scenario_finished_before_timeout": False},
            "metrics": {"error": f"场景超过 {SCENARIO_TIMEOUT_SECONDS}s 未结束（主进程不挂死，继续下一个）"},
            "trace_file": trace_file,
            "trace": {"scenario": spec["id"], "error": "scenario timeout"},
        }
    if "error" in result_box:
        return {
            "id": spec["id"],
            "name": spec["name"],
            "passed": False,
            "covers": [],
            "checks": {"scenario_raised_no_exception": False},
            "metrics": {"traceback": result_box["error"]},
            "trace_file": trace_file,
            "trace": {"scenario": spec["id"], "error": result_box["error"]},
        }
    value = result_box["value"]
    checks = value["checks"]
    passed = all(bool(item) for item in checks.values())
    return {
        "id": spec["id"],
        "name": spec["name"],
        "passed": passed,
        "covers": value.get("covers", []),
        "checks": checks,
        "metrics": value.get("metrics", {}),
        "trace_file": trace_file,
        "prefix": value.get("prefix", ""),
        "trace": value.get("trace", {}),
    }


def main() -> int:
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    scenario_results: list[dict[str, Any]] = []
    for spec in SCENARIOS:
        result = _run_one(spec)
        trace = dict(result.pop("trace", {}))
        trace.update(
            {
                "scenario": result["id"],
                "name": result["name"],
                "passed": result["passed"],
                "covers": result["covers"],
                "checks": result["checks"],
                "metrics": result["metrics"],
            }
        )
        (TRACE_DIR / result["trace_file"]).write_text(
            json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        scenario_results.append(result)
        failed_checks = [name for name, ok in result["checks"].items() if not ok]
        print(
            f"[{'PASS' if result['passed'] else 'FAIL'}] {result['id']} {result['name']} "
            f"({len(result['checks']) - len(failed_checks)}/{len(result['checks'])} checks)"
        )
        for name in failed_checks:
            print(f"       - FAILED check: {name}")
        if "error" in result["metrics"]:
            print(f"       - {result['metrics']['error']}")
        if "traceback" in result["metrics"]:
            print(result["metrics"]["traceback"])

    # 每个验收点由覆盖它的场景聚合：全部通过才算 PASS。
    criteria: dict[str, dict[str, Any]] = {}
    for v in ["V1", "V2", "V3", "V4", "V5", "V6", "V7"]:
        covering = [r for r in scenario_results if v in r["covers"]]
        passed = bool(covering) and all(r["passed"] for r in covering)
        criteria[v] = {"passed": passed, "scenarios": [r["id"] for r in covering]}

    total_ms = round((time.monotonic() - started) * 1000, 1)
    report = {
        "generated_at": utc_now_iso(),
        "command": "python -X utf8 scripts/eval_subagents.py",
        "python": sys.version.split()[0],
        "mode": "offline deterministic mock LLM + fake tools (no API key, no real tokens)",
        "timeout_per_scenario_seconds": SCENARIO_TIMEOUT_SECONDS,
        "scenarios": scenario_results,
        "criteria": criteria,
        "summary": {
            "scenarios_total": len(scenario_results),
            "scenarios_passed": sum(1 for r in scenario_results if r["passed"]),
            "scenarios_failed": sum(1 for r in scenario_results if not r["passed"]),
            "criteria_passed": sum(1 for item in criteria.values() if item["passed"]),
            "criteria_total": len(criteria),
            "verdict": "PASS" if all(r["passed"] for r in scenario_results) else "FAIL",
            "duration_ms": total_ms,
        },
        "artifacts": {
            "traces": [f"trace/{spec['file']}" for spec in SCENARIOS],
            "outbox": "outbox/<prefix>-agent-NNN.jsonl",
            "report": "trace/test_report.json",
        },
    }
    (TRACE_DIR / "test_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = report["summary"]
    print(
        f"\nSummary: scenarios {summary['scenarios_passed']}/{summary['scenarios_total']} passed; "
        f"criteria {summary['criteria_passed']}/{summary['criteria_total']} passed; "
        f"verdict={summary['verdict']}; duration={summary['duration_ms']}ms"
    )
    print("Report: trace/test_report.json")
    return 0 if summary["scenarios_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
