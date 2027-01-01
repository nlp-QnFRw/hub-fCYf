"""最小可复现 Demo（离线 mock LLM + 假工具，不烧真实 Token）。

运行：
    python -X utf8 demo/demo_subagents.py

包含两个演示：
1. 三城调研：主代理一次派发 3 个子代理（北京/上海/广州），自己先做两次普通工具调用；
   子代理中间工具结果只写 outbox/；主代理收到结构化结果后汇总。
2. 主停子不停：主 Harness 先返回（wait_for_subagents=False），子代理继续跑完并把结果留在收件箱；
   主会话恢复后收到完成通知并汇总。

产物：demo/demo-output.json（时间线、outbox 文件、主会话是否泄漏中间标记等证据）
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import (  # noqa: E402
    Harness,
    LLMResponse,
    SubagentManager,
    Tool,
    ToolRegistry,
    ToolResult,
    register_subagent_tools,
)
from harness.events import utc_now_iso  # noqa: E402

OUTBOX_DIR = ROOT / "outbox"
OUT_JSON = Path(__file__).resolve().parent / "demo-output.json"
RAW_MARKER = "[RAW-INTERMEDIATE]"


def one_call(name: str, arguments: dict[str, Any], call_id: str = "c1") -> LLMResponse:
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


def multi_call(items: list[tuple[str, dict[str, Any]]], prefix: str = "c") -> LLMResponse:
    calls = []
    for index, (name, arguments) in enumerate(items, start=1):
        calls.append(
            {
                "id": f"{prefix}-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        )
    return LLMResponse(message={"role": "assistant", "content": None, "tool_calls": calls}, finish_reason="tool_calls")


def final(text: str) -> LLMResponse:
    return LLMResponse(message={"role": "assistant", "content": text}, finish_reason="stop")


class ScriptedLLM:
    model = "demo-main"

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)

    def chat(self, messages, tools=None, **kwargs):
        if not self.responses:
            return final("（脚本用完）")
        return self.responses.pop(0)


class TaskRoutedLLM:
    model = "demo-child"

    def __init__(self, routes: dict[str, list[Any]]) -> None:
        self.routes = routes
        self.used: dict[str, int] = {}

    def chat(self, messages, tools=None, **kwargs):
        task = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
        for key, responses in self.routes.items():
            if key in task:
                index = self.used.get(key, 0)
                self.used[key] = index + 1
                return responses[min(index, len(responses) - 1)]
        raise RuntimeError(f"没有匹配的任务脚本: {task[:60]}")


class MockSearchTool(Tool):
    name = "mock_search"
    description = "模拟搜索（返回带内部标记的原始结果）"
    parameters = {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"],
    }

    def run(self, city: str = "", **kwargs: Any) -> ToolResult:
        time.sleep(0.6)  # 模拟网络/工具耗时，3 个子代理并行约 0.6s
        return ToolResult(
            content=(
                f"{RAW_MARKER} {city}原始搜索结果：① 今天有 A 活动；② 明天有 B 交通管制；"
                "③ 本周 C 展会。这些原始片段只应留在子代理 outbox。"
            ),
            data={"city": city, "raw": True},
        )


class NoteTool(Tool):
    name = "note"
    description = "主代理自己的普通工具（记录一条准备事项）"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, text: str = "", **kwargs: Any) -> str:
        return f"noted:{text}"


def make_tool_factory() -> Any:
    def factory(depth: int) -> ToolRegistry:
        registry = ToolRegistry()
        registry.register(MockSearchTool())
        return registry

    return factory


def run_cities_demo() -> dict[str, Any]:
    prefix = "demo-cities"
    events: list[dict[str, Any]] = []

    def emit(event_type: str, data: dict[str, Any]) -> None:
        events.append({"ts": utc_now_iso(), "type": event_type, "data": json.loads(json.dumps(data, ensure_ascii=False, default=str))})

    cities = {"北京": "beijing", "上海": "shanghai", "广州": "guangzhou"}
    routes = {
        f"调研{city}": [
            one_call("mock_search", {"city": city}, f"search-{slug}"),
            final(f"{city}调研完成：3 条要点（活动/交通/展会），原始片段未回传。"),
        ]
        for city, slug in cities.items()
    }
    manager = SubagentManager(
        llm_factory=lambda model: TaskRoutedLLM(routes),
        tool_factory=make_tool_factory(),
        system_prompt="子代理",
        max_depth=1,
        max_active=3,
        default_max_steps=4,
        default_timeout=10.0,
        outbox_dir=OUTBOX_DIR,
        id_prefix=prefix,
        on_event=emit,
    )
    registry = ToolRegistry()
    registry.register(NoteTool())
    register_subagent_tools(registry, manager)
    main_llm = ScriptedLLM(
        [
            multi_call(
                [
                    ("spawn_agent", {"task": f"调研{city}最近三天的新闻，用 mock_search 查证后给出 3 条要点", "name": slug})
                    for city, slug in cities.items()
                ],
                "spawn",
            ),
            one_call("note", {"text": "先确认汇总模板"}, "note-1"),
            one_call("note", {"text": "再检查输出格式"}, "note-2"),
            final("已派发三城子代理，并完成自己的两项准备工作；等待结果后汇总。"),
            final("三城调研汇总：北京（活动/交通/展会）、上海（活动/交通/展会）、广州（活动/交通/展会）。"),
        ]
    )
    harness = Harness(main_llm, registry, system_prompt="主代理", max_rounds=10, subagent_manager=manager)
    started = time.monotonic()
    answer = harness.run("同时调研北京、上海、广州", emit=emit, run_id="demo-cities-main")
    wall_ms = round((time.monotonic() - started) * 1000, 1)
    agents = manager.list_agents(include_result=True)
    main_json = json.dumps(harness.messages, ensure_ascii=False)
    outbox_files = sorted(p.name for p in OUTBOX_DIR.glob(f"{prefix}-agent-*.jsonl"))
    outbox_has_marker = any(RAW_MARKER in (OUTBOX_DIR / name).read_text(encoding="utf-8") for name in outbox_files)
    timeline = [
        {"ts": event["ts"], "type": event["type"], "detail": event["data"].get("name") or event["data"].get("agent_id") or event["data"].get("round")}
        for event in events
        if event["type"]
        in {
            "subagent.spawned",
            "subagent.started",
            "subagent.completed",
            "subagent.delivered",
            "subagent.injected",
            "tool.call",
            "tool.result",
            "assistant.message",
        }
    ]
    manager.shutdown(join_timeout=1.0)
    return {
        "name": "三城调研（V1/V2/V3/V4）",
        "wall_ms": wall_ms,
        "answer": answer,
        "agents": agents,
        "outbox_files": outbox_files,
        "raw_marker_only_in_outbox": (not (RAW_MARKER in main_json)) and outbox_has_marker,
        "main_messages_have_notification": "子代理完成通知" in main_json,
        "delivered_events": sum(1 for e in events if e["type"] == "subagent.delivered"),
        "timeline": timeline,
    }


def run_stop_resume_demo() -> dict[str, Any]:
    prefix = "demo-stop"
    events: list[dict[str, Any]] = []

    def emit(event_type: str, data: dict[str, Any]) -> None:
        events.append({"ts": utc_now_iso(), "type": event_type, "data": json.loads(json.dumps(data, ensure_ascii=False, default=str))})

    routes = {
        "后台调研": [
            one_call("mock_search", {"city": "杭州"}, "search-hz"),
            final("杭州后台调研完成：2 条要点。"),
        ]
    }
    manager = SubagentManager(
        llm_factory=lambda model: TaskRoutedLLM(routes),
        tool_factory=make_tool_factory(),
        system_prompt="子代理",
        max_depth=1,
        max_active=3,
        default_max_steps=4,
        default_timeout=10.0,
        outbox_dir=OUTBOX_DIR,
        id_prefix=prefix,
        on_event=emit,
    )
    registry = ToolRegistry()
    registry.register(NoteTool())
    register_subagent_tools(registry, manager)
    main_llm = ScriptedLLM(
        [
            one_call("spawn_agent", {"task": "后台调研杭州最近三天的新闻，用 mock_search 查证后给出 2 条要点", "name": "hangzhou"}, "spawn-1"),
            final("主会话先返回（不等待子代理）；后台子代理继续运行。"),
            final("恢复后汇总：收到杭州后台子代理的完成通知，2 条要点已到齐。"),
        ]
    )
    harness = Harness(
        main_llm,
        registry,
        system_prompt="主代理",
        max_rounds=8,
        subagent_manager=manager,
        subagent_wait_on_finish=False,
    )
    started = time.monotonic()
    first_answer = harness.run("派发后台任务后先返回", emit=emit, run_id="demo-stop-main")
    first_return_ms = round((time.monotonic() - started) * 1000, 1)
    agent_id = manager.all_ids()[0]
    status_right_after_return = manager.get(agent_id)["status"]
    wait_ok = manager.wait_all(timeout=5.0)
    status_after_wait = manager.get(agent_id, include_result=True)["status"]
    second_answer = harness.run("继续汇总后台结果", emit=emit, run_id="demo-stop-main")
    injected = sum(1 for e in events if e["type"] == "subagent.injected")
    delivered = sum(1 for e in events if e["type"] == "subagent.delivered")
    manager.shutdown(join_timeout=1.0)
    return {
        "name": "主停子不停 / 恢复收件箱（加分项）",
        "first_answer": first_answer,
        "first_return_ms": first_return_ms,
        "agent_status_right_after_main_return": status_right_after_return,
        "status_after_wait": status_after_wait,
        "wait_ok": wait_ok,
        "second_answer": second_answer,
        "injected_events": injected,
        "delivered_events": delivered,
        "bonus_passed": status_right_after_return in {"running", "completed"}
        and status_after_wait == "completed"
        and injected == 1
        and delivered == 1
        and "杭州后台子代理" in second_answer,
    }


def main() -> int:
    OUTBOX_DIR.mkdir(parents=True, exist_ok=True)
    cities = run_cities_demo()
    stop_resume = run_stop_resume_demo()
    output = {
        "generated_at": utc_now_iso(),
        "command": "python -X utf8 demo/demo_subagents.py",
        "mode": "offline deterministic mock LLM + fake tools (no API key)",
        "cities_demo": cities,
        "stop_resume_demo": stop_resume,
        "all_passed": cities["raw_marker_only_in_outbox"]
        and cities["main_messages_have_notification"]
        and cities["delivered_events"] == 3
        and stop_resume["bonus_passed"],
    }
    OUT_JSON.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("=== Demo 1: 三城调研（非阻塞 + 并行 + 隔离 + 通知注入）===")
    print(f"墙钟: {cities['wall_ms']} ms；子代理耗时: {[a['elapsed_ms'] for a in cities['agents']]}")
    print("时间线：")
    for item in cities["timeline"]:
        print(f"  {item['ts']}  {item['type']:<22} {item['detail']}")
    print(f"最终回答: {cities['answer']}")
    print(f"隔离检查（原始标记只在 outbox）: {cities['raw_marker_only_in_outbox']}")
    print(f"outbox: {cities['outbox_files']}")
    print()
    print("=== Demo 2: 主停子不停 / 恢复收件箱 ===")
    print(f"第一次 run 返回耗时: {stop_resume['first_return_ms']} ms；回答: {stop_resume['first_answer']}")
    print(f"主返回瞬间子代理状态: {stop_resume['agent_status_right_after_main_return']}")
    print(f"等待后子代理状态: {stop_resume['status_after_wait']}")
    print(f"第二次 run 回答: {stop_resume['second_answer']}")
    print(f"通知注入次数: {stop_resume['injected_events']}；delivered 次数: {stop_resume['delivered_events']}")
    print()
    print(f"DEMO {'PASS' if output['all_passed'] else 'FAIL'}；证据: {OUT_JSON}")
    return 0 if output["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
