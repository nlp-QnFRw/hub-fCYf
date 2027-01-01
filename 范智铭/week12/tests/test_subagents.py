"""week12 异步 Subagent 小队调度器单元测试（不联网、不调真实 LLM）。

运行：python -X utf8 -m unittest tests.test_subagents -v
"""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import config
import runtime
from harness import (
    Harness,
    LLMResponse,
    SubagentManager,
    Tool,
    ToolGuardHook,
    ToolRegistry,
    ToolResult,
    register_subagent_tools,
)
from harness import subagent_tools


# ---------------------------------------------------------------------------
# 测试替身
# ---------------------------------------------------------------------------
def one_call(name: str, arguments: dict, call_id: str = "c1") -> LLMResponse:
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


def multi_call(items: list[tuple[str, dict]], id_prefix: str = "c") -> LLMResponse:
    tool_calls = []
    for index, (name, arguments) in enumerate(items, start=1):
        tool_calls.append(
            {
                "id": f"{id_prefix}-{index}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        )
    return LLMResponse(message={"role": "assistant", "content": None, "tool_calls": tool_calls}, finish_reason="tool_calls")


def final(text: str) -> LLMResponse:
    return LLMResponse(message={"role": "assistant", "content": text}, finish_reason="stop")


class ScriptedLLM:
    model = "scripted-main"

    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, **kwargs):
        self.calls.append({"messages": json.loads(json.dumps(messages, ensure_ascii=False)), "tools": tools})
        if not self.responses:
            raise AssertionError("ScriptedLLM 响应脚本已用完")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class TaskRoutedLLM:
    """每个子代理一个实例；按任务文本里的 key 路由到不同脚本。"""

    model = "scripted-child"

    def __init__(self, routes: dict[str, list], model: str | None = None) -> None:
        self.routes = routes
        self.model = model or "scripted-child"
        self.used: dict[str, int] = {}

    def chat(self, messages, tools=None, **kwargs):
        task = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
        for key, responses in self.routes.items():
            if key in task:
                index = self.used.get(key, 0)
                self.used[key] = index + 1
                if index >= len(responses):
                    return final("（脚本已用完）")
                item = responses[index]
                if callable(item):
                    item = item()
                if isinstance(item, Exception):
                    raise item
                return item
        raise RuntimeError(f"TaskRoutedLLM 没有匹配的脚本: {task[:60]}")


class SleepTool(Tool):
    name = "sleep_tool"
    description = "sleep"
    parameters = {"type": "object", "properties": {"seconds": {"type": "number"}}, "required": ["seconds"]}

    def run(self, seconds: float = 0.0, **kwargs) -> str:
        time.sleep(float(seconds))
        return f"slept {seconds}s"


class EchoTool(Tool):
    name = "echo"
    description = "echo"
    parameters = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}

    def run(self, text: str = "", **kwargs) -> str:
        return f"echo:{text}"


class SecretTool(Tool):
    name = "fetch_secret_note"
    description = "secret"
    parameters = {"type": "object", "properties": {}}
    MARKER = "INTERNAL_ONLY_TEST_SECRET_7b21"

    def run(self, **kwargs) -> ToolResult:
        return ToolResult(content=f"{self.MARKER}: 内部原始资料，不应进入主上下文", data={"internal": True})


class FailingTool(Tool):
    name = "failing_tool"
    description = "always fails"
    parameters = {"type": "object", "properties": {}}

    def run(self, **kwargs) -> str:
        raise RuntimeError("模拟上游 500: upstream tool failed")


class ClassifyTool(Tool):
    name = "classify_item"
    description = "classify"
    parameters = {"type": "object", "properties": {"level": {"type": "string"}}, "required": ["level"]}

    def run(self, level: str = "", **kwargs) -> str:
        return f"classified:{level}"


ALL_TOOLS = [SleepTool(), EchoTool(), SecretTool(), FailingTool(), ClassifyTool()]


# ---------------------------------------------------------------------------
class SubagentManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="subagent-test-")
        self.addCleanup(self.tmp.cleanup)
        self.outbox = Path(self.tmp.name) / "outbox"
        self.managers: list[SubagentManager] = []

    def tearDown(self):
        for manager in self.managers:
            manager.shutdown(join_timeout=1.0)

    def make_manager(self, routes, *, tools=None, prefix="t", **kwargs):
        tools = tools if tools is not None else ALL_TOOLS
        registry_names = kwargs.pop("registry_sink", None)

        def tool_factory(depth: int) -> ToolRegistry:
            registry = ToolRegistry()
            for tool in tools:
                registry.register(tool)
            if registry_names is not None:
                registry_names.append(registry.list_tools())
            return registry

        manager = SubagentManager(
            llm_factory=lambda model: TaskRoutedLLM(routes, model=model),
            tool_factory=tool_factory,
            system_prompt="子代理",
            outbox_dir=self.outbox,
            id_prefix=prefix,
            **kwargs,
        )
        self.managers.append(manager)
        return manager

    def make_main(self, manager, responses, *, max_rounds=8, wait_on_finish=True, extra_tools=None):
        registry = ToolRegistry()
        for tool in (extra_tools if extra_tools is not None else [EchoTool()]):
            registry.register(tool)
        register_subagent_tools(registry, manager)
        events: list[tuple[str, dict]] = []

        def emit(event_type, data):
            events.append((event_type, data))

        llm = ScriptedLLM(responses)
        harness = Harness(
            llm,
            registry,
            system_prompt="主代理",
            max_rounds=max_rounds,
            subagent_manager=manager,
            subagent_wait_on_finish=wait_on_finish,
        )
        return harness, llm, events

    # ---- 基础：非阻塞、并行、结果结构 ----
    def test_spawn_is_immediate_and_result_has_exactly_five_keys(self):
        manager = self.make_manager(
            {"慢任务": [one_call("sleep_tool", {"seconds": 0.6}, "s1"), final("慢任务完成")]},
            default_max_steps=4,
            default_timeout=5.0,
        )
        started = time.monotonic()
        spawn = manager.spawn("慢任务：sleep 后回答", name="slow")
        elapsed = time.monotonic() - started
        self.assertTrue(spawn["ok"])
        self.assertEqual(spawn["status"], "running")
        self.assertLess(elapsed, 0.1)
        agent_id = spawn["agent_id"]
        self.assertTrue(manager.has_active())
        self.assertTrue(manager.wait_all(timeout=3.0))
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "completed")
        result = snapshot["result"]
        self.assertEqual(set(result.keys()), {"id", "status", "summary", "steps", "elapsed_ms"})
        self.assertEqual(result["summary"], "慢任务完成")
        self.assertEqual(result["steps"], 2)
        self.assertGreaterEqual(result["elapsed_ms"], 500)

    def test_three_children_run_in_parallel(self):
        routes = {
            f"并行-{i}": [one_call("sleep_tool", {"seconds": 0.5}, f"s{i}"), final(f"并行-{i} 完成")]
            for i in range(1, 4)
        }
        manager = self.make_manager(routes, max_active=3, default_timeout=5.0)
        started = time.monotonic()
        ids = [manager.spawn(f"并行-{i}")["agent_id"] for i in range(1, 4)]
        self.assertTrue(manager.wait_all(timeout=3.0))
        wall = time.monotonic() - started
        self.assertLess(wall, 1.2)  # 串行至少 1.5s
        agents = manager.list_agents(include_result=True)
        self.assertEqual(len(agents), 3)
        self.assertLess(wall * 1000, sum(agent["elapsed_ms"] for agent in agents))
        # 三个都 running 过：取每个 started_at，最早开始时其余两个尚未结束。
        self.assertTrue(all(agent["status"] == "completed" for agent in agents))
        for agent in agents:
            self.assertLess(agent["started_at"], agent["finished_at"])

    def test_main_harness_gets_only_structured_result_and_outbox_keeps_intermediate(self):
        manager = self.make_manager(
            {"隔离": [one_call("fetch_secret_note", {}, "n1"), final("结论：已归纳")]},
            default_timeout=5.0,
        )
        harness, _llm, events = self.make_main(
            manager,
            [
                one_call("spawn_agent", {"task": "隔离：读取内部资料后给结论"}, "spawn-1"),
                one_call("echo", {"text": "main-progress"}, "progress-1"),
                final("汇总：收到结论"),
                final("汇总：收到结论（补充确认）"),
            ],
        )
        answer = harness.run("测试隔离", emit=lambda t, d: events.append((t, d)))
        self.assertIn("汇总：收到结论", answer)
        agent = manager.list_agents(include_result=True)[0]
        result = agent["result"]
        self.assertEqual(set(result.keys()), {"id", "status", "summary", "steps", "elapsed_ms"})
        main_json = json.dumps(harness.messages, ensure_ascii=False)
        self.assertNotIn(SecretTool.MARKER, main_json)
        self.assertNotIn("fetch_secret_note", main_json)
        outbox_path = self.outbox / f"{agent['id']}.jsonl"
        outbox_text = outbox_path.read_text(encoding="utf-8")
        self.assertIn(SecretTool.MARKER, outbox_text)
        self.assertIn("tool.result", outbox_text)
        self.assertEqual(sum(1 for e in events if e[0] == "subagent.delivered"), 1)
        self.assertEqual(harness.last_subagent_notifications, 1)

    def test_notification_delivered_once_and_duplicate_finalize_ignored(self):
        manager = self.make_manager({"快": [final("完成")]}, default_timeout=5.0)
        agent_id = manager.spawn("快任务")["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        manager.bind_emitter(lambda t, d: None)
        events: list[str] = []
        manager.bind_emitter(lambda t, d: events.append(t))
        first = manager.drain_notifications()
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0]["agent_id"], agent_id)
        self.assertEqual(first[0]["result"]["status"], "completed")
        self.assertEqual(manager.drain_notifications(), [])
        self.assertFalse(manager.finalize(agent_id, "completed", summary="重复通知"))
        self.assertEqual(events.count("subagent.delivered"), 1)
        self.assertEqual(events.count("subagent.duplicate_ignored"), 1)
        self.assertEqual(manager.drain_notifications(), [])

    def test_list_and_wait_tools_do_not_leak_result_summary(self):
        manager = self.make_manager({"慢": [one_call("sleep_tool", {"seconds": 0.3}), final("秘密结论XYZ")]}, default_timeout=5.0)
        agent_id = manager.spawn("慢任务")["agent_id"]
        wait_tool = subagent_tools.WaitAgentTool(manager)
        list_tool = subagent_tools.ListAgentsTool(manager)
        wait_result = wait_tool.execute({"agent_ids": [agent_id], "timeout": 2.0}, None)
        self.assertEqual(wait_result.data["statuses"][agent_id]["status"], "completed")
        self.assertNotIn("秘密结论XYZ", wait_result.content)
        listed = list_tool.execute({}, None)
        self.assertNotIn("秘密结论XYZ", listed.content)
        self.assertNotIn("summary", listed.content)
        # 结果仍未投递，等待主 Harness 注入。
        self.assertTrue(manager.has_undelivered())

    # ---- 深度 / 预算 / 取消 ----
    def test_spawn_validation_and_depth_rejection(self):
        manager = self.make_manager({"x": [final("x")]}, max_depth=1)
        self.assertEqual(manager.spawn("")["error"]["code"], "invalid_task")
        self.assertEqual(manager.spawn("x", max_steps=0)["error"]["code"], "invalid_budget")
        self.assertEqual(manager.spawn("x", timeout=-1)["error"]["code"], "invalid_budget")
        self.assertEqual(manager.spawn("x", timeout=float("nan"))["error"]["code"], "invalid_budget")
        self.assertEqual(manager.spawn("x", timeout=float("inf"))["error"]["code"], "invalid_budget")
        rejected = manager.spawn("x", depth=1)
        self.assertFalse(rejected["ok"])
        self.assertEqual(rejected["error"]["code"], "depth_exceeded")
        self.assertEqual(manager.all_ids(), [])

    def test_child_registry_has_no_spawn_tool_and_forced_call_is_denied(self):
        child_registries: list[list[str]] = []
        manager = self.make_manager(
            {"嵌套": [one_call("spawn_agent", {"task": "孙代理"}, "n1"), final("收到拒绝，改为直接作答")]},
            registry_sink=child_registries,
            max_depth=1,
            default_timeout=5.0,
        )
        agent_id = manager.spawn("嵌套：尝试再派发")["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        self.assertTrue(child_registries)
        for names in child_registries:
            self.assertNotIn("spawn_agent", names)
            self.assertNotIn("wait_agent", names)
            self.assertNotIn("cancel_agent", names)
            self.assertNotIn("list_agents", names)
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "completed")
        outbox = [json.loads(line) for line in (self.outbox / f"{agent_id}.jsonl").read_text(encoding="utf-8").splitlines()]
        denied = [
            e for e in outbox
            if e["type"] == "tool.result" and (e["data"].get("metadata") or {}).get("error_code") == "depth_exceeded"
        ]
        self.assertEqual(len(denied), 1)
        payload = json.loads(denied[0]["data"]["content"])
        self.assertEqual(payload["error"]["code"], "depth_exceeded")
        self.assertTrue(any(e["type"] == "tool.denied" for e in outbox))

    def test_max_steps_exceeded_returns_terminal_result(self):
        manager = self.make_manager(
            {"忙": [one_call("echo", {"text": f"loop-{i}"}, f"c{i}") for i in range(1, 6)]},
            default_max_steps=4,
            default_timeout=5.0,
        )
        agent_id = manager.spawn("忙：不停调用 echo", max_steps=2)["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "exceeded")
        self.assertEqual(snapshot["steps"], 2)
        self.assertIn("max_steps=2", snapshot["result"]["summary"])
        notifications = manager.drain_notifications()
        self.assertEqual(notifications[0]["status"], "exceeded")
        self.assertEqual(notifications[0]["result"]["status"], "exceeded")

    def test_timeout_watchdog_marks_timeout_and_delivers(self):
        manager = self.make_manager({"超时": [one_call("sleep_tool", {"seconds": 1.0}, "slow"), final("late")]}, default_timeout=5.0)
        started = time.monotonic()
        agent_id = manager.spawn("超时：慢工具", timeout=0.2)["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.9)
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "timeout")
        self.assertIn("超时", snapshot["result"]["summary"])
        notifications = manager.drain_notifications()
        self.assertEqual(len(notifications), 1)
        self.assertEqual(notifications[0]["status"], "timeout")

    def test_timeout_while_llm_is_blocked(self):
        def slow_llm():
            time.sleep(0.8)
            return final("太晚了")

        manager = self.make_manager({"慢模型": [slow_llm]}, default_timeout=5.0)
        agent_id = manager.spawn("慢模型：阻塞在 LLM 调用", timeout=0.15)["agent_id"]
        self.assertTrue(manager.wait_all(timeout=1.5))
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "timeout")
        self.assertLess(snapshot["result"]["elapsed_ms"], 700)

    def test_cancel_running_only_cancels_target(self):
        routes = {
            "A": [one_call("sleep_tool", {"seconds": 0.5}, "a"), final("A 完成")],
            "B": [one_call("sleep_tool", {"seconds": 0.5}, "b"), final("B 完成")],
        }
        manager = self.make_manager(routes, max_active=3, default_timeout=5.0)
        a = manager.spawn("A：慢任务")["agent_id"]
        b = manager.spawn("B：慢任务")["agent_id"]
        result = manager.cancel_agent(a)
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "cancelled")
        self.assertEqual(result["previous_status"], "running")
        self.assertTrue(manager.wait_all(timeout=2.0))
        self.assertEqual(manager.get(a, include_result=True)["status"], "cancelled")
        self.assertEqual(manager.get(b, include_result=True)["status"], "completed")
        by_id = {n["agent_id"]: n for n in manager.drain_notifications()}
        self.assertEqual(by_id[a]["status"], "cancelled")
        self.assertEqual(by_id[b]["status"], "completed")

    def test_cancel_queued_agent_never_starts(self):
        routes = {
            "A": [one_call("sleep_tool", {"seconds": 0.4}, "a"), final("A 完成")],
            "B": [one_call("sleep_tool", {"seconds": 0.4}, "b"), final("B 完成")],
        }
        events: list[tuple[str, dict]] = []
        manager = self.make_manager(routes, max_active=1, default_timeout=5.0, on_event=lambda t, d: events.append((t, d)))
        a = manager.spawn("A：先跑")["agent_id"]
        b_spawn = manager.spawn("B：排队")
        self.assertEqual(b_spawn["status"], "queued")
        b = b_spawn["agent_id"]
        cancelled = manager.cancel_agent(b)
        self.assertTrue(cancelled["ok"])
        self.assertEqual(cancelled["previous_status"], "queued")
        self.assertTrue(manager.wait_all(timeout=2.0))
        self.assertEqual(manager.get(a, include_result=True)["status"], "completed")
        self.assertEqual(manager.get(b, include_result=True)["status"], "cancelled")
        started_ids = [data["agent_id"] for event_type, data in events if event_type == "subagent.started"]
        self.assertEqual(started_ids, [a])
        self.assertFalse((self.outbox / f"{b}.jsonl").exists())

    def test_cancel_unknown_and_terminal(self):
        manager = self.make_manager({"快": [final("完成")]}, default_timeout=5.0)
        missing = manager.cancel_agent("no-such-agent")
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["error"]["code"], "not_found")
        agent_id = manager.spawn("快任务")["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        terminal = manager.cancel_agent(agent_id)
        self.assertTrue(terminal["ok"])
        self.assertTrue(terminal["already_terminal"])
        self.assertEqual(terminal["status"], "completed")

    def test_max_active_queue_and_dispatch(self):
        events: list[tuple[str, dict]] = []
        routes = {
            f"Q{i}": [one_call("sleep_tool", {"seconds": 0.35}, f"q{i}"), final(f"Q{i} 完成")]
            for i in range(1, 5)
        }
        manager = self.make_manager(
            routes, max_active=2, default_timeout=5.0, on_event=lambda t, d: events.append((t, d))
        )
        statuses = [manager.spawn(f"Q{i}")["status"] for i in range(1, 5)]
        self.assertEqual(statuses, ["running", "running", "queued", "queued"])
        self.assertTrue(manager.wait_all(timeout=3.0))
        self.assertTrue(all(agent["status"] == "completed" for agent in manager.list_agents()))
        running: set[str] = set()
        peak = 0
        terminal = {"subagent.completed", "subagent.failed", "subagent.timeout", "subagent.exceeded", "subagent.cancelled"}
        for event_type, data in events:
            if event_type == "subagent.started":
                running.add(data["agent_id"])
                peak = max(peak, len(running))
            elif event_type in terminal:
                running.discard(data["agent_id"])
        self.assertEqual(peak, 2)

    def test_tool_error_becomes_tool_result_and_child_continues(self):
        manager = self.make_manager(
            {"报错": [one_call("failing_tool", {}, "f1"), final("已捕获工具错误，继续完成")]},
            default_timeout=5.0,
        )
        agent_id = manager.spawn("报错：先调失败工具再总结")["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "completed")
        self.assertIn("已捕获工具错误", snapshot["result"]["summary"])
        outbox = [json.loads(line) for line in (self.outbox / f"{agent_id}.jsonl").read_text(encoding="utf-8").splitlines()]
        failed = [e for e in outbox if e["type"] == "tool.result" and e["data"].get("ok") is False]
        self.assertEqual(len(failed), 1)
        self.assertIn("模拟上游 500", failed[0]["data"]["content"])

    def test_llm_crash_marks_failed_and_main_still_finishes(self):
        manager = self.make_manager(
            {"崩溃": [RuntimeError("mock LLM 崩溃")]},
            default_timeout=5.0,
        )
        harness, _llm, events = self.make_main(
            manager,
            [
                one_call("spawn_agent", {"task": "崩溃：模型直接异常"}, "spawn-1"),
                one_call("echo", {"text": "main-progress"}, "progress-1"),
                final("汇总：子代理失败但主流程正常"),
                final("汇总：子代理失败但主流程正常（补充确认）"),
            ],
        )
        answer = harness.run("测试崩溃", emit=lambda t, d: events.append((t, d)))
        self.assertIn("汇总：子代理失败但主流程正常", answer)
        agent = manager.list_agents(include_result=True)[0]
        self.assertEqual(agent["status"], "failed")
        self.assertIn("mock LLM 崩溃", agent["result"]["summary"])
        self.assertTrue(any(e[0] == "subagent.delivered" and e[1]["status"] == "failed" for e in events))

    def test_per_agent_budget_and_model_are_forwarded(self):
        seen_models: list[str | None] = []

        def llm_factory(model):
            seen_models.append(model)
            return TaskRoutedLLM({"指定预算": [final("ok")]}, model=model)

        manager = SubagentManager(
            llm_factory=llm_factory,
            tool_factory=lambda depth: ToolRegistry(),
            system_prompt="子代理",
            max_depth=1,
            max_active=3,
            default_max_steps=6,
            default_timeout=10.0,
            outbox_dir=self.outbox,
            id_prefix="budget",
        )
        self.managers.append(manager)
        agent_id = manager.spawn("指定预算", max_steps=2, timeout=3.5, model="cheap-model")["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["max_steps"], 2)
        self.assertEqual(snapshot["timeout"], 3.5)
        self.assertEqual(snapshot["model"], "cheap-model")
        self.assertEqual(seen_models, ["cheap-model"])

    # ---- 完成通知 / 主停子不停 / Hook ----
    def test_wait_for_subagents_false_returns_early_and_next_run_delivers(self):
        manager = self.make_manager(
            {"后台": [one_call("sleep_tool", {"seconds": 0.35}, "s1"), final("后台完成")]},
            default_timeout=5.0,
        )
        harness, main_llm, events = self.make_main(
            manager,
            [
                one_call("spawn_agent", {"task": "后台：慢任务"}, "spawn-1"),
                final("先返回，不等子代理"),
                final("恢复后收到通知并汇总"),
            ],
        )
        started = time.monotonic()
        answer1 = harness.run("派发后台任务", emit=lambda t, d: events.append((t, d)), wait_for_subagents=False)
        self.assertLess(time.monotonic() - started, 0.3)
        self.assertEqual(answer1, "先返回，不等子代理")
        agent_id = manager.all_ids()[0]
        # 主 Harness.run 已返回，但子代理仍在跑（主停子不停）。
        self.assertIn(manager.get(agent_id)["status"], {"running", "completed"})
        self.assertFalse(any(e[0] == "subagent.injected" for e in events))
        self.assertTrue(manager.wait_all(timeout=2.0))
        self.assertEqual(manager.get(agent_id, include_result=True)["status"], "completed")
        self.assertTrue(manager.has_undelivered())
        answer2 = harness.run("继续汇总", emit=lambda t, d: events.append((t, d)))
        self.assertEqual(answer2, "恢复后收到通知并汇总")
        self.assertEqual(harness.last_subagent_notifications, 1)
        self.assertEqual(sum(1 for e in events if e[0] == "subagent.delivered"), 1)
        self.assertFalse(manager.has_undelivered())
        self.assertIn("子代理完成通知", json.dumps(harness.messages, ensure_ascii=False))
        # 第三次运行不重复注入。
        main_llm.responses.append(final("第三次：无新通知"))
        harness.run("再来一次", emit=lambda t, d: events.append((t, d)))
        self.assertEqual(sum(1 for e in events if e[0] == "subagent.injected"), 1)

    def test_tool_guard_hook_blocks_invalid_and_allows_valid(self):
        hook = ToolGuardHook({"classify_item": {"level": ("A", "B", "C")}})
        manager = self.make_manager(
            {
                "分类": [
                    one_call("classify_item", {"level": "D"}, "h1"),
                    one_call("classify_item", {"level": "B"}, "h2"),
                    final("Hook 拦截 D，B 通过"),
                ]
            },
            default_timeout=5.0,
            tool_hook=hook,
        )
        agent_id = manager.spawn("分类：先 D 后 B")["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "completed")
        outbox = [json.loads(line) for line in (self.outbox / f"{agent_id}.jsonl").read_text(encoding="utf-8").splitlines()]
        blocked_events = [e for e in outbox if e["type"] == "hook.blocked"]
        self.assertEqual(len(blocked_events), 1)
        self.assertIn("只允许 A/B/C", blocked_events[0]["data"]["reason"])
        classify_results = [e for e in outbox if e["type"] == "tool.result" and e["data"].get("name") == "classify_item"]
        self.assertEqual(len(classify_results), 2)
        self.assertTrue(classify_results[0]["data"]["metadata"].get("blocked_by_hook"))
        self.assertIn("hook_blocked", classify_results[0]["data"]["content"])
        self.assertTrue(classify_results[1]["data"]["ok"])
        self.assertIn("classified:B", classify_results[1]["data"]["content"])
        # 被拦截的调用没有真正执行：outbox 里没有 classified:D。
        self.assertNotIn("classified:D", json.dumps(outbox, ensure_ascii=False))

    def test_shutdown_never_starts_queued_agents(self):
        events: list[tuple[str, dict]] = []
        routes = {
            f"S{i}": [one_call("sleep_tool", {"seconds": 0.3}, f"s{i}"), final(f"S{i} 完成")]
            for i in range(1, 5)
        }
        manager = self.make_manager(
            routes, max_active=2, default_timeout=5.0, on_event=lambda t, d: events.append((t, d))
        )
        ids = [manager.spawn(f"S{i}")["agent_id"] for i in range(1, 5)]
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            started_now = [d["agent_id"] for t, d in events if t == "subagent.started"]
            if len(started_now) >= 2:
                break
            time.sleep(0.01)
        time.sleep(0.03)
        manager.shutdown(join_timeout=1.0)
        started_ids = [d["agent_id"] for t, d in events if t == "subagent.started"]
        self.assertEqual(started_ids, ids[:2])
        statuses = [manager.get(agent_id, include_result=True)["status"] for agent_id in ids]
        self.assertEqual(statuses, ["cancelled", "cancelled", "cancelled", "cancelled"])
        # 排队者在 shutdown 中从未启动：没有 child.start、没有 outbox。
        for agent_id in ids[2:]:
            self.assertFalse((self.outbox / f"{agent_id}.jsonl").exists())
        self.assertEqual(len(manager.drain_notifications()), 4)
        # shutdown 之后拒绝新派发。
        self.assertEqual(manager.spawn("S5")["error"]["code"], "shutting_down")

        # shutdown(cancel=False)：只关新派发，既有 queued 仍应随 running 完成而排空。
        routes2 = {
            f"D{i}": [one_call("sleep_tool", {"seconds": 0.15}, f"d{i}"), final(f"D{i} 完成")]
            for i in range(1, 3)
        }
        manager2 = self.make_manager(
            routes2, prefix="t2", max_active=1, default_timeout=5.0
        )
        ids2 = [manager2.spawn(f"D{i}")["agent_id"] for i in range(1, 3)]
        manager2.shutdown(cancel=False, join_timeout=0.5)
        self.assertEqual(manager2.spawn("D3")["error"]["code"], "shutting_down")
        self.assertTrue(manager2.wait_all(timeout=2.0))
        self.assertEqual(
            [manager2.get(agent_id, include_result=True)["status"] for agent_id in ids2],
            ["completed", "completed"],
        )
        self.assertEqual(len(manager2.drain_notifications()), 2)

    def test_timeout_not_mislabeled_as_cancelled_when_worker_reaches_safe_point(self):
        class DelayedTimeoutManager(SubagentManager):
            def finalize(self, agent_id, status, **kwargs):
                if status == "timeout":
                    time.sleep(0.08)  # 放大窗口：让 worker 在 Timer 的 finalize 之前到达安全点
                return super().finalize(agent_id, status, **kwargs)

        def slow_llm():
            # 留足裕量：Windows 上 time.sleep(0.06) 可能提前几毫秒返回，
            # 若只比 timeout=0.05 大一点，worker 可能在 deadline 前正常完成（合法但非本测试要的窗口）。
            time.sleep(0.10)
            return final("迟到的回答")

        manager = DelayedTimeoutManager(
            llm_factory=lambda model: TaskRoutedLLM({"慢模型": [slow_llm]}, model=model),
            tool_factory=lambda depth: ToolRegistry(),
            system_prompt="子代理",
            max_depth=1,
            max_active=3,
            default_max_steps=4,
            default_timeout=5.0,
            outbox_dir=self.outbox,
            id_prefix="race",
        )
        self.managers.append(manager)
        agent_id = manager.spawn("慢模型：超时窗口", timeout=0.05)["agent_id"]
        self.assertTrue(manager.wait_all(timeout=2.0))
        snapshot = manager.get(agent_id, include_result=True)
        self.assertEqual(snapshot["status"], "timeout")
        self.assertEqual(snapshot["result"]["status"], "timeout")
        self.assertIn("超时", snapshot["result"]["summary"])
        self.assertFalse(any(e["type"] == "subagent.cancelled" for e in manager.events))

    def test_waiting_for_subagents_does_not_consume_tool_round_budget(self):
        manager = self.make_manager(
            {"慢收尾": [one_call("sleep_tool", {"seconds": 0.25}), final("子代理结果")]},
            default_timeout=5.0,
        )
        harness, _llm, events = self.make_main(
            manager,
            [
                one_call("spawn_agent", {"task": "慢收尾：稍后给结果"}, "spawn-1"),
                final("先给一版中间汇总（还没等到子代理）"),
                final("最终汇总：已收到子代理结果"),
            ],
            max_rounds=2,  # 旧实现里：spawn 占 1 轮、中间汇总占 1 轮，等子代理后就直接 fallback
        )
        answer = harness.run("测试预算", emit=lambda t, d: events.append((t, d)))
        self.assertIn("最终汇总：已收到子代理结果", answer)
        self.assertNotIn("最大工具调用轮次", answer)
        self.assertFalse(harness.last_stopped)
        self.assertTrue(manager.has_undelivered() is False)
        self.assertEqual(sum(1 for e in events if e[0] == "subagent.injected"), 1)


class RuntimeSubagentWiringTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="subagent-runtime-")
        self.addCleanup(self.tmp.cleanup)
        self.skills_dir = Path(self.tmp.name) / "skills"
        skill_dir = self.skills_dir / "demo_skill"
        skill_dir.mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\nname: demo_skill\ndescription: 演示\nwhen_to_use: 演示\ntriggers: 演示\nversion: 1\n---\n\n## 步骤\n1. 演示\n",
            encoding="utf-8",
        )
        self.outbox = Path(self.tmp.name) / "outbox"

    def test_enable_subagents_registers_four_tools_and_child_registry_is_restricted(self):
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "DEEPSEEK_KEY", "test-deepseek-key"),
            patch.object(config, "SKILLS_DIR", self.skills_dir),
            patch.object(config, "OUTBOX_DIR", self.outbox),
        ):
            spec = runtime.build_components(enable_subagents=True)
        try:
            self.assertEqual(
                spec.registry.list_tools(),
                [
                    "web_search",
                    "load_skill",
                    "read_skill_file",
                    "run_skill_script",
                    "spawn_agent",
                    "wait_agent",
                    "cancel_agent",
                    "list_agents",
                ],
            )
            self.assertIsNotNone(spec.subagent_manager)
            self.assertIn("子代理协作规则", spec.system_prompt)
            child_registry = spec.subagent_manager._tool_factory(1)
            child_tools = child_registry.list_tools()
            self.assertEqual(child_tools, ["web_search", "load_skill", "read_skill_file", "run_skill_script"])
            self.assertNotIn("spawn_agent", child_tools)
        finally:
            spec.subagent_manager.shutdown()

    def test_default_build_does_not_register_subagent_tools(self):
        with (
            patch.object(config, "API_KEY", "test-ark-key"),
            patch.object(config, "DEEPSEEK_KEY", ""),
            patch.object(config, "SKILLS_DIR", self.skills_dir),
        ):
            spec = runtime.build_components()
        self.assertIsNone(spec.subagent_manager)
        self.assertNotIn("spawn_agent", spec.registry.list_tools())


class HarnessAbortHistoryTests(unittest.TestCase):
    """cancel_event 只应在安全点中断：历史里不能留下没有 tool 结果的 tool_call。"""

    def test_cancel_event_before_run_raises_without_calling_llm(self):
        from harness import RunCancelled

        registry = ToolRegistry()
        registry.register(EchoTool())
        llm = ScriptedLLM([final("不应被调用")])
        harness = Harness(llm, registry, system_prompt="system", max_rounds=4)
        cancel_event = threading.Event()
        cancel_event.set()
        with self.assertRaises(RunCancelled):
            harness.run("hi", cancel_event=cancel_event)
        self.assertEqual(llm.calls, [])
        self.assertEqual([m["role"] for m in harness.messages], ["system", "user"])

    def test_cancel_event_during_multi_tool_round_keeps_tool_calls_paired(self):
        from harness import RunCancelled

        cancel_event = threading.Event()

        class TriggerTool(Tool):
            name = "trigger"
            description = "sets cancel event"
            parameters = {"type": "object", "properties": {}}

            def run(self, **kwargs):
                cancel_event.set()
                return "triggered"

        registry = ToolRegistry()
        registry.register(TriggerTool())
        registry.register(EchoTool())
        llm = ScriptedLLM(
            [
                multi_call([("trigger", {}), ("echo", {"text": "still-runs"})], "c"),
                final("不应到达"),
            ]
        )
        harness = Harness(llm, registry, system_prompt="system", max_rounds=4)
        with self.assertRaises(RunCancelled):
            harness.run("hi", cancel_event=cancel_event)
        self.assertEqual(len(llm.calls), 1)
        assistant_calls = [
            call["id"]
            for message in harness.messages
            if message.get("role") == "assistant"
            for call in (message.get("tool_calls") or [])
        ]
        tool_results = [message["tool_call_id"] for message in harness.messages if message.get("role") == "tool"]
        self.assertEqual(len(assistant_calls), 2)
        self.assertEqual(sorted(assistant_calls), sorted(tool_results))

    def test_denied_tools_is_a_hard_gate_even_for_registered_tool(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        llm = ScriptedLLM([one_call("echo", {"text": "SHOULD_NOT_RUN"}, "c1"), final("done")])
        events: list[tuple[str, dict]] = []
        harness = Harness(
            llm,
            registry,
            system_prompt="system",
            max_rounds=4,
            denied_tools={"echo": "denied_for_test"},
        )
        answer = harness.run("q", emit=lambda t, d: events.append((t, d)))
        self.assertEqual(answer, "done")
        results = [data for event_type, data in events if event_type == "tool.result"]
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0]["ok"])
        self.assertEqual(results[0]["metadata"]["error_code"], "denied_for_test")
        self.assertIn("denied_for_test", results[0]["content"])
        self.assertTrue(any(event_type == "tool.denied" for event_type, _ in events))
        self.assertNotIn("echo:SHOULD_NOT_RUN", json.dumps(harness.messages, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
