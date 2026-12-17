"""Agent 循环单测：用脚本化的假模型，离线验证循环、消息回填、错误处理与收尾。"""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.loop import _safe_preview, run_agent  # noqa: E402
from agent.mock_llm import ScriptedLLM  # noqa: E402
from tools.registry import FunctionCallProvider  # noqa: E402


def msg(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


def tc(call_id: str, name: str, args) -> SimpleNamespace:
    arguments = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=arguments))


class FakeLLM:
    """按脚本依次返回 (message, usage)，并记录每次请求时看到的消息。"""

    def __init__(self, script):
        self.script = list(script)
        self.seen: list[tuple[list[dict], list[dict] | None]] = []

    def __call__(self, messages, tools):
        self.seen.append((copy.deepcopy(messages), None if tools is None else [t["function"]["name"] for t in tools]))
        if not self.script:
            raise AssertionError("FakeLLM 脚本用完了，循环多调了一次模型")
        item = self.script.pop(0)
        if callable(item):
            return item(messages, tools)
        return item


class StubProvider:
    name = "stub"

    def __init__(self, results: dict | None = None):
        self.results = results or {}
        self.calls: list[tuple[str, dict]] = []

    def openai_tools(self):
        return [{
            "type": "function",
            "function": {"name": "web_search", "description": "stub",
                         "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}},
        }]

    def call(self, tool_name, args):
        self.calls.append((tool_name, args))
        if tool_name in self.results:
            return self.results[tool_name]
        return {"ok": True, "content": "STUB 观察结果", "error_type": None, "latency_ms": 7, "data": None}


USAGE = {"prompt": 10, "completion": 5}


class TestLoop(unittest.TestCase):
    def test_direct_answer_without_tools(self):
        llm = FakeLLM([(msg("直接回答"), USAGE)])
        provider = StubProvider()
        traj = run_agent("问题", provider, llm=llm)
        self.assertEqual(traj.final_answer, "直接回答")
        self.assertEqual(traj.step_count, 0)
        self.assertEqual(traj.total_tokens, {"prompt": 10, "completion": 5})
        self.assertEqual(traj.mode, "stub")
        # 第一次请求就带着系统提示和工具
        messages, tools = llm.seen[0]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("web_search", tools)
        self.assertIn("今天是", messages[0]["content"])

    def test_tool_call_then_final(self):
        llm = FakeLLM([
            (msg("先搜索", [tc("call_1", "web_search", {"query": "测试"})]), USAGE),
            (msg("最终答案"), USAGE),
        ])
        provider = StubProvider()
        traj = run_agent("问题", provider, llm=llm)

        self.assertEqual(traj.final_answer, "最终答案")
        self.assertEqual(traj.step_count, 1)
        self.assertEqual(traj.error_count, 0)
        self.assertEqual(traj.total_tokens, {"prompt": 20, "completion": 10})
        self.assertEqual(provider.calls, [("web_search", {"query": "测试"})])
        step = traj.steps[0]
        self.assertEqual(step.tool, "web_search")
        self.assertEqual(step.thought, "先搜索")
        self.assertEqual(step.observation, "STUB 观察结果")
        self.assertTrue(step.ok)

        # 第二次请求时，消息序列里已经有 assistant(tool_calls) + tool 结果
        messages, _ = llm.seen[1]
        roles = [m["role"] for m in messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])
        assistant = messages[2]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(messages[3]["tool_call_id"], "call_1")
        self.assertEqual(messages[3]["content"], "STUB 观察结果")

    def test_invalid_json_args_reported_to_model(self):
        llm = FakeLLM([
            (msg("", [tc("call_1", "web_search", "{not json")]), USAGE),
            (msg("修正后的答案"), USAGE),
        ])
        provider = StubProvider()
        traj = run_agent("问题", provider, llm=llm)
        self.assertEqual(provider.calls, [])  # 参数不合法就不执行
        self.assertEqual(traj.step_count, 1)
        self.assertFalse(traj.steps[0].ok)
        self.assertEqual(traj.steps[0].error_type, "args_error")
        self.assertIn("合法 JSON", traj.steps[0].observation)
        messages, _ = llm.seen[1]
        self.assertIn("合法 JSON", messages[-1]["content"])

    def test_multiple_tool_calls_in_one_message(self):
        llm = FakeLLM([
            (msg("并行查两件事", [tc("a", "web_search", {"query": "A"}),
                                  tc("b", "local_kb_search", {"query": "B"})]), USAGE),
            (msg("最终答案"), USAGE),
        ])
        provider = StubProvider()
        traj = run_agent("问题", provider, llm=llm)
        self.assertEqual(traj.step_count, 2)
        self.assertEqual([c[0] for c in provider.calls], ["web_search", "local_kb_search"])
        # 一条 assistant 消息带两个 tool_call，随后两条 tool 结果
        messages, _ = llm.seen[1]
        self.assertEqual(len(messages[2]["tool_calls"]), 2)
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["a", "b"])

    def test_tool_failure_is_fed_back(self):
        fail_res = {"ok": False, "content": "【web_search 失败】超时", "error_type": "timeout", "latency_ms": 3}
        llm = FakeLLM([
            (msg("", [tc("c1", "web_search", {"query": "x"})]), USAGE),
            (msg("查不到就直说"), USAGE),
        ])
        traj = run_agent("问题", StubProvider({"web_search": fail_res}), llm=llm)
        self.assertEqual(traj.error_count, 1)
        self.assertEqual(traj.steps[0].error_type, "timeout")
        messages, _ = llm.seen[1]
        self.assertIn("失败", messages[-1]["content"])

    def test_unknown_tool_goes_through_registry(self):
        llm = FakeLLM([
            (msg("", [tc("c1", "hack_tool", {})]), USAGE),
            (msg("换工具后回答"), USAGE),
        ])
        traj = run_agent("问题", FunctionCallProvider(), llm=llm)
        self.assertFalse(traj.steps[0].ok)
        self.assertEqual(traj.steps[0].error_type, "args_error")
        self.assertIn("未知工具", traj.steps[0].observation)
        self.assertIn("web_search", traj.steps[0].observation)

    def test_max_steps_triggers_forced_summary(self):
        seen_forced = {}

        def forced(messages, tools):
            seen_forced["tools"] = tools
            seen_forced["closing"] = messages[-1]["content"]
            return msg("已查到的总结"), USAGE

        llm = FakeLLM([
            (msg("", [tc("c1", "web_search", {"query": "x"})]), USAGE),
            forced,
        ])
        traj = run_agent("问题", StubProvider(), max_steps=1, llm=llm)
        self.assertEqual(traj.step_count, 1)
        self.assertEqual(traj.final_answer, "已查到的总结")
        self.assertIsNone(seen_forced["tools"])  # 收尾调用不带工具
        self.assertIn("工具调用次数已用完", seen_forced["closing"])
        self.assertIn("不要编造", seen_forced["closing"])

    def test_forced_summary_failure_does_not_crash(self):
        def boom(messages, tools):
            raise RuntimeError("network down")

        llm = FakeLLM([
            (msg("", [tc("c1", "web_search", {"query": "x"})]), USAGE),
            boom,
        ])
        traj = run_agent("问题", StubProvider(), max_steps=1, llm=llm)
        self.assertIn("收尾总结失败", traj.final_answer)
        self.assertIn("network down", traj.final_answer)

    def test_events_order(self):
        events: list[dict] = []
        llm = FakeLLM([(msg("", [tc("c", "web_search", {"query": "x"})]), USAGE), (msg("答案"), USAGE)])
        run_agent("问题", StubProvider(), llm=llm, emit=events.append)
        self.assertEqual([e["type"] for e in events], ["start", "tool_start", "step", "final"])
        self.assertEqual(events[0]["mode"], "stub")
        self.assertEqual(events[1]["tool"], "web_search")
        self.assertEqual(events[1]["step"], 1)
        self.assertEqual(events[3]["trajectory"]["final_answer"], "答案")

    def test_safe_preview(self):
        self.assertEqual(_safe_preview('{"a": 1}'), {"a": 1})
        self.assertEqual(_safe_preview("{bad"), {"_raw": "{bad"})


class TestScriptedLLM(unittest.TestCase):
    """--mock 用的脚本化模型：不调大模型，但能把 3 个工具串成一条轨迹。"""

    def test_scripted_flow(self):
        results = {
            "web_search": {"ok": True, "content": "搜索结果（Bing，1 条）：\n1. 标题\n   https://example.com/x\n   摘要：s",
                           "error_type": None, "latency_ms": 5, "data": None},
            "web_fetch": {"ok": True, "content": "标题：T\n链接：https://example.com/x\n正文（100 字）：\n内容",
                          "error_type": None, "latency_ms": 5, "data": None},
            "local_kb_search": {"ok": True, "content": "本地年报片段（BM25，Top 1）：\n[1] 示例 2024 年报 · 第 1 页",
                                "error_type": None, "latency_ms": 5, "data": None},
        }
        provider = StubProvider(results)
        traj = run_agent("DeepSeek 最近怎么样", provider, max_steps=5, llm=ScriptedLLM("DeepSeek 最近怎么样"))
        self.assertEqual([c[0] for c in provider.calls], ["web_search", "web_fetch", "local_kb_search"])
        self.assertEqual(provider.calls[1][1]["url"], "https://example.com/x")
        self.assertEqual(traj.step_count, 3)
        self.assertIn("演示模式", traj.final_answer)
        self.assertIn("web_search → web_fetch → local_kb_search", traj.final_answer)

    def test_scripted_flow_skips_fetch_when_no_url(self):
        results = {"web_search": {"ok": True, "content": "【web_search 失败】没有结果",
                                  "error_type": "empty", "latency_ms": 5, "data": None}}
        provider = StubProvider(results)
        traj = run_agent("随便问问", provider, max_steps=5, llm=ScriptedLLM("随便问问"))
        self.assertEqual([c[0] for c in provider.calls], ["web_search", "local_kb_search", "local_kb_search"])
        self.assertEqual(traj.step_count, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
