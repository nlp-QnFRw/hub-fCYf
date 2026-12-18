import json
import unittest

from harness.demo import DemoLLM, DemoSearchProvider
from harness.harness import Harness
from harness.llm_client import LLMResponse
from harness.tool import Tool, ToolContext, ToolRegistry, ToolResult
from harness.web_search import WebSearchTool


class ScriptedLLM:
    model = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, **kwargs):
        self.calls.append(
            {
                "messages": json.loads(json.dumps(messages)),
                "tools": tools,
                "kwargs": kwargs,
            }
        )
        if not self.responses:
            raise AssertionError("LLM 没有更多脚本响应")
        return self.responses.pop(0)


class EchoTool(Tool):
    name = "echo"
    description = "echo"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def run(self, text, **kwargs):
        return ToolResult(content=f"echo:{text}", data={"text": text})


class BreakingTool(Tool):
    name = "break"
    description = "always fails"
    parameters = {"type": "object", "properties": {}}

    def run(self, **kwargs):
        raise RuntimeError("boom")


class ContextTool(Tool):
    name = "context"
    description = "captures context"
    parameters = {"type": "object", "properties": {}}

    def __init__(self):
        self.contexts = []

    def run(self, **kwargs):
        return "ok"

    def execute(self, arguments, context=None):
        self.contexts.append(context)
        return ToolResult(content="ok", data={"run_id": context.run_id if context else None})


def tool_call_message(name, arguments, call_id="call_1"):
    return LLMResponse(
        message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        },
        finish_reason="tool_calls",
        usage={"total_tokens": 10},
    )


def final_message(content):
    return LLMResponse(
        message={"role": "assistant", "content": content},
        finish_reason="stop",
        usage={"total_tokens": 20},
    )


class HarnessTests(unittest.TestCase):
    def make_harness(self, responses, *, max_rounds=5, tool=None):
        registry = ToolRegistry()
        registry.register(tool or EchoTool())
        llm = ScriptedLLM(responses)
        harness = Harness(llm, registry, system_prompt="system prompt", max_rounds=max_rounds)
        return harness, llm, registry

    def test_tool_loop_event_order_and_history(self):
        harness, llm, registry = self.make_harness(
            [
                tool_call_message("echo", '{"text": "hi"}'),
                final_message("final answer"),
            ]
        )
        events = []
        answer = harness.run(
            "question",
            emit=lambda event_type, data: events.append((event_type, data)),
            run_id="run-1",
        )

        self.assertEqual(answer, "final answer")
        self.assertEqual(
            [event_type for event_type, _ in events],
            [
                "llm.request",
                "llm.response",
                "tool.call",
                "tool.result",
                "llm.request",
                "llm.response",
                "assistant.message",
            ],
        )
        self.assertEqual(events[0][1]["round"], 1)
        self.assertEqual(events[0][1]["tools"], ["echo"])
        self.assertEqual(events[2][1]["arguments"], {"text": "hi"})
        self.assertTrue(events[3][1]["ok"])
        self.assertEqual(events[3][1]["metadata"], {"text": "hi"})
        self.assertEqual(events[-1][1]["rounds"], 2)
        self.assertEqual(events[-1][1]["tool_calls"], 1)

        roles = [message["role"] for message in harness.messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])
        self.assertEqual(harness.messages[3]["tool_call_id"], "call_1")
        self.assertEqual(harness.messages[3]["content"], "echo:hi")
        self.assertEqual(harness.messages[-1]["content"], "final answer")
        self.assertEqual(llm.calls[0]["messages"][0]["content"], "system prompt")

    def test_tool_failure_is_returned_to_model_and_loop_continues(self):
        harness, _, _ = self.make_harness(
            [tool_call_message("break", "{}"), final_message("sorry")],
            tool=BreakingTool(),
        )
        events = []
        answer = harness.run("q", emit=lambda t, d: events.append((t, d)))

        self.assertEqual(answer, "sorry")
        result_event = next(data for event_type, data in events if event_type == "tool.result")
        self.assertFalse(result_event["ok"])
        self.assertIn("boom", result_event["content"])
        tool_message = next(message for message in harness.messages if message["role"] == "tool")
        self.assertIn("boom", tool_message["content"])

    def test_unknown_tool_is_reported_and_loop_continues(self):
        harness, _, _ = self.make_harness(
            [tool_call_message("missing", "{}"), final_message("done")]
        )
        events = []
        harness.run("q", emit=lambda t, d: events.append((t, d)))
        result_event = next(data for event_type, data in events if event_type == "tool.result")
        self.assertFalse(result_event["ok"])
        self.assertIn("未注册的工具", result_event["content"])

    def test_malformed_arguments_are_reported(self):
        harness, _, _ = self.make_harness(
            [tool_call_message("echo", "{bad json"), final_message("recovered")]
        )
        events = []
        answer = harness.run("q", emit=lambda t, d: events.append((t, d)))
        self.assertEqual(answer, "recovered")
        call_event = next(data for event_type, data in events if event_type == "tool.call")
        result_event = next(data for event_type, data in events if event_type == "tool.result")
        self.assertTrue(call_event["parse_error"])
        self.assertFalse(result_event["ok"])
        self.assertIn("工具参数错误", result_event["content"])

    def test_max_rounds_fallback(self):
        harness, llm, _ = self.make_harness(
            [tool_call_message("echo", '{"text": "a"}', "c1"), tool_call_message("echo", '{"text": "b"}', "c2")],
            max_rounds=2,
        )
        events = []
        answer = harness.run("q", emit=lambda t, d: events.append((t, d)))
        self.assertIn("最大工具调用轮次", answer)
        final_event = events[-1][1]
        self.assertEqual(final_event["rounds"], 2)
        self.assertTrue(final_event["stopped"])
        self.assertEqual(final_event["tool_calls"], 2)
        self.assertEqual(len(llm.calls), 2)

    def test_multi_turn_history_is_preserved(self):
        harness, llm, _ = self.make_harness([final_message("a1"), final_message("a2")])
        harness.run("q1")
        harness.run("q2")
        second_messages = llm.calls[1]["messages"]
        self.assertEqual([m["role"] for m in second_messages], ["system", "user", "assistant", "user"])
        self.assertEqual(second_messages[-1]["content"], "q2")

    def test_reset_clears_history_but_keeps_system(self):
        harness, _, _ = self.make_harness([final_message("a1")])
        harness.run("q1")
        harness.reset()
        self.assertEqual(harness.messages, [{"role": "system", "content": "system prompt"}])

    def test_empty_input_is_rejected(self):
        harness, _, _ = self.make_harness([])
        with self.assertRaises(ValueError):
            harness.run("   ")

    def test_tool_context_carries_run_id_and_question(self):
        context_tool = ContextTool()
        harness, _, _ = self.make_harness(
            [tool_call_message("context", "{}"), final_message("ok")],
            tool=context_tool,
        )
        harness.run("original question", run_id="run-42")
        self.assertEqual(context_tool.contexts[0].run_id, "run-42")
        self.assertEqual(context_tool.contexts[0].original_question, "original question")

    def test_demo_components_use_same_harness_loop(self):
        registry = ToolRegistry()
        registry.register(WebSearchTool(DemoSearchProvider()))
        llm = DemoLLM()
        harness = Harness(llm, registry, system_prompt="system", max_rounds=3)
        events = []
        answer = harness.run("搜索 DeepSeek 更新", emit=lambda t, d: events.append((t, d)))
        self.assertIn("演示模式", answer)
        self.assertEqual(
            [event_type for event_type, _ in events].count("llm.request"),
            2,
        )
        self.assertTrue(any(event_type == "tool.result" for event_type, _ in events))
        self.assertEqual(harness.last_tool_calls, 1)

    def test_builtin_web_search_emits_search_event_and_sources(self):
        response = LLMResponse(
            message={
                "role": "assistant",
                "content": "answer",
                "annotations": [
                    {
                        "type": "url_citation",
                        "url_citation": {
                            "title": "Example",
                            "url": "https://example.com/a",
                        },
                    },
                    {
                        "type": "url_citation",
                        "url_citation": {
                            "title": "Example duplicate",
                            "url": "https://example.com/a",
                        },
                    },
                    {
                        "type": "url_citation",
                        "url_citation": {
                            "title": "Second",
                            "url": "https://example.com/b",
                            "publish_time": "2026-12-16",
                        },
                    },
                ],
            },
            finish_reason="stop",
            usage={"tool_usage": {"web_search": 2}},
        )
        llm = ScriptedLLM([response])
        harness = Harness(
            llm,
            ToolRegistry(),
            system_prompt="system",
            enable_web_search=True,
        )
        events = []
        answer = harness.run("q", emit=lambda event_type, data: events.append((event_type, data)))

        self.assertEqual(answer, "answer")
        self.assertEqual(
            [event_type for event_type, _ in events],
            ["llm.request", "web_search.result", "llm.response", "assistant.message"],
        )
        self.assertTrue(events[0][1]["web_search"])
        self.assertEqual(events[0][1]["tools"], [])
        self.assertTrue(llm.calls[0]["kwargs"]["web_search"])
        search = events[1][1]
        self.assertEqual(search["count"], 2)
        self.assertTrue(search["used"])
        self.assertEqual(len(search["sources"]), 2)
        self.assertEqual(search["sources"][0]["url"], "https://example.com/a")
        self.assertEqual(search["sources"][1]["date"], "2026-12-16")

    def test_builtin_web_search_enabled_but_not_triggered(self):
        llm = ScriptedLLM(
            [
                LLMResponse(
                    message={"role": "assistant", "content": "from memory"},
                    finish_reason="stop",
                    usage={},
                )
            ]
        )
        harness = Harness(llm, ToolRegistry(), enable_web_search=True)
        events = []
        harness.run("q", emit=lambda event_type, data: events.append((event_type, data)))
        search = next(data for event_type, data in events if event_type == "web_search.result")
        self.assertFalse(search["used"])
        self.assertEqual(search["count"], 0)
        self.assertEqual(search["sources"], [])

    def test_builtin_web_search_cannot_mix_with_local_tools(self):
        registry = ToolRegistry()
        registry.register(EchoTool())
        with self.assertRaises(ValueError):
            Harness(ScriptedLLM([]), registry, enable_web_search=True)


if __name__ == "__main__":
    unittest.main()
