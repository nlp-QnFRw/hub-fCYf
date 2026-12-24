"""Harness × 技能渐进式披露的集成测试（不联网、不调真实模型）。"""
from __future__ import annotations

from datetime import datetime, timezone
import tempfile
import unittest
from pathlib import Path

from harness.harness import Harness, today_text
from harness.llm_client import LLMResponse
from harness.skill_tools import LoadSkillTool
from harness.skills import SkillRegistry
from harness.tool import Tool, ToolRegistry, ToolResult


NEWS_BODY = "## 步骤\n1. 调用 run_skill_script 运行 fetch_news.py\n2. 按模板写简报\n"
OTHER_BODY = "## 其他技能正文\n这一段不应该被注入到新闻问题里。\n"


def write_skill(root: Path, name: str, *, description: str, triggers: str, body: str) -> None:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(
        "---\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"when_to_use: 用户提到 {triggers} 时\n"
        f"triggers: {triggers}\n"
        "version: 1\n"
        "---\n\n"
        f"{body}",
        encoding="utf-8",
    )


class ScriptedLLM:
    model = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None, **kwargs):
        import json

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


class HarnessSkillTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="harness-skills-")
        self.addCleanup(self.tmp.cleanup)
        self.skills_dir = Path(self.tmp.name) / "skills"
        write_skill(
            self.skills_dir,
            "daily_news",
            description="每日新闻简报",
            triggers="每日新闻,今天有什么新闻,新闻简报",
            body=NEWS_BODY,
        )
        write_skill(
            self.skills_dir,
            "other_skill",
            description="其他演示技能",
            triggers="其他演示",
            body=OTHER_BODY,
        )
        self.skill_registry = SkillRegistry(self.skills_dir)

    def test_rule_hit_injects_index_and_body_into_system(self):
        llm = ScriptedLLM([final_message("简报正文")])
        registry = ToolRegistry()
        registry.register(EchoTool())
        harness = Harness(
            llm,
            registry,
            system_prompt="BASE {today}\n你是助手。",
            skill_registry=self.skill_registry,
            today="2026-12-24（星期四）",
        )
        events = []
        answer = harness.run("今天有什么新闻？", emit=lambda t, d: events.append((t, d)))

        self.assertEqual(answer, "简报正文")
        self.assertEqual(
            [t for t, _ in events],
            ["skill.index", "skill.match", "skill.load", "llm.request", "llm.response", "assistant.message"],
        )
        index_event = events[0][1]
        self.assertEqual(index_event["count"], 2)
        self.assertEqual(index_event["names"], ["daily_news", "other_skill"])
        self.assertIn("daily_news", index_event["index"])
        self.assertNotIn("fetch_news.py", index_event["index"])  # 索引不含正文

        match_event = events[1][1]
        self.assertEqual(match_event["hits"][0]["name"], "daily_news")
        self.assertIn("今天有什么新闻", match_event["hits"][0]["matched"])

        load_event = events[2][1]
        self.assertEqual(load_event["source"], "rule")
        self.assertEqual(load_event["name"], "daily_news")
        self.assertEqual(load_event["body"], NEWS_BODY.strip())
        self.assertEqual(load_event["chars"], len(NEWS_BODY.strip()))

        system = llm.calls[0]["messages"][0]["content"]
        self.assertIn("BASE 2026-12-24（星期四）", system)
        self.assertIn("【可用技能】", system)
        self.assertIn("- daily_news：每日新闻简报", system)
        self.assertIn("【技能正文：daily_news】", system)
        self.assertIn(NEWS_BODY.strip(), system)
        self.assertNotIn(OTHER_BODY.strip(), system)

        request = events[3][1]
        self.assertEqual(request["skills"], ["daily_news"])
        self.assertEqual(request["system_chars"], len(system))
        self.assertEqual(request["skill_index_chars"], len(index_event["index"]))
        self.assertEqual(events[-1][1]["skills"], ["daily_news"])
        self.assertEqual(harness.last_skills_loaded, ["daily_news"])

    def test_no_hit_then_model_calls_load_skill(self):
        llm = ScriptedLLM(
            [
                tool_call_message("load_skill", '{"name": "daily_news"}'),
                final_message("按需加载后的回答"),
            ]
        )
        registry = ToolRegistry()
        registry.register(EchoTool())
        registry.register(LoadSkillTool(self.skill_registry))
        harness = Harness(
            llm,
            registry,
            system_prompt="BASE",
            skill_registry=self.skill_registry,
            today="2026-12-24（星期四）",
        )
        events = []
        answer = harness.run("随便聊聊今天的天气", emit=lambda t, d: events.append((t, d)))

        self.assertEqual(answer, "按需加载后的回答")
        self.assertEqual(
            [t for t, _ in events],
            [
                "skill.index",
                "skill.match",
                "llm.request",
                "llm.response",
                "tool.call",
                "tool.result",
                "skill.load",
                "llm.request",
                "llm.response",
                "assistant.message",
            ],
        )
        # 未命中：首次 system 只有索引，没有正文
        first_system = llm.calls[0]["messages"][0]["content"]
        self.assertIn("【可用技能】", first_system)
        self.assertNotIn("【技能正文：daily_news】", first_system)
        self.assertEqual(events[1][1]["hits"], [])

        tool_result = events[5][1]
        self.assertEqual(tool_result["name"], "load_skill")
        self.assertTrue(tool_result["ok"])
        self.assertEqual(tool_result["metadata"]["skill"], "daily_news")
        self.assertIn(NEWS_BODY.strip(), tool_result["content"])

        load_event = events[6][1]
        self.assertEqual(load_event["source"], "tool")
        self.assertEqual(load_event["name"], "daily_news")
        self.assertEqual(load_event["chars"], len(NEWS_BODY.strip()))

        # 第二次请求：正文在 tool 消息里，system 仍只有索引
        second_request = llm.calls[1]["messages"]
        self.assertNotIn("【技能正文：daily_news】", second_request[0]["content"])
        self.assertIn(NEWS_BODY.strip(), second_request[-1]["content"])
        self.assertEqual(events[7][1]["skills"], ["daily_news"])
        self.assertEqual(events[-1][1]["skills"], ["daily_news"])
        self.assertEqual(harness.last_skills_loaded, ["daily_news"])

    def test_next_turn_drops_auto_loaded_body_but_keeps_index(self):
        llm = ScriptedLLM([final_message("a1"), final_message("a2")])
        harness = Harness(
            llm,
            ToolRegistry(),
            system_prompt="BASE",
            skill_registry=self.skill_registry,
            today="2026-12-24（星期四）",
        )
        harness.run("今天有什么新闻？")
        harness.run("随便聊聊天气")
        self.assertIn("【技能正文：daily_news】", llm.calls[0]["messages"][0]["content"])
        second_system = llm.calls[1]["messages"][0]["content"]
        self.assertIn("【可用技能】", second_system)
        self.assertNotIn("【技能正文：daily_news】", second_system)
        self.assertEqual([m["role"] for m in llm.calls[1]["messages"]], ["system", "user", "assistant", "user"])
        self.assertEqual(harness.last_skills_loaded, [])

    def test_reset_restores_base_and_index_only(self):
        harness = Harness(
            ScriptedLLM([final_message("a1")]),
            ToolRegistry(),
            system_prompt="BASE",
            skill_registry=self.skill_registry,
            today="2026-12-24（星期四）",
        )
        harness.run("今天有什么新闻？")
        self.assertIn("【技能正文：daily_news】", harness.messages[0]["content"])
        harness.reset()
        content = harness.messages[0]["content"]
        self.assertIn("BASE", content)
        self.assertIn("【可用技能】", content)
        self.assertNotIn("【技能正文", content)
        self.assertEqual(harness.last_skills_loaded, [])

    def test_auto_load_disabled_leaves_body_out(self):
        llm = ScriptedLLM([final_message("a1")])
        harness = Harness(
            llm,
            ToolRegistry(),
            system_prompt="BASE {today}",
            skill_registry=self.skill_registry,
            skill_auto_load=False,
            today="2026-12-24（星期四）",
        )
        events = []
        harness.run("今天有什么新闻？", emit=lambda t, d: events.append((t, d)))
        self.assertEqual([t for t, _ in events], ["skill.index", "skill.match", "llm.request", "llm.response", "assistant.message"])
        self.assertEqual([t for t, _ in events].count("skill.load"), 0)
        self.assertNotIn("【技能正文", llm.calls[0]["messages"][0]["content"])

    def test_auto_load_max_caps_number_of_bodies(self):
        # 两个技能都命中「新闻」：max=1 时只注入按命中分排序的第一个。
        write_skill(self.skills_dir, "news_extra", description="额外新闻技能", triggers="新闻", body="额外正文")
        registry = SkillRegistry(self.skills_dir)
        llm = ScriptedLLM([final_message("a1")])
        harness = Harness(
            llm,
            ToolRegistry(),
            system_prompt="BASE",
            skill_registry=registry,
            skill_auto_load_max=1,
            today="2026-12-24（星期四）",
        )
        events = []
        harness.run("今天有什么新闻？", emit=lambda t, d: events.append((t, d)))
        # daily_news 命中 2 个触发词（今天有什么新闻、新闻简报? 实际只命中「今天有什么新闻」），news_extra 命中 1 个
        loaded = [d["name"] for t, d in events if t == "skill.load"]
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0], "daily_news")
        self.assertNotIn("额外正文", llm.calls[0]["messages"][0]["content"])

    def test_today_text_is_shanghai_date(self):
        self.assertEqual(
            today_text(datetime(2026, 12, 24, 3, 0, tzinfo=timezone.utc)),
            "2026-12-24（星期四）",
        )
        self.assertEqual(
            today_text(datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc)),
            "2026-12-25（星期五）",
        )


if __name__ == "__main__":
    unittest.main()
