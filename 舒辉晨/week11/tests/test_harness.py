"""harness 的离线测试：不调模型，用 FakeClient 驱动循环。

运行：python -m unittest discover -s tests -v   （在 work/ 目录下）
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))

from harness import (  # noqa: E402
    AgentLoop, ContextManager, Reply, SkillRegistry, Tool, ToolRegistry,
    build_default_tools, est_tokens,
)
from harness.config import OUTPUTS_DIR, ROOT  # noqa: E402
from harness.tools import _resolve  # noqa: E402


class FakeClient:
    model = "fake"
    think = False

    def __init__(self, replies: list[Reply]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def chat(self, messages, tools=None):
        self.calls.append({"messages": messages, "tools": tools})
        return self.replies.pop(0)


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillRegistry()

    def test_loads_three_skills(self):
        self.assertEqual(sorted(self.skills.names()), ["csv_profile", "meeting_minutes", "weekly_report"])

    def test_index_block_has_name_and_when_to_use(self):
        block = self.skills.index_block()
        self.assertIn("`csv_profile`", block)
        self.assertIn("何时用：", block)
        self.assertNotIn("## 红线", block)  # 正文不进索引

    def test_body_loaded_on_demand(self):
        body = self.skills.body("csv_profile")
        self.assertIn("## 红线", body)
        self.assertIn("## 验收", body)

    def test_match_by_trigger(self):
        names = [s.name for s in self.skills.match("帮我看看这份CSV的数据质量")]
        self.assertEqual(names, ["csv_profile"])
        self.assertEqual([s.name for s in self.skills.match("把这几件事整理成周报")], ["weekly_report"])
        self.assertEqual(self.skills.match("今天天气怎么样"), [])

    def test_bad_frontmatter_raises(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "broken").mkdir()
            (tmp / "broken" / "SKILL.md").write_text("# 没有 frontmatter", encoding="utf-8")
            with self.assertRaises(ValueError):
                SkillRegistry(tmp)
        finally:
            shutil.rmtree(tmp)


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillRegistry()
        self.tools = build_default_tools(self.skills)

    def test_six_tools_with_schemas(self):
        self.assertEqual(
            sorted(self.tools.names()),
            ["calc", "list_dir", "read_file", "read_skill", "run_python", "write_file"],
        )
        schemas = self.tools.schemas()
        self.assertTrue(all(s["type"] == "function" and s["function"]["parameters"] for s in schemas))
        self.assertGreater(self.tools.schema_tokens(), 100)

    def test_calc(self):
        out, ok = self.tools.call("calc", {"expr": "(1234.5-980)*12"})
        self.assertTrue(ok)
        self.assertEqual(out, "(1234.5-980)*12 = 3054.0")
        out, ok = self.tools.call("calc", {"expr": "__import__('os')"})
        self.assertFalse(ok)

    def test_read_skill_unknown(self):
        out, ok = self.tools.call("read_skill", {"name": "nope"})
        self.assertTrue(ok)  # 是正常返回的提示文本，不是崩溃
        self.assertIn("没有技能", out)

    def test_sandbox_blocks_escape(self):
        with self.assertRaises(PermissionError):
            _resolve("../week11_记忆与技能.pptx")
        with self.assertRaises(PermissionError):
            _resolve("C:/Windows/win.ini")
        with self.assertRaises(PermissionError):
            _resolve("skills/csv_profile/SKILL.md", write=True)

    def test_read_file_and_list_dir(self):
        out, ok = self.tools.call("read_file", {"path": "data/sales_2026q1.csv", "max_chars": 200})
        self.assertTrue(ok)
        self.assertIn("SO-1001", out)
        out, ok = self.tools.call("list_dir", {"path": "data"})
        self.assertTrue(ok)
        self.assertIn("sales_2026q1.csv", out)

    def test_write_only_in_outputs(self):
        tmp_name = "outputs/_unittest_tmp.txt"
        out, ok = self.tools.call("write_file", {"path": tmp_name, "content": "hello"})
        self.assertTrue(ok, out)
        self.addCleanup(lambda: (ROOT / tmp_name).unlink(missing_ok=True))
        self.assertEqual((ROOT / tmp_name).read_text(encoding="utf-8"), "hello")
        out, ok = self.tools.call("write_file", {"path": "skills/x.txt", "content": "no"})
        self.assertFalse(ok)

    def test_run_python(self):
        out, ok = self.tools.call("run_python", {"code": "print(6*7)"})
        self.assertTrue(ok)
        self.assertEqual(out, "42")
        out, ok = self.tools.call("run_python", {"code": "raise ValueError('boom')"})
        self.assertTrue(ok)  # 子进程非零退出也算「正常拿到输出」
        self.assertIn("boom", out)

    def test_unknown_tool_and_bad_args(self):
        out, ok = self.tools.call("nope", {})
        self.assertFalse(ok)
        self.assertIn("没有这个工具", out)
        out, ok = self.tools.call("calc", {})
        self.assertFalse(ok)


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillRegistry()
        self.ctx = ContextManager(self.skills, budget=8192)
        self.ctx.set_tool_tokens(1500)

    def test_fixed_accounting(self):
        msgs, rep = self.ctx.build()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(rep["total"], rep["system"] + rep["skill_index"] + rep["tools"] + rep["pinned"] + rep["history"])
        self.assertEqual(rep["tools"], 1500)
        self.assertIn("技能索引", msgs[0]["content"])

    def test_pinned_skill_body_injected(self):
        sk = self.skills.get("csv_profile")
        self.ctx.set_pinned([f"## 已命中技能：{sk.name}\n{sk.body}"])
        msgs, rep = self.ctx.build()
        self.assertGreater(rep["pinned"], 50)
        self.assertIn("## 红线", msgs[0]["content"])

    def test_trim_drops_oldest_round_and_keeps_tool_pairs(self):
        ctx = ContextManager(self.skills, budget=2000, reserve=200)  # 阈值 (2000-200)*0.8 = 1440
        for i in range(6):
            ctx.add_user(f"第 {i} 轮问题 " + "内容" * 60)
            ctx.add_assistant("", [{"name": "calc", "arguments": {"expr": "1+1"}}])
            ctx.add_tool("calc", "1+1 = 2")
            ctx.add_assistant("答案 " + "依据" * 60)
        msgs, rep = ctx.build()
        self.assertGreater(rep["dropped_rounds"], 0)
        self.assertLessEqual(rep["total"], rep["threshold"])
        # 最后一轮完整保留：user → assistant(tool_calls) → tool → assistant
        self.assertEqual(msgs[-4]["role"], "user")
        self.assertIn("tool_calls", msgs[-3])
        self.assertEqual(msgs[-2]["role"], "tool")
        self.assertEqual(msgs[-1]["role"], "assistant")
        # 没有孤立的 tool 消息
        for i, m in enumerate(msgs):
            if m["role"] == "tool":
                self.assertIn("tool_calls", msgs[i - 1])


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillRegistry()
        self.tools = build_default_tools(self.skills)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def _loop(self, client, auto_skill=False):
        ctx = ContextManager(self.skills, budget=8192)
        ctx.set_tool_tokens(self.tools.schema_tokens(), self.tools.names())
        loop = AgentLoop(client, ctx, self.tools, self.skills, max_steps=5, trace_dir=self.tmp, echo=lambda *a: None)
        return loop, loop.run("看看这份CSV的数据质量", auto_skill=auto_skill)

    def test_tool_round_then_answer(self):
        client = FakeClient([
            Reply(content="", tool_calls=[{"name": "read_skill", "arguments": {"name": "csv_profile"}}], prompt_tokens=900, completion_tokens=20),
            Reply(content="体检完成：20 行 × 8 列。", prompt_tokens=1200, completion_tokens=15),
        ])
        _, result = self._loop(client)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["tool_calls"], 1)
        self.assertIn("体检完成", result["answer"])
        # 第二次请求里带着 assistant(tool_calls) + tool 消息，且 system 里是技能正文
        second = client.calls[1]["messages"]
        self.assertEqual([m["role"] for m in second], ["system", "user", "assistant", "tool"])
        self.assertIn("## 红线", second[3]["content"])
        self.assertEqual(second[1]["content"], "看看这份CSV的数据质量")
        # 轨迹落盘
        traces = list(self.tmp.glob("trace_*.json"))
        self.assertEqual(len(traces), 1)
        trace = json.loads(traces[0].read_text(encoding="utf-8"))
        self.assertEqual(len(trace["steps"]), 2)
        self.assertEqual(trace["steps"][0]["prompt_tokens"], 900)

    def test_auto_skill_injects_body_without_tool(self):
        client = FakeClient([Reply(content="好的", prompt_tokens=800, completion_tokens=5)])
        loop, result = self._loop(client, auto_skill=True)
        system = client.calls[0]["messages"][0]["content"]
        self.assertIn("规则注入", system)
        self.assertIn("## 红线", system)
        self.assertEqual(result["tool_calls"], 0)

    def test_duplicate_call_is_blocked(self):
        call = {"name": "calc", "arguments": {"expr": "1+1"}}
        client = FakeClient([
            Reply(content="", tool_calls=[call]),
            Reply(content="", tool_calls=[call]),          # 原地打转：同样的调用再来一次
            Reply(content="结果是 2。"),
        ])
        _, result = self._loop(client)
        self.assertEqual(result["steps"], 3)
        tool_msgs = [m for m in client.calls[2]["messages"] if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 2)
        self.assertIn("重复调用", tool_msgs[1]["content"])
        trace = json.loads(next(self.tmp.glob("trace_*.json")).read_text(encoding="utf-8"))
        self.assertTrue(trace["steps"][1]["tool_calls"][0]["repeated"])

    def test_max_steps_guard(self):
        client = FakeClient([
            Reply(content="", tool_calls=[{"name": "calc", "arguments": {"expr": "1+1"}}]) for _ in range(5)
        ])
        _, result = self._loop(client)
        self.assertEqual(result["steps"], 5)
        self.assertIn("最大步数", result["answer"])

    def test_est_tokens_is_positive(self):
        self.assertGreater(est_tokens("你好 world"), 2)
        self.assertEqual(est_tokens(""), 0)


if __name__ == "__main__":
    unittest.main()
