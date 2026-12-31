"""harness 的离线测试：不调模型，用 FakeClient 驱动循环与子代理派发。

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
    AgentLoop, AgentRegistry, ContextManager, Reply, SkillRegistry, SubagentDispatcher,
    Tool, ToolRegistry, build_default_tools, build_research_tools, est_tokens,
)
from harness.config import ROOT  # noqa: E402
from harness.research import corpus, rtools  # noqa: E402
from harness.research.team import SAMPLE_QUESTIONS, run_team  # noqa: E402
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


def _tool_names(schemas):
    return [s["function"]["name"] for s in (schemas or [])]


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

    def test_dispatch_tool_registered_only_with_agents(self):
        agents = AgentRegistry()
        with_dispatch = build_default_tools(self.skills, agents=agents)
        self.assertIn("dispatch_subagent", with_dispatch.names())
        self.assertNotIn("dispatch_subagent", self.tools.names())

    def test_research_tools_and_subset(self):
        res = build_research_tools()
        self.assertEqual(sorted(res.names()),
                         ["available_items", "corpus_overview", "lookup_item", "query_graph",
                          "search_report"])
        out, ok = res.call("lookup_item", {"company": "海康威视", "year": "2024", "name": "总资产"})
        self.assertTrue(ok)
        self.assertIn("132,016,200,156.14", out)
        self.assertIn("第 9 页", out)
        out, ok = res.call("lookup_item", {"company": "海康威视", "year": "2024", "name": "市盈率"})
        self.assertIn("菜单里没有", out)
        out, ok = res.call("corpus_overview", {})
        self.assertIn("太极股份", out)
        # 白名单裁剪
        only_graph = res.subset(["query_graph"])
        self.assertEqual(only_graph.names(), ["query_graph"])
        self.assertEqual(res.missing(["query_graph", "nope"]), ["nope"])


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillRegistry()
        self.ctx = ContextManager(self.skills, budget=8192)
        self.ctx.set_tool_tokens(1500)

    def test_fixed_accounting(self):
        msgs, rep = self.ctx.build()
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(rep["total"], rep["system"] + rep["skill_index"] + rep["agent_index"]
                         + rep["tools"] + rep["pinned"] + rep["history"])
        self.assertEqual(rep["tools"], 1500)
        self.assertIn("技能索引", msgs[0]["content"])

    def test_agent_index_block_counted_and_in_system(self):
        self.ctx.set_agent_index("## 可派发的子代理\n- `analyst` — 分析师")
        msgs, rep = self.ctx.build()
        self.assertGreater(rep["agent_index"], 5)
        self.assertIn("可派发的子代理", msgs[0]["content"])
        self.assertEqual(rep["total"], rep["system"] + rep["skill_index"] + rep["agent_index"]
                         + rep["tools"] + rep["pinned"] + rep["history"])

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

    def test_subagent_context_has_no_skill_index(self):
        ctx = ContextManager(None, base_prompt="你是子代理", include_skills=False)
        ctx.add_user("任务")
        msgs, rep = ctx.build()
        self.assertEqual(msgs[0]["content"], "你是子代理")
        self.assertEqual(rep["skill_index"], 0)
        self.assertEqual(rep["agent_index"], 0)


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
            Reply(content="体检完成：23 行 × 8 列。", prompt_tokens=1200, completion_tokens=15),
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


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.agents = AgentRegistry()

    def test_loads_six_team_agents(self):
        self.assertEqual(sorted(self.agents.names()),
                         ["analyst", "planner", "retriever_kg", "retriever_rag", "reviewer", "writer"])

    def test_index_block_and_specs(self):
        block = self.agents.index_block()
        self.assertIn("`analyst`", block)
        self.assertIn("何时派：", block)
        self.assertIn("dispatch_subagent", block)
        spec = self.agents.get("retriever_rag")
        self.assertEqual(spec.tools, ["search_report"])
        self.assertEqual(spec.max_steps, 4)
        self.assertIn("年报检索员", spec.body)

    def test_bad_frontmatter_raises(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "broken.md").write_text("---\nname: broken\ndescription: x\n---\n正文", encoding="utf-8")
            with self.assertRaises(ValueError):
                AgentRegistry(tmp)
            (tmp / "broken.md").write_text(
                "---\nname: other\ndescription: x\nwhen_to_use: y\ntools: []\n---\n正文", encoding="utf-8")
            with self.assertRaises(ValueError):
                AgentRegistry(tmp)   # name 与文件名不一致
        finally:
            shutil.rmtree(tmp)

    def test_agent_tools_exist(self):
        all_tools = build_default_tools(SkillRegistry())
        all_tools.update(build_research_tools())
        for spec in self.agents.agents.values():
            self.assertEqual(all_tools.missing(spec.tools), [], spec.name)


class DispatcherTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillRegistry()
        self.agents = AgentRegistry()
        self.sub_tools = build_default_tools(self.skills)
        self.sub_tools.update(build_research_tools())

    def _dispatcher(self, client, **kw):
        return SubagentDispatcher(client, self.sub_tools, self.agents, skills=self.skills,
                                  echo=lambda *a, **k: None, **kw)

    def test_subagent_runs_isolated_with_filtered_tools(self):
        client = FakeClient([
            Reply(content="", tool_calls=[{"name": "read_file", "arguments": {"path": "data/sales_2026q1.csv"}}]),
            Reply(content="对照年报：查不到研发投入章节。"),
        ])
        rec = self._dispatcher(client).run("retriever_rag", "查海康威视 2024 研发投入片段")
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["name"], "retriever_rag")
        self.assertEqual(rec["steps"], 2)
        self.assertIn("[子代理 retriever_rag 完成：2 步", rec["content"])
        self.assertIn("查不到研发投入章节", rec["answer"])
        # 子代理只拿到自己白名单里的工具
        self.assertEqual(_tool_names(client.calls[0]["tools"]), ["search_report"])
        # 子代理的 system 是角色正文，不带主助理提示、不带技能索引
        system = client.calls[0]["messages"][0]["content"]
        self.assertIn("年报检索员", system)
        self.assertNotIn("个人助理", system)
        self.assertNotIn("技能索引", system)
        # 越权工具被拒，错误回到子代理自己那边
        step0 = rec["trace"]["steps"][0]
        self.assertFalse(step0["tool_calls"][0]["ok"])
        self.assertIn("没有这个工具", step0["tool_calls"][0]["result_preview"])

    def test_unknown_agent_and_bad_task(self):
        d = self._dispatcher(FakeClient([]))
        rec = d.run("nope", "做点事")
        self.assertFalse(rec["ok"])
        self.assertIn("没有子代理", rec["content"])
        rec = d.run("writer", "   ")
        self.assertFalse(rec["ok"])
        self.assertIn("name", rec["content"])

    def test_depth_limit_blocks_nested_dispatch(self):
        d = self._dispatcher(FakeClient([]), depth=1, max_depth=1)
        rec = d.run("analyst", "查个数")
        self.assertFalse(rec["ok"])
        self.assertIn("最大派发深度", rec["content"])

    def test_unknown_tool_in_spec_fails_readably(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "ghost.md").write_text(
                "---\nname: ghost\ndescription: x\nwhen_to_use: y\ntools: [not_a_tool]\n---\n你是幽灵。",
                encoding="utf-8")
            d = SubagentDispatcher(FakeClient([]), self.sub_tools, AgentRegistry(tmp), echo=lambda *a, **k: None)
            rec = d.run("ghost", "任务")
            self.assertFalse(rec["ok"])
            self.assertIn("不存在的工具", rec["content"])
        finally:
            shutil.rmtree(tmp)


class LoopDispatchTests(unittest.TestCase):
    def setUp(self):
        self.skills = SkillRegistry()
        self.agents = AgentRegistry()
        self.sub_tools = build_default_tools(self.skills)
        self.sub_tools.update(build_research_tools())
        self.main_tools = build_default_tools(self.skills, agents=self.agents)
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def _loop(self, client):
        ctx = ContextManager(self.skills, budget=8192)
        ctx.set_agent_index(self.agents.index_block())
        ctx.set_tool_tokens(self.main_tools.schema_tokens(), self.main_tools.names())
        dispatcher = SubagentDispatcher(client, self.sub_tools, self.agents, skills=self.skills,
                                        echo=lambda *a, **k: None)
        return AgentLoop(client, ctx, self.main_tools, self.skills, max_steps=6,
                         trace_dir=self.tmp, echo=lambda *a, **k: None, dispatcher=dispatcher)

    def test_main_dispatches_subagent_and_only_sees_answer(self):
        dispatch = {"name": "dispatch_subagent", "arguments": {
            "name": "analyst", "task": "查海康威视 2024 年总资产并回报数值与页码"}}
        client = FakeClient([
            Reply(content="", tool_calls=[dispatch]),                                   # 主：派发
            Reply(content="", tool_calls=[{"name": "available_items",
                                           "arguments": {"company": "海康威视", "year": "2024"}}]),  # 子：用工具
            Reply(content="海康威视 2024 年总资产见年报第9页。"),                        # 子：交结论
            Reply(content="结论：见子代理回报。"),                                       # 主：最终回答
        ])
        result = self._loop(client).run("海康威视 2024 年总资产是多少？")
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["answer"], "结论：见子代理回报。")
        self.assertEqual(len(client.calls), 4)
        # 主代理 system 里有子代理索引；子代理 system 里没有
        self.assertIn("可派发的子代理", client.calls[0]["messages"][0]["content"])
        self.assertIn("分析师", client.calls[1]["messages"][0]["content"])
        self.assertNotIn("可派发的子代理", client.calls[1]["messages"][0]["content"])
        # 子代理只用白名单工具（analyst: corpus_overview/available_items/lookup_item/calc）
        self.assertEqual(sorted(_tool_names(client.calls[1]["tools"])),
                         ["available_items", "calc", "corpus_overview", "lookup_item"])
        # 主代理上下文里只有「子代理完成 + 结论」，没有子代理的中间工具结果
        final_call_msgs = client.calls[3]["messages"]
        tool_msgs = [m for m in final_call_msgs if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("[子代理 analyst 完成：2 步", tool_msgs[0]["content"])
        self.assertNotIn("取 9/11 项", tool_msgs[0]["content"])  # available_items 的输出没漏进主上下文
        # trace 里子代理步骤挂在父步骤上
        trace = json.loads(next(self.tmp.glob("trace_*.json")).read_text(encoding="utf-8"))
        sub = trace["steps"][0]["tool_calls"][0]["subagent"]
        self.assertEqual(sub["name"], "analyst")
        self.assertEqual(sub["steps"], 2)
        self.assertEqual(sub["trace"]["steps"][0]["tool_calls"][0]["name"], "available_items")

    def test_duplicate_dispatch_is_intercepted(self):
        args = {"name": "analyst", "task": "查海康威视总资产"}
        call = {"name": "dispatch_subagent", "arguments": args}
        client = FakeClient([
            Reply(content="", tool_calls=[call]),
            Reply(content="第一次的子代理结论"),
            Reply(content="", tool_calls=[call]),
            Reply(content="完成。"),
        ])
        result = self._loop(client).run("查总资产")
        self.assertEqual(result["steps"], 3)
        self.assertEqual(len(client.calls), 4)   # 第二次派发没有再起子循环
        tool_msgs = [m for m in client.calls[3]["messages"] if m["role"] == "tool"]
        self.assertIn("重复调用", tool_msgs[-1]["content"])

    def test_loop_without_dispatcher_dispatch_tool_is_plain_error(self):
        client = FakeClient([
            Reply(content="", tool_calls=[{"name": "dispatch_subagent", "arguments": {"name": "analyst", "task": "x"}}]),
            Reply(content="没有派发器。"),
        ])
        ctx = ContextManager(self.skills, budget=8192)
        ctx.set_tool_tokens(self.main_tools.schema_tokens(), self.main_tools.names())
        loop = AgentLoop(client, ctx, self.main_tools, self.skills, max_steps=3, trace_dir=None, echo=lambda *a, **k: None)
        result = loop.run("试试")
        msgs = [m for m in client.calls[1]["messages"] if m["role"] == "tool"]
        self.assertIn("只能由主循环", msgs[0]["content"])


class TeamOfflineTests(unittest.TestCase):
    def _run(self, question):
        return run_team(question, echo=lambda *a, **k: None, write_log=False)

    def test_default_question_matches_code_pipeline(self):
        rec = self._run(SAMPLE_QUESTIONS[0]["question"])
        nodes = [u["node"] for u in rec["updates"]]
        self.assertEqual(nodes, ["planner", "retriever_rag", "retriever_kg", "analyst",
                                 "writer", "reviewer", "writer", "reviewer"])
        final = rec["final"]
        self.assertEqual(final["loop_count"], 1)
        self.assertTrue(final["review"]["passed"])
        self.assertEqual(len(final["numbers"]["items"]), 6)
        self.assertEqual(len(final["numbers"]["calcs"]), 5)
        self.assertEqual(len(final["evidence"]), 20)          # 5 rag + 9 graph + 6 lookup
        # 第 1 稿被规则退回 4 条
        first_review = rec["updates"][5]["delta"]["review"]
        self.assertFalse(first_review["passed"])
        self.assertEqual(len(first_review["issues"]), 4)
        # 主流派生值与周 12 代码一致
        values = {c["desc"]: c["value"] for c in final["numbers"]["calcs"]}
        self.assertEqual(values["2024 年研发投入占营业收入比例：海康威视 比 太极股份 高"], "5.30")
        self.assertIn("7.53", final["draft"])
        self.assertIn("12.83", final["draft"])
        self.assertIn("来源", final["draft"])
        # 离线模式全是确定性代码角色
        self.assertTrue(all(u["mode"] == "code" for u in rec["updates"]))

    def test_single_company_question_loops_once_then_passes(self):
        rec = self._run("海康威视 2024 年的总资产、归母净资产和基本每股收益是多少？")
        final = rec["final"]
        self.assertEqual(len(rec["updates"]), 8)
        self.assertEqual(final["loop_count"], 1)
        self.assertTrue(final["review"]["passed"])
        self.assertEqual(final["scope"]["companies"], ["海康威视"])

    def test_all_samples_expectations(self):
        for s in SAMPLE_QUESTIONS:
            with self.subTest(sample=s["label"]):
                rec = self._run(s["question"])
                final = rec["final"]
                self.assertTrue(final["review"]["passed"], final["review"])
                if s["expect"] == "refuse":
                    self.assertTrue(final["draft"].startswith("无法回答："), final["draft"][:40])
                    self.assertEqual(len(rec["updates"]), 6)
                    self.assertEqual(final["loop_count"], 0)
                else:
                    self.assertFalse(final["draft"].startswith("无法回答"))
                    self.assertEqual(final["loop_count"], 1)

    def test_refusal_reasons_are_specific(self):
        r1 = self._run("太极股份 2025 年的营业收入是多少？")["final"]["draft"]
        self.assertIn("2025 年", r1)
        r2 = self._run("哪家公司明年的营收增长更快？")["final"]["draft"]
        self.assertIn("前瞻性判断", r2)
        r3 = self._run("海康威视 2024 年的市盈率是多少？")["final"]["draft"]
        self.assertIn("没有能回答这个问题的行项目", r3)

    def test_missing_items_reported_as_gap_not_faked(self):
        # 归母净利润在海康 2023 能取到（进菜单），在太极 2023 取不到 → 记为缺口
        rec = self._run("两家公司 2023 年的归母净利润是多少？")
        final = rec["final"]
        missing = final["analysis"].get("missing") or []
        self.assertEqual(missing, ["太极股份 2023 年的归母净利润"])
        self.assertTrue(all(i["company"] != "太极股份" for i in final["numbers"]["items"]))
        self.assertIn("缺口", final["draft"])
        self.assertIn("海康威视 2023 年", final["draft"])


class TeamLiveTests(unittest.TestCase):
    """真模型模式用 FakeClient 走一遍：三个 LLM 角色经 dispatch 子代理完成。"""

    def test_live_dispatches_planner_analyst_writer(self):
        planner = json.dumps({"companies": ["太极股份", "海康威视"], "years": ["2024"],
                              "subquestions": ["两家公司 2024 年营业收入分别是多少？"], "note": ""},
                             ensure_ascii=False)
        analyst = json.dumps({"items": ["营业收入"]}, ensure_ascii=False)
        writer = ("# 2024 年营业收入\n\n"
                  "- 营业收入：太极股份 7,836,223,365.82 元；海康威视 92,495,525,118.30 元。"
                  "（来源：太极股份 2024 年报第7页；海康威视 2024 年报第9页）")
        client = FakeClient([Reply(content=planner), Reply(content=analyst), Reply(content=writer)])
        rec = run_team("两家公司 2024 年的营业收入分别是多少？", live=True, client=client,
                       echo=lambda *a, **k: None, write_log=False)
        final = rec["final"]
        self.assertEqual([u["node"] for u in rec["updates"]],
                         ["planner", "retriever_rag", "retriever_kg", "analyst", "writer", "reviewer"])
        self.assertEqual([u["node"] for u in rec["updates"] if u["mode"] == "llm"],
                         ["planner", "analyst", "writer"])
        self.assertEqual(len(client.calls), 3)          # 三个 LLM 角色各一次调用
        self.assertEqual(final["draft"], writer)
        self.assertTrue(final["review"]["passed"])
        self.assertEqual(final["loop_count"], 0)
        self.assertEqual([i["name"] for i in final["numbers"]["items"]], ["营业收入", "营业收入"])
        # 没调用模型的两个角色是确定性代码
        self.assertEqual(rec["updates"][0]["dispatch"]["steps"], 1)
        # 撰稿任务里带上了证据、数字、派生值
        writer_msg = client.calls[2]["messages"][1]["content"]
        self.assertIn("7,836,223,365.82", writer_msg)
        self.assertIn("派生值", writer_msg)

    def test_live_planner_unsupported_company_refuses_without_writer_call(self):
        planner = json.dumps({"companies": ["贵州茅台"], "years": ["2024"],
                              "subquestions": ["贵州茅台 2024 年营业收入是多少？"], "note": "语料里没有"}, ensure_ascii=False)
        client = FakeClient([Reply(content=planner)])
        rec = run_team("贵州茅台 2024 年营业收入是多少？", live=True, client=client,
                       echo=lambda *a, **k: None, write_log=False)
        final = rec["final"]
        self.assertEqual(len(client.calls), 1)          # 只有 planner 一次；analyst/writer 不调模型
        self.assertIn("贵州茅台（材料里没有）", final["scope"]["unsupported"])
        self.assertTrue(final["draft"].startswith("无法回答："))
        self.assertEqual(len(rec["updates"]), 6)

    def test_live_analyst_empty_items_refuses(self):
        planner = json.dumps({"companies": ["海康威视"], "years": ["2024"],
                              "subquestions": ["市盈率是多少？"]}, ensure_ascii=False)
        client = FakeClient([Reply(content=planner), Reply(content='{"items": []}')])
        rec = run_team("海康威视 2024 年的市盈率是多少？", live=True, client=client,
                       echo=lambda *a, **k: None, write_log=False)
        final = rec["final"]
        self.assertEqual(len(client.calls), 2)          # planner + analyst 各一次，writer 不调
        self.assertTrue(final["draft"].startswith("无法回答："))
        self.assertIn("没有能回答这个问题的行项目", final["draft"])


class RuleTests(unittest.TestCase):
    def test_reviewer_rules(self):
        scope = {"companies": ["海康威视"], "years": ["2024"]}
        evidence = [{"source": "lookup", "text": "总资产（元）：56,500.00"}]
        numbers = {"items": [{"company": "海康威视", "value": "56,500.00"}], "calcs": []}
        good = "- 海康威视总资产 56,500.00 元。（来源：海康威视 2024 年报第9页）"
        self.assertTrue(self._review(good, scope, evidence, numbers)["passed"])
        bad_num = "- 海康威视总资产 99,999.00 元。（来源：第9页）"
        issues = self._review(bad_num, scope, evidence, numbers)["issues"]
        self.assertTrue(any("99,999.00" in i for i in issues))
        no_src = "- 海康威视总资产 56,500.00 元。"
        self.assertTrue(any("没有出处" in i for i in self._review(no_src, scope, evidence, numbers)["issues"]))
        forward = "- 海康威视总资产 56,500.00 元，预计明年更高。（来源：第9页）"
        self.assertTrue(any("前瞻性" in i for i in self._review(forward, scope, evidence, numbers)["issues"]))
        # 拒答稿豁免公司覆盖，且能通过
        refusal = "无法回答：材料里没有 2025 年的数据。"
        self.assertTrue(self._review(refusal, scope, evidence, numbers)["passed"])

    @staticmethod
    def _review(draft, scope, evidence, numbers):
        from harness.research import rules
        return rules.reviewer_rules(draft, scope, evidence, numbers)

    def test_scope_and_refusal_rules(self):
        from harness.research import rules
        s = rules.detect_scope("太极股份 2025 年的营业收入是多少？")
        self.assertIn("2025 年", s["unsupported"])
        s2 = rules.detect_scope("海康威视 2024 年的总资产是多少？")
        self.assertEqual(s2["companies"], ["海康威视"])
        self.assertEqual(s2["years"], ["2024"])
        self.assertEqual(s2["unsupported"], [])

    def test_corpus_lookup_known_values(self):
        self.assertEqual(corpus.companies(), ["太极股份", "海康威视"])
        self.assertEqual(corpus.years(), ["2023", "2024"])
        hit = corpus.lookup_item("太极股份", "2024", "营业收入")
        self.assertEqual(hit["value"], "7,836,223,365.82")
        self.assertEqual(hit["page"], 7)
        self.assertEqual(len(corpus.available_items("太极股份", "2023")), 7)
        self.assertEqual(len(corpus.available_items("海康威视", "2024")), 11)


if __name__ == "__main__":
    unittest.main()
