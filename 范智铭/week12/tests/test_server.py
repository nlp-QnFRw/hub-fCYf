"""Web 服务测试：用注入的 ScriptedLLM + 临时技能，不访问网络。"""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from harness.llm_client import LLMResponse
from harness.skill_tools import LoadSkillTool, RunSkillScriptTool
from harness.skills import SkillRegistry
from harness.tool import ToolRegistry
from runtime import RuntimeSpec
from server import create_http_server


SKILL_BODY = "## 步骤\n1. 调用 run_skill_script 运行 echo_skill.py\n2. 输出简报\n"


class DemoLLM:
    """每收到 user 消息就调 run_skill_script；收到 tool 结果就给出最终回答。"""

    model = "scripted/demo"

    def __init__(self):
        self.counter = 0

    def chat(self, messages, tools=None, **kwargs):
        last = messages[-1] if messages else {}
        if last.get("role") == "tool":
            return LLMResponse(
                message={
                    "role": "assistant",
                    "content": "## 每日新闻简报 · 2026-12-24\n\n"
                    + "这是根据技能脚本输出整理出的简报正文。" * 12,
                },
                finish_reason="stop",
                usage={"total_tokens": 30},
            )
        if last.get("role") == "user":
            self.counter += 1
            return LLMResponse(
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"call_{self.counter}",
                            "type": "function",
                            "function": {
                                "name": "run_skill_script",
                                "arguments": json.dumps(
                                    {
                                        "name": "demo_skill",
                                        "script": "echo_skill.py",
                                        "args": ["--date", "2026-12-24"],
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        }
                    ],
                },
                finish_reason="tool_calls",
                usage={"total_tokens": 20},
            )
        return LLMResponse(message={"role": "assistant", "content": "ok"}, finish_reason="stop", usage={})


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="server-test-")
        root = Path(cls.tmp.name)
        skills_dir = root / "skills"
        skill_dir = skills_dir / "demo_skill"
        (skill_dir / "scripts").mkdir(parents=True)
        (skill_dir / "references").mkdir(parents=True)
        (skill_dir / "SKILL.md").write_text(
            "---\n"
            "name: demo_skill\n"
            "description: 演示技能（每日新闻）\n"
            "when_to_use: 用户说每日新闻时\n"
            "triggers: 每日新闻,今天有什么新闻\n"
            "version: 1\n"
            "---\n\n"
            + SKILL_BODY,
            encoding="utf-8",
        )
        (skill_dir / "scripts" / "echo_skill.py").write_text(
            "import json, sys\n"
            "print('ECHO_RESULT ' + json.dumps({'args': sys.argv[1:]}, ensure_ascii=False))\n",
            encoding="utf-8",
        )
        (skill_dir / "references" / "format.md").write_text("# 模板\n", encoding="utf-8")

        cls.skill_registry = SkillRegistry(skills_dir)
        registry = ToolRegistry()
        registry.register(LoadSkillTool(cls.skill_registry))
        registry.register(RunSkillScriptTool(cls.skill_registry, timeout=30, project_root=root))
        spec = RuntimeSpec(
            llm=DemoLLM(),
            registry=registry,
            skill_registry=cls.skill_registry,
            mode="live",
            system_prompt="BASE {today}",
            warnings=[],
        )
        cls.server, cls.app = create_http_server("127.0.0.1", 0, spec=spec)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.tmp.cleanup()

    def request_json(self, method, path, payload=None, expected=200):
        data = None
        headers = {"Content-Type": "application/json"}
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=5) as response:
                status = response.status
                body = response.read()
        except HTTPError as exc:
            status = exc.code
            body = exc.read()
        self.assertEqual(status, expected, body.decode("utf-8", errors="replace"))
        return json.loads(body.decode("utf-8")) if body else None

    def wait_for_run(self, session_id, attempts=120):
        snapshot = None
        for _ in range(attempts):
            snapshot = self.request_json("GET", f"/api/sessions/{session_id}?after=0")
            if not snapshot["running"]:
                break
            time.sleep(0.05)
        self.assertIsNotNone(snapshot)
        self.assertFalse(snapshot["running"], "run 超时未完成")
        return snapshot

    def test_health_reports_skills_and_tools(self):
        data = self.request_json("GET", "/api/health")
        self.assertTrue(data["ok"])
        self.assertEqual(data["mode"], "live")
        self.assertEqual(data["tools"], ["load_skill", "run_skill_script"])
        self.assertEqual([s["name"] for s in data["skills"]], ["demo_skill"])
        self.assertGreater(data["skill_index_chars"], 0)
        self.assertTrue(data["api_key_configured"])
        self.assertTrue(data["ready"])

    def test_index_and_static_files_are_served(self):
        with urlopen(self.base + "/", timeout=5) as response:
            html = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("Mini Harness", html)
            self.assertIn("text/html", response.headers["Content-Type"])
        with urlopen(self.base + "/static/app.js", timeout=5) as response:
            js = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertIn("sendMessage", js)
            self.assertIn("skill.load", js)
            self.assertIn("skill.index", js)
        with urlopen(self.base + "/static/styles.css", timeout=5) as response:
            self.assertEqual(response.status, 200)

    def test_chat_flow_exposes_skill_events_and_tool_steps(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        self.assertEqual([s["name"] for s in session["skills"]], ["demo_skill"])
        session_id = session["session_id"]

        started = self.request_json(
            "POST",
            f"/api/sessions/{session_id}/messages",
            {"message": "今天有什么新闻？"},
            expected=202,
        )
        self.assertTrue(started["running"])

        snapshot = self.wait_for_run(session_id)
        event_types = [event["type"] for event in snapshot["events"]]
        for required in (
            "user.message",
            "run.started",
            "skill.index",
            "skill.match",
            "skill.load",
            "llm.request",
            "llm.response",
            "tool.call",
            "tool.result",
            "assistant.message",
            "run.completed",
        ):
            self.assertIn(required, event_types)
        self.assertEqual(event_types[0], "user.message")
        self.assertEqual(event_types[1], "run.started")
        self.assertEqual(event_types[-1], "run.completed")
        # 渐进式披露顺序：索引 -> 命中 -> 加载正文 -> 才请求模型
        self.assertLess(event_types.index("skill.index"), event_types.index("skill.match"))
        self.assertLess(event_types.index("skill.match"), event_types.index("skill.load"))
        self.assertLess(event_types.index("skill.load"), event_types.index("llm.request"))

        events = snapshot["events"]
        match_event = next(e for e in events if e["type"] == "skill.match")
        self.assertEqual(match_event["data"]["hits"][0]["name"], "demo_skill")
        load_event = next(e for e in events if e["type"] == "skill.load")
        self.assertEqual(load_event["data"]["source"], "rule")
        self.assertEqual(load_event["data"]["name"], "demo_skill")
        self.assertIn("run_skill_script", load_event["data"]["body"])

        request_event = next(e for e in events if e["type"] == "llm.request")
        self.assertEqual(request_event["data"]["skills"], ["demo_skill"])
        self.assertGreater(request_event["data"]["system_chars"], 0)

        tool_result = next(e for e in events if e["type"] == "tool.result")
        self.assertTrue(tool_result["data"]["ok"])
        self.assertEqual(tool_result["data"]["name"], "run_skill_script")
        self.assertIn("ECHO_RESULT", tool_result["data"]["content"])
        self.assertIn("2026-12-24", tool_result["data"]["content"])
        self.assertEqual(tool_result["data"]["metadata"]["exit_code"], 0)

        completed = events[-1]["data"]
        self.assertGreaterEqual(completed["rounds"], 2)
        self.assertEqual(completed["tool_calls"], 1)
        self.assertEqual(completed["skills"], ["demo_skill"])
        self.assertIn("每日新闻简报", completed["answer"])
        self.assertGreater(len(completed["answer"]), 200)

        assistant = next(e for e in events if e["type"] == "assistant.message")
        self.assertEqual(assistant["data"]["skills"], ["demo_skill"])

        # snapshot 带技能元数据（不含正文）
        self.assertEqual([s["name"] for s in snapshot["skills"]], ["demo_skill"])
        self.assertNotIn("body", snapshot["skills"][0])
        self.assertGreater(snapshot["skill_index_chars"], 0)

    def test_events_can_be_fetched_incrementally(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        session_id = session["session_id"]
        self.request_json(
            "POST",
            f"/api/sessions/{session_id}/messages",
            {"message": "今天有什么新闻？"},
            expected=202,
        )
        snapshot = self.wait_for_run(session_id)
        first_half = snapshot["events"][:5]
        last_seq = first_half[-1]["seq"]
        later = self.request_json("GET", f"/api/sessions/{session_id}?after={last_seq}")
        self.assertTrue(later["events"])
        self.assertTrue(all(event["seq"] > last_seq for event in later["events"]))

    def test_empty_message_is_rejected(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        data = self.request_json(
            "POST",
            f"/api/sessions/{session['session_id']}/messages",
            {"message": "   "},
            expected=400,
        )
        self.assertIn("不能为空", data["error"])

    def test_unknown_session_is_404(self):
        self.request_json("GET", "/api/sessions/nope", expected=404)
        self.request_json(
            "POST",
            "/api/sessions/nope/messages",
            {"message": "hi"},
            expected=404,
        )

    def test_bad_json_is_400(self):
        session = self.request_json("POST", "/api/sessions", {}, expected=201)
        request = Request(
            self.base + f"/api/sessions/{session['session_id']}/messages",
            data=b"{bad json",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(request, timeout=5)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
