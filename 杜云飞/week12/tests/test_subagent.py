import json
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from workbench import agent, app, subagent


def call(call_id, name, arguments="{}"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


class SubagentTest(unittest.TestCase):
    def test_parent_delegates_and_receives_child_result(self):
        requests = []
        replies = iter([
            {"tool_calls": [call("delegate", agent.DELEGATE_NAME, '{"task":"核验 V90 电压"}')]},
            {"tool_calls": [call("bad", "competitor_query", "[]"),
                            call("nested", agent.DELEGATE_NAME),
                            call("query", "competitor_query", '{"keyword":"V90"}')]},
            {"content": "V90 主回路有 200V 级与 400V 级。"},
            {"content": "核验完成。"},
        ])

        async def complete(client, messages, **options):
            requests.append((deepcopy(messages), options))
            return next(replies)

        with (
            TestClient(app.app, base_url="http://localhost") as client,
            patch.object(app.providers, "deepseek_key", return_value="test-key"),
            patch.object(app.providers, "completion", side_effect=complete),
        ):
            response = client.post("/api/ask", json={"role": "engineer", "question": "派子代理核验 V90 电压"})
        response.raise_for_status()

        parent_messages, parent_options = requests[0]
        child_messages, child_options = requests[1]
        self.assertEqual(len(child_messages), 2)
        self.assertIn("核验 V90 电压", child_messages[1]["content"])
        self.assertNotEqual(child_messages[0]["content"], parent_messages[0]["content"])
        self.assertEqual(child_options["tools"], [spec for spec in parent_options["tools"]
                         if spec["function"]["name"] != agent.DELEGATE_NAME])
        child_results = requests[2][0][-3:]
        self.assertEqual([message["tool_call_id"] for message in child_results], ["bad", "nested", "query"])
        self.assertFalse(json.loads(child_results[0]["content"])["ok"])
        self.assertFalse(json.loads(child_results[1]["content"])["ok"])
        self.assertEqual(json.loads(child_results[2]["content"])["items"][0]["series"], "SINAMICS V90")

        parent_result = requests[3][0][-1]
        self.assertEqual(parent_result["tool_call_id"], "delegate")
        returned = json.loads(parent_result["content"])
        self.assertEqual(returned["content"], "V90 主回路有 200V 级与 400V 级。")
        events = [json.loads(line) for line in response.text.splitlines()]
        trace = next(event["subagent"] for event in events if "subagent" in event)
        self.assertEqual(trace["tool_calls"], returned["tool_calls"])
        self.assertIn({"kind": "answer", "text": "核验完成。"}, events)
        self.assertEqual(events[-1]["status"], "已完成")


class SubagentBudgetTest(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_task_skips_model_and_tools(self):
        with patch.object(subagent.providers, "completion", new_callable=AsyncMock) as complete:
            result = await subagent.run(None, {"task": "  "}, [], "", "")
        complete.assert_not_awaited()
        self.assertFalse(result["ok"])
        self.assertEqual(result["rounds"], 0)

    async def test_budget_replies_to_each_call_and_summarizes_without_tools(self):
        tools = agent.specs_for(["competitor_product_watch"])
        calls = [call(str(i), "competitor_status") for i in range(3)]
        messages_at_summary = []

        async def complete(client, messages, **options):
            if "tools" in options:
                return {"tool_calls": calls}
            messages_at_summary.extend(messages)
            return {"content": "基于已有证据汇总"}

        with (
            patch.object(subagent, "MAX_CALLS", 2),
            patch.object(subagent.providers, "completion", side_effect=complete),
            patch.object(agent, "dispatch", new_callable=AsyncMock, return_value={"ok": True}) as dispatch,
        ):
            result = await subagent.run(None, {"task": "核验 V90"}, tools, "", "核验 V90")
        self.assertEqual(dispatch.await_count, 2)
        self.assertEqual(len(result["tool_calls"]), 2)
        tool_messages = [m for m in messages_at_summary if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_messages], ["0", "1", "2"])
        self.assertFalse(json.loads(tool_messages[-1]["content"])["ok"])
        self.assertEqual(result["content"], "基于已有证据汇总")
