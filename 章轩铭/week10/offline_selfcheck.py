"""离线自检：仅用标准库，不联网、不需要 Key，也不需要安装 openai/ddgs。"""

import asyncio
import json
import io
import os
import unittest
from urllib.error import HTTPError
from types import SimpleNamespace
from unittest.mock import patch

from common import llm_client
from harness.react import run_agent
from modes.function_call.runner import FunctionCallProvider
from tools import registry, search

ROWS = [{"title": "Python 官方教程", "href": "https://docs.python.org/zh-cn/3/tutorial/",
         "body": "Python 官方入门教程。"}]


def tool_message(*arguments):
    calls = [SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(
        name="search_web", arguments=arg if isinstance(arg, str) else json.dumps(arg)))
        for i, arg in enumerate(arguments)]
    return SimpleNamespace(content="", tool_calls=calls)


def final_message(text="官方教程：[Python](https://docs.python.org/zh-cn/3/tutorial/)"):
    return SimpleNamespace(content=text, tool_calls=None)


class SearchTests(unittest.TestCase):
    def test_tavily_request_and_response(self):
        payload = {"results": [{"title": "Python", "url": ROWS[0]["href"],
                                "content": "教程摘要"}]}
        response = io.BytesIO(json.dumps(payload).encode("utf-8"))
        with patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}), \
                patch("common.config.load_config"), \
                patch.object(search, "urlopen", return_value=response) as request:
            result = search.search_web("Python 教程", 3)
        self.assertTrue(result["ok"])
        req = request.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.tavily.com/search")
        self.assertEqual(req.get_header("Authorization"), "Bearer test-key")
        body = json.loads(req.data)
        self.assertEqual(body["query"], "Python 教程")
        self.assertEqual(body["max_results"], 3)
        self.assertEqual(body["search_depth"], "basic")
        self.assertFalse(body["include_raw_content"])
        self.assertEqual(result["data"]["results"][0]["snippet"], "教程摘要")

    def test_missing_search_key_does_not_request(self):
        with patch.dict(os.environ, {}, clear=True), patch("common.config.load_config"), \
                patch.object(search, "urlopen") as request:
            result = search.search_web("Python")
        request.assert_not_called()
        self.assertEqual(result["error_type"], "config_error")

    def test_tavily_http_errors_hide_response(self):
        for status, text in [(401, "Key"), (429, "频率"), (432, "额度"), (500, "接口")]:
            with self.subTest(status=status), patch.object(search, "_fetch", side_effect=
                    HTTPError("https://api.tavily.com/search", status, "secret", {}, None)):
                result = search.search_web("Python")
            self.assertFalse(result["ok"])
            self.assertIn(text, result["content"])
            self.assertNotIn("secret", result["content"])

    def test_success_metadata_and_limit(self):
        with patch.object(search, "_fetch", return_value=ROWS * 2) as fetch:
            result = registry.dispatch("search_web", {"query": " Python 教程 ", "max_results": 1})
        fetch.assert_called_once_with("Python 教程", 1)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["data"]["results"]), 1)
        self.assertIn(ROWS[0]["href"], result["content"])
        self.assertIn("+08:00", result["data"]["searched_at"])
        self.assertIn("未读取网页全文", result["content"])

    def test_bad_arguments_do_not_access_network(self):
        with patch.object(search, "_fetch") as fetch:
            for args in ({"query": " "}, {"query": None}, {"query": "x" * 501},
                         {"query": "x", "max_results": True},
                         {"query": "x", "max_results": 0},
                         {"query": "x", "max_results": 11},
                         {"query": "x", "max_results": "5"}):
                with self.subTest(args=args):
                    self.assertFalse(registry.dispatch("search_web", args)["ok"])
            fetch.assert_not_called()

    def test_empty(self):
        with patch.object(search, "_fetch", return_value=[]):
            result = search.search_web("找不到的主题")
        self.assertEqual(result["error_type"], "empty")
        self.assertIn("下一步", result["content"])

    def test_filter_links_duplicates_and_truncate(self):
        rows = [{"href": "javascript:alert(1)"}, {"href": ""}] + ROWS * 2 + [
            {"title": "长内容", "href": "https://example.org/", "body": "a" * 900}]
        with patch.object(search, "_fetch", return_value=rows):
            result = search.search_web("Python")
        self.assertEqual(len(result["data"]["results"]), 2)
        self.assertIn("已截断", result["data"]["results"][1]["snippet"])

    def test_error_types_and_no_secret_leak(self):
        rate_error = type("RatelimitException", (Exception,), {})
        for exc, expected in [(TimeoutError("secret"), "timeout"),
                              (rate_error("secret"), "exec_error"),
                              (ConnectionError("secret"), "exec_error"),
                              (ImportError("secret"), "exec_error")]:
            with self.subTest(exc=type(exc).__name__), patch.object(search, "_fetch", side_effect=exc):
                result = search.search_web("Python")
                self.assertFalse(result["ok"])
                self.assertEqual(result["error_type"], expected)
                self.assertNotIn("secret", result["content"])

    def test_registry_only_search(self):
        self.assertEqual(registry.TOOL_NAMES, ["search_web"])
        self.assertEqual(registry.get_specs([]), [])
        for name, args in [("calculate", {}), ("search_web", []), ("search_web", {}),
                           ("search_web", {"query": "x", "unexpected": 1})]:
            self.assertFalse(registry.dispatch(name, args)["ok"])


class LoopTests(unittest.TestCase):
    def run_loop(self, replies, fetch_side_effect=None, max_steps=6):
        usage = {"prompt": 10, "completion": 5}
        with patch.object(llm_client, "chat", side_effect=[(r, usage) for r in replies]) as chat:
            with patch.object(search, "_fetch", side_effect=fetch_side_effect,
                              return_value=ROWS) as fetch:
                trajectory = asyncio.run(run_agent("搜索 Python 官方教程", FunctionCallProvider(),
                                                    max_steps=max_steps))
        return trajectory, chat, fetch

    def test_search_result_returns_to_model(self):
        def verify_observation(messages, tools=None):
            self.assertEqual([t["function"]["name"] for t in tools], ["search_web"])
            self.assertEqual(messages[-1]["role"], "tool")
            self.assertEqual(messages[-1]["tool_call_id"], "call_0")
            self.assertIn(ROWS[0]["href"], messages[-1]["content"])
            return final_message(), {"prompt": 10, "completion": 5}

        with patch.object(search, "_fetch", return_value=ROWS), patch.object(llm_client, "chat") as chat:
            first = True

            def model(messages, tools=None):
                nonlocal first
                if first:
                    first = False
                    return tool_message({"query": "Python 官方教程"}), {}
                return verify_observation(messages, tools)

            chat.side_effect = model
            trajectory = asyncio.run(run_agent("搜索 Python 教程", FunctionCallProvider()))
        self.assertEqual(trajectory.step_count, 1)
        self.assertTrue(trajectory.steps[0].ok)
        self.assertIn(ROWS[0]["href"], trajectory.final_answer)

    def test_failure_then_revised_search(self):
        trajectory, _, fetch = self.run_loop(
            [tool_message({"query": "Python 教程"}), tool_message({"query": "site:docs.python.org 教程"}),
             final_message()], fetch_side_effect=[TimeoutError(), ROWS])
        self.assertEqual([s.ok for s in trajectory.steps], [False, True])
        self.assertEqual(fetch.call_count, 2)

    def test_invalid_json_and_non_object(self):
        for arg in ("{bad", "[]", "null"):
            with self.subTest(arg=arg):
                trajectory, _, fetch = self.run_loop([tool_message(arg), final_message("参数错误")])
                self.assertFalse(trajectory.steps[0].ok)
                fetch.assert_not_called()

    def test_budget_exhaustion_summarizes_with_valid_tool_messages(self):
        trajectory, chat, fetch = self.run_loop([
            tool_message({"query": "Python"}, {"query": "未执行"}), final_message()], max_steps=1)
        self.assertEqual(trajectory.step_count, 1)
        self.assertEqual(fetch.call_count, 1)
        closing = chat.call_args.args[0]
        self.assertEqual(sum(m["role"] == "tool" for m in closing), 2)
        self.assertIsNone(chat.call_args.kwargs["tools"])
        self.assertTrue(trajectory.final_answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
