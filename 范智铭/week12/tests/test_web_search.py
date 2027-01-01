import unittest

import requests

from harness.tool import ToolContext
from harness.web_search import (
    DeepSeekSearchProvider,
    SearchError,
    SearchProvider,
    SearchResponse,
    SearchSource,
    WebSearchTool,
    format_search_results,
)


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakePost:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class FakeProvider(SearchProvider):
    def __init__(self, sources):
        self.sources = sources
        self.calls = []

    def search(self, query, *, count=5, need_content=False, original_question=None):
        self.calls.append(
            {
                "query": query,
                "count": count,
                "need_content": need_content,
                "original_question": original_question,
            }
        )
        return SearchResponse(query=query, sources=self.sources[:count])


class DeepSeekSearchProviderTests(unittest.TestCase):
    def test_search_maps_request_and_response(self):
        payload = {
            "results": [
                {
                    "title": "DeepSeek Docs",
                    "url": "https://example.com/docs",
                    "snippet": "short",
                    "summary": "long summary",
                    "content": "page body",
                    "site_name": "Example",
                    "date": "2026-12-01T00:00:00Z",
                    "authority": 4,
                    "rerank_score": 2.5,
                }
            ]
        }
        fake = FakePost(FakeResponse(200, payload))
        provider = DeepSeekSearchProvider(
            "sk-test",
            "https://api.deepseek.com",
            http_post=fake,
        )
        result = provider.search(
            "  DeepSeek 联网  ",
            count=3,
            need_content=True,
            original_question="  用户   原始问题  ",
        )

        self.assertEqual(result.query, "DeepSeek 联网")
        self.assertEqual(len(result.sources), 1)
        source = result.sources[0]
        self.assertEqual(source.title, "DeepSeek Docs")
        self.assertEqual(source.url, "https://example.com/docs")
        self.assertEqual(source.summary, "long summary")
        self.assertEqual(source.content, "page body")
        self.assertEqual(source.site_name, "Example")
        self.assertEqual(source.date, "2026-12-01T00:00:00Z")
        self.assertEqual(source.authority, 4)
        self.assertEqual(source.rerank_score, 2.5)

        call = fake.calls[0]
        self.assertEqual(call["url"], "https://api.deepseek.com/v1/tools/search")
        self.assertEqual(call["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual(call["json"]["query"], "DeepSeek 联网")
        self.assertEqual(call["json"]["count"], 3)
        self.assertIs(call["json"]["need_content"], True)
        self.assertEqual(call["json"]["ori_question"], "用户 原始问题")
        self.assertEqual(call["timeout"], 30)

    def test_v1_base_url_is_not_doubled(self):
        fake = FakePost(FakeResponse(200, {"results": []}))
        provider = DeepSeekSearchProvider("k", "https://api.deepseek.com/v1", http_post=fake)
        provider.search("q")
        self.assertEqual(fake.calls[0]["url"], "https://api.deepseek.com/v1/tools/search")

    def test_http_error_becomes_search_error(self):
        fake = FakePost(FakeResponse(402, {"error": {"message": "Insufficient Balance"}}))
        provider = DeepSeekSearchProvider("k", "https://api.deepseek.com", http_post=fake)
        with self.assertRaises(SearchError) as ctx:
            provider.search("q")
        self.assertIn("HTTP 402", str(ctx.exception))
        self.assertIn("Insufficient Balance", str(ctx.exception))

    def test_network_error_becomes_search_error(self):
        fake = FakePost(requests.Timeout("timeout"))
        provider = DeepSeekSearchProvider("k", "https://api.deepseek.com", http_post=fake)
        with self.assertRaises(SearchError):
            provider.search("q")

    def test_malformed_response_is_rejected(self):
        fake = FakePost(FakeResponse(200, {"results": "not-a-list"}))
        provider = DeepSeekSearchProvider("k", "https://api.deepseek.com", http_post=fake)
        with self.assertRaises(SearchError):
            provider.search("q")

    def test_invalid_arguments_are_rejected(self):
        provider = DeepSeekSearchProvider("k", "https://api.deepseek.com", http_post=FakePost(FakeResponse(200, {"results": []})))
        with self.assertRaises(SearchError):
            provider.search("")
        with self.assertRaises(SearchError):
            provider.search("x" * 129)
        with self.assertRaises(SearchError):
            provider.search("q", count=0)
        with self.assertRaises(SearchError):
            provider.search("q", count=51)

    def test_empty_results_is_valid(self):
        fake = FakePost(FakeResponse(200, {"results": []}))
        provider = DeepSeekSearchProvider("k", "https://api.deepseek.com", http_post=fake)
        result = provider.search("no result")
        self.assertEqual(result.sources, [])


class WebSearchToolTests(unittest.TestCase):
    def setUp(self):
        self.sources = [
            SearchSource(
                title="Title A",
                url="https://a.example/",
                snippet="snippet A",
                summary="summary A",
                site_name="Site A",
                date="2026-01-01",
            ),
            SearchSource(title="Title B", url="https://b.example/", snippet="snippet B"),
        ]

    def test_execute_returns_formatted_content_and_metadata(self):
        provider = FakeProvider(self.sources)
        tool = WebSearchTool(provider, default_count=2)
        context = ToolContext(run_id="run-1", original_question="original question")
        result = tool.execute({"query": "hello", "count": 2}, context)

        self.assertIn("搜索「hello」返回 2 条结果", result.content)
        self.assertIn("Title A", result.content)
        self.assertIn("https://a.example/", result.content)
        self.assertIn("不可信", result.content)
        self.assertEqual(result.data["query"], "hello")
        self.assertEqual(result.data["count"], 2)
        self.assertEqual(len(result.data["sources"]), 2)
        self.assertEqual(provider.calls[0]["query"], "hello")
        self.assertEqual(provider.calls[0]["count"], 2)
        self.assertEqual(provider.calls[0]["original_question"], "original question")

    def test_defaults_and_validation(self):
        provider = FakeProvider(self.sources)
        tool = WebSearchTool(provider, default_count=2)
        result = tool.run(query="hello")
        self.assertIn("2 条结果", result.content)

        with self.assertRaises(ValueError):
            tool.run(query="")
        with self.assertRaises(ValueError):
            tool.run(query="hello", count=0)
        with self.assertRaises(ValueError):
            tool.run(query="hello", need_content="yes")
        with self.assertRaises(ValueError):
            tool.execute(["not", "a", "dict"], None)

    def test_empty_results_format(self):
        text = format_search_results("nothing", [])
        self.assertIn("没有找到", text)

    def test_output_is_bounded(self):
        provider = FakeProvider(self.sources)
        tool = WebSearchTool(provider, max_output_chars=220)
        result = tool.run(query="hello", count=2)
        self.assertIn("截断", result.content)


if __name__ == "__main__":
    unittest.main()
