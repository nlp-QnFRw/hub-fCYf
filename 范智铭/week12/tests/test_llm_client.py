import unittest

import requests

from harness.llm_client import LLMClient, LLMError
from harness.urls import chat_completions_url, search_url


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


class UrlTests(unittest.TestCase):
    def test_chat_url_with_root_and_v1(self):
        self.assertEqual(
            chat_completions_url("https://api.deepseek.com"),
            "https://api.deepseek.com/chat/completions",
        )
        self.assertEqual(
            chat_completions_url("https://api.deepseek.com/v1/"),
            "https://api.deepseek.com/v1/chat/completions",
        )

    def test_search_url_variants(self):
        self.assertEqual(
            search_url("https://api.deepseek.com"),
            "https://api.deepseek.com/v1/tools/search",
        )
        self.assertEqual(
            search_url("https://api.deepseek.com/v1"),
            "https://api.deepseek.com/v1/tools/search",
        )
        self.assertEqual(
            search_url("https://api.deepseek.com/v1/tools"),
            "https://api.deepseek.com/v1/tools/search",
        )


class LLMClientTests(unittest.TestCase):
    def test_chat_returns_message_usage_finish_reason(self):
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query":"x"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }
        fake = FakePost(FakeResponse(200, payload))
        client = LLMClient("sk-test", "https://api.deepseek.com", "deepseek-flash", http_post=fake)
        tools = [{"type": "function", "function": {"name": "web_search"}}]
        result = client.chat([{"role": "user", "content": "hi"}], tools=tools)

        self.assertEqual(result.finish_reason, "tool_calls")
        self.assertEqual(result.usage["total_tokens"], 13)
        self.assertEqual(result.message["tool_calls"][0]["function"]["name"], "web_search")
        call = fake.calls[0]
        self.assertEqual(call["url"], "https://api.deepseek.com/chat/completions")
        self.assertEqual(call["headers"]["Authorization"], "Bearer sk-test")
        self.assertEqual(call["json"]["model"], "deepseek-flash")
        self.assertEqual(call["json"]["tools"], tools)
        self.assertEqual(call["timeout"], 120)

    def test_http_error_becomes_llm_error_with_message(self):
        fake = FakePost(FakeResponse(401, {"error": {"message": "invalid api key"}}))
        client = LLMClient("sk-test", "https://api.deepseek.com", "deepseek-flash", http_post=fake)
        with self.assertRaises(LLMError) as ctx:
            client.chat([{"role": "user", "content": "hi"}])
        self.assertIn("HTTP 401", str(ctx.exception))
        self.assertIn("invalid api key", str(ctx.exception))

    def test_network_error_becomes_llm_error(self):
        fake = FakePost(requests.ConnectionError("connection refused"))
        client = LLMClient("sk-test", "https://api.deepseek.com", "deepseek-flash", http_post=fake)
        with self.assertRaises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_missing_key_is_rejected_before_http(self):
        fake = FakePost(FakeResponse(200, {}))
        client = LLMClient("", "https://api.deepseek.com", "deepseek-flash", http_post=fake)
        with self.assertRaises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(fake.calls, [])

    def test_missing_choices_becomes_llm_error(self):
        fake = FakePost(FakeResponse(200, {"choices": []}))
        client = LLMClient("sk-test", "https://api.deepseek.com", "deepseek-flash", http_post=fake)
        with self.assertRaises(LLMError):
            client.chat([{"role": "user", "content": "hi"}])

    def test_ark_web_search_options_payload(self):
        payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "answer",
                        "annotations": [
                            {
                                "type": "url_citation",
                                "url_citation": {
                                    "title": "Example",
                                    "url": "https://example.com",
                                },
                            }
                        ],
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "tool_usage": {"web_search": 1},
            },
        }
        fake = FakePost(FakeResponse(200, payload))
        client = LLMClient(
            "ark-test",
            "https://ark.cn-beijing.volces.com/api/v3",
            "deepseek-v4-1-flash-1214-261214",
            http_post=fake,
        )
        result = client.chat([{"role": "user", "content": "hi"}], web_search=True)

        call = fake.calls[0]
        self.assertEqual(
            call["url"],
            "https://ark.cn-beijing.volces.com/api/v3/chat/completions",
        )
        self.assertEqual(call["json"]["web_search_options"], {})
        self.assertNotIn("tools", call["json"])
        self.assertEqual(result.usage["tool_usage"]["web_search"], 1)
        self.assertEqual(result.message["annotations"][0]["url_citation"]["title"], "Example")

    def test_web_search_cannot_mix_with_tools(self):
        fake = FakePost(FakeResponse(200, {"choices": []}))
        client = LLMClient("ark-test", "https://ark.cn-beijing.volces.com/api/v3", "m", http_post=fake)
        with self.assertRaises(LLMError):
            client.chat(
                [{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "x"}}],
                web_search=True,
            )
        self.assertEqual(fake.calls, [])

    def test_rate_limit_429_waits_and_retries_same_request(self):
        ok_payload = {
            "choices": [
                {"message": {"role": "assistant", "content": "retried ok"}, "finish_reason": "stop"}
            ],
            "usage": {"total_tokens": 5},
        }

        class SequencePost:
            def __init__(self, responses):
                self.responses = list(responses)
                self.calls = []

            def __call__(self, url, **kwargs):
                self.calls.append({"url": url, **kwargs})
                return self.responses.pop(0)

        fake = SequencePost(
            [
                FakeResponse(429, {"error": {"message": "TPM limit exceeded"}}),
                FakeResponse(200, ok_payload),
            ]
        )
        sleeps = []
        client = LLMClient(
            "sk-test",
            "https://api.deepseek.com",
            "deepseek-flash",
            http_post=fake,
            max_retries_429=1,
            rate_limit_wait_seconds=65.0,
            sleep=sleeps.append,
        )
        result = client.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(result.message["content"], "retried ok")
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(fake.calls[0]["json"], fake.calls[1]["json"])
        self.assertEqual(sleeps, [65.0])
        self.assertEqual(client.last_retry_waits, [65.0])

    def test_rate_limit_exhausted_still_raises_llm_error(self):
        fake = FakePost(FakeResponse(429, {"error": {"message": "TPM limit exceeded"}}))
        client = LLMClient(
            "sk-test",
            "https://api.deepseek.com",
            "deepseek-flash",
            http_post=fake,
            max_retries_429=1,
            rate_limit_wait_seconds=65.0,
            sleep=lambda _: None,
        )
        with self.assertRaises(LLMError) as ctx:
            client.chat([{"role": "user", "content": "hi"}])
        self.assertIn("HTTP 429", str(ctx.exception))
        self.assertEqual(len(fake.calls), 2)


if __name__ == "__main__":
    unittest.main()
