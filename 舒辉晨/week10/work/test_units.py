"""离线单元测试：不联网、不调用大模型。

运行：
    python -m unittest test_units -v
"""
from __future__ import annotations

import copy
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import agent
import config
import offline
import prompts
import triage
import web_search
import webpage


# ---------------------------------------------------------------------------
# 1. 危险信号分级
# ---------------------------------------------------------------------------
class TriageTests(unittest.TestCase):
    def test_emergency_cases(self):
        cases = [
            "我突然胸痛，出冷汗，喘不上气",
            "说话不清，一侧肢体无力半小时了",
            "孩子误服了奶奶的降压药",
            "最近想死，觉得活着没意思",
            "孕妇怀孕32周，阴道出血伴剧烈腹痛",
            "我爸血压180/110，还剧烈头痛、视物模糊",
            "宝宝三个月大，发烧38度",
            "呕血两次，大便发黑",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(triage.triage_symptoms(text).level, "emergency")

    def test_urgent_cases(self):
        cases = [
            "发烧39.2度，吃了退烧药不退",
            "咳嗽两周了还没好",
            "宝宝发烧38度，精神差",
            "有糖尿病，最近发烧咳嗽",
            "肚子痛得厉害，越来越痛",
            "头晕，站不稳，还想吐",
            "尿频尿痛还发烧",
            "痰中带血",
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(triage.triage_symptoms(text).level, "urgent")

    def test_routine_cases(self):
        for text in ["最近两天有点流鼻涕，打喷嚏，没有发烧", "嗓子有点干痒"]:
            with self.subTest(text=text):
                self.assertEqual(triage.triage_symptoms(text).level, "routine")

    def test_banner_content(self):
        result = triage.triage_symptoms("胸痛伴大汗，呼吸困难")
        banner = triage.banner_markdown(result)
        self.assertIn("立即拨打 120", banner)
        self.assertIn("胸痛", banner)
        self.assertIn("规则预检", triage.banner_markdown(triage.triage_symptoms("流鼻涕")))


# ---------------------------------------------------------------------------
# 2. 搜索结果解析与权威加权
# ---------------------------------------------------------------------------
SO_HTML = """
<html><body>
<h3 class="res-title"><a href="https://www.so.com/link?m=abc" data-mdurl="https://www.msdmanuals.cn/home/a.html">急性咽炎 - 默沙东诊疗手册</a></h3>
<p class="res-desc">急性咽炎是咽部的急性炎症，多由病毒感染引起。</p>
<h3 class="res-title"><a href="https://www.so.com/link?m=def" data-mdurl="https://zhuanlan.zhihu.com/p/123">喉咙痛怎么办 - 知乎</a></h3>
<p class="res-desc">多喝热水，注意休息。</p>
<h3><a href="javascript:;">反馈</a></h3>
<h3><a href="https://www.so.com/link?m=xyz" data-mdurl="https://image.so.com/i?q=x">某图片</a></h3>
<h3 class="res-title"><a href="https://www.so.com/link?m=ghi" data-mdurl="https://www.msdmanuals.cn/home/b.html">咽痛鉴别 - 默沙东</a></h3>
</body></html>
"""


class SearchTests(unittest.TestCase):
    def test_parse_so_results(self):
        results = web_search.parse_so_results(SO_HTML, limit=10)
        self.assertEqual(
            [r["domain"] for r in results], ["msdmanuals.cn", "zhuanlan.zhihu.com", "msdmanuals.cn"]
        )
        self.assertEqual(results[0]["url"], "https://www.msdmanuals.cn/home/a.html")
        self.assertIn("急性炎症", results[0]["snippet"])
        self.assertTrue(all("反馈" not in r["title"] for r in results))

    def test_authority_rank_boost_and_diversity(self):
        raw = [
            {"title": "z1", "url": "https://zhuanlan.zhihu.com/1", "snippet": "", "domain": "zhuanlan.zhihu.com"},
            {"title": "z2", "url": "https://zhuanlan.zhihu.com/2", "snippet": "", "domain": "zhuanlan.zhihu.com"},
            {"title": "z3", "url": "https://zhuanlan.zhihu.com/3", "snippet": "", "domain": "zhuanlan.zhihu.com"},
            {"title": "m", "url": "https://www.msdmanuals.cn/home/a.html", "snippet": "", "domain": "msdmanuals.cn"},
        ]
        ranked = web_search.authority_rank(raw, max_results=5)
        self.assertEqual(ranked[0]["title"], "m")  # 权威站点被提升到第一
        zhihu = [r for r in ranked if "zhihu" in r["domain"]]
        self.assertEqual(len(zhihu), 2)  # 同域名最多两条

    def test_parse_bing_results(self):
        html = (
            '<li class="b_algo" data-id="1"><h2><a href="https://www.nhs.uk/conditions/sore-throat/">'
            "Sore throat - NHS</a></h2><p>Most sore throats get better on their own.</p></li>"
            '<li class="b_algo" data-id="2"><h2><a href="https://global.bing.com/dict/search?q=x">dict</a></h2></li>'
        )
        results = web_search.parse_bing_results(html)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["domain"], "nhs.uk")

    def test_search_rejects_empty_query(self):
        result = web_search.search("   ")
        self.assertFalse(result["ok"])


# ---------------------------------------------------------------------------
# 3. 网页正文抽取
# ---------------------------------------------------------------------------
PAGE_HTML = """<html><head><title>测试页</title><style>.x{color:red}</style>
<script>var secret = 1;</script></head>
<body><nav>首页 健康 登录 注册 关于我们</nav>
<h1>急性咽炎</h1>
<p>急性咽炎是咽部黏膜的急性炎症，常见症状包括咽痛、发热\x00和咽部异物感。</p>
<div>治疗以对症为主，<b>细菌感染</b>时才需要在医生指导下使用抗生素。</div>
<footer>版权所有 联系我们</footer></body></html>"""


class WebpageTests(unittest.TestCase):
    def test_extract_text(self):
        title, text = webpage.extract_text(PAGE_HTML)
        self.assertEqual(title, "测试页")
        self.assertIn("急性咽炎是咽部黏膜的急性炎症", text)
        self.assertIn("细菌感染时才需要在医生指导下使用抗生素", text)
        self.assertNotIn("\x00", text)
        self.assertNotIn("secret", text)
        self.assertNotIn("首页", text)
        self.assertNotIn("版权所有", text)

    def test_is_safe_url(self):
        self.assertTrue(webpage.is_safe_url("https://www.msdmanuals.cn/home/a.html"))
        for bad in [
            "file:///etc/passwd",
            "http://127.0.0.1:8000/",
            "http://localhost/admin",
            "http://192.168.1.1/",
            "http://10.0.0.1/",
            "http://169.254.169.254/latest/meta-data/",
            "http://intranet/secret",
            "",
        ]:
            msg = f"should reject {bad!r}"
            self.assertFalse(webpage.is_safe_url(bad), msg)

    def test_select_by_focus(self):
        text = "\n".join(
            [
                "这是完全无关的介绍文字，用来填充页面篇幅。" * 3,
                "用药禁忌：孕妇及哺乳期妇女慎用，可能出现嗜睡等不良反应。" * 2,
                "其他无关内容，继续填充页面篇幅和噪声信息。" * 3,
            ]
        )
        out, truncated = webpage.select_by_focus(text, "用药 禁忌", max_chars=120)
        self.assertTrue(truncated)
        self.assertIn("孕妇及哺乳期妇女慎用", out)
        self.assertNotIn("完全无关", out)
        short_out, short_truncated = webpage.select_by_focus("短文本", "", 100)
        self.assertEqual(short_out, "短文本")
        self.assertFalse(short_truncated)


# ---------------------------------------------------------------------------
# 4. 离线检索摘要
# ---------------------------------------------------------------------------
class OfflineTests(unittest.TestCase):
    def test_core_phrase_strips_fillers(self):
        core = offline.core_phrase("医生你好，我最近两天喉咙痛发烧38.5度，请问吃什么药好？")
        self.assertIn("喉咙痛", core)
        self.assertNotIn("你好", core)
        self.assertNotIn("吃什么药", core)
        self.assertIn("38.5", core)  # 小数不能被标点清洗拆开

    def test_plan_queries(self):
        queries = offline.plan_queries("孩子发烧39度还咳嗽")
        self.assertEqual(len(queries), 6)
        self.assertTrue(any(q.startswith("site:msdmanuals.cn") for q in queries))
        self.assertTrue(any(q.startswith("site:dxy.com") for q in queries))

    def test_offline_report_with_stubs(self):
        def fake_search(query, max_results=6, **kwargs):
            return {
                "ok": True,
                "engine": "stub",
                "query": query,
                "count": 1,
                "results": [
                    {
                        "title": "急性咽炎 - 默沙东诊疗手册",
                        "url": "https://www.msdmanuals.cn/home/a.html",
                        "snippet": "急性咽炎多由病毒感染引起。",
                        "domain": "msdmanuals.cn",
                    }
                ],
            }

        def fake_fetch(url, focus="", max_chars=5000, **kwargs):
            return {
                "ok": True,
                "url": url,
                "title": "急性咽炎 - 默沙东诊疗手册",
                "text": "急性咽炎多由病毒感染引起，常见症状有咽痛和发热。\n治疗以对症支持为主，多数患者一周内可自行缓解。\n如有高热不退或吞咽困难，应及时就医。",
                "chars": 70,
                "page_chars": 70,
                "truncated": False,
            }

        result = offline.offline_report("喉咙痛发烧两天", searcher=fake_search, fetcher=fake_fetch)
        md = result["markdown"]
        self.assertIn("离线检索摘要模式", md)
        self.assertIn("https://www.msdmanuals.cn/home/a.html", md)
        self.assertIn("危险信号", md)
        self.assertIn("免责声明", md)
        self.assertEqual(result["triage"].level, "routine")
        self.assertEqual(result["fetched"], 1)


# ---------------------------------------------------------------------------
# 5. 报告组装 / Agent 循环（注入假模型与假工具）
# ---------------------------------------------------------------------------
class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.config = SimpleNamespace(model="fake-model")

    def chat(self, messages, tools=None, temperature=0.3, max_tokens=None):
        self.calls.append({"messages": copy.deepcopy(messages), "tools": tools})
        if not self.responses:
            raise AssertionError("FakeClient 没有更多响应")
        return self.responses.pop(0)


def _fake_search(query, max_results=6, **kwargs):
    return {
        "ok": True,
        "engine": "stub",
        "query": query,
        "count": 2,
        "results": [
            {
                "title": "急性咽炎 - 默沙东诊疗手册",
                "url": "https://www.msdmanuals.cn/a.html",
                "snippet": "多由病毒感染引起。",
                "domain": "msdmanuals.cn",
            },
            {
                "title": "咽痛 - NHS",
                "url": "https://www.nhs.uk/b.html",
                "snippet": "多数可自愈。",
                "domain": "nhs.uk",
            },
        ],
    }


def _fake_fetch(url, focus="", max_chars=5000, **kwargs):
    return {
        "ok": True,
        "url": url,
        "title": "急性咽炎 - 默沙东诊疗手册",
        "text": "急性咽炎多由病毒感染引起，治疗以对症支持为主。",
        "chars": 24,
        "page_chars": 24,
        "truncated": False,
    }


class AgentLoopTests(unittest.TestCase):
    def test_compose_report_appends_banner_sources_disclaimer(self):
        ledger = agent.SourceLedger()
        ledger.add("https://www.nhs.uk/x", "NHS 页面")
        final = agent.compose_report("## 一、紧急程度与就医建议\n\n普通感冒可能。", triage.triage_symptoms("流鼻涕"), ledger)
        self.assertTrue(final.startswith("> "))
        self.assertIn("规则预检", final)
        self.assertIn("## 参考来源", final)
        self.assertIn("https://www.nhs.uk/x", final)
        self.assertIn("免责声明", final)

    def test_compose_report_does_not_duplicate(self):
        ledger = agent.SourceLedger()
        ledger.add("https://www.nhs.uk/x", "NHS 页面")
        raw = triage.banner_markdown(triage.triage_symptoms("流鼻涕")) + "\n\n正文 [1] https://www.nhs.uk/x\n\n## 免责声明\n\n以上不能替代医生面诊。"
        final = agent.compose_report(raw, triage.triage_symptoms("流鼻涕"), ledger)
        self.assertEqual(final.count("规则预检"), 1)
        self.assertEqual(final.count("免责声明"), 1)
        self.assertEqual(final.count("https://www.nhs.uk/x"), 1)

    def test_agent_loop_tool_calls_then_answer(self):
        responses = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "喉咙痛 发烧 原因", "max_results": 4}'},
                    }
                ],
                "_usage": {"total_tokens": 100, "prompt_tokens": 60, "completion_tokens": 40},
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "fetch_page", "arguments": '{"url": "https://www.msdmanuals.cn/a.html", "focus": "治疗 用药"}'},
                    }
                ],
                "_usage": {"total_tokens": 120, "prompt_tokens": 80, "completion_tokens": 40},
            },
            {
                "role": "assistant",
                "content": "## 一、紧急程度与就医建议\n\n可能为急性咽炎 [1]。",
                "_usage": {"total_tokens": 80, "prompt_tokens": 50, "completion_tokens": 30},
            },
        ]
        client = FakeClient(responses)
        result = agent.run_agent_turn(
            "喉咙痛发烧",
            client=client,
            searcher=_fake_search,
            fetcher=_fake_fetch,
            max_steps=5,
            verbose=False,
        )
        self.assertIn("## 参考来源", result["final_markdown"])
        self.assertIn("https://www.msdmanuals.cn/a.html", result["final_markdown"])
        self.assertIn("免责声明", result["final_markdown"])
        self.assertEqual(result["steps"], 3)
        self.assertEqual(result["usage"]["total_tokens"], 300)
        self.assertEqual(len(result["sources"]), 2)  # 搜索 2 条 + 抓取 1 条（URL 去重后仍 2 条）

        # 第 2 次请求中应带上第 1 个 tool 结果，且 tool_call_id 对齐
        second_messages = client.calls[1]["messages"]
        roles = [m["role"] for m in second_messages]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])
        self.assertEqual(second_messages[-1]["tool_call_id"], "call_1")
        self.assertIn("msdmanuals.cn", second_messages[-1]["content"])

    def test_agent_loop_forces_final_answer_when_steps_exhausted(self):
        responses = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "头痛"}'},
                    }
                ],
            },
            {"role": "assistant", "content": "## 一、紧急程度与就医建议\n\n基于已有资料收尾。"},
        ]
        client = FakeClient(responses)
        result = agent.run_agent_turn(
            "头痛三天了",
            client=client,
            searcher=_fake_search,
            fetcher=_fake_fetch,
            max_steps=1,
            verbose=False,
        )
        self.assertEqual(len(client.calls), 2)
        self.assertIsNone(client.calls[1]["tools"])  # 收尾调用不再给工具
        self.assertIn("基于已有资料收尾", result["final_markdown"])
        self.assertEqual(result["steps"], 1)

    def test_run_tool_handles_unknown_and_bad_args(self):
        self.assertFalse(agent.run_tool("delete_files", {})["ok"])
        self.assertFalse(agent.run_tool("web_search", {"query": ""})["ok"])

    def test_run_tool_ledger(self):
        ledger = agent.SourceLedger()
        res = agent.run_tool("web_search", {"query": "咽痛", "max_results": 3}, searcher=_fake_search, fetcher=_fake_fetch, ledger=ledger)
        self.assertTrue(res["ok"])
        self.assertEqual(len(ledger), 2)
        res2 = agent.run_tool("fetch_page", {"url": "https://www.msdmanuals.cn/a.html"}, searcher=_fake_search, fetcher=_fake_fetch, ledger=ledger)
        self.assertTrue(res2["ok"])
        self.assertEqual(len(ledger), 2)


# ---------------------------------------------------------------------------
# 6. 配置与提示词
# ---------------------------------------------------------------------------
class ConfigTests(unittest.TestCase):
    def test_get_llm_config_from_env(self):
        env = {"LLM_API_KEY": "sk-test", "LLM_BASE_URL": "https://example.com/v1", "LLM_MODEL": "demo-model"}
        with patch.dict(os.environ, env, clear=True), patch.object(config, "load_env_file"):
            cfg = config.get_llm_config()
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.api_key, "sk-test")
        self.assertEqual(cfg.display_url, "https://example.com/v1/chat/completions")
        self.assertEqual(cfg.model, "demo-model")

    def test_get_llm_config_missing(self):
        with patch.dict(os.environ, {}, clear=True), patch.object(config, "load_env_file"):
            self.assertIsNone(config.get_llm_config())

    def test_system_prompt_contains_triage(self):
        prompt = prompts.build_system_prompt(triage.triage_symptoms("胸痛伴大汗"))
        self.assertIn("emergency", prompt)
        self.assertIn("立即急诊", prompt)
        self.assertIn("程序化红旗规则预检结果", prompt)


# ---------------------------------------------------------------------------
# 7. HTTP 层集成：用本地假 OpenAI 兼容服务验证 LLMClient 与工具调用往返
# ---------------------------------------------------------------------------
import json  # noqa: E402
import threading  # noqa: E402
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer  # noqa: E402

from llm import LLMClient, LLMError  # noqa: E402


class _MockLLMHandler(BaseHTTPRequestHandler):
    calls: list[dict] = []
    mode: str = "ok"

    def log_message(self, *args):  # 静默日志
        return

    def _send(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        payload = json.loads(self.rfile.read(length) or b"{}")
        type(self).calls.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "payload": payload}
        )
        if type(self).mode == "unauthorized":
            self._send(401, {"error": {"message": "Authentication Fails, invalid api key"}})
            return

        index = len(type(self).calls)
        if index == 1:
            message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "web_search",
                            "arguments": json.dumps({"query": "喉咙痛 发烧 原因", "max_results": 3}),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": "## 一、紧急程度与就医建议\n\n可能为急性咽炎 [1]。"}
            finish = "stop"
        self._send(
            200,
            {
                "id": "mock-completion",
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )


class LLMClientIntegrationTests(unittest.TestCase):
    def setUp(self):
        _MockLLMHandler.calls = []
        _MockLLMHandler.mode = "ok"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _MockLLMHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.cfg = config.LLMConfig(
            api_key="test-key",
            base_url=self.base_url,
            model="mock-model",
            timeout=10.0,
            extra_headers={"X-Trace": "on"},
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_agent_turn_over_http(self):
        client = LLMClient(self.cfg)
        result = agent.run_agent_turn(
            "喉咙痛发烧两天",
            client=client,
            searcher=_fake_search,
            fetcher=_fake_fetch,
            max_steps=4,
            verbose=False,
        )
        self.assertEqual(len(_MockLLMHandler.calls), 2)
        first = _MockLLMHandler.calls[0]
        self.assertEqual(first["path"], "/v1/chat/completions")
        self.assertEqual(first["auth"], "Bearer test-key")
        names = {t["function"]["name"] for t in first["payload"]["tools"]}
        self.assertEqual(names, {"web_search", "fetch_page"})
        self.assertEqual(first["payload"]["model"], "mock-model")

        second = _MockLLMHandler.calls[1]
        roles = [m["role"] for m in second["payload"]["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool"])
        self.assertIn("tools", second["payload"])  # 正常循环中工具始终可用

        md = result["final_markdown"]
        self.assertIn("规则预检", md)
        self.assertIn("https://www.msdmanuals.cn/a.html", md)
        self.assertIn("## 参考来源", md)
        self.assertIn("免责声明", md)
        self.assertEqual(result["usage"]["total_tokens"], 30)  # 两次调用各 15
        self.assertEqual(result["steps"], 2)

    def test_unauthorized_raises_helpful_error(self):
        _MockLLMHandler.mode = "unauthorized"
        client = LLMClient(self.cfg)
        with self.assertRaises(LLMError) as ctx:
            client.chat([{"role": "user", "content": "hi"}], tools=None)
        message = str(ctx.exception)
        self.assertIn("401", message)
        self.assertIn("LLM_API_KEY", message)


if __name__ == "__main__":
    unittest.main(verbosity=2)
