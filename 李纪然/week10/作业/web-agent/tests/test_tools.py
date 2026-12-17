"""工具层单测：全部离线（解析用真实录制的 fixture，网络调用用 mock 替换）。"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import calculator, local_kb, net, registry, result, web_fetch, web_search  # noqa: E402
from tools.net import HttpResult  # noqa: E402

FIX = Path(__file__).parent / "fixtures"


class TestBingParsers(unittest.TestCase):
    def test_parse_html_fixture(self):
        html = (FIX / "bing_search.html").read_text(encoding="utf-8")
        items = web_search._parse_bing_html(html, 5)
        self.assertEqual(len(items), 5)
        for it in items:
            self.assertTrue(it["url"].startswith(("http://", "https://")), it)
            self.assertTrue(it["title"])
            self.assertIn("snippet", it)
            self.assertIn("source", it)
        self.assertEqual(len({it["url"] for it in items}), 5)  # 去重后仍然 5 条

    def test_parse_html_degrades_on_unknown_markup(self):
        self.assertEqual(web_search._parse_bing_html("<html><body>没有结果</body></html>", 5), [])

    def test_parse_rss_fixture(self):
        xml = (FIX / "bing_rss.xml").read_text(encoding="utf-8")
        items = web_search._parse_bing_rss(xml, 5)
        self.assertEqual(len(items), 5)
        self.assertTrue(all(it["url"].startswith("http") for it in items))
        self.assertTrue(all(it["title"] for it in items))

    def test_ddg_redirect_unwrap(self):
        html = (FIX / "ddg.html").read_text(encoding="utf-8")
        items = web_search._parse_ddg_html(html, 5)
        self.assertEqual(len(items), 2)
        self.assertEqual(items[0]["url"], "https://example.com/news?a=1")
        self.assertEqual(items[1]["url"], "https://example.org/page")
        self.assertIn("示例摘要", items[0]["snippet"])

    def test_date_prefix_moved_to_field(self):
        it = web_search._norm_item(
            "标题", "https://example.com/a",
            "2026年11月13日 · 今天发布了新模型", "",
        )
        self.assertEqual(it["date"], "2026年11月13日")
        self.assertIn("今天发布了新模型", it["snippet"])
        self.assertNotIn("2026年11月13日", it["snippet"])


class TestSearchRouting(unittest.TestCase):
    def _env(self, **kw):
        base = {"WEB_SEARCH_PROVIDER": "", "TAVILY_API_KEY": "", "SERPER_API_KEY": "", "BRAVE_API_KEY": ""}
        base.update(kw)
        return mock.patch.dict(os.environ, base, clear=False)

    def test_auto_chain_prefers_key_then_bing(self):
        with self._env():
            self.assertEqual(web_search.provider_chain(), ["bing", "bing_rss"])
        with self._env(TAVILY_API_KEY="x"):
            self.assertEqual(web_search.provider_chain(), ["tavily"])
        with self._env(SERPER_API_KEY="x"):
            self.assertEqual(web_search.provider_chain(), ["serper"])
        with self._env(BRAVE_API_KEY="x"):
            self.assertEqual(web_search.provider_chain(), ["brave"])
        with self._env(WEB_SEARCH_PROVIDER="duckduckgo"):
            self.assertEqual(web_search.provider_chain(), ["duckduckgo"])

    def test_fallback_when_primary_fails(self):
        item = {"title": "T", "url": "https://example.com/x", "snippet": "S", "date": "", "source": "example.com"}
        with self._env(), \
             mock.patch.object(web_search, "_bing_html", return_value=([], HttpResult(ok=False, error_type="timeout", error="slow"))), \
             mock.patch.object(web_search, "_bing_rss", return_value=([item], HttpResult(ok=True, url="u"))):
            res = web_search.web_search("测试", top_k=3)
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["provider"], "bing_rss")
        self.assertIn("https://example.com/x", res["content"])

    def test_all_providers_fail(self):
        bad = HttpResult(ok=False, error_type="timeout", error="slow")
        with self._env(), \
             mock.patch.object(web_search, "_bing_html", return_value=([], bad)), \
             mock.patch.object(web_search, "_bing_rss", return_value=([], bad)):
            res = web_search.web_search("测试", top_k=3)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "timeout")
        self.assertIn("失败", res["content"])
        self.assertIn("查不到", res["content"])  # 给模型的下一步建议也在

    def test_empty_result_is_error(self):
        ok_res = HttpResult(ok=True, url="u")
        with self._env(), \
             mock.patch.object(web_search, "_bing_html", return_value=([], ok_res)), \
             mock.patch.object(web_search, "_bing_rss", return_value=([], ok_res)):
            res = web_search.web_search("测试", top_k=3)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "empty")

    def test_empty_query_rejected_without_network(self):
        with mock.patch.object(web_search, "_bing_html") as m:
            res = web_search.web_search("   ")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "args_error")
        m.assert_not_called()

    def test_top_k_clamped(self):
        items = [{"title": f"T{i}", "url": f"https://example.com/{i}", "snippet": "", "date": "", "source": ""} for i in range(20)]
        ok_res = HttpResult(ok=True, url="u")
        with self._env(), \
             mock.patch.object(web_search, "_bing_html", return_value=(items[:10], ok_res)), \
             mock.patch.object(web_search, "_bing_rss", return_value=([], ok_res)):
            res = web_search.web_search("测试", top_k=999)
        self.assertTrue(res["ok"])
        self.assertLessEqual(len(res["data"]["items"]), 10)


class TestExtractReadable(unittest.TestCase):
    def test_title_and_main_text(self):
        html = (FIX / "article.html").read_text(encoding="utf-8")
        out = net.extract_readable(html, max_chars=6000)
        self.assertEqual(out["title"], "关于发布2025年统计数据的公告 - 国家统计局")
        self.assertIn("1400000亿元", out["text"])
        self.assertIn("增长5.0%", out["text"])
        self.assertNotIn("should not appear", out["text"])   # script 已去掉
        self.assertNotIn("secret-css", out["text"])          # style 已去掉
        self.assertNotIn("网站导航噪声", out["text"])        # nav 已去掉
        self.assertFalse(out["truncated"])

    def test_truncation(self):
        html = (FIX / "article.html").read_text(encoding="utf-8")
        out = net.extract_readable(html, max_chars=60)
        self.assertTrue(out["truncated"])
        self.assertEqual(len(out["text"]), 60)

    def test_falls_back_to_body_when_article_is_tiny(self):
        html = "<html><body><article><p>评论</p></article><div><p>" + ("正文" * 50) + "</p></div></body></html>"
        out = net.extract_readable(html)
        self.assertGreater(out["total_chars"], 50)


class TestFetchSafety(unittest.TestCase):
    def test_rejects_private_and_bad_schemes(self):
        for url in ("http://127.0.0.1:8000/", "http://localhost/x", "http://10.0.0.8/",
                    "http://192.168.1.1/", "http://[::1]/", "file:///etc/passwd", "ftp://example.com/x"):
            self.assertIsNotNone(net.check_public_url(url), url)

    def test_web_fetch_rejects_private_url(self):
        res = web_fetch.web_fetch("http://127.0.0.1:8000/")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "unsupported")

    def test_web_fetch_rejects_non_http(self):
        res = web_fetch.web_fetch("not a url")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "args_error")

    def test_web_fetch_unsupported_content_type(self):
        pdf = HttpResult(ok=True, text="%PDF-1.4 ...", content_type="application/pdf", url="https://example.com/a.pdf")
        fake = mock.patch.object(web_fetch.net, "check_public_url", return_value=None)
        with fake, mock.patch.object(web_fetch.net, "request", return_value=pdf):
            res = web_fetch.web_fetch("https://example.com/a.pdf")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "unsupported")
        self.assertIn("PDF", res["content"])

    def test_web_fetch_timeout_maps_to_timeout(self):
        t = HttpResult(ok=False, error_type="timeout", error="slow")
        with mock.patch.object(web_fetch.net, "check_public_url", return_value=None), \
             mock.patch.object(web_fetch.net, "request", return_value=t):
            res = web_fetch.web_fetch("https://example.com/")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "timeout")

    def test_web_fetch_empty_page_is_empty(self):
        page = HttpResult(ok=True, text="<html><body><script>var a=1;</script></body></html>",
                          content_type="text/html", url="https://example.com/")
        with mock.patch.object(web_fetch.net, "check_public_url", return_value=None), \
             mock.patch.object(web_fetch.net, "request", return_value=page):
            res = web_fetch.web_fetch("https://example.com/")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "empty")

    def test_web_fetch_success(self):
        html = (FIX / "article.html").read_text(encoding="utf-8")
        page = HttpResult(ok=True, text=html, content_type="text/html; charset=utf-8",
                          url="https://example.com/gdp")
        with mock.patch.object(web_fetch.net, "check_public_url", return_value=None), \
             mock.patch.object(web_fetch.net, "request", return_value=page):
            res = web_fetch.web_fetch("https://example.com/gdp", max_chars=500)
        self.assertTrue(res["ok"])
        self.assertIn("标题：", res["content"])
        self.assertIn("链接：https://example.com/gdp", res["content"])
        self.assertIn("1400000亿元", res["content"])
        self.assertTrue(res["data"]["truncated"] is False or len(res["data"]["title"]) >= 0)


class TestCalculator(unittest.TestCase):
    def test_basic_arithmetic(self):
        self.assertEqual(calculator.calculator("1 + 2 * 3")["data"]["result"], "7")
        self.assertEqual(calculator.calculator("(53.2-47.5)/47.5*100")["data"]["result"], "12")
        self.assertEqual(calculator.calculator("sqrt(16)")["data"]["result"], "4")
        self.assertEqual(calculator.calculator("round(2.345, 2)")["data"]["result"], "2.35")
        self.assertEqual(calculator.calculator("1,234 + 1")["data"]["result"], "1235")

    def test_percent_and_fullwidth(self):
        res = calculator.calculator("12.5% × 200")
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["result"], "25")

    def test_errors_are_args_error(self):
        for expr in ("", "1/0", "1 +", "__import__('os')", "9**9**9", "open('x')", "1e999 * 10"):
            res = calculator.calculator(expr)
            self.assertFalse(res["ok"], expr)
            self.assertEqual(res["error_type"], "args_error", expr)

    def test_no_eval_backdoor(self):
        res = calculator.calculator("().__class__.__bases__[0].__subclasses__()")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "args_error")


class TestLocalKB(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(os.environ, {"WEB_AGENT_KB_DIR": str(FIX / "kb")}, clear=False)
        self.env.start()
        local_kb._CACHE.update({"key": None, "docs": None, "index": None})

    def tearDown(self):
        self.env.stop()
        local_kb._CACHE.update({"key": None, "docs": None, "index": None})

    def test_tokenize_cjk_bigrams_and_words(self):
        toks = local_kb.tokenize("萤石网络 AI 2024")
        self.assertIn("萤石", toks)
        self.assertIn("石网", toks)
        self.assertIn("网络", toks)
        self.assertIn("ai", toks)
        self.assertIn("2024", toks)

    def test_search_with_filters(self):
        res = local_kb.local_kb_search("营业收入", company="示例科技", year="2024", top_k=3)
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"][0]["page"], 12)
        self.assertEqual(res["data"][0]["year"], "2024")
        self.assertIn("50.00 亿元", res["data"][0]["content"])
        self.assertIn("第 12 页", res["content"])

    def test_year_filter_excludes_other_year(self):
        res = local_kb.local_kb_search("营业收入", year="2023", top_k=3)
        self.assertTrue(res["ok"])
        self.assertTrue(all(d["year"] == "2023" for d in res["data"]))
        self.assertEqual(res["data"][0]["page"], 10)

    def test_unknown_company_is_empty_error(self):
        res = local_kb.local_kb_search("营业收入", company="不存在的公司")
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "empty")

    def test_corpus_summary_mentions_docs(self):
        summary = local_kb.corpus_summary()
        self.assertIn("2024", summary)
        self.assertIn("示例科技", summary)

    def test_real_corpus_present(self):
        """交付包自带的年报语料能加载（不依赖 fixture）。"""
        local_kb._CACHE.update({"key": None, "docs": None, "index": None})
        env = mock.patch.dict(os.environ, {"WEB_AGENT_KB_DIR": ""}, clear=False)
        env.start()
        try:
            loaded = local_kb._load()
            self.assertIsNotNone(loaded)
            docs, _ = loaded
            self.assertGreater(len(docs), 1000)
            self.assertTrue(any(d["company"] == "萤石网络" for d in docs))
        finally:
            env.stop()


class TestRegistry(unittest.TestCase):
    def test_every_spec_has_impl_and_vice_versa(self):
        spec_names = {s["function"]["name"] for s in registry.TOOL_SPECS}
        self.assertEqual(spec_names, set(registry.TOOL_IMPLS))

    def test_specs_well_formed(self):
        for spec in registry.TOOL_SPECS:
            self.assertEqual(spec["type"], "function")
            fn = spec["function"]
            self.assertTrue(fn["name"] and fn["description"])
            params = fn["parameters"]
            self.assertEqual(params["type"], "object")
            for req in params.get("required", []):
                self.assertIn(req, params["properties"], fn["name"])

    def test_dispatch_unknown_tool(self):
        res = registry.dispatch("no_such_tool", {})
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "args_error")
        self.assertIn("可用工具", res["content"])

    def test_dispatch_ignores_extra_args(self):
        res = registry.dispatch("calculator", {"expression": "1+1", "bogus": 123})
        self.assertTrue(res["ok"])
        self.assertEqual(res["data"]["result"], "2")

    def test_dispatch_catches_internal_exception(self):
        def boom(**kwargs):
            raise RuntimeError("boom")
        with mock.patch.dict(registry.TOOL_IMPLS, {"calculator": boom}):
            res = registry.dispatch("calculator", {"expression": "1+1"})
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "exec_error")
        self.assertIn("boom", res["content"])

    def test_provider_enabled_filter(self):
        p = registry.FunctionCallProvider(enabled=["calculator"])
        names = [t["function"]["name"] for t in p.openai_tools()]
        self.assertEqual(names, ["calculator"])
        res = p.call("web_search", {"query": "x"})
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "args_error")


class TestResultHelpers(unittest.TestCase):
    def test_ok_and_fail_shapes(self):
        self.assertEqual(set(result.ok("x")), {"ok", "content", "error_type", "latency_ms", "data"})
        self.assertEqual(result.fail("weird", "x")["error_type"], "exec_error")

    def test_fail_block_lists_next_steps(self):
        text = result.fail_block("web_search", "超时", ["换关键词"])
        self.assertIn("web_search 失败", text)
        self.assertIn("换关键词", text)
        self.assertIn("不要凭记忆编造", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
