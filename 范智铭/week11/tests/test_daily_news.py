"""daily_news 抓取脚本的离线单测（不访问网络）。"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "skills" / "daily_news" / "scripts" / "fetch_news.py"

_spec = importlib.util.spec_from_file_location("daily_news_fetch_news", SCRIPT)
fn = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fn
assert _spec.loader is not None
_spec.loader.exec_module(fn)

TZ = timezone(timedelta(hours=8))


def source(source_id="s1", name="测试源", category="国内要闻", weight=10.0, url="https://example.com/feed") -> dict:
    return {
        "id": source_id,
        "name": name,
        "url": url,
        "category": category,
        "weight": weight,
        "lang": "zh",
    }


def make_item(
    title: str,
    *,
    source_id: str = "s1",
    source_name: str = "测试源",
    weight: float = 10.0,
    published_at: str = "2026-12-24T10:00:00+08:00",
    summary: str = "摘要",
    category: str = "国内要闻",
    url: str | None = None,
    also_from: list[str] | None = None,
) -> dict:
    return {
        "id": fn.make_item_id(fn.normalize_title(title)),
        "title": title,
        "url": url or f"https://example.com/{fn.make_item_id(fn.normalize_title(title))}",
        "source_id": source_id,
        "source_name": source_name,
        "category": category,
        "published_at": published_at,
        "summary": summary,
        "also_from": list(also_from or []),
        "weight": weight,
        "selected": False,
        "lang": "zh",
    }


RSS_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>测试源</title>
<item>
  <title><![CDATA[2026年全年粮食收购量达4亿吨]]></title>
  <link>https://example.com/a</link>
  <description><![CDATA[<p>国家粮食和物资储备局最新发布显示，2026年全年粮食收购量达4亿吨。</p>]]></description>
  <pubDate>Thu, 24 Dec 2026 11:52:34 +0800</pubDate>
</item>
<item>
  <title>元旦假期北京口岸客流预计19.1万人次</title>
  <link>https://example.com/b</link>
  <description>记者从北京边检总站了解到，假期客流预计19.1万人次。</description>
  <pubDate>Thu, 24 Dec 2026 03:50:00 GMT</pubDate>
</item>
<item>
  <title>无时间条目</title>
  <link>https://example.com/no-time</link>
  <description>没有 pubDate。</description>
</item>
</channel></rss>
"""

ATOM_FEED = """<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Atom 测试源</title>
  <updated>2026-12-24T10:00:00Z</updated>
  <entry>
    <title>Atom 条目：AI 模型发布</title>
    <link rel="alternate" href="https://example.org/atom-1"/>
    <id>urn:uuid:1234</id>
    <summary>一个 Atom 摘要。</summary>
    <updated>2026-12-24T02:00:00Z</updated>
  </entry>
</feed>
"""

EMPTY_FEED = '<?xml version="1.0"?><rss version="2.0"><channel><title>空</title></channel></rss>'


def make_fetch(source_dict: dict, raw: bytes | str | None, error: str | None = None, status: int = 200):
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    return fn.FetchResult(source_dict, data if error is None else None, status, error, 1)


class DateAndTimeTests(unittest.TestCase):
    def test_day_window_is_shanghai_midnight_to_next_midnight(self):
        start, end = fn.day_window(date(2026, 12, 24))
        self.assertEqual(start.isoformat(), "2026-12-24T00:00:00+08:00")
        self.assertEqual(end.isoformat(), "2026-12-25T00:00:00+08:00")
        self.assertEqual(end - start, timedelta(days=1))

    def test_parse_published_handles_rss_iso_and_timestamps(self):
        self.assertEqual(fn.parse_published("Thu, 24 Dec 2026 11:45:16 +0800").isoformat(), "2026-12-24T11:45:16+08:00")
        # GMT 03:39 -> 北京时间 11:39 同一天
        self.assertEqual(fn.parse_published("Thu, 24 Dec 2026 03:39:40 GMT").isoformat(), "2026-12-24T11:39:40+08:00")
        # UTC 16:30 -> 北京时间次日 00:30
        self.assertEqual(fn.parse_published("2026-12-24T16:30:00Z").isoformat(), "2026-12-25T00:30:00+08:00")
        # 无时区 ISO 按北京时间
        self.assertEqual(fn.parse_published("2026-12-24T08:00:00").isoformat(), "2026-12-24T08:00:00+08:00")
        # 13 位毫秒时间戳
        expected = datetime.fromtimestamp(1798060000000 / 1000, TZ)
        self.assertEqual(fn.parse_published("1798060000000"), expected)
        self.assertIsNone(fn.parse_published(""))
        self.assertIsNone(fn.parse_published("not-a-date"))

    def test_resolve_target_date_uses_shanghai_not_utc(self):
        # UTC 2026-12-24 23:30 == 上海 2026-12-25 07:30
        now = datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc)
        self.assertEqual(fn.resolve_target_date(None, now), date(2026, 12, 25))
        self.assertEqual(fn.resolve_target_date("2026-12-24", now), date(2026, 12, 24))
        with self.assertRaises(ValueError):
            fn.parse_date("2026/12/24")


class FeedParseTests(unittest.TestCase):
    def test_parse_rss_cleans_cdata_html_and_gmt_time(self):
        entries = fn.parse_feed(RSS_FEED)
        self.assertEqual(len(entries), 3)
        first = entries[0]
        self.assertEqual(first["title"], "2026年全年粮食收购量达4亿吨")
        self.assertEqual(first["published_at"].isoformat(), "2026-12-24T11:52:34+08:00")
        summary = fn.build_summary(first["description"], first["content"])
        self.assertEqual(summary, "国家粮食和物资储备局最新发布显示，2026年全年粮食收购量达4亿吨。")
        self.assertNotIn("<p>", summary)
        second = entries[1]
        self.assertEqual(second["published_at"].isoformat(), "2026-12-24T11:50:00+08:00")
        self.assertIsNone(entries[2]["published_at"])

    def test_parse_atom_entry(self):
        entries = fn.parse_feed(ATOM_FEED)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["title"], "Atom 条目：AI 模型发布")
        self.assertEqual(entries[0]["link"], "https://example.org/atom-1")
        self.assertEqual(entries[0]["published_at"].isoformat(), "2026-12-24T10:00:00+08:00")
        self.assertEqual(entries[0]["description"], "一个 Atom 摘要。")

    def test_parse_feed_empty_and_broken(self):
        self.assertEqual(fn.parse_feed(EMPTY_FEED), [])
        with self.assertRaises(fn.FeedParseError):
            fn.parse_feed("<rss><channel><item>")
        with self.assertRaises(fn.FeedParseError):
            fn.parse_feed("<html><body>not a feed</body></html>")

    def test_clean_text_and_truncate_summary(self):
        cleaned = fn.clean_text("<p>你好&nbsp;世界</p><script>alert(1)</script>&amp;lt;ok&amp;gt;")
        self.assertNotIn("alert", cleaned)
        self.assertNotIn("<p>", cleaned)
        self.assertIn("你好", cleaned)
        self.assertIn("世界", cleaned)
        long_text = "这是一句足够长的测试摘要。" * 20
        short = fn.truncate_summary(long_text, 40)
        self.assertLessEqual(len(short), 41)
        self.assertTrue(short.endswith("…"))
        self.assertLessEqual(len(fn.truncate_summary("短", 40)), 41)


class NormalizeTests(unittest.TestCase):
    def test_window_filter_and_bad_fields(self):
        start, end = fn.day_window(date(2026, 12, 24))
        entries = [
            {"title": "边界开始", "link": "https://e.com/1", "description": "d", "content": "", "published_at": start},
            {"title": "UTC 当天下午", "link": "https://e.com/2", "description": "d", "content": "", "published_at": datetime(2026, 12, 24, 15, 59, 59, tzinfo=timezone.utc)},
            {"title": "次日零点", "link": "https://e.com/3", "description": "d", "content": "", "published_at": end},
            {"title": "前一天", "link": "https://e.com/4", "description": "d", "content": "", "published_at": start - timedelta(seconds=1)},
            {"title": "无时间", "link": "https://e.com/5", "description": "d", "content": "", "published_at": None},
            {"title": "", "link": "https://e.com/6", "description": "d", "content": "", "published_at": start},
            {"title": "缺链接", "link": "", "description": "d", "content": "", "published_at": start},
        ]
        items, counts = fn.normalize_items(entries, source(), start, end)
        self.assertEqual([it["title"] for it in items], ["边界开始", "UTC 当天下午"])
        self.assertEqual(counts["items_total"], 7)
        self.assertEqual(counts["items_bad_time"], 1)
        self.assertEqual(counts["items_bad_fields"], 2)
        self.assertEqual(counts["items_in_window"], 2)
        self.assertEqual(items[0]["published_at"], "2026-12-24T00:00:00+08:00")
        self.assertEqual(items[1]["published_at"], "2026-12-24T23:59:59+08:00")
        self.assertEqual(items[0]["category"], "国内要闻")
        self.assertEqual(items[0]["source_name"], "测试源")

    def test_relative_links_are_joined(self):
        start, end = fn.day_window(date(2026, 12, 24))
        entries = [{"title": "相对链接", "link": "/n/1.html", "description": "d", "content": "", "published_at": start}]
        items, _ = fn.normalize_items(entries, source(url="https://example.com/rss"), start, end)
        self.assertEqual(items[0]["url"], "https://example.com/n/1.html")


class DedupeAndSelectTests(unittest.TestCase):
    def test_exact_and_near_duplicates_merge_with_also_from(self):
        primary = make_item("2026年全年粮食收购量达4亿吨", source_id="cn-china", source_name="中新网·国内", weight=10)
        exact = make_item("2026年全年粮食收购量达4亿吨！", source_id="cn-scroll", source_name="中新网·即时", weight=9, published_at="2026-12-24T11:55:00+08:00")
        near = make_item("2026年全年粮食收购量达到4亿吨", source_id="other", source_name="其他源", weight=8)
        unrelated = make_item("CBA常规赛第17轮：辽宁队终结三连败", source_id="cn-sports", source_name="中新网·体育", weight=10)
        deduped = fn.dedupe_items([primary, exact, near, unrelated], threshold=0.62)
        self.assertEqual(len(deduped), 2)
        merged = next(it for it in deduped if it["source_id"] == "cn-china")
        self.assertEqual(merged["source_name"], "中新网·国内")
        self.assertIn("中新网·即时", merged["also_from"])
        self.assertIn("其他源", merged["also_from"])
        self.assertNotIn("中新网·国内", merged["also_from"])

    def test_high_weight_earlier_item_wins_primary(self):
        low = make_item("同一个事件的标题版本一", source_id="low", source_name="低权重", weight=5, published_at="2026-12-24T09:00:00+08:00")
        high = make_item("同一个事件的标题版本二", source_id="high", source_name="高权重", weight=10, published_at="2026-12-24T08:00:00+08:00")
        deduped = fn.dedupe_items([low, high], threshold=0.4)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]["source_id"], "high")
        self.assertIn("低权重", deduped[0]["also_from"])

    def test_select_items_groups_categories_and_marks_selected(self):
        items = [
            make_item("国内A", source_id="a", weight=10, published_at="2026-12-24T09:00:00+08:00"),
            make_item("国内B", source_id="b", weight=8, published_at="2026-12-24T10:00:00+08:00"),
            make_item("国内C", source_id="c", weight=7, published_at="2026-12-24T11:00:00+08:00"),
            make_item("国际A", source_id="d", category="国际动态", weight=9, published_at="2026-12-24T08:00:00+08:00"),
            make_item("科技A", source_id="e", category="科技与AI", weight=9, published_at="2026-12-24T08:00:00+08:00"),
        ]
        ordered = fn.select_items(items, per_category=2)
        self.assertEqual(
            [it["category"] for it in ordered],
            ["国内要闻", "国内要闻", "国内要闻", "国际动态", "科技与AI"],
        )
        selected = [it for it in ordered if it["selected"]]
        self.assertEqual(len(selected), 4)
        self.assertEqual([it["title"] for it in ordered[:3]], ["国内A", "国内B", "国内C"])
        self.assertEqual([it["selected"] for it in ordered[:3]], [True, True, False])
        # 不修改传入对象
        self.assertFalse(any(it["selected"] for it in items))


class SourceAnalysisTests(unittest.TestCase):
    def test_ok_stale_empty_and_error_statuses(self):
        start, end = fn.day_window(date(2026, 12, 24))
        src = source()
        items, report = fn.analyze_source(src, make_fetch(src, RSS_FEED), start, end)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["items_total"], 3)
        self.assertEqual(report["items_in_window"], 2)
        self.assertEqual(report["items_bad_time"], 1)
        self.assertEqual(len(items), 2)
        self.assertTrue(report["latest"].startswith("2026-12-24T11:52:34"))

        old_feed = RSS_FEED.replace("24 Dec 2026", "20 Dec 2026")
        _, stale = fn.analyze_source(src, make_fetch(src, old_feed), start, end)
        self.assertEqual(stale["status"], "stale")
        self.assertEqual(stale["items_in_window"], 0)
        self.assertTrue(stale["latest"].startswith("2026-12-20"))

        _, empty = fn.analyze_source(src, make_fetch(src, EMPTY_FEED), start, end)
        self.assertEqual(empty["status"], "empty")

        _, broken = fn.analyze_source(src, make_fetch(src, "<rss><bad"), start, end)
        self.assertEqual(broken["status"], "error")
        self.assertIn("XML", broken["error"])

        _, failed = fn.analyze_source(src, make_fetch(src, None, error="请求超时（>12s）", status=None), start, end)
        self.assertEqual(failed["status"], "error")
        self.assertIn("超时", failed["error"])

    def test_build_stats_separates_failed_empty_stale(self):
        reports = [
            {"status": "ok", "items_total": 10, "items_in_window": 6, "items_bad_fields": 1, "items_bad_time": 2},
            {"status": "stale", "items_total": 5, "items_in_window": 0, "items_bad_fields": 0, "items_bad_time": 0},
            {"status": "empty", "items_total": 0, "items_in_window": 0, "items_bad_fields": 0, "items_bad_time": 0},
            {"status": "error", "items_total": 0, "items_in_window": 0, "items_bad_fields": 0, "items_bad_time": 0},
        ]
        items = [make_item("a", weight=10), make_item("b", weight=9)]
        items[0]["selected"] = True
        stats = fn.build_stats(reports, items)
        self.assertEqual(stats["sources_total"], 4)
        self.assertEqual(stats["sources_ok"], 1)
        self.assertEqual(stats["sources_failed"], 1)
        self.assertEqual(stats["sources_empty"], 1)
        self.assertEqual(stats["sources_stale"], 1)
        self.assertEqual(stats["items_total"], 15)
        self.assertEqual(stats["items_in_window"], 6)
        self.assertEqual(stats["items_after_dedupe"], 2)
        self.assertEqual(stats["selected"], 1)


class DigestTests(unittest.TestCase):
    def _payload(self) -> dict:
        start, end = fn.day_window(date(2026, 12, 24))
        src = source()
        items = fn.select_items(
            [
                make_item("示例国内标题一", summary="这是第一条摘要。" * 3),
                make_item("示例国际标题一", source_id="s2", source_name="国际源", category="国际动态", weight=9, summary="国际摘要。" * 5),
                make_item("示例科技标题一", source_id="s3", source_name="科技源", category="科技与AI", weight=8, summary="科技摘要。" * 5),
            ],
            per_category=8,
        )
        reports = [
            {"id": "s1", "name": "测试源", "url": "https://example.com/feed", "category": "国内要闻", "weight": 10.0, "lang": "zh",
             "status": "ok", "http_status": 200, "items_total": 1, "items_in_window": 1, "items_bad_time": 0, "items_bad_fields": 0,
             "latest": "2026-12-24T10:00:00+08:00", "error": None, "elapsed_ms": 1},
            {"id": "bad", "name": "坏源", "url": "https://bad.example/feed", "category": "国际动态", "weight": 8.0, "lang": "zh",
             "status": "error", "http_status": None, "items_total": 0, "items_in_window": 0, "items_bad_time": 0, "items_bad_fields": 0,
             "latest": None, "error": "请求超时（>12s）", "elapsed_ms": 12000},
        ]
        stats = fn.build_stats(reports, items)
        return {
            "target_date": "2026-12-24",
            "weekday": "星期四",
            "timezone": "Asia/Shanghai",
            "utc_offset": "+08:00",
            "window_start": fn.format_dt(start),
            "window_end": fn.format_dt(end),
            "generated_at": "2026-12-24T12:07:36+08:00",
            "stats": stats,
            "sources": reports,
            "items": items,
        }

    def test_render_digest_contains_stats_sections_items_and_failed_sources(self):
        payload = self._payload()
        digest = fn.render_digest(payload)
        self.assertIn("每日新闻素材包 · 2026-12-24（星期四）", digest)
        self.assertIn("抓取时间：2026-12-24 12:07", digest)
        self.assertIn("成功 1｜失败 1", digest)
        self.assertIn("失败源：坏源（请求超时（>12s））", digest)
        for cat in ("国内要闻", "国际动态", "财经商业", "科技与AI", "生活与体育"):
            self.assertIn(f"## {cat}", digest)
        self.assertIn("[10:00] 示例国内标题一｜测试源", digest)
        self.assertIn("https://example.com/", digest)
        self.assertIn("本栏目当日无窗口内候选", digest)

    def test_fit_digest_budget_shortens_summary_or_drops_items(self):
        payload = self._payload()
        payload["items"] = fn.select_items(
            [make_item(f"长摘要标题{i}", summary="很长的摘要内容。" * 40, weight=10 - i) for i in range(8)],
            per_category=8,
        )
        digest = fn.fit_digest_budget(payload, max_chars=1500)
        self.assertLess(len(digest), 1500)
        self.assertTrue(payload["digest"]["note"])  # 触发过压缩/减条
        self.assertEqual(payload["digest"]["chars"], len(digest))
        self.assertEqual(payload["stats"]["selected"], sum(1 for it in payload["items"] if it["selected"]))

    def test_write_json_requires_keys_and_roundtrips(self):
        payload = self._payload()
        with tempfile.TemporaryDirectory(prefix="news-json-") as tmp:
            target = Path(tmp) / "nested" / "out.json"
            written = fn.write_json(target, payload)
            self.assertEqual(written, target)
            loaded = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(loaded["target_date"], "2026-12-24")
            self.assertEqual(len(loaded["items"]), 3)
            self.assertFalse(list(target.parent.glob("*.tmp.*")))
            with self.assertRaises(ValueError):
                fn.write_json(Path(tmp) / "bad.json", {"target_date": "2026-12-24"})


class SourcesAndCliTests(unittest.TestCase):
    def test_default_sources_config_is_valid_and_covers_five_categories(self):
        sources = fn.load_sources()
        self.assertEqual(len(sources), 16)
        self.assertEqual(len({s["id"] for s in sources}), 16)
        self.assertEqual({s["category"] for s in sources}, set(fn.CATEGORY_ORDER))
        self.assertTrue(all(s["url"].startswith(("http://", "https://")) for s in sources))

    def test_invalid_sources_config_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="news-src-") as tmp:
            bad = Path(tmp) / "sources.json"
            bad.write_text(json.dumps([{"id": "x", "name": "x", "url": "https://e.com", "category": "不存在的栏目", "weight": 1, "lang": "zh"}], ensure_ascii=False), encoding="utf-8")
            with self.assertRaises(ValueError):
                fn.load_sources(bad)

    def _run_main(self, argv: list[str], fake_fetch):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(fn, "fetch_all", fake_fetch), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = fn.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_main_offline_aggregates_dedupe_selects_and_writes_json(self):
        today_feed = RSS_FEED.replace("无时间条目", "无时间条目").encode("utf-8")
        # 给 cn-scroll 一个和 cn-china 完全重复的条目，验证 main 的跨源去重
        dup_feed = RSS_FEED.encode("utf-8")

        def fake_fetch(sources, timeout):
            result = []
            for s in sources:
                if s["id"] == "cn-china":
                    result.append(make_fetch(s, today_feed))
                elif s["id"] == "cn-scroll":
                    result.append(make_fetch(s, dup_feed))
                else:
                    result.append(make_fetch(s, EMPTY_FEED))
            return result

        with tempfile.TemporaryDirectory(prefix="news-cli-") as tmp:
            out_path = Path(tmp) / "raw.json"
            code, stdout, stderr = self._run_main(
                ["--date", "2026-12-24", "--out", str(out_path), "--format", "json", "--per-category", "8"], fake_fetch
            )
            self.assertEqual(code, 0, stderr)
            payload = json.loads(stdout)
            self.assertTrue(out_path.exists())
            self.assertEqual(payload["target_date"], "2026-12-24")
            self.assertEqual(payload["stats"]["sources_total"], 16)
            self.assertEqual(payload["stats"]["sources_ok"], 2)
            self.assertEqual(payload["stats"]["sources_empty"], 14)
            self.assertEqual(payload["stats"]["items_total"], 6)
            self.assertEqual(payload["stats"]["items_in_window"], 4)
            # 两个源各 2 条同标题 -> 去重后 2 条；早发布的那个由权重（cn-china 10 > cn-scroll 9）当主条
            self.assertEqual(payload["stats"]["items_after_dedupe"], 2)
            titles = [it["title"] for it in payload["items"]]
            self.assertEqual(len(titles), 2)
            self.assertIn("2026年全年粮食收购量达4亿吨", titles)
            main_item = next(it for it in payload["items"] if it["title"] == "2026年全年粮食收购量达4亿吨")
            self.assertEqual(main_item["source_id"], "cn-china")
            self.assertIn("中新网·即时", main_item["also_from"])
            self.assertIn("raw.json", stderr)

    def test_main_returns_3_when_no_items_in_window_and_does_not_overwrite(self):
        def fake_fetch(sources, timeout):
            return [make_fetch(s, EMPTY_FEED) for s in sources]

        with tempfile.TemporaryDirectory(prefix="news-empty-") as tmp:
            out_path = Path(tmp) / "keep.json"
            out_path.write_text('{"old": true}', encoding="utf-8")
            code, stdout, stderr = self._run_main(["--date", "2026-12-24", "--out", str(out_path)], fake_fetch)
            self.assertEqual(code, 3)
            self.assertIn("无可用新闻", stderr + stdout)
            self.assertEqual(out_path.read_text(encoding="utf-8"), '{"old": true}')

    def test_main_returns_2_when_all_sources_fail(self):
        def fake_fetch(sources, timeout):
            return [make_fetch(s, None, error="HTTP 503", status=503) for s in sources]

        with tempfile.TemporaryDirectory(prefix="news-fail-") as tmp:
            code, stdout, stderr = self._run_main(["--date", "2026-12-24", "--out", str(Path(tmp) / "x.json")], fake_fetch)
            self.assertEqual(code, 2)
            self.assertIn("全部不可用", stderr + stdout)

    def test_cli_defaults_to_shanghai_today_and_writes_default_path(self):
        parser = fn.build_arg_parser()
        args = parser.parse_args([])
        self.assertIsNone(args.date)
        self.assertEqual(args.per_category, 8)
        self.assertEqual(args.format, "digest")
        now = datetime(2026, 12, 24, 23, 30, tzinfo=timezone.utc)
        self.assertEqual(fn.resolve_target_date(None, now), date(2026, 12, 25))
        self.assertEqual(fn.resolve_out_path(None, date(2026, 12, 24)), ROOT / "outputs" / "news" / "raw" / "2026-12-24.json")


if __name__ == "__main__":
    unittest.main()
