"""
重新录制离线测试用的 fixture（需要联网）。

    python scripts/record_fixtures.py

录的是「真实响应的样子」：Bing 网页结果页、Bing RSS、以及一页真实新闻。
单测只解析这些文件，不联网；Bing 改版时重跑本脚本，fixture 跟着更新，
就能立刻看出解析器哪里失效了。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import net  # noqa: E402

FIX = ROOT / "tests" / "fixtures"
UA_HEADERS = {"Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"}


def main() -> int:
    FIX.mkdir(parents=True, exist_ok=True)

    r = net.request(
        "GET", "https://www.bing.com/search",
        params={"q": "DeepSeek V4 发布", "count": 10, "setlang": "zh-CN"},
        headers={**UA_HEADERS, "Accept": "text/html,application/xhtml+xml"},
        timeout=15,
    )
    print("bing html:", r.status, r.latency_ms, "ms", len(r.text), "chars")
    (FIX / "bing_search.html").write_text(r.text, encoding="utf-8")

    r = net.request(
        "GET", "https://www.bing.com/search",
        params={"q": "DeepSeek V4 发布", "format": "rss", "count": 10},
        headers={**UA_HEADERS, "Accept": "application/rss+xml, application/xml;q=0.9, */*;q=0.5"},
        timeout=15,
    )
    print("bing rss :", r.status, r.latency_ms, "ms", len(r.text), "chars")
    (FIX / "bing_rss.xml").write_text(r.text, encoding="utf-8")

    print("done. 运行 python -m unittest discover -s tests 复核解析器")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
