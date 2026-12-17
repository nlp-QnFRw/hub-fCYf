"""
联网冒烟测试（会真的访问互联网，默认跳过）。

    python tests/test_live.py --live

依次验证：web_search 能拿到结果 → web_fetch 能打开其中一条 → local_kb_search 能查到年报 →
calculator 能算对。任何一步失败退出码为 1。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import calculator, local_kb, web_fetch, web_search  # noqa: E402


def main() -> int:
    if "--live" not in sys.argv:
        print("跳过联网测试（加 --live 运行）")
        return 0

    checks: list[tuple[str, bool, str]] = []

    t0 = time.perf_counter()
    res = web_search.web_search("DeepSeek 最新消息", top_k=5)
    ms = int((time.perf_counter() - t0) * 1000)
    items = (res.get("data") or {}).get("items", []) if res["ok"] else []
    provider = (res.get("data") or {}).get("provider", "?")
    checks.append(("web_search", res["ok"] and len(items) > 0,
                   f"{provider} / {len(items)} 条 / {ms}ms"
                   + (f" / 首条：{items[0]['title'][:40]}" if items else f" / {res.get('content', '')[:80]}")))

    fetch_ok, fetch_msg = False, "没有可用链接"
    for it in items[:3]:
        r = web_fetch.web_fetch(it["url"], max_chars=2000)
        if r["ok"]:
            fetch_ok = True
            fetch_msg = f"{r['latency_ms']}ms / 正文 {r['data']['total_chars']} 字 / {it['url'][:70]}"
            break
        fetch_msg = f"{it['url'][:60]} → {r['error_type']}: {r['content'][:60]}"
    checks.append(("web_fetch", fetch_ok, fetch_msg))

    r = local_kb.local_kb_search("营业收入", company="萤石网络", year="2024", top_k=3)
    checks.append(("local_kb_search", r["ok"] and len(r.get("data") or []) > 0,
                   f"{r['latency_ms']}ms / Top1 第 {r['data'][0]['page']} 页"
                   if r["ok"] and r.get("data") else r.get("content", "")[:80]))

    r = calculator.calculator("(53.2-47.5)/47.5*100")
    checks.append(("calculator", r["ok"] and r["data"]["result"] == "12", r["content"]))

    print("\n联网冒烟测试：")
    for name, passed, detail in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:16} {detail}")
    failed = [c[0] for c in checks if not c[1]]
    if failed:
        print(f"\n失败：{', '.join(failed)}（检查网络、代理或 WEB_SEARCH_PROVIDER）")
        return 1
    print("\n全部通过。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
