"""
联网搜索工具：用 Tavily 检索公开网页。

能查什么：
  年报相关的问题——网上有年报原文、公告、业绩说明会与第三方解读，
  本地语料没收录的年份或字段，这里也可能查得到；
  年报之外的问题——最新公告与新闻、行业动态、股价行情、官网披露、公开事实等。
  查询范围不限于年报语料，凡公开网页上有的信息都可以检索。

它和 search_report 的分工：
  search_report 只在本地年报语料里找（快、带页码、可核验，但语料外答不了）；
  search_web    覆盖面更广、时效更新，但来源质量参差，引用要带 URL。
  年报里能答的问题优先用 search_report；语料没收录或要最新信息时用 search_web。

按项目里其他工具的约定实现：
  1. 返回值统一为 {ok, content, error_type, latency_ms, data}；
     content 是写给模型看的提示词，不是给人看的日志；
  2. 密钥从环境变量 TAVILY_API_KEY 读（.env 已支持），代码里不留明文；
  3. 复用 tools/http_utils.request 的超时、重试与错误归一化；直接走 REST
     而不是引 tavily SDK，是为了不在 requirements.txt 里再加一个依赖，
     也避免 SDK 缺失时一条 import 把整个 tools 包拖崩；
  4. 每条结果都带 URL、摘要按字数截断——模型要靠 URL 写引用，
     只给正文它只能编一个来源；
  5. 「查不到」和「调用失败」分开报，避免模型在失败时自己编答案。

用法：
  python tools/web_search_tool.py "萤石网络 2024 年营收"
  from tools.web_search_tool import search_web
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv()

from tools import http_utils

SEARCH_URL = "https://api.tavily.com/search"
DEPTHS = ("basic", "advanced", "fast", "ultra-fast")
TOPICS = ("general", "news", "finance")
TIME_RANGES = ("", "day", "week", "month", "year")
MAX_SNIPPET = 400
MAX_ANSWER = 600


def _result(ok: bool, content: str, error_type: str | None = None,
            latency_ms: int = 0, data: dict | None = None) -> dict:
    return {"ok": ok, "content": content, "error_type": error_type,
            "latency_ms": latency_ms, "data": data}


def search_web(
    query: str,
    top_k: int = 5,
    search_depth: str = "basic",
    topic: str = "general",
    time_range: str = "",
    include_answer: bool = False,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
) -> dict:
    """
    联网检索公开网页并返回可引用的片段。

    查询范围不限于年报：年报原文、公告、解读，以及年报之外的新闻、行情、
    行业动态等公开信息都可以检索；本地语料查不到时尤其有用。

    search_depth 默认 basic：advanced 要 2 倍 credits 且明显更慢，
    课堂上先把成本和延迟压住，需要高质量检索时再显式指定。
    """
    t0 = time.perf_counter()
    query = (query or "").strip()
    if not query:
        return _result(
            False,
            "【参数错误】query 不能为空。下一步：给出要检索的问题或关键词后重新调用。",
            "bad_args",
        )

    try:
        top_k = max(1, min(int(top_k or 5), 10))
    except (TypeError, ValueError):
        return _result(
            False,
            "【参数错误】top_k 必须是整数。下一步：传 1~10 之间的整数重新调用。",
            "bad_args",
        )
    search_depth = search_depth if search_depth in DEPTHS else "basic"
    topic = topic if topic in TOPICS else "general"
    time_range = time_range if time_range in TIME_RANGES else ""
    include_answer = bool(include_answer)

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return _result(
            False,
            "【配置错误】缺少 TAVILY_API_KEY，无法联网搜索。"
            "下一步：在 code/.env 里加一行 TAVILY_API_KEY=tvly-xxxx，"
            "或设置同名环境变量后重试；不想联网就改用 search_report 查本地年报。",
            "config",
        )

    payload = {
        "query": query,
        "search_depth": search_depth,
        "topic": topic,
        "max_results": top_k,
        "include_answer": include_answer,
        "include_favicon": False,
        # header 用 Bearer；body 里也带一份是兼容旧版服务端，不影响新接口。
        "api_key": api_key,
    }
    if time_range:
        payload["time_range"] = time_range
    if include_domains:
        payload["include_domains"] = list(include_domains)
    if exclude_domains:
        payload["exclude_domains"] = list(exclude_domains)

    # advanced 检索更慢，15s 超时；只重试 1 次：超时的请求可能已经计费，
    # 多重试就是多花钱，让模型换参数重试更划算。
    r = http_utils.request(
        "POST", SEARCH_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}",
                 "Content-Type": "application/json"},
        timeout=15.0,
        retries=1,
    )
    ms = r.latency_ms or int((time.perf_counter() - t0) * 1000)

    if not r.ok:
        code = r.error or ""
        if r.error_type == "timeout":
            reason = "Tavily 请求超时（15s）"
            etype = "timeout"
            next_steps = [
                "把 search_depth 改成 basic 或 fast 后重试",
                "减小 top_k 后重试",
                "仍失败就改用 search_report 查本地年报",
            ]
        elif any(c in code for c in ("401", "403")):
            reason = f"Tavily 鉴权失败（{code}）：密钥无效或额度用尽"
            etype = "config"
            next_steps = [
                "检查 .env 里 TAVILY_API_KEY 是否正确、有没有 tvly- 前缀",
                "确认 Tavily 套餐额度",
                "先改用 search_report 回答问题",
            ]
        elif any(c in code for c in ("429", "432", "433", "434")):
            reason = f"Tavily 触发限流或额度限制（{code}）"
            etype = "exec_error"
            next_steps = [
                "稍后再试",
                "把 search_depth 从 advanced 降到 basic，省一半 credits",
                "改用 search_report 查本地年报",
            ]
        else:
            reason = f"Tavily 接口调用失败（{code or r.error_type}）"
            etype = "exec_error"
            next_steps = [
                "换个更短、更通用的关键词重试",
                "确认网络能访问 api.tavily.com",
                "仍失败就改用 search_report",
            ]
        content = (f"【联网搜索·调用失败】{reason}。\n"
                   "下一步：" + "；".join(next_steps) + "。\n"
                   "注意：这是调用本身出了问题，不代表答案不存在；不要据此编造结果。")
        return _result(False, content, etype, ms)

    try:
        resp = json.loads(r.data or "")
    except (json.JSONDecodeError, TypeError):
        return _result(
            False,
            "【联网搜索·调用失败】Tavily 返回的不是合法 JSON。"
            "下一步：稍后重试一次；仍失败就改用 search_report，不要编造网页内容。",
            "exec_error", ms,
        )
    if not isinstance(resp, dict):
        return _result(
            False,
            "【联网搜索·调用失败】Tavily 返回结构异常。"
            "下一步：改用 search_report 查本地年报，不要编造网页内容。",
            "exec_error", ms,
        )
    if resp.get("error"):
        return _result(
            False,
            f"【联网搜索·调用失败】Tavily 返回错误：{str(resp['error'])[:200]}。"
            "下一步：检查 query 与套餐额度，或改用 search_report。",
            "exec_error", ms,
        )

    rows = resp.get("results") or []
    answer = str(resp.get("answer") or "").strip()
    if not rows and not answer:
        return _result(
            True,
            f"【联网搜索·暂无数据】没有查到与「{query}」相关的网页。"
            "可能原因：关键词太长或太生僻、时间范围太窄。"
            "下一步：换成公司简称或事件核心词重试；也可以放宽 time_range。"
            "注意：查不到就是查不到，不要用记忆或推测补一个答案。",
            "empty", ms, {"results": [], "query": query},
        )

    lines = [f"联网搜索到 {len(rows)} 条结果（depth={search_depth}，topic={topic}）："]
    if answer:
        lines.append(
            f"Tavily 摘要回答：{answer[:MAX_ANSWER]}"
            "（这是搜索引擎生成的摘要，必须对照下面的来源核实，不能直接当事实引用。）"
        )
    for i, item in enumerate(rows[:top_k], 1):
        title = str(item.get("title") or "无标题").replace("\n", " ")[:120]
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("content") or "").replace("\n", " ")[:MAX_SNIPPET]
        published = str(item.get("published_date") or "").strip()
        head = f"[{i}] {title}"
        score = item.get("score")
        if isinstance(score, (int, float)):
            head += f"  relevance={float(score):.2f}"
        lines.append(head)
        if url:
            lines.append(f"    URL: {url}")
        if published:
            lines.append(f"    发布时间: {published[:31]}")
        lines.append(f"    摘要: {snippet}")
    if len(rows) > top_k:
        lines.append(f"（仅显示前 {top_k} 条，共 {len(rows)} 条）")
    lines.append("引用时必须写明来源 URL；只依据以上结果回答，不要用记忆补充网页没写的内容。")

    return _result(
        True, "\n".join(lines), None, ms,
        {"results": rows, "answer": answer, "query": query,
         "search_depth": search_depth, "topic": topic, "time_range": time_range},
    )


def _main() -> int:
    p = argparse.ArgumentParser(description="Tavily 联网搜索（单工具调试用）")
    p.add_argument("query", help="检索问题或关键词")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--depth", choices=DEPTHS, default="basic")
    p.add_argument("--topic", choices=TOPICS, default="general")
    p.add_argument("--time-range", choices=TIME_RANGES[1:], default="")
    p.add_argument("--answer", action="store_true", help="附带 Tavily 生成的摘要回答")
    a = p.parse_args()
    r = search_web(a.query, top_k=a.top_k, search_depth=a.depth,
                   topic=a.topic, time_range=a.time_range,
                   include_answer=a.answer)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
