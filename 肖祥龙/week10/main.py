"""先查询本地问答，未命中时通过 Function Calling 搜索网页。"""

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

if __package__:
    from .local_search import (
        DEFAULT_THRESHOLD, LocalQuestionStore, LocalSearchError, read_questions,
    )
    from .query_rewrite import rewrite_web_query, spring_festival_answer
    from .websearch import (
        DEFAULT_COUNT, MAX_ORIGINAL_QUESTION_LENGTH, MAX_QUERY_LENGTH, TOOL_NAME,
        SearchError, dispatch_tool_calls,
    )
else:
    from local_search import (
        DEFAULT_THRESHOLD, LocalQuestionStore, LocalSearchError, read_questions,
    )
    from query_rewrite import rewrite_web_query, spring_festival_answer
    from websearch import (
        DEFAULT_COUNT, MAX_ORIGINAL_QUESTION_LENGTH, MAX_QUERY_LENGTH, TOOL_NAME,
        SearchError, dispatch_tool_calls,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="先搜索本地问答，未命中时用 DeepSeek 搜索网页")
    parser.add_argument("query", nargs="?", help="要搜索的问题，省略时启动后输入")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="网页结果条数（1～50）")
    parser.add_argument("--need-content", action="store_true", help="返回网页正文")
    parser.add_argument("--import-kb", type=Path, metavar="文件", help="导入 UTF-8 JSONL 问答后退出")
    parser.add_argument(
        "--local-threshold", type=float, default=DEFAULT_THRESHOLD,
        help=f"本地命中的余弦相似度下限（默认 {DEFAULT_THRESHOLD}）",
    )
    args = parser.parse_args()

    if not 0.0 <= args.local_threshold <= 1.0:
        parser.error("--local-threshold 必须在 0～1 之间")

    if args.import_kb is not None:
        if args.query is not None:
            parser.error("--import-kb 和查询问题不能同时使用")
        try:
            questions = read_questions(args.import_kb)
            LocalQuestionStore().upsert_questions(questions)
        except LocalSearchError as exc:
            print(f"导入失败：{exc}", file=sys.stderr)
            return 1
        print(f"已导入 {len(questions)} 条本地问答。")
        return 0

    query = args.query
    if query is None:
        try:
            query = input("请输入问题：")
        except (EOFError, KeyboardInterrupt):
            print("\n已结束输入。", file=sys.stderr)
            return 1

    if not query.strip() or len(query) > MAX_QUERY_LENGTH:
        print(f"请输入 1～{MAX_QUERY_LENGTH} 字符的非空问题。", file=sys.stderr)
        return 1

    try:
        answer = LocalQuestionStore().search(query, args.local_threshold)
    except LocalSearchError as exc:
        print(f"本地检索失败：{exc}", file=sys.stderr)
        return 1

    if answer is not None:
        print(f"\n本地答案\n{answer}")
        return 0

    today = datetime.now(timezone(timedelta(hours=8))).date()
    search_query, festival = rewrite_web_query(query, today)
    if len(search_query) > MAX_QUERY_LENGTH:
        search_query = query

    arguments = {"query": search_query, "count": args.count, "need_content": args.need_content}
    if search_query != query and len(query) <= MAX_ORIGINAL_QUESTION_LENGTH:
        arguments["ori_question"] = query
    tool_calls = [
        {
            "id": "call_websearch_1",
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "arguments": json.dumps(arguments, ensure_ascii=False),
            },
        }
    ]

    try:
        tool_message = dispatch_tool_calls(tool_calls)[0]
    except (SearchError, ValueError) as exc:
        print(f"搜索失败：{exc}", file=sys.stderr)
        return 1

    if search_query != query:
        print(f"\n网页搜索词：{search_query}")

    if festival is not None:
        print(spring_festival_answer(festival, today))
        calendar_url = f"https://www.hko.gov.hk/tc/gts/time/calendar/text/files/T{festival.year}c.txt"
        print(f"日期来源（香港天文台）：{calendar_url}")

    results = json.loads(tool_message["content"])["results"]
    if not results:
        if festival is None:
            print("未找到相关结果。")
        return 0

    print("\n搜索结果")
    for index, result in enumerate(results, start=1):
        print(f"\n{index}. {result['title']}")
        summary = result.get("summary") or result.get("snippet")
        if summary:
            print(summary)
        print(result["url"])
        if args.need_content and result.get("content"):
            print(result["content"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
