"""命令行入口：和 Web 共用同一个 Harness，便于排障和作业演示。

示例：
    python main.py --demo
    python main.py --once "DeepSeek 最近有什么更新？"
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

import config
from harness import EventLog, Harness
from runtime import build_components


def make_printer() -> Any:
    def emit(event_type: str, data: dict[str, Any]) -> None:
        if event_type == "llm.request":
            search = "开" if data.get("web_search") else "关"
            print(
                f"\n[第 {data.get('round')} 轮] 请求模型"
                f"（{data.get('message_count')} 条消息，工具: {data.get('tools')}，内置联网: {search}）"
            )
        elif event_type == "web_search.result":
            count = data.get("count") or 0
            sources = data.get("sources") or []
            status = f"已触发 {count} 次" if data.get("used") else "已启用，本次未触发"
            print(f"[第 {data.get('round')} 轮] 方舟内置联网搜索{status}，返回 {len(sources)} 个来源")
        elif event_type == "llm.response":
            calls = data.get("tool_calls") or []
            if calls:
                names = ", ".join(call.get("name", "?") for call in calls)
                print(f"[第 {data.get('round')} 轮] 模型决定调用工具: {names}")
            elif data.get("content"):
                print(f"[第 {data.get('round')} 轮] 模型返回最终回答")
        elif event_type == "tool.call":
            print(f"  -> 调用 {data.get('name')}({json.dumps(data.get('arguments'), ensure_ascii=False)})")
        elif event_type == "tool.result":
            content = str(data.get("content", ""))
            preview = content if len(content) <= 400 else content[:400] + "…"
            status = "成功" if data.get("ok") else "失败"
            print(f"  <- 工具{status}: {preview}")
        elif event_type == "assistant.message":
            print(f"[完成] 共 {data.get('rounds')} 轮，{data.get('tool_calls')} 次工具调用")

    return emit


def run_once(harness: Harness, query: str) -> str:
    event_log = EventLog()
    run_id = "cli-run"
    printer = make_printer()
    # 直接把 CLI 打印器当 emit；同时写 EventLog 方便未来扩展。
    def combined(event_type: str, data: dict[str, Any]) -> None:
        event_log.append(event_type, run_id, data)
        printer(event_type, data)

    answer = harness.run(query, emit=combined, run_id=run_id)
    print("\n助手:\n" + answer)
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Harness 命令行入口")
    parser.add_argument("--demo", action="store_true", help="使用离线演示 LLM 和搜索，不访问网络")
    parser.add_argument("--model", default=None, help="覆盖 ARK_MODEL")
    parser.add_argument("--once", default=None, help="只问一个问题后退出")
    parser.add_argument("--max-rounds", type=int, default=config.MAX_ROUNDS, help="最大工具调用轮次")
    args = parser.parse_args()

    spec = build_components(args.demo, args.model)
    harness = Harness(
        spec.llm,
        spec.registry,
        system_prompt=spec.system_prompt,
        max_rounds=args.max_rounds,
        enable_web_search=spec.enable_web_search,
    )
    print(
        f"[Mini Harness] 模式: {spec.mode}；模型: {getattr(spec.llm, 'model', '?')}；"
        f"内置联网: {'开' if spec.enable_web_search else '关'}；本地工具: {spec.registry.list_tools()}"
    )
    if spec.mode == "live":
        print(f"[Mini Harness] API Key 来源: {config.API_KEY_SOURCE or '未知'}")
        print(f"[Mini Harness] 搜索方式: {config.SEARCH_BACKEND}；搜索 Key 来源: {config.DEEPSEEK_KEY_SOURCE or '未知'}")

    if args.once is not None:
        run_once(harness, args.once)
        return

    print("输入问题开始对话；输入 reset 清空历史，输入 q 退出。\n")
    while True:
        try:
            user_input = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if not user_input:
            continue
        if user_input.lower() in {"q", "quit", "exit"}:
            print("再见")
            break
        if user_input.lower() == "reset":
            harness.reset()
            print("[Mini Harness] 已清空对话历史")
            continue
        try:
            run_once(harness, user_input)
        except Exception as exc:
            print(f"\n[错误] {type(exc).__name__}: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
