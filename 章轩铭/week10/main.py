# -*- coding: utf-8 -*-
"""
命令行入口：在终端里跑一次 Agent 问答，并打印完整轨迹。

复用 week9 的 Function Call 框架，只接入Tavily API 的联网搜索工具。

用法：
    python main.py "搜索 Python 官方教程，给出简介和来源链接"
    python main.py "..." --json
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="联网搜索 Agent（使用 Tavily API）")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("问题不能为空")
    if args.max_steps < 1:
        parser.error("--max-steps 必须是正整数")

    # 先确认模型配置有没有配好。客户端是懒加载的：不预检的话，
    # 「没配 Key」会在十几层调用栈之后才炸，学生看到的是 traceback。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  Windows PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        from modes.function_call.runner import run
        traj = asyncio.run(run(args.question, emit=emit, max_steps=args.max_steps))
    except Exception as e:
        # 网络类错误单独给提示：看起来像代码问题，其实是网络/网关限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查 LLM_BASE_URL 是否能访问；需要额外请求头的网关用 LLM_EXTRA_HEADERS 传。")
            print("  只想验证工具与循环，可以先跑 python offline_selfcheck.py（不联网）。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
