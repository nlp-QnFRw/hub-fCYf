"""
命令行入口：在终端里跑一次 Agent 问答，并打印轨迹。

用法：
  python main.py "DeepSeek 最近发布了什么"
  python main.py "萤石网络 2024 年营业收入是多少，同比增长多少"
  python main.py "DeepSeek 最近发布了什么" --mock     # 不调大模型，演示工具链路
  python main.py --list-tools
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from agent.llm import LLMConfigError  # noqa: E402
from agent.loop import run_agent  # noqa: E402
from agent.mock_llm import ScriptedLLM  # noqa: E402
from tools.registry import FunctionCallProvider, TOOL_SPECS  # noqa: E402
from tools.web_search import PROVIDER_CHOICES  # noqa: E402


def make_printer(quiet: bool = False):
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            if quiet:
                return
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'] or [])}")
            if event["mode"] == "mock":
                print("[提示] mock 模式：不调用大模型，用脚本化决策驱动真实工具（搜索/抓取仍然联网）")
        elif etype == "tool_start":
            if quiet:
                return
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event['args']}")
        elif etype == "step":
            if quiet:
                return
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            if quiet:
                print(t["final_answer"])
                return
            print(f"\n[答案] {t['final_answer']}")
            print(
                f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                f"{t['total_ms']}ms / token {t['total_tokens']['prompt']}"
                f"+{t['total_tokens']['completion']}"
            )
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def list_tools() -> None:
    for spec in TOOL_SPECS:
        fn = spec["function"]
        params = ", ".join((fn.get("parameters") or {}).get("properties", {}).keys())
        print(f"- {fn['name']}({params})")
        print(f"    {fn['description'].splitlines()[0]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="联网调研 Agent（作业）")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument(
        "--provider", default="auto", choices=list(PROVIDER_CHOICES),
        help="联网搜索后端；默认 auto（有 API Key 用 API，没有就用 Bing 网页版）",
    )
    parser.add_argument("--mock", action="store_true",
                        help="不调用大模型，用脚本化决策演示工具链路（工具仍然真实联网）")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    parser.add_argument("--quiet", action="store_true", help="不打印过程，只输出答案与统计")
    parser.add_argument("--list-tools", action="store_true", help="列出已注册工具后退出")
    args = parser.parse_args(argv)

    if args.list_tools:
        list_tools()
        return 0
    if not args.question:
        parser.error("请给出问题；想看工具列表用 --list-tools")

    provider = FunctionCallProvider()
    llm = None
    if args.mock:
        provider.name = "mock"
        llm = ScriptedLLM(args.question)

    printer = make_printer(args.quiet or args.json)

    def emit(event: dict) -> None:
        if args.json and event.get("type") == "final":
            return
        printer(event)

    try:
        traj = run_agent(
            args.question,
            provider,
            max_steps=max(1, args.max_steps),
            emit=emit,
            llm=llm,
        )
    except LLMConfigError as e:
        print(f"\n[配置错误] {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n[中断]", file=sys.stderr)
        return 130
    except Exception as e:  # LLM 网络错误等：给出可读信息，而不是一堆 traceback
        print(f"\n[运行失败] {type(e).__name__}: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
