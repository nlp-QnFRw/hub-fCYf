"""
Agent harness CLI：用 DeepSeek flash 跑一次问答，可调用 .qoder/skills 下的技能。

用法（在工作区根目录执行）：
  python agent_harness/main.py "总结 week11_记忆与技能.pptx 的要点和术语，带页码"
  python agent_harness/main.py "这份课件讲了哪几层技能披露？" --max-steps 16
  python agent_harness/main.py "..." --json > out.json
  python agent_harness/main.py --selftest        # 离线自测（不需要 API Key）

环境变量：
  LLM_API_KEY（或 DEEPSEEK_API_KEY）  必填
  LLM_BASE_URL        默认 https://api.deepseek.com
  HARNESS_MODEL       默认 deepseek-v4-flash
  HARNESS_SKILLS_DIR  可选，默认 <工作区上一级>/.qoder/skills
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable

# 直接 `python agent_harness/main.py` 时，把工作区根目录加入 sys.path，
# 这样 `from agent_harness import ...` 才能按包导入。
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent_harness import llm  # noqa: E402
from agent_harness.react import run_agent  # noqa: E402
from agent_harness.skills import SkillRegistry, default_skills_dir  # noqa: E402
from agent_harness.tools import ToolBox, workspace_root  # noqa: E402


def make_printer() -> Callable[[dict], None]:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模型] {event['model']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            print(f"  → 第 {event['step']} 步  {event['tool']}  "
                  f"{json.dumps(args, ensure_ascii=False)[:300]}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:200]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案]\n{t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / 末次调用 token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepSeek flash Agent harness（支持 .qoder/skills 技能）")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=12, help="最多工具调用步数，默认 12")
    parser.add_argument("--model", default=None, help="模型名，默认 deepseek-v4-flash")
    parser.add_argument("--skills-dir", default=None, help="技能目录，默认 <工作区上一级>/.qoder/skills")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    parser.add_argument("--selftest", action="store_true", help="离线自测（不调用模型）")
    args = parser.parse_args()

    if args.selftest:
        from agent_harness import selftest
        return selftest.main()

    if not args.question:
        parser.print_help()
        return 2

    # 先确认模型配置有没有配好，避免十几层调用栈之后才报 401
    try:
        llm.ensure_configured()
    except llm.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  Windows PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    skills_dir = Path(args.skills_dir) if args.skills_dir else default_skills_dir(workspace_root())
    skills = SkillRegistry(skills_dir)
    toolbox = ToolBox(skills)

    emit = (lambda _e: None) if args.json else make_printer()
    try:
        traj = run_agent(args.question, toolbox, max_steps=args.max_steps,
                         emit=emit, model=args.model)
    except Exception as e:
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 指向的地址在当前网络下能不能访问；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传。")
            return 3
        raise

    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
