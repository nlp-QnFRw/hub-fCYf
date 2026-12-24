"""命令行入口：python main.py "你的问题"

常用：
  python main.py --list-skills
  python main.py "帮我看看 data/sales_2026q1.csv 的数据质量"
  python main.py "把下面这些事整理成周报：…" --auto-skill
  python main.py "…" --show-context          # 每次请求前打印这一轮发了什么
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import (  # noqa: E402
    AgentLoop, ContextManager, DEFAULT_MODEL, MAX_STEPS, NUM_CTX, OllamaClient, OllamaError,
    SkillRegistry, build_default_tools, est_tokens,
)
from harness.config import OLLAMA_HOST, SKILLS_DIR  # noqa: E402


def cmd_list_skills(skills: SkillRegistry) -> int:
    if not skills.names():
        print(f"（{SKILLS_DIR} 下没有技能）")
        return 0
    print(skills.index_block())
    print("\n各技能正文体量（按需加载，不常驻）：")
    for name, sk in skills.skills.items():
        print(f"  {name:<20} {len(sk.body):>5} 字符 ≈ {sk.body_tokens:>4} tokens  triggers={sk.triggers}")
    print(f"\n索引合计 ≈ {est_tokens(skills.index_block())} tokens")
    return 0


def make_on_context(show_context: bool):
    def on_context(step: int, messages: list[dict], report: dict) -> None:
        print(
            f"[第{step}轮] 组装 {report['total']:,} tokens"
            f"（system {report['system']} / 技能索引 {report['skill_index']} / 工具 {report['tools']}"
            f" / 历史 {report['history']} / 注入 {report['pinned']}）"
            f" 预算 {report['budget']:,} → {report['pct']}%"
            + (f"  裁剪掉 {report['dropped_rounds']} 轮" if report["dropped_rounds"] else ""),
            flush=True,
        )
        if show_context:
            for m in messages:
                preview = (m.get("content") or "").replace("\n", " ")[:60]
                extra = f" tool_calls={[c['function']['name'] for c in m['tool_calls']]}" if m.get("tool_calls") else ""
                print(f"    {m['role']:<9} {est_tokens(m.get('content') or ''):>5} tok  {preview}{extra}")
    return on_context


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本地 Ollama Agent harness（技能索引常驻 + 正文按需 + 工具循环）")
    ap.add_argument("query", nargs="*", help="要问的问题")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama 模型名，默认 {DEFAULT_MODEL}")
    ap.add_argument("--host", default=OLLAMA_HOST, help=f"Ollama 地址，默认 {OLLAMA_HOST}")
    ap.add_argument("--think", action="store_true", help="打开模型思考模式（更慢，多步任务更稳）")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--budget", type=int, default=NUM_CTX, help=f"窗口预算 num_ctx，默认 {NUM_CTX}")
    ap.add_argument("--auto-skill", action="store_true", help="规则命中 trigger 时由 harness 直接注入技能正文")
    ap.add_argument("--show-context", action="store_true", help="每次请求前打印完整消息清单")
    ap.add_argument("--list-skills", action="store_true", help="只看技能索引，不调模型")
    args = ap.parse_args(argv)

    skills = SkillRegistry(SKILLS_DIR)
    if args.list_skills:
        return cmd_list_skills(skills)
    if not args.query:
        ap.error("请给出问题，例如：python main.py \"帮我看看 data/sales_2026q1.csv 的数据质量\"")

    tools = build_default_tools(skills)
    ctx = ContextManager(skills, budget=args.budget)
    ctx.set_tool_tokens(tools.schema_tokens(), tools.names())
    _, base_report = ctx.build()
    fixed_total = base_report["total"]
    print(
        f"模型 {args.model} @ {args.host}｜技能 {len(skills.names())} 个｜工具 {len(tools.names())} 个\n"
        f"固定开销 {fixed_total:,} tokens（system {base_report['system']} + 技能索引 {base_report['skill_index']}"
        f" + 工具 schema {base_report['tools']}）｜预算 {args.budget:,}（{base_report['pct']}%）",
        flush=True,
    )

    client = OllamaClient(model=args.model, host=args.host, num_ctx=args.budget, think=args.think)
    try:
        client.ensure_model()
    except OllamaError as exc:
        print(f"\n[错误] {exc}")
        return 2

    loop = AgentLoop(
        client, ctx, tools, skills,
        max_steps=args.max_steps,
        on_context=make_on_context(args.show_context),
    )
    try:
        result = loop.run(" ".join(args.query), auto_skill=args.auto_skill)
    except OllamaError as exc:
        print(f"\n[错误] {exc}")
        return 2

    print(f"\n[回答]\n{result['answer']}")
    last = result["last_report"] or {}
    print(
        f"\n[统计] {result['steps']} 步 / 工具调用 {result['tool_calls']} 次 / {result['elapsed_ms'] / 1000:.1f}s"
        f" / 末轮估算 {last.get('total', 0):,} tokens（{last.get('pct', 0)}%）"
        + (f"\n[轨迹] {result['trace_path']}" if result["trace_path"] else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
