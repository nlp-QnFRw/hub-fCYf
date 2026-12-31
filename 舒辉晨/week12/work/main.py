"""命令行入口：python main.py "你的问题"

常用：
  python main.py --list-skills / --list-agents      # 只看技能索引 / 子代理索引，不调模型
  python main.py "帮我看看 data/sales_2026q1.csv 的数据质量"   # 主代理（可派发子代理）
  python main.py "海康威视 2024 年总资产是多少？" --show-context
  python main.py --team "对比两家公司 2024 年的营业收入"        # 投研六角色团队（离线确定性）
  python main.py --team --live "对比两家公司 2024 年的营业收入"  # 团队真模型模式（子代理派发）
  python main.py --samples                          # 列出团队示例问题
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import (  # noqa: E402
    AgentLoop, AgentRegistry, ContextManager, DEFAULT_MODEL, MAX_STEPS, NUM_CTX, OllamaClient,
    OllamaError, SkillRegistry, SubagentDispatcher, build_default_tools, build_research_tools, est_tokens,
)
from harness.config import OLLAMA_HOST, SKILLS_DIR  # noqa: E402
from harness.research.team import (  # noqa: E402
    DEFAULT_QUESTION, SAMPLE_QUESTIONS, print_record, run_team,
)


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


def cmd_list_agents(agents: AgentRegistry, all_tools) -> int:
    if not agents.names():
        print("（agents/ 下没有子代理）")
        return 0
    print(agents.index_block())
    print("\n各子代理规格（白名单工具 / 步数上限 / 正文体量）：")
    for name, spec in agents.agents.items():
        missing = all_tools.missing(spec.tools)
        flag = f"  ⚠ 缺工具 {missing}" if missing else ""
        print(f"  {name:<16} tools={','.join(spec.tools) or '（无）':<48}"
              f" max_steps={spec.max_steps}  正文 {len(spec.body):>4} 字符 ≈ {spec.body_tokens} tokens{flag}")
    print(f"\n子代理索引 ≈ {est_tokens(agents.index_block())} tokens")
    return 0


def cmd_samples() -> int:
    for i, s in enumerate(SAMPLE_QUESTIONS, 1):
        print(f"{i}. [{s['expect']:<6}] {s['label']}：{s['question']}")
    return 0


def make_on_context(show_context: bool):
    def on_context(step: int, messages: list[dict], report: dict) -> None:
        print(
            f"[第{step}轮] 组装 {report['total']:,} tokens"
            f"（system {report['system']} / 技能索引 {report['skill_index']} / 子代理索引 {report['agent_index']}"
            f" / 工具 {report['tools']} / 历史 {report['history']} / 注入 {report['pinned']}）"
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


def make_client(args) -> OllamaClient:
    client = OllamaClient(model=args.model, host=args.host, num_ctx=args.budget, think=args.think)
    client.ensure_model()
    return client


def run_team_cli(args) -> int:
    client = None
    if args.live:
        try:
            client = make_client(args)
        except OllamaError as exc:
            print(f"\n[错误] {exc}")
            return 2

    if args.all_samples:
        rows = []
        for s in SAMPLE_QUESTIONS:
            try:
                rec = run_team(s["question"], live=args.live, client=client, budget=args.budget,
                               echo=lambda *a, **k: None, write_log=False)
            except (OllamaError, RuntimeError) as exc:
                print(f"{s['label']}：运行失败 {exc}")
                continue
            final = rec["final"]
            first = (final["draft"].strip().splitlines() or [""])[0][:56]
            verdict = "通过" if final["review"].get("passed") else "未通过"
            rows.append((s, rec, verdict, first))
        for s, rec, verdict, first in rows:
            print(f"{s['label']:<14} 预期 {s['expect']:<6} 步骤 {len(rec['updates']):>2} "
                  f"退回 {rec['final']['loop_count']} 审查 {verdict} | {first}")
        return 0

    question = " ".join(args.query).strip() or DEFAULT_QUESTION
    try:
        record = run_team(question, live=args.live, client=client, budget=args.budget)
    except (OllamaError, RuntimeError) as exc:
        print(f"\n[错误] {exc}")
        return 2
    print_record(record)
    print("\n记录已写入 outputs/team_run.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本地 Ollama Agent harness（技能/子代理索引常驻 + 工具循环 + 可派发子代理）")
    ap.add_argument("query", nargs="*", help="要问的问题")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Ollama 模型名，默认 {DEFAULT_MODEL}")
    ap.add_argument("--host", default=OLLAMA_HOST, help=f"Ollama 地址，默认 {OLLAMA_HOST}")
    ap.add_argument("--think", action="store_true", help="打开模型思考模式（更慢，多步任务更稳）")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    ap.add_argument("--budget", type=int, default=NUM_CTX, help=f"窗口预算 num_ctx，默认 {NUM_CTX}")
    ap.add_argument("--auto-skill", action="store_true", help="规则命中 trigger 时由 harness 直接注入技能正文")
    ap.add_argument("--show-context", action="store_true", help="每次请求前打印完整消息清单")
    ap.add_argument("--list-skills", action="store_true", help="只看技能索引，不调模型")
    ap.add_argument("--list-agents", action="store_true", help="只看子代理索引与规格，不调模型")
    ap.add_argument("--team", action="store_true", help="跑投研六角色团队流程（默认离线；加 --live 用真模型派发子代理）")
    ap.add_argument("--live", action="store_true", help="配合 --team：三个模型角色用子代理派发（需要 Ollama）")
    ap.add_argument("--samples", action="store_true", help="列出团队示例问题")
    ap.add_argument("--all-samples", action="store_true", help="配合 --team：跑全部 7 个示例并打印一行结果")
    args = ap.parse_args(argv)

    skills = SkillRegistry(SKILLS_DIR)
    agents = AgentRegistry()

    if args.list_skills:
        return cmd_list_skills(skills)
    if args.samples:
        return cmd_samples()

    base_tools = build_default_tools(skills)                 # 6 个基础工具
    research_tools = build_research_tools()                  # 5 个投研工具（只给子代理）
    sub_tools = build_default_tools(skills)
    sub_tools.update(research_tools)                         # 子代理可用的全部工具（按角色白名单裁）
    if args.list_agents:
        return cmd_list_agents(agents, sub_tools)

    if args.team:
        return run_team_cli(args)

    if not args.query:
        ap.error("请给出问题，例如：python main.py \"帮我看看 data/sales_2026q1.csv 的数据质量\"（或加 --team 跑投研团队）")

    # 主代理工具 = 6 个基础工具 + dispatch_subagent；投研数据工具只通过子代理使用
    main_tools = build_default_tools(skills, agents=agents)
    missing_agent_tools = []
    for spec in agents.agents.values():
        missing_agent_tools += [f"{spec.name}:{m}" for m in sub_tools.missing(spec.tools)]
    if missing_agent_tools:
        print(f"[错误] 子代理配置了不存在的工具：{', '.join(missing_agent_tools)}")
        return 2

    ctx = ContextManager(skills, budget=args.budget)
    ctx.set_agent_index(agents.index_block())
    ctx.set_tool_tokens(main_tools.schema_tokens(), main_tools.names())
    _, base_report = ctx.build()
    print(
        f"模型 {args.model} @ {args.host}｜技能 {len(skills.names())} 个｜子代理 {len(agents.names())} 个"
        f"｜工具 {len(main_tools.names())} 个\n"
        f"固定开销 {base_report['total']:,} tokens（system {base_report['system']} + 技能索引 {base_report['skill_index']}"
        f" + 子代理索引 {base_report['agent_index']} + 工具 schema {base_report['tools']}）"
        f"｜预算 {args.budget:,}（{base_report['pct']}%）",
        flush=True,
    )

    try:
        client = make_client(args)
    except OllamaError as exc:
        print(f"\n[错误] {exc}")
        return 2

    dispatcher = SubagentDispatcher(
        client, sub_tools, agents, skills=skills, budget=args.budget,
        max_depth=1, depth=0, echo=print,
    )
    loop = AgentLoop(
        client, ctx, main_tools, skills,
        max_steps=args.max_steps,
        on_context=make_on_context(args.show_context),
        dispatcher=dispatcher,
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
