"""命令行入口：和 Web 共用同一个 Harness，便于排障和作业演示。

示例：
    python main.py --once "今天有什么新闻？"
    python main.py --news                       # 一键生成当天每日新闻简报（存 outputs/news/<date>.md）
    python main.py --news --once "今天 AI 圈有什么大事？"
    python main.py                              # 交互式对话
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any

import config
from harness import EventLog, Harness
from runtime import build_components


_TZ_SHANGHAI = timezone(timedelta(hours=8))
_DEFAULT_NEWS_QUERY = "请生成今天的每日新闻简报（今天有什么新闻？）"


def make_printer() -> Any:
    def emit(event_type: str, data: dict[str, Any]) -> None:
        if event_type == "skill.index":
            names = data.get("names") or []
            print(
                f"[技能] 索引常驻：{data.get('count', 0)} 个技能（{data.get('chars', 0)} 字）"
                f"：{', '.join(names) if names else '无'}"
            )
        elif event_type == "skill.match":
            hits = data.get("hits") or []
            if hits:
                for hit in hits:
                    matched = "、".join(hit.get("matched") or [])
                    print(f"[技能] 规则命中：{hit.get('name')}（命中 {hit.get('score')} 个触发词：{matched}）")
            else:
                print("[技能] 未命中触发词；由模型按索引决定是否调用 load_skill")
        elif event_type == "skill.load":
            source = "规则命中自动注入" if data.get("source") == "rule" else "模型调用 load_skill"
            print(f"[技能] 加载正文：{data.get('name')}（{source}，{data.get('chars', 0)} 字）")
        elif event_type == "llm.request":
            search = "开" if data.get("web_search") else "关"
            skills = "、".join(data.get("skills") or []) or "无"
            print(
                f"\n[第 {data.get('round')} 轮] 请求模型"
                f"（{data.get('message_count')} 条消息，工具: {data.get('tools')}，内置联网: {search}，"
                f"已加载技能: {skills}，system {data.get('system_chars', 0)} 字）"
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
            args_text = json.dumps(data.get("arguments"), ensure_ascii=False)
            if len(args_text) > 600:
                args_text = args_text[:600] + "…"
            print(f"  -> 调用 {data.get('name')}({args_text})")
        elif event_type == "tool.result":
            content = str(data.get("content", ""))
            preview = content if len(content) <= 500 else content[:500] + "…"
            status = "成功" if data.get("ok") else "失败"
            meta = data.get("metadata") or {}
            extra = ""
            if isinstance(meta, dict) and meta.get("duration_ms") is not None:
                extra = f"（{meta.get('duration_ms')} ms，{meta.get('stdout_chars', 0)} 字）"
            print(f"  <- 工具{status}{extra}: {preview}")
        elif event_type == "assistant.message":
            skills = "、".join(data.get("skills") or []) or "无"
            print(f"[完成] 共 {data.get('rounds')} 轮，{data.get('tool_calls')} 次工具调用；技能: {skills}")

    return emit


def _resolve_path(value: str | None) -> Path | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = config.PROJECT_ROOT / path
    return path.resolve()


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")


def run_once(
    harness: Harness,
    query: str,
    *,
    trace_out: Path | None = None,
    answer_out: Path | None = None,
) -> str:
    event_log = EventLog()
    run_id = "cli-run"
    printer = make_printer()

    def combined(event_type: str, data: dict[str, Any]) -> None:
        event_log.append(event_type, run_id, data)
        printer(event_type, data)

    answer = harness.run(query, emit=combined, run_id=run_id)
    print("\n助手:\n" + answer)

    if answer_out is not None:
        _write_text(answer_out, answer)
        print(f"\n[已保存简报] {answer_out}")
    if trace_out is not None:
        trace = {
            "run_id": run_id,
            "query": query,
            "model": getattr(harness.llm, "model", ""),
            "answer_chars": len(answer),
            "rounds": harness.last_rounds,
            "tool_calls": harness.last_tool_calls,
            "skills": list(harness.last_skills_loaded),
            "events": [event.to_dict() for event in event_log.all()],
        }
        trace_out.parent.mkdir(parents=True, exist_ok=True)
        trace_out.write_text(json.dumps(trace, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[已保存轨迹] {trace_out}（{len(event_log)} 条事件）")
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Harness 命令行入口（技能 + 每日新闻）")
    parser.add_argument("--model", default=None, help="覆盖 ARK_MODEL")
    parser.add_argument("--once", default=None, help="只问一个问题后退出")
    parser.add_argument(
        "--news",
        action="store_true",
        help="生成当天的每日新闻简报；默认保存到 outputs/news/<date>.md 与 outputs/logs/live-daily-news-<date>.json",
    )
    parser.add_argument("--save-answer", default=None, help="把最终回答保存到指定文件（相对项目根）")
    parser.add_argument("--trace-out", default=None, help="把完整事件轨迹保存为 JSON（相对项目根）")
    parser.add_argument("--max-rounds", type=int, default=config.MAX_ROUNDS, help="最大模型轮次")
    parser.add_argument(
        "--no-skill",
        action="store_true",
        help="消融基线：不注册技能工具、不注入技能索引，只保留 web_search（与带技能运行对比用）",
    )
    args = parser.parse_args()

    spec = build_components(args.model, enable_skills=not args.no_skill)
    harness = Harness(
        spec.llm,
        spec.registry,
        system_prompt=spec.system_prompt,
        max_rounds=args.max_rounds,
        skill_registry=spec.skill_registry,
        skill_auto_load=True,
        skill_auto_load_max=config.SKILL_AUTO_LOAD_MAX,
    )

    today = datetime.now(_TZ_SHANGHAI)
    date_str = today.strftime("%Y-%m-%d")
    skills = spec.skill_registry.list_skills() if spec.skill_registry is not None else []
    skill_summary = (
        "、".join(f"{skill.name}（{skill.description[:36]}）" for skill in skills) if skills else "无"
    )
    print(
        f"[Mini Harness] 模式: {spec.mode}；模型: {getattr(spec.llm, 'model', '?')}；"
        f"本地工具: {spec.registry.list_tools()}"
    )
    index_chars = len(spec.skill_registry.index_block()) if spec.skill_registry is not None else 0
    print(f"[Mini Harness] 技能索引: {skill_summary}（索引 {index_chars} 字）")
    print(f"[Mini Harness] API Key 来源: {config.API_KEY_SOURCE or '未知'}；"
          f"搜索 Key 来源: {config.DEEPSEEK_KEY_SOURCE or '未知'}")
    for warning in spec.warnings:
        print(f"[提示] {warning}")

    trace_out = _resolve_path(args.trace_out)
    answer_out = _resolve_path(args.save_answer)

    if args.news:
        query = args.once or _DEFAULT_NEWS_QUERY
        if trace_out is None:
            trace_out = config.LOGS_DIR / f"live-daily-news-{date_str}.json"
        if answer_out is None:
            answer_out = config.NEWS_DIR / f"{date_str}.md"
        run_once(harness, query, trace_out=trace_out, answer_out=answer_out)
        return

    if args.once is not None:
        run_once(harness, args.once, trace_out=trace_out, answer_out=answer_out)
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
