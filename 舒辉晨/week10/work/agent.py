#!/usr/bin/env python3
"""健康咨询联网 Agent。

基于症状描述，联网检索权威医学资料，输出：
  紧急程度与就医建议 → 可能原因与鉴别 → 需补充的信息 → 照护与就医准备
  → 治疗方向 → 用药指导（科普） → 危险信号 → 参考来源 → 免责声明

用法：
  python agent.py "喉咙痛、发烧38.5℃，咳嗽有黄痰两天了"
  python agent.py                                    # 多轮对话
  python agent.py "..." --no-llm                     # 无大模型：检索摘要模式
  python agent.py "..." -o reports/case.md           # 指定报告输出路径
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

WORK_DIR = Path(__file__).resolve().parent
if str(WORK_DIR) not in sys.path:
    sys.path.insert(0, str(WORK_DIR))

import prompts  # noqa: E402
import triage as triage_mod  # noqa: E402
from config import get_llm_config  # noqa: E402
from llm import LLMClient, LLMError  # noqa: E402
from offline import offline_report  # noqa: E402
from web_search import search as web_search  # noqa: E402
from webpage import fetch_page  # noqa: E402

console = Console()

# ---------------------------------------------------------------------------
# 工具定义（给模型看的 schema；描述里写明「什么时候用、怎么用」）
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索网页。返回标题、URL、摘要和来源域名（结果已按医学权威站点加权）。"
                "症状相关的问题应至少搜索 3 次：可能原因/鉴别、治疗原则、用药与注意事项；"
                "可用 site: 限定权威站点，如 'site:msdmanuals.cn 急性咽炎'、'site:who.int 高血压'、"
                "'site:nhs.uk sore throat'。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，中英文均可；支持 site: 语法，长度不超过 100 字",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "返回条数，1-8，默认 6",
                        "default": 6,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "抓取指定 URL 的网页并抽取正文文本。用于核对搜索结果原文，不要只看摘要就下结论。"
                "对最有价值的 2-4 个来源调用本工具；页面很长时用 focus 传入关注关键词（如 '用药 禁忌 不良反应'），"
                "工具会优先返回相关段落。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "要抓取的网页地址（http/https）"},
                    "focus": {
                        "type": "string",
                        "description": "可选：希望在正文中重点查看的关键词，空格分隔",
                    },
                },
                "required": ["url"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 来源记录与工具执行
# ---------------------------------------------------------------------------
class SourceLedger:
    """按出现顺序记录本次对话检索到的所有来源（URL 去重）。"""

    def __init__(self) -> None:
        self._data: dict[str, dict] = {}

    def add(self, url: str, title: str = "") -> None:
        url = (url or "").strip()
        if not url:
            return
        if url not in self._data:
            self._data[url] = {"url": url, "title": (title or "").strip()}
        elif title and not self._data[url]["title"]:
            self._data[url]["title"] = title.strip()

    def items(self) -> list[dict]:
        return list(self._data.values())

    def __len__(self) -> int:
        return len(self._data)


def run_tool(
    name: str,
    args: dict,
    *,
    searcher=web_search,
    fetcher=fetch_page,
    ledger: SourceLedger | None = None,
) -> dict:
    """执行一次工具调用，返回可 JSON 序列化的结果字典。"""
    if name == "web_search":
        query = str(args.get("query") or "").strip()
        if not query:
            return {"ok": False, "error": "query 不能为空"}
        try:
            max_results = int(args.get("max_results") or 6)
        except (TypeError, ValueError):
            max_results = 6
        max_results = max(1, min(max_results, 8))
        result = searcher(query, max_results=max_results)
        if ledger is not None:
            for item in result.get("results", []):
                ledger.add(item.get("url", ""), item.get("title", ""))
        return result

    if name == "fetch_page":
        url = str(args.get("url") or "").strip()
        if not url:
            return {"ok": False, "error": "url 不能为空"}
        focus = str(args.get("focus") or "")
        result = fetcher(url, focus=focus, max_chars=5000)
        if ledger is not None and result.get("ok"):
            ledger.add(result.get("url") or url, result.get("title", ""))
        return result

    return {"ok": False, "error": f"未知工具：{name}"}


# ---------------------------------------------------------------------------
# 报告组装（确定性后处理：分级横幅、来源兜底、免责声明兜底）
# ---------------------------------------------------------------------------
def compose_report(final_markdown: str, triage: triage_mod.TriageResult, ledger: SourceLedger) -> str:
    body = (final_markdown or "").strip()
    banner = triage_mod.banner_markdown(triage)
    if "规则预检" not in body[:300]:
        body = banner + "\n\n" + body

    if "http" not in body and len(ledger):
        heading = "## 附：本次检索到的来源" if "参考来源" in body else "## 参考来源"
        lines = [heading, ""]
        for i, src in enumerate(ledger.items()[:10], 1):
            lines.append(f"[{i}] {src['title'] or src['url']} - {src['url']}")
        body += "\n\n" + "\n".join(lines)

    if "免责声明" not in body and "不能替代" not in body:
        body += "\n\n" + prompts.DISCLAIMER_MD

    return body.strip() + "\n"


def _merge_usage(total: dict, usage: dict | None) -> None:
    if not isinstance(usage, dict):
        return
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value


# ---------------------------------------------------------------------------
# Agent 主循环
# ---------------------------------------------------------------------------
def run_agent_turn(
    question: str,
    *,
    client: LLMClient,
    history: list[dict] | None = None,
    searcher=web_search,
    fetcher=fetch_page,
    max_steps: int = 12,
    temperature: float = 0.3,
    verbose: bool = True,
    triage_result: triage_mod.TriageResult | None = None,
    logger: Console | None = None,
) -> dict:
    """执行一轮咨询：模型 + 工具循环，返回最终报告及过程信息。

    searcher / fetcher 可注入，便于测试与替换数据源。
    """
    log = logger or console
    history = list(history or [])
    triage = triage_result or triage_mod.triage_symptoms(question)
    ledger = SourceLedger()
    messages: list[dict] = (
        [{"role": "system", "content": prompts.build_system_prompt(triage)}]
        + history
        + [{"role": "user", "content": question}]
    )

    usage: dict = {}
    trace: list[dict] = []
    final = ""
    steps_used = 0

    for step in range(1, max(1, max_steps) + 1):
        steps_used = step
        message = client.chat(messages, tools=TOOLS, temperature=temperature)
        _merge_usage(usage, message.get("_usage"))
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            final = (message.get("content") or "").strip()
            break

        messages.append(
            {
                "role": "assistant",
                "content": message.get("content") or "",
                "tool_calls": tool_calls,
            }
        )
        for call in tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name") or ""
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("参数必须是 JSON 对象")
            except Exception as exc:  # noqa: BLE001 - 参数错误交给模型修正
                args = {}
                result = {"ok": False, "error": f"工具参数不是合法 JSON：{exc}"}
            else:
                if verbose:
                    _print_tool_start(step, name, args, log)
                result = run_tool(name, args, searcher=searcher, fetcher=fetcher, ledger=ledger)
                if verbose:
                    _print_tool_result(name, result, log)

            trace.append(
                {
                    "step": step,
                    "tool": name,
                    "args": args,
                    "ok": bool(result.get("ok")),
                    "error": None if result.get("ok") else result.get("error"),
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or f"call_{step}",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    if not final:
        # 步数耗尽（或模型空回复）：关闭工具，强制基于已有资料收尾
        messages.append({"role": "user", "content": prompts.FINALIZE_INSTRUCTION})
        message = client.chat(messages, tools=None, temperature=temperature)
        _merge_usage(usage, message.get("_usage"))
        final = (message.get("content") or "").strip()
        if not final:
            final = "（模型未返回内容，请稍后重试；也可使用 `--no-llm` 直接查看检索到的资料摘录。）"

    report = compose_report(final, triage, ledger)
    return {
        "final_markdown": report,
        "final_text": final,
        "triage": triage,
        "sources": ledger.items(),
        "steps": steps_used,
        "trace": trace,
        "usage": usage,
    }


# ---------------------------------------------------------------------------
# 终端展示
# ---------------------------------------------------------------------------
def _print_tool_start(step: int, name: str, args: dict, log: Console) -> None:
    if name == "web_search":
        detail = f'搜索："{args.get("query", "")}"'
    elif name == "fetch_page":
        url = str(args.get("url", ""))
        detail = f"读取：{url[:88]}" + (f'（focus={args.get("focus")}）' if args.get("focus") else "")
    else:
        detail = json.dumps(args, ensure_ascii=False)[:100]
    log.print(f"[dim]步骤 {step}[/dim] [bold cyan]→ {name}[/bold cyan] [dim]{detail}[/dim]")


def _print_tool_result(name: str, result: dict, log: Console) -> None:
    if not result.get("ok"):
        log.print(f"  [red]✗ 失败[/red]：{result.get('error', '未知错误')}")
        return
    if name == "web_search":
        items = result.get("results", [])
        preview = "；".join(f"{i}. {it.get('title', '')[:26]}（{it.get('domain', '')}）" for i, it in enumerate(items[:3], 1))
        log.print(f"  [green]✓[/green] {result.get('engine', '')} 返回 {len(items)} 条：{preview}")
    elif name == "fetch_page":
        log.print(
            f"  [green]✓[/green] 已读取正文 {result.get('chars', 0)} 字"
            f"（原页 {result.get('page_chars', 0)} 字）｜{str(result.get('title', ''))[:36]}"
        )
    else:
        log.print("  [green]✓[/green] 完成")


def show_triage_alert(triage: triage_mod.TriageResult) -> None:
    if triage.level == "emergency":
        console.print(
            Panel.fit(
                "[bold white]🚨 规则预检：命中危险信号，建议立即拨打 120 或前往医院急诊[/bold white]\n"
                + "\n".join(f"• {m}" for m in triage.matched)
                + ("\n" + "\n".join(f"• {t}" for t in triage.tips) if triage.tips else ""),
                title="紧急提示",
                border_style="red",
            )
        )
    elif triage.level == "urgent":
        console.print(
            Panel.fit(
                "[bold]⚠️ 规则预检：建议今天或 24 小时内就医[/bold]\n"
                + "\n".join(f"• {m}" for m in triage.matched)
                + ("\n" + "\n".join(f"• {t}" for t in triage.tips) if triage.tips else ""),
                title="就医提示",
                border_style="yellow",
            )
        )
    elif triage.level == "routine":
        console.print("[green]🟢 规则预检：未命中急症危险信号，可先对症照护并观察[/green]")


# ---------------------------------------------------------------------------
# 保存报告
# ---------------------------------------------------------------------------
def _build_report_file(markdown: str, question: str, meta: dict) -> str:
    header = [
        "# 健康咨询报告",
        "",
        f"- 生成时间：{meta.get('time', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}",
        f"- 症状描述：{question.strip()}",
        f"- 分析模式：{meta.get('mode', '')}",
        f"- 规则预检：{meta.get('triage', '')}",
    ]
    if meta.get("sources") is not None:
        header.append(f"- 检索来源数：{meta.get('sources')}")
    if meta.get("tokens"):
        header.append(f"- Token 用量：{meta.get('tokens')}")
    header += ["", "---", "", ""]
    return "\n".join(header) + markdown.strip() + "\n"


def save_report(
    markdown: str,
    question: str,
    meta: dict,
    output: Path | None = None,
    *,
    append: bool = False,
) -> Path:
    if output is None:
        out_dir = WORK_DIR / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = out_dir / f"report_{stamp}.md"
    else:
        output = Path(output)
        if not output.is_absolute():
            output = Path.cwd() / output
        output.parent.mkdir(parents=True, exist_ok=True)

    content = _build_report_file(markdown, question, meta)
    if append and output.exists():
        with output.open("a", encoding="utf-8") as fh:
            fh.write("\n" + "=" * 60 + "\n\n" + content)
    else:
        output.write_text(content, encoding="utf-8")
    return output


def _usage_text(usage: dict) -> str:
    if usage.get("total_tokens"):
        return (
            f"{usage.get('total_tokens', 0)} "
            f"(prompt {usage.get('prompt_tokens', 0)} / completion {usage.get('completion_tokens', 0)})"
        )
    return ""


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------
def _no_key_panel() -> Panel:
    return Panel(
        "[bold]未检测到模型 API Key[/bold]（需要 LLM_API_KEY，也接受 OPENAI_API_KEY / DEEPSEEK_API_KEY）\n\n"
        "[bold cyan]方式一[/bold cyan]：先体验离线检索摘要（无需 Key）：\n"
        '  python agent.py "喉咙痛、发烧38.5℃，咳嗽有黄痰" --no-llm\n\n'
        "[bold cyan]方式二[/bold cyan]：配置大模型后使用完整 Agent：\n"
        '  PowerShell:  $env:LLM_API_KEY="sk-xxxx"\n'
        '               $env:LLM_BASE_URL="https://api.deepseek.com/v1"\n'
        '               $env:LLM_MODEL="deepseek-chat"\n'
        "  或复制 .env.example 为 .env 并填入 Key",
        title="配置提示",
        border_style="yellow",
    )


def _run_offline(question: str, args, output: Path | None) -> int:
    with console.status("正在联网检索并抓取网页（离线模式）…", spinner="dots"):
        result = offline_report(question)
    show_triage_alert(result["triage"])
    console.print()
    console.print(Markdown(result["markdown"]))
    console.print(
        f"[dim]检索关键词 {len(result['queries'])} 组 · 来源 {len(result['sources'])} 个 · "
        f"抓取正文 {result['fetched']} 篇[/dim]"
    )
    if output is not None or not args.no_save:
        meta = {
            "mode": f"offline（无大模型）",
            "triage": f"{result['triage'].level}（{result['triage'].level_cn}）",
            "sources": len(result["sources"]),
        }
        path = save_report(result["markdown"], question, meta, output)
        console.print(f"[dim]报告已保存：{path}[/dim]")
    return 0


def _run_llm_once(question: str, client: LLMClient, args, output: Path | None) -> int:
    console.rule("[bold]健康咨询 · 联网检索中[/bold]")
    try:
        result = run_agent_turn(
            question,
            client=client,
            max_steps=args.max_steps,
            temperature=args.temperature,
            verbose=not args.quiet,
        )
    except LLMError as exc:
        console.print(f"[red]模型调用失败：[/red]{exc}")
        return 3
    except KeyboardInterrupt:
        console.print("\n[yellow]已中断。[/yellow]")
        return 130

    console.print()
    console.rule("[bold]分析报告[/bold]")
    show_triage_alert(result["triage"])
    console.print()
    console.print(Markdown(result["final_markdown"]))
    tokens = _usage_text(result.get("usage", {}))
    footer = f"步骤 {result['steps']} · 工具调用 {len(result['trace'])} 次 · 来源 {len(result['sources'])} 个"
    if tokens:
        footer += f" · tokens {tokens}"
    console.print(f"[dim]{footer}[/dim]")

    if output is not None or not args.no_save:
        meta = {
            "mode": f"大模型综合（{client.config.model}）",
            "triage": f"{result['triage'].level}（{result['triage'].level_cn}）",
            "sources": len(result["sources"]),
            "tokens": tokens,
        }
        path = save_report(result["final_markdown"], question, meta, output)
        console.print(f"[dim]报告已保存：{path}[/dim]")
    return 0


def _run_interactive(client: LLMClient, args, output: Path | None) -> int:
    console.print(
        Panel(
            "请描述你的症状（如：喉咙痛、发烧 38.5℃、咳嗽有黄痰两天了）。\n"
            "信息越具体，分析越有针对性：年龄、持续时间、体温、伴随症状、既往病史、正在用的药、是否怀孕/哺乳等。\n\n"
            "输入 /exit 退出 · /clear 开始新的咨询",
            title="健康咨询 · 多轮对话",
            border_style="cyan",
        )
    )
    history: list[dict] = []
    while True:
        try:
            line = console.input("[bold cyan]你 > [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        lowered = line.lower()
        if lowered in {"/exit", "exit", "quit", "/quit"}:
            break
        if lowered in {"/clear", "/reset"}:
            history.clear()
            console.print("[dim]已清空对话历史。[/dim]\n")
            continue

        try:
            result = run_agent_turn(
                line,
                client=client,
                history=history,
                max_steps=args.max_steps,
                temperature=args.temperature,
                verbose=not args.quiet,
            )
        except LLMError as exc:
            console.print(f"[red]模型调用失败：[/red]{exc}\n")
            continue
        except KeyboardInterrupt:
            console.print("\n[yellow]已中断本轮。[/yellow]\n")
            continue

        show_triage_alert(result["triage"])
        console.print()
        console.print(Markdown(result["final_markdown"]))
        tokens = _usage_text(result.get("usage", {}))
        footer = f"步骤 {result['steps']} · 工具调用 {len(result['trace'])} 次 · 来源 {len(result['sources'])} 个"
        if tokens:
            footer += f" · tokens {tokens}"
        console.print(f"[dim]{footer}[/dim]\n")

        history.extend(
            [
                {"role": "user", "content": line},
                {"role": "assistant", "content": result["final_markdown"]},
            ]
        )
        history = history[-12:]

        if output is not None:
            meta = {
                "mode": f"大模型综合（{client.config.model}）",
                "triage": f"{result['triage'].level}（{result['triage'].level_cn}）",
                "sources": len(result["sources"]),
                "tokens": tokens,
            }
            path = save_report(result["final_markdown"], line, meta, output, append=True)
            console.print(f"[dim]本轮报告已追加：{path}[/dim]\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent.py",
        description="健康咨询联网 Agent：症状分析 · 就医分级 · 治疗方向 · 用药科普（不能替代医生面诊）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            '  python agent.py "喉咙痛、发烧38.5℃，咳嗽有黄痰两天了"\n'
            "  python agent.py                              # 多轮对话\n"
            '  python agent.py "最近总是头晕乏力" --no-llm   # 无大模型，输出检索摘要\n'
            '  python agent.py "孩子发烧39度，精神差" -o reports/case.md\n'
        ),
    )
    parser.add_argument("question", nargs="*", help="症状描述；不提供则进入多轮对话")
    parser.add_argument("--no-llm", action="store_true", help="不调用大模型：联网检索并输出网页原文摘录")
    parser.add_argument("--max-steps", type=int, default=12, help="单轮最大模型步数（默认 12）")
    parser.add_argument("--model", default="", help="覆盖 LLM_MODEL")
    parser.add_argument("--temperature", type=float, default=0.3, help="采样温度（默认 0.3）")
    parser.add_argument("-o", "--output", default="", help="报告保存路径（Markdown）")
    parser.add_argument("--no-save", action="store_true", help="不自动保存报告")
    parser.add_argument("--quiet", action="store_true", help="不打印工具调用过程")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    question = " ".join(args.question).strip()
    output = Path(args.output).expanduser() if args.output else None

    if args.max_steps < 1:
        args.max_steps = 1

    if args.no_llm:
        if not question:
            console.print("[yellow]离线模式请直接在命令行提供症状描述。[/yellow]")
            return 2
        return _run_offline(question, args, output)

    config = get_llm_config()
    if config is None:
        console.print(_no_key_panel())
        if question:
            console.print("\n[dim]已自动改用离线检索摘要为你展示资料：[/dim]\n")
            return _run_offline(question, args, output)
        return 2

    if args.model:
        config = replace(config, model=args.model)
    client = LLMClient(config)

    if question:
        return _run_llm_once(question, client, args, output)
    return _run_interactive(client, args, output)


if __name__ == "__main__":
    raise SystemExit(main())
