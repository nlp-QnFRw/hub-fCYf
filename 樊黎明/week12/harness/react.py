"""
ReAct 主循环。

三种接入方式（Function Call / CLI / MCP）共用这一个循环，差别只在 ToolProvider：
  - 循环负责「问模型 → 解析动作 → 执行 → 回填观察 → 再问」；
  - Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。

这是本讲的结构性结论：**Agent 的循环逻辑与工具的接入方式无关**。
只要换 Provider，同一段循环代码就能驱动进程内函数、子进程命令、跨进程协议。
"""

import time
from typing import Awaitable, Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = """你是一名可以调用工具的助手。

今天是 {today}（{weekday}）。用户说「今天」「最近」这类相对时间时，
先按上面的日期理解，不要假设你知道当前日期。

可用工具：
- 算术：Function Call / MCP 模式用 calculate，CLI 模式用 calc 子命令。
- 语义相似度：Function Call / MCP 模式用 predict_similarity，CLI 模式用 sim 子命令。
{web_search_note}
{subagent_note}

工作原则：
1. 涉及算术运算时，必须调用计算工具得出结果，绝不心算或凭推测回答。
2. 涉及「两句话是不是一个意思 / 相似度」时，调用相似度工具，并说明这只是语义打分、不核实事实。
3. 工具返回失败时，如实告诉用户失败原因，不要编造结果。
4. 需要多个信息才能回答时，分步调用工具，每一步只做一件事。
5. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
6. 回答时说明结果来源与时间点。{extra_rules}

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""

SUBAGENT_TOOL_NAME = "dispatch_subagent"

_WEB_SEARCH_NOTE = (
    "- 联网搜索：内置服务端工具 deepseek_web_search，由 DeepSeek 在服务端执行，"
    "不需要调用本地工具。"
)
_WEB_SEARCH_RULE = (
    "遇到新闻、价格、版本更新、政策变化等时效性问题，或用户要求给出出处时，"
    "直接使用内置联网搜索，并在回答中给出引用的来源链接。"
)
_SUBAGENT_NOTE = (
    "- 子 Agent：dispatch_subagent 把一段子任务放进独立的 ReAct 循环里执行，"
    "只把结论交回来，中间过程不进入当前上下文；task 必须自包含（子 Agent 看不到当前对话）。"
)
_SUBAGENT_RULE = (
    "子任务本身需要多步工具调用、或中间结果很长时，用 dispatch_subagent 派发，"
    "只取回结论；一步就能做完的事不要派发。"
)


def _extra_rules(web_search: bool, subagent: bool) -> str:
    """按实际可用的能力顺延编号：提示词里的条目号一旦重复，模型会漏读后半段。"""
    rules = []
    if web_search:
        rules.append(_WEB_SEARCH_RULE)
    if subagent:
        rules.append(_SUBAGENT_RULE)
    return "".join(f"\n{7 + i}. {text}" for i, text in enumerate(rules))


class ToolProvider(Protocol):
    """工具接入方的契约。三种模式各自实现，循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具 schema（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms}。"""
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


def _citations(message) -> list[tuple[str, str]]:
    """
    从响应里取出回答实际引用的来源。

    Chat Completions 下引用不在正文角标里，而在 message.annotations；
    不把它拼出来，前端和命令行只能看到一段没有出处的文字。
    """
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in llm_client.message_extra(message, "annotations") or []:
        if not isinstance(item, dict) or item.get("type") != "url_citation":
            continue
        cite = item.get("url_citation") or {}
        url = (cite.get("url") or "").strip()
        if url and url not in seen:
            seen.add(url)
            out.append(((cite.get("title") or "").strip(), url))
    return out


def _final_answer(message) -> str:
    """正文 + 来源列表。来源由模型实际引用决定，不额外猜。"""
    text = (message.content or "").strip()
    cites = _citations(message)
    if not cites:
        return text
    lines = [f"- {title}：{url}" if title and title != url else f"- {url}"
             for title, url in cites]
    return text + "\n\n来源：\n" + "\n".join(lines)


class NoToolProvider:
    """
    不给任何工具的对照实现（「纯靠模型自己」的基线）。

    它的作用不是演示，而是给曲线一个起点：
    「同一个模型、同一个问题，不接工具能拿多少分」。
    没有这个数，「接上工具后涨了多少」就无从谈起。

    web_search 固定关闭：基线一旦偷偷联网，就不再是基线。
    """

    name = "no_tools"
    web_search = False

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error", "latency_ms": 0}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给前端的回调：每完成一步就推一次事件，而不是等整个轨迹跑完才一次性返回。
    现场演示时「看着它一步步想」和「最后蹦出一个 JSON」是完全不同的观感。
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    from datetime import datetime
    now = datetime.now()
    weekdays = "一二三四五六日"

    # Provider 可以显式覆盖（NoToolProvider 固定关闭）；不写就跟随 LLM_WEB_SEARCH。
    web_search = getattr(provider, "web_search", None)
    if web_search is None:
        web_search = llm_client.web_search_enabled()

    tools = provider.openai_tools()
    tool_names = [t.get("function", {}).get("name", t.get("name")) for t in tools]
    # 子 Agent 的说明只在这个 provider 真的暴露了派发工具时出现，否则会教模型去调不存在的东西。
    has_subagent = SUBAGENT_TOOL_NAME in tool_names

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            max_steps=max_steps,
            today=now.strftime("%Y-%m-%d"),
            weekday="星期" + weekdays[now.weekday()],
            web_search_note=_WEB_SEARCH_NOTE if web_search else "",
            subagent_note=_SUBAGENT_NOTE if has_subagent else "",
            extra_rules=_extra_rules(web_search, has_subagent),
        )},
        {"role": "user", "content": question},
    ]

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": tool_names + (["deepseek_web_search"] if web_search else [])})

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools, server_tools=web_search)

        # 服务端联网工具不会出现在 tool_calls 里（它在 server_tool_calls），
        # 这里过滤是防御：万一网关把服务端调用塞进 tool_calls，也不能当本地工具执行。
        tool_calls = [tc for tc in (getattr(msg, "tool_calls", None) or [])
                      if tc.function.name not in llm_client.SERVER_TOOL_NAMES]
        if not tool_calls:
            # 没有本地工具调用 = 模型认为可以收尾了（联网搜索已在服务端完成）
            traj.final_answer = _final_answer(msg)
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息里可能带多个工具调用，必须先把它整体回填一次，
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
        assistant_msg = {
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        }
        # 多轮对话要求把 server_tool_calls 原样回传，否则上一轮搜索/读过的网页
        # 不会进入下一轮上下文；reasoning_content 同理保留模型的思考。
        server_calls = llm_client.message_extra(msg, "server_tool_calls")
        if server_calls:
            assistant_msg["server_tool_calls"] = server_calls
        reasoning = llm_client.message_extra(msg, "reasoning_content")
        if reasoning:
            assistant_msg["reasoning_content"] = reasoning
        messages.append(assistant_msg)

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 参数解析失败本身就是一种「参数幻觉」：模型偶尔会输出不合法 JSON
            import json
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": res.get("content", ""),
            })

        if step_no >= max_steps:
            break

    # 步数用尽：不给模型收尾的机会就白跑了。
    # 实测（需要连续查多项数据的多步题）模型会把步数全花在工具调用上，然后被直接掐断，
    # 输出一句「已达到最大步数」，等于这一题完全作废。
    # 正确做法是再给它一次「只准说话、不准调工具」的机会，把已经查到的整理成答案。
    traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], provider, step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；"
            "拿不到的部分明确说拿不到，不要编造。不要再请求调用工具。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
