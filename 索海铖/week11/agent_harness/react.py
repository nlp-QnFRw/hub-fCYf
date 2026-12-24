"""
ReAct 主循环（同步版）：问模型 → 解析工具调用 → 执行 → 回填观察 → 再问。

与 code/harness/react.py 同构，按本 harness 的简化场景做了取舍：
  - 同步实现（本地工具 + 同步 OpenAI 客户端，没有 MCP 那种必须 async 的 provider）；
  - 不做历史压缩/记忆注入，messages 只有 system + 本问题 + 本轮工具往返；
  - 工具接入只认 ToolBox 的 specs()/dispatch()，换工具集不改循环。

消息序列的两条硬约束（写错会直接 400）：
  1. assistant 带 tool_calls 时，必须把这条 assistant 消息整条回填一次，
     再逐条追加对应的 tool 结果；
  2. 每条 tool 消息必须带与对应 tool_call.id 相同的 tool_call_id。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Callable

from agent_harness import llm
from agent_harness.tools import ToolBox
from agent_harness.trajectory import Step, Trajectory

Emit = Callable[[dict], None]

SYSTEM_PROMPT = """你是一名课程资料分析助手，可以用工具读取本地资料后再回答。

今天是 {today}（{weekday}）。

工作原则：
1. 先看下面的【可用技能】索引：任务与某个技能匹配时，先调用 load_skill 读取完整流程，
   再按流程执行；不要只凭索引摘要猜步骤。
2. 涉及课件/文档内容时必须调用工具读取原文（pptx 用 extract_pptx），不凭记忆回答；
   引用页码一律使用抽取结果里的 PAGE n。
3. 所有工具路径用相对工作区根目录的路径（如 week11_记忆与技能.pptx、code/harness/react.py）。
4. 工具失败或查不到时，如实说明原因，不要编造；同一个调用失败两次就停下来换参数或换工具。
5. 当前 harness 不提供 MCP/PDF 导出工具：技能若要求导出 PDF，改为在最终回答里输出完整的
   Markdown 总结，并注明「本次未导出 PDF」。

{skills_index}
"""


def default_system_prompt(skills_index: str = "") -> str:
    now = datetime.now()
    weekdays = "一二三四五六日"
    return SYSTEM_PROMPT.format(
        today=now.strftime("%Y-%m-%d"),
        weekday="星期" + weekdays[now.weekday()],
        skills_index=skills_index.strip(),
    )


def run_agent(question: str, toolbox: ToolBox, *, max_steps: int = 12,
              emit: Emit | None = None, model: str | None = None) -> Trajectory:
    """跑一次完整的 Agent 问答，返回轨迹并逐步 emit 事件。"""
    emit = emit or (lambda _e: None)
    model_name = model or llm.get_model()
    traj = Trajectory(question=question, mode="function_call", model=model_name)
    started = time.perf_counter()

    tools = toolbox.specs()
    messages: list[dict] = [
        {"role": "system", "content": default_system_prompt(toolbox.skills.index_block())},
        {"role": "user", "content": question},
    ]
    emit({"type": "start", "question": question, "model": model_name,
          "tools": [t["function"]["name"] for t in tools]})

    step_no = 0
    usage: dict[str, int] = {}

    while step_no < max_steps:
        try:
            msg, usage = llm.chat(messages, tools=tools, model=model)
        except Exception as e:
            # 模型调用失败时，把到目前为止的消息挂在异常上，调用方可以落盘排查
            e.partial_messages = messages
            raise

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            traj.total_tokens = usage
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 先整体回填 assistant（带 tool_calls），再逐条追加 tool 结果，否则下一次请求会 400
        messages.append({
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
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 参数解析失败本身就是一种「参数幻觉」
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "content": parse_err,
                       "error_type": "exec_error", "latency_ms": 0}
            else:
                res = toolbox.dispatch(name, args)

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

    # 步数用尽：再给一次「只准说话、不准调工具」的收尾机会，把已查到的整理成答案
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；拿不到的部分明确说拿不到，不要编造。"
            "不要再请求调用工具。"
        ),
    }]
    try:
        msg, usage2 = llm.chat(closing, tools=None, model=model)
        text = (msg.content or "").strip()
        traj.final_answer = text or f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
        if usage2:
            usage = usage2
    except Exception as e:
        traj.final_answer = f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"

    traj.total_tokens = usage
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj
