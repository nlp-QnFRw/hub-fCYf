"""
ReAct 主循环（Function Calling 版）。

循环只做五件事：
    问模型 → 解析动作（可能一次多个）→ 执行 → 回填观察 → 再问
工具怎么暴露、怎么执行由 provider 负责；LLM 调用由 `llm` 参数注入，
测试时换成一个脚本化的假模型就能离线验证整个循环。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Callable

from tools.registry import FunctionCallProvider

from . import llm as llm_client
from .prompts import FORCED_SUMMARY_PROMPT, SYSTEM_PROMPT
from .trajectory import Step, Trajectory

Emit = Callable[[dict], None]
LLM = Callable[[list[dict], list[dict] | None], tuple[object, dict]]


def _noop(_event: dict) -> None:
    pass


def run_agent(
    question: str,
    provider: FunctionCallProvider | None = None,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
    llm: LLM | None = None,
) -> Trajectory:
    """跑一次完整的 Agent 问答，返回轨迹。emit 每完成一步就推一次事件。"""
    emit = emit or _noop
    provider = provider or FunctionCallProvider()
    llm = llm or llm_client.chat

    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()
    now = datetime.now()
    weekdays = "一二三四五六日"

    messages: list[dict] = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                max_steps=max_steps,
                today=now.strftime("%Y-%m-%d"),
                weekday="星期" + weekdays[now.weekday()],
            ),
        },
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()
    emit({
        "type": "start",
        "mode": provider.name,
        "question": question,
        "tools": [t.get("function", {}).get("name") for t in tools],
    })

    total_tokens = {"prompt": 0, "completion": 0}
    step_no = 0

    while step_no < max_steps:
        msg, usage = llm(messages, tools)
        usage = usage or {}
        call_tokens = {
            "prompt": int(usage.get("prompt", 0) or 0),
            "completion": int(usage.get("completion", 0) or 0),
        }
        total_tokens["prompt"] += call_tokens["prompt"]
        total_tokens["completion"] += call_tokens["completion"]

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            traj.final_answer = (getattr(msg, "content", "") or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = total_tokens
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息可能带多个工具调用：必须先整体回填一次，再逐条追加 tool 结果，
        # 否则消息序列不合法，下一次请求会 400。
        messages.append({
            "role": "assistant",
            "content": getattr(msg, "content", "") or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": _safe_preview(raw_args)})

            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON（{e}）。请重新调用，确保 arguments 是合法 JSON。"

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "args_error", "latency_ms": 0}
            else:
                res = provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(getattr(msg, "content", "") or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=call_tokens,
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

    # 步数用尽：再给模型一次「只准说话、不准调工具」的机会，把已查到的整理成答案。
    traj.final_answer = _forced_summary(messages, llm, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = total_tokens
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _safe_preview(raw_args: str, limit: int = 2000) -> dict:
    try:
        return json.loads(raw_args)
    except (json.JSONDecodeError, TypeError):
        return {"_raw": (raw_args or "")[:limit]}


def _forced_summary(messages: list[dict], llm: LLM, used: int, limit: int) -> str:
    closing = messages + [{
        "role": "user",
        "content": FORCED_SUMMARY_PROMPT.format(used=used, limit=limit),
    }]
    try:
        msg, _ = llm(closing, None)
        return (getattr(msg, "content", "") or "").strip()
    except Exception as e:  # 收尾也失败时，至少告诉用户拿到过什么
        return f"已达到最大步数（{used}/{limit}），且收尾总结失败：{type(e).__name__}: {e}。请查看上方轨迹。"
