"""
子 Agent 派发：把一次独立的 ReAct 循环包装成一个工具。

为什么需要：
  长任务如果所有中间观察都留在同一条上下文里，原始数据会把 context 挤满，
  父 Agent 反而没空间做判断。子 Agent 拿一份全新的 messages 去做子任务，
  只把结论交回来——这是「上下文隔离」，不是「多开一个模型」。

三条硬约束（也就是这个包装器存在的全部理由）：

1. **不共享消息**：子 Agent 只收到派发时那句 task，看不到当前对话。
   所以 schema 里明确要求 task 自包含，否则子 Agent 会凭空猜上下文。
2. **只回结论**：返回给父 Agent 的是「结论 + 工具名摘要」，不是子 Agent 的完整轨迹。
   原始观察留在子轨迹里，父上下文只付一次结论的价钱。
3. **限深**：默认 max_depth=1，即子 Agent 手里不再有 dispatch_subagent。
   没有这道闸，模型可以一路派发下去，步数、费用、调试复杂度都失控。

子 Agent 仍然复用同一个 ToolProvider——它拿到的是父 Agent 同一批真实工具，
区别只在「有没有派发权」和「步数预算各自独立」。
"""

import time

from harness.react import SUBAGENT_TOOL_NAME, ToolProvider, run_agent
from tools import messages

SUBAGENT_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": SUBAGENT_TOOL_NAME,
        "description": (
            "把一个可以独立完成的子任务交给子 Agent 执行，返回它的结论。"
            "子 Agent 拥有和你相同的工具，但看不到当前对话，所以 task 必须写全："
            "目标、已知条件、期望的输出格式。适合需要多步工具调用、或中间结果很长的子任务；"
            "一步就能做完的事不要派发。子 Agent 有独立的步数预算，派发只占用你一步。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "自包含的子任务说明：要做什么、已知哪些条件、结果按什么格式返回",
                },
            },
            "required": ["task"],
        },
    },
}


def _clip(text: str, limit: int) -> str:
    """摘要里只放一行：任务描述可能很长，截断才不把父上下文又撑起来。"""
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= limit else text[:limit] + "…"


def _brief(step) -> str:
    status = "ok" if step.ok else (step.error_type or "fail")
    return f"{step.tool}({status})"


def _report(task: str, traj, elapsed_ms: int) -> dict:
    """
    把子轨迹压成一条「给模型看的」观察。

    这里刻意不返回子 Agent 的逐步观察：父 Agent 要的是结论，
    把中间数据再搬回来，上下文隔离就白做了。
    """
    if not traj.final_answer:
        return {
            "ok": False,
            "content": messages.fail_block(
                "子 Agent",
                f"子 Agent 在 {traj.step_count} 步内没有给出结论。",
                next_steps=["把任务拆得更小、已知条件写得更完整后重新派发",
                            "或者自己直接调用工具完成这一段"],
            ),
            "error_type": "empty",
            "latency_ms": elapsed_ms,
            "data": {"steps": traj.step_count, "tools": [s.tool for s in traj.steps]},
        }

    trace = " | ".join(_brief(s) for s in traj.steps) or "未调用工具"
    content = messages.ok_block(
        "子 Agent",
        f"子任务完成（{traj.step_count} 步，{elapsed_ms} ms）",
        lines=[
            f"任务：{_clip(task, 160)}",
            "结论：",
            traj.final_answer,
            f"过程：{trace}",
        ],
        source="子 Agent（独立上下文，看不到当前对话）",
        as_of=messages.now_str(),
        note="结论可直接使用；需要中间细节或核实时，自己再调用工具确认，不要凭空补。",
    )
    return {
        "ok": True,
        "content": content,
        "error_type": None,
        "latency_ms": elapsed_ms,
        "data": {"steps": traj.step_count, "tools": [s.tool for s in traj.steps]},
    }


class SubagentProvider:
    """
    装饰器式包装：给任意 ToolProvider 叠加「可派发子 Agent」的能力。

    包装器自己不实现任何工具，所以三种接入方式（进程内函数 / 子进程 / MCP）
    都能原样复用——子 Agent 只是「再跑一次同一个循环」。
    """

    def __init__(
        self,
        base: ToolProvider,
        *,
        depth: int = 0,
        max_depth: int = 1,
        child_max_steps: int = 6,
    ):
        self.base = base
        self.name = base.name
        self.depth = depth
        self.max_depth = max_depth
        self.child_max_steps = child_max_steps
        # 联网开关跟随底层 provider：底层没声明（None）就交给循环去读环境变量。
        if hasattr(base, "web_search"):
            self.web_search = base.web_search

    @property
    def can_dispatch(self) -> bool:
        return self.depth < self.max_depth

    def openai_tools(self) -> list[dict]:
        tools = self.base.openai_tools()
        return tools + [SUBAGENT_TOOL_SPEC] if self.can_dispatch else tools

    async def call(self, tool_name: str, args: dict) -> dict:
        if tool_name != SUBAGENT_TOOL_NAME:
            return await self.base.call(tool_name, args)

        if not self.can_dispatch:
            # 正常情况下这个工具根本没暴露；这里是防御：模型可能凭上下文臆造调用。
            return {"ok": False,
                    "content": f"当前层级不允许再派发子 Agent（嵌套上限 {self.max_depth} 层）。",
                    "error_type": "exec_error", "latency_ms": 0}

        task = (args.get("task") or "").strip()
        if not task:
            return {"ok": False,
                    "content": messages.param_block(
                        SUBAGENT_TOOL_NAME, "task", "非空字符串", args.get("task"),
                        example="用 calculate 算出 (12.5*4)/2，只回报数字结果"),
                    "error_type": "exec_error", "latency_ms": 0}

        started = time.perf_counter()
        child = SubagentProvider(
            self.base,
            depth=self.depth + 1,
            max_depth=self.max_depth,
            child_max_steps=self.child_max_steps,
        )
        try:
            traj = await run_agent(task, child, max_steps=self.child_max_steps)
        except Exception as e:
            # 子 Agent 挂了不能把父循环一起带走，失败也要变成结构化观察。
            return {"ok": False,
                    "content": messages.fail_block(
                        "子 Agent", f"子 Agent 执行异常：{type(e).__name__}: {e}",
                        next_steps=["把任务拆得更小后重新派发",
                                    "或者自己直接调用工具完成这一段"]),
                    "error_type": "exec_error",
                    "latency_ms": int((time.perf_counter() - started) * 1000)}

        return _report(task, traj, int((time.perf_counter() - started) * 1000))
