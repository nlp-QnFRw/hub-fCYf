"""
Function Call 模式：把工具 schema 直接交给模型，由模型返回结构化的 tool_calls。

这是三种方式里最短路径：模型 → 进程内函数，没有子进程、没有协议层。
优点是快且参数结构化；缺点是「工具清单」必须写进每次请求，工具一多就吃上下文。

subagent=True 时用 SubagentProvider 包一层：工具清单里多出 dispatch_subagent，
模型可以把多步子任务交给独立上下文的子 Agent 执行，只取回结论。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from harness.react import Emit, run_agent  # noqa: E402
from harness.subagent import SubagentProvider  # noqa: E402
from tools import registry  # noqa: E402


class FunctionCallProvider:
    name = "function_call"

    def openai_tools(self) -> list[dict]:
        # 当前注册的工具全部暴露。
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


async def run(
    question: str,
    emit: Emit | None = None,
    max_steps: int = 8,
    subagent: bool = False,
):
    provider = FunctionCallProvider()
    if subagent:
        provider = SubagentProvider(provider)
    return await run_agent(question, provider, max_steps=max_steps, emit=emit)
