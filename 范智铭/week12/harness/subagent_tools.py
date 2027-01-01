"""主代理可用的 Subagent 工具（本质就是普通工具调用）。

- spawn_agent：非阻塞派发；立即返回 agent_id/status。
- wait_agent：可选地等待指定子代理结束；只返回状态，结果正文仍由通知注入。
- cancel_agent：只取消指定子代理。
- list_agents：查看小队状态（不泄漏未投递的 result 正文）。

这些工具只注册到主代理的 ToolRegistry；子代理的 tool_factory 不包含它们。
"""
from __future__ import annotations

import json
from typing import Any, Optional

from .subagents import SubagentManager
from .tool import Tool, ToolContext, ToolRegistry, ToolResult


def _content(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, default=str)


class SpawnAgentTool(Tool):
    name = "spawn_agent"
    description = (
        "异步派发一个子代理去独立完成一个子任务。立即返回 agent_id 与 status（running 或 queued），"
        "不会阻塞等待结果。子代理有独立上下文与自己的工具循环，看不到主对话；"
        "task 必须自包含。完成后 Harness 会把结构化结果作为完成通知注入你的下一轮。"
        "适合彼此独立、可并行的子任务（如分别调研多个对象）；有先后依赖的步骤不要并行派发。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "task": {
                "type": "string",
                "description": "交给子代理的完整任务说明（自包含，写明输入、要求和输出格式）",
            },
            "name": {"type": "string", "description": "可选，简短名字，如 beijing_news"},
            "max_steps": {
                "type": "integer",
                "description": "可选，子代理最多 LLM 轮数（默认 6，范围 1..50）",
                "minimum": 1,
                "maximum": 50,
            },
            "timeout": {
                "type": "number",
                "description": "可选，子代理超时秒数（默认 60）",
                "minimum": 0.1,
                "maximum": 3600,
            },
            "model": {"type": "string", "description": "可选，该子代理使用的模型（覆盖默认模型）"},
        },
        "required": ["task"],
        "additionalProperties": False,
    }

    def __init__(self, manager: SubagentManager, *, depth: int = 0) -> None:
        self.manager = manager
        self.depth = int(depth)

    def run(
        self,
        task: str = "",
        name: str = "",
        max_steps: Optional[int] = None,
        timeout: Optional[float] = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> ToolResult:
        result = self.manager.spawn(
            task,
            name=name or "",
            max_steps=max_steps,
            timeout=timeout,
            model=model,
            depth=self.depth,
        )
        return ToolResult(content=_content(result), data=result)


class WaitAgentTool(Tool):
    name = "wait_agent"
    description = (
        "等待指定子代理（不传 agent_ids 则等待当前所有活跃子代理）到终态或超时。"
        "只返回状态，不返回结果正文；结果会在后续轮次以完成通知自动注入。"
        "派发后如果暂时没有别的事可做，可以用它等待，不要忙轮询。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "agent_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "可选，要等待的 agent_id 列表；不传表示当前所有活跃子代理",
            },
            "timeout": {
                "type": "number",
                "description": "可选，最多等待秒数；不传表示等到结束（受子代理自身 timeout 约束）",
                "minimum": 0.1,
                "maximum": 3600,
            },
        },
        "additionalProperties": False,
    }

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager

    def run(
        self,
        agent_ids: Optional[list[str]] = None,
        timeout: Optional[float] = None,
        **kwargs: Any,
    ) -> ToolResult:
        ids = [str(item) for item in agent_ids] if agent_ids else None
        if ids is None and not self.manager.active_ids():
            result = {"ok": True, "statuses": {}, "message": "当前没有活跃的子代理"}
        else:
            statuses = self.manager.wait(agent_ids=ids, timeout=timeout)
            result = {
                "ok": True,
                "statuses": statuses,
                "message": "等待结束；结果正文将在后续轮次以完成通知自动注入",
            }
        return ToolResult(content=_content(result), data=result)


class CancelAgentTool(Tool):
    name = "cancel_agent"
    description = (
        "只取消指定的一个子代理（running 会协作式停止，queued 直接取消）；"
        "其它子代理继续运行。取消也是终态，会收到明确状态通知。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "要取消的子代理 id"},
        },
        "required": ["agent_id"],
        "additionalProperties": False,
    }

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager

    def run(self, agent_id: str = "", **kwargs: Any) -> ToolResult:
        result = self.manager.cancel_agent(str(agent_id or ""))
        return ToolResult(content=_content(result), data=result)


class ListAgentsTool(Tool):
    name = "list_agents"
    description = "列出当前子代理小队的 id、名字、状态、步数与耗时（不含未投递的结果正文）。"
    parameters = {"type": "object", "properties": {}, "additionalProperties": False}

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager

    def run(self, **kwargs: Any) -> ToolResult:
        result = {"ok": True, "agents": self.manager.list_agents(include_result=False)}
        return ToolResult(content=_content(result), data=result)


def register_subagent_tools(registry: ToolRegistry, manager: SubagentManager, *, depth: int = 0) -> list[str]:
    """把 4 个编排工具注册到主代理的注册表；返回已注册工具名。"""
    tools: list[Tool] = [
        SpawnAgentTool(manager, depth=depth),
        WaitAgentTool(manager),
        CancelAgentTool(manager),
        ListAgentsTool(manager),
    ]
    for tool in tools:
        registry.register(tool)
    return [tool.name for tool in tools]
