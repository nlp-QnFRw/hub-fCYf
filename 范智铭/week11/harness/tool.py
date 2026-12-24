"""Tool 基类与工具注册表。

参考 DSH 的 core/tools：面向模型的是 name / description / JSON Schema，执行细节由工具自己负责。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolContext:
    """一次工具调用携带的运行时上下文，不是模型可见参数。"""

    run_id: str = ""
    original_question: str = ""


@dataclass
class ToolResult:
    """工具执行结果：content 给模型，data 留结构化信息给 UI / 调用方。"""

    content: str
    data: dict[str, Any] = field(default_factory=dict)


class Tool:
    """所有工具继承此类。

    子类需要定义：
        name: 工具名（模型通过它调用）
        description: 什么时候用它、限制是什么
        parameters: JSON Schema 格式的参数定义

    子类实现 run(**kwargs) -> ToolResult | str。
    """

    name: str = ""
    description: str = ""
    parameters: dict[str, Any] = {"type": "object", "properties": {}}

    def run(self, **kwargs: Any) -> ToolResult | str:
        raise NotImplementedError("子类必须实现 run 方法")

    def execute(self, arguments: dict[str, Any], context: Optional[ToolContext] = None) -> ToolResult:
        """统一执行入口；默认直接透传参数给 run。"""
        result = self.run(**arguments)
        if isinstance(result, ToolResult):
            return result
        return ToolResult(content=str(result))

    def to_schema(self) -> dict[str, Any]:
        """转成 Chat Completions API 的 function tool schema。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表：管理当前会话可用的工具。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError("工具必须有 name 属性")
        if tool.name in self._tools:
            # 参考 DSH：重复 id 在注册时就被拒绝，避免运行到一半才发现覆盖。
            raise ValueError(f"工具已注册: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def get_schemas(self) -> list[dict[str, Any]]:
        return [tool.to_schema() for tool in self._tools.values()]

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)
