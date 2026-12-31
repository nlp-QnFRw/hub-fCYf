"""harness：本地 Ollama 的 Agent 框架 —— 技能索引常驻 + 按需读正文 + 工具循环 + 可派发子代理。"""

from .agents import AgentRegistry, AgentSpec, SubagentDispatcher
from .config import DEFAULT_MODEL, MAX_STEPS, NUM_CTX, RESERVE, est_tokens
from .context import ContextManager
from .llm import OllamaClient, OllamaError, Reply
from .loop import AgentLoop
from .skills import Skill, SkillRegistry
from .tools import Tool, ToolRegistry, build_default_tools, build_research_tools

__all__ = [
    "AgentLoop", "AgentRegistry", "AgentSpec", "ContextManager", "DEFAULT_MODEL", "MAX_STEPS",
    "NUM_CTX", "RESERVE", "OllamaClient", "OllamaError", "Reply", "Skill", "SkillRegistry",
    "SubagentDispatcher", "Tool", "ToolRegistry", "build_default_tools", "build_research_tools",
    "est_tokens",
]
