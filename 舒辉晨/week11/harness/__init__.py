"""harness：本地 Ollama 的最小可用 Agent 框架（技能索引常驻 + 正文按需 + 工具循环）。"""

from .config import DEFAULT_MODEL, MAX_STEPS, NUM_CTX, RESERVE, est_tokens
from .context import ContextManager
from .llm import OllamaClient, OllamaError, Reply
from .loop import AgentLoop
from .skills import Skill, SkillRegistry
from .tools import Tool, ToolRegistry, build_default_tools

__all__ = [
    "AgentLoop", "ContextManager", "DEFAULT_MODEL", "MAX_STEPS", "NUM_CTX", "RESERVE",
    "OllamaClient", "OllamaError", "Reply", "Skill", "SkillRegistry", "Tool",
    "ToolRegistry", "build_default_tools", "est_tokens",
]
