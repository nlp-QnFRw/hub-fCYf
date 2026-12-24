"""Mini Harness 包（week11）：事件、工具、LLM 客户端、Agent Loop、技能与搜索。"""
from .events import EmitFn, Event, EventLog, make_event_emitter
from .harness import Harness, today_text
from .llm_client import LLMClient, LLMError, LLMResponse
from .skill_tools import LoadSkillTool, ReadSkillFileTool, RunSkillScriptTool, SkillScriptError
from .skills import Skill, SkillError, SkillRegistry
from .tool import Tool, ToolContext, ToolRegistry, ToolResult
from .urls import chat_completions_url, search_url
from .web_search import (
    DeepSeekSearchProvider,
    SearchError,
    SearchProvider,
    SearchResponse,
    SearchSource,
    WebSearchTool,
)

__all__ = [
    "EmitFn",
    "Event",
    "EventLog",
    "make_event_emitter",
    "Harness",
    "today_text",
    "LLMClient",
    "LLMError",
    "LLMResponse",
    "LoadSkillTool",
    "ReadSkillFileTool",
    "RunSkillScriptTool",
    "SkillScriptError",
    "Skill",
    "SkillError",
    "SkillRegistry",
    "Tool",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "chat_completions_url",
    "search_url",
    "DeepSeekSearchProvider",
    "SearchError",
    "SearchProvider",
    "SearchResponse",
    "SearchSource",
    "WebSearchTool",
]
