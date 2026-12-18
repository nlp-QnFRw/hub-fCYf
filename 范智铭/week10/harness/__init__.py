"""Mini Harness 包：事件、工具、LLM 客户端、Agent Loop 与 DeepSeek 搜索。"""
from .events import EmitFn, Event, EventLog, make_event_emitter
from .harness import Harness
from .knowledge_search import (
    BiEncoder,
    BiEncoderConfig,
    CrossEncoderReranker,
    KnowledgeHit,
    KnowledgeIndex,
    KnowledgeSearchError,
    KnowledgeSearchTool,
    RerankerConfig,
)
from .llm_client import LLMClient, LLMError, LLMResponse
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
    "BiEncoder",
    "BiEncoderConfig",
    "CrossEncoderReranker",
    "KnowledgeHit",
    "KnowledgeIndex",
    "KnowledgeSearchError",
    "KnowledgeSearchTool",
    "RerankerConfig",
    "LLMClient",
    "LLMError",
    "LLMResponse",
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
