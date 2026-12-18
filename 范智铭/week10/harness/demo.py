"""演示模式组件：不访问网络也能走完 Agent Loop 与 Web 页面。

它们遵守与真实组件相同的接口，因此 --demo 验证的是同一套 Harness、事件与 UI，
只是把 LLM 和搜索 Provider 换成了确定性实现。
"""
from __future__ import annotations

import json
from typing import Any, Optional

from .llm_client import LLMResponse
from .web_search import SearchProvider, SearchResponse, SearchSource


class DemoSearchProvider(SearchProvider):
    """返回固定示例来源的假搜索后端。"""

    _SOURCES = [
        SearchSource(
            title="DeepSeek API Docs · 联网工具",
            url="https://api-docs.deepseek.com/zh-cn/guides/web_tools/",
            snippet="DeepSeek 提供 deepseek_web_search 服务端工具，也支持在对话中自动联网搜索。",
            summary="联网工具可以在模型对话中按需搜索网页并附引用，适合构建 chatbot；官方也提醒 Agent 更适合用独立的 Search / Fetch API。",
            date="2026-12-14",
            site_name="DeepSeek API Docs",
            authority=4,
            rerank_score=2.8,
        ),
        SearchSource(
            title="DeepSeek API Docs · 网页搜索与抓取",
            url="https://api-docs.deepseek.com/zh-cn/guides/search/",
            snippet="Search 接口按 query 搜索网页，返回标题、URL、摘要与正文。",
            summary="Search API 使用 POST /v1/tools/search，请求字段包括 query、count、need_content；结果包含 title、url、snippet、summary、content、site_name、date 等字段。",
            date="2026-12-14",
            site_name="DeepSeek API Docs",
            authority=4,
            rerank_score=2.6,
        ),
        SearchSource(
            title="DeepSeek 发布全家桶应用 API",
            url="https://api-docs.deepseek.com/zh-cn/news/news261113/",
            snippet="DeepSeek 开放联网搜索、文件输入、阅读链接、OCR、ASR、TTS 等应用 API。",
            summary="DeepSeek 把网页搜索与抓取作为独立接口开放，便于开发者接入自有 Agent 或 RAG 工作流。",
            date="2026-11-13",
            site_name="DeepSeek API Docs",
            authority=4,
            rerank_score=2.2,
        ),
        SearchSource(
            title="DeepSeek Harness 架构文档",
            url="https://github.com/deepseek-ai/deepseek-harness/blob/main/docs/architecture.zh.md",
            snippet="DeepSeek Harness（dsh）围绕插件、Agent Loop、工具与沙箱组织。",
            summary="DSH 把 Agent Loop、工具注册表、搜索 provider 与会话事件分离；本项目的简易实现借鉴了这种分层与事件驱动思路。",
            date="2026-12-16",
            site_name="GitHub",
            authority=3,
            rerank_score=2.0,
        ),
    ]

    def search(
        self,
        query: str,
        *,
        count: int = 5,
        need_content: bool = False,
        original_question: str | None = None,
    ) -> SearchResponse:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query 必须是非空字符串")
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 50:
            raise ValueError("count 必须是 1 到 50 的整数")
        sources = []
        for source in self._SOURCES[:count]:
            copied = SearchSource(**source.to_dict())
            if need_content:
                copied.content = copied.summary
            sources.append(copied)
        return SearchResponse(query=query.strip(), sources=sources)


def _extract_query(text: str) -> str:
    for marker in ("搜索", "搜一下", "查一下", "查询"):
        if marker in text:
            text = text.split(marker, 1)[1]
            break
    query = text.strip(" \t\r\n：:，,。.；;?？!！\"'“”‘’")
    return (query or text.strip() or "DeepSeek 最新消息")[:80]


class DemoLLM:
    """第一轮请求 web_search，拿到工具结果后生成固定格式的最终回答。"""

    model = "demo/deepseek-flash"

    def __init__(self) -> None:
        self._counter = 0

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        **_: Any,
    ) -> LLMResponse:
        last = messages[-1] if messages else {"role": "user", "content": ""}
        last_role = last.get("role")

        if last_role == "assistant":
            # 正常流程不会走到这里；给一个可读的兜底。
            return LLMResponse(
                message={"role": "assistant", "content": "（演示模式）等待工具结果。"},
                finish_reason="stop",
                usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            )

        if last_role == "tool":
            content = last.get("content")
            content = content if isinstance(content, str) else ""
            excerpt = content[:900] + ("…" if len(content) > 900 else "")
            answer = (
                "（演示模式 · 未调用真实模型）\n\n"
                "我已经完成一次完整链路：模型请求 `web_search` → Harness 调 DeepSeek Search API → "
                "搜索结果回填给模型 → 生成最终回答。\n\n"
                "真实模式下，DeepSeek 模型会基于工具结果重新组织答案并附引用；"
                "下面保留本次工具结果开头作为链路演示：\n\n"
                f"{excerpt}\n\n"
                "> 完整的结构化来源卡片见上方「工具结果」。"
            )
            return LLMResponse(
                message={"role": "assistant", "content": answer},
                finish_reason="stop",
                usage={"prompt_tokens": 120, "completion_tokens": 90, "total_tokens": 210},
            )

        # 用户消息：演示模式总是先调用 web_search，便于在页面上看到每一步。
        available = set()
        for tool in tools or []:
            function = tool.get("function") if isinstance(tool, dict) else None
            if isinstance(function, dict) and function.get("name"):
                available.add(function["name"])

        user_text = last.get("content") if isinstance(last.get("content"), str) else ""
        if "web_search" in available:
            self._counter += 1
            arguments = {"query": _extract_query(user_text), "count": 3}
            return LLMResponse(
                message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": f"demo_call_{self._counter}",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": json.dumps(arguments, ensure_ascii=False),
                            },
                        }
                    ],
                },
                finish_reason="tool_calls",
                usage={"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
            )

        return LLMResponse(
            message={
                "role": "assistant",
                "content": "（演示模式）当前没有注册 web_search 工具，无法演示联网搜索。",
            },
            finish_reason="stop",
            usage={"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
        )
