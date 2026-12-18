"""组装真实/演示组件，供 CLI 和 Web 服务共用。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import config
from harness import (
    BiEncoder,
    BiEncoderConfig,
    CrossEncoderReranker,
    DeepSeekSearchProvider,
    KnowledgeIndex,
    KnowledgeSearchTool,
    LLMClient,
    RerankerConfig,
    ToolRegistry,
)
from harness.demo import DemoLLM, DemoSearchProvider
from harness.web_search import WebSearchTool


@dataclass
class RuntimeSpec:
    llm: Any
    registry: ToolRegistry
    mode: str
    enable_web_search: bool
    system_prompt: str


def _build_knowledge_tool() -> KnowledgeSearchTool:
    """构建个人知识库检索工具；模型在第一次调用时才真正加载。"""
    bi_encoder = BiEncoder(
        BiEncoderConfig(
            config.KNOWLEDGE_BI_ENCODER,
            device=config.KNOWLEDGE_DEVICE,
            pooling=config.KNOWLEDGE_BI_POOLING,
            query_instruction=config.KNOWLEDGE_BI_QUERY_INSTRUCTION,
            query_format=config.KNOWLEDGE_BI_QUERY_FORMAT,
        )
    )
    reranker = CrossEncoderReranker(
        RerankerConfig(config.KNOWLEDGE_RERANKER, device=config.KNOWLEDGE_DEVICE)
    )
    index = KnowledgeIndex(
        config.KNOWLEDGE_DIR,
        bi_encoder=bi_encoder,
        reranker=reranker,
        top_k=config.KNOWLEDGE_TOP_K,
        retrieve_k=config.KNOWLEDGE_RETRIEVE_K,
        chunk_chars=config.KNOWLEDGE_CHUNK_CHARS,
    )
    return KnowledgeSearchTool(index, top_k=config.KNOWLEDGE_TOP_K)


def build_components(demo: bool, model: str | None = None) -> RuntimeSpec:
    """构建运行组件。

    - live：火山方舟 Chat Completions + DeepSeek 官方 Search API（DEEPSEEK_KEY）；
    - live + SEARCH_BACKEND=ark：火山方舟内置 web_search_options（可选，单 Key）；
    - demo：本地工具循环演示，用固定假数据，不访问网络。
    """
    if demo:
        registry = ToolRegistry()
        registry.register(
            WebSearchTool(DemoSearchProvider(), default_count=config.SEARCH_COUNT)
        )
        return RuntimeSpec(
            llm=DemoLLM(),
            registry=registry,
            mode="demo",
            enable_web_search=False,
            system_prompt=config.SYSTEM_PROMPT,
        )

    if not config.API_KEY:
        raise SystemExit(
            "[错误] 未找到可用的火山方舟 API Key。\n"
            "  可设置 ARK_API_KEY / 完整的 HSYQ_KEY，或先用 `arkcli auth login` 登录平台账号；\n"
            "  也可先用演示模式: python server.py --demo"
        )

    llm = LLMClient(config.API_KEY, config.BASE_URL, model or config.MODEL)

    if config.SEARCH_BACKEND == "ark":
        return RuntimeSpec(
            llm=llm,
            registry=ToolRegistry(),
            mode="live",
            enable_web_search=True,
            system_prompt=config.ARK_SYSTEM_PROMPT,
        )

    if not config.DEEPSEEK_KEY:
        raise SystemExit(
            "[错误] web_search 需要 DeepSeek 官方 Key。\n"
            "  请设置 DEEPSEEK_KEY（或 DEEPSEEK_API_KEY），\n"
            "  或设置 SEARCH_BACKEND=ark 改用方舟内置搜索。"
        )

    provider = DeepSeekSearchProvider(
        config.DEEPSEEK_KEY,
        config.DEEPSEEK_BASE_URL,
        max_content_chars=config.SEARCH_CONTENT_CHARS,
    )
    registry = ToolRegistry()
    registry.register(WebSearchTool(provider, default_count=config.SEARCH_COUNT))
    registry.register(_build_knowledge_tool())
    return RuntimeSpec(
        llm=llm,
        registry=registry,
        mode="live",
        enable_web_search=False,
        system_prompt=config.SYSTEM_PROMPT,
    )
