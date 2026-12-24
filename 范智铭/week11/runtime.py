"""组装运行组件，供 CLI 和 Web 服务共用。

本周在 week10 的基础上：
- 保留 `LLMClient`（方舟 Chat Completions）和 `web_search`（DeepSeek 官方 Search API）；
- 移除与本周无关的个人知识库检索（`knowledge_search` 及其模型依赖）；
- 新增 `SkillRegistry` 与三个技能工具：
  `load_skill`（按需取正文）、`read_skill_file`（读 references/scripts）、
  `run_skill_script`（运行技能 scripts/ 下的脚本）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import config
from harness import (
    DeepSeekSearchProvider,
    LLMClient,
    LoadSkillTool,
    ReadSkillFileTool,
    RunSkillScriptTool,
    SkillRegistry,
    ToolRegistry,
    WebSearchTool,
)


@dataclass
class RuntimeSpec:
    llm: Any
    registry: ToolRegistry
    skill_registry: SkillRegistry | None
    mode: str
    system_prompt: str
    warnings: list[str] = field(default_factory=list)


def build_components(model: str | None = None, *, enable_skills: bool = True) -> RuntimeSpec:
    """构建运行组件。

    - live：火山方舟 Chat Completions + 技能工具 +（有 Key 时）DeepSeek 官方搜索；
    - 不提供离线 demo：单测用 ScriptedLLM / 临时技能目录，真实运行需要模型 Key。
    - enable_skills=False 是消融/基线开关：不注册技能工具、也不注入索引，只留 web_search。
    """
    if not config.API_KEY:
        raise SystemExit(
            "[错误] 未找到可用的火山方舟 API Key。\n"
            "  可设置 ARK_API_KEY / 完整的 HSYQ_KEY，或先用 `arkcli auth login` 登录平台账号。"
        )

    warnings: list[str] = []
    llm = LLMClient(config.API_KEY, config.BASE_URL, model or config.MODEL)
    registry = ToolRegistry()

    if config.DEEPSEEK_KEY:
        provider = DeepSeekSearchProvider(
            config.DEEPSEEK_KEY,
            config.DEEPSEEK_BASE_URL,
            max_content_chars=config.SEARCH_CONTENT_CHARS,
        )
        registry.register(WebSearchTool(provider, default_count=config.SEARCH_COUNT))
    else:
        warnings.append(
            "未找到 DeepSeek Key（DEEPSEEK_KEY / DEEPSEEK_API_KEY），web_search 未注册；"
            "技能工具仍可用。"
        )

    skill_registry: SkillRegistry | None = None
    if enable_skills:
        skill_registry = SkillRegistry(config.SKILLS_DIR)
        registry.register(LoadSkillTool(skill_registry))
        registry.register(ReadSkillFileTool(skill_registry))
        registry.register(
            RunSkillScriptTool(
                skill_registry,
                timeout=float(config.SKILL_SCRIPT_TIMEOUT),
                project_root=config.PROJECT_ROOT,
            )
        )
        if not skill_registry.list_skills():
            warnings.append(f"未在 {config.SKILLS_DIR} 发现可用技能（需要 skills/<name>/SKILL.md）。")

    return RuntimeSpec(
        llm=llm,
        registry=registry,
        skill_registry=skill_registry,
        mode="live",
        system_prompt=config.SYSTEM_PROMPT,
        warnings=warnings,
    )
