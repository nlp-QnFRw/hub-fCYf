"""组装运行组件，供 CLI 和 Web 服务共用。

week12 在 week11 的基础上新增：
- enable_subagents=True 时创建 SubagentManager，并给主代理注册
  spawn_agent / wait_agent / cancel_agent / list_agents 四个工具；
- 子代理用独立的 LLMClient（可按模型覆盖）与独立工具表（不含编排工具）；
- 子代理的中间轨迹写 outbox/<agent_id>.jsonl，不进入主上下文。

week11 的能力继续保留：
- 保留 `LLMClient`（方舟 Chat Completions）和 `web_search`（DeepSeek 官方 Search API）；
- 移除与本周无关的个人知识库检索（`knowledge_search` 及其模型依赖）；
- 新增 `SkillRegistry` 与三个技能工具：
  `load_skill`（按需取正文）、`read_skill_file`（读 references/scripts）、
  `run_skill_script`（运行技能 scripts/ 下的脚本）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import config
from harness import (
    DeepSeekSearchProvider,
    LLMClient,
    LoadSkillTool,
    ReadSkillFileTool,
    RunSkillScriptTool,
    SkillRegistry,
    SubagentManager,
    ToolRegistry,
    WebSearchTool,
    register_subagent_tools,
)


@dataclass
class RuntimeSpec:
    llm: Any
    registry: ToolRegistry
    skill_registry: SkillRegistry | None
    mode: str
    system_prompt: str
    warnings: list[str] = field(default_factory=list)
    subagent_manager: Any = None


def build_components(
    model: str | None = None,
    *,
    enable_skills: bool = True,
    enable_subagents: bool = False,
) -> RuntimeSpec:
    """构建运行组件。

    - live：火山方舟 Chat Completions + 技能工具 +（有 Key 时）DeepSeek 官方搜索；
    - 不提供离线 demo：单测用 ScriptedLLM / 临时技能目录，真实运行需要模型 Key。
    - enable_skills=False 是消融/基线开关：不注册技能工具、也不注入索引，只留 web_search。
    - enable_subagents=True 时追加 4 个编排工具；默认关闭以保持 week11 行为与测试兼容。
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

    subagent_manager: SubagentManager | None = None
    system_prompt = config.SYSTEM_PROMPT
    if enable_subagents:
        # 先快照「主代理注册子代理工具之前」的普通工具，子代理只能拿到这些。
        base_tools = [registry.get(name) for name in registry.list_tools()]
        orchestration_names = {"spawn_agent", "wait_agent", "cancel_agent", "list_agents"}

        def _child_registry_factory(depth: int) -> ToolRegistry:
            child = ToolRegistry()
            for tool in base_tools:
                if tool is not None and tool.name not in orchestration_names:
                    child.register(tool)
            return child

        def _child_llm_factory(agent_model: str | None) -> LLMClient:
            return LLMClient(config.API_KEY, config.BASE_URL, agent_model or model or config.MODEL)

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        subagent_manager = SubagentManager(
            llm_factory=_child_llm_factory,
            tool_factory=_child_registry_factory,
            system_prompt=config.SUBAGENT_SYSTEM_PROMPT,
            max_depth=config.SUBAGENT_MAX_DEPTH,
            max_active=config.SUBAGENT_MAX_ACTIVE,
            default_max_steps=config.SUBAGENT_MAX_STEPS,
            default_timeout=config.SUBAGENT_TIMEOUT,
            outbox_dir=config.OUTBOX_DIR,
            id_prefix=f"live-{stamp}",
        )
        register_subagent_tools(registry, subagent_manager)
        system_prompt = (system_prompt + "\n\n" + config.SUBAGENT_MAIN_HINT).strip()

    return RuntimeSpec(
        llm=llm,
        registry=registry,
        skill_registry=skill_registry,
        mode="live",
        system_prompt=system_prompt,
        warnings=warnings,
        subagent_manager=subagent_manager,
    )
