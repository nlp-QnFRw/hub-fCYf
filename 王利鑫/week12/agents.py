"""
week12 纯手写 Skill + ReAct + Subagent 多轮对话 Agent（零 Agent SDK，基于 requests 调 DeepSeek API）。

特性：
1. 工具：read（读取文件）、write（编写文件）、call_subagent（主 Agent 专属，分派子代理执行子任务）。
2. Fork 继承前缀（高缓存命中）：
   - 主 Agent 与 Subagent 共享完全一致的静态 System Prompt（不放任何动态计数/时间）。
   - 创建 Subagent 时通过 ContextManager.fork() 深拷贝主 Agent 当前的完整 messages 前缀，
     仅在末尾追加子代理接管指令，最大化命中 DeepSeek KV Prefix Cache。
3. 严格防递归与数量限制：
   - Subagent 实例化时强制 allow_subagent=False，物理移除 call_subagent 工具，无法再次生成代理。
   - 主 Agent 最多只允许创建 3 个 Subagent（MAX_SUBAGENTS = 3），超限硬拦截。
4. 上下文压缩：固定按 DeepSeek 64K（65536 tokens）窗口计算 80% 阈值，主/子各自独立管理与压缩。
5. 缓存命中观测：读取并打印 DeepSeek 返回的 prompt_cache_hit_tokens / prompt_cache_miss_tokens。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import load_dotenv

from context_manager import ContextManager, DEEPSEEK_64K_TOKENS, DEFAULT_COMPRESS_RATIO
from skills import format_skills_for_prompt, load_skill_metas
from tools import FileToolBox, parse_tool_input

# 自动加载 .env（优先 week12/.env，其次上级目录 .env）
_CUR_DIR = Path(__file__).resolve().parent
load_dotenv(_CUR_DIR / ".env")
load_dotenv(_CUR_DIR.parent / ".env")

LLM_API_URL = os.getenv("LLM_API_URL", "https://api.deepseek.com/chat/completions").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()

MAX_SUBAGENTS = 3


@dataclass
class LLMCallResult:
    content: str
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    prompt_tokens: int = 0


# ================= 1. 零 SDK 的 DeepSeek HTTP 调用 =================
def call_deepseek(
    messages: list[dict[str, str]],
    stop: list[str] | None = None,
    temperature: float = 0.0,
) -> LLMCallResult:
    if not LLM_API_KEY:
        raise RuntimeError("未检测到 LLM_API_KEY，请在 .env 中配置 DeepSeek API Key。")

    payload: dict[str, Any] = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    if stop:
        payload["stop"] = stop

    resp = requests.post(
        LLM_API_URL,
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage") or {}
    return LLMCallResult(
        content=content,
        cache_hit_tokens=int(usage.get("prompt_cache_hit_tokens", 0) or 0),
        cache_miss_tokens=int(usage.get("prompt_cache_miss_tokens", 0) or 0),
        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
    )


def summarize_with_deepseek(text_to_summarize: str, instruction: str) -> str:
    """调用 DeepSeek 对上下文片段进行高密度摘要。"""
    msgs = [
        {
            "role": "system",
            "content": "你是一个专业的技术对话摘要助手，只输出精炼、准确的中文摘要，不要客套话。",
        },
        {
            "role": "user",
            "content": f"{instruction}\n\n---\n{text_to_summarize}\n---",
        },
    ]
    return call_deepseek(msgs, temperature=0.0).content.strip()


# ================= 2. 构造静态 System Prompt（主/子共享前缀以最大化缓存命中） =================
def build_system_prompt(
    skill_dir: Path,
    work_dir: Path,
    max_subagents: int = MAX_SUBAGENTS,
) -> str:
    metas = load_skill_metas(skill_dir)
    skills_block = format_skills_for_prompt(metas)

    return f"""你是一个专业、严谨的 AI 助手，工作目录为 `{work_dir.as_posix()}`。

## 可用工具
1. `read`: 读取指定路径的文件内容。
   - Action Input 格式（JSON）：`{{"path": "文件路径"}}`（也支持可选 `"start_line"`、`"end_line"`）
2. `write`: 创建或覆盖写入指定路径的文件。
   - Action Input 格式（JSON）：`{{"path": "文件路径", "content": "完整文件内容（换行请使用 \\n 转义）"}}`
3. `call_subagent`（仅主 Agent 可用）: 创建一个独立的子代理（Subagent）执行明确的子任务，并返回其最终结论。
   - Action Input 格式（JSON）：`{{"name": "子代理简称", "task": "清晰具体的子任务目标与期望输出"}}`
   - 限制：最多只能创建 {max_subagents} 个 Subagent；Subagent 自身**禁止**再调用 `call_subagent`。
   - 建议：仅在任务可以拆分为相对独立的子模块（如分别调研、编写不同文档/代码、独立审查）时使用。

## 可用 Skill（渐进式加载）
以下列出当前可用的 Skill 及其适用场景：
{skills_block}

**Skill 使用规则（必须遵守）：**
- 当用户的请求匹配上述某个 Skill 时，你**必须先调用 `read` 工具读取对应的 `SKILL.md` 全文**，再严格按照其中的工作流程、格式规范与检查清单执行任务。
- 不要凭记忆猜测 Skill 的内部规范。

## ReAct 输出格式（严格遵守）
你必须按以下纯文本 ReAct 协议进行推理与工具调用（每轮最多执行一个 Action）：

需要调用工具时：
Thought: 思考当前情况和下一步操作
Action: 工具名（read / write / call_subagent）
Action Input: 合法的 JSON 参数

得出最终结论或需要向用户提问确认时：
Thought: 我已经完成任务或需要向用户确认关键信息
Final Answer: 给用户的最终回复内容

注意：绝对不要自己生成 `Observation:`，等待系统执行工具后提供。
"""


# ================= 3. 纯手写 ReAct + Subagent 多轮对话 Agent =================
class SkillReActAgent:
    def __init__(
        self,
        work_dir: str | Path = _CUR_DIR,
        skill_dir: str | Path | None = None,
        llm_fn: Callable[[list[dict[str, str]], list[str] | None], str | LLMCallResult] | None = None,
        summarizer_fn: Callable[[str, str], str] | None = None,
        max_context_tokens: int = DEEPSEEK_64K_TOKENS,
        compress_ratio: float = DEFAULT_COMPRESS_RATIO,
        max_steps: int = 12,
        subagent_max_steps: int = 8,
        max_subagents: int = MAX_SUBAGENTS,
        allow_subagent: bool = True,
        context: ContextManager | None = None,
        agent_label: str = "Main",
        verbose: bool = True,
    ):
        self.work_dir = Path(work_dir).resolve()
        self.skill_dir = Path(skill_dir).resolve() if skill_dir else (self.work_dir / "skill")
        self.llm_fn = llm_fn or call_deepseek
        self.summarizer_fn = summarizer_fn or summarize_with_deepseek
        self.max_context_tokens = max_context_tokens
        self.compress_ratio = compress_ratio
        self.max_steps = max_steps
        self.subagent_max_steps = subagent_max_steps
        self.max_subagents = max_subagents
        self.allow_subagent = allow_subagent
        self.agent_label = agent_label
        self.verbose = verbose

        self.toolbox = FileToolBox(self.work_dir)
        self.tools: dict[str, Callable[[str], str]] = {
            "read": self.toolbox.read,
            "write": self.toolbox.write,
        }
        # 只有主 Agent 注册 call_subagent；Subagent 物理隔离该工具，杜绝递归生成
        if self.allow_subagent:
            self.tools["call_subagent"] = self._call_subagent

        self.subagent_records: list[dict[str, str]] = []
        self.total_cache_hit_tokens: int = 0
        self.total_cache_miss_tokens: int = 0

        if context is not None:
            # Fork 出来的 Subagent 直接复用克隆好的上下文快照
            self.context = context
        else:
            system_prompt = build_system_prompt(
                self.skill_dir,
                self.work_dir,
                max_subagents=self.max_subagents,
            )
            self.context = ContextManager(
                system_prompt=system_prompt,
                summarizer_fn=self.summarizer_fn,
                max_context_tokens=max_context_tokens,
                compress_ratio=compress_ratio,
                verbose=verbose,
                label=agent_label,
            )

    def _call_llm(self, api_messages: list[dict[str, str]]) -> LLMCallResult:
        raw = self.llm_fn(api_messages, ["Observation:"])
        if isinstance(raw, LLMCallResult):
            res = raw
        else:
            res = LLMCallResult(content=str(raw))
        self.total_cache_hit_tokens += res.cache_hit_tokens
        self.total_cache_miss_tokens += res.cache_miss_tokens
        return res

    def _call_subagent(self, raw_input: str) -> str:
        """
        主 Agent 专属工具：通过 Fork 当前上下文前缀创建独立 Subagent。
        硬约束：
        1. Subagent 绝对不允许再调用 call_subagent（allow_subagent=False）。
        2. 最多创建 self.max_subagents（默认 3）个 Subagent。
        """
        if not self.allow_subagent:
            return "错误：当前为 Subagent 模式，禁止再次调用 call_subagent 创建子代理。"

        if len(self.subagent_records) >= self.max_subagents:
            return (
                f"错误：已达到 Subagent 数量上限（{len(self.subagent_records)}/{self.max_subagents}），"
                "无法继续创建新的 Subagent。请基于已有结果或自行使用 read / write 工具完成任务。"
            )

        params = parse_tool_input(raw_input, default_key="task")
        task = str(params.get("task", "")).strip()
        if not task:
            return '错误：call_subagent 缺少 task 参数。请使用 JSON 格式：{"name": "子代理名", "task": "子任务描述"}'

        idx = len(self.subagent_records) + 1
        name = str(params.get("name", f"worker-{idx}")).strip() or f"worker-{idx}"
        label = f"Subagent#{idx}:{name}"

        # 1. 占用配额（先登记，避免异常重入绕过上限）
        record = {"index": str(idx), "name": name, "task": task}
        self.subagent_records.append(record)

        # 2. Fork 主 Agent 当前上下文快照（字节级复用 system_prompt + messages 前缀）
        forked_context = self.context.fork(label=label)

        if self.verbose:
            print(f"\n{'=' * 20} 启动 {label} (配额 {idx}/{self.max_subagents}) {'=' * 20}")
            print(f"Task: {task}")

        # 3. 实例化 Subagent：强制 allow_subagent=False，物理移除 call_subagent
        subagent = SkillReActAgent(
            work_dir=self.work_dir,
            skill_dir=self.skill_dir,
            llm_fn=self.llm_fn,
            summarizer_fn=self.summarizer_fn,
            max_context_tokens=self.max_context_tokens,
            compress_ratio=self.compress_ratio,
            max_steps=self.subagent_max_steps,
            max_subagents=0,
            allow_subagent=False,
            context=forked_context,
            agent_label=label,
            verbose=self.verbose,
        )

        # 4. 在 Fork 前缀末尾追加子代理接管指令（保持 assistant -> user 交替）
        handoff_prompt = (
            "Observation:\n"
            f"[系统指令 - 进入 Subagent 模式：{label}]\n"
            "你现在作为独立的子代理接管执行上述分派的子任务。\n"
            "必须遵守的规则：\n"
            "1. 你没有 `call_subagent` 权限，严禁再次调用 `call_subagent` 创建新的代理。\n"
            "2. 请仅使用 `read` 和 `write` 工具，结合已有上下文独立完成以下子任务：\n"
            f"{task}\n"
            "3. 完成后请直接通过 `Final Answer:` 返回精炼、结构化的结果汇报给主 Agent。"
        )

        result = subagent.chat(handoff_prompt)

        # 汇总 Subagent 的缓存统计到主 Agent，便于 /status 查看全局命中率
        self.total_cache_hit_tokens += subagent.total_cache_hit_tokens
        self.total_cache_miss_tokens += subagent.total_cache_miss_tokens

        if self.verbose:
            print(f"{'=' * 20} 结束 {label} {'=' * 20}")

        remaining = self.max_subagents - len(self.subagent_records)
        return (
            f"[{label} 执行完成 | 已用配额: {len(self.subagent_records)}/{self.max_subagents}，剩余: {remaining}]\n"
            f"{result}"
        )

    def _parse_action(self, output: str) -> tuple[str | None, str | None]:
        """解析 Action 名称与可能跨多行的 Action Input 内容。"""
        action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", output)
        input_match = re.search(r"Action Input:\s*(.+)", output, re.DOTALL)
        if not action_match or not input_match:
            return None, None
        return action_match.group(1).strip(), input_match.group(1).strip()

    def chat(self, user_input: str) -> str:
        """执行一轮对话（内部支持多步 ReAct 工具调用、Subagent 派发与自动上下文压缩）。"""
        self.context.add_message("user", user_input)

        for step in range(1, self.max_steps + 1):
            api_messages = self.context.to_api_messages()
            llm_res = self._call_llm(api_messages)
            output = llm_res.content

            if self.verbose:
                cache_info = ""
                total_prompt = llm_res.cache_hit_tokens + llm_res.cache_miss_tokens
                if total_prompt > 0:
                    hit_rate = llm_res.cache_hit_tokens / total_prompt
                    cache_info = (
                        f" | Cache: {llm_res.cache_hit_tokens} hit / "
                        f"{llm_res.cache_miss_tokens} miss ({hit_rate:.1%})"
                    )
                print(
                    f"\n--- [{self.agent_label}] Step {step} "
                    f"(上下文约 {self.context.usage_ratio():.1%}{cache_info}) ---"
                )
                print(output)

            # 1. 检查是否已产出 Final Answer
            if "Final Answer:" in output:
                final_answer = output.split("Final Answer:", 1)[1].strip()
                self.context.add_message("assistant", output)
                return final_answer

            # 2. 记录 assistant 消息
            self.context.add_message("assistant", output)

            # 3. 解析并执行工具
            tool_name, tool_input = self._parse_action(output)
            if not tool_name or tool_input is None:
                err_obs = (
                    "格式错误：请严格按照 ReAct 格式输出 `Action:` 和 `Action Input:`（JSON），"
                    "或者输出 `Final Answer:`。"
                )
                self.context.add_message("tool", err_obs)
                continue

            if tool_name not in self.tools:
                if tool_name == "call_subagent" and not self.allow_subagent:
                    observation = (
                        "错误：当前为 Subagent 模式，禁止再次调用 `call_subagent` 创建子代理。"
                        f"可用工具仅有：{list(self.tools.keys())}"
                    )
                else:
                    observation = f"错误：未知工具 '{tool_name}'，可用工具仅有：{list(self.tools.keys())}"
            else:
                try:
                    observation = self.tools[tool_name](tool_input)
                except Exception as e:
                    observation = f"工具 '{tool_name}' 执行异常：{e}"

            if self.verbose:
                preview = observation if len(observation) <= 400 else observation[:400] + "\n...(略)"
                print(f"[{self.agent_label}] Observation:\n{preview}")

            # 4. 记录 tool 消息
            self.context.add_message("tool", observation)

        return f"[{self.agent_label}] 已达到单轮最大推理步数（max_steps={self.max_steps}），请尝试拆分任务或继续补充说明。"

    def clear(self) -> None:
        """清空历史对话并重置 Subagent 配额与缓存统计。"""
        self.context.clear()
        self.subagent_records.clear()
        self.total_cache_hit_tokens = 0
        self.total_cache_miss_tokens = 0

    def status_str(self) -> str:
        cur = self.context.current_tokens()
        limit = self.context.max_context_tokens
        ratio = self.context.usage_ratio()
        types = [m.msg_type for m in self.context.messages]
        total_cache = self.total_cache_hit_tokens + self.total_cache_miss_tokens
        cache_str = (
            f" | 累计缓存命中: {self.total_cache_hit_tokens}/{total_cache} "
            f"({self.total_cache_hit_tokens / total_cache:.1%})"
            if total_cache > 0
            else ""
        )
        return (
            f"上下文估算: {cur}/{limit} tokens ({ratio:.1%}) | "
            f"消息数: {len(self.context.messages)} {types} | "
            f"已触发压缩: {self.context.compress_count} 次 | "
            f"Subagents: {len(self.subagent_records)}/{self.max_subagents}"
            f"{cache_str}"
        )


def main() -> None:
    agent = SkillReActAgent(work_dir=_CUR_DIR, max_subagents=MAX_SUBAGENTS)
    loaded_skills = [m.name for m in load_skill_metas(_CUR_DIR / "skill")]
    print("=" * 68)
    print(
        f"Skill ReAct + Subagent Agent 已启动"
        f"（模型: {LLM_MODEL} | 上下文上限: 64K | Subagent 上限: {MAX_SUBAGENTS}）"
    )
    print(f"已加载 Skill 索引（渐进式）: {loaded_skills}")
    print("命令：/status 查看上下文与 Subagent 状态 | /clear 清空历史与配额 | exit 退出")
    print("=" * 68)

    while True:
        try:
            user_input = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if user_input == "/status":
            print(f"[Status] {agent.status_str()}")
            continue
        if user_input == "/clear":
            agent.clear()
            print("[System] 已清空历史对话并重置 Subagent 配额。")
            continue

        answer = agent.chat(user_input)
        print(f"\nAgent:\n{answer}")


if __name__ == "__main__":
    main()
