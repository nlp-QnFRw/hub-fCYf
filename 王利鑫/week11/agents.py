"""
test11 纯手写 Skill + ReAct 多轮对话 Agent（零 Agent SDK，基于 requests 调 DeepSeek API）。

特性：
1. 工具：read（读取文件）与 write（编写文件）。
2. Skill 渐进式加载：启动时仅扫描 skill/*/SKILL.md 的元数据注入提示词，
   任务命中时由 Agent 自主调用 read 读取完整 SKILL.md 并严格按规范执行。
3. 上下文压缩：固定按 DeepSeek 64K（65536 tokens）窗口计算 80% 阈值，
   区分「user 提问时」与「多轮 assistant/tool 之间」两种场景自动摘要压缩。
4. 支持多轮对话交互（内置 /status 查看上下文占比、/clear 清空历史）。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable

import requests
from dotenv import load_dotenv

from context_manager import ContextManager, DEEPSEEK_64K_TOKENS, DEFAULT_COMPRESS_RATIO
from skills import format_skills_for_prompt, load_skill_metas
from tools import FileToolBox

# 自动加载 .env（优先 test11/.env，其次项目根目录 .env）
_CUR_DIR = Path(__file__).resolve().parent
load_dotenv(_CUR_DIR / ".env")
load_dotenv(_CUR_DIR.parent / ".env")

LLM_API_URL = os.getenv("LLM_API_URL", "https://api.deepseek.com/chat/completions").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()


# ================= 1. 零 SDK 的 DeepSeek HTTP 调用 =================
def call_deepseek(
    messages: list[dict[str, str]],
    stop: list[str] | None = None,
    temperature: float = 0.0,
) -> str:
    if not LLM_API_KEY:
        raise RuntimeError("未检测到 LLM_API_KEY，请在项目根目录 .env 中配置 DeepSeek API Key。")

    payload: dict = {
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
    return resp.json()["choices"][0]["message"]["content"]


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
    return call_deepseek(msgs, temperature=0.0).strip()


# ================= 2. 构造带渐进式 Skill 清单的 System Prompt =================
def build_system_prompt(skill_dir: Path, work_dir: Path) -> str:
    metas = load_skill_metas(skill_dir)
    skills_block = format_skills_for_prompt(metas)

    return f"""你是一个专业、严谨的 AI 助手，工作目录为 `{work_dir.as_posix()}`。

## 可用工具（仅限以下两个）
1. `read`: 读取指定路径的文件内容。
   - Action Input 格式（JSON）：`{{"path": "文件路径"}}`（也支持可选 `"start_line"`、`"end_line"`）
2. `write`: 创建或覆盖写入指定路径的文件。
   - Action Input 格式（JSON）：`{{"path": "文件路径", "content": "完整文件内容（换行请使用 \\n 转义）"}}`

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
Action: read 或 write
Action Input: 合法的 JSON 参数

得出最终结论或需要向用户提问确认时：
Thought: 我已经完成任务或需要向用户确认关键信息
Final Answer: 给用户的最终回复内容

注意：绝对不要自己生成 `Observation:`，等待系统执行工具后提供。
"""


# ================= 3. 纯手写 ReAct 多轮对话 Agent =================
class SkillReActAgent:
    def __init__(
        self,
        work_dir: str | Path = _CUR_DIR,
        skill_dir: str | Path | None = None,
        llm_fn: Callable[[list[dict[str, str]], list[str] | None], str] | None = None,
        summarizer_fn: Callable[[str, str], str] | None = None,
        max_context_tokens: int = DEEPSEEK_64K_TOKENS,
        compress_ratio: float = DEFAULT_COMPRESS_RATIO,
        max_steps: int = 12,
        verbose: bool = True,
    ):
        self.work_dir = Path(work_dir).resolve()
        self.skill_dir = Path(skill_dir).resolve() if skill_dir else (self.work_dir / "skill")
        self.llm_fn = llm_fn or call_deepseek
        self.max_steps = max_steps
        self.verbose = verbose

        self.toolbox = FileToolBox(self.work_dir)
        self.tools: dict[str, Callable[[str], str]] = {
            "read": self.toolbox.read,
            "write": self.toolbox.write,
        }

        system_prompt = build_system_prompt(self.skill_dir, self.work_dir)
        self.context = ContextManager(
            system_prompt=system_prompt,
            summarizer_fn=summarizer_fn or summarize_with_deepseek,
            max_context_tokens=max_context_tokens,
            compress_ratio=compress_ratio,
            verbose=verbose,
        )

    def _parse_action(self, output: str) -> tuple[str | None, str | None]:
        """解析 Action 名称与可能跨多行的 Action Input 内容。"""
        action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", output)
        input_match = re.search(r"Action Input:\s*(.+)", output, re.DOTALL)
        if not action_match or not input_match:
            return None, None
        return action_match.group(1).strip(), input_match.group(1).strip()

    def chat(self, user_input: str) -> str:
        """执行一轮用户对话（内部支持多步 ReAct 工具调用与自动上下文压缩）。"""
        # 1. 记录 user 消息；若达到 80%，触发「场景 A：压缩当前 user 之前的内容」
        self.context.add_message("user", user_input)

        for step in range(1, self.max_steps + 1):
            api_messages = self.context.to_api_messages()
            output = self.llm_fn(api_messages, ["Observation:"])

            if self.verbose:
                print(f"\n--- Step {step} (上下文约 {self.context.usage_ratio():.1%}) ---")
                print(output)

            # 2. 检查是否已产出 Final Answer
            if "Final Answer:" in output:
                final_answer = output.split("Final Answer:", 1)[1].strip()
                self.context.add_message("assistant", output)
                return final_answer

            # 3. 记录 assistant 消息；若达到 80%，触发「场景 B：压缩至最近 user 与 user->ass」
            self.context.add_message("assistant", output)

            # 4. 解析并执行工具
            tool_name, tool_input = self._parse_action(output)
            if not tool_name or tool_input is None:
                err_obs = (
                    "格式错误：请严格按照 ReAct 格式输出 `Action:` 和 `Action Input:`（JSON），"
                    "或者输出 `Final Answer:`。"
                )
                self.context.add_message("tool", err_obs)
                continue

            if tool_name not in self.tools:
                observation = f"错误：未知工具 '{tool_name}'，可用工具仅有：{list(self.tools.keys())}"
            else:
                try:
                    observation = self.tools[tool_name](tool_input)
                except Exception as e:
                    observation = f"工具 '{tool_name}' 执行异常：{e}"

            if self.verbose:
                preview = observation if len(observation) <= 400 else observation[:400] + "\n...(略)"
                print(f"Observation:\n{preview}")

            # 5. 记录 tool 消息；若达到 80%，触发「场景 B：压缩至最近 user 与 user->ass，并保留最新 tool」
            self.context.add_message("tool", observation)

        return "已达到单轮最大推理步数（max_steps），请尝试拆分任务或继续补充说明。"

    def status_str(self) -> str:
        cur = self.context.current_tokens()
        limit = self.context.max_context_tokens
        ratio = self.context.usage_ratio()
        types = [m.msg_type for m in self.context.messages]
        return (
            f"上下文估算: {cur}/{limit} tokens ({ratio:.1%}) | "
            f"消息数: {len(self.context.messages)} {types} | "
            f"已触发压缩次数: {self.context.compress_count}"
        )


def main() -> None:
    agent = SkillReActAgent(work_dir=_CUR_DIR)
    loaded_skills = [m.name for m in load_skill_metas(_CUR_DIR / "skill")]
    print("=" * 60)
    print(f"Skill ReAct Agent 已启动（模型: {LLM_MODEL} | 上下文上限: 64K | 80% 自动压缩）")
    print(f"已加载 Skill 索引（渐进式）: {loaded_skills}")
    print("命令：/status 查看上下文占用 | /clear 清空历史 | exit 退出")
    print("=" * 60)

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
            agent.context.clear()
            print("[System] 已清空历史对话。")
            continue

        answer = agent.chat(user_input)
        print(f"\nAgent:\n{answer}")


if __name__ == "__main__":
    main()
