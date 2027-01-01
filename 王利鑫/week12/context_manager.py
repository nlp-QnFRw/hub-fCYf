"""
上下文管理与 80% 阈值双场景摘要压缩模块（支持 Fork 继承前缀以最大化 Prompt Cache 命中）。

消息类型（msg_type）：
- "user"      : 用户真实提问或 Subagent 接管指令
- "assistant" : Agent 输出的 Thought / Action 或 Final Answer
- "tool"      : 工具（read / write / call_subagent）返回的 Observation

压缩触发规则（DeepSeek 64K = 65536 tokens，阈值 = 80%）：
1. 场景 A（在 user 提出问题时触发压缩）：
   把当前 user 之前的所有历史内容提取摘要，保留当前 user 原文。
2. 场景 B（在多轮 assistant 和 tool 之间触发压缩）：
   找到离当前最近的一次 user：
   - 第 1 段：把「最近 user 之前的内容」提取摘要（若存在）；
   - 第 2 段：把「最近 user 到当前最新 assistant 之间的内容」提取摘要；
   - 若末尾存在尚未被模型消化的最新 tool 结果，保留该 tool 结果以便继续推理。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Literal

MsgType = Literal["user", "assistant", "tool"]

DEEPSEEK_64K_TOKENS = 65536
DEFAULT_COMPRESS_RATIO = 0.80


@dataclass
class ContextMessage:
    msg_type: MsgType
    content: str
    is_summary: bool = False


def estimate_tokens(text: str) -> int:
    """
    轻量 Token 估算（适配中英文混合场景，偏保守以防超出 64K 上限）：
    - 中文字符约 0.7 token/字（DeepSeek tokenizer 中汉字约 0.6~0.75 token）
    - 其余 ASCII/代码/标点约 0.3 token/字符
    """
    if not text:
        return 0
    cjk_chars = len(re.findall(r"[\u4e00-\u9fff]", text))
    other_chars = len(text) - cjk_chars
    return max(1, int(cjk_chars * 0.7 + other_chars * 0.3))


class ContextManager:
    def __init__(
        self,
        system_prompt: str,
        summarizer_fn: Callable[[str, str], str],
        max_context_tokens: int = DEEPSEEK_64K_TOKENS,
        compress_ratio: float = DEFAULT_COMPRESS_RATIO,
        verbose: bool = True,
        label: str = "Main",
    ):
        self.system_prompt = system_prompt
        self.summarizer_fn = summarizer_fn
        self.max_context_tokens = max_context_tokens
        self.compress_ratio = compress_ratio
        self.threshold_tokens = int(max_context_tokens * compress_ratio)
        self.verbose = verbose
        self.label = label

        self.messages: list[ContextMessage] = []
        self.compress_count: int = 0

    def fork(self, label: str = "Subagent") -> ContextManager:
        """
        Fork 当前上下文快照给 Subagent：
        1. 原样复用 system_prompt（字节级一致，绝不重新拼接）。
        2. 深拷贝已有 messages 列表，不删减不改写任何前缀内容。
        3. 返回独立实例，Subagent 后续追加消息或触发压缩均不影响主 Agent。
        """
        cloned = ContextManager(
            system_prompt=self.system_prompt,
            summarizer_fn=self.summarizer_fn,
            max_context_tokens=self.max_context_tokens,
            compress_ratio=self.compress_ratio,
            verbose=self.verbose,
            label=label,
        )
        cloned.messages = [
            ContextMessage(
                msg_type=m.msg_type,
                content=m.content,
                is_summary=m.is_summary,
            )
            for m in self.messages
        ]
        return cloned

    def clear(self) -> None:
        self.messages.clear()

    def current_tokens(self) -> int:
        total = estimate_tokens(self.system_prompt) + 8
        for m in self.messages:
            total += estimate_tokens(m.content) + 6
        return total

    def usage_ratio(self) -> float:
        return self.current_tokens() / max(1, self.max_context_tokens)

    def add_message(self, msg_type: MsgType, content: str) -> bool:
        """
        追加一条消息，并在达到 80% 阈值时自动触发对应场景的摘要压缩。
        返回本次追加是否触发了压缩。
        """
        self.messages.append(ContextMessage(msg_type=msg_type, content=content))
        if self.current_tokens() >= self.threshold_tokens:
            if msg_type == "user":
                self._compress_on_user()
            else:
                self._compress_between_assistant_and_tool()
            return True
        return False

    def _format_slice_for_summary(self, msgs: list[ContextMessage]) -> str:
        lines = []
        for m in msgs:
            role_label = {
                "user": "User",
                "assistant": "Assistant",
                "tool": "Tool(Observation)",
            }[m.msg_type]
            lines.append(f"[{role_label}]\n{m.content}")
        return "\n\n".join(lines)

    def _compress_on_user(self) -> None:
        """
        场景 A：在 user 提出问题时触发压缩。
        将当前 user（最后一条）之前的所有内容提取为摘要，保留当前 user 原文。
        """
        if len(self.messages) <= 1:
            return

        before_user = self.messages[:-1]
        current_user = self.messages[-1]

        before_tokens = self.current_tokens()
        history_text = self._format_slice_for_summary(before_user)
        summary = self.summarizer_fn(
            history_text,
            "请将以下历史多轮对话压缩为简洁、高信息密度的中文摘要，保留已确认的需求、关键结论、已读/已写的文件路径及重要约束：",
        )

        self.messages = [
            ContextMessage(
                msg_type="assistant",
                content=f"[历史对话摘要]\n{summary}",
                is_summary=True,
            ),
            current_user,
        ]
        self.compress_count += 1
        after_tokens = self.current_tokens()
        if self.verbose:
            print(
                f"\n[Context:{self.label}] 触发压缩（场景：User 提问时，达到 {self.compress_ratio:.0%} 阈值）"
                f" | {before_tokens} -> {after_tokens} tokens（上限 {self.max_context_tokens}）"
            )

    def _compress_between_assistant_and_tool(self) -> None:
        """
        场景 B：在多轮 assistant 和 tool 之间触发压缩。
        1. 找到离当前最近的一次 user（last_user_idx）。
        2. 把最近 user 之前的内容提取摘要（若非空）。
        3. 把最近 user 到当前最新 assistant 的内容提取摘要。
        4. 若最新 assistant 之后还有刚返回的 tool 结果，保留该 tool 结果以便继续推理。
        """
        last_user_idx = -1
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].msg_type == "user" and not self.messages[i].is_summary:
                last_user_idx = i
                break

        if last_user_idx == -1:
            if len(self.messages) <= 1:
                return
            before_tokens = self.current_tokens()
            summary = self.summarizer_fn(
                self._format_slice_for_summary(self.messages[:-1]),
                "请将以下对话与工具执行记录提取为简洁摘要，保留关键事实、文件路径和当前进展：",
            )
            self.messages = [
                ContextMessage(
                    msg_type="assistant",
                    content=f"[执行进展摘要]\n{summary}",
                    is_summary=True,
                ),
                self.messages[-1],
            ]
            self.compress_count += 1
            if self.verbose:
                print(
                    f"\n[Context:{self.label}] 触发压缩（兜底） | "
                    f"{before_tokens} -> {self.current_tokens()} tokens"
                )
            return

        last_ass_idx = -1
        for i in range(len(self.messages) - 1, last_user_idx, -1):
            if self.messages[i].msg_type == "assistant":
                last_ass_idx = i
                break

        before_tokens = self.current_tokens()
        new_messages: list[ContextMessage] = []

        # 段 1：最近 user 之前的内容 -> 提取历史摘要
        before_recent_user = self.messages[:last_user_idx]
        if before_recent_user:
            prior_summary = self.summarizer_fn(
                self._format_slice_for_summary(before_recent_user),
                "请将以下较早的历史对话提取为简洁摘要，保留核心背景、已确认结论和涉及的文件路径：",
            )
            new_messages.append(
                ContextMessage(
                    msg_type="assistant",
                    content=f"[历史对话摘要]\n{prior_summary}",
                    is_summary=True,
                )
            )

        # 段 2：最近 user 到最新 assistant 的内容 -> 提取当前任务与进展摘要
        end_idx = last_ass_idx if last_ass_idx != -1 else len(self.messages) - 1
        user_to_ass = self.messages[last_user_idx : end_idx + 1]
        task_summary = self.summarizer_fn(
            self._format_slice_for_summary(user_to_ass),
            "请将以下「当前用户任务及已执行的推理/工具调用过程」提取为结构化摘要，"
            "务必保留：1) 用户的原始目标与约束；2) 已读取的 Skill 规范要点或文件内容；3) 已完成的步骤与下一步计划：",
        )
        new_messages.append(
            ContextMessage(
                msg_type="user",
                content=f"[当前任务与执行过程摘要]\n{task_summary}",
                is_summary=True,
            )
        )

        # 段 3：如果最新 assistant 之后还有刚返回的 tool 结果，保留它以无缝衔接下一轮推理
        trailing_tools = self.messages[end_idx + 1 :]
        for t in trailing_tools:
            new_messages.append(t)

        self.messages = new_messages
        self.compress_count += 1
        after_tokens = self.current_tokens()
        if self.verbose:
            print(
                f"\n[Context:{self.label}] 触发压缩（场景：Assistant/Tool 之间，达到 {self.compress_ratio:.0%} 阈值）"
                f" | {before_tokens} -> {after_tokens} tokens（上限 {self.max_context_tokens}）"
            )

    def to_api_messages(self) -> list[dict[str, str]]:
        """
        将内部 (user / assistant / tool) 消息序列转换为 DeepSeek Chat Completions 所需的 messages。
        因为采用纯文本 ReAct 解析，tool 消息以 'Observation: ...' 作为 user 角色喂回模型。
        """
        api_msgs: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        for m in self.messages:
            if m.msg_type == "user":
                api_msgs.append({"role": "user", "content": m.content})
            elif m.msg_type == "assistant":
                api_msgs.append({"role": "assistant", "content": m.content})
            elif m.msg_type == "tool":
                api_msgs.append({"role": "user", "content": f"Observation:\n{m.content}"})
        return api_msgs
