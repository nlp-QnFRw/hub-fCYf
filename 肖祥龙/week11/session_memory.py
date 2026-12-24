"""保存当前会话的原始问答，并为模型构造有预算限制的上下文。"""

import json
from collections.abc import Callable
from dataclasses import dataclass


CONTEXT_LIMIT = 256_000
COMPRESSION_THRESHOLD = 128_000
MAX_REPLY_TOKENS = 2500
FRAMING_RESERVE = 4096
SUMMARY_BYTES = 12_000
SUMMARY_CHUNK_CHARS = 20_000


class ContextLimitError(RuntimeError):
    """当前请求无法放入会话窗口。"""


def message_cost(message: dict) -> int:
    return len(json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")) + 32


def context_cost(messages: list[dict], tools: list[dict]) -> int:
    """按 UTF-8 字节保守估算，并为服务端模板和输出预留空间。"""
    return FRAMING_RESERVE + MAX_REPLY_TOKENS + sum(map(message_cost, messages + tools))


@dataclass
class Turn:
    question: str
    answer: str | None = None

    def messages(self) -> list[dict]:
        result = [{"role": "user", "content": self.question}]
        if self.answer is not None:
            result.append({"role": "assistant", "content": self.answer})
        return result


class SessionMemory:
    def __init__(self, limit: int = CONTEXT_LIMIT):
        if not FRAMING_RESERVE + MAX_REPLY_TOKENS < limit <= CONTEXT_LIMIT:
            raise ValueError("会话预算必须容纳输出和消息格式开销，且不能超过 256k")
        self.limit = limit
        self.turns: list[Turn] = []
        self.summary = ""
        self.summarized_turns = 0

    def start_turn(self, question: str) -> Turn:
        turn = Turn(question)
        self.turns.append(turn)
        return turn

    def context(
        self,
        system: dict,
        active: list[dict],
        tools: list[dict],
        summarize: Callable[[str, str], str],
    ) -> list[dict]:
        active_cost = context_cost([system, *active], tools)
        budget = self.limit - active_cost
        if budget < 0:
            raise ContextLimitError("当前问题与工具内容超出上下文预算，请缩小问题范围")
        if budget < 512:
            return [system, *active]

        history = [turn.messages() for turn in self.turns[self.summarized_turns:-1]]
        costs = [sum(map(message_cost, messages)) for messages in history]
        history_cost = sum(costs)
        summary_message = self._summary_message(budget)
        summary_cost = message_cost(summary_message) if summary_message else 0
        compression_budget = max(0, min(self.limit, COMPRESSION_THRESHOLD) - active_cost)
        if history and history_cost + summary_cost >= compression_budget:
            # 一次压缩较早的一段对话，为后续多轮问答留出余量。
            recent_budget = (
                compression_budget - min(24_000, compression_budget // 8)
                - min(SUMMARY_BYTES + 128, compression_budget // 4)
            )
            count = 0
            for cost in costs:
                if history_cost <= recent_budget:
                    break
                history_cost -= cost
                count += 1
            self._compress(count, summarize)
            history = history[count:]

        result = [system]
        summary_message = self._summary_message(budget - history_cost)
        if summary_message:
            result.append(summary_message)
        for messages in history:
            result.extend(messages)
        result.extend(active)
        return result

    def _summary_message(self, budget: int) -> dict | None:
        text = self.summary.encode("utf-8")[:max(0, budget - 128)].decode("utf-8", errors="ignore")
        while text:
            message = {"role": "assistant", "content": f"较早的会话摘要（用于回顾）：\n{text}"}
            if message_cost(message) <= budget:
                return message
            text = text[:len(text) // 2]
        return None

    def _compress(self, count: int, summarize: Callable[[str, str], str]) -> None:
        end = self.summarized_turns + count
        summary = self.summary
        transcript = "\n\n".join(
            f"第 {i + 1} 轮\n用户问题：{self.turns[i].question}\n助手答案：{self.turns[i].answer or '（未回答）'}"
            for i in range(self.summarized_turns, end)
        )
        for offset in range(0, len(transcript), SUMMARY_CHUNK_CHARS):
            updated = summarize(summary, transcript[offset:offset + SUMMARY_CHUNK_CHARS]).strip()
            if not updated:
                raise ContextLimitError("会话压缩未返回摘要，请重试")
            summary = updated.encode("utf-8")[:SUMMARY_BYTES].decode("utf-8", errors="ignore")
        self.summary = summary
        self.summarized_turns = end
