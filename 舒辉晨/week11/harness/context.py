"""上下文组装：system + 技能索引 + 工具 schema + 历史，逐块报账，超阈值按整轮裁剪。"""
from __future__ import annotations

import json
from datetime import date

from .config import NUM_CTX, RESERVE, est_tokens
from .skills import SkillRegistry

SYSTEM_BASE = """你是一个本地运行的个人助理（harness 驱动，模型跑在本机 Ollama 上）。
今天是 {today}。

工作方式：
1. 先看技能索引：命中某个技能时，调用 read_skill 读取正文，再严格按正文的步骤与红线执行。
2. 需要读文件、算数、跑代码、写文件时用工具；不要凭空编造数字或文件内容。
3. 技能正文里要求写文件（write_file）的，必须真的调用工具写，不能只在回答里贴正文。
4. 回答先给结论再给依据；工具失败就如实说明，不要假装成功。"""


class ContextManager:
    """维护一段对话的 history，并回答「这一轮发出去的消息是什么」。

    裁剪规则只有一条：以「一条 user 消息 + 它之后的 assistant/tool 消息」为一轮，
    超阈值时整轮丢弃最旧的轮次——不拆散「一次工具调用和它的结果」，也不丢用户原话。
    """

    def __init__(self, skills: SkillRegistry, budget: int = NUM_CTX, reserve: int = RESERVE):
        self.skills = skills
        self.budget = budget
        self.reserve = reserve
        self.threshold = int((budget - reserve) * 0.8)
        self.history: list[dict] = []
        self.pinned: list[str] = []      # 本轮临时注入的 system 块（规则命中的技能正文）
        self.tool_tokens = 0
        self.tool_names: list[str] = []

    # ---- 写入 ------------------------------------------------------------
    def set_tool_tokens(self, n: int, names: list[str] | None = None) -> None:
        self.tool_tokens = n
        self.tool_names = list(names or [])

    def set_pinned(self, blocks: list[str]) -> None:
        self.pinned = list(blocks)

    def add_user(self, text: str) -> None:
        self.history.append({"role": "user", "content": text})

    def add_assistant(self, content: str, tool_calls: list[dict] | None = None) -> None:
        msg: dict = {"role": "assistant", "content": content or ""}
        if tool_calls:
            msg["tool_calls"] = [
                {"function": {"name": c["name"], "arguments": c.get("arguments") or {}}}
                for c in tool_calls
            ]
        self.history.append(msg)

    def add_tool(self, name: str, content: str) -> None:
        self.history.append({"role": "tool", "name": name, "content": content})

    # ---- 组装 ------------------------------------------------------------
    def build(self) -> tuple[list[dict], dict]:
        base = SYSTEM_BASE.format(today=date.today().isoformat())
        if self.tool_names:
            base += (
                "\n\n可调用的工具只有：" + "、".join(self.tool_names)
                + "。技能索引里的名字不是工具，读取技能正文一律用 read_skill(name)。"
            )
        index = self.skills.index_block()
        pinned = "\n\n".join(self.pinned)

        fixed = {
            "system": est_tokens(base),
            "skill_index": est_tokens(index),
            "tools": self.tool_tokens,
            "pinned": est_tokens(pinned),
        }
        fixed_total = sum(fixed.values())

        rounds = self._rounds()
        dropped = 0
        while len(rounds) > 1 and fixed_total + self._hist_tokens(rounds) > self.threshold:
            rounds.pop(0)
            dropped += 1
        history_tokens = self._hist_tokens(rounds)

        system = "\n\n".join(x for x in (base, index, pinned) if x)
        messages = [{"role": "system", "content": system}]
        for r in rounds:
            messages.extend(r)

        total = fixed_total + history_tokens
        report = {
            **fixed,
            "history": history_tokens,
            "total": total,
            "budget": self.budget,
            "pct": round(total * 100 / self.budget, 1) if self.budget else 0.0,
            "threshold": self.threshold,
            "dropped_rounds": dropped,
        }
        return messages, report

    # ---- 内部 ------------------------------------------------------------
    def _rounds(self) -> list[list[dict]]:
        rounds: list[list[dict]] = []
        for msg in self.history:
            if msg["role"] == "user" or not rounds:
                rounds.append([msg])
            else:
                rounds[-1].append(msg)
        return rounds

    @staticmethod
    def _msg_tokens(msg: dict) -> int:
        n = est_tokens(msg.get("content") or "") + 4  # 4: 角色与分隔符的粗略开销
        if msg.get("tool_calls"):
            n += est_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
        return n

    def _hist_tokens(self, rounds: list[list[dict]]) -> int:
        return sum(self._msg_tokens(m) for r in rounds for m in r)
