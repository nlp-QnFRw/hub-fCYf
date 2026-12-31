"""上下文组装：system + 技能索引 + 子代理索引 + 工具 schema + 注入 + 历史，逐块报账，超阈值按整轮裁剪。

与 week11 版本的差别只有一处：多了「子代理索引」块（可派发角色的一行说明，常驻主代理 system），
以及允许给子代理换一份 base_prompt、关掉技能索引（子代理只看自己的角色说明，不带主对话历史）。
"""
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
4. 有多步任务或需要查年报/图谱数据时，可以派发子代理（见下方子代理索引）：
   把自包含的任务说清楚交给它，子代理只在结论里给你要的结果；它的中间过程不进你的上下文。
   子代理交回的数字与出处要原样引用，不要自行换算单位（如改写为亿元）、不要补充它没给的数字。
5. 回答先给结论再给依据；工具失败就如实说明，不要假装成功。"""


class ContextManager:
    """维护一段对话的 history，并回答「这一轮发出去的消息是什么」。

    裁剪规则只有一条：以「一条 user 消息 + 它之后的 assistant/tool 消息」为一轮，
    超阈值时整轮丢弃最旧的轮次——不拆散「一次工具调用和它的结果」，也不丢用户原话。
    """

    def __init__(self, skills: SkillRegistry | None = None, budget: int = NUM_CTX,
                 reserve: int = RESERVE, base_prompt: str | None = None,
                 include_skills: bool = True):
        self.skills = skills
        self.budget = budget
        self.reserve = reserve
        self.threshold = int((budget - reserve) * 0.8)
        self.base_prompt = base_prompt or SYSTEM_BASE
        self.include_skills = include_skills and skills is not None
        self.agent_index = ""            # 可派发子代理的索引块（只有主代理会有）
        self.history: list[dict] = []
        self.pinned: list[str] = []      # 本轮临时注入的 system 块（规则命中的技能正文）
        self.tool_tokens = 0
        self.tool_names: list[str] = []

    # ---- 写入 ------------------------------------------------------------
    def set_tool_tokens(self, n: int, names: list[str] | None = None) -> None:
        self.tool_tokens = n
        self.tool_names = list(names or [])

    def set_agent_index(self, text: str) -> None:
        self.agent_index = text or ""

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
    def _system_text(self) -> str:
        base = self.base_prompt.replace("{today}", date.today().isoformat())
        if self.tool_names:
            base += "\n\n可调用的工具只有：" + "、".join(self.tool_names) + "。"
            if "dispatch_subagent" in self.tool_names:
                base += ("技能名和子代理名都不是工具名：读技能正文用 read_skill(name)，"
                         "派子代理用 dispatch_subagent(name, task)。")
            elif "read_skill" in self.tool_names:
                base += "技能名不是工具名：读技能正文用 read_skill(name)。"
            else:
                base += "没有列出的名字都不是工具。"
        return base

    def build(self) -> tuple[list[dict], dict]:
        base = self._system_text()
        index = self.skills.index_block() if self.include_skills else ""
        pinned = "\n\n".join(self.pinned)

        fixed = {
            "system": est_tokens(base),
            "skill_index": est_tokens(index),
            "agent_index": est_tokens(self.agent_index),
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

        system = "\n\n".join(x for x in (base, index, self.agent_index, pinned) if x)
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
