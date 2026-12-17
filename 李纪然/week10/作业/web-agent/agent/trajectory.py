"""轨迹数据结构：一次问答里每一步调用了什么、拿到什么、花了多久。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Step:
    step: int
    thought: str
    tool: str
    args: dict
    observation: str
    ok: bool
    error_type: str | None
    latency_ms: int
    tokens: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    question: str
    mode: str = "function_call"
    final_answer: str = ""
    steps: list[Step] = field(default_factory=list)
    total_ms: int = 0
    total_tokens: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0})

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["step_count"] = self.step_count
        d["error_count"] = self.error_count
        return d
