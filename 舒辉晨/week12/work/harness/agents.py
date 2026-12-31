"""子代理：角色规格（agents/*.md）+ 注册表 + 派发器。

一个子代理 = 一份角色说明（system 提示）+ 一份工具白名单 + 步数上限。
派发时的隔离规则（对应「子代理只回结论」）：
  1. 全新的 ContextManager：看不到主对话历史，也不带技能索引，只拿到一份自包含的 task；
  2. 工具按角色的 tools 白名单裁剪，永远不含 dispatch_subagent（默认只允许 1 层，不搞套娃）；
  3. 有自己的 max_steps 上限，跑完只把最终答案交回主上下文（截到 MAX_SUBAGENT_CHARS）；
  4. 子代理的每一步都挂在父步骤 trace 的 tool_calls[i]["subagent"] 里，事后能翻账。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import AGENTS_DIR, MAX_SUBAGENT_CHARS, NUM_CTX, RESERVE
from .context import ContextManager
from .llm import OllamaClient, OllamaError

REQUIRED_FIELDS = ("name", "description", "when_to_use", "tools")
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)


@dataclass
class AgentSpec:
    name: str
    description: str
    when_to_use: str
    tools: list[str] = field(default_factory=list)
    max_steps: int = 4
    model: str = ""
    body: str = ""
    path: Path | None = None

    @property
    def body_tokens(self) -> int:
        from .config import est_tokens
        return est_tokens(self.body)


def parse_agent_file(path: Path) -> tuple[dict, str]:
    """拆出 frontmatter（yaml）与角色正文。缺字段、tools 不是列表都直接报错。"""
    text = path.read_text(encoding="utf-8")
    m = _FRONTMATTER.match(text)
    if not m:
        raise ValueError(f"{path}: 缺少 frontmatter（文件必须以 --- ... --- 开头）")
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: frontmatter 必须是键值对")
    missing = [k for k in REQUIRED_FIELDS if k not in meta]
    if missing:
        raise ValueError(f"{path}: frontmatter 缺少字段 {missing}")
    for k in ("name", "description", "when_to_use"):
        if not str(meta.get(k) or "").strip():
            raise ValueError(f"{path}: 字段 {k} 不能为空")
    if not isinstance(meta["tools"], list):
        raise ValueError(f"{path}: tools 必须是列表（可为空列表 []，表示这个角色不用工具）")
    meta["tools"] = [str(t).strip() for t in meta["tools"] if str(t).strip()]
    return meta, m.group(2).strip()


class AgentRegistry:
    def __init__(self, agents_dir: Path | None = None):
        self.agents_dir = Path(agents_dir or AGENTS_DIR)
        self.agents: dict[str, AgentSpec] = {}
        self.load()

    def load(self) -> None:
        self.agents = {}
        if not self.agents_dir.is_dir():
            return
        for path in sorted(self.agents_dir.glob("*.md")):
            meta, body = parse_agent_file(path)
            name = str(meta["name"]).strip()
            if name != path.stem:
                raise ValueError(f"{path}: name={name!r} 与文件名 {path.stem!r} 不一致")
            if name in self.agents:
                raise ValueError(f"{path}: 子代理重名 {name!r}")
            if not body:
                raise ValueError(f"{path}: 角色正文为空")
            self.agents[name] = AgentSpec(
                name=name,
                description=str(meta["description"]).strip(),
                when_to_use=str(meta["when_to_use"]).strip(),
                tools=meta["tools"],
                max_steps=max(1, int(meta.get("max_steps", 4))),
                model=str(meta.get("model") or "").strip(),
                body=body,
                path=path,
            )

    def names(self) -> list[str]:
        return list(self.agents)

    def get(self, name: str) -> AgentSpec | None:
        return self.agents.get(name)

    def index_block(self) -> str:
        """常驻主代理 system 的子代理索引：每个角色一行「是什么 + 何时派」。"""
        if not self.agents:
            return ""
        lines = ["## 可派发的子代理（用 dispatch_subagent(name, task) 派发）"]
        for spec in self.agents.values():
            desc = spec.description.rstrip("。")
            when = spec.when_to_use.rstrip("。")
            lines.append(f"- `{spec.name}` — {desc}。何时派：{when}")
        lines.append(
            "子代理在空白上下文里运行，看不到当前对话：task 必须自包含（目标、公司与年份、交付格式）。"
            "它只把最终结论交回来，中间工具结果不进你的上下文。"
        )
        return "\n".join(lines)


class SubagentDispatcher:
    """在主循环里执行 dispatch_subagent：起一个隔离的子循环，只把答案带回来。"""

    def __init__(self, client, tools, agents: AgentRegistry, *, skills=None, budget: int = NUM_CTX,
                 reserve: int = RESERVE, max_depth: int = 1, depth: int = 0, echo=print):
        self.client = client
        self.tools = tools
        self.agents = agents
        self.skills = skills
        self.budget = budget
        self.reserve = reserve
        self.max_depth = max_depth
        self.depth = depth
        self.echo = echo

    # ---- 失败也要给模型一句能看懂的话 ------------------------------------
    def _fail(self, message: str, name: str = "", task: str = "") -> dict:
        return {"ok": False, "content": message, "answer": "", "error": message,
                "name": name, "task": task, "steps": 0, "tool_calls": 0, "elapsed_ms": 0,
                "trace": None, "tools": []}

    def _client_for(self, spec: AgentSpec):
        model = getattr(self.client, "model", "")
        if not spec.model or spec.model == model:
            return self.client
        return OllamaClient(model=spec.model)

    def run(self, name: str, task: str) -> dict:
        from .loop import AgentLoop

        t0 = time.perf_counter()
        name, task = str(name or "").strip(), str(task or "").strip()
        if self.depth >= self.max_depth:
            return self._fail(f"已达最大派发深度 {self.max_depth}：子代理不能再派子代理。", name, task)
        if not name or not task:
            return self._fail("派发子代理需要 name（取自子代理索引）和 task（自包含的任务说明）。", name, task)
        spec = self.agents.get(name)
        if spec is None:
            return self._fail(f"没有子代理 {name!r}。可派发：{', '.join(self.agents.names()) or '（无）'}", name, task)
        missing = self.tools.missing(spec.tools)
        if missing:
            return self._fail(f"子代理 {name} 配置了不存在的工具：{', '.join(missing)}", name, task)

        sub_tools = self.tools.subset(spec.tools)
        ctx = ContextManager(None, budget=self.budget, reserve=self.reserve,
                             base_prompt=spec.body, include_skills=False)
        ctx.set_tool_tokens(sub_tools.schema_tokens(), sub_tools.names())

        # 默认只允许 1 层：子循环里不带派发器，也不给它 dispatch_subagent 工具
        nested = None
        if self.depth + 1 < self.max_depth:
            nested = SubagentDispatcher(self.client, self.tools, self.agents, skills=self.skills,
                                        budget=self.budget, reserve=self.reserve,
                                        max_depth=self.max_depth, depth=self.depth + 1, echo=self.echo)

        loop = AgentLoop(
            self._client_for(spec), ctx, sub_tools, skills=None,
            max_steps=spec.max_steps, trace_dir=None, on_context=None,
            echo=lambda *a, **k: self.echo("    " + (a[0] if a else "")),
            dispatcher=nested,
        )
        try:
            result = loop.run(task)
        except OllamaError as exc:
            return self._fail(f"子代理 {name} 调模型失败：{exc}", name, task)

        raw = result["answer"].strip()
        answer = raw
        if len(answer) > MAX_SUBAGENT_CHARS:
            answer = answer[:MAX_SUBAGENT_CHARS] + f"\n…（已截断，原长 {len(raw)} 字符）"
        content = f"[子代理 {name} 完成：{result['steps']} 步 / 工具调用 {result['tool_calls']} 次]\n{answer}"
        return {
            "ok": True, "content": content, "answer": answer, "error": "",
            "name": name, "task": task, "steps": result["steps"],
            "tool_calls": result["tool_calls"], "elapsed_ms": result["elapsed_ms"],
            "trace": result.get("trace"), "tools": sub_tools.names(),
            "elapsed_total_ms": int((time.perf_counter() - t0) * 1000),
        }
