"""Agent 主循环：问 → 执行 → 回填，直到模型不再要工具；每步把账本与轨迹记下来。

与 week11 版本的差别：
  - 工具调用里遇到 dispatch_subagent 时不走普通工具，而是交给 SubagentDispatcher 起一个隔离子循环；
  - 子代理的轨迹（steps / 工具调用 / token）挂在父步骤的 tool_calls[i]["subagent"] 里，一起落盘；
  - run() 的返回值多带一份完整 trace，供上层编排（如团队流程）直接读。
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from .config import MAX_STEPS, TRACES_DIR
from .context import ContextManager
from .llm import OllamaClient
from .skills import SkillRegistry
from .tools import ToolRegistry


class AgentLoop:
    def __init__(
        self,
        client: OllamaClient,
        ctx: ContextManager,
        tools: ToolRegistry,
        skills: SkillRegistry | None = None,
        max_steps: int = MAX_STEPS,
        trace_dir: Path | None = TRACES_DIR,
        on_context=None,
        echo=print,
        dispatcher=None,
    ):
        self.client = client
        self.ctx = ctx
        self.tools = tools
        self.skills = skills
        self.max_steps = max_steps
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.on_context = on_context
        self.echo = echo
        self.dispatcher = dispatcher

    def run(self, query: str, auto_skill: bool = False) -> dict:
        """auto_skill=True：规则命中 trigger 时由 harness 直接把正文注入 system（不走 read_skill）。"""
        t0 = time.perf_counter()
        matched = self.skills.match(query) if (auto_skill and self.skills) else []
        self.ctx.set_pinned([
            f"## 已命中技能（规则注入，无需再调 read_skill）：{sk.name}\n\n{sk.body}"
            for sk in matched
        ])
        self.ctx.add_user(query)

        steps: list[dict] = []
        answer = ""
        seen: dict[tuple, str] = {}   # 本次 run 内已成功执行过的调用，用于拦截「原地打转」的重复调用
        for i in range(1, self.max_steps + 1):
            messages, report = self.ctx.build()
            if self.on_context:
                self.on_context(i, messages, report)
            reply = self.client.chat(messages, tools=self.tools.schemas())

            step = {
                "step": i,
                "est_prompt_tokens": report["total"],
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "duration_ms": reply.duration_ms,
                "tool_calls": [],
                "report": report,
            }
            steps.append(step)

            if not reply.tool_calls:
                answer = reply.content.strip() or "（模型返回了空回答；看轨迹确认是否卡在工具调用上）"
                self.ctx.add_assistant(answer)
                break

            self.ctx.add_assistant(reply.content or "", reply.tool_calls)
            for call in reply.tool_calls:
                name, args = call["name"], call.get("arguments") or {}
                key = (name, json.dumps(args, ensure_ascii=False, sort_keys=True))
                repeated = key in seen
                sub_info = None
                if repeated:
                    # 同样的调用已经成功跑过：不重复执行、也不再往窗口里塞一份同样的长结果
                    result = f"重复调用：参数与上一次完全相同，结果已在上下文中（{len(seen[key])} 字符）。" \
                             "不要重复调用，直接基于已有结果继续。"
                    ok = True
                elif name == "dispatch_subagent" and self.dispatcher is not None:
                    sub_name, sub_task = str(args.get("name") or ""), str(args.get("task") or "")
                    self.echo(f"    ⇢ 派发子代理 {sub_name}：{sub_task[:70]}")
                    sub_info = self.dispatcher.run(sub_name, sub_task)
                    result, ok = sub_info["content"], sub_info["ok"]
                    if ok:
                        self.echo(
                            f"    ⇠ 子代理 {sub_name} 返回：{sub_info['steps']} 步 / "
                            f"{sub_info['tool_calls']} 次工具调用 / {sub_info['elapsed_total_ms'] / 1000:.1f}s"
                        )
                else:
                    result, ok = self.tools.call(name, args)
                if ok and not repeated:
                    seen[key] = result
                self.ctx.add_tool(name, result)
                record = {
                    "name": name,
                    "arguments": args,
                    "ok": ok,
                    "repeated": repeated,
                    "result_chars": len(result),
                    "result_preview": result[:200],
                }
                if sub_info is not None:
                    record["subagent"] = {k: v for k, v in sub_info.items() if k != "content"}
                step["tool_calls"].append(record)
                flag = "↺ 重复调用，已拦下" if repeated else ("✓" if ok else "✗")
                self.echo(f"    → {name}({json.dumps(args, ensure_ascii=False)[:120]})  {flag} {len(result)} 字符")
        else:
            answer = f"（达到最大步数 {self.max_steps}，仍未得到最终回答）"
            self.ctx.add_assistant(answer)

        elapsed = int((time.perf_counter() - t0) * 1000)
        trace = {
            "query": query,
            "model": getattr(self.client, "model", ""),
            "think": getattr(self.client, "think", False),
            "auto_skill": auto_skill,
            "injected_skills": [s.name for s in matched],
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_ms": elapsed,
            "steps": steps,
            "answer": answer,
        }
        trace_path = self._save_trace(trace)
        return {
            "answer": answer,
            "steps": len(steps),
            "tool_calls": sum(len(s["tool_calls"]) for s in steps),
            "elapsed_ms": elapsed,
            "trace_path": str(trace_path) if trace_path else None,
            "trace": trace,
            "last_report": steps[-1]["report"] if steps else None,
        }

    def _save_trace(self, trace: dict) -> Path | None:
        if not self.trace_dir:
            return None
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        path = self.trace_dir / f"trace_{datetime.now():%Y%m%d_%H%M%S}.json"
        path.write_text(json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
