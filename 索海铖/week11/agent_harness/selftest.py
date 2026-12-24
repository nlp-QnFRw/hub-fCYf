"""
离线自测：真技能 + 真工具 + 假模型，不联网、不需要 API Key。

覆盖三件事：
  1. 技能注册表能从 official-lesson/.qoder/skills 发现 summarize-course-pptx；
  2. 工具可用：list_dir / read_file / search_files / load_skill / extract_pptx，
     并且越界路径、未知工具、未知技能都返回结构化失败；
  3. ReAct 循环的消息序列合法（assistant 带 tool_calls → tool 带 tool_call_id），
     步数用尽时会走「只准说话」的收尾调用。

用法：
  python agent_harness/main.py --selftest
  python agent_harness/selftest.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from agent_harness import llm  # noqa: E402
from agent_harness.react import run_agent  # noqa: E402
from agent_harness.skills import SkillRegistry, default_skills_dir  # noqa: E402
from agent_harness.tools import ToolBox, workspace_root  # noqa: E402

ok = 0
fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}  {detail}")


def tool_call(cid: str, name: str, args: str):
    return SimpleNamespace(id=cid, type="function",
                           function=SimpleNamespace(name=name, arguments=args))


def main() -> int:
    workspace = workspace_root()
    skills_dir = default_skills_dir(workspace)
    registry = SkillRegistry(skills_dir)
    toolbox = ToolBox(registry, workspace)

    print("[1] 技能注册表")
    names = registry.names()
    check("发现 summarize-course-pptx", "summarize-course-pptx" in names, str(names))
    index = registry.index_block()
    check("索引块含技能名与触发说明", "summarize-course-pptx" in index and "何时用" in index)
    body = registry.load("summarize-course-pptx")
    check("正文可加载且含工作流", "工作流" in body and "extract_pptx_text.py" in body,
          body[:80])

    print("[2] 工具")
    r = toolbox.dispatch("list_dir", {"path": "."})
    check("list_dir 列出工作区", r["ok"] and "week11_记忆与技能.pptx" in r["content"], r["content"][:120])

    r = toolbox.dispatch("read_file", {"path": "week11_记忆与技能_要点总结.md",
                                       "start_line": 1, "end_line": 3})
    check("read_file 带行号返回", r["ok"] and "1: " in r["content"] and "共 " in r["content"],
          r["content"][:120])

    r = toolbox.dispatch("search_files", {"pattern": "extract_pptx_text", "path": "agent_harness"})
    check("search_files 命中本 harness", r["ok"] and "tools.py" in r["content"], r["content"][:160])

    r = toolbox.dispatch("load_skill", {"name": "summarize-course-pptx"})
    check("load_skill 返回正文", r["ok"] and "工作流" in r["content"] and "[技能名]" in r["content"])
    check("load_skill 附带工具名对照", "[工具名对照]" in r["content"] and "list_dir" in r["content"])

    r = toolbox.dispatch("extract_pptx", {"pptx": "week11_记忆与技能.pptx", "pages": "1,3-4"})
    check("extract_pptx 按页序抽取",
          r["ok"] and "===== PAGE 1 =====" in r["content"] and "===== PAGE 4 =====" in r["content"]
          and "===== PAGE 2 =====" not in r["content"], r["content"][:160])

    r = toolbox.dispatch("read_file", {"path": "../outside.txt"})
    check("越界路径被拒", not r["ok"] and r["error_type"] == "exec_error", str(r))

    r = toolbox.dispatch("load_skill", {"name": "no_such_skill"})
    check("未知技能结构化失败", not r["ok"] and "可用技能" in r["content"], r["content"][:80])

    r = toolbox.dispatch("no_such_tool", {})
    check("未知工具结构化失败", not r["ok"] and r["error_type"] == "exec_error", str(r))

    print("[3] ReAct 循环（假模型 + 真工具）")
    real_chat = llm.chat
    script = [
        {"msg": SimpleNamespace(content="先加载技能", tool_calls=[
            tool_call("c1", "load_skill", '{"name":"summarize-course-pptx"}')])},
        {"msg": SimpleNamespace(content="", tool_calls=[
            tool_call("c2", "extract_pptx", '{"pptx":"week11_记忆与技能.pptx","pages":"1-2"}')])},
        {"msg": SimpleNamespace(content="这是最终总结。", tool_calls=None)},
    ]
    seen = []

    def fake_chat(messages, tools=None, **kw):
        seen.append([dict(m) for m in messages])
        return script.pop(0)["msg"], {"prompt": 100, "completion": 20}

    llm.chat = fake_chat
    try:
        events = []
        traj = run_agent("总结 week11 课件", toolbox, emit=events.append, max_steps=6)
    finally:
        llm.chat = real_chat

    check("拿到最终答案", traj.final_answer == "这是最终总结。", traj.final_answer)
    check("记了 2 步且都成功", traj.step_count == 2 and traj.error_count == 0,
          str([(s.tool, s.ok) for s in traj.steps]))
    check("工具真的执行（观察里有 PAGE 1）",
          "===== PAGE 1 =====" in traj.steps[1].observation)
    kinds = [e["type"] for e in events]
    check("事件流完整", all(k in kinds for k in ("start", "tool_start", "step", "final")), str(kinds))

    second = seen[1]
    check("第二轮 assistant 带 tool_calls", any(m.get("tool_calls") for m in second))
    check("第二轮 tool 带 tool_call_id",
          any(m.get("role") == "tool" and m.get("tool_call_id") == "c1" for m in second))
    third = seen[2]
    check("第三轮含两条 tool 结果", sum(1 for m in third if m.get("role") == "tool") == 2,
          str([m.get("role") for m in third]))

    print("[4] 步数用尽 → 只准说话的收尾调用")
    calls = {"n": 0}

    def looping_chat(messages, tools=None, **kw):
        calls["n"] += 1
        if tools:  # 正常轮总是要求调工具
            return (SimpleNamespace(content="", tool_calls=[
                tool_call(f"x{calls['n']}", "list_dir", '{"path":"."}')]),
                    {"prompt": 50, "completion": 5})
        # 收尾轮 tools=None：只说话
        return SimpleNamespace(content="收尾总结。", tool_calls=None), {"prompt": 50, "completion": 5}

    llm.chat = looping_chat
    try:
        traj2 = run_agent("一直调工具", toolbox, max_steps=2)
    finally:
        llm.chat = real_chat

    check("恰好跑满 2 步", traj2.step_count == 2, str(traj2.step_count))
    check("收尾回答被采纳", traj2.final_answer == "收尾总结。", traj2.final_answer)

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
