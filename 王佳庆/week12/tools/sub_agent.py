"""
Sub-Agent 工具：在后台线程里跑一个独立的 ReAct 子循环，立即把控制权还给主 Agent。

为什么必须是「后台 + 轮询」而不是直接 await 一个子 Agent：
  主 Agent 的循环（harness/react.py）是「问模型 → 调工具 → 回填观察 → 再问模型」。
  如果 sub_agent 这个工具内部同步跑完一整条子循环，主 Agent 会卡在这一步几十秒，
  和调用一次很慢的 search_report 没有区别——表面上多了个「子 Agent」，
  实际上既没有并发，也没有把主窗口的上下文压力拆出去。
  所以这里把「启动」和「取结果」拆成同一个工具的两个 op：
    op=launch   只创建任务 + 起一个 daemon 线程，毫秒级返回 task_id；
    op=status   按 task_id 查进度/结果（不传 task_id 则列出最近的任务）。
  主 Agent 拿到 task_id 后可以继续查别的资料、回答用户，等需要结论时再 status 一次。

子 Agent 自己有一份独立的消息列表与工具清单（不含 sub_agent 与 recall_result）：
  - 不含 sub_agent：防止子 Agent 再开子 Agent 无限递归；
  - 不含 recall_result：外置句柄存在主线程的 thread-local 里，后台线程拿不到。
  其余工具（检索、图谱、读文件、记忆等）全部可用；记忆库没绑定时会回退到默认库。

结果存进程内字典，服务重启即清空；同时保留最近 MAX_TASKS 条，防止长跑漏内存。
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime

# 子 Agent 不允许调用的工具：防递归 + 避免访问主线程 thread-local
EXCLUDED_TOOLS = {"sub_agent", "recall_result"}
MAX_TASKS = 100
MAX_STEPS_LIMIT = 8
STEP_OBS_CHARS = 300

_LOCK = threading.RLock()
_TASKS: dict[str, "SubAgentTask"] = {}


@dataclass
class SubAgentTask:
    """一次后台子任务的全部状态。锁内读写，status/answer 由后台线程更新。"""

    task_id: str
    question: str
    max_steps: int
    status: str = "running"                # running / done / error
    answer: str = ""
    steps: list[dict] = field(default_factory=list)
    error: str = ""
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    finished_at: str = ""
    elapsed_ms: int = 0

    def brief(self) -> dict:
        """给主 Agent 看的精简视图：步骤里的观察截断，避免把子窗口塞回主窗口。"""
        return {
            "task_id": self.task_id,
            "question": self.question,
            "status": self.status,
            "max_steps": self.max_steps,
            "answer": self.answer,
            "error": self.error,
            "steps": self.steps,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_ms": self.elapsed_ms,
        }


def _system_prompt() -> str:
    now = datetime.now()
    weekdays = "一二三四五六日"
    return (
        "你是一名投研子 Agent，负责独立完成主 Agent 分派的一项子任务，"
        "并把结论回报给主 Agent（你看不到主 Agent 的对话历史）。\n"
        f"今天是 {now.strftime('%Y-%m-%d')}（星期{weekdays[now.weekday()]}）。\n"
        "工作原则：\n"
        "1. 涉及具体数字必须调用工具从年报里取，绝不凭记忆或推测回答；"
        "回答时写明数据来源（公司、年份、页码）。\n"
        "2. 工具失败时如实说明查不到及原因，不要编造。\n"
        "3. 分步调用工具，每步只做一件事；同一调用连续失败两次就换参数或换工具。\n"
        "4. 不做投资建议、不预测涨跌。\n"
        "5. 结论要简明、可直接被主 Agent 引用；没查到的部分明确说明。"
    )


def _trim_tasks() -> None:
    """只保留最近 MAX_TASKS 条，优先淘汰已完成/失败的旧任务。"""
    if len(_TASKS) <= MAX_TASKS:
        return
    overflow = len(_TASKS) - MAX_TASKS
    finished = [k for k, t in _TASKS.items() if t.status != "running"]
    for k in finished[:overflow]:
        _TASKS.pop(k, None)
    for k in list(_TASKS)[:max(0, len(_TASKS) - MAX_TASKS)]:
        _TASKS.pop(k, None)


def _run_task(task: SubAgentTask, timeout: float) -> None:
    """后台线程主体：跑一条精简的 ReAct 循环，结果写回 task。绝不向外抛异常。"""
    from common import llm_client
    from tools import registry

    started = time.perf_counter()
    tools = [s for s in registry.get_python_schema()
             if s["function"]["name"] not in EXCLUDED_TOOLS]
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": task.question},
    ]

    try:
        for step_no in range(1, task.max_steps + 1):
            msg, _usage = llm_client.chat(messages, tools=tools, timeout=timeout)
            tool_calls = getattr(msg, "tool_calls", None)

            if not tool_calls:
                task.answer = (msg.content or "").strip() or "（子 Agent 未给出文字结论）"
                task.status = "done"
                return

            # 与 harness/react.py 一致：assistant 的整体 tool_calls 先回填一次，
            # 再逐条追加 tool 消息，否则下一轮请求的消息序列不合法。
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name,
                                     "arguments": tc.function.arguments or "{}"},
                    }
                    for tc in tool_calls
                ],
            })

            for tc in tool_calls:
                name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError as e:
                    args = {}
                    res = {"ok": False, "content": f"参数不是合法 JSON：{e}",
                           "error_type": "exec_error", "latency_ms": 0}
                else:
                    res = registry.dispatch(name, args)

                obs = res.get("content", "") or ""
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": obs,
                })
                with _LOCK:
                    task.steps.append({
                        "step": step_no,
                        "tool": name,
                        "args": args,
                        "ok": bool(res.get("ok")),
                        "error_type": res.get("error_type"),
                        "latency_ms": int(res.get("latency_ms") or 0),
                        "observation": obs[:STEP_OBS_CHARS],
                    })

        # 步数用尽：把 already collected 的步骤交回主 Agent，让它知道子任务做到哪一步
        task.answer = (f"（子 Agent 已用完 {task.max_steps} 步工具调用，未形成最终结论；"
                       "可参考 steps 中已查到的信息，或换一个更聚焦的子任务重试。）")
        task.status = "done"
    except Exception as e:
        task.status = "error"
        task.error = f"{type(e).__name__}: {e}"
    finally:
        task.finished_at = datetime.now().isoformat(timespec="seconds")
        task.elapsed_ms = int((time.perf_counter() - started) * 1000)


def launch_subagent(question: str, max_steps: int = 4, timeout: float = 90.0) -> dict:
    """启动后台子任务，立即返回；不等待子 Agent 跑完。"""
    q = (question or "").strip()
    if not q:
        return {"ok": False, "content": "sub_agent(op='launch') 需要 question。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}
    try:
        steps = max(1, min(int(max_steps or 4), MAX_STEPS_LIMIT))
        tmo = max(5.0, min(float(timeout or 90.0), 600.0))
    except (TypeError, ValueError):
        return {"ok": False, "content": "max_steps / timeout 必须是数字。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    started = time.perf_counter()
    task = SubAgentTask(task_id="sa-" + uuid.uuid4().hex[:8], question=q, max_steps=steps)
    with _LOCK:
        _TASKS[task.task_id] = task
        _trim_tasks()

    # daemon=True：子任务不该拖住进程退出；主 Agent 与多个子 Agent 可并行推进
    threading.Thread(target=_run_task, args=(task, tmo), daemon=True,
                     name=f"subagent-{task.task_id}").start()

    elapsed = int((time.perf_counter() - started) * 1000)
    return {
        "ok": True,
        "content": (
            f"【子 Agent 已启动】task_id={task.task_id}，状态=running。\n"
            f"它在后台独立执行，不会阻塞你；可以继续做别的事，"
            f"需要结果时调用 sub_agent(op='status', task_id='{task.task_id}') 查询。"
        ),
        "error_type": None,
        "latency_ms": elapsed,
        "data": {"task_id": task.task_id, "status": task.status, "question": q},
    }


def get_status(task_id: str = "", limit: int = 10) -> dict:
    """查单个子任务的状态与结果；不传 task_id 则列出最近若干条。"""
    tid = (task_id or "").strip().strip('"\'')
    with _LOCK:
        if tid:
            task = _TASKS.get(tid)
            if task is None:
                return {"ok": False, "content": f"子任务 {tid} 不存在或已过期。",
                        "error_type": "empty", "latency_ms": 0, "data": None}
            info = task.brief()
            status = task.status
        else:
            tasks = list(_TASKS.values())[-max(1, min(int(limit or 10), 50)):]
            info = {"tasks": [t.brief() for t in reversed(tasks)]}
            status = "list"

    if status == "running":
        body = f"【子 Agent {tid}】状态=running，仍在后台执行，稍后再查。"
    elif status == "error":
        body = f"【子 Agent {tid}】状态=error：{info['error']}"
    elif status == "done":
        steps = info.get("steps") or []
        body = (f"【子 Agent {tid}】状态=done（{len(steps)} 步，{info['elapsed_ms']}ms）\n"
                f"子任务：{info['question']}\n"
                f"结论：{info['answer']}")
    else:
        rows = info["tasks"]
        if not rows:
            body = "【子 Agent 列表】暂无任务。"
        else:
            body = f"【子 Agent 列表】共 {len(rows)} 条（最新在前）\n" + "\n".join(
                f"- {t['task_id']} [{t['status']}] {t['question'][:60]}" for t in rows
            )

    return {"ok": True, "content": body, "error_type": None,
            "latency_ms": 0, "data": info}


def sub_agent(op: str = "launch", question: str = "", task_id: str = "",
              max_steps: int = 4, timeout: float = 90.0, limit: int = 10) -> dict:
    """给 registry.dispatch 的统一入口：launch / status / list。"""
    action = (op or "launch").strip().lower()
    if action == "launch":
        return launch_subagent(question, max_steps=max_steps, timeout=timeout)
    if action in ("status", "list"):
        return get_status(task_id if action == "status" else "", limit=limit)
    return {"ok": False,
            "content": f"未知的 op：{op}。只支持 launch / status / list。",
            "error_type": "bad_args", "latency_ms": 0, "data": None}
