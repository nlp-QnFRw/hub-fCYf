"""异步 Subagent 小队调度器（week12 高阶拓展）。

对应「作业与高阶拓展-20261227-下午.md」里的 AI 自拟拓展 V1–V7：
- spawn 只登记 + 入队 + 起后台线程，立即返回 agent_id/status，不在调用线程里 join；
- 每个子代理跑一个独立 Harness（独立 messages / 工具表 / 预算），
  中间轨迹只写 outbox/<agent_id>.jsonl；
- 完成后写收件箱；主 Harness 在下一轮通过 drain_notifications() 注入一次；
- 深度、max_steps、timeout、max_active、cancel 全部在调度器强制；
- 任何失败/超时/超步/取消都有终态与结果，不静默丢失。

线程模型：
- 每个 running 子代理一个 daemon 线程（_run_agent）；
- 每个 running 子代理一个 daemon Timer（到点触发 timeout，协作式取消）；
- 共享状态用 RLock + Condition 保护；
- Python 不能强杀线程：超时/取消只是把状态置为终态并 set cancel_event，
  child Harness 在下一轮/下一个工具前检查 cancel_event 与 deadline 后退出。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import threading
import time
from typing import Any, Callable, Iterable, Optional

from .events import utc_now_iso
from .tool import ToolRegistry


TERMINAL_STATUSES = frozenset({"completed", "failed", "timeout", "exceeded", "cancelled"})
ACTIVE_STATUSES = frozenset({"queued", "running"})

DEFAULT_DENIED_TOOLS: dict[str, str] = {
    "spawn_agent": "depth_exceeded",
    "wait_agent": "not_allowed",
    "cancel_agent": "not_allowed",
    "list_agents": "not_allowed",
}


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return (
        datetime.fromtimestamp(ts, timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _result_payload(agent_id: str, status: str, summary: str, steps: int, elapsed_ms: int) -> dict[str, Any]:
    """主上下文唯一能看到的子代理终态结构：固定五字段。"""
    return {
        "id": agent_id,
        "status": status,
        "summary": summary,
        "steps": int(steps),
        "elapsed_ms": int(elapsed_ms),
    }


@dataclass
class SubagentRecord:
    id: str
    task: str
    name: str
    depth: int
    parent_id: Optional[str]
    max_steps: int
    timeout: float
    model: Optional[str]
    created_at: float
    status: str = "queued"
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    steps: int = 0
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    delivered: bool = False
    slot_held: bool = False
    cancel_event: threading.Event = field(default_factory=threading.Event)
    timer: Optional[threading.Timer] = None
    thread: Optional[threading.Thread] = None

    def elapsed_ms(self) -> int:
        if self.started_at is None:
            return 0
        end = self.finished_at if self.finished_at is not None else time.time()
        return max(0, int(round((end - self.started_at) * 1000)))

    def snapshot(self, *, include_result: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "task": self.task,
            "depth": self.depth,
            "parent_id": self.parent_id,
            "status": self.status,
            "steps": self.steps,
            "max_steps": self.max_steps,
            "timeout": self.timeout,
            "model": self.model,
            "created_at": _iso(self.created_at),
            "started_at": _iso(self.started_at),
            "finished_at": _iso(self.finished_at),
            "elapsed_ms": self.elapsed_ms(),
            "delivered": self.delivered,
        }
        if include_result:
            data["result"] = dict(self.result) if self.result is not None else None
            data["error"] = self.error
        return data


class SubagentManager:
    """异步子代理小队调度器（线程版）。

    依赖注入：
    - llm_factory(model: str | None) -> 任意实现 .chat(messages, tools=...) 的对象；
    - tool_factory(depth: int) -> ToolRegistry，必须是「子代理可用工具」，
      不能包含 spawn_agent 等编排工具（_build_child 会再检查一次）。
    """

    def __init__(
        self,
        *,
        llm_factory: Callable[[Optional[str]], Any],
        tool_factory: Callable[[int], ToolRegistry],
        system_prompt: str = "",
        max_depth: int = 1,
        max_active: int = 3,
        default_max_steps: int = 6,
        default_timeout: float = 60.0,
        outbox_dir: Any = "outbox",
        id_prefix: str = "agent",
        on_event: Optional[Callable[[str, dict[str, Any]], None]] = None,
        tool_hook: Optional[Callable[[str, dict[str, Any], Any], Optional[str]]] = None,
        denied_tools: Optional[dict[str, str]] = None,
        max_steps_limit: int = 50,
        max_timeout: float = 3600.0,
    ) -> None:
        if int(max_active) < 1:
            raise ValueError("max_active 必须 >= 1")
        if int(max_depth) < 0:
            raise ValueError("max_depth 必须 >= 0")
        self._llm_factory = llm_factory
        self._tool_factory = tool_factory
        self.system_prompt = system_prompt
        self.max_depth = int(max_depth)
        self.max_active = int(max_active)
        self.default_max_steps = int(default_max_steps)
        self.default_timeout = float(default_timeout)
        self.outbox_dir = outbox_dir
        self.id_prefix = id_prefix or "agent"
        self._event_sink = on_event
        self.tool_hook = tool_hook
        self.denied_tools = dict(DEFAULT_DENIED_TOOLS if denied_tools is None else denied_tools)
        self.max_steps_limit = int(max_steps_limit)
        self.max_timeout = float(max_timeout)

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._records: dict[str, SubagentRecord] = {}
        self._queue: list[str] = []
        self._active = 0
        self._seq = 0
        self.events: list[dict[str, Any]] = []
        self._shutting_down = False
        self._halt_dispatch = False

    # ------------------------------------------------------------------
    # 事件
    # ------------------------------------------------------------------
    def bind_emitter(self, sink: Optional[Callable[[str, dict[str, Any]], None]]) -> None:
        """主 Harness 每次 run 时绑定自己的 emit；调度器事件（含后台完成）都走它。"""
        with self._lock:
            self._event_sink = sink

    def _emit_locked(self, event_type: str, data: dict[str, Any]) -> None:
        """调用方必须持有 self._lock。先落调度器审计日志，再转发给主事件日志。"""
        event = {"type": event_type, "ts": utc_now_iso(), "data": data}
        self.events.append(event)
        sink = self._event_sink
        if sink is not None:
            try:
                sink(event_type, data)
            except Exception:
                # 事件接收端坏了不能反过来弄挂子代理生命周期。
                pass

    def events_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self.events, ensure_ascii=False))

    # ------------------------------------------------------------------
    # 派发
    # ------------------------------------------------------------------
    def spawn(
        self,
        task: str,
        *,
        name: str = "",
        max_steps: Optional[int] = None,
        timeout: Optional[float] = None,
        model: Optional[str] = None,
        depth: int = 0,
        parent_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """非阻塞派发：登记 → 入队 → 有空位就起线程 → 立即返回。"""
        with self._lock:
            if self._shutting_down:
                return {
                    "ok": False,
                    "error": {"code": "shutting_down", "message": "调度器正在关闭，不能派发新子代理"},
                }
        if not isinstance(task, str) or not task.strip():
            return {
                "ok": False,
                "error": {"code": "invalid_task", "message": "task 必须是非空字符串"},
            }
        new_depth = int(depth) + 1
        if new_depth > self.max_depth:
            with self._lock:
                self._emit_locked(
                    "subagent.rejected",
                    {
                        "code": "depth_exceeded",
                        "depth": new_depth,
                        "max_depth": self.max_depth,
                        "task_preview": task[:80],
                    },
                )
            return {
                "ok": False,
                "error": {
                    "code": "depth_exceeded",
                    "message": f"子代理不能再派发子代理：请求 depth={new_depth}，max_depth={self.max_depth}",
                },
                "depth": new_depth,
                "max_depth": self.max_depth,
            }

        try:
            steps = self.default_max_steps if max_steps is None else int(max_steps)
            secs = self.default_timeout if timeout is None else float(timeout)
        except (TypeError, ValueError, OverflowError):
            return {
                "ok": False,
                "error": {"code": "invalid_budget", "message": "max_steps/timeout 必须是数字"},
            }
        if steps < 1 or steps > self.max_steps_limit:
            return {
                "ok": False,
                "error": {
                    "code": "invalid_budget",
                    "message": f"max_steps 必须在 1..{self.max_steps_limit} 之间，收到 {steps}",
                },
            }
        if not math.isfinite(secs) or secs <= 0 or secs > self.max_timeout:
            return {
                "ok": False,
                "error": {
                    "code": "invalid_budget",
                    "message": f"timeout 必须是 (0, {self.max_timeout}] 内的有限数字，收到 {secs}",
                },
            }

        clean_name = str(name or "").strip()[:60]
        now = time.time()
        with self._lock:
            if self._shutting_down:
                return {
                    "ok": False,
                    "error": {"code": "shutting_down", "message": "调度器正在关闭，不能派发新子代理"},
                }
            self._seq += 1
            agent_id = f"{self.id_prefix}-agent-{self._seq:03d}"
            record = SubagentRecord(
                id=agent_id,
                task=task.strip(),
                name=clean_name or f"子代理-{self._seq}",
                depth=new_depth,
                parent_id=parent_id,
                max_steps=steps,
                timeout=secs,
                model=str(model) if model else None,
                created_at=now,
            )
            self._records[agent_id] = record
            self._queue.append(agent_id)
            self._emit_locked(
                "subagent.spawned",
                {
                    "agent_id": agent_id,
                    "name": record.name,
                    "depth": new_depth,
                    "max_steps": steps,
                    "timeout": secs,
                    "model": record.model,
                    "task_preview": record.task[:160],
                },
            )
            self._dispatch_locked()
            status = record.status
            payload = {
                "ok": True,
                "agent_id": agent_id,
                "name": record.name,
                "status": status,
                "depth": new_depth,
                "max_steps": steps,
                "timeout": secs,
                "message": "已派发；不要等待结果，继续做别的事，完成通知会在后续轮次自动注入",
            }
        return payload

    def _dispatch_locked(self) -> None:
        """在锁内把队列里的 queued 记录补到 max_active 个 running。"""
        # cancel=True 的 shutdown 会永久关闭补位；shutdown(cancel=False) 只关「新派发」，
        # 既有队列仍会随 running 完成而排空（否则 queued 会被永久晾住）。
        if self._halt_dispatch:
            return
        while self._active < self.max_active and self._queue:
            agent_id = self._queue.pop(0)
            record = self._records.get(agent_id)
            if record is None or record.status != "queued":
                continue
            record.status = "running"
            record.started_at = time.time()
            record.slot_held = True
            self._active += 1
            timer = threading.Timer(record.timeout, self._on_timeout, args=(agent_id,))
            timer.daemon = True
            record.timer = timer
            thread = threading.Thread(
                target=self._run_agent,
                args=(agent_id,),
                name=f"subagent-{agent_id}",
                daemon=True,
            )
            record.thread = thread
            timer.start()
            thread.start()
            self._emit_locked(
                "subagent.started",
                {
                    "agent_id": agent_id,
                    "name": record.name,
                    "depth": record.depth,
                    "max_steps": record.max_steps,
                    "timeout": record.timeout,
                    "active": self._active,
                    "queued": len(self._queue),
                },
            )

    # ------------------------------------------------------------------
    # 子代理执行
    # ------------------------------------------------------------------
    def _build_child(self, record: SubagentRecord) -> Any:
        from .harness import Harness  # 延迟导入，避免与 harness.py 形成循环

        registry = self._tool_factory(record.depth)
        if not isinstance(registry, ToolRegistry):
            raise TypeError("tool_factory 必须返回 ToolRegistry")
        leaked = sorted(set(registry.list_tools()) & {"spawn_agent", "wait_agent", "cancel_agent", "list_agents"})
        if leaked:
            raise RuntimeError(f"子代理的 tool_factory 返回了编排工具 {leaked}；子代理工具表必须禁止编排/派发工具")
        llm = self._llm_factory(record.model)
        return Harness(
            llm,
            registry,
            system_prompt=self.system_prompt,
            max_rounds=record.max_steps,
            denied_tools=self.denied_tools,
            tool_hook=self.tool_hook,
        )

    def _run_agent(self, agent_id: str) -> None:
        with self._lock:
            record = self._records.get(agent_id)
            if record is None:
                return
            # cancel / shutdown(cancel=True) 可能在 worker 真正起跑前就把记录置为终态：
            # 此时直接退出，不写 outbox、不调 tool/llm factory、不发 child.start。
            # 注意不能只看 _shutting_down：shutdown(cancel=False) 时已启动的 running 仍应跑完。
            if record.status in TERMINAL_STATUSES or record.cancel_event.is_set():
                return
        try:
            from pathlib import Path

            outbox_dir = Path(self.outbox_dir)
            outbox_dir.mkdir(parents=True, exist_ok=True)
            outbox_path = outbox_dir / f"{agent_id}.jsonl"
            first_write = True

            def outbox_emit(event_type: str, data: dict[str, Any]) -> None:
                nonlocal first_write
                if event_type == "llm.request":
                    with self._lock:
                        record.steps += 1
                line = {
                    "ts": utc_now_iso(),
                    "agent_id": agent_id,
                    "type": event_type,
                    "data": data,
                }
                try:
                    # 每条事件开关一次文件：Windows 上不会长期占着 outbox 文件句柄，
                    # 取消/超时后即使线程仍在收尾，目录也能被清理/移动。
                    mode = "w" if first_write else "a"
                    with outbox_path.open(mode, encoding="utf-8") as handle:
                        handle.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
                    first_write = False
                except (OSError, ValueError):
                    pass

            outbox_emit(
                "subagent.child.start",
                {
                    "task": record.task,
                    "depth": record.depth,
                    "max_steps": record.max_steps,
                    "timeout": record.timeout,
                    "model": record.model,
                },
            )
            child = self._build_child(record)
            deadline = time.monotonic() + record.timeout
            try:
                answer = child.run(
                    record.task,
                    emit=outbox_emit,
                    run_id=agent_id,
                    cancel_event=record.cancel_event,
                    deadline=deadline,
                )
            except Exception as exc:
                from .harness import RunCancelled, RunTimeout

                if isinstance(exc, RunCancelled):
                    self.finalize(
                        agent_id,
                        "cancelled",
                        summary="子代理已被取消（协作式停止：当前步骤结束后退出）",
                        error="cancelled",
                    )
                elif isinstance(exc, RunTimeout):
                    self.finalize(
                        agent_id,
                        "timeout",
                        summary=f"子代理超时（{record.timeout}s 未完成）",
                        error="timeout",
                    )
                else:
                    self.finalize(
                        agent_id,
                        "failed",
                        summary=f"子代理执行异常: {type(exc).__name__}: {exc}",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                return

            with self._lock:
                already_terminal = record.status in TERMINAL_STATUSES
            if already_terminal:
                outbox_emit("subagent.child.orphaned", {"terminal_status": record.status})
                return
            if getattr(child, "last_stopped", False):
                self.finalize(
                    agent_id,
                    "exceeded",
                    summary=(
                        f"子代理达到 max_steps={record.max_steps} 仍未自然结束；"
                        f"已保留其最后输出：{answer}"
                    ),
                    steps=record.steps,
                    error="max_steps_exceeded",
                )
                return
            self.finalize(
                agent_id,
                "completed",
                summary=answer,
                steps=record.steps,
            )
        except Exception as exc:
            self.finalize(
                agent_id,
                "failed",
                summary=f"子代理调度异常: {type(exc).__name__}: {exc}",
                error=f"{type(exc).__name__}: {exc}",
            )

    def _on_timeout(self, agent_id: str) -> None:
        with self._lock:
            record = self._records.get(agent_id)
            if record is None or record.status in TERMINAL_STATUSES:
                return
            timeout = record.timeout
        # 不提前 set cancel_event：否则 worker 可能在安全点先抛 RunCancelled，
        # 以 cancelled 抢先 finalize，把 timeout 误标成 cancelled。
        # finalize("timeout") 内部会在同一把锁里设置 cancel_event。
        self.finalize(
            agent_id,
            "timeout",
            summary=f"子代理超时（{timeout}s 未完成）；已标记 timeout 并投递收件箱，不会静默丢失",
            error="timeout",
        )

    # ------------------------------------------------------------------
    # 终态 / 收件箱
    # ------------------------------------------------------------------
    def finalize(
        self,
        agent_id: str,
        status: str,
        *,
        summary: str = "",
        steps: Optional[int] = None,
        error: Optional[str] = None,
    ) -> bool:
        """把子代理置为终态并写入收件箱。

        幂等：已经是终态时直接返回 False，并记录 subagent.duplicate_ignored；
        因此 worker 完成与 timeout Timer 竞争、或上层重复通知，都不会重复投递。
        """
        if status not in TERMINAL_STATUSES:
            raise ValueError(f"未知终态: {status}")
        with self._lock:
            record = self._records.get(agent_id)
            if record is None:
                return False
            if record.status in TERMINAL_STATUSES:
                self._emit_locked(
                    "subagent.duplicate_ignored",
                    {
                        "agent_id": agent_id,
                        "existing_status": record.status,
                        "incoming_status": status,
                    },
                )
                return False
            now = time.time()
            record.status = status
            record.finished_at = now
            if steps is not None:
                record.steps = max(0, int(steps))
            record.error = error
            record.result = _result_payload(
                agent_id,
                status,
                summary or "",
                record.steps,
                record.elapsed_ms(),
            )
            if status in {"cancelled", "timeout"}:
                record.cancel_event.set()
            timer = record.timer
            record.timer = None
            if timer is not None:
                timer.cancel()
            released_slot = False
            if record.slot_held:
                record.slot_held = False
                self._active = max(0, self._active - 1)
                released_slot = True
            self._cond.notify_all()
            event_name = {
                "completed": "subagent.completed",
                "failed": "subagent.failed",
                "timeout": "subagent.timeout",
                "exceeded": "subagent.exceeded",
                "cancelled": "subagent.cancelled",
            }[status]
            self._emit_locked(
                event_name,
                {
                    "agent_id": agent_id,
                    "name": record.name,
                    "status": status,
                    "depth": record.depth,
                    "steps": record.steps,
                    "elapsed_ms": record.elapsed_ms(),
                    "result": dict(record.result),
                },
            )
            # 先记录「完成」，再让排队者启动：事件时间线里并发数不会瞬时超过 max_active。
            if released_slot:
                self._dispatch_locked()
            return True

    def drain_notifications(self) -> list[dict[str, Any]]:
        """主 Harness 在下一轮调用：把「尚未投递」的终态各取一次并标记 delivered。

        这是唯一把子代理结果送进主上下文的出口；每个 agent 至多被取出一次。
        """
        with self._lock:
            records = [
                record
                for record in self._records.values()
                if record.status in TERMINAL_STATUSES and not record.delivered
            ]
            records.sort(key=lambda r: (r.finished_at or 0.0, r.id))
            notifications: list[dict[str, Any]] = []
            for record in records:
                record.delivered = True
                result = dict(record.result or {})
                notification = {
                    "type": "subagent.notification",
                    "agent_id": record.id,
                    "name": record.name,
                    "task": record.task,
                    "depth": record.depth,
                    "status": record.status,
                    "result": result,
                }
                notifications.append(notification)
                self._emit_locked(
                    "subagent.delivered",
                    {
                        "agent_id": record.id,
                        "name": record.name,
                        "status": record.status,
                        "result": result,
                    },
                )
            self._cond.notify_all()
            return notifications

    # ------------------------------------------------------------------
    # 查询 / 等待 / 取消
    # ------------------------------------------------------------------
    def has_active(self) -> bool:
        with self._lock:
            return any(record.status in ACTIVE_STATUSES for record in self._records.values())

    def has_undelivered(self) -> bool:
        with self._lock:
            return any(
                record.status in TERMINAL_STATUSES and not record.delivered
                for record in self._records.values()
            )

    def active_ids(self) -> list[str]:
        with self._lock:
            return [
                record.id
                for record in self._records.values()
                if record.status in ACTIVE_STATUSES
            ]

    def all_ids(self) -> list[str]:
        with self._lock:
            return list(self._records.keys())

    def get(self, agent_id: str, *, include_result: bool = False) -> Optional[dict[str, Any]]:
        with self._lock:
            record = self._records.get(agent_id)
            return record.snapshot(include_result=include_result) if record is not None else None

    def list_agents(self, *, include_result: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            return [
                record.snapshot(include_result=include_result)
                for record in self._records.values()
            ]

    def _status_payload(self, agent_id: str) -> dict[str, Any]:
        record = self._records.get(agent_id)
        if record is None:
            return {"agent_id": agent_id, "status": "unknown"}
        return {
            "agent_id": record.id,
            "name": record.name,
            "status": record.status,
            "steps": record.steps,
            "elapsed_ms": record.elapsed_ms(),
        }

    def wait(self, agent_ids: Optional[Iterable[str]] = None, timeout: Optional[float] = None) -> dict[str, dict[str, Any]]:
        """等待指定子代理（不传则等待当前所有活跃子代理）到终态或超时；只返回状态，不返回结果正文。"""
        with self._cond:
            if agent_ids is None:
                targets = [
                    record.id
                    for record in self._records.values()
                    if record.status in ACTIVE_STATUSES
                ]
            else:
                targets = [str(agent_id) for agent_id in agent_ids]
            deadline = None if timeout is None else time.monotonic() + float(timeout)
            while True:
                pending = [
                    agent_id
                    for agent_id in targets
                    if agent_id in self._records
                    and self._records[agent_id].status in ACTIVE_STATUSES
                ]
                if not pending:
                    break
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._cond.wait(min(remaining, 0.05))
                else:
                    self._cond.wait(0.05)
            return {agent_id: self._status_payload(agent_id) for agent_id in targets}

    def wait_all(self, timeout: Optional[float] = None) -> bool:
        """等所有活跃/排队子代理结束；返回是否全部终态。"""
        with self._cond:
            deadline = None if timeout is None else time.monotonic() + float(timeout)
            while any(record.status in ACTIVE_STATUSES for record in self._records.values()):
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(min(remaining, 0.05))
                else:
                    self._cond.wait(0.05)
            return True

    def cancel_agent(self, agent_id: str) -> dict[str, Any]:
        """只取消指定子代理：running 协作式停止，queued 直接取消；不影响其它代理。"""
        with self._lock:
            record = self._records.get(agent_id)
            if record is None:
                return {
                    "ok": False,
                    "error": {"code": "not_found", "message": f"未知子代理: {agent_id}"},
                }
            if record.status in TERMINAL_STATUSES:
                return {
                    "ok": True,
                    "agent_id": agent_id,
                    "status": record.status,
                    "already_terminal": True,
                    "message": f"子代理已是终态 {record.status}，无需取消",
                }
            previous = record.status
            record.cancel_event.set()
            self.finalize(
                agent_id,
                "cancelled",
                summary="子代理被 cancel_agent 取消（只影响该 agent，其它子代理继续）",
                error="cancelled",
            )
            return {
                "ok": True,
                "agent_id": agent_id,
                "status": record.status,
                "previous_status": previous,
                "already_terminal": False,
            }

    def shutdown(self, *, cancel: bool = True, join_timeout: float = 2.0) -> None:
        """测试/退出清理：取消活跃子代理并尽量等线程退出（daemon 线程不会挂住进程）。"""
        with self._lock:
            # 先关调度闸门：shutdown 过程中即使有槽位释放，也绝不再启动排队者。
            self._shutting_down = True
            if cancel:
                self._halt_dispatch = True
                for agent_id in list(self._records.keys()):
                    record = self._records[agent_id]
                    if record.status in ACTIVE_STATUSES:
                        record.cancel_event.set()
                        self.finalize(
                            agent_id,
                            "cancelled",
                            summary="调度器 shutdown 取消",
                            error="cancelled",
                        )
            threads = [
                record.thread
                for record in self._records.values()
                if record.thread is not None and record.thread.is_alive()
            ]
        deadline = time.monotonic() + max(0.0, float(join_timeout))
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)
