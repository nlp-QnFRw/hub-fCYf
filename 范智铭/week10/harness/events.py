"""事件模型与线程安全的 append-only 事件日志。

Web 页面只看事件日志：harness 每完成一小步就 append 一条，前端按 seq 增量拉取。
参考 DSH 的「模型可见即已记录」和 session event 思想，这里只保留最小实现。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import threading
from typing import Any, Callable


EmitFn = Callable[[str, dict[str, Any]], None]


def utc_now_iso() -> str:
    """返回带毫秒的 UTC 时间，例如 2026-12-16T04:20:00.123Z。"""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


@dataclass(frozen=True)
class Event:
    """一条可观察事实。data 必须能被 json.dumps 序列化。"""

    seq: int
    type: str
    ts: str
    run_id: str
    data: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventLog:
    """线程安全的追加日志。

    不变量：
    - seq 从 1 开始严格递增；
    - 已写入的事件不被原地修改；
    - after(seq) 返回 seq 大于给定值的事件，供前端增量拉取。
    """

    def __init__(self) -> None:
        self._events: list[Event] = []
        self._lock = threading.Lock()

    def append(self, event_type: str, run_id: str, data: dict[str, Any] | None = None) -> Event:
        with self._lock:
            # @doc ** seq 必须在锁内分配：前端只按 after_seq 增量拉取，重号会漏渲染步骤。
            seq = self._events[-1].seq + 1 if self._events else 1
            event = Event(
                seq=seq,
                type=event_type,
                ts=utc_now_iso(),
                run_id=run_id,
                data=dict(data or {}),
            )
            self._events.append(event)
            return event

    def after(self, after_seq: int = 0) -> list[Event]:
        with self._lock:
            return [event for event in self._events if event.seq > after_seq]

    def all(self) -> list[Event]:
        return self.after(0)

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)


def make_event_emitter(log: EventLog, run_id: str) -> EmitFn:
    """把 EventLog 适配成 Harness 需要的 emit(event_type, data) 回调。"""

    def emit(event_type: str, data: dict[str, Any]) -> None:
        log.append(event_type, run_id, data)

    return emit
