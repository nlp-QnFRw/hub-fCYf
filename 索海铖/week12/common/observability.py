"""一次图运行的轻量观测：节点、工具和模型共用，不改变它们的返回值。

节点包装器在执行线程里设置当前观测器，所以并行节点中的工具与模型调用
也能归到本次运行；事件写入加锁，避免并行分支竞争。没有观测器时零侵入执行。
"""

from __future__ import annotations

import threading
import time
from contextvars import ContextVar
from functools import wraps
from typing import Any, Callable


class RunObserver:
    """收集单次运行的事件。只记录错误类型，不记录异常正文或请求内容。"""

    def __init__(self) -> None:
        self._started_at = time.perf_counter()
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._wall_latency_ms: float | None = None

    def measure(self, kind: str, name: str, fn: Callable, *args, **kwargs):
        """执行原函数并记录耗时；原返回值和异常语义保持不变。"""
        t0 = time.perf_counter()
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            self._record(kind, name, t0, status="error", error_type=type(exc).__name__)
            raise
        status, error_type, extra = _result_details(kind, result)
        self._record(kind, name, t0, status=status, error_type=error_type, **extra)
        return result

    def _record(self, kind: str, name: str, t0: float, **extra) -> None:
        event = {
            "kind": kind,
            "name": name,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3),
            **extra,
        }
        with self._lock:
            event["sequence"] = len(self._events) + 1
            self._events.append(event)

    def finish(self) -> dict[str, Any]:
        """返回可直接 JSON 序列化的事件流与汇总。重复调用不会延长总耗时。"""
        with self._lock:
            if self._wall_latency_ms is None:
                self._wall_latency_ms = round((time.perf_counter() - self._started_at) * 1000, 3)
            events = list(self._events)
            wall_latency_ms = self._wall_latency_ms

        usage = {"prompt": 0, "completion": 0, "total": 0}
        for event in events:
            if event["kind"] == "llm" and event.get("status") == "ok":
                for key in usage:
                    usage[key] += event.get("usage", {}).get(key, 0)
        kinds = ("node", "tool", "llm")
        return {
            "summary": {
                "wall_latency_ms": wall_latency_ms,
                "node_executions": sum(e["kind"] == "node" for e in events),
                "tool_calls": sum(e["kind"] == "tool" for e in events),
                "llm_calls": sum(e["kind"] == "llm" for e in events),
                "error_count": sum(e.get("status") == "error" for e in events),
                "latency_ms_by_kind": {
                    kind: round(sum(e["latency_ms"] for e in events if e["kind"] == kind), 3)
                    for kind in kinds
                },
                "llm_usage": usage,
            },
            "events": events,
        }


_ACTIVE_OBSERVER: ContextVar[RunObserver | None] = ContextVar("run_observer", default=None)


def observe_node(observer: RunObserver | None, name: str, fn: Callable) -> Callable:
    """包装图节点，并让该节点里的工具/模型调用找到同一个观测器。"""
    if observer is None:
        return fn

    @wraps(fn)
    def wrapped(state):
        token = _ACTIVE_OBSERVER.set(observer)
        try:
            return observer.measure("node", name, fn, state)
        finally:
            _ACTIVE_OBSERVER.reset(token)

    return wrapped


def observe_call(kind: str, name: str):
    """工具/模型装饰器。脱离被观测的图单独调用时，不改变原函数行为。"""
    def decorate(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapped(*args, **kwargs):
            observer = _ACTIVE_OBSERVER.get()
            if observer is None:
                return fn(*args, **kwargs)
            return observer.measure(kind, name, fn, *args, **kwargs)

        return wrapped

    return decorate


def _result_details(kind: str, result) -> tuple[str, str | None, dict[str, Any]]:
    """从现有返回结构提取状态和 token，不要求节点额外保存这些数据。"""
    status, error_type, extra = "ok", None, {}
    if kind == "tool" and isinstance(result, dict) and "ok" in result:
        status = "ok" if result["ok"] else "error"
        error_type = result.get("error_type")
    if kind == "llm" and isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        raw = result[1]
        prompt = int(raw.get("prompt", 0) or 0)
        completion = int(raw.get("completion", 0) or 0)
        extra["usage"] = {"prompt": prompt, "completion": completion, "total": prompt + completion}
    return status, error_type, extra
