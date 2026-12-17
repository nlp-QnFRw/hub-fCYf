"""
工具返回值与错误信息的统一约定。

每个工具都返回同一个字典形状，循环、CLI、前端和测试都只认这一种：

    {
        "ok": bool,           # 是否成功
        "content": str,       # 给模型看的内容（成功=结果，失败=原因+下一步建议）
        "error_type": str|None,  # timeout | http_error | network_error | unsupported | empty | args_error
        "latency_ms": int,
        "data": Any,          # 给程序看的结构化结果（评测/调试用，模型看不到）
    }

为什么要统一：模型能不能自己纠错，取决于「失败时拿到的内容」写得好不好。
只回一个 `500` 等于告诉模型此路不通但不说怎么走；回一句
「失败原因 + 可以怎么换」它才有机会在下一次调用里改对。
"""

from __future__ import annotations

from typing import Any

ERROR_TYPES = (
    "timeout",        # 超时
    "http_error",     # 服务器返回非 2xx
    "network_error",  # 连接失败 / DNS / TLS
    "unsupported",    # 内容类型不支持（如 PDF、图片）
    "empty",          # 请求成功但没拿到可用内容（空结果、空正文）
    "args_error",     # 调用参数不对（模型幻觉出参数名/类型）
    "exec_error",     # 工具内部异常（兜底）
)


def ok(content: str, *, data: Any = None, latency_ms: int = 0) -> dict:
    return {
        "ok": True,
        "content": content,
        "error_type": None,
        "latency_ms": int(latency_ms),
        "data": data,
    }


def fail(error_type: str, content: str, *, latency_ms: int = 0) -> dict:
    if error_type not in ERROR_TYPES:
        error_type = "exec_error"
    return {
        "ok": False,
        "content": content,
        "error_type": error_type,
        "latency_ms": int(latency_ms),
        "data": None,
    }


def fail_block(tool: str, reason: str, next_steps: list[str] | None = None) -> str:
    """
    失败时给模型看的文本：说清哪个工具、为什么失败、下一步可以怎么办。

    这段文字就是「给人看的日志」变成「给模型看的纠错信号」的地方。
    """
    lines = [f"【{tool} 失败】{reason}"]
    if next_steps:
        lines.append("下一步可以：")
        lines.extend(f"- {s}" for s in next_steps)
    lines.append("（如果以上都试过仍拿不到，请如实告诉用户查不到，不要凭记忆编造。）")
    return "\n".join(lines)
