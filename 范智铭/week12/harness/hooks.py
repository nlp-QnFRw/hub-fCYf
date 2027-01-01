"""工具执行前的确定性 Hook（week12 加分项）。

对应课上讲的「Harness 层 if/else」：
- 模型传入非法参数时，不执行工具，直接返回结构化错误，让模型改正；
- 拦截记录写入主事件日志（tool.hook_blocked / hook.blocked），可审计；
- Hook 只做确定性校验，不调用模型。

在 Harness 里通过 tool_hook=(name, arguments, context) -> Optional[str] 接入；
返回 None 表示放行，返回字符串表示拒绝原因。
"""
from __future__ import annotations

from typing import Any, Iterable, Optional


class ToolGuardHook:
    """按枚举校验工具入参：例如只允许 classify(level) 的 A/B/C。"""

    def __init__(self, rules: dict[str, dict[str, Iterable[Any]]]) -> None:
        self.rules: dict[str, dict[str, tuple[Any, ...]]] = {
            str(tool_name): {str(param): tuple(values) for param, values in params.items()}
            for tool_name, params in rules.items()
        }

    def __call__(self, name: str, arguments: dict[str, Any], context: Any = None) -> Optional[str]:
        allowed_params = self.rules.get(name)
        if not allowed_params:
            return None
        for param, allowed in allowed_params.items():
            if param not in arguments:
                continue
            value = arguments[param]
            if value not in allowed:
                allowed_text = "/".join(str(item) for item in allowed)
                return (
                    f"参数 {param} 只允许 {allowed_text}，收到 {value!r}；"
                    f"本次 {name} 调用未执行，请修正参数后重试"
                )
        return None
