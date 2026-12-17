"""
计算器：给模型一个「算得准」的地方。

大模型的心算在长数字上不可靠（营业收入 53.2 亿 × 1.12 这种），
而工具只要半毫秒。原则：凡是需要算，就不许模型自己算。

安全：不用 eval()。用 ast 白名单只允许数字、四则运算、乘方、取余、括号和
几个白函数（sqrt/abs/round/min/max/pow），节点数和乘方指数都设上限，
避免 `9**9**9` 这类表达式把进程算死。
"""

from __future__ import annotations

import ast
import math
import operator
import re
import time

from .result import fail, fail_block, ok

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
}

_MAX_EXPR_LEN = 300
_MAX_NODES = 80
_MAX_EXPONENT = 1000


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("只支持数字常量")
        return node.value
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"不支持的运算符：{type(node.op).__name__}")
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_EXPONENT:
                raise ValueError("指数过大")
        return op(left, right)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError("不支持的一元运算")
        return op(_eval(node.operand))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ValueError("只支持 sqrt/abs/round/min/max/pow 这几个函数")
        if node.keywords:
            raise ValueError("函数不支持关键字参数")
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"不支持的表达式成分：{type(node).__name__}")


def _fmt(value: float) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


def calculator(expression: str) -> dict:
    """计算一个算术表达式。返回 {ok, content, error_type, latency_ms, data}。"""
    started = time.perf_counter()
    expr = (expression or "").strip()
    latency = lambda: int((time.perf_counter() - started) * 1000)  # noqa: E731

    if not expr:
        return fail("args_error", fail_block("calculator", "expression 不能为空。", ["传入一个算术表达式，如 (53.2-47.5)/47.5*100"]), latency_ms=latency())
    if len(expr) > _MAX_EXPR_LEN:
        return fail("args_error", fail_block("calculator", "表达式太长（超过 300 字符）。", ["拆成几步短表达式分别计算"]), latency_ms=latency())
    # 允许常见的中文/全角写法，降低模型传参踩坑率；
    # 千分位逗号（1,234）去掉，但函数参数里的逗号（round(2.345, 2)）要保留
    expr = (expr.replace("×", "*").replace("÷", "/").replace("（", "(").replace("）", ")")
                .replace("，", ",").replace("%", "/100"))
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        return fail("args_error", fail_block("calculator", f"表达式「{expr}」不是合法算式：{e.msg}。", ["检查括号和运算符，例：53.2/47.5*100 - 100"]), latency_ms=latency())

    if sum(1 for _ in ast.walk(tree)) > _MAX_NODES:
        return fail("args_error", fail_block("calculator", "表达式过于复杂。", ["拆成几步计算"]), latency_ms=latency())

    try:
        value = _eval(tree)
    except ZeroDivisionError:
        return fail("args_error", fail_block("calculator", "除数不能为 0。", ["检查分母"]), latency_ms=latency())
    except (ValueError, OverflowError, TypeError) as e:
        return fail("args_error", fail_block("calculator", f"算不出来：{e}。", ["只支持数字与四则运算"]), latency_ms=latency())

    if isinstance(value, complex) or not math.isfinite(float(value)):
        return fail("args_error", fail_block("calculator", "结果不是有限实数。", ["检查是否对负数开方或结果溢出"]), latency_ms=latency())

    result = _fmt(value)
    return ok(f"{expr} = {result}", data={"expression": expr, "result": result}, latency_ms=latency())
