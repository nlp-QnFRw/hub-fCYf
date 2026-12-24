"""工具注册表 + 6 个内置本地工具。

约定：工具是给模型看的「路由信号」——description 里写清「做什么、什么时候别用」。
所有工具都在 work/ 目录内工作：读允许 work/ 下任意位置，写只允许 outputs/。
"""
from __future__ import annotations

import ast
import json
import operator
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import MAX_TOOL_CHARS, OUTPUTS_DIR, ROOT, est_tokens
from .skills import SkillRegistry


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    func: Callable[..., str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重名：{tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self._tools.values()
        ]

    def schema_tokens(self) -> int:
        """工具 schema 每轮都随请求发出，是窗口里最大的固定块。"""
        return est_tokens(json.dumps(self.schemas(), ensure_ascii=False))

    def call(self, name: str, args: dict | None) -> tuple[str, bool]:
        """执行一个工具调用，永不抛异常：失败也返回给模型看，让它自己决定下一步。"""
        tool = self._tools.get(name)
        if tool is None:
            return f"没有这个工具：{name}。可用：{', '.join(self._tools)}", False
        if not isinstance(args, dict):
            return f"参数必须是 JSON 对象，收到：{args!r}", False
        try:
            result = tool.func(**args)
        except TypeError as exc:
            return f"参数不对：{exc}", False
        except Exception as exc:  # noqa: BLE001 - 工具失败必须变成可读文本
            return f"工具执行失败：{type(exc).__name__}: {exc}", False
        text = str(result)
        if len(text) > MAX_TOOL_CHARS:
            text = text[:MAX_TOOL_CHARS] + f"\n…（已截断，原长 {len(text)} 字符）"
        return text, True


# --------------------------------------------------------------------------- #
# 沙箱与内置工具
# --------------------------------------------------------------------------- #

def _resolve(path: str, *, write: bool = False) -> Path:
    raw = Path(path)
    p = (raw if raw.is_absolute() else ROOT / raw).resolve()
    root = ROOT.resolve()
    if p != root and root not in p.parents:
        raise PermissionError(f"路径越界：{path}（只允许 work/ 目录内）")
    if write and OUTPUTS_DIR.resolve() not in p.parents:
        raise PermissionError(f"只能写入 outputs/：{path}")
    return p


def tool_list_dir(path: str = ".") -> str:
    p = _resolve(path)
    if not p.exists():
        return f"不存在：{path}"
    if p.is_file():
        return f"是文件：{p.relative_to(ROOT).as_posix()}（{p.stat().st_size} 字节）"
    lines = []
    for c in sorted(p.iterdir()):
        rel = c.relative_to(ROOT).as_posix()
        if c.is_dir():
            lines.append(f"[DIR]  {rel}/")
        else:
            lines.append(f"       {rel}  {c.stat().st_size}B")
    return "\n".join(lines) or "（空目录）"


def tool_read_file(path: str, max_chars: int = 8000) -> str:
    p = _resolve(path)
    if not p.is_file():
        return f"文件不存在：{path}（用 list_dir 看看目录里有什么）"
    text = p.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        text = text[:max_chars] + f"\n…（已截断，原长 {len(text)} 字符）"
    return text


def tool_write_file(path: str, content: str) -> str:
    p = _resolve(path, write=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"已写入 {p.relative_to(ROOT).as_posix()}（{len(content)} 字符）"


def tool_run_python(code: str, timeout: int = 30) -> str:
    timeout = max(1, min(int(timeout), 120))
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return f"执行超时（{timeout}s）"
    parts = []
    if proc.stdout.strip():
        parts.append(proc.stdout.strip())
    if proc.stderr.strip():
        parts.append("[stderr]\n" + proc.stderr.strip())
    return "\n".join(parts) or "（无输出）"


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("只支持数字与 + - * / // % ** 运算")


def tool_calc(expr: str) -> str:
    tree = ast.parse(expr, mode="eval")
    return f"{expr} = {_eval_node(tree)}"


def build_default_tools(skills: SkillRegistry) -> ToolRegistry:
    reg = ToolRegistry()

    def read_skill(name: str) -> str:
        sk = skills.get(name)
        if sk is None:
            return f"没有技能 {name!r}。可用：{', '.join(skills.names()) or '（无）'}"
        return sk.body

    reg.register(Tool(
        name="read_skill",
        description="读取一个技能的正文（步骤、红线、验收）。技能索引在 system 里；"
                    "命中索引里的技能时先读正文再动手。name 是技能名（如 csv_profile），不是工具名；"
                    "技能名本身不是可调用的工具。不要用它查文件或做计算。",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "description": "技能名，取自技能索引"}},
            "required": ["name"],
        },
        func=read_skill,
    ))
    reg.register(Tool(
        name="list_dir",
        description="列出 work/ 下某个目录的内容（文件大小、子目录）。不知道文件在哪时先用它看目录。",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string", "description": "相对 work/ 的路径，默认 '.'"}},
            "required": [],
        },
        func=tool_list_dir,
    ))
    reg.register(Tool(
        name="read_file",
        description="读取 work/ 下一个文本文件的内容（超过 8000 字符会截断）。"
                    "读 CSV 原文不如用 run_python 做统计；目录先看 list_dir。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对 work/ 的文件路径，如 data/sales.csv"},
                "max_chars": {"type": "integer", "description": "最多返回多少字符，默认 8000"},
            },
            "required": ["path"],
        },
        func=tool_read_file,
    ))
    reg.register(Tool(
        name="write_file",
        description="把文本内容写入 outputs/ 下的文件（只能写 outputs/，会自动建目录）。"
                    "写之前先把内容想完整，不要先写半成品再改。",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对 work/ 的路径，必须落在 outputs/ 下，如 outputs/report.md"},
                "content": {"type": "string", "description": "完整文件内容"},
            },
            "required": ["path", "content"],
        },
        func=tool_write_file,
    ))
    reg.register(Tool(
        name="run_python",
        description="用本机 Python 执行一段代码并返回 stdout/stderr（cwd 是 work/，默认 30 秒超时）。"
                    "适合：CSV 统计、精确计算、批量处理。简单算式用 calc 更快。"
                    "注意：每次调用是独立进程，变量不保留；结果必须 print 出来。",
        parameters={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "要执行的 Python 代码，必须 print 输出结果"},
                "timeout": {"type": "integer", "description": "超时秒数，默认 30，最大 120"},
            },
            "required": ["code"],
        },
        func=tool_run_python,
    ))
    reg.register(Tool(
        name="calc",
        description="计算一个算术表达式（支持 + - * / // % ** 与括号）。只用于纯数字运算，不能读文件。",
        parameters={
            "type": "object",
            "properties": {"expr": {"type": "string", "description": "算术表达式，如 (1234.5-980)*12"}},
            "required": ["expr"],
        },
        func=tool_calc,
    ))
    return reg
