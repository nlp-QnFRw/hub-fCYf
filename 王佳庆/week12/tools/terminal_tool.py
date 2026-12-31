"""
沙箱化的 Shell 命令执行工具（LangChain BaseTool 风格）。

结构按工具定义的标准 format 写：
  TerminalInput(BaseModel)         —— 用 Pydantic 定义模型必须给的参数
  SafeTerminalTool(BaseTool)       —— name / description / args_schema / root_dir / _run
  _run(command) -> str             —— 黑名单过滤后执行命令，返回输出（截断到 5000 字符）

安全边界说明（重要）：
  这里用的是「黑名单 + 限定工作目录」，不是操作系统级沙箱。黑名单拦得住教科书式的
  危险命令，但拦不住所有变体（编码、别名、脚本拼装等）；`shell=True` 也意味着管道、
  重定向都可用。课堂演示用它对比「文件读取」与「命令执行」的风险面，真实生产环境
  应改用非 shell 的参数数组 + 容器/权限隔离。

没装 langchain_core 时用同签名的最小 BaseTool 兜底，保证 registry 离线可 import。
terminal(command) -> dict 是给 registry.dispatch 的适配层，把字符串返回转成
全项目统一的 {ok, content, error_type, latency_ms, data}。
"""

from __future__ import annotations

import locale
import subprocess
import sys
from pathlib import Path
from typing import Type

from pydantic import BaseModel, Field

try:
    from langchain_core.tools import BaseTool
except ImportError:  # pragma: no cover - 没装 langchain_core 时的最小等价实现
    class BaseTool(BaseModel):  # type: ignore[no-redef]
        name: str = ""
        description: str = ""
        args_schema: Type[BaseModel] = BaseModel
        root_dir: str = ""

        def run(self, *args, **kwargs) -> str:
            if args:
                first_field = next(iter(self.args_schema.model_fields))
                kwargs = {first_field: args[0], **kwargs}
            validated = self.args_schema(**kwargs)
            return self._run(**validated.model_dump())

        def _run(self, *args, **kwargs) -> str:
            raise NotImplementedError


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 危险命令黑名单
BLACKLISTED_COMMANDS = [
    "rm -rf /",
    "rm -rf /*",
    "mkfs",
    "dd if=",
    ":(){:|:&};:",
    "chmod -R 777 /",
    "shutdown",
    "reboot",
    "halt",
    "poweroff",
    "format c:",
    "del /f /s /q c:",
]


# 定义“终端命令执行工具”的数据输入格式（Schema）
class TerminalInput(BaseModel):
    # command: 规定大模型如果想执行系统命令，必须把命令写在这个字段里
    # Field 里的说明书明确告诉大模型：“把你写好的底层 shell 脚本/命令字符串放这儿”
    command: str = Field(description="The shell command to execute")


class SafeTerminalTool(BaseTool):
    """沙箱化的 Shell 命令执行工具"""

    name: str = "terminal"
    description: str = (
        "Execute shell commands in a sandboxed environment. "
        "The working directory is restricted to the project root. "
        "Use this for file operations, installing packages, running scripts, etc."
    )
    args_schema: Type[BaseModel] = TerminalInput
    root_dir: str = ""

    def _is_safe(self, command: str) -> bool:
        """检查命令是否在黑名单中"""
        cmd_lower = command.lower().strip()
        for blocked in BLACKLISTED_COMMANDS:
            if blocked in cmd_lower:
                return False
        return True

    def _run(self, command: str) -> str:
        # 先进行黑名单匹配过滤
        if not self._is_safe(command):
            return f"❌ Command blocked for safety: {command}"
        try:
            # 执行 shell 命令，benchmark 等长时任务需要较长超时
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.root_dir or str(PROJECT_ROOT),
                capture_output=True,
                timeout=300,
            )
            # 收集标准输出
            output = _decode_output(result.stdout)
            # 收集错误输出，合并在一起发回给模型
            if result.stderr:
                output += f"\n[stderr]: {_decode_output(result.stderr)}"
            if not output.strip():
                output = "(command completed with no output)"

            # 控制命令返回大小，防止日志太长撑爆系统
            if len(output) > 5000:
                output = output[:5000] + "\n...[truncated]"
            return output
        except subprocess.TimeoutExpired:
            return "❌ Command timed out (300s limit)"
        except Exception as e:
            return f"❌ Error: {str(e)}"


def _decode_output(data: bytes) -> str:
    """把子进程原始字节解成文本，兼容 UTF-8 与 Windows 控制台的本地代码页。

    Windows 下 shell=True 走 cmd.exe：dir、cd 等内建命令报错与目录输出用的是
    系统 ANSI 代码页（中文 Windows 为 GBK/CP936），而 Python、Git Bash 等子进程
    多半输出 UTF-8。若统一按 UTF-8 + errors='replace' 解，GBK 的「系统找不到
    指定的路径」就会变成「ϵͳ�Ҳ���ָ����·����」且信息不可逆地丢失。
    """
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    candidates = (
        ["mbcs", locale.getpreferredencoding(False), "cp936"]
        if sys.platform == "win32"
        else [locale.getpreferredencoding(False)]
    )
    for enc in candidates:
        try:
            return data.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")


def terminal(command: str) -> dict:
    """给 registry.dispatch 的适配层：把 _run 的文本结果转成统一结构化返回。"""
    # BaseTool.run() 的第一个参数是 tool_input（str 或 dict），不能用 command= 关键字传
    tool = SafeTerminalTool(root_dir=str(PROJECT_ROOT))
    result = tool.run(command)
    failed = result.startswith("❌")
    if failed:
        if "timed out" in result:
            etype = "timeout"
        elif "blocked for safety" in result:
            etype = "bad_args"
        else:
            etype = "exec_error"
        return {"ok": False, "content": result, "error_type": etype,
                "latency_ms": 0, "data": None}
    return {
        "ok": True,
        "content": result,
        "error_type": None,
        "latency_ms": 0,
        "data": {"chars": len(result), "truncated": "...[truncated]" in result},
    }
