"""
沙箱化的文件读取工具：LangChain BaseTool 风格的 read_file。

结构按工具定义的标准 format 写：
  ReadFileInput(BaseModel)       —— 用 Pydantic 定义模型必须给的参数
  SandboxedReadFileTool(BaseTool) —— name / description / args_schema / root_dir / _run
  _run(file_path) -> str         —— 真正执行，返回文本（超长截断到 10000 字符）

为什么把路径锁在项目根目录内：
  工具参数来自模型，而模型的输入最终来自用户。不设边界的 read_file 等于让模型
  可以读本机任意文件（环境变量、密钥、其它项目）。所以先 normalize，再 resolve()
  展开 ".." 与软链接，最后用 relative_to(root) 判断是否越界——比字符串 startswith
  更严（避免 /proj 与 /proj_evil 前缀撞车）。

为什么不直接依赖 langchain_core：
  本项目的其它工具都是「本地函数 + registry.dispatch」的轻量实现，requirements.txt
  里没有 langchain-core。装了 langchain_core 时直接用它的 BaseTool；没装时用同签名的
  最小 BaseModel 兜底，保证 registry 在任何环境里都能 import，不影响离线运行。

read_file(file_path) -> dict 是给 registry.dispatch 用的适配层：
  把 _run 的字符串返回转成全项目统一的 {ok, content, error_type, latency_ms, data}，
  这样 Function Call / CLI / MCP 三种接法都能直接调用这个工具。
"""

from __future__ import annotations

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
MAX_CHARS = 10_000
BLOCKED_SUFFIXES = {
    ".db", ".sqlite", ".sqlite3", ".pyc", ".pkl", ".bin", ".so", ".dll", ".exe",
    ".zip", ".tar", ".gz", ".7z", ".pdf", ".docx", ".doc", ".xlsx", ".xls",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".ttf", ".woff", ".woff2",
}


# 定义“文件读取工具”的数据输入格式（Schema）
class ReadFileInput(BaseModel):
    # file_path: 强制大模型在指派读取任务时，必须提供一个目标文件的路径
    # 明确告诉它“这里的路径必须是相对于项目根目录的相对路径”，避免它乱猜绝对路径导致沙箱报错
    file_path: str = Field(
        description="Relative path of the file to read (relative to project root)"
    )


class SandboxedReadFileTool(BaseTool):
    """沙箱化的文件读取工具，限制在项目根目录内"""

    name: str = "read_file"
    description: str = (
        "Read the content of a local file. Path is relative to the project root. "
        "Use this to read SKILL.md files, configuration files, etc. "
        "Example: read_file('skills/get_weather/SKILL.md')"
    )
    args_schema: Type[BaseModel] = ReadFileInput
    root_dir: str = ""

    def _run(self, file_path: str) -> str:
        try:
            root = Path(self.root_dir or PROJECT_ROOT).resolve()
            # 整理路径，防止出现反斜杠或多余的 ./
            normalized = (file_path or "").replace("\\", "/").strip()
            while normalized.startswith("./"):
                normalized = normalized[2:]
            p = Path(normalized)
            full_path = (p if p.is_absolute() else root / p).resolve()

            # 沙箱机制：确保最终解析的路径仍然在项目根目录下，防止 ".." 越权读取系统文件
            try:
                rel = full_path.relative_to(root).as_posix()
            except ValueError:
                return " Access denied: path escapes project root"

            # 额外挡掉密钥文件与二进制/数据库文件：文本读取器不该碰它们
            if Path(rel).name == ".env" or Path(rel).name.startswith(".env."):
                return " Access denied: environment file is not readable"
            if Path(rel).suffix.lower() in BLOCKED_SUFFIXES:
                return f" Access denied: unsupported file type {Path(rel).suffix}"

            if not full_path.exists():
                return f" File not found: {file_path}"

            if not full_path.is_file():
                return f" Not a file: {file_path}"

            content = full_path.read_text(encoding="utf-8")
            # 为了防止把大模型的上下文撑爆，限制读取前 10000 个字符
            if len(content) > MAX_CHARS:
                content = content[:MAX_CHARS] + "\n...[truncated]"
            return content

        except Exception as e:
            return f" Error reading file: {str(e)}"


def read_file(file_path: str) -> dict:
    """给 registry.dispatch 的适配层：把 _run 的文本结果转成统一结构化返回。"""
    # BaseTool.run() 的第一个参数是 tool_input（str 或 dict），不能用 file_path= 关键字传
    tool = SandboxedReadFileTool(root_dir=str(PROJECT_ROOT))
    result = tool.run(file_path)
    failed = result.startswith((" Access denied", " File not found",
                                " Not a file", " Error reading file"))
    if failed:
        etype = "empty" if result.startswith((" File not found", " Not a file")) else "bad_args"
        return {"ok": False, "content": result, "error_type": etype,
                "latency_ms": 0, "data": None}
    return {
        "ok": True,
        "content": result,
        "error_type": None,
        "latency_ms": 0,
        "data": {"path": (file_path or "").replace("\\", "/"),
                 "chars": len(result), "truncated": "[truncated]" in result},
    }
