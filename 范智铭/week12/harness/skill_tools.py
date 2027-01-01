"""技能工具：把 SkillRegistry 暴露成模型可调用的三个 Tool。

- load_skill：第二层，按需加载 SKILL.md 完整正文；
- read_skill_file：第三层，按需读取 references/ 或 scripts/ 下的文本文件；
- run_skill_script：第三层，按需运行 scripts/ 下的 Python 脚本并返回 stdout。

三个工具都只用相对导入（.tool / .skills），不依赖 harness/__init__.py，避免循环依赖。
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

from .skills import SkillError, SkillRegistry
from .tool import Tool, ToolResult


class SkillScriptError(RuntimeError):
    """技能脚本非零退出、超时或无法启动。消息里带 stderr/stdout 尾部，便于模型修正。"""


_STDERR_TAIL_CHARS = 1200
_STDOUT_TAIL_CHARS = 600


def _public_skill_dir(name: str) -> str:
    return f"skills/{name}/"


def _public_skill_path(name: str) -> str:
    return f"skills/{name}/SKILL.md"


def _tail(value: object, limit: int) -> str:
    """取文本尾部 limit 字（超长时前缀省略号），兼容 TimeoutExpired 的 bytes/str/None。"""
    if value is None:
        return ""
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    else:
        text = str(value)
    text = text.strip()
    if len(text) <= limit:
        return text
    return "…" + text[-limit:]


class LoadSkillTool(Tool):
    """load_skill：按名称加载技能正文。索引已常驻，命中触发词时 harness 会自动注入正文。"""

    name = "load_skill"
    description = (
        "按技能名加载该技能的完整操作说明（SKILL.md 正文）。"
        "system prompt 中已经常驻技能索引（name/description/when_to_use），"
        "且问题命中触发词时 harness 会自动加载并注入正文，不要重复加载已注入的技能；"
        "只有当索引里有合适技能但正文尚未加载（未命中触发词、未自动注入），"
        "或用户明确要求查看某个技能时，才调用本工具。"
        "正文里的参考文件再用 read_skill_file 按需读取，脚本用 run_skill_script 运行。"
    )

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    @property
    def parameters(self) -> dict[str, Any]:
        """动态生成：enum 始终是当前存在的技能名；没有技能时不加 enum（避免非法 schema）。"""
        name_schema: dict[str, Any] = {
            "type": "string",
            "description": "技能名，例如 daily_news",
        }
        names = self.registry.names()
        if names:
            name_schema["enum"] = names
        return {
            "type": "object",
            "properties": {"name": name_schema},
            "required": ["name"],
        }

    def run(self, name: str) -> ToolResult:
        skill = self.registry.get(name)
        if skill is None:
            available = "、".join(self.registry.names()) or "（无）"
            raise SkillError(f"技能不存在：{name!r}；可用技能：{available}")
        body = skill.body
        files = self.registry.list_files(skill.name)

        lines = [f"【技能正文：{skill.name}】", body, "", f"【技能目录】{_public_skill_dir(skill.name)}"]
        lines.append("- SKILL.md（正文，已加载）")
        lines.extend(f"- {relative}" for relative in files)
        lines.append(
            f'需要参考文件用 read_skill_file(name="{skill.name}", path="...")；'
            f'需要运行脚本用 run_skill_script(name="{skill.name}", script="...", args=[...])。'
        )
        return ToolResult(
            content="\n".join(lines),
            data={
                "skill": skill.name,
                "body_chars": len(body),
                "body": body,
                "files": files,
                "path": _public_skill_path(skill.name),
            },
        )


class ReadSkillFileTool(Tool):
    """read_skill_file：按需读取技能 references/ 或 scripts/ 下的文本文件。"""

    name = "read_skill_file"
    description = (
        "读取某个技能目录下 references/ 或 scripts/ 中的文本文件（例如参考格式、模板、长文档）。"
        "只允许 references/ 或 scripts/ 下的文本文件；不能读取 SKILL.md，也不能越出技能目录或使用绝对路径、..。"
        "请先加载技能正文，按正文指引只读当前真正需要的文件，不要一次读全部；"
        "路径相对技能目录，如 references/briefing-format.md。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "技能名，例如 daily_news"},
            "path": {
                "type": "string",
                "description": "相对技能目录的文件路径，只能是 references/ 或 scripts/ 下的文本文件，例如 references/briefing-format.md",
            },
        },
        "required": ["name", "path"],
    }

    def __init__(self, registry: SkillRegistry) -> None:
        self.registry = registry

    def run(self, name: str, path: str) -> ToolResult:
        text = self.registry.read_file(name, path)
        return ToolResult(
            content=f"【技能文件：{name}/{path}】\n{text}",
            data={"skill": name, "path": path, "chars": len(text)},
        )


class RunSkillScriptTool(Tool):
    """run_skill_script：运行技能 scripts/ 下的 Python 脚本（不用 shell，参数以数组传入）。"""

    name = "run_skill_script"
    parameters = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "技能名，例如 daily_news"},
            "script": {
                "type": "string",
                "description": "scripts/ 下的 Python 脚本文件名（相对 scripts/），例如 fetch_news.py",
            },
            "args": {
                "type": "array",
                "items": {"type": "string"},
                "description": "传给脚本的命令行参数数组（list[str]，不是 shell 字符串），默认 []",
                "default": [],
            },
        },
        "required": ["name", "script"],
    }

    def __init__(
        self,
        registry: SkillRegistry,
        *,
        timeout: float = 180.0,
        max_output_chars: int = 28000,
        project_root: str | Path | None = None,
    ) -> None:
        if timeout is None or timeout <= 0:
            raise ValueError("timeout 必须大于 0")
        if max_output_chars < 0:
            raise ValueError("max_output_chars 不能为负")
        self.registry = registry
        self.timeout = float(timeout)
        self.max_output_chars = int(max_output_chars)
        self.project_root: Path | None = (
            Path(project_root).expanduser().resolve() if project_root is not None else None
        )

    @property
    def description(self) -> str:
        return (
            "运行某个技能 scripts/ 目录下的 Python 脚本并返回 stdout。"
            "只能运行技能 scripts/ 下的 .py 脚本，不能执行任意命令；"
            "args 是传给脚本的命令行参数数组（list[str]，不是 shell 字符串，不要拼成一整串）；"
            "脚本在项目根目录执行；返回 stdout（过长时保留开头并标注截断与总长）；"
            f"超时 {self.timeout:g}s；请优先按 SKILL.md 正文给出的命令与参数调用。"
        )

    def _cwd(self) -> Path:
        if self.project_root is not None:
            return self.project_root
        return self.registry.skills_dir.parent

    def _timeout_message(self, name: str, script: str, stdout: object, stderr: object) -> str:
        parts = [
            f"技能脚本执行超时：{name}/{script}（超过 {self.timeout:g}s，已终止）"
        ]
        err_tail = _tail(stderr, _STDERR_TAIL_CHARS)
        out_tail = _tail(stdout, _STDOUT_TAIL_CHARS)
        if err_tail:
            parts.append("stderr 尾部：\n" + err_tail)
        if out_tail:
            parts.append("stdout 尾部：\n" + out_tail)
        return "\n".join(parts)

    def _failure_message(
        self, name: str, script: str, exit_code: int | None, stdout: object, stderr: object
    ) -> str:
        err_tail = _tail(stderr, _STDERR_TAIL_CHARS)
        out_tail = _tail(stdout, _STDOUT_TAIL_CHARS)
        parts = [f"技能脚本执行失败：{name}/{script}（退出码 {exit_code}）"]
        parts.append("stderr 尾部：\n" + (err_tail or "（空）"))
        if out_tail:
            parts.append("stdout 尾部：\n" + out_tail)
        return "\n".join(parts)

    def run(self, name: str, script: str, args: list[str] | None = None) -> ToolResult:
        if args is None:
            args = []
        if not isinstance(args, list) or not all(isinstance(item, str) for item in args):
            raise ValueError(
                'args 必须是字符串列表（list[str]），例如 ["--date", "2026-12-24"]；不能传 shell 字符串。'
            )
        args = list(args)

        path = self.registry.resolve_script(name, script)
        cwd = self._cwd()
        if not cwd.is_dir():
            raise SkillScriptError(f"技能脚本工作目录不存在：{cwd}")

        command = [sys.executable, "-X", "utf8", str(path), *args]
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                command,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise SkillScriptError(
                self._timeout_message(name, script, exc.stdout, exc.stderr)
            ) from exc
        except OSError as exc:
            raise SkillScriptError(f"无法启动技能脚本 {name}/{script}：{exc}") from exc
        duration_ms = int((time.perf_counter() - started) * 1000)

        raw_stdout = completed.stdout or ""
        raw_stderr = completed.stderr or ""
        if completed.returncode != 0:
            raise SkillScriptError(
                self._failure_message(name, script, completed.returncode, raw_stdout, raw_stderr)
            )

        total_chars = len(raw_stdout)
        truncated = total_chars > self.max_output_chars
        if not raw_stdout.strip():
            content = (
                f"【提示】技能脚本 {name}/{script} 执行成功（退出码 0），但没有 stdout 输出。"
            )
        elif truncated:
            # 保留开头：模型需要读 digest 开头的统计/摘要，而不是被尾部噪声淹没。
            content = raw_stdout[: self.max_output_chars] + (
                f"\n\n【输出已截断】仅保留 stdout 开头 {self.max_output_chars} 字，"
                f"完整输出共 {total_chars} 字。"
            )
        else:
            content = raw_stdout

        return ToolResult(
            content=content,
            data={
                "skill": name,
                "script": script,
                "args": args,
                "exit_code": 0,
                "duration_ms": duration_ms,
                "stdout_chars": total_chars,
                "truncated": truncated,
            },
        )


__all__ = ["LoadSkillTool", "ReadSkillFileTool", "RunSkillScriptTool", "SkillScriptError"]
