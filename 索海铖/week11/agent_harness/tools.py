"""
工具层：给模型用的本地工具集 + 注册表。

五个工具，全部围绕「读本地课程资料 / 用技能」：
  list_dir      列目录（清点工作区）
  read_file     按行读文本文件（带行号，可分页）
  search_files  正则搜索文件内容（类似 grep，交叉核对代码用）
  load_skill    加载技能的完整正文（渐进式披露的第二层）
  extract_pptx  调用技能附带的脚本抽取 .pptx 全文（按真实显示页序分页）

约定对齐 code/tools/registry.py：
  - dispatch 永远不抛异常，失败转成 {ok: False, error_type, content} 返回，
    一次工具失败不该打断整条 Agent 循环；
  - 工具描述是写给模型看的：写清什么时候用、返回什么形状。
"""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from agent_harness.skills import SkillRegistry

MAX_READ_LINES = 200
MAX_OBS_CHARS = 30_000
MAX_SEARCH_BYTES = 2_000_000
_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}
_BINARY_SUFFIXES = {
    ".pdf", ".pptx", ".ppt", ".png", ".jpg", ".jpeg", ".gif", ".zip", ".pkl", ".bin",
    ".faiss", ".db", ".sqlite", ".pyc", ".exe", ".dll", ".xlsx", ".docx", ".woff", ".ttf",
}


class ToolError(Exception):
    """工具执行失败（可预期，带人话原因）。"""


def workspace_root() -> Path:
    """工作区根目录：默认是本包所在目录的上一级，可用 HARNESS_WORKSPACE 覆盖。"""
    env = os.getenv("HARNESS_WORKSPACE", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": (
                "列出工作区内某个目录的文件和子目录（类型、大小）。"
                "用于清点工作区：找到 pptx、code/、文档的位置。"
                "\n不要用它读文件内容——读内容用 read_file。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "目录路径，相对工作区根目录，默认 \".\"（工作区根）。",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "按行读取工作区（或技能目录）内的文本文件，返回带行号的内容。"
                "默认每次最多 200 行；大文件用 start_line / end_line 分段读。"
                "\n不要用于二进制文件（pdf/pptx）；读 pptx 内容先用 extract_pptx 抽成文本。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径，相对工作区根目录（或技能目录）。"},
                    "start_line": {"type": "integer", "description": "起始行，1-based，默认 1。"},
                    "end_line": {
                        "type": "integer",
                        "description": "结束行（含）；默认 0，表示从 start_line 起最多读 200 行。",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": (
                "在工作区文件内容里做正则搜索（类似 grep），返回「相对路径:行号: 内容」列表。"
                "用于按专有名词（函数名、指标名、术语）快速定位代码或文档，例如交叉核对课件与 code/。"
                "\npattern 是 Python 正则，不区分大小写；搜字面量里的括号、点号记得转义。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "正则表达式。"},
                    "path": {"type": "string", "description": "搜索目录，默认 \".\"（工作区根）。"},
                    "glob": {"type": "string", "description": "只搜匹配的文件名/相对路径通配符，如 \"*.py\"。可省略。"},
                    "max_hits": {"type": "integer", "description": "最多返回几条命中，默认 30，最大 100。"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": (
                "加载指定技能（.qoder/skills/<name>/SKILL.md）的完整正文：工作流、口径、输出格式与常见坑。"
                "\n【可用技能】索引只给一行摘要；任务与某技能匹配时先调用它拿完整步骤再执行，"
                "不要凭摘要猜测流程细节。"
                "\n返回正文里提到的 scripts/ 脚本已封装成工具（如 extract_pptx）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名，照抄【可用技能】里的 name。"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_pptx",
            "description": (
                "调用 summarize-course-pptx 技能附带的抽取脚本，把 .pptx 按真实显示页序抽成纯文本："
                "每页以 \"===== PAGE n =====\" 分页，表格以 \"TABLE:\" 行块给出。"
                "\n用于完整阅读课程课件内容；不要凭印象回答课件里的数字与表述。"
                "\n整份课件较大时用 pages 参数分段抽（如 \"1,3,5-7\"），页码即真实显示页序。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pptx": {
                        "type": "string",
                        "description": ".pptx 文件路径，相对工作区根目录，如 week11_记忆与技能.pptx。",
                    },
                    "pages": {
                        "type": "string",
                        "description": "要抽的页，1-based 显示页序，如 \"1,3,5-7\"。省略=全部页。",
                    },
                },
                "required": ["pptx"],
            },
        },
    },
]


def _elapsed(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


class ToolBox:
    """工具注册表 + 执行器。工作区与技能目录在这里统一解析路径。"""

    def __init__(self, skills: SkillRegistry, workspace: Path | None = None):
        self.skills = skills
        self.workspace = (workspace or workspace_root()).resolve()
        self._impls = {
            "list_dir": self.list_dir,
            "read_file": self.read_file,
            "search_files": self.search_files,
            "load_skill": self.load_skill,
            "extract_pptx": self.extract_pptx,
        }

    def specs(self) -> list[dict]:
        """原样返回 OpenAI function-calling 的 schema。"""
        return TOOL_SPECS

    def dispatch(self, name: str, args: dict) -> dict:
        """执行一个工具。永远不抛异常——失败也变成结构化结果返回。"""
        t0 = time.perf_counter()
        impl = self._impls.get(name)
        if impl is None:
            return {"ok": False, "content": f"没有名为 {name} 的工具。可用工具：{', '.join(self._impls)}",
                    "error_type": "exec_error", "latency_ms": _elapsed(t0)}
        try:
            content = impl(**(args or {}))
            text = str(content)
            ok = bool(text.strip())
            return {"ok": ok, "content": text,
                    "error_type": None if ok else "empty", "latency_ms": _elapsed(t0)}
        except TypeError as e:
            return {"ok": False, "content": f"参数不匹配（{name}）：{e}",
                    "error_type": "exec_error", "latency_ms": _elapsed(t0)}
        except ToolError as e:
            return {"ok": False, "content": str(e),
                    "error_type": "exec_error", "latency_ms": _elapsed(t0)}
        except Exception as e:  # 兜底，保证循环不断
            return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                    "error_type": "exec_error", "latency_ms": _elapsed(t0)}

    # ------------------------------------------------------------ 路径与显示

    def _resolve(self, raw: str) -> Path:
        """把模型给的路径解析成绝对路径；只允许工作区与技能目录两个根。"""
        s = (raw or "").strip().strip('"').strip("'") or "."
        p = Path(s)
        if not p.is_absolute():
            p = self.workspace / p
        p = p.resolve()
        roots = [self.workspace]
        if self.skills.dir.exists():
            roots.append(self.skills.dir.resolve())
        if not any(p == r or r in p.parents for r in roots):
            raise ToolError(f"路径超出允许范围（只能在工作区或技能目录内）：{raw}")
        return p

    def _display(self, p: Path) -> str:
        for root, prefix in ((self.workspace, ""), (self.skills.dir, "skills/")):
            try:
                return prefix + p.relative_to(root.resolve()).as_posix()
            except (ValueError, OSError):
                continue
        return p.as_posix()

    # ------------------------------------------------------------ 工具实现

    def list_dir(self, path: str = ".") -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"目录不存在：{path}")
        if p.is_file():
            raise ToolError(f"{path} 是文件；读内容用 read_file，列目录请传目录路径")
        rows = []
        for child in sorted(p.iterdir(), key=lambda x: (x.is_file(), x.name.lower())):
            shown = self._display(child)
            if child.is_dir():
                rows.append(f"[DIR]             {shown}/")
            else:
                try:
                    size = child.stat().st_size
                except OSError:
                    size = 0
                rows.append(f"{size:>10}  {shown}")
        head = f"{self._display(p) or '.'}（{len(rows)} 项）："
        return head + ("\n" + "\n".join(rows) if rows else "（空）")

    def read_file(self, path: str, start_line: int = 1, end_line: int = 0) -> str:
        p = self._resolve(path)
        if not p.exists():
            raise ToolError(f"文件不存在：{path}")
        if p.is_dir():
            raise ToolError(f"{path} 是目录；列目录用 list_dir")
        data = p.read_bytes()
        if b"\x00" in data[:2048]:
            raise ToolError(f"{path} 看起来是二进制文件，read_file 只读文本")
        lines = data.decode("utf-8", errors="replace").splitlines()
        total = len(lines)
        start = max(1, int(start_line or 1))
        if start > total:
            return f"（文件共 {total} 行，start_line={start} 超出范围）"
        if end_line and int(end_line) > 0:
            end = min(total, max(start, int(end_line)))
        else:
            end = min(total, start + MAX_READ_LINES - 1)
        end = min(end, start + MAX_READ_LINES - 1)  # 单次最多 200 行
        text = "\n".join(f"{i}: {lines[i - 1]}" for i in range(start, end + 1))
        if len(text) > MAX_OBS_CHARS:
            text = text[:MAX_OBS_CHARS] + "\n…（输出过长已截断）"
        return f"{text}\n[共 {total} 行；已显示 {start}-{end} 行，可用 start_line/end_line 继续]"

    def search_files(self, pattern: str, path: str = ".", glob: str = "", max_hits: int = 30) -> str:
        root = self._resolve(path)
        if not root.exists():
            raise ToolError(f"路径不存在：{path}")
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            raise ToolError(f"正则不合法：{e}")
        limit = max(1, min(int(max_hits or 30), 100))
        files = [root] if root.is_file() else sorted(root.rglob("*"))
        hits: list[str] = []
        scanned = 0
        for f in files:
            if not f.is_file():
                continue
            if any(part in _SKIP_DIRS for part in f.parts):
                continue
            if f.suffix.lower() in _BINARY_SUFFIXES:
                continue
            rel = self._display(f)
            if glob and not (fnmatch.fnmatch(f.name, glob) or fnmatch.fnmatch(rel, glob)):
                continue
            try:
                if f.stat().st_size > MAX_SEARCH_BYTES:
                    continue
                raw = f.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw[:2048]:
                continue
            scanned += 1
            for lineno, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {line.strip()[:240]}")
                    if len(hits) >= limit:
                        break
            if len(hits) >= limit:
                break
        if not hits:
            return f"没有找到匹配 {pattern!r} 的内容（扫描了 {scanned} 个文本文件）。"
        return (f"匹配 {len(hits)} 条（pattern={pattern!r}，最多显示 {limit} 条；扫描 {scanned} 个文件）：\n"
                + "\n".join(hits))

    def load_skill(self, name: str) -> str:
        skill = self.skills.find(name)
        if skill is None:
            avail = ", ".join(self.skills.names()) or "（无）"
            raise ToolError(f"没有名为 {name} 的技能。可用技能：{avail}")
        body = skill["body"].strip()
        footer = f"\n\n---\n[技能名] {skill['name']}"
        # 技能正文按 Qoder IDE 的工具口径写（ls / Read / Grep / MCP），
        # 这里给出到本 harness 工具的对照，否则模型可能去调不存在的工具。
        footer += (
            "\n[工具名对照] 正文里的工具请用本 harness 的等价工具："
            "ls → list_dir；Read → read_file；Grep → search_files；"
            "extract_pptx_text.py 脚本 → extract_pptx；"
            "read_slide / office-pdf 等 MCP 工具本 harness 不提供："
            "页面细节用 extract_pptx 分段抽取，PDF 导出改为在最终回答输出完整 Markdown。"
        )
        sdir = skill["dir"] / "scripts"
        if sdir.is_dir():
            scripts = [p.name for p in sorted(sdir.iterdir()) if p.is_file()]
            if scripts:
                footer += (f"\n[技能附带的脚本] {', '.join(scripts)}"
                           "（extract_pptx_text.py 已封装为工具 extract_pptx，直接调用工具即可）")
        return body + footer

    def extract_pptx(self, pptx: str, pages: str = "") -> str:
        script = self.skills.script_path("summarize-course-pptx", "extract_pptx_text.py")
        if script is None:  # 兜底：任意技能目录下的同名脚本
            for s in self.skills.list_skills():
                cand = s["dir"] / "scripts" / "extract_pptx_text.py"
                if cand.exists():
                    script = cand
                    break
        if script is None:
            raise ToolError("没有找到 pptx 抽取脚本（.qoder/skills/*/scripts/extract_pptx_text.py）")

        target = self._resolve(pptx)
        if not target.exists():
            raise ToolError(f"pptx 不存在：{pptx}")
        if target.suffix.lower() != ".pptx":
            raise ToolError(f"只支持 .pptx 文件：{pptx}")

        cmd = [sys.executable, str(script), str(target)]
        if str(pages).strip():
            cmd += ["--pages", str(pages).strip()]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=60)
        except subprocess.TimeoutExpired:
            raise ToolError("抽取 pptx 超时（>60s）")
        out = (proc.stdout or "").strip()
        if proc.returncode != 0:
            err = (proc.stderr or "").strip() or out
            raise ToolError(f"抽取失败（退出码 {proc.returncode}）：{err[:500]}")
        if not out:
            return "（没有抽取到任何文本：请确认 pptx 路径是否正确、pages 页范围是否有效）"
        if len(out) > MAX_OBS_CHARS:
            return out[:MAX_OBS_CHARS] + (
                f"\n…（已截断：输出共 {len(out)} 字符；请用 pages 参数分段抽取，如 pages=\"1-10\"）")
        return out
