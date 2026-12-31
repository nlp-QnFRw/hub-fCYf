"""
读项目内的文本文件：给 Agent 一个「按需读原文」的通用入口。

为什么需要它（而不是把所有文件都塞进上下文）：
  技能的三层渐进式披露里，索引常驻、正文命中后加载、引用层（脚本 / 长表格 / 示例）
  正文提到才去读。前两层由 skills/registry.py 和 ContextManager 负责，
  第三层就差一个「按路径读文件」的工具——否则模型看到 `scripts/xxx.py` 也只能干瞪眼。
  同理，用户临时提到项目里的某个文档、配置、说明时，模型也能自己打开核对。

为什么必须把路径锁在项目根目录内：
  工具的参数来自模型，而模型的输入最终来自用户。一个不设边界的 read_file 等于
  让模型可以读本机任意文件（环境变量、密钥、其它项目），这是最典型的越权面。
  所以用 `Path.resolve()` 展开 `..` 与软链接后再 `relative_to(PROJECT_ROOT)`：
  跳出根目录一律拒绝，并明确告诉模型原因，让它改用相对路径重试。
  另外挡掉 .env 与常见二进制/数据库后缀——文本读取器不该泄露密钥，也不该把
  PDF / SQLite 当文本硬读。

返回结构与其它工具一致：{ok, content, error_type, latency_ms, data}，
失败不抛异常，由 registry.dispatch 兜底，保证 Agent 循环不中断。
"""

from __future__ import annotations

from pathlib import Path

from harness.context import TokenCounter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 单次最多读多少字节与多少字符：文件可以很大，但进上下文的只能是够用的一段。
MAX_FILE_BYTES = 2_000_000
MAX_CHARS = 10_000
HARD_MAX_CHARS = 20_000

# 明确不开放给模型的类型：密钥/环境变量、数据库、缓存与二进制文件。
BLOCKED_SUFFIXES = {
    ".db", ".sqlite", ".sqlite3", ".pyc", ".pkl", ".bin", ".so", ".dll", ".exe",
    ".zip", ".tar", ".gz", ".7z", ".pdf", ".docx", ".doc", ".xlsx", ".xls",
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".ttf", ".woff", ".woff2",
}
BLOCKED_DIRS = {".git", ".codebuddy"}


def _fail(content: str, error_type: str = "bad_args") -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": 0, "data": None}


def _resolve(raw: str) -> tuple[Path | None, str, str]:
    """把模型给的路径解析成项目内的绝对路径，返回 (路径, 展示名, 错误原因)。"""
    key = (raw or "").strip().strip('"\'')
    if not key:
        return None, "", "read_file 需要 path（相对项目根目录的路径，如 skills/risk_scan/SKILL.md）。"

    p = Path(key)
    target = (p if p.is_absolute() else PROJECT_ROOT / p).resolve()
    try:
        rel = target.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return None, "", (
            f"路径超出项目范围：{key}。read_file 只允许读取项目目录内的文本文件，"
            "请传相对路径，不要用 ../ 或指向项目外的绝对路径。"
        )

    parts = rel.split("/")
    name = parts[-1]
    if name == ".env" or name.startswith(".env."):
        return None, "", f"出于安全考虑不允许读取环境变量文件：{rel}。"
    if any(d in BLOCKED_DIRS for d in parts[:-1]):
        return None, "", f"不允许读取该目录：{rel}。"
    if Path(name).suffix.lower() in BLOCKED_SUFFIXES:
        return None, "", f"read_file 只支持 UTF-8 文本文件，不支持 {Path(name).suffix} 类型：{rel}。"
    return target, rel, ""


def read_file(path: str, start_line: int = 1, end_line: int | None = None,
              max_chars: int = MAX_CHARS) -> dict:
    """读项目内一个 UTF-8 文本文件的指定行段，带行号与截断提示。"""
    try:
        start = int(start_line or 1)
        end = int(end_line) if end_line not in (None, "") else None
        cap = int(max_chars or MAX_CHARS)
    except (TypeError, ValueError):
        return _fail("start_line / end_line / max_chars 必须是整数。")
    if start < 1:
        return _fail("start_line 从 1 开始。")
    if end is not None and end < start:
        return _fail(f"end_line ({end}) 不能小于 start_line ({start})。")
    cap = max(1, min(cap, HARD_MAX_CHARS))

    target, rel, err = _resolve(path)
    if err:
        return _fail(err)
    if not target.exists():
        return _fail(f"文件不存在：{rel}。路径相对项目根目录，可先确认文件名。", "empty")
    if not target.is_file():
        return _fail(f"不是文件：{rel}。", "empty")
    if target.stat().st_size > MAX_FILE_BYTES:
        return _fail(f"文件过大（>{MAX_FILE_BYTES // 1000}KB）：{rel}。请用 start_line / end_line 缩小范围。",
                     "empty")

    raw = target.read_bytes()
    if b"\x00" in raw:
        return _fail(f"这是二进制文件，不能当文本读：{rel}。", "empty")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return _fail(f"文件不是 UTF-8 编码，无法按文本读取：{rel}。", "empty")

    lines = text.splitlines()
    total: int = len(lines)
    if total == 0:
        return {"ok": True, "content": f"【文件】{rel}（空文件，0 行）",
                "error_type": None, "latency_ms": 0,
                "data": {"path": rel, "total_lines": 0, "line_range": [0, 0],
                         "chars": 0, "truncated": False}}
    if start > total:
        return _fail(f"文件 {rel} 共 {total} 行，start_line={start} 超出范围。", "empty")

    stop = min(end if end is not None else total, total)
    numbered = [f"{i:>5}  {lines[i - 1]}" for i in range(start, stop + 1)]
    body_parts: list[str] = []
    used = 0
    shown = 0
    for line in numbered:
        if used + len(line) > cap and shown > 0:
            break
        body_parts.append(line)
        used += len(line)
        shown += 1

    truncated = shown < len(numbered)
    body = "\n".join(body_parts)
    first, last = start, start + shown - 1
    counter = TokenCounter()
    head = (f"【文件】{rel}（共 {total} 行，本次第 {first}–{last} 行，"
            f"约 {counter.count(body)} tokens）")
    tail = "\n（内容已按 max_chars 截断，可用 start_line / end_line 分段继续读）" if truncated else ""
    return {
        "ok": True,
        "content": head + "\n" + body + tail,
        "error_type": None,
        "latency_ms": 0,
        "data": {"path": rel, "total_lines": total, "line_range": [first, last],
                 "chars": used, "truncated": truncated},
    }
