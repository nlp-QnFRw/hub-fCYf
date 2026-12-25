#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract a readable source pack from a discovered course group.

Run with the Office runtime Python so python-pptx / python-docx are available.
PDF text uses the bundled macOS PDFKit helper (extract_pdf.swift).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    from discover_courses import discover
except Exception:  # pragma: no cover - only used when imported as a module
    discover = None

IGNORE_NAMES = {
    "requirements.txt", "package.json", "pnpm-lock.yaml", "package-lock.json",
    "yarn.lock", "tsconfig.json", "pyproject.toml", "poetry.lock", "pipfile",
    "pipfile.lock", "license", "license.txt", "notice", "notice.txt",
}


def read_text(path: Path, limit: int) -> str:
    text = path.read_text(encoding="utf-8", errors="ignore")
    return clip(text, limit)


def clip(text: str, limit: int) -> str:
    text = re.sub(r"[ \t]+\n", "\n", text).strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n\n… [截断：原文 {len(text)} 字，只保留前 {limit} 字]"


def iter_shapes(shapes):
    for shape in shapes:
        if getattr(shape, "shape_type", None) == 6 and hasattr(shape, "shapes"):
            yield from iter_shapes(shape.shapes)
        else:
            yield shape


def extract_pptx(path: Path, limit: int) -> str:
    from pptx import Presentation

    prs = Presentation(str(path))
    chunks: list[str] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = [f"### Slide {idx}"]
        for shape in iter_shapes(slide.shapes):
            if getattr(shape, "has_text_frame", False):
                text = "\n".join(p.text for p in shape.text_frame.paragraphs).strip()
                if text:
                    parts.append(text)
            if getattr(shape, "has_table", False):
                rows = []
                for row in shape.table.rows:
                    rows.append(" | ".join(cell.text.strip() for cell in row.cells))
                if rows:
                    parts.append("\n".join(rows))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append("【备注】\n" + notes)
        chunks.append("\n".join(parts))
    return clip("\n\n".join(chunks), limit)


def extract_docx(path: Path, limit: int) -> str:
    from docx import Document

    doc = Document(str(path))
    chunks: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            chunks.append(para.text.strip())
    for table in doc.tables:
        rows = []
        for row in table.rows:
            rows.append(" | ".join(cell.text.strip() for cell in row.cells))
        if rows:
            chunks.append("\n".join(rows))
    return clip("\n\n".join(chunks), limit)


def extract_pdf(path: Path, limit: int) -> str:
    helper = Path(__file__).with_name("extract_pdf.swift")
    if helper.exists():
        try:
            cache_root = Path(os.environ.get("EV4A_NOTES_SWIFT_CACHE", str(Path.cwd() / ".ev4a-notes-cache" / "swift")))
            (cache_root / "clang").mkdir(parents=True, exist_ok=True)
            (cache_root / "swift").mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.setdefault("CLANG_MODULE_CACHE_PATH", str(cache_root / "clang"))
            env.setdefault("SWIFT_MODULECACHE_PATH", str(cache_root / "swift"))
            env.setdefault("SWIFT_MODULE_CACHE_PATH", str(cache_root / "swift"))
            proc = subprocess.run(
                ["swift", str(helper), str(path)],
                capture_output=True, text=True, timeout=240, env=env,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return clip(proc.stdout, limit)
            err = (proc.stderr or "").strip().splitlines()[-1:]
            return f"[PDF 提取失败: {err}]"
        except Exception as exc:
            return f"[PDF 提取失败: {type(exc).__name__}: {exc}]"
    return "[PDF 提取失败：缺少 extract_pdf.swift]"


def extract_textutil(path: Path, limit: int) -> str:
    try:
        proc = subprocess.run(
            ["textutil", "-convert", "txt", "-stdout", str(path)],
            capture_output=True, text=True, timeout=120,
        )
        if proc.returncode == 0:
            return clip(proc.stdout, limit)
        return f"[文档提取失败: {proc.stderr.strip()[:300]}]"
    except Exception as exc:
        return f"[文档提取失败: {type(exc).__name__}: {exc}]"


def extract_file(path: Path, limit: int) -> str:
    suffix = path.suffix.lower()
    if suffix in {".pptx", ".ppt"}:
        return extract_pptx(path, limit)
    if suffix == ".pdf":
        return extract_pdf(path, limit)
    if suffix == ".docx":
        return extract_docx(path, limit)
    if suffix in {".doc", ".rtf"}:
        return extract_textutil(path, limit)
    if suffix in {".md", ".txt", ".srt", ".vtt"}:
        return read_text(path, limit)
    return ""


def list_code_files(project_root: Path, max_files: int = 160) -> list[str]:
    suffixes = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".sql", ".sh", ".ps1"}
    out: list[str] = []
    for p in project_root.rglob("*"):
        if any(part in {".git", "node_modules", ".venv", "venv", "__pycache__", "pretrain_models"} for part in p.parts):
            continue
        if p.is_file() and p.suffix.lower() in suffixes:
            out.append(str(p.relative_to(project_root)))
            if len(out) >= max_files:
                break
    return sorted(out)


def build_source_pack(group: dict, *, max_chars: int, max_total: int) -> str:
    lines: list[str] = []
    lines.append(f"# Source Pack · {Path(group['parent']).name}")
    lines.append("")
    lines.append(f"- 日期：{group.get('date') or '-'}")
    lines.append(f"- 主题：{group.get('topic') or '-'}")
    lines.append(f"- 录制文件：")
    for r in group["recordings"]:
        lines.append(f"  - {r['path']}")
    lines.append(f"- 目标输出：{group['output_pdf']}")
    lines.append("")
    lines.append("> 说明：.ev4a 是课程场次标记；本包不尝试解密，也不伪造逐字稿。")
    lines.append("")

    materials = group["materials"]
    ordered = (
        [("逐字稿", materials.get("transcripts", []))]
        + [("课程投影", materials.get("slides", []))]
        + [("文档", materials.get("documents", []))]
        + [("项目文档", materials.get("code_docs", []))]
        + [("其他笔记", materials.get("notes", []))]
    )
    seen: set[str] = set()
    total = 0
    file_index = 0
    missing: list[str] = []
    for label, paths in ordered:
        for raw in paths:
            p = Path(raw)
            if str(p) in seen or p.name.lower() in IGNORE_NAMES:
                continue
            seen.add(str(p))
            if not p.exists() or p.is_dir():
                missing.append(str(p))
                continue
            file_index += 1
            text = extract_file(p, max_chars)
            if not text.strip():
                continue
            budget = max_total - total
            if budget <= 0:
                lines.append(f"\n> [总配额已用尽：剩余资料未展开，见 {p}]")
                continue
            if len(text) > budget:
                text = clip(text, budget)
            lines.append(f"## 资料 {file_index} · {label} · {p.name}")
            lines.append(f"`{p}`")
            lines.append("")
            lines.append(text)
            lines.append("")
            total += len(text)

    if group.get("project_roots"):
        lines.append("## 代码目录（只列文件名，不展开源码）")
        for root in group["project_roots"]:
            root_path = Path(root)
            lines.append(f"\n### {root_path.name}\n`{root_path}`\n")
            files = list_code_files(root_path)
            lines.extend(f"- {f}" for f in files)
            if len(files) >= 160:
                lines.append("- … [仅列前 160 个代码文件]")
        lines.append("")

    if missing:
        lines.append("## 缺失资料")
        lines.extend(f"- {m}" for m in missing)
        lines.append("")
    lines.append(f"_共展开 {file_index} 个资料文件；正文约 {total} 字符。_")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="从已发现的课程组抽取 source pack")
    parser.add_argument("--root", default=None, help="课程根目录（与 --manifest 二选一）")
    parser.add_argument("--manifest", default=None, help="discover_courses.py 输出的 JSON")
    parser.add_argument("--index", type=int, default=0, help="组索引，从 0 开始")
    parser.add_argument("--only", default=None, help="发现时按路径过滤")
    parser.add_argument("--out", required=True, help="输出 Markdown 路径")
    parser.add_argument("--max-chars", type=int, default=16000, help="单个资料最多保留字符")
    parser.add_argument("--max-total", type=int, default=180000, help="source pack 正文总上限")
    args = parser.parse_args()

    if args.manifest:
        data = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    elif args.root:
        if discover is None:
            print("无法导入 discover_courses.py", file=sys.stderr)
            return 2
        data = discover(Path(args.root), args.only)
    else:
        print("需要 --root 或 --manifest", file=sys.stderr)
        return 2

    groups = data.get("groups", [])
    if not groups:
        print("没有发现课程组", file=sys.stderr)
        return 2
    if args.index < 0 or args.index >= len(groups):
        print(f"组索引越界：{args.index}，共有 {len(groups)} 组", file=sys.stderr)
        return 2

    group = groups[args.index]
    out_path = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pack = build_source_pack(group, max_chars=args.max_chars, max_total=args.max_total)
    out_path.write_text(pack, encoding="utf-8")
    print(f"source pack: {out_path}")
    print(f"group: {Path(group['parent']).name} / {group['topic']}")
    print(f"chars: {len(pack)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
