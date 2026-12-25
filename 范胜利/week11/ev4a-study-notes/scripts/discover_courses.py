#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Discover .ev4a course recordings and their companion materials.

This script is read-only. It groups recordings by parent folder + date + topic,
so a morning/afternoon pair for the same lesson becomes one note group.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

DEFAULT_ROOT = Path.home() / "Desktop" / "八斗学院" / "八斗精品班"

SLIDE_SUFFIXES = {".pptx", ".ppt"}
DOC_SUFFIXES = {".pdf", ".docx", ".doc", ".rtf"}
NOTE_SUFFIXES = {".md", ".txt"}
TRANSCRIPT_SUFFIXES = {".srt", ".vtt"}
KEY_DOC_NAMES = {
    "readme.md", "architecture.md", "usage_guide.md", "resume_guide.md",
    "eval_teaching.md", "rag_eval_design.md", "graph_eval_design.md",
    "table_handling.md", "notes_llm.md", "notes_discriminative.md",
}
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    "pretrain_models", "outputs", "data", "dist", "build", ".idea", ".vscode",
}
OUTPUT_MARKER = "学生视角学习笔记"
IGNORE_NAMES = {
    "requirements.txt", "package.json", "pnpm-lock.yaml", "package-lock.json",
    "yarn.lock", "tsconfig.json", "pyproject.toml", "poetry.lock", "pipfile",
    "pipfile.lock", "license", "license.txt", "notice", "notice.txt",
}


def norm_topic(text: str) -> str:
    return re.sub(r"[\s_\-—–·,，.。()（）]+", "", text or "").lower()


def derive_topic(stem: str) -> str:
    s = stem
    s = re.sub(r"^20\d{2}[-_]?\d{2}[-_]?\d{2}[_\-\s]*", "", s)
    s = re.sub(r"^\d{4}[_\-\s]+", "", s)
    s = re.sub(r"[_\-\s]*(上午|下午|早上|晚上|am|pm)\s*$", "", s, flags=re.I)
    s = s.strip(" _-—–·")
    return s


def sanitize_name(text: str) -> str:
    s = re.sub(r'[\s/\\:*?"<>|]+', "_", text.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "课程"


def output_stem(parent: Path, topic: str) -> str:
    label = sanitize_name(parent.name)
    if topic and norm_topic(topic) not in norm_topic(label):
        label = f"{label}_{sanitize_name(topic)}"
    return f"{label}_{OUTPUT_MARKER}"


def is_hidden(path: Path) -> bool:
    return any(part.startswith(".") for part in path.parts)


def collect_materials(group_dir: Path) -> tuple[dict, list[str], list[str]]:
    slides: list[str] = []
    documents: list[str] = []
    transcripts: list[str] = []
    code_docs: list[str] = []
    notes: list[str] = []
    project_roots: list[str] = []
    warnings: list[str] = []
    seen: set[str] = set()

    def add(bucket: list[str], p: Path) -> None:
        key = str(p)
        if key in seen:
            return
        seen.add(key)
        bucket.append(key)

    group_dir = group_dir.resolve()
    for dirpath, dirnames, filenames in os.walk(group_dir):
        current = Path(dirpath)
        try:
            rel_depth = len(current.relative_to(group_dir).parts)
        except ValueError:
            continue
        if rel_depth > 5:
            dirnames[:] = []
            continue
        dirnames[:] = [
            d for d in dirnames
            if d not in SKIP_DIRS and not d.startswith(".") and not d.endswith(".app")
        ]

        for filename in filenames:
            p = current / filename
            if is_hidden(p) or OUTPUT_MARKER in p.name or p.name.lower() in IGNORE_NAMES:
                continue
            suffix = p.suffix.lower()
            if suffix == ".ev4a":
                continue
            if suffix in SLIDE_SUFFIXES:
                add(slides, p)
            elif suffix in DOC_SUFFIXES:
                add(documents, p)
            elif suffix in TRANSCRIPT_SUFFIXES:
                add(transcripts, p)
            elif suffix in NOTE_SUFFIXES:
                lower = filename.lower()
                if lower in KEY_DOC_NAMES or any(part == "code" for part in p.parts) and suffix == ".md":
                    add(code_docs, p)
                elif any(word in filename.lower() for word in ("transcript", "字幕", "实录", "录音", "转写")):
                    add(transcripts, p)
                else:
                    add(notes, p)

        # A "project root" is a directory that looks like a runnable/code project.
        if rel_depth <= 3:
            names = {name.lower() for name in filenames}
            if ("main.py" in names and "readme.md" in names) or ("requirements.txt" in names and "readme.md" in names):
                project_roots.append(str(current))

    materials = {
        "slides": slides,
        "documents": documents,
        "transcripts": transcripts,
        "code_docs": code_docs,
        "notes": notes,
        "project_roots": project_roots,
    }

    usable = bool(slides or documents or transcripts or code_docs or notes)
    if not usable:
        warnings.append("未发现 PPTX/PDF/DOCX/逐字稿/项目文档；无法可靠生成知识点，需向用户索取课程资料。")
    if not transcripts:
        warnings.append("未发现逐字稿；.ev4a 只作为课程场次标记，不尝试解密或伪造逐字稿。")
    if project_roots and not code_docs:
        warnings.append("发现代码工程但没有 README/架构文档；只能参考目录结构，需额外阅读关键代码。")
    if not project_roots:
        warnings.append("未发现代码工程；笔记将以课程投影/文档为主，不编造项目实现细节。")
    return materials, warnings, project_roots


def discover(root: Path, only: str | None = None) -> dict:
    root = root.expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"根目录不存在: {root}")
    recordings = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".ev4a"),
        key=lambda p: str(p).lower(),
    )
    if only:
        needle = only.lower()
        recordings = [p for p in recordings if needle in str(p).lower()]
    groups: dict[tuple[str, str, str], list[Path]] = {}
    for p in recordings:
        date_match = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})", p.stem)
        date = "".join(date_match.groups()) if date_match else ""
        topic = derive_topic(p.stem) or p.parent.name
        key = (str(p.parent), date, norm_topic(topic))
        groups.setdefault(key, []).append(p)

    result = {
        "root": str(root),
        "generated_at": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "recording_count": len(recordings),
        "group_count": len(groups),
        "groups": [],
    }

    for idx, ((parent, date, _), files) in enumerate(sorted(groups.items()), start=1):
        topic = derive_topic(files[0].stem) or Path(parent).name
        materials, warnings, project_roots = collect_materials(Path(parent))
        stem = output_stem(Path(parent), topic)
        result["groups"].append({
            "index": idx - 1,
            "group_id": f"{Path(parent).name}-{date or 'nodate'}-{norm_topic(topic)}",
            "parent": parent,
            "date": date,
            "topic": topic,
            "recordings": [
                {"path": str(p), "name": p.name, "bytes": p.stat().st_size}
                for p in files
            ],
            "output_dir": parent,
            "output_stem": stem,
            "output_pdf": str(Path(parent) / f"{stem}.pdf"),
            "output_docx": str(Path(parent) / f"{stem}.docx"),
            "has_existing_note": (Path(parent) / f"{stem}.pdf").exists(),
            "materials": materials,
            "project_roots": project_roots,
            "warnings": warnings,
        })
    return result


def print_human(result: dict) -> None:
    print(f"根目录: {result['root']}")
    print(f"找到 {result['recording_count']} 个 .ev4a -> {result['group_count']} 组")
    for g in result["groups"]:
        m = g["materials"]
        print(f"\n[{g['index']}] {Path(g['parent']).name}")
        print(f"    日期/主题: {g['date'] or '-'} / {g['topic']}")
        print("    录制: " + "；".join(Path(r['path']).name for r in g["recordings"]))
        print(
            "    资料: "
            f"PPTX={len(m['slides'])} PDF/DOCX={len(m['documents'])} "
            f"逐字稿={len(m['transcripts'])} 代码文档={len(m['code_docs'])} 其他笔记={len(m['notes'])} "
            f"工程={len(m['project_roots'])}"
        )
        print(f"    输出: {g['output_pdf']}")
        if g["has_existing_note"]:
            print("    注意: 目标 PDF 已存在")
        for w in g["warnings"]:
            print("    警告: " + w)


def main() -> int:
    parser = argparse.ArgumentParser(description="发现 .ev4a 课程录制及配套资料（只读）")
    parser.add_argument("--root", default=str(DEFAULT_ROOT), help="课程根目录")
    parser.add_argument("--only", default=None, help="只保留路径中包含该字符串的录制")
    parser.add_argument("--json", action="store_true", help="输出 JSON")
    parser.add_argument("--out", default=None, help="把 JSON 写到文件")
    args = parser.parse_args()
    try:
        result = discover(Path(args.root), args.only)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
