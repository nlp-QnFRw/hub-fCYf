#!/usr/bin/env python3
"""学习笔记自检：逐页覆盖、每节自测、字数比。

用法:
    python scripts/check_coverage.py --slides slides.md --notes notes.md
    python scripts/check_coverage.py --slides slides.md --notes notes.md --min-ratio 0.15 --max-ratio 0.60

依赖 slides.md 的页标题格式 `## P{n}`（extract_pptx.py 的输出）。
笔记里用 `P12`、`P8–P12`、`第 8 页` 引用来源页面。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SLIDE_HEAD = re.compile(r"^##\s+P(\d+)\s*$", re.M)
SECTION_HEAD = re.compile(r"^##\s+(.+)$", re.M)
# 引用：P12 / P8–P12 / P8-12 / P8~P12；也支持「第 8 页 / 第 8–12 页」
REF_RANGE = re.compile(r"P(\d+)\s*(?:[–—~至\-]\s*P?(\d+))?")
REF_CN = re.compile(r"第\s*(\d+)\s*(?:[–—~至\-]\s*(\d+)\s*)?页")
NON_CONTENT_SECTIONS = ("速查", "附录", "作业", "待办", "参考", "对照")


def non_space_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def parse_slides(text: str) -> dict[int, str]:
    heads = list(SLIDE_HEAD.finditer(text))
    out: dict[int, str] = {}
    for i, m in enumerate(heads):
        start = m.end()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        out[int(m.group(1))] = text[start:end]
    return out


def parse_refs(text: str) -> set[int]:
    refs: set[int] = set()
    for rx in (REF_RANGE, REF_CN):
        for m in rx.finditer(text):
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) else a
            if a > b:
                a, b = b, a
            refs.update(range(a, b + 1))
    return refs


def parse_sections(notes: str) -> list[tuple[str, str]]:
    heads = list(SECTION_HEAD.finditer(notes))
    sections = []
    for i, m in enumerate(heads):
        start = m.end()
        end = heads[i + 1].start() if i + 1 < len(heads) else len(notes)
        sections.append((m.group(1).strip(), notes[start:end]))
    return sections


def main() -> int:
    ap = argparse.ArgumentParser(description="学习笔记自检")
    ap.add_argument("--slides", required=True)
    ap.add_argument("--notes", required=True)
    ap.add_argument("--min-ratio", type=float, default=0.15)
    ap.add_argument("--max-ratio", type=float, default=0.60)
    ap.add_argument("--quiet", action="store_true", help="只打印结论行")
    args = ap.parse_args()

    slides_text = Path(args.slides).read_text(encoding="utf-8")
    notes_text = Path(args.notes).read_text(encoding="utf-8")

    slides = parse_slides(slides_text)
    if not slides:
        print("[FAIL] slides.md 里没有 `## P{n}` 页标题，无法检查")
        return 2

    refs = parse_refs(notes_text)
    missing = sorted(set(slides) - refs)
    extra = sorted(refs - set(slides))

    sections = parse_sections(notes_text)
    content_sections = [
        (t, b) for t, b in sections
        if not any(k in t for k in NON_CONTENT_SECTIONS)
    ]
    no_selftest = [t for t, b in content_sections if "自测" not in b]
    no_question = [
        t for t, b in content_sections
        if "这一节回答的问题" not in b and "**问题**" not in b
    ]

    slide_chars = non_space_len(slides_text)
    note_chars = non_space_len(notes_text)
    ratio = note_chars / slide_chars if slide_chars else 0.0

    banned = [w for w in ("详见课件", "TODO", "待补") if w in notes_text]

    checks: list[tuple[str, bool, str]] = []
    checks.append((
        "逐页覆盖",
        not missing,
        "全部覆盖" if not missing else f"缺页：{missing}",
    ))
    checks.append((
        "引用页存在",
        not extra,
        "引用都在课件范围内" if not extra else f"引用了不存在的页：{extra}",
    ))
    checks.append((
        "每节有自测",
        not no_selftest,
        f"{len(content_sections)} 节都有自测" if not no_selftest else f"缺自测：{no_selftest}",
    ))
    checks.append((
        "每节有问题句",
        not no_question,
        "都有「这一节回答的问题」" if not no_question else f"缺问题句：{no_question}",
    ))
    checks.append((
        "字数比",
        args.min_ratio <= ratio <= args.max_ratio,
        f"笔记 {note_chars} / 课件 {slide_chars} = {ratio:.1%}"
        f"（要求 {args.min_ratio:.0%}–{args.max_ratio:.0%}）",
    ))
    checks.append((
        "无空话占位",
        not banned,
        "无" if not banned else f"出现：{banned}",
    ))

    ok = all(passed for _, passed, _ in checks)
    if not args.quiet:
        for name, passed, detail in checks:
            print(f"[{'PASS' if passed else 'FAIL'}] {name}：{detail}")
    print(f"[{'PASS' if ok else 'FAIL'}] 总体：{sum(p for _, p, _ in checks)}/{len(checks)} 项通过"
          f"（{len(slides)} 页课件，{len(content_sections)} 个内容节）")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
