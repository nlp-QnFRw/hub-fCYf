#!/usr/bin/env python3
"""从 .pptx 逐页抽取文字，输出按页编号的 Markdown（只用标准库）。

用法:
    python scripts/extract_pptx.py <课件.pptx> --out slides.md
    python scripts/extract_pptx.py <课件.pptx> --out slides.md --no-notes

输出约定（check_coverage.py 依赖这个格式）:
    ## P{页码}
    页内文字
    > 备注：演讲者备注（有才输出）

几个容易踩的点都在这里处理了:
  - 页序以 ppt/presentation.xml 的 sldIdLst 为准，不按字符串排序；
  - 文字在 <a:t> 里，按 shape 段落拼，表格按行/单元格拼；
  - 隐藏页标 [隐藏页]；图片页标 [图片]；图表页标 [图表]（数据不在 slide XML 里）；
  - 备注页通过 slide 的 rels 关系找，不猜 notesSlideN 的编号。
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

A = "http://schemas.openxmlformats.org/drawingml/2006/main"
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"

AT = f"{{{A}}}t"
AP = f"{{{A}}}p"
ATBL = f"{{{A}}}tbl"
ATR = f"{{{A}}}tr"
ATC = f"{{{A}}}tc"
CHART = f"{{{C}}}chart"
TITLE_PH = {"title", "ctrTitle"}


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1]


def _norm_target(base_part: str, target: str) -> str:
    """把 rels 里的相对 Target 解析成 zip 内的绝对路径。"""
    if target.startswith("/"):
        return target.lstrip("/")
    base_dir = base_part.rsplit("/", 1)[0]
    parts = base_dir.split("/")
    for seg in target.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if parts:
                parts.pop()
        else:
            parts.append(seg)
    return "/".join(parts)


def _rels(zf: zipfile.ZipFile, part: str) -> dict[str, str]:
    """读某个 part 的 rels，返回 {rId: zip 内绝对路径}。"""
    maybe = re.match(r"^(.*?)([^/]+)$", part)
    rels_path = f"{maybe.group(1)}_rels/{maybe.group(2)}.rels"
    if rels_path not in zf.namelist():
        return {}
    out: dict[str, str] = {}
    root = ET.fromstring(zf.read(rels_path))
    for rel in root.findall(f"{{{PKG_REL}}}Relationship"):
        rid = rel.get("Id")
        target = rel.get("Target")
        if rid and target:
            out[rid] = _norm_target(part, target)
    return out


def slide_order(zf: zipfile.ZipFile) -> list[str]:
    """按 presentation.xml 的 sldIdLst 给出 slide part 顺序；失败则按数字排序。"""
    names = set(zf.namelist())
    if "ppt/presentation.xml" in names and "ppt/_rels/presentation.xml.rels" in names:
        try:
            rels = _rels(zf, "ppt/presentation.xml")
            root = ET.fromstring(zf.read("ppt/presentation.xml"))
            order = []
            for sld in root.findall(f".//{{{P}}}sldIdLst/{{{P}}}sldId"):
                rid = sld.get(f"{{{R}}}id")
                if rid and rid in rels:
                    order.append(rels[rid])
            order = [p for p in order if p in names]
            if order:
                return order
        except ET.ParseError:
            pass
    found = [n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)]
    return sorted(found, key=lambda n: int(re.findall(r"\d+", n)[0]))


def _para_text(p_el) -> str:
    return "".join(t.text or "" for t in p_el.iter(AT)).strip()


def _collect_sp(sp, lines: list[str]) -> None:
    is_title = any(
        ph.get("type") in TITLE_PH
        for ph in sp.iter(f"{{{P}}}ph")
    )
    first = True
    for p_el in sp.iter(AP):
        text = _para_text(p_el)
        if not text:
            continue
        if is_title and first:
            lines.append(f"【标题】{text}")
            first = False
        else:
            lines.append(text)


def _collect_table(tbl, lines: list[str]) -> None:
    for tr in tbl.findall(f"{{{A}}}tr"):
        cells = []
        for tc in tr.findall(f"{{{A}}}tc"):
            cells.append(" ".join(_para_text(p) for p in tc.iter(AP) if _para_text(p)))
        if any(cells):
            lines.append("| " + " | ".join(cells) + " |")


def _walk(node, lines: list[str]) -> None:
    tag = _local(node.tag)
    if tag == "sp":
        _collect_sp(node, lines)
    elif tag == "graphicFrame":
        tbl = node.find(f".//{ATBL}")
        if tbl is not None:
            _collect_table(tbl, lines)
        elif node.find(f".//{CHART}") is not None:
            lines.append("[图表]")
        else:
            lines.append("[图形]")
    elif tag == "pic":
        lines.append("[图片]")
    elif tag == "grpSp":
        for child in node:
            _walk(child, lines)
    elif tag in ("spTree",):
        for child in node:
            _walk(child, lines)


def extract_slide(xml_bytes: bytes) -> tuple[list[str], bool]:
    root = ET.fromstring(xml_bytes)
    hidden = root.get("show") == "0"
    lines: list[str] = []
    sp_tree = root.find(f".//{{{P}}}spTree")
    if sp_tree is not None:
        for child in sp_tree:
            _walk(child, lines)
    return lines, hidden


def extract_notes(zf: zipfile.ZipFile, slide_part: str) -> list[str]:
    rels = _rels(zf, slide_part)
    for target in rels.values():
        if "/notesSlides/" in target and target in zf.namelist():
            root = ET.fromstring(zf.read(target))
            out = []
            for p_el in root.iter(AP):
                text = _para_text(p_el)
                if text and not text.isdigit():  # 跳过备注页里的页码占位符
                    out.append(text)
            return out
    return []


def extract(path: Path, with_notes: bool = True) -> tuple[str, dict]:
    zf = zipfile.ZipFile(path)
    order = slide_order(zf)
    blocks: list[str] = []
    page_chars = 0
    hidden_pages: list[int] = []
    for idx, part in enumerate(order, start=1):
        page_no = idx
        lines, hidden = extract_slide(zf.read(part))
        if hidden:
            hidden_pages.append(page_no)
        body = "\n".join(lines) if lines else "（本页无可抽取文字）"
        page_chars += len(re.sub(r"\s+", "", body))
        block = [f"## P{page_no}", ""]
        if hidden:
            block += ["[隐藏页]", ""]
        block += [body, ""]
        if with_notes:
            notes = extract_notes(zf, part)
            if notes:
                block += ["> 备注：" + " / ".join(notes), ""]
        blocks.append("\n".join(block))
    header = (
        f"# {path.stem} — 课件原文\n\n"
        f"> 自动抽取自 `{path.name}`；共 {len(order)} 页，约 {page_chars} 字（不含空白）。\n"
        f"> `[图片]` / `[图表]` 表示该页内容主要在图片或图表里，文字可能不全。\n\n"
    )
    stats = {
        "pages": len(order),
        "chars": page_chars,
        "hidden": hidden_pages,
    }
    return header + "\n".join(blocks), stats


def main() -> int:
    ap = argparse.ArgumentParser(description="从 .pptx 逐页抽取文字")
    ap.add_argument("pptx", help=".pptx 文件路径")
    ap.add_argument("--out", help="输出 Markdown 路径；不给就打印到 stdout")
    ap.add_argument("--no-notes", action="store_true", help="不抽演讲者备注")
    args = ap.parse_args()

    path = Path(args.pptx)
    if not path.exists():
        print(f"[错误] 文件不存在：{path}", file=sys.stderr)
        return 2
    try:
        md, stats = extract(path, with_notes=not args.no_notes)
    except zipfile.BadZipFile:
        print(f"[错误] {path.name} 不是合法的 .pptx（zip 打不开）", file=sys.stderr)
        return 2

    if stats["pages"] == 0:
        print("[错误] 文件里没有找到任何 slide", file=sys.stderr)
        return 2

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"[OK] {stats['pages']} 页 / 约 {stats['chars']} 字 → {out}", file=sys.stderr)
        if stats["hidden"]:
            print(f"[提示] 隐藏页：{stats['hidden']}", file=sys.stderr)
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
