#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract complete per-slide text from a .pptx so a deck can be summarised faithfully.

Usage:
    python extract_pptx_text.py <deck.pptx> [--pages 1,3,5-7] [--out FILE] [--no-tables]

Output format:
    ===== PAGE 1 =====
    <one text body per line; paragraphs inside a body joined by " || ">
    TABLE:
    <row> | <cell> | <cell>

Why this script exists (all three are real failures hit before):
  1. Slide XML stores shape text in <p:txBody> (presentationml ns) but table
     cell text in <a:txBody> (drawingml ns). Matching only one namespace
     silently returns empty pages.
  2. Windows git-bash stdout is GBK -> Chinese/Unicode minus crashes with
     UnicodeEncodeError. We force UTF-8 and also offer --out to write a file.
  3. The MCP read_context dump is huge (geometry noise) and truncates long
     bodies, which loses the second half of bullet lists and tables.
"""

import argparse
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

# Windows consoles / pipes default to GBK; force UTF-8 before printing anything.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
A = "{%s}" % NS_A


def local(tag):
    return tag.rsplit("}", 1)[-1]


def slide_parts_in_order(zf):
    """Display order from presentation.xml sldIdLst; falls back to slideN numeric order."""
    try:
        pres = ET.fromstring(zf.read("ppt/presentation.xml"))
        rels = ET.fromstring(zf.read("ppt/_rels/presentation.xml.rels"))
        relmap = {rel.get("Id"): rel.get("Target", "") for rel in rels}
        lst = pres.find("{%s}sldIdLst" % NS_P)
        order = []
        for sld in list(lst):
            rid = sld.get("{%s}id" % NS_R)
            target = relmap.get(rid, "").replace("\\", "/")
            if not target:
                continue
            if target.startswith("/"):
                target = target.lstrip("/")
            elif not target.startswith("ppt/"):
                target = "ppt/" + target
            if target in zf.namelist():
                order.append(target)
        if order:
            return order
    except Exception:
        pass
    names = [n for n in zf.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)]
    return sorted(names, key=lambda s: int(re.findall(r"\d+", s)[0]))


def para_text(p):
    parts = []
    for el in p.iter():
        tag = local(el.tag)
        if tag == "t":
            parts.append(el.text or "")
        elif tag == "br":
            parts.append(" ")
    return "".join(parts).strip()


def table_rows(tbl):
    rows = []
    for tr in tbl.findall(A + "tr"):
        cells = []
        for tc in tr.findall(A + "tc"):
            paras = []
            for tb in tc.iter():
                if local(tb.tag) != "txBody":
                    continue
                for p in tb.findall(A + "p"):
                    t = para_text(p)
                    if t:
                        paras.append(t)
            cells.append(" / ".join(paras))
        rows.append(" | ".join(cells))
    return rows


def extract_slide(root, with_tables=True):
    lines = []
    table_bodies = set()

    if with_tables:
        for el in root.iter():
            if local(el.tag) != "tbl":
                continue
            for tb in el.iter():
                if local(tb.tag) == "txBody":
                    table_bodies.add(id(tb))
            rows = table_rows(el)
            if rows:
                lines.append("TABLE:")
                lines.extend(rows)

    for tb in root.iter():
        if local(tb.tag) != "txBody":
            continue
        if id(tb) in table_bodies:
            continue
        paras = [para_text(p) for p in tb.findall(A + "p")]
        paras = [x for x in paras if x]
        if paras:
            lines.append(" || ".join(paras))
    return lines


def parse_pages(spec, total):
    if not spec:
        return list(range(1, total + 1))
    wanted = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            wanted.extend(range(int(lo), int(hi) + 1))
        else:
            wanted.append(int(chunk))
    return [n for n in wanted if 1 <= n <= total]


def main():
    ap = argparse.ArgumentParser(description="Dump per-slide text from a .pptx (UTF-8).")
    ap.add_argument("pptx")
    ap.add_argument("--pages", help='e.g. "1,3,5-7" (1-based, display order)')
    ap.add_argument("--out", help="write UTF-8 text to this file instead of stdout")
    ap.add_argument("--no-tables", action="store_true", help="skip table bodies")
    args = ap.parse_args()

    with zipfile.ZipFile(args.pptx) as zf:
        parts = slide_parts_in_order(zf)
        total = len(parts)
        pages = parse_pages(args.pages, total)
        out = []
        for n in pages:
            root = ET.fromstring(zf.read(parts[n - 1]))
            lines = extract_slide(root, with_tables=not args.no_tables)
            out.append("===== PAGE %d =====" % n)
            out.extend(lines)
        out.append("===== %d slides total, %d dumped =====" % (total, len(pages)))

    text = "\n".join(out)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("wrote %d slides (%d chars) -> %s" % (len(pages), len(text), args.out))
    else:
        print(text)


if __name__ == "__main__":
    main()
