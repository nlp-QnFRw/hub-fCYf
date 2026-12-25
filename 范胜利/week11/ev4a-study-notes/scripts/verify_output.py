#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check that discovered groups have readable PDF/DOCX notes in the right folder."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

try:
    from discover_courses import discover
except Exception:
    discover = None


def page_count(pdf: Path) -> str:
    if not pdf.exists():
        return "missing"
    proc = subprocess.run(
        ["mdls", "-name", "kMDItemNumberOfPages", str(pdf)],
        capture_output=True, text=True,
    )
    m = re.search(r"=\s*(\d+)", proc.stdout or "")
    return m.group(1) if m else "unknown"


def check_group(group: dict) -> dict:
    pdf = Path(group["output_pdf"])
    docx = Path(group["output_docx"])
    out = {
        "parent": group["parent"],
        "topic": group["topic"],
        "pdf": str(pdf),
        "pdf_exists": pdf.exists(),
        "pdf_bytes": pdf.stat().st_size if pdf.exists() else 0,
        "pdf_pages": page_count(pdf),
        "docx_exists": docx.exists(),
        "docx_bytes": docx.stat().st_size if docx.exists() else 0,
        "in_parent": pdf.parent.resolve() == Path(group["parent"]).resolve(),
        "ok": False,
    }
    out["ok"] = (
        out["pdf_exists"] and out["pdf_bytes"] > 100_000 and out["in_parent"]
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="校验课程笔记输出")
    parser.add_argument("--root", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--only", default=None)
    parser.add_argument("--json", action="store_true")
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

    rows = [check_group(g) for g in data.get("groups", [])]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for r in rows:
            tag = "OK" if r["ok"] else "FAIL"
            print(f"[{tag}] {Path(r['parent']).name} / {r['topic']}")
            print(f"       PDF: {r['pdf']} ({r['pdf_bytes']} bytes, pages={r['pdf_pages']})")
            print(f"       DOCX: {r['docx_exists']} ({r['docx_bytes']} bytes)")
            if not r["in_parent"]:
                print("       错误: PDF 不在课程文件夹")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
