#!/usr/bin/env python3
"""把本作业的技能装进 DSH 的项目级技能根：<项目根>/.dsh/skills/<name>。

DSH 的 dsh-skill-filesystem 默认扫描（rank 100）：
    <projectRoot>/.dsh/skills/<name>/SKILL.md
项目根 = 最近的有 .git 的祖先目录，没有就是当前工作目录。

用法（在项目根执行）:
    python week11_homework/harness/install_to_dsh.py          # 建符号链接（默认）
    python week11_homework/harness/install_to_dsh.py --copy   # 复制一份
    python week11_homework/harness/install_to_dsh.py --print-only  # 只打印会做什么
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent          # .../week11-记忆与技能
SKILL_SRC = HERE.parent / "skill/lecture-notes"
DST_ROOT = PROJECT_ROOT / ".dsh/skills"
DST = DST_ROOT / "lecture-notes"


def main() -> int:
    ap = argparse.ArgumentParser(description="把技能装进 DSH 项目级技能根")
    ap.add_argument("--copy", action="store_true", help="复制而不是建符号链接")
    ap.add_argument("--print-only", action="store_true", help="只打印，不落盘")
    args = ap.parse_args()

    if not (SKILL_SRC / "SKILL.md").exists():
        print(f"[错误] 找不到技能源：{SKILL_SRC}")
        return 2

    print(f"技能源    ：{SKILL_SRC}")
    print(f"安装位置  ：{DST}（DSH 项目级技能根 {DST_ROOT}）")
    if DST.exists() or DST.is_symlink():
        print(f"[跳过] 已存在：{DST}")
        return 0
    if args.print_only:
        print(f"[print-only] 将 {'复制' if args.copy else '建符号链接'}到 {DST}")
        return 0

    DST_ROOT.mkdir(parents=True, exist_ok=True)
    if args.copy:
        shutil.copytree(SKILL_SRC, DST)
        print(f"[OK] 已复制到 {DST}")
    else:
        rel = Path("..") / ".." / SKILL_SRC.relative_to(PROJECT_ROOT)
        DST.symlink_to(rel, target_is_directory=True)
        print(f"[OK] 已建符号链接：{DST} -> {rel}")
    print("验证：dsh 会话的可用技能目录里应出现 lecture-notes，"
          "之后用 `skill lecture-notes`（或直接说「整理课件」）即可加载。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
