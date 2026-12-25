#!/usr/bin/env python3
"""离线 harness：按第 11 讲的三层机制加载并「使用」lecture-notes 技能。

运行:
    python harness/run_harness.py                 # 加载 + 执行技能脚本
    python harness/run_harness.py --no-apply      # 只看加载过程与 token 账
    python harness/run_harness.py --question "把课件整理成复习笔记"

它做的事:
  1) 发现技能目录，拼出常驻索引（每轮都带）
  2) 用规则（triggers）判断这次该加载哪个技能的正文
  3) 按需加载正文（命中才付）
  4) 照技能步骤执行它自己的脚本：extract_pptx.py → slides.md；check_coverage.py → 自检
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOME = HERE.parent
sys.path.insert(0, str(HERE))

from skill_loader import discover, estimate_tokens, index_block, load, match  # noqa: E402

DEFAULT_SKILLS = HOME / "skill"
# 优先用作业文件夹自带的课件副本；没有就回退到项目根的那份
_PPTX_COPY = HOME / "input/week11_记忆与技能.pptx"
DEFAULT_PPTX = _PPTX_COPY if _PPTX_COPY.exists() else HOME.parent / "week11_记忆与技能.pptx"
DEFAULT_SLIDES = HOME / "output/slides/week11_记忆与技能_slides.md"
DEFAULT_NOTES = HOME / "output/notes/week11_记忆与技能_notes.md"
DEFAULT_QUESTION = "帮我把 week11 的课件（pptx）整理成学习笔记，划一下重点"


def banner(title: str) -> None:
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def rel(p: str | Path) -> str:
    """日志里用相对当前目录的路径，换台机器也能照抄。"""
    return os.path.relpath(str(p), Path.cwd())


def run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    sys.stdout.flush()
    proc = subprocess.run(cmd)
    print(f"[exit={proc.returncode}]", flush=True)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="离线 harness：加载并使用技能")
    ap.add_argument("--skills-dir", default=str(DEFAULT_SKILLS))
    ap.add_argument("--question", default=DEFAULT_QUESTION)
    ap.add_argument("--pptx", default=str(DEFAULT_PPTX))
    ap.add_argument("--slides", default=str(DEFAULT_SLIDES))
    ap.add_argument("--notes", default=str(DEFAULT_NOTES))
    ap.add_argument("--no-apply", action="store_true", help="只演示加载，不执行技能脚本")
    args = ap.parse_args()

    banner("第 1 步 · 发现技能目录 + 常驻索引（每轮都付）")
    skills = discover(args.skills_dir)
    if not skills:
        print(f"[FAIL] 在 {args.skills_dir} 下没有找到任何 SKILL.md")
        return 1
    print(f"技能目录：{rel(args.skills_dir)}")
    print(f"发现 {len(skills)} 个技能：{', '.join(s.name for s in skills)}")
    idx = index_block(skills)
    idx_tok = estimate_tokens(idx)
    full_tok = idx_tok + sum(estimate_tokens(s.body) for s in skills)
    print("\n--- 拼进 system 的常驻索引 ---")
    print(idx)
    print("--- 索引结束 ---")
    print(f"\n索引粗估 {idx_tok} tokens / 每轮")
    print(f"若全量注入全部正文：{full_tok} tokens / 每轮；只带索引省 {full_tok - idx_tok} tokens / 每轮")

    banner("第 2 步 · 规则命中（triggers），决定加载谁")
    print(f"问题：{args.question}")
    hits = match(args.question, skills)
    if not hits:
        print("没有技能命中 → 本轮不加载任何正文，只付索引。")
        return 1
    for s, words in hits:
        print(f"  - {s.name} 命中触发词：{words}")
    skill, _ = hits[0]

    banner("第 3 步 · 按需加载正文（命中才付）")
    body = load(skill.name, skills)
    body_tok = estimate_tokens(body)
    print(f"加载 {skill.name}：正文粗估 {body_tok} tokens（只在命中这一轮付）")
    first_line = body.splitlines()[0] if body else ""
    print(f"正文第一行：{first_line}")
    print(f"\n账本：本轮 = 索引 {idx_tok} + 正文 {body_tok} = {idx_tok + body_tok} tokens（粗估）")
    print(f"     对比全量注入：{full_tok} tokens / 每轮")

    if args.no_apply:
        print("\n（--no-apply：到此为止，不执行技能脚本）")
        return 0

    banner("第 4 步 · 照技能步骤执行它自己的脚本（使用技能）")
    scripts = skill.source_dir / "scripts"
    extract = scripts / "extract_pptx.py"
    check = scripts / "check_coverage.py"
    rc = 0
    if extract.exists() and Path(args.pptx).exists():
        print("\n[技能步骤 1] 先抽文本，不靠记忆")
        rc |= run([sys.executable, rel(extract), rel(args.pptx), "--out", rel(args.slides)])
    else:
        print(f"[跳过] 找不到 {extract} 或 {args.pptx}")

    if check.exists() and Path(args.slides).exists() and Path(args.notes).exists():
        print("\n[技能步骤 5] 跑覆盖检查")
        rc |= run([sys.executable, rel(check), "--slides", rel(args.slides),
                   "--notes", rel(args.notes)])
    else:
        print(f"[跳过] 还没有 slides.md / notes.md：{rel(args.slides)} / {rel(args.notes)}")

    banner("完成")
    print(f"技能：{skill.name}")
    print(f"索引（每轮）：{idx_tok} tokens（粗估）")
    print(f"正文（命中这轮）：{body_tok} tokens（粗估）")
    print(f"脚本结果：{'全部通过' if rc == 0 else '有失败，见上'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
