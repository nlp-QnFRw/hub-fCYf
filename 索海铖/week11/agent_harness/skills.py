"""
技能注册表：从 .qoder/skills 目录扫描 SKILL.md，做渐进式披露。

三层（对齐 code/skills/registry.py，本 harness 用到前两层 + 脚本）：
  索引层  name + description + when_to_use —— 常驻 system prompt，一行一个技能
  正文层  SKILL.md 的完整正文             —— 命中后由 load_skill 工具按需加载
  脚本层  技能目录下的 scripts/            —— 正文提到时由工具调用或读取

目录解析顺序：
  1) 显式传入的 skills_dir；
  2) 环境变量 HARNESS_SKILLS_DIR；
  3) 工作区上一级的 .qoder/skills（official-lesson/.qoder/skills）。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_FRONT = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)


def default_skills_dir(workspace: Path) -> Path:
    env = os.getenv("HARNESS_SKILLS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return workspace.parent / ".qoder" / "skills"


def _parse(text: str) -> tuple[dict, str]:
    """解析 SKILL.md 的 frontmatter 与正文。格式不对就返回空 dict，不抛异常。"""
    m = _FRONT.match(text.replace("\r\n", "\n"))
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, m.group(2)


class SkillRegistry:
    """扫描目录，每个子目录一个技能；SKILL.md 缺失就跳过，不让一个坏目录拖垮整张表。"""

    def __init__(self, skills_dir: Path):
        self.dir = Path(skills_dir)

    def list_skills(self) -> list[dict]:
        out: list[dict] = []
        if not self.dir.exists():
            return out
        for p in sorted(self.dir.iterdir()):
            f = p / "SKILL.md"
            if not p.is_dir() or not f.exists():
                continue
            meta, body = _parse(f.read_text(encoding="utf-8"))
            out.append({
                "name": meta.get("name") or p.name,
                "description": meta.get("description", ""),
                "when_to_use": meta.get("when_to_use", ""),
                "body": body,
                "dir": p,
                "path": f,
            })
        return out

    def names(self) -> list[str]:
        return [s["name"] for s in self.list_skills()]

    def find(self, name: str) -> dict | None:
        for s in self.list_skills():
            if s["name"] == name:
                return s
        return None

    def index_block(self) -> str:
        """常驻索引：一行一个技能。每次请求都要付的钱，所以要短。"""
        items = self.list_skills()
        if not items:
            return ""
        lines = ["【可用技能】（索引只给摘要；命中后先调用 load_skill 读取完整流程再执行）"]
        for s in items:
            lines.append(f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}")
        return "\n".join(lines)

    def load(self, name: str) -> str:
        """加载正文。找不到返回空串，由调用方判断「技能不存在」，不抛异常。"""
        s = self.find(name)
        return s["body"].strip() if s else ""

    def script_path(self, skill_name: str, script_name: str) -> Path | None:
        s = self.find(skill_name)
        if not s:
            return None
        p = s["dir"] / "scripts" / script_name
        return p if p.exists() else None
