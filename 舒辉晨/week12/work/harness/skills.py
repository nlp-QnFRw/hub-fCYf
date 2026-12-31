"""技能注册表：扫描 skills/*/SKILL.md，解析 frontmatter，提供索引与正文。

三层渐进式披露：
  第一层 索引（index_block）—— 常驻 system，只有 name / 一句话 / 何时用
  第二层 正文（Skill.body）—— 模型调 read_skill(name) 时才进窗口
  第三层 references/*.md —— 正文里给路径，需要时用 read_file 读
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .config import SKILLS_DIR, est_tokens

REQUIRED_FIELDS = ("name", "description", "when_to_use")
_FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)


@dataclass
class Skill:
    name: str
    description: str
    when_to_use: str
    triggers: list[str] = field(default_factory=list)
    version: str = "1"
    body: str = ""
    path: Path | None = None

    @property
    def body_tokens(self) -> int:
        return est_tokens(self.body)


def parse_skill_file(path: Path) -> tuple[dict, str]:
    """拆出 frontmatter（yaml）与正文。缺 frontmatter 或字段不全直接报错。"""
    text = path.read_text(encoding="utf-8")
    m = _FRONTMATTER.match(text)
    if not m:
        raise ValueError(f"{path}: 缺少 frontmatter（文件必须以 --- ... --- 开头）")
    meta = yaml.safe_load(m.group(1)) or {}
    if not isinstance(meta, dict):
        raise ValueError(f"{path}: frontmatter 必须是键值对")
    missing = [k for k in REQUIRED_FIELDS if not str(meta.get(k) or "").strip()]
    if missing:
        raise ValueError(f"{path}: frontmatter 缺少字段 {missing}")
    triggers = meta.get("triggers") or []
    if isinstance(triggers, str):
        triggers = [t.strip() for t in re.split(r"[,，]", triggers) if t.strip()]
    meta["triggers"] = [str(t).strip() for t in triggers if str(t).strip()]
    return meta, m.group(2).strip()


class SkillRegistry:
    def __init__(self, skills_dir: Path | None = None):
        self.skills_dir = Path(skills_dir or SKILLS_DIR)
        self.skills: dict[str, Skill] = {}
        self.load()

    def load(self) -> None:
        self.skills = {}
        if not self.skills_dir.is_dir():
            return
        for path in sorted(self.skills_dir.glob("*/SKILL.md")):
            meta, body = parse_skill_file(path)
            name = str(meta["name"]).strip()
            if name != path.parent.name:
                raise ValueError(f"{path}: name={name!r} 与目录名 {path.parent.name!r} 不一致")
            if name in self.skills:
                raise ValueError(f"{path}: 技能重名 {name!r}")
            self.skills[name] = Skill(
                name=name,
                description=str(meta["description"]).strip(),
                when_to_use=str(meta["when_to_use"]).strip(),
                triggers=meta["triggers"],
                version=str(meta.get("version", "1")),
                body=body,
                path=path,
            )

    def names(self) -> list[str]:
        return list(self.skills)

    def get(self, name: str) -> Skill | None:
        return self.skills.get(name)

    def body(self, name: str) -> str:
        sk = self.skills.get(name)
        return sk.body if sk else ""

    def index_block(self) -> str:
        """常驻索引：每个技能一行，只写「是什么 + 何时用」。"""
        if not self.skills:
            return ""
        lines = ["## 技能索引（常驻；正文按需读取）"]
        for sk in self.skills.values():
            desc = sk.description.rstrip("。")
            when = sk.when_to_use.rstrip("。")
            lines.append(f"- `{sk.name}` — {desc}。何时用：{when}")
        lines.append(
            "技能名不是工具名：命中某个技能时调用 read_skill(name=\"技能名\") 读取正文，"
            "再按正文的步骤与红线执行。"
        )
        return "\n".join(lines)

    def match(self, query: str) -> list[Skill]:
        """规则命中：query 里出现任一 trigger 即算命中（给「规则注入」那条路用）。"""
        q = query.lower()
        return [sk for sk in self.skills.values() if any(t.lower() in q for t in sk.triggers)]
