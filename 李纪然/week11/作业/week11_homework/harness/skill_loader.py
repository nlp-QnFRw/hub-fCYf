"""技能加载器（离线版）：索引常驻、正文按需、规则命中。

对照第 11 讲的三层结构：
  第一层 索引  name + description + whenToUse  —— 每次请求都在
  第二层 正文  SKILL.md 的正文                  —— 命中后才加载
  第三层 引用  references/、scripts/            —— 正文里点到才去读/跑

它不依赖模型，所以用来复现「加载」这一步的 token 账本：
什么时候付钱、付了多少，一眼能看见。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

try:  # PyYAML 有就用，没有就退化成逐行解析（只支持一层 key: value）
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

FRONT = re.compile(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", re.S)
CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


@dataclass
class Skill:
    name: str
    description: str
    when_to_use: str
    triggers: list[str]
    body: str
    path: Path
    source_dir: Path


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """解析 SKILL.md 的 YAML frontmatter；格式不对就返回 ({}, 原文)，不抛异常。"""
    m = FRONT.match(text)
    if not m:
        return {}, text
    raw, body = m.group(1), m.group(2)
    if yaml is not None:
        meta = yaml.safe_load(raw) or {}
        if not isinstance(meta, dict):
            meta = {}
    else:  # 极简兜底：只解析顶层 key: value
        meta = {}
        for line in raw.splitlines():
            if ":" in line and not line.startswith(" "):
                k, v = line.split(":", 1)
                meta[k.strip()] = v.strip()
    return meta, body


def parse_triggers(meta: dict) -> list[str]:
    """触发词：顶层 triggers，或 metadata.triggers。

    分开写的原因（课件 P17 的坑）：whenToUse 是给模型看的一句话，
    拿整句去做子串匹配永远不命中；机器匹配要用短的词。
    """
    raw = meta.get("triggers")
    if not raw:
        md = meta.get("metadata") or {}
        raw = md.get("triggers") if isinstance(md, dict) else None
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    if not raw:
        return []
    return [t.strip() for t in re.split(r"[,，、\s]+", str(raw)) if t.strip()]


def discover(skills_dir: str | Path) -> list[Skill]:
    """只扫描直属子目录的 SKILL.md（和 DSH 一样：发现深度一层）。"""
    root = Path(skills_dir)
    if not root.exists():
        return []
    out: list[Skill] = []
    for d in sorted(root.iterdir()):
        f = d / "SKILL.md"
        if not d.is_dir() or not f.exists():
            continue
        meta, body = parse_frontmatter(f.read_text(encoding="utf-8"))
        out.append(Skill(
            name=str(meta.get("name") or d.name),
            description=str(meta.get("description", "")),
            when_to_use=str(meta.get("whenToUse") or meta.get("when_to_use") or ""),
            triggers=parse_triggers(meta),
            body=body.strip(),
            path=f,
            source_dir=d,
        ))
    return out


def index_block(skills: list[Skill]) -> str:
    """常驻索引：一行一个技能。每轮都要付，所以只写「有这个技能、何时用」。"""
    if not skills:
        return ""
    lines = ["【可用技能】（索引常驻；需要时再加载正文）"]
    for s in skills:
        when = f"｜何时用：{s.when_to_use}" if s.when_to_use else ""
        lines.append(f"- {s.name}：{s.description}{when}")
    return "\n".join(lines)


def match(question: str, skills: list[Skill]) -> list[tuple[Skill, list[str]]]:
    """规则匹配：问题里命中了几个触发词，倒序返回（命中多的排前面）。"""
    q = (question or "").lower()
    hits: list[tuple[Skill, list[str]]] = []
    for s in skills:
        words = [t for t in s.triggers if t and t.lower() in q]
        if words:
            hits.append((s, words))
    hits.sort(key=lambda x: len(x[1]), reverse=True)
    return hits


def load(name: str, skills: list[Skill]) -> str:
    """按名字取正文；不存在返回空串，不抛异常把流程带崩。"""
    for s in skills:
        if s.name == name:
            return s.body
    return ""


def estimate_tokens(text: str) -> int:
    """粗估 token：CJK/全角字符 1 字符≈1 token，其余 4 字符≈1 token。

    只用来比较量级（索引 vs 正文 vs 全量），不是精确计数；
    要精确数字请换对应模型的 tokenizer，别拿这个数去和实测对比。
    """
    if not text:
        return 0
    cjk = len(CJK.findall(text))
    other = len(text) - cjk
    return cjk + (other + 3) // 4
