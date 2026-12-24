"""技能注册表：索引常驻、正文按需加载（三层渐进式披露的第一、二层）。

目录约定：skills/<name>/SKILL.md
frontmatter 逐行 `key: value` 单行格式（不是完整 YAML 解析器），字段：
  name         技能名（snake_case）
  description  一句话说明（常驻索引）
  when_to_use  给模型看的触发条件（用户会怎么问）
  triggers     给规则匹配的关键词，逗号分隔（机器看的词和模型看的句分开写）
  version      版本号

正文是命中后才进窗口的操作手册：步骤 / 红线 / 输出格式 / 自检 / 常见坑。
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "skills"
_FRONT = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)


def _parse(text: str) -> tuple[dict, str]:
    match = _FRONT.match(text)
    if not match:
        return {}, text
    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, match.group(2)


def list_skills() -> list[dict]:
    """扫描 skills/ 下每个子目录的 SKILL.md；缺少文件的目录跳过。"""
    items: list[dict] = []
    if not SKILLS_DIR.exists():
        return items
    for folder in sorted(SKILLS_DIR.iterdir()):
        file = folder / "SKILL.md"
        if not folder.is_dir() or not file.exists():
            continue
        meta, body = _parse(file.read_text("utf-8"))
        items.append({
            "name": meta.get("name") or folder.name,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "triggers": meta.get("triggers", ""),
            "version": meta.get("version", "1"),
            "body": body.strip(),
            "path": file,
        })
    return items


def index_block() -> str:
    """常驻索引：一行一个技能，尽量短。"""
    items = list_skills()
    if not items:
        return ""
    lines = ["【可用技能】（命中后会展开完整流程，按流程执行并勾选自检）"]
    for item in items:
        lines.append(f"- {item['name']}：{item['description']}｜何时用：{item['when_to_use']}")
    return "\n".join(lines)


def triggers_of(skill: dict) -> list[str]:
    raw = (skill.get("triggers") or "").strip()
    if raw:
        return [term for term in re.split(r"[,，、\s]+", raw) if term]
    return [term for term in re.split(r"[，。、；：（）()/|｜\s]+", skill.get("when_to_use", "")) if len(term) >= 2]


def match(question: str, threshold: int = 1) -> list[str]:
    """规则匹配：问题命中的触发词数量排序，返回技能名列表。"""
    hits: list[tuple[str, int]] = []
    text = question or ""
    for skill in list_skills():
        score = sum(1 for term in triggers_of(skill) if term in text)
        if score >= threshold:
            hits.append((skill["name"], score))
    hits.sort(key=lambda pair: pair[1], reverse=True)
    return [name for name, _ in hits]


def load(name: str) -> str:
    for skill in list_skills():
        if skill["name"] == name:
            return skill["body"]
    return ""


def char_count(text: str) -> int:
    return len(text or "")
