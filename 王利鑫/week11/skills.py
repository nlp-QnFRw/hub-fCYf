"""
渐进式 Skill 扫描与索引模块。

启动时仅扫描 skill 目录下的 */SKILL.md，解析 YAML frontmatter 中的 name 与 description，
生成精简的 Skill 清单注入 System Prompt；
当任务命中某个 Skill 时，由 Agent 主动调用 read 工具读取对应的完整 SKILL.md。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class SkillMeta:
    name: str
    description: str
    path: Path


def _parse_frontmatter(md_text: str) -> dict:
    """解析 Markdown 文件头部的 YAML frontmatter（--- ... ---）。"""
    text = md_text.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}
    lines = text.splitlines()
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}
    raw_yaml = "\n".join(lines[1:end_idx])
    try:
        data = yaml.safe_load(raw_yaml)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_skill_metas(skill_dir: str | Path) -> list[SkillMeta]:
    """扫描 skill_dir 下所有子目录的 SKILL.md，仅提取元数据（渐进式加载）。"""
    skill_dir = Path(skill_dir)
    if not skill_dir.exists():
        return []

    metas: list[SkillMeta] = []
    for skill_file in sorted(skill_dir.glob("*/SKILL.md")):
        content = skill_file.read_text(encoding="utf-8")
        fm = _parse_frontmatter(content)
        name = str(fm.get("name") or skill_file.parent.name).strip()
        desc = str(fm.get("description") or "无描述").strip()
        metas.append(SkillMeta(name=name, description=desc, path=skill_file.resolve()))
    return metas


def format_skills_for_prompt(metas: list[SkillMeta]) -> str:
    """将 Skill 元数据格式化为注入 System Prompt 的精简清单。"""
    if not metas:
        return "（当前未发现可用 Skill）"
    lines = []
    for m in metas:
        # 使用正斜杠路径，便于模型在 JSON 中直接传给 read 工具（避免 Windows 反斜杠转义坑）
        posix_path = m.path.as_posix()
        lines.append(f"- **{m.name}** (`{posix_path}`): {m.description}")
    return "\n".join(lines)
