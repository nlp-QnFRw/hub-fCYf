"""发现本地技能，并生成提供给模型的技能调用工具。"""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

SKILL_TOOL_NAME = "skill"
SKILL_ROOT = Path(__file__).resolve().parent
SKILL_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
FRONT_MATTER = re.compile(r"^---[ \t]*\n(.*?)^---[ \t]*(?:\n|$)", re.MULTILINE | re.DOTALL)


@dataclass(frozen=True)
class Skill:
    description: str
    instructions: str


def discover_skills(root: Path = SKILL_ROOT) -> dict[str, Skill]:
    root = root.resolve()
    skills = {}
    for path in sorted(root.glob("*/SKILL.md")):
        name = path.parent.name
        if not SKILL_NAME.fullmatch(name):
            continue
        try:
            if path.resolve(strict=True) != path or not path.is_file():
                continue
            content = path.read_text(encoding="utf-8-sig")
            header = FRONT_MATTER.match(content)
            if not header:
                continue
            metadata = yaml.safe_load(header[1])
        except (OSError, RuntimeError, UnicodeError, yaml.YAMLError):
            continue
        if not isinstance(metadata, dict) or metadata.get("name") != name:
            continue
        description = metadata.get("description")
        instructions = content[header.end():].strip()
        if isinstance(description, str) and description.strip() and instructions:
            skills[name] = Skill(description.strip(), instructions)
    return skills


def skill_tool(skills: dict[str, Skill]) -> dict:
    catalog = "\n".join(f"- {name}: {skill.description}" for name, skill in skills.items())
    return {
        "type": "function",
        "function": {
            "name": SKILL_TOOL_NAME,
            "description": f"加载匹配用户问题的本地技能说明。可用技能：\n{catalog}",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string", "enum": list(skills)}},
                "required": ["name"],
                "additionalProperties": False,
            },
        },
    }
