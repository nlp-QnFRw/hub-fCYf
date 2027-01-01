"""技能渐进式披露的 token 账本（与 week10 同一 Qwen3 tokenizer 口径）。

回答三个问题：
1. 每轮固定开销里，system / 工具 schema / 技能索引各占多少？
2. 命中 daily_news 时只多付 SKILL.md 正文；references/scripts 不主动进窗口，省了多少？
3. 「全量常驻」与「索引常驻 + 正文按需」每轮差多少 token？

用法：
    python -X utf8 scripts/measure_tokens.py
    python -X utf8 scripts/measure_tokens.py --tokenizer <path/to/tokenizer.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from harness.skill_tools import LoadSkillTool, ReadSkillFileTool, RunSkillScriptTool  # noqa: E402
from harness.skills import SkillRegistry  # noqa: E402
from harness.tool import ToolRegistry  # noqa: E402
from harness.web_search import DeepSeekSearchProvider, WebSearchTool  # noqa: E402


DEFAULT_TOKENIZER = (
    ROOT.parents[2]
    / "artifacts"
    / "范智铭"
    / "week10"
    / "models"
    / "qwen3-embedding-0.6b"
    / "tokenizer.json"
)


class Counter:
    """用 tokenizers 直接读 tokenizer.json；与 week10 的 Qwen3 tokenizer 同源。"""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._tokenizer = None
        if path is not None and path.is_file():
            try:
                from tokenizers import Tokenizer

                self._tokenizer = Tokenizer.from_file(str(path))
            except Exception as exc:  # pragma: no cover - 环境缺库时退回字符数
                print(f"[warn] 加载 tokenizer 失败，改报字符数：{exc}", file=sys.stderr)

    @property
    def exact(self) -> bool:
        return self._tokenizer is not None

    def count(self, text: str) -> int | None:
        if self._tokenizer is None:
            return None
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


def build_tool_schemas(registry_obj: SkillRegistry) -> str:
    """与 runtime.build_components 同一组工具、同一顺序（仅用于量 schema 大小）。"""
    registry = ToolRegistry()
    registry.register(WebSearchTool(DeepSeekSearchProvider("measure-only", config.DEEPSEEK_BASE_URL)))
    registry.register(LoadSkillTool(registry_obj))
    registry.register(ReadSkillFileTool(registry_obj))
    registry.register(RunSkillScriptTool(registry_obj))
    return json.dumps(registry.get_schemas(), ensure_ascii=False, separators=(",", ":"))


def measure(tokenizer: Path | None) -> dict:
    counter = Counter(tokenizer)
    registry = SkillRegistry(config.SKILLS_DIR)
    skills = registry.list_skills()
    index = registry.index_block()
    system_prompt = config.SYSTEM_PROMPT.replace("{today}", "2026-12-24（星期四）")
    schemas = build_tool_schemas(registry)

    rows: list[dict] = []

    def add(group: str, label: str, text: str, when: str) -> dict:
        row = {
            "group": group,
            "label": label,
            "chars": len(text),
            "tokens": counter.count(text),
            "when": when,
        }
        rows.append(row)
        return row

    add("fixed", "system prompt（含今天日期）", system_prompt, "每轮常驻")
    add("fixed", "工具 schema（4 个）", schemas, "每轮随请求发送")
    add("fixed", "技能索引 index_block", index or "（无技能）", "每轮常驻（仅 name/description/when_to_use）")

    skills_detail: list[dict] = []
    for skill in skills:
        body_tokens = counter.count(skill.body)
        refs = [f for f in registry.list_files(skill.name) if f.startswith("references/")]
        scripts = [
            f
            for f in registry.list_files(skill.name)
            if f.startswith("scripts/") and not f.endswith((".pyc", ".pyo"))
        ]
        ref_texts = {f: registry.read_file(skill.name, f) for f in refs}
        for f in refs:
            add(f"skill:{skill.name}", f"参考 {f}", ref_texts[f], "第三层：正文提到才 read_skill_file")
        for f in scripts:
            add(f"skill:{skill.name}", f"脚本 {f}（源码）", registry.read_file(skill.name, f), "第三层：只运行不读入上下文（仅计大小）")
        add(f"skill:{skill.name}", "SKILL.md 正文", skill.body, "第二层：规则命中或 load_skill 才进入")
        skills_detail.append(
            {
                "name": skill.name,
                "description": skill.description,
                "when_to_use": skill.when_to_use,
                "triggers": list(skill.triggers),
                "body_chars": len(skill.body),
                "body_tokens": body_tokens,
                "reference_files": [{"path": f, "chars": len(ref_texts[f]), "tokens": counter.count(ref_texts[f])} for f in refs],
                "script_files": [{"path": f, "chars": len(registry.read_file(skill.name, f))} for f in scripts],
            }
        )

    def total(group: str | None = None, labels: set[str] | None = None) -> int | None:
        if not counter.exact:
            return None
        return sum(
            (row["tokens"] or 0)
            for row in rows
            if (group is None or row["group"] == group) and (labels is None or row["label"] in labels)
        )

    fixed_tokens = total("fixed")
    fixed_chars = sum(r["chars"] for r in rows if r["group"] == "fixed")
    body_rows = [r for r in rows if r["label"] == "SKILL.md 正文"]
    body_tokens_all = sum(r["tokens"] or 0 for r in body_rows)
    body_chars_all = sum(r["chars"] for r in body_rows)
    ref_rows = [r for r in rows if r["label"].startswith("参考 ")]
    ref_tokens_all = sum(r["tokens"] or 0 for r in ref_rows)
    ref_chars_all = sum(r["chars"] for r in ref_rows)

    scenarios = [
        {
            "name": "索引常驻，未命中（只带索引，不调 load_skill）",
            "formula": "固定开销",
            "chars": fixed_chars,
            "tokens": fixed_tokens,
        },
        {
            "name": "规则命中 daily_news（索引 + 正文）",
            "formula": "固定开销 + SKILL.md 正文",
            "chars": fixed_chars + body_chars_all,
            "tokens": (fixed_tokens + body_tokens_all) if fixed_tokens is not None else None,
        },
        {
            "name": "若把正文与 references 全部常驻（反事实）",
            "formula": "固定开销 + 全部正文 + 全部 references",
            "chars": fixed_chars + body_chars_all + ref_chars_all,
            "tokens": (fixed_tokens + body_tokens_all + ref_tokens_all) if fixed_tokens is not None else None,
        },
    ]

    return {
        "tokenizer": str(tokenizer) if tokenizer else None,
        "exact": counter.exact,
        "date": "2026-12-24",
        "rows": rows,
        "skills": skills_detail,
        "scenarios": scenarios,
    }


def render_markdown(data: dict) -> str:
    exact = data["exact"]
    unit = "tokens" if exact else "字符（tokenizer 不可用）"

    def fmt(row: dict) -> str:
        value = row["tokens"] if exact else row["chars"]
        return f"{value:,}"

    lines = [
        "# 技能渐进式披露：token 账本",
        "",
        f"- 口径：{'Qwen3 tokenizer 精确计数' if exact else '仅字符数（tokenizer 不可用）'}；"
        f"tokenizer：`{data['tokenizer']}`（不参与运行，只用于测量）",
        "- 固定开销 = system prompt + 4 个工具 schema + 技能索引；工具 schema 按 API 实际发送的 JSON 计。",
        "- 脚本源码只运行、不读入模型上下文；这里单独列出大小，不计入“常驻反事实”。",
        "",
        "## 逐项账本",
        "",
        f"| 分组 | 项目 | 字符数 | {unit} | 何时进窗口 |",
        "|---|---|---:|---:|---|",
    ]
    for row in data["rows"]:
        lines.append(
            f"| {row['group']} | {row['label']} | {row['chars']:,} | {fmt(row)} | {row['when']} |"
        )
    lines += [
        "",
        "## 场景对比",
        "",
        f"| 场景 | 组成 | 字符数 | {unit} |",
        "|---|---|---:|---:|",
    ]
    for s in data["scenarios"]:
        value = s["tokens"] if exact else s["chars"]
        lines.append(f"| {s['name']} | {s['formula']} | {s['chars']:,} | {value if value is None else format(value, ',')} |")
    if exact and len(data["scenarios"]) >= 3:
        a = data["scenarios"][0]["tokens"]
        b = data["scenarios"][1]["tokens"]
        c = data["scenarios"][2]["tokens"]
        if c:
            lines += [
                "",
                f"- 只带索引比“正文+references 全常驻”每轮少 **{c - a:,} tokens**（−{(c - a) / c * 100:.1f}%）。",
                f"- 命中 daily_news 时（索引+正文）比“全常驻”每轮少 **{c - b:,} tokens**（−{(c - b) / c * 100:.1f}%）。",
                f"- 代价：命中时多一次自动注入（无工具往返），未命中且模型调 load_skill 时多一次工具往返 + 正文 tokens。",
            ]
    lines += ["", "## 技能明细", ""]
    for s in data["skills"]:
        lines.append(f"### {s['name']}")
        lines.append("")
        lines.append(f"- description：{s['description']}")
        lines.append(f"- when_to_use：{s['when_to_use']}")
        lines.append(f"- triggers：{', '.join(s['triggers'])}")
        lines.append(f"- 正文：{s['body_chars']:,} 字符 / {s['body_tokens'] if s['body_tokens'] is not None else '—'} tokens")
        for ref in s["reference_files"]:
            lines.append(f"- 参考 `{ref['path']}`：{ref['chars']:,} 字符 / {ref['tokens'] if ref['tokens'] is not None else '—'} tokens")
        for script in s["script_files"]:
            lines.append(f"- 脚本 `{script['path']}`：{script['chars']:,} 字符（不读入上下文）")
        lines.append("")
    lines.append("复现：`python -X utf8 scripts/measure_tokens.py`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="统计技能渐进式披露的 token 开销")
    parser.add_argument("--tokenizer", default=None, help="tokenizer.json 路径（默认用 artifacts 下 week10 的 Qwen3）")
    parser.add_argument("--out", default=str(config.LOGS_DIR / "token-budget.md"))
    parser.add_argument("--json-out", default=str(config.LOGS_DIR / "token-budget.json"))
    args = parser.parse_args()

    tokenizer = Path(args.tokenizer) if args.tokenizer else DEFAULT_TOKENIZER
    data = measure(tokenizer if tokenizer.is_file() else None)
    markdown = render_markdown(data)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown + "\n", encoding="utf-8")
    json_out = Path(args.json_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[token 账本] 精确计数: {data['exact']}；已写 {out} 与 {json_out}")
    for s in data["scenarios"]:
        print(f"  - {s['name']}: {s['chars']:,} 字符 / {s['tokens'] if s['tokens'] is not None else '—'} tokens")


if __name__ == "__main__":
    main()
