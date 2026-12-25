"""
Agent 基础文件工具模块：提供 read 与 write 两个工具。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class FileToolBox:
    def __init__(self, base_dir: str | Path):
        self.base_dir = Path(base_dir).resolve()

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(path_str.strip().strip('"').strip("'"))
        if p.is_absolute():
            return p.resolve()
        # 相对路径优先相对于 test11 目录解析
        return (self.base_dir / p).resolve()

    def read(self, raw_input: str) -> str:
        """
        工具 read：读取文件内容。
        支持输入：
          - JSON: {"path": "xxx.md"} 或 {"path": "xxx.md", "start_line": 1, "end_line": 200}
          - 纯路径字符串: "skill/dev-design-doc/SKILL.md"
        """
        params = _parse_tool_input(raw_input, default_key="path")
        path_str = str(params.get("path", "")).strip()
        if not path_str:
            return "错误：read 工具缺少 path 参数。"

        target = self._resolve_path(path_str)
        if not target.exists():
            return f"错误：文件不存在 -> {target.as_posix()}"
        if target.is_dir():
            items = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
            return f"提示：{target.as_posix()} 是目录，包含以下内容：\n" + "\n".join(items)

        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = target.read_text(encoding="gb18030", errors="replace")

        lines = text.splitlines()
        start_line = params.get("start_line")
        end_line = params.get("end_line")
        if start_line is not None or end_line is not None:
            s = max(1, int(start_line or 1))
            e = min(len(lines), int(end_line or len(lines)))
            selected = lines[s - 1 : e]
            return (
                f"文件：{target.as_posix()}（第 {s}-{e} 行，共 {len(lines)} 行）\n"
                + "\n".join(selected)
            )

        # 单次读取过大时做温和提示（避免单次塞爆上下文）
        max_chars = 30000
        if len(text) > max_chars:
            return (
                f"文件：{target.as_posix()}（共 {len(lines)} 行，内容过长已截断前 {max_chars} 字符，可传 start_line/end_line 分段读取）\n"
                + text[:max_chars]
            )
        return f"文件：{target.as_posix()}（共 {len(lines)} 行）\n{text}"

    def write(self, raw_input: str) -> str:
        """
        工具 write：编写/覆盖文件（自动创建父目录）。
        输入格式（JSON）：{"path": "output/design.md", "content": "...文件内容..."}
        """
        params = _parse_tool_input(raw_input)
        path_str = str(params.get("path", "")).strip()
        content = params.get("content")
        if not path_str:
            return "错误：write 工具缺少 path 参数。请使用 JSON 格式：{\"path\": \"...\", \"content\": \"...\"}"
        if content is None:
            return "错误：write 工具缺少 content 参数。请使用 JSON 格式：{\"path\": \"...\", \"content\": \"...\"}"

        target = self._resolve_path(path_str)
        target.parent.mkdir(parents=True, exist_ok=True)
        content_str = str(content)
        target.write_text(content_str, encoding="utf-8")
        return f"写入成功：{target.as_posix()}（共写入 {len(content_str)} 字符 / {len(content_str.splitlines())} 行）"


def _parse_tool_input(raw_input: str, default_key: str | None = None) -> dict[str, Any]:
    """
    健壮解析纯文本 ReAct 中的 Action Input：
    1. 去除可能包裹的 ```json ... ``` 代码块。
    2. 尝试标准 json.loads。
    3. 容错处理 Windows 路径未转义反斜杠等常见 LLM JSON 小瑕疵。
    4. 若指定了 default_key 且不是 JSON，则直接作为纯字符串参数返回。
    """
    s = raw_input.strip()
    # 去掉 markdown 代码围栏
    fence_match = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", s, re.S | re.I)
    if fence_match:
        s = fence_match.group(1).strip()

    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            # 常见容错：模型输出了未转义的 Windows 反斜杠路径或原始换行
            try:
                fixed = re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", s)
                obj = json.loads(fixed, strict=False)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass

    if default_key:
        return {default_key: s}
    return {}
