"""
MockLLM：没有 API Key 时用来演示「工具链路」的脚本化替身。

它不调用任何大模型，只按固定顺序发出工具调用：
    web_search → web_fetch（搜索结果的第一个链接）→ local_kb_search → 收尾
工具本身仍然真实联网/真实检索，所以 `python main.py "..." --mock` 能看到
一条完整的轨迹；只是最终那段文字是模板，不是模型写的。

这个文件的存在也是为了测试：循环、工具、注册表接错了，--mock 第一个暴露。
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace


def _tool_call(call_id: str, name: str, args: dict) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


def _msg(content: str = "", tool_calls: list | None = None) -> SimpleNamespace:
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


class ScriptedLLM:
    """按「已拿到的工具观察数」决定下一步，不读模型、不联网、无随机。"""

    def __init__(self, question: str):
        self.question = question
        self.calls = 0

    def __call__(self, messages: list[dict], tools: list[dict] | None = None):
        self.calls += 1
        usage = {"prompt": 0, "completion": 0}
        observations = [m.get("content", "") for m in messages if m.get("role") == "tool"]
        n = len(observations)

        if n == 0:
            # 第一步：联网搜索
            return _msg(
                "（mock）先联网搜索一下。",
                [_tool_call(f"mock-{self.calls}-1", "web_search",
                            {"query": self.question[:60], "top_k": 3})],
            ), usage

        if n == 1:
            # 第二步：打开第一条结果的链接
            m = re.search(r"https?://[^\s，。)）]+", observations[0])
            if m:
                return _msg(
                    "（mock）打开第一条结果核对原文。",
                    [_tool_call(f"mock-{self.calls}-1", "web_fetch",
                                {"url": m.group(0).rstrip(".,;"), "max_chars": 3000})],
                ), usage
            # 搜索没给出链接（失败/空）就转而查本地年报
            return _msg(
                "（mock）没有拿到链接，改查本地年报。",
                [_tool_call(f"mock-{self.calls}-1", "local_kb_search",
                            {"query": self.question[:40], "top_k": 2})],
            ), usage

        if n == 2:
            # 第三步：本地年报检索
            return _msg(
                "（mock）再查一下本地年报语料。",
                [_tool_call(f"mock-{self.calls}-1", "local_kb_search",
                            {"query": self.question[:40], "top_k": 2})],
            ), usage

        # 收尾：脚本总结
        lines = [
            "（演示模式：本回答由脚本生成，未调用大模型；工具返回的真实结果见上方轨迹。）",
            "",
            f"已完成 {n} 步工具调用，链路：web_search → web_fetch → local_kb_search",
        ]
        for idx, obs in enumerate(observations[:3], 1):
            first = (obs.splitlines() or [""])
            head = next((ln.strip() for ln in first if ln.strip()), "")
            lines.append(f"{idx}. {head[:120]}")
        lines += [
            "",
            "配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）后去掉 --mock，"
            "模型会自己决定调用哪些工具并生成带引用的回答。",
        ]
        return _msg("\n".join(lines)), usage
