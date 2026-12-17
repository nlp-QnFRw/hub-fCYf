"""工具层：联网搜索、网页抓取、本地年报检索、计算器。"""

from .registry import TOOL_IMPLS, TOOL_SPECS, FunctionCallProvider, dispatch, openai_tools  # noqa: F401
