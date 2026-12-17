"""
工具注册表：一处定义 schema，循环、CLI、Web 都从这里取工具。

和上一讲一样：`TOOL_IMPLS` 管「怎么执行」，`TOOL_SPECS` 管「模型看到什么」。
工具描述是写给模型看的路由信息，所以要写清三件事：
什么时候用、什么时候**别**用（点名另一个工具）、返回什么形状。
"""

from __future__ import annotations

from . import calculator as _calculator
from . import local_kb as _local_kb
from . import web_fetch as _web_fetch
from . import web_search as _web_search
from .result import fail

TOOL_IMPLS = {
    "web_search": _web_search.web_search,
    "web_fetch": _web_fetch.web_fetch,
    "local_kb_search": _local_kb.local_kb_search,
    "calculator": _calculator.calculator,
}

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索，返回若干条「标题 + 链接 + 摘要」。用于查询最新消息、新闻、人物/公司近况、"
                "政策文件、事实核查等本地知识库覆盖不到的问题。"
                "\n摘要只够判断相关性，不能当作原文引用；需要核实细节时，用 web_fetch 打开链接读正文。"
                "\n不要用于：年报里的财务数字（用 local_kb_search）、纯算术（用 calculator）。"
                "\n查不到时如实说查不到，不要凭记忆编造。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词或问句。建议简短、包含核心实体（如「DeepSeek V4 发布」），不要写整段话。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 5，范围 1~10。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": (
                "打开一个网页链接并读取正文（已去掉脚本、导航、样式，默认最多 6000 字）。"
                "用于核对搜索结果里的原文、数字、日期、原话。"
                "\n只支持 http/https 网页，不支持 PDF、图片；需要登录或靠 JavaScript 渲染的页面会读不到正文。"
                "\n不要用它打开内网/本机地址（会被拒绝）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "完整链接，通常来自 web_search 的结果。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "最多返回多少字，默认 6000，范围 500~20000。长文可调大，但会占用上下文。",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "local_kb_search",
            "description": (
                "在本地年报知识库里检索原文片段（BM25），返回段落并带「公司 + 年份 + 页码」。"
                f"当前语料：{_local_kb.corpus_summary()}。"
                "\n用于回答年报里才有的事实：营收/利润等财务数字、业务描述、股权结构、客户与供应商等。"
                "\n不要用于：最新新闻、行情、政策（这些用 web_search）。"
                "\n引用时写清「公司 年份 第 N 页」；检索不到就如实说，不要用记忆补一个数字。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "检索问句，只写「问什么」（如「营业收入」「前五名客户」），公司名与年份单独传。",
                    },
                    "company": {
                        "type": "string",
                        "description": "限定公司简称，如 萤石网络 / 海康威视。可省略。",
                    },
                    "year": {
                        "type": "string",
                        "description": "限定年份，如 2023 / 2024。可省略。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 5，范围 1~10。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": (
                "计算算术表达式，支持 + - * / // ( ) 与 sqrt/abs/round/min/max/pow；"
                "百分号会被当作除以 100（12.5% → 0.125）。"
                "\n凡是需要计算的数字（增速、占比、单位换算、加减乘除）都调用它，不要自己心算；"
                "表达式用阿拉伯数字，不要带单位或中文。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "算术表达式，如 (53.2-47.5)/47.5*100。",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]


def openai_tools() -> list[dict]:
    return list(TOOL_SPECS)


def _allowed_args(name: str) -> set[str]:
    for spec in TOOL_SPECS:
        fn = spec["function"]
        if fn["name"] == name:
            return set((fn.get("parameters") or {}).get("properties") or {})
    return set()


def dispatch(name: str, args: dict | None) -> dict:
    """执行一次工具调用。任何异常都转成失败结果回给模型，不让进程崩掉。"""
    fn = TOOL_IMPLS.get(name)
    if fn is None:
        return fail(
            "args_error",
            f"未知工具：{name}。可用工具：{'、'.join(TOOL_IMPLS)}。请从这些工具里选一个重新调用。",
        )
    if not isinstance(args, dict):
        args = {}
    allowed = _allowed_args(name)
    kwargs = {k: v for k, v in args.items() if k in allowed}  # 忽略模型多给的参数
    try:
        return fn(**kwargs)
    except Exception as e:  # 工具实现内部 bug 也不能让循环崩，回给模型一个失败信息
        import traceback
        traceback.print_exc()
        return fail("exec_error", f"工具 {name} 执行异常：{type(e).__name__}: {e}。请换一个工具或参数重试。")


class FunctionCallProvider:
    """进程内函数调用接入方：给循环提供工具 schema 并执行调用。"""

    name = "function_call"

    def __init__(self, enabled: list[str] | None = None):
        enabled = enabled or list(TOOL_IMPLS)
        self.enabled = [n for n in enabled if n in TOOL_IMPLS]

    def openai_tools(self) -> list[dict]:
        return [t for t in TOOL_SPECS if t["function"]["name"] in self.enabled]

    def call(self, tool_name: str, args: dict) -> dict:
        if tool_name not in TOOL_IMPLS:
            return dispatch(tool_name, args)  # 未知工具走统一报错，告诉模型可用清单
        if tool_name not in self.enabled:
            return fail("args_error", f"工具 {tool_name} 当前不可用。可用工具：{'、'.join(self.enabled)}")
        return dispatch(tool_name, args)
