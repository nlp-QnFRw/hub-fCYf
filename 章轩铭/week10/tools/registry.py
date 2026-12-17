"""只向大模型暴露一个联网搜索工具。"""

from .search import search_web

TOOL_IMPLS = {"search_web": search_web}
TOOL_SPECS = [{
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "联网搜索网页，返回标题、链接和摘要。用于搜索外部事实、最新消息、"
                       "官方资料以及核实不确定信息。只返回搜索摘要，不读取网页全文；"
                       "失败时不要编造结果。可根据首次结果调整关键词再次搜索。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "具体的搜索关键词，1–500 字符；可加日期或官网域名"},
                "max_results": {"type": "integer", "minimum": 1, "maximum": 10,
                                "description": "最多返回几条结果，默认 5", "default": 5},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}]
TOOL_NAMES = [spec["function"]["name"] for spec in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict]:
    return TOOL_SPECS if names is None else [s for s in TOOL_SPECS if s["function"]["name"] in names]


def dispatch(name: str, args: dict) -> dict:
    try:
        if name not in TOOL_IMPLS:
            raise ValueError(f"不存在的工具：{name}；请使用 search_web")
        if not isinstance(args, dict):
            raise ValueError("工具参数必须是 JSON 对象，例如 {\"query\": \"Python 官方教程\"}")
        return TOOL_IMPLS[name](**args)
    except Exception as exc:
        return {"ok": False, "content": f"工具调用失败：{exc}；请检查工具名及参数后再试，不要编造结果。",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
