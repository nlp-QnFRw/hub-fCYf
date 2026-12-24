"""DeepSeek Search 客户端与 Function Calling 工具。"""

import json
import os
from typing import Any

import requests

SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
TOOL_NAME = "websearch"
DEFAULT_COUNT = 10
MAX_COUNT = 50
MAX_QUERY_LENGTH = 10_000
MAX_ORIGINAL_QUESTION_LENGTH = 128
REQUEST_TIMEOUT = 30

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": "使用 DeepSeek 搜索网页，返回标题、链接、摘要等信息。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，支持 DeepSeek 搜索语法。",
                        "minLength": 1,
                        "maxLength": MAX_QUERY_LENGTH,
                    },
                    "count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_COUNT,
                        "default": DEFAULT_COUNT,
                    },
                    "need_content": {
                        "type": "boolean",
                        "description": "是否同时返回网页正文。",
                        "default": False,
                    },
                    "ori_question": {
                        "type": ["string", "null"],
                        "description": "生成搜索词之前的用户原始问题。",
                        "minLength": 1,
                        "maxLength": MAX_ORIGINAL_QUESTION_LENGTH,
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }
]

_HTTP_ERROR_HINTS = {
    400: "请检查搜索参数",
    401: "请检查 DEEPSEEK_API_KEY 是否有效",
    402: "请检查 DeepSeek 账户余额",
    408: "搜索超时，请稍后重试",
    429: "请求频率超限，请稍后重试",
    504: "搜索超时，请稍后重试",
}


class SearchError(RuntimeError):
    """搜索配置、请求或响应错误。"""


def websearch(
    query: str,
    count: int = DEFAULT_COUNT,
    need_content: bool = False,
    *,
    ori_question: str | None = None,
) -> dict[str, Any]:
    """请求 DeepSeek Search 并返回包含 results 的 JSON 对象。"""
    if not isinstance(query, str) or not query.strip() or len(query) > MAX_QUERY_LENGTH:
        raise ValueError(f"query 必须是 1～{MAX_QUERY_LENGTH} 字符且包含非空白字符的文本")
    if type(count) is not int or not 1 <= count <= MAX_COUNT:
        raise ValueError(f"count 必须是 1～{MAX_COUNT} 之间的整数")
    if not isinstance(need_content, bool):
        raise ValueError("need_content 必须是布尔值")
    if ori_question is not None and (
        not isinstance(ori_question, str)
        or not ori_question.strip()
        or len(ori_question) > MAX_ORIGINAL_QUESTION_LENGTH
    ):
        raise ValueError(f"ori_question 必须是 1～{MAX_ORIGINAL_QUESTION_LENGTH} 字符的非空文本")

    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise SearchError("请先设置 DEEPSEEK_API_KEY 环境变量")

    request_body = {"query": query, "count": count, "need_content": need_content}
    if ori_question is not None:
        request_body["ori_question"] = ori_question

    try:
        response = requests.post(
            SEARCH_URL,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=request_body,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.exceptions.Timeout as exc:
        raise SearchError("DeepSeek Search 请求超时，请稍后重试") from exc
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code
        hint = _HTTP_ERROR_HINTS.get(status)
        message = f"DeepSeek Search 请求失败（HTTP {status}）"
        if hint:
            message += f"，{hint}"
        raise SearchError(message) from exc
    except requests.exceptions.RequestException as exc:
        raise SearchError("无法连接 DeepSeek Search，请检查网络连接") from exc

    try:
        payload = response.json()
    except ValueError as exc:
        raise SearchError("DeepSeek Search 返回了无效的 JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise SearchError("DeepSeek Search 响应缺少有效的 results 数组")
    return payload


def dispatch_tool_calls(tool_calls: object) -> list[dict[str, str]]:
    """执行 websearch 工具调用并按顺序生成对应的 tool 消息。"""
    if not isinstance(tool_calls, list) or not tool_calls:
        raise ValueError("tool_calls 必须是非空列表")

    messages = []
    for index, call in enumerate(tool_calls, start=1):
        if not isinstance(call, dict) or call.get("type") != "function":
            raise ValueError(f"第 {index} 条工具调用的类型必须为 function")
        call_id = call.get("id")
        if not isinstance(call_id, str) or not call_id.strip():
            raise ValueError(f"第 {index} 条工具调用缺少有效的 id")
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") != TOOL_NAME:
            raise ValueError(f"第 {index} 条工具调用的名称必须为 {TOOL_NAME}")

        raw_arguments = function.get("arguments")
        if not isinstance(raw_arguments, str):
            raise ValueError(f"第 {index} 条工具调用的 arguments 必须是 JSON 字符串")
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {index} 条工具调用的 arguments 不是有效 JSON") from exc
        if (
            not isinstance(arguments, dict)
            or "query" not in arguments
            or arguments.keys() - {"query", "count", "need_content", "ori_question"}
        ):
            raise ValueError(
                f"第 {index} 条工具调用必须提供 query，可选参数为 count、need_content 和 ori_question"
            )

        result = websearch(**arguments)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(result, ensure_ascii=False),
            }
        )
    return messages
