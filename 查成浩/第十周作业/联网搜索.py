import json
from openai import OpenAI  # 或任何支持 tool calling 的客户端

client = OpenAI(api_key="...", base_url="...")  # 可指向任意兼容端点

def search_web(query: str) -> str:
    # 这里替换成上面的 DuckDuckGo / Tavily / SerpApi 实现
    ...

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_web",
        "description": "搜索互联网获取最新信息",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    }
}]

def run_agent(user_message: str):
    messages = [{"role": "user", "content": user_message}]
    while True:
        resp = client.chat.completions.create(
            model="your-model",
            messages=messages,
            tools=TOOLS,
        )
        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            return msg.content

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = search_web(args["query"])
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })
