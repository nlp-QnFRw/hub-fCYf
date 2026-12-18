"""
纯手写 ReAct Agent Loop（零 Agent SDK，仅使用标准库 + requests）。

核心功能：
1. 优先调用 search_rag 工具查询本地财报 RAG 知识库。
2. 如果本地知识库找不到、信息不足或年份/主体不匹配，自动调用 web_search 联网搜索。
3. API 和联网搜索接口已预留标准 HTTP 接入位，填上 URL/Key 即可直接切换真实运行；
   未填 Key 时可用 mock 模式完整验证 ReAct 循环逻辑。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Callable

import requests
from dotenv import load_dotenv

from rag_store import LocalRAGStore

# 自动加载 .env（优先 test10/.env，其次项目根目录 .env）
_CUR_DIR = Path(__file__).resolve().parent
load_dotenv(_CUR_DIR / ".env")
load_dotenv(_CUR_DIR.parent / ".env")


# ================= 1. 模型与联网接口配置（从 .env 读取） =================
LLM_API_URL = os.getenv("LLM_API_URL", "https://api.deepseek.com/chat/completions").strip()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat").strip()

WEB_SEARCH_PROVIDER = os.getenv("WEB_SEARCH_PROVIDER", "tavily").strip().lower()
_DEFAULT_SEARCH_URLS = {
    "tavily": "https://api.tavily.com/search",
    "bocha": "https://api.bocha.cn/v1/web-search",
}
WEB_SEARCH_API_URL = (
    os.getenv("WEB_SEARCH_API_URL", "").strip()
    or _DEFAULT_SEARCH_URLS.get(WEB_SEARCH_PROVIDER, _DEFAULT_SEARCH_URLS["tavily"])
)
WEB_SEARCH_API_KEY = os.getenv("WEB_SEARCH_API_KEY", "").strip()


# ================= 2. 零 SDK 的 LLM HTTP 调用 =================
def call_llm_http(messages: list[dict[str, str]], stop: list[str] | None = None) -> str:
    """直接用 requests 调用任意兼容 OpenAI Chat Completions 格式的接口。"""
    if not LLM_API_KEY:
        raise RuntimeError("尚未配置 LLM_API_KEY。请先设置环境变量或在 react_agent.py 中填入 API Key。")

    payload: dict = {
        "model": LLM_MODEL,
        "messages": messages,
        "temperature": 0,
    }
    if stop:
        payload["stop"] = stop

    resp = requests.post(
        LLM_API_URL,
        headers={
            "Authorization": f"Bearer {LLM_API_KEY}",
            "Content-Type": "application/json",
        },
        json=payload,
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ================= 3. Mock LLM（仅用于在未填 API Key 时测试 ReAct Loop） =================
def call_llm_mock(messages: list[dict[str, str]], stop: list[str] | None = None) -> str:
    """
    模拟大模型按 ReAct 协议输出 Thought / Action / Final Answer，
    用来在没有 API Key 时端到端验证：
      - 路径1：先查 search_rag -> 命中 -> 直接生成 Final Answer
      - 路径2：先查 search_rag -> 未命中 -> 自动改调 web_search -> 生成 Final Answer
    """
    question = messages[1]["content"].replace("问题：", "").strip()
    obs_messages = [m["content"] for m in messages[2:] if m["role"] == "user" and m["content"].startswith("Observation:")]

    # 第 1 步：永远先查本地 RAG
    if len(obs_messages) == 0:
        return (
            f"Thought: 我需要先查询本地 RAG 知识库，确认里面是否有关于“{question}”的财报资料。\n"
            f"Action: search_rag\n"
            f"Action Input: {question}"
        )

    # 第 2 步：检查 RAG 返回的 Observation
    first_obs = obs_messages[0]
    if len(obs_messages) == 1:
        if "未在本地知识库中找到" in first_obs:
            return (
                "Thought: 本地知识库中没有找到匹配的数据，根据策略我需要调用联网搜索工具获取信息。\n"
                "Action: web_search\n"
                f"Action Input: {question}"
            )
        # 本地 RAG 命中，直接基于检索结果作答
        preview = first_obs.replace("Observation:", "").strip()[:400]
        return (
            "Thought: 我已经从本地财报知识库中检索到了相关记录，可以整理回答用户。\n"
            f"Final Answer: [来源：本地 RAG 财报库]\n检索到的关键内容如下：\n{preview}"
        )

    # 第 3 步：拿到联网搜索结果后作答
    web_obs = obs_messages[-1].replace("Observation:", "").strip()
    return (
        "Thought: 我已经通过联网搜索获取了补充信息，现在可以给出最终回答。\n"
        f"Final Answer: [来源：联网搜索]\n{web_obs}"
    )


# ================= 4. 定义工具函数 =================
class ToolBox:
    def __init__(self, rag_store: LocalRAGStore):
        self.rag_store = rag_store

    def search_rag(self, query: str) -> str:
        """工具1：查询本地 RAG 知识库。"""
        hits = self.rag_store.search(query, top_k=4)
        if not hits:
            return "未在本地知识库中找到与该问题匹配的内容（可能是本地库未收录该年份或主题）。"

        parts = []
        for i, h in enumerate(hits, 1):
            parts.append(f"--- 本地片段 {i} (相关度={h['score']}) ---\n{h['content']}")
        return "\n\n".join(parts)

    def web_search(self, query: str) -> str:
        """
        工具2：联网搜索（从 .env 读取 WEB_SEARCH_PROVIDER 与 WEB_SEARCH_API_KEY）。
        已内置适配 tavily 与 bocha（博查）两种常见接口。
        """
        if not WEB_SEARCH_API_KEY:
            return (
                f"[联网搜索接口暂未配置] 已触发联网兜底查询：'{query}'。\n"
                "请在根目录 .env 文件中填入 WEB_SEARCH_API_KEY（支持 tavily / bocha）以获取真实实时结果。"
            )

        if WEB_SEARCH_PROVIDER == "bocha":
            resp = requests.post(
                WEB_SEARCH_API_URL,
                headers={
                    "Authorization": f"Bearer {WEB_SEARCH_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "query": query,
                    "count": 5,
                    "freshness": "noLimit",
                    "summary": True,
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            pages = data.get("data", {}).get("webPages", {}).get("value", [])
            if not pages:
                return "联网搜索未返回相关结果。"
            lines = []
            for i, item in enumerate(pages, 1):
                title = item.get("name", "")
                url = item.get("url", "")
                snippet = (item.get("summary") or item.get("snippet") or "")[:300]
                lines.append(f"{i}. {title}\n   链接: {url}\n   摘要: {snippet}")
            return "\n".join(lines)

        # 默认：Tavily Search API
        resp = requests.post(
            WEB_SEARCH_API_URL,
            json={
                "api_key": WEB_SEARCH_API_KEY,
                "query": query,
                "max_results": 3,
                "include_answer": True,
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        results = data.get("results", [])
        if not results:
            return "联网搜索未返回相关结果。"

        lines = []
        for i, item in enumerate(results, 1):
            title = item.get("title", "")
            url = item.get("url", "")
            snippet = item.get("content", "")[:300]
            lines.append(f"{i}. {title}\n   链接: {url}\n   摘要: {snippet}")
        return "\n".join(lines)


# ================= 5. ReAct System Prompt =================
SYSTEM_PROMPT = """你是一个严谨的金融与通用问答助手，可以调用以下两个工具来回答用户问题：

可用工具：
1. search_rag: 查询本地存储的 RAG 文档库（目前包含浦发银行 2000 年、2002 年财报等资料）。输入为检索关键词。
2. web_search: 联网搜索最新或本地文档库中没有的公开信息。输入为搜索关键词。

行为规则：
- 回答任何事实类问题时，必须优先调用 search_rag 查询本地知识库。
- 仔细核对 search_rag 返回的年份、公司主体、会计口径（境内法定/境外国际准则）和货币单位（元/千元/百万元）。
- 如果本地知识库未找到、年份不匹配或信息不足以回答，再调用 web_search 联网搜索。
- 最终回答必须标明信息来源（本地文档库 或 联网搜索）。

你必须严格遵守以下 ReAct 输出格式（每轮只能输出一个 Action）：

Thought: 思考当前已知信息与下一步计划
Action: 工具名称（必须是 search_rag 或 web_search）
Action Input: 传给该工具的查询参数
Observation: 工具返回的结果（由系统自动填入，你绝对不要自己生成 Observation）
...（可循环多轮）
Thought: 我已经掌握足够的信息，可以回答用户问题
Final Answer: 最终回答内容
"""


# ================= 6. 纯手写 ReAct Agent Loop =================
class ReActAgent:
    def __init__(
        self,
        tools: dict[str, Callable[[str], str]],
        llm_fn: Callable[[list[dict[str, str]], list[str] | None], str],
        max_steps: int = 6,
        verbose: bool = True,
    ):
        self.tools = tools
        self.llm_fn = llm_fn
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self, question: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"问题：{question}"},
        ]

        for step in range(1, self.max_steps + 1):
            # 关键：stop=["Observation:"] 防止模型自己脑补工具返回
            output = self.llm_fn(messages, ["Observation:"])

            if self.verbose:
                print(f"\n========== Step {step} ==========")
                print(output)

            # 1. 检查是否到达终点
            if "Final Answer:" in output:
                return output.split("Final Answer:", 1)[1].strip()

            # 2. 解析 Action 和 Action Input
            action_match = re.search(r"Action:\s*([a-zA-Z0-9_]+)", output)
            input_match = re.search(r"Action Input:\s*(.+)", output)

            if not action_match or not input_match:
                messages.append({"role": "assistant", "content": output})
                messages.append({
                    "role": "user",
                    "content": "Observation: 输出格式不符合要求，请严格包含 'Action:' 与 'Action Input:'，或直接给出 'Final Answer:'。",
                })
                continue

            tool_name = action_match.group(1).strip()
            tool_input = input_match.group(1).strip().strip('"').strip("'")

            # 3. 执行工具
            if tool_name not in self.tools:
                observation = f"错误：不存在工具 '{tool_name}'，可用工具为 {list(self.tools.keys())}"
            else:
                try:
                    observation = self.tools[tool_name](tool_input)
                except Exception as e:
                    observation = f"工具 '{tool_name}' 执行异常: {e}"

            if self.verbose:
                preview = observation if len(observation) <= 500 else observation[:500] + "\n...(略)"
                print(f"Observation:\n{preview}")

            # 4. 将本轮思考与观察结果写入消息历史，进入下一轮循环
            messages.append({"role": "assistant", "content": output})
            messages.append({"role": "user", "content": f"Observation: {observation}"})

        return "已达到最大推理步数（max_steps），未能得出最终答案。"


def build_agent(use_mock: bool | None = None) -> ReActAgent:
    """初始化本地 ChromaDB RAG（若尚未建库则自动建库）并返回 ReActAgent 实例。"""
    base_dir = Path(__file__).resolve().parent
    chroma_dir = base_dir / "chroma_db"

    store = LocalRAGStore(chroma_dir=chroma_dir)
    if store.count() == 0:
        store.build_from_dir(base_dir, reuse_json_if_exists=True)

    toolbox = ToolBox(store)
    tools = {
        "search_rag": toolbox.search_rag,
        "web_search": toolbox.web_search,
    }

    if use_mock is None:
        use_mock = not bool(LLM_API_KEY)
    llm_fn = call_llm_mock if use_mock else call_llm_http
    mode_name = "MOCK 演练模式（未配置 LLM_API_KEY）" if use_mock else f"真实 LLM 模式（{LLM_MODEL}）"
    print(f"[Agent] 启动成功 | 当前模式: {mode_name}")

    return ReActAgent(tools=tools, llm_fn=llm_fn, max_steps=6, verbose=True)


if __name__ == "__main__":
    agent = build_agent()

    # print("\n" + "#" * 60)
    # print("测试 1：本地 RAG 存在的历史财报问题（预期：命中 search_rag 后直接回答）")
    # print("#" * 60)
    # ans1 = agent.run("浦发银行 2002年 净利润 境内审计数是多少？")
    # print("\n【最终回答 1】\n", ans1)

    print("测试 2：本地 RAG 不存在的年份问题（预期：先查 search_rag 未命中 -> 自动触发 web_search）")
    ans2 = agent.run("浦发银行 2025年 最新财报净利润是多少？")
    print("\n【最终回答 2】\n", ans2)
