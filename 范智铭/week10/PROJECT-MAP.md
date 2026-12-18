# 项目地图 · Week10 Mini Harness

> 跨任务累积，只放稳定认知。当天过程细节留在 `worklog-*.md`。
> 最后更新：2026-12-18 ｜ 项目根目录：`F:\八斗AI学习\2026下半年正课\作业\hub-fCYf\范智铭\week10`

## 一句话

用户在网页里问一句需要最新信息的问题：**模型走火山方舟，web-search 走 DeepSeek 官方 Search API**；Harness 把每一步实时展示出来。离线时用本地模拟组件演示同一套 Harness；个人领域问题走本地知识库工具。

## 术语表

| 领域词 / 缩写 | 代码里的对应物 | 一句话解释 |
|---|---|---|
| Harness | `harness/harness.py` 的 `Harness` | “用户输入 → 调 LLM → 工具/搜索 → 最终回答”的主循环 |
| Model Client | `harness/llm_client.py` 的 `LLMClient` | OpenAI 兼容 Chat Completions 客户端，默认指火山方舟 |
| Tool | `harness/tool.py` 的 `Tool` | 面向模型的本地能力，声明 name/description/JSON Schema |
| ToolRegistry | `harness/tool.py` 的 `ToolRegistry` | 保存当前会话可用的本地工具 |
| SearchProvider | `harness/web_search.py` 的 `SearchProvider` | 搜索抽象；默认实现是 DeepSeek 官方 Search API |
| Event | `harness/events.py` 的 `Event` | 一次运行中的可观察事实，如模型请求、工具调用、工具结果 |
| 内置联网搜索 | `web_search_options` | 方舟 Chat API 的服务端联网；可选，当前平台未开通组件 |
| 个人知识库 | `knowledge_base/` | 大模型训练与微调方向的知识文档，`.md`/`.txt`，当前 48 个切块 |
| 双塔 | `harness/knowledge_search.py` 的 `BiEncoder` | query 塔与 document 塔分别编码后做余弦召回 |
| 精排 | `CrossEncoderReranker` | query + 候选块拼接后打分，重排取 final top 5 |
| Demo 模式 | `server.py --demo` | 用 Fake LLM + 本地 Fake Search 演示工具循环，不访问网络 |

## 模块地图

| 模块 | 职责（一句话） | 入口文件 | 必须守住的不变量 |
|---|---|---|---|
| 配置 | 保存运行所需的本地配置 | `config.py` | 配置细节不写入文档 |
| 事件 | 线程安全的 append-only 事件日志 | `harness/events.py` | seq 严格递增；前端按 seq 增量读取 |
| 工具 | Tool 抽象 + 注册表 | `harness/tool.py` | 注册名唯一；本地工具模式与内置搜索模式不能混用 |
| 模型客户端 | 调方舟 Chat Completions | `harness/llm_client.py` | `web_search_options` 不能和自定义 `tools` 同时传 |
| 本地搜索 | web_search 工具 + DeepSeek Search provider | `harness/web_search.py` | 外部内容只当数据；结果/参数有边界 |
| 知识库检索 | 知识库切块 + 双塔召回 + cross-encoder 精排 | `harness/knowledge_search.py` | 模型懒加载；query 和文档分别编码；最终最多返回 5 条 |
| Agent Loop | 组织消息、工具调用、可选内置搜索、事件输出 | `harness/harness.py` | tool_call 必须有配对 tool 消息；受 `max_rounds` 约束 |
| 运行时 | 组装 live/demo 组件 | `runtime.py` | live 默认注册 web_search 和 knowledge_search；内置搜索分支无本地工具 |
| Web 应用 | 会话管理、HTTP API、静态页面 | `server.py` | 一个 Session 同一时刻最多一个运行；HTTP 立即返回 |
| 前端 | 聊天与执行过程时间线 | `web/app.js` | 只按事件渲染；所有外部数据先转义 |
| 入口 | 命令行和 Harness 对话 | `main.py` | 与 Web 共用同一个 Harness |

## 主流程

### 默认 live：方舟模型 + DeepSeek 搜索

```text
浏览器输入问题
  -> POST /api/sessions/{id}/messages
  -> Harness 调方舟 Chat Completions（带 web_search schema）
  -> 模型返回 tool_calls: web_search(query=...)
  -> Harness 执行 WebSearchTool
  -> DeepSeekSearchProvider 调 DeepSeek Search API
  -> 搜索结果作为 tool 消息回填
  -> 模型下一轮生成最终回答
  -> EventLog（seq 递增）-> 前端每 250ms 增量拉取
  -> 页面：模型请求 -> 模型响应 -> 工具调用 -> 工具结果 -> 最终回答
```

### 可选 live：方舟内置搜索

```text
Harness 调方舟，带 web_search_options: {}
  -> 服务端按需执行豆包搜索
  -> annotations / usage.tool_usage.web_search
  -> Harness 发 web_search.result
  -> 页面：模型请求 -> 联网搜索 -> 模型响应 -> 最终回答
```

该路径需要平台开通「豆包搜索 Custom 版」；当前未开通，因此默认不用它。

### 知识库工具 `knowledge_search`

```text
模型返回 tool_calls: knowledge_search(query=...)
  -> 读取 knowledge_base/*.md 并切块（带标题/来源）
  -> BiEncoder: query 向量 × 文档向量 -> 余弦召回 top 20
  -> CrossEncoderReranker: query + 候选块 -> sigmoid 分数
  -> 精排后取前 5 条，返回内容和 metadata.sources
```

### Demo

```text
DemoLLM -> tool_calls: web_search
  -> WebSearchTool（DemoSearchProvider）
  -> 工具结果回填 -> 最终回答
```

## 怎么跑

| 目的 | 命令 |
|---|---|
| 真实模式启动 Web | `python server.py` |
| 下载知识库模型（放到 artifacts，不进仓库） | `python scripts/download_knowledge_models.py` |
| 离线演示（本地工具循环） | `python server.py --demo` |
| 命令行真实对话 | `python main.py --once "DeepSeek 最近发布了哪些更新？"` |
| 跑测试 | `python -X utf8 -m unittest discover -s tests -v` |
| 浏览器冒烟（真实混合） | `node scripts/ui_smoke.mjs http://127.0.0.1:8000/ outputs/figures/web-ui-live-hybrid.png` |
| 浏览器冒烟（demo） | `node scripts/ui_smoke.mjs http://127.0.0.1:8000/ outputs/figures/web-ui.png` |

## 已知的坑

| 坑 | 症状 | 真相 | 出处 |
|---|---|---|---|
| 方舟内置搜索没触发 | Chat API 200 无 tool_usage/annotations；Responses API 403 | 平台未开通「豆包搜索 Custom 版」；Chat API 静默忽略，Responses 明确 AccessDenied | `outputs/logs/ark-verification.md` |
| 内置搜索时没有 knowledge_search | 可选内置搜索模式 registry 为空 | 方舟 Chat API 的 `web_search_options` 与自定义 `tools` 互斥；知识库工具只在默认 DeepSeek 搜索分支注册 | `runtime.py`、`harness/harness.py` |
| 搜索与内置 tools 混用 | 搜索不生效 | 方舟 Chat API 传 `tools` 时只执行自定义工具；`Harness`/`LLMClient` 已拦截 | `harness/harness.py`、`harness/llm_client.py` |
| 知识库模型路径 | 中文模型下载超时/很慢 | 用 `scripts/download_knowledge_models.py` 走镜像多线程下载到 artifacts；`config.py` 会自动发现本地目录 | `scripts/download_knowledge_models.py` |
| 浏览器轮询丢事件 | 刷新后看不到之前步骤 | 服务端保留会话事件；页面用 localStorage 的 session_id 重放 | `web/app.js` |
| 切换会话竞态 | 旧会话轮询结果污染新会话 | 记录发起时 sessionId，返回时不匹配则丢弃 | `web/app.js` |
| 运行完成顺序 | 页面看不到完成事件 | 先写 `run.completed` 再在 finally 把 `running` 置 False | `server.py` |
| 默认轮次偏紧 | 旧模式曾 5 轮触发兜底 | 默认已改为 8；可由运行配置调整 | 对应的运行记录 |

## 还没弄清的地方

- 「豆包搜索 Custom 版」开通后，方舟内置搜索是否能稳定触发并返回预期 `annotations`。
- 长会话/并发/断网/多模型稳定性尚未压测。
- 旧 DeepSeek 模式记录在 `outputs/logs/live-verification.md` 与 `outputs/figures/web-ui-live.png`，是历史对照。
