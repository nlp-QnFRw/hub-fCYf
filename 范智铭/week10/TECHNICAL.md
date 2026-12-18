# Mini Harness 技术文档

> 配套项目说明见 [README.md](README.md)。本文说明当前版本（火山方舟模型 + DeepSeek 官方 Search API + 个人知识库双塔/精排 + 可观察 Web）的架构、模块、事件协议、并发、安全、测试与扩展点。

---

## 1. 摘要

当前真实模式由三个部分组成：模型服务、搜索服务、个人知识库工具。

```text
浏览器问题
  -> ChatSession 后台线程跑 Harness
  -> Harness 调火山方舟 Chat Completions
       模型: deepseek-v4-1-flash-1214-261214
       工具: web_search / knowledge_search 的 JSON Schema
  -> 模型返回 tool_calls: web_search(...)
  -> Harness 执行 WebSearchTool
  -> DeepSeekSearchProvider 调 DeepSeek Search API
  -> 搜索结果格式化为 tool 消息回填
  -> 模型下一轮生成最终回答
  -> 每一步写 EventLog
  -> 前端按 after_seq 轮询渲染
```

默认 live 注册 `knowledge_search`：Qwen3-Embedding-0.6B 做双塔召回，mmarco cross-encoder 精排，取前 5 条作为 tool 消息回填；对应页面上的 `tool.call` / `tool.result`。

可选路径：启用方舟内置搜索后，改为方舟 Chat Completions 的 `web_search_options: {}`，由服务端执行豆包搜索并通过 `annotations`/`usage.tool_usage` 返回；此时不注册本地工具，页面只显示 `web_search.result` 步骤。

离线 `--demo` 仍是本地工具循环，用固定假数据，不访问网络。

当前实现状态：

- 方舟内置搜索组件未开通，默认使用 DeepSeek 官方 Search API。
- 个人知识库模型（Qwen3-Embedding-0.6B + mmarco reranker）已下载到 artifacts，真实检索通过。
- 知识库工具只注册在默认 live 分支；方舟内置搜索与本地 tools 互斥。

---

## 2. 设计目标与取舍

| 目标 | 做法 | 取舍 |
|---|---|---|
| 简易可读 | Python 标准库 + requests + 原生前端 | 不引入 LangChain / OpenAI SDK / React / Vite |
| 每一步可见 | 事件日志 + 前端增量渲染 | 每轮模型、每次本地工具、搜索结果都是事件 |
| 模型走方舟 | OpenAI 兼容 Chat Completions 客户端 | 只需模型客户端适配调用层 |
| 搜索走 DeepSeek | 独立 `SearchProvider` + 本地 `web_search` 工具 | 保留本地工具观测、复用 DeepSeek 搜索质量 |
| 可选方舟内置搜索 | `web_search_options` + annotations | 需要平台开通豆包搜索组件；当前未开通 |
| 个人知识库 | 独立 `knowledge_search` 工具：双塔召回 + cross-encoder 精排 | 模型权重约 1.66 GB，需本地加载；每次最多返回 5 条 |
| 离线验收 | Demo 组件 | 假数据，不代表真实搜索质量 |
| 贴近 DSH | 工具注册表、事件日志、搜索 provider seam | 不复制 Cordis/持久化/沙箱/多 Agent |

---

## 3. 参考 DSH 的映射

参考源码：`F:\ai\code\deepseek-harness`（只借鉴结构，不复制 TypeScript 代码）。

| DSH 概念 / 包 | 本项目对应物 | 借鉴点 |
|---|---|---|
| `packages/core/agent-loop` | `harness/harness.py` 的 `Harness` | 模型请求 → 工具执行 → 回填 → 继续；事件记录事实；轮次上限 |
| `packages/core/tools` | `harness/tool.py` 的 `Tool` / `ToolRegistry` | 模型工具契约；重复注册拒绝；工具失败转可读结果 |
| `packages/web/web` | `harness/web_search.py` 的 `SearchProvider` | 调用方依赖搜索抽象，不直接依赖厂商 HTTP |
| `packages/web/web-deepseek-api` | `DeepSeekSearchProvider` | Search API 请求/响应映射 |
| `packages/web/tool-web` | `WebSearchTool` | 本地 `web_search` 工具 schema、校验、格式化和不可信数据提示 |
| Session events | `harness/events.py` 的 `EventLog` | append-only 事件是 UI 事实来源 |
| Web client | `web/app.js` | 从事件重建页面，刷新可重放 |

---

## 4. 总体架构

```text
┌──────────────────────────────────────────────────────────────────────┐
│                         浏览器 (web/)                                │
│  每 250ms GET /api/sessions/{id}?after=seq                           │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTP JSON
┌───────────────────────────────▼──────────────────────────────────────┐
│                     server.py (ThreadingHTTPServer)                  │
│  SessionManager ── ChatSession                                       │
│                     ├── Harness（独立消息历史）                       │
│                     ├── EventLog（append-only）                      │
│                     └── 后台线程跑一次 run                            │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ Harness.run()
┌───────────────────────────────▼──────────────────────────────────────┐
│                         harness/harness.py                           │
│  live 默认：registry=[web_search, knowledge_search]                   │
│  live + 内置搜索：registry=[], enable_web_search=True                 │
└───────────────┬───────────────────────────────┬──────────────────────┘
                │                               │
┌───────────────▼──────────────┐   ┌────────────▼────────────────────┐
│ harness/llm_client.py        │   │ 默认 live：                      │
│ 方舟 Chat Completions        │   │ WebSearchTool /                  │
│ tools 或 web_search_options  │   │ KnowledgeSearchTool              │
└──────────────────────────────┘   └─────────────────────────────────┘
```

---

## 5. 模块与 API

### 5.1 `config.py`

运行时配置模块：保存模型、知识库路径和各类运行参数。本文档不展开具体配置项，只讨论代码如何使用这些值。

### 5.2 `harness/events.py`

`Event`：`seq`、`type`、`ts`（UTC ISO 毫秒）、`run_id`、`data`。

`EventLog`：

- `append()` 在锁内分配递增 seq；
- `after(after_seq)` 返回增量事件；
- `make_event_emitter(log, run_id)` 生成 `emit(event_type, data)`。

不变量：同日志 seq 严格递增；写入后不改；并发 append 不重号（4 线程 × 30 次测试）。

### 5.3 `harness/tool.py`

- `Tool`：`name`、`description`、`parameters`（JSON Schema）、`run(**kwargs)`；
- `ToolRegistry`：拒绝空/重复 name，`get_schemas()` 生成 function tools；
- `ToolContext`：`run_id`、`original_question`；
- `ToolResult`：`content` 给模型，`data` 给 UI；
- `Tool.execute(arguments, context)` 默认包装 `run`，子类可覆盖。

### 5.4 `harness/llm_client.py`

模型客户端封装 OpenAI 兼容 Chat Completions。

`chat(messages, tools=None, *, tool_choice=None, temperature=None, web_search=False)`：

- 调用方只关心消息、工具和是否启用内置搜索；
- `web_search=True` 时把 `web_search_options: {}` 放入请求；
- **`web_search=True` 且 tools 非空 → 直接抛 `LLMError`**；
- 网络异常、HTTP ≥400、非法 JSON、缺 `choices`/`message` → `LLMError`；
- 返回 `LLMResponse(message, finish_reason, usage, raw)`，message 保留 annotations。

### 5.5 `harness/web_search.py`

默认搜索路径：

- `SearchProvider.search(query, count, need_content, original_question) -> SearchResponse`；
- `DeepSeekSearchProvider`：
  - 调用 DeepSeek Search API；
  - 请求字段 `query`（1–128）、`count`（1–50）、`need_content`、`ori_question`；
  - 响应 `results[]` 校验并映射到 `SearchSource`；空结果合法；非法字段跳过；
  - HTTP/网络/格式错误 → `SearchError`。
- `WebSearchTool`：
  - schema：`query`、`count`、`need_content`；
  - 参数校验，结果格式化（外部不可信提示），输出上限 12000 字符；
  - `ToolResult(data={"query","count","sources":[...]})`；
- 单测覆盖请求/映射/错误/截断。

### 5.6 `harness/harness.py`

构造：

```python
Harness(llm, registry, *, system_prompt="", max_rounds=8,
        enable_web_search=False)
```

- `enable_web_search=True` 且 registry 非空 → `ValueError`（方舟 Chat API 不能混合）；
- 默认 live：registry 有 `web_search` 和 `knowledge_search`，`enable_web_search=False`；
- 启用方舟内置搜索：registry 空，`enable_web_search=True`；
- demo：registry 有 `web_search`（Demo provider），`enable_web_search=False`。

单轮流程：

```text
for round in 1..max_rounds:
    emit llm.request(round, message_count, tools, model, web_search)
    response = llm.chat(messages, tools=schemas, web_search=...)
    parse content / tool_calls / annotations / usage.tool_usage.web_search
    if enable_web_search:
        emit web_search.result(round, count, used, sources)
    emit llm.response(round, content, tool_calls, finish_reason, usage,
                     annotations, web_search_count)
    if no tool_calls:
        append assistant
        emit assistant.message
        return content
    append assistant(tool_calls)
    for each call:
        emit tool.call
        execute or catch error
        emit tool.result
        append tool message
```

不变量：

1. 每个 assistant tool_call 必须有同 id 的 tool 消息；
2. 工具异常/参数错误/未注册工具转成可读 tool 结果，不炸循环；
3. 达到 `max_rounds` 返回兜底文本，`assistant.message.stopped=true`；
4. 历史只保留 role/content/reasoning_content/tool_calls；
5. `_sources_from_annotations` 支持嵌套 `url_citation` 或扁平字段，按 URL 去重。

默认 live 的 registry 顺序是 `web_search`、`knowledge_search`。

### 5.7 `runtime.py`

`RuntimeSpec`：`llm`、`registry`、`mode`、`enable_web_search`、`system_prompt`。

`build_components(demo, model=None)`：

- **demo**：`DemoLLM` + `DemoSearchProvider` + `WebSearchTool`；`enable_web_search=False`。
- **live + 方舟内置搜索**：`LLMClient`；空 registry；`enable_web_search=True`；`ARK_SYSTEM_PROMPT`。
- **live 默认 DeepSeek**：`LLMClient`；`DeepSeekSearchProvider` + `WebSearchTool`，以及 `KnowledgeSearchTool`；`enable_web_search=False`；`SYSTEM_PROMPT`。
- 缺少运行所需服务配置时 `SystemExit` 并给设置提示。

### 5.8 `harness/demo.py`

- `DemoLLM`：首轮返回 `web_search` tool_call，收到 tool 结果后返回演示文本；
- `DemoSearchProvider`：固定来源，不访问网络；
- 与 live 共用本地工具路径。

### 5.9 `server.py`

- `ChatSession` 持有 `Harness`、`EventLog`、`_lock`；
- `start_message` 锁内检查 running，生成 run_id，后台线程，立即 202；
- 同一会话最多一个 run，不同会话可并行；
- `_run_in_background`：写 `user.message`/`run.started`，跑 Harness，最后写 `run.completed`/`run.error`；
- `run.completed` 在 `running=False` 之前写，避免前端漏最后事件；
- `/api/health` 返回 `mode/model/tools/web_search_enabled/ready`；
- session snapshot 也带 `web_search_enabled` 等运行字段；
- 静态文件 resolve 后校验 `is_relative_to(WEB_DIR)`；
- 错误码：400（空/坏 JSON/过大）、404（未知会话/接口）、409（同会话并发）、202（run 启动）、500（静态读取）。

### 5.10 `web/app.js`

状态包括：`sessionId`、`events`、`seq`、`running`、`activeRunId`、`lastError`、`health`、`mode`、`model`、`tools`、`webSearchEnabled`、`searchBackend`。

- 启动：health → localStorage session → after=0 重放 → 404 则新建；
- 发送：POST → 清空输入 → 250ms 轮询；
- 渲染：按 `run_id` 聚合；时间线支持 `llm.request`、`web_search.result`、`llm.response`、`tool.call`、`tool.result`；
- 最终回答：`assistant.message`；
- 运行完成：`run.completed`；
- 知识库来源卡片：`source.kind === "knowledge"` 时渲染为非跳转卡片，显示本地路径和双塔/精排分数；
- 切换会话时丢弃旧 sessionId 的在途轮询结果；
- 安全：escape + 有限 Markdown + http(s) URL 校验 + 代码块/链接占位保护；
- 为何轮询：单机 Demo 足够，刷新可重放；后续可换 SSE。

### 5.11 `harness/knowledge_search.py`

新增的个人知识库检索模块：

- `load_knowledge_chunks(root, max_chars=650)`：读取 `.md`/`.txt`，跳过 README；按 Markdown 标题分小节，过长的 section 再按段落/字符窗口切块；每块带 `chunk_id`、`title`、`heading`、`source`。
- `BiEncoder`（Qwen3-Embedding-0.6B）：`AutoTokenizer` + `AutoModel`，取最后一个非 padding token 的隐藏状态，L2 normalize；query 使用 `Instruct: ...\nQuery:...` 指令格式；query 塔和 document 塔分开编码。
- `CrossEncoderReranker`（mmarco miniLM）：`AutoModelForSequenceClassification`，把 `(query, 候选块)` 拼成一个输入，sigmoid 后排序。
- `KnowledgeIndex`：懒加载知识库并预编码所有块；召回 `retrieve_k=20` 个候选；精排后取 `top_k=5`；用 `RLock` 串行化模型调用。
- `KnowledgeSearchTool`：name=`knowledge_search`，参数只有 `query`；返回 Top 5 文本、双塔分数、精排分数和 `metadata.sources`（`kind=knowledge`、`path`、分数）。

模型权重不在仓库：`config.py` 优先读 `artifacts/<姓名>/<week>/models` 下的本地目录，目录不存在时回退到 HF 模型名；模型加载失败会在工具结果里给出可读错误，不会影响服务启动。

---

## 6. 事件协议

| 事件 | 产生方 | data 字段 | 说明 |
|---|---|---|---|
| `user.message` | ChatSession | `content` | 用户输入 |
| `run.started` | ChatSession | `message`, `model`, `mode`, `tools`, `web_search` | 运行开始 |
| `llm.request` | Harness | `round`, `message_count`, `tools`, `model`, `web_search` | 每轮调模型前 |
| `web_search.result` | Harness | `round`, `count`, `used`, `sources[]` | 启用方舟内置搜索时出现 |
| `llm.response` | Harness | `round`, `content`, `tool_calls[]`, `finish_reason`, `usage`, `annotations`, `web_search_count` | 模型响应 |
| `tool.call` | Harness | `round`, `id`, `name`, `arguments`, `parse_error` | 默认 live / demo |
| `tool.result` | Harness | `round`, `id`, `name`, `ok`, `content`, `metadata`, `error` | 默认 live / demo |
| `assistant.message` | Harness | `content`, `rounds`, `tool_calls`, 可能 `stopped` | 最终回答 |
| `run.completed` | ChatSession | `answer`, `elapsed_ms`, `rounds`, `tool_calls` | 正常结束 |
| `run.error` | ChatSession | `error`, `elapsed_ms` | 未捕获异常 |

默认 live 的典型顺序：

```text
user.message
run.started
llm.request
llm.response(tool_calls)
tool.call
tool.result
llm.request
llm.response(final)
assistant.message
run.completed
```

`web_search.result.sources[]`：`{title,url,snippet,summary,site_name,date}`。

`tool.call` 的 `name` 可以是 `web_search` 或 `knowledge_search`。`knowledge_search` 的 `tool.result.metadata.sources[]` 使用：

```json
{
  "kind": "knowledge",
  "rank": 1,
  "title": "LoRA 与参数高效微调 / QLoRA",
  "path": "03-LoRA与参数高效微调.md",
  "meta": "双塔 0.815 · 精排 0.998"
}
```

---

## 7. DeepSeek Search API 接入（默认）

### 7.1 请求字段

```json
{
  "query": "DeepSeek 最近发布了哪些更新？",
  "count": 5,
  "need_content": false,
  "ori_question": "DeepSeek 最近发布了哪些更新？"
}
```

### 7.2 响应映射

- 顶层必须是对象且 `results` 为数组；
- 每条至少需要非空 `url`；
- `title` 缺失回退 URL；`snippet`/`summary` 缺失为空；
- `date`/`site_name` 非空字符串；`authority` 非 bool 整数；`rerank_score` 数字；
- `content` 截断到 `SEARCH_CONTENT_CHARS`；
- 所有来源映射为 `SearchSource`，tools 结果 metadata 给 UI。

### 7.3 计费/限速

以官方文档 <https://api-docs.deepseek.com/zh-cn/guides/search/> 为准：

- Search API 按成功请求计费（当前文档 5 元/1000 次成功请求）；
- 无结果/失败不收费；
- 账号级 QPS 当前 100；
- 模型 token 费用另计。

---

## 8. 火山方舟模型接入

### 8.1 Chat Completions

真实默认模式调用方舟 Chat Completions，请求中包含模型、messages、temperature 和 tools；模型返回 `tool_calls` 时由 Harness 执行本地 `web_search` / `knowledge_search`。

### 8.2 可选：方舟内置搜索

启用方舟内置搜索后，请求会带 `web_search_options: {}`，不再注册本地工具。

- 不能和自定义 `tools` 同时生效；
- 引用在 `message.annotations`，次数在 `usage.tool_usage.web_search`；
- Harness 生成 `web_search.result`；
- 当前平台未开通「豆包搜索 Custom 版」，Responses API 返回 403，Chat API 没触发搜索；所以默认不启用。

### 8.3 方舟模型

默认模型 `deepseek-v4-1-flash-1214-261214`，可在部署时切换模型。

---

## 9. 并发与一致性

- `ThreadingHTTPServer` 每请求一个线程；每条用户消息一个后台线程；
- 同会话 `_lock` 保证单 run；EventLog 自己的锁保护事件数组；
- 前端维护 `seq`，只拉增量；重复事件按 seq 去重；刷新后 after=0 重放；
- `run.completed` 先写，`running=False` 后写；
- 切换会话的旧轮询结果会被丢弃；
- 服务重启后内存会话丢失。

---

## 10. 错误处理

| 场景 | 行为 |
|---|---|
| 模型服务不可用 | 入口提示退出或 `/api/health` 返回未就绪 |
| 模型 HTTP 4xx/5xx | `LLMError` → `run.error` |
| 方舟内置搜索不可用 | 可选路径返回 403/不触发；默认 DeepSeek 路径不受影响 |
| tools + web_search 冲突 | `LLMError`（不发送请求） |
| 工具参数/执行错误 | tool 结果失败，模型继续 |
| 达到 max_rounds | `assistant.message.stopped=true` + 兜底文本 |
| 空消息/坏 JSON/过长 | HTTP 400 |
| 同会话并发 | HTTP 409 |
| 未知 session | HTTP 404 |

---

## 11. 安全

| 风险 | 缓解 |
|---|---|
| 前端 XSS | 事件数据 escape；Markdown 先转义后有限渲染；URL 限 http(s) |
| 网页提示词注入 | system prompt 与工具结果声明外部不可信；prompt 层缓解 |
| 路径穿越 | 静态文件 resolve + `is_relative_to(WEB_DIR)` |
| 公网暴露 | 默认 127.0.0.1，无登录保护，README 声明不适合公网 |
| 费用失控 | max_rounds=8；搜索 count 上限 50；正文/总输出截断 |

---

## 12. 测试

| 文件 | 覆盖 |
|---|---|
| `tests/test_events.py` | seq、after、emitter、并发 append |
| `tests/test_tool.py` | 注册、重复拒绝、schema、ToolResult |
| `tests/test_llm_client.py` | URL、请求体、工具调用、错误、web_search_options、tools 冲突 |
| `tests/test_web_search.py` | DeepSeek Search API 请求/映射/错误/截断、WebSearchTool |
| `tests/test_knowledge_search.py` | Markdown 切块、长文切块、Top 5 上限、工具输出与 metadata |
| `tests/test_runtime.py` | live 默认注册 web_search + knowledge_search；内置搜索分支空 registry |
| `tests/test_harness.py` | 工具循环、tool_call 配对、错误、max rounds、context、内置搜索事件/去重/未触发/互斥 |
| `tests/test_server.py` | health、静态文件、demo chat 流程、增量事件、400/404/坏 JSON |

实际结果：

```text
python -X utf8 -m unittest discover -s tests -v
Ran 55 tests in 0.694s
OK
```

真实混合模式（方舟模型 + DeepSeek 搜索）：

```text
python main.py --once "DeepSeek 最近发布了哪些更新？"
[Mini Harness] 模式: live；模型: deepseek-v4-1-flash-1214-261214；内置联网: 关；本地工具: ['web_search', 'knowledge_search']
[完成] 共 3 轮，4 次工具调用
```

真实知识库检索：

```text
python main.py --once "LoRA 和 QLoRA 有什么区别？"
[第 1 轮] 模型决定调用工具: knowledge_search, knowledge_search
[第 2 轮] 模型决定调用工具: web_search
[完成] 共 3 轮，3 次工具调用
```

工具直调结果：返回 5 条，第 1 条为 `03-LoRA与参数高效微调.md / QLoRA`；模型最终回答引用该文件。

浏览器端到端（真实混合）：

```text
node scripts/ui_smoke.mjs http://127.0.0.1:8773/ outputs/figures/web-ui-live-hybrid.png
{
  "ok": true,
  "mode": "火山方舟 API",
  "status": "空闲",
  "steps": 12,
  "sources": 25,
  "answer_chars": 1586
}
```

当前离线 demo 也通过：6 步骤、3 来源、940 字。

---

## 13. 扩展

### 13.1 增加本地工具

1. 继承 `Tool`；
2. 定义 name/description/JSON Schema；
3. 实现 `run`；
4. 在 `runtime.py` 的 live registry 注册；
5. 前端自动渲染 `tool.call`/`tool.result`。

### 13.2 换搜索 provider

实现 `SearchProvider.search()` 返回 `SearchResponse`，在 `runtime.py` 替换 `DeepSeekSearchProvider`，Harness 和前端无需改。

### 13.3 启用方舟内置搜索

在平台开通豆包搜索 Custom 版并启用内置搜索路径；如果 Chat API 不触发，下一步改 Responses API 的 `web_search` 工具。

### 13.4 SSE/持久化/取消

- SSE：保留 EventLog/after_seq，新增长连接；
- 持久化：SessionManager 换 SQLite/JSONL；
- 取消：Session 保存 `threading.Event`，轮次/工具间检查；
- 流式：LLMClient 解析 SSE，新增 `llm.delta`。

---

## 14. 限制

- 方舟内置搜索组件未开通，当前仅代码/错误路径验证；
- 知识库依赖本地 Qwen3-Embedding + mmarco 模型（约 1.66 GB），首次查询需要加载并编码全部块；
- 知识库索引在进程内懒加载，修改 `knowledge_base/` 后需重启服务或调用 `KnowledgeIndex.reload()`；
- 启用方舟内置搜索时注册表为空，`knowledge_search` 不可用；
- 会话/事件内存保存；无登录保护/流式/取消/上下文压缩；
- 搜索结果提示词注入只做 prompt 层缓解。

---

## 15. 参考

- DeepSeek API Docs · 网页搜索与抓取：<https://api-docs.deepseek.com/zh-cn/guides/search/>
- 火山方舟 · 联网搜索工具：<https://ark.volcengine.com/region:cn-beijing/docs/web-search>
- 火山方舟 · 工具概述：<https://docs.volcengine.com/docs/ark/tools-overview?lang=zh>
- 火山方舟 · 创建 Response：<https://docs.volcengine.com/docs/ark/create-model-responses-api?lang=zh>
- DeepSeek Harness：<https://github.com/deepseek-ai/deepseek-harness>
- 本机参考：`F:\ai\code\deepseek-harness`
