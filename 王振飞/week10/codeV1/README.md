# 寻知 · ReAct 联网 Agent

本周作业的核心是大模型 **ReAct Agent（Reason → Act → Observe）**，不是前端 React 框架。Agent 通过 Function Calling 将 `web_search` 封装为可执行工具：模型自主生成搜索参数，Node 后端实际调用 DeepSeek Search，把观察结果以 `role: tool` 消息交回模型，模型再判断补充检索还是最终回答。循环由 `server/agent.mjs` 的 `runAgent()` 独立实现，网页和命令行都调用同一个 Agent。

React 仅用于实现类似豆包的网页交互，不参与 Agent 决策。Agent 不是固定“搜索一次再总结”的流水线，可以在多个步骤中根据前次结果调整检索。轨迹展示公开行动目的、工具参数、观察结果和终止原因，不泄露模型内部思维链。

## 快速运行

需要 Node.js 22 或以上版本，建议 Node.js 24。

```powershell
cd 王振飞/week10/codeV1
npm install
Copy-Item .env.example .env
```

编辑 `.env`：

```dotenv
DEEPSEEK_API_KEY=你的真实密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
DEMO_MODE=false
```

```powershell
npm run dev
```

访问终端显示的 Vite 地址，通常为 `http://127.0.0.1:5173`。前端将 `/api` 请求代理到后端，代理端口自动读取 `.env` 中的 `PORT`（默认 3001），并保留浏览器原始 Host 以正确通过同源检查。修改 `.env` 后重启开发服务。

也支持 pnpm，仓库附带 `pnpm-lock.yaml`：`pnpm install --frozen-lockfile`、`pnpm dev`。

### 不启动网页，直接运行 Agent

```powershell
npm run agent -- "搜索最近的 AI 进展，并比较两个来源"
# 或交互式多轮对话，输入 /exit 退出、/new 清空上下文
npm run agent
```

命令行同样展示 Reason、Act、Observe、Final 阶段和调用统计，使用同一份 `.env` 配置和调用上限。

没有密钥时，可设置 `DEMO_MODE=true` 预览页面流程。演示模式明确标注未联网，真实模型/工具请求次数均为 0，不冒充真实搜索。真实调用需该密钥具备模型和 Search 接口访问权限及足够余额。

## 功能与页面

- 中文聊天页面、快捷提问、多轮上下文、Markdown/代码/表格展示。
- 每轮强制先发起 `web_search`，模型可按需要继续检索，随后生成回答。
- 参考来源卡片，标题和原文链接可点击，回答使用 `[1]` 等编号对应来源。
- 实时轨迹侧栏：模型请求、工具执行、搜索 HTTP 请求、搜索词、结果数、失败、重试、保护触发情况和各请求耗时。
- 轨迹明细卡片：展开查看每次模型请求的完整提示词和输入消息快照、模型配置、工具定义、输出文本及 tool_calls、原始 usage；搜索卡片展示工具参数、调用 ID、HTTP 请求参数及返回结果，观察卡片展示实际回传模型的数据。请求头和密钥不进入轨迹，不展示内部思维链。
- 模型缓存：每次请求及整轮汇总分别显示 `prompt_cache_hit_tokens` 和 `prompt_cache_miss_tokens`；兼容 `prompt_tokens_details.cached_tokens`。接口没返回字段时展示“未返回”，显式返回 0 时才视为零命中。模型 Token 缓存与本轮搜索关键词缓存分别展示。轨迹支持按全部/模型/工具筛选，以及导出 JSON。
- 每轮独立统计：模型请求次数、工具调用次数、搜索 HTTP 请求次数、重试次数、输入/输出 Token、总耗时。模型和搜索请求次数均包含失败及重试；工具次数按实际开始的工具执行计数，缓存复用不增加次数。Token 只统计上游成功返回的 usage，失败请求的消耗可能未知。
- 停止生成会取消浏览器请求、后端任务及进行中的上游请求。上游在接收取消之前产生的费用不一定能撤销。
- 浏览器保存最近 20 个对话及轨迹，可删除。刷新后未完成的任务标记为已中断。每轮只发送最近 5 组有效问答，自动裁剪过长上下文；完整历史仍保留在界面中。上下文不包含内部执行轨迹，也不展示模型的私有思考过程。

旧版本对话没有记录请求/缓存明细，升级后不能补回这些历史字段；新对话会记录。导出的 JSON 包含问答、提示词和工具结果，分享时请确认内容。缓存总量为已返回字段之和，未返回的用量无法推算。
- API Key 只由服务端读取，不进入 React 构建、不返回浏览器；访问口令只保存在当前页面内存中。

## Function Calling 流程

```text
用户输入
  → POST /api/chat（NDJSON 实时事件）
  → POST /chat/completions，tools=[web_search]，首轮强制选择该工具
  ← assistant.tool_calls
  → 校验工具名称和 query，检查次数/重复/超时
  → POST /v1/tools/search
  ← results[]：title、url、snippet、summary 等
  → role=tool，tool_call_id 对应原始调用
  → 再请求模型，根据工具结果回答或继续搜索
  → done：最终答案、来源、状态、统计
```

工具为本项目自行执行的 `type: function`，没有用平台内置的 `deepseek_web_search` 代替作业所需的封装。模型使用非思考模式 `thinking: {type: "disabled"}`，以支持首轮指定工具的 `tool_choice`。

搜索请求字段：`query`（1～128 Unicode 字符）、`count`、`ori_question`（截断至 128 字符）、`need_content: false`。网页长摘要用于模型阅读，短摘要用于来源卡片；仅允许 HTTP(S) 来源链接。每条长摘要、单轮条数和输出 Token 均有上限。

官方文档：

- [DeepSeek Search API](https://api-docs.deepseek.com/zh-cn/api/search/)
- [Chat Completions](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion)
- [Function Calling](https://api-docs.deepseek.com/zh-cn/guides/tool_calls)

## 防死循环与兜底

| 配置 | 默认 | 说明 |
| --- | --- | --- |
| `MAX_MODEL_CALLS` | 4 | 单轮真实模型 HTTP 请求上限，包含重试；为最终回答预留一次请求 |
| `MAX_AGENT_STEPS` | 4 | 单轮 Agent 决策步数上限，与 HTTP 重试次数区分，最后一步强制收束 |
| `MAX_TOOL_CALLS` | 3 | 单轮实际工具执行上限，即使模型一次返回多个调用也不能突破 |
| `MAX_RETRIES` | 1 | 单个请求最多重试一次；只有网络故障、超时、408/429/指定 5xx 重试 |
| `REQUEST_TIMEOUT_MS` | 30000 | 单次上游请求超时 |
| `TURN_TIMEOUT_MS` | 90000 | 整轮总超时，覆盖搜索、模型和重试等待 |
| `MAX_OUTPUT_TOKENS` | 2048 | 单次模型输出上限 |
| `SEARCH_COUNT` | 5 | 每次搜索最多使用的结果数 |
| `MAX_CONCURRENT_TURNS` | 4 | 服务同时运行的对话请求上限 |

重复搜索会对关键词做 Unicode 归一化、空白压缩和大小写归一化，复用结果并关闭工具；达到预算、工具错误或参数错误，也会关闭工具并让模型收束。若模型无视 `tool_choice: none` 继续要求调用，立即拦截并输出已有来源的确定性兜底。没有有效资料时明确说明，不伪造搜索结果。服务端输入校验拒绝客户端注入 system/tool 消息，限制消息数量、角色交替、内容长度和请求体大小。单 IP 每分钟最多接受 20 次聊天请求。

预算拦截或降级会在轨迹和状态中显示“已触发保护”；超时、用户停止、缺少密钥等有独立结果。轨迹实时传输，最终答案在最后一次模型请求完成后整体展示（未做逐 Token 输出）。

## 验证

```powershell
npm test
npm run build
```

自动化测试使用替身上游，覆盖完整协议/来源映射、重复搜索、多工具预算、模型预算、有限重试、认证失败、非法工具参数、搜索失败、总超时、取消、缺少密钥、演示和输入验证。HTTP 回归测试会加载项目实际 Vite 配置，启动真实前端代理与后端，验证开发模式全流程、生产模式、跨站拦截、访问口令、非法来源和输入验证，避免仅测试构建后页面而漏掉开发代理问题。测试不会使用真实 Key，也不会产生 API 费用。实际联网验收需配置真实密钥后提问，展开轨迹确认模型→工具→模型、来源和统计；尝试“连续搜索 100 次”可观察上限拦截。

## 构建与部署

```powershell
npm run build
npm start
```

后端在 `http://127.0.0.1:3001` 同时提供前端静态文件和 API，无需再启动 Vite。外部部署设置 `HOST=0.0.0.0`，通过平台 Secret 或运行环境变量注入 API Key。对公网开放时设置 `APP_ACCESS_TOKEN`，用户在页面填写访问口令；通过 HTTPS 反向代理提供访问。反向代理要关闭响应缓冲，并将读取超时设置为大于单轮总时长，以保留实时轨迹。

容器运行（需要 Docker；不把 `.env` 打包进镜像）：

```powershell
docker build -t seek-chat .
docker run --rm -p 3001:3001 --env-file .env -e HOST=0.0.0.0 seek-chat
```

当前限流和并发计数是单进程内存实现，适合作业及小规模演示。多实例部署需改为共享限流/用户鉴权；单代理下 IP 限流以代理地址计数，未盲目信任客户端可伪造的 `X-Forwarded-For`。

## 文件结构

```text
codeV1/
  server/config.mjs    # 服务端环境配置与范围校验
  server/cli.mjs       # 独立命令行入口，无需启动前端
  server/agent.mjs     # 工具定义、搜索执行、模型循环、轨迹、保护策略
  server/index.mjs     # HTTP API、实时事件、静态托管、访问口令与限流
  src/main.jsx        # React 对话、来源卡片、实时轨迹、历史记录
  src/style.css       # 桌面与移动端样式
  tests/agent.test.mjs # 离线上游替身测试
  scripts/dev.mjs     # 一条命令启动前后端
  .env.example        # 配置示例（不包含真实密钥）
```
