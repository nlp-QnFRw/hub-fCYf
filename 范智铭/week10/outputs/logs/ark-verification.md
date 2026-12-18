# 火山方舟接入验证记录

验证时间：2026-12-16 13:06–13:26（北京时间）

## 1. 真实方舟模型（关闭内置搜索）

```powershell
python main.py --once "用一句话介绍你自己"
```

结果：`模式: live`，模型 `deepseek-v4-1-flash-1214-261214`，1 轮回答成功。

真实模式 Web（同样关闭内置搜索）用 headless Edge 验证：2 个步骤卡片、41 字回答，截图：

`outputs/figures/web-ui-live-ark.png`

## 2. 方舟内置联网搜索

模型：`deepseek-v4-1-flash-1214-261214`

- Chat API `web_search_options: {}`：HTTP 200，但返回中无 `usage.tool_usage.web_search` / `annotations`，模型没有真正搜索；
- Responses API `tools: [{"type": "web_search", "sources": ["doubao"]}]`：

```text
403 AccessDenied: Access denied for web search.
Please go to the Volcano Ark Console to verify the activation status.
```

结论：账号未开通「豆包搜索 Custom 版」组件，需要在火山方舟控制台开通。

开通后再运行真实搜索问题，确认 `web_search.result` 出现来源。

## 3. 自动化测试

```text
python -X utf8 -m unittest discover -s tests -v
Ran 48 tests ... OK
```

## 4. 默认搜索为 DeepSeek 官方 Search API

用户随后要求 web_search 继续走 DeepSeek 官方：

```powershell
python main.py --once "DeepSeek 最近发布了哪些更新？"
```

结果：方舟模型 `deepseek-v4-1-flash-1214-261214` 返回 `web_search` tool_calls，`DeepSeekSearchProvider` 调 DeepSeek Search API，3 轮、4 次工具调用，返回带引用回答。

真实 Web（headless Edge）：

```json
{
  "ok": true,
  "mode": "火山方舟 API",
  "status": "空闲",
  "steps": 12,
  "sources": 25,
  "answer_chars": 1586,
  "screenshot": "outputs/figures/web-ui-live-hybrid.png"
}
```

## 5. 当前状态

- [x] 代码切到火山方舟 Chat Completions
- [x] 真实方舟 LLM CLI + Web 跑通（关闭内置搜索）
- [x] 内置搜索事件、annotations 解析、前端卡片已实现并用单测覆盖
- [x] web_search 走 DeepSeek 官方 Search API，真实 CLI/Web 跑通
- [ ] 方舟内置搜索真实触发（等待开通豆包搜索 Custom 版）
