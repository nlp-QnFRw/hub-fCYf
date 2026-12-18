# 真实 DeepSeek 联网验证记录

> 历史记录：这是切换到火山方舟之前的 DeepSeek 联网验证，不代表当前实现。当前方舟验证见 `ark-verification.md`。

验证时间：2026-12-16 13:06–13:09（北京时间）
模型：`deepseek-flash`；搜索：DeepSeek Search API + `web_search` 工具

## 1. 真实命令行

```powershell
python -X utf8 main.py --once "DeepSeek 最近发布了哪些更新？"
```

结果：成功完成，共 3 轮、4 次 `web_search` 工具调用，模型基于搜索结果生成带引用链接的最终回答。

关键输出：

```text
[Mini Harness] 模式: live；模型: deepseek-flash；工具: ['web_search']
[第 1 轮] 模型决定调用工具: web_search, web_search
...
[第 2 轮] 模型决定调用工具: web_search, web_search
...
[第 3 轮] 模型返回最终回答
[完成] 共 3 轮，4 次工具调用
```

## 2. 真实 Web 首次测试：发现默认 5 轮偏紧

```powershell
node scripts/ui_smoke.mjs http://127.0.0.1:8768/ outputs/figures/web-ui-live.png
```

首次结果：`ok: true`，但 `steps=30`、`sources=96`、`answer_chars=21`。
原因是模型在一轮里并行发起多个搜索，5 轮内仍在请求工具，触发了 Harness 的最大轮次兜底文本。

修复：

- `Harness` 默认 `max_rounds` 改为 8；
- system prompt 增加“同一问题通常搜索 1 到 3 次即可，拿到足够资料后尽快回答”；
- 兜底文本明确说明当前最大轮次和可调项。

## 3. 真实 Web 复测

```powershell
python -X utf8 server.py --port 8769
node scripts/ui_smoke.mjs http://127.0.0.1:8769/ outputs/figures/web-ui-live.png
```

结果：

```json
{
  "ok": true,
  "mode": "实时联网",
  "status": "空闲",
  "steps": 18,
  "sources": 48,
  "answer_chars": 1810,
  "screenshot": "...\\week10\\outputs\\figures\\web-ui-live.png"
}
```

服务端会话快照：22 条事件，4 轮，5 次工具调用，耗时约 13 秒，最终回答 1810 字。

## 4. 自动化测试

```text
python -X utf8 -m unittest discover -s tests -v
Ran 43 tests ... OK
```

真实模式截图：[web-ui-live.png](../figures/web-ui-live.png)
