# Web UI 端到端冒烟验证（真实模型 + 真实抓取）

## 命令

```powershell
# 终端 A：启动真实服务（端口 8000）
python -X utf8 server.py --port 8000

# 终端 B：无头浏览器打开页面 -> 点击第一个示例「今天有什么新闻？」-> 等完整 run -> 断言 -> 截图
node scripts/ui_smoke.mjs http://127.0.0.1:8000/ outputs/figures/web-ui-live.png
```

- 运行时间：2026-12-24 12:15 左右（Asia/Shanghai）；耗时 **32.9 秒**；退出码 0。
- 实际结果见 `outputs/logs/ui-smoke-result.json`（脚本 stdout 原文）。
- 截图：`outputs/figures/web-ui-live.png`（1440 × 8777，整条 run 自动拉高视口）；`outputs/figures/web-ui-live-top.png` 是顶部 1440 × 2500 的裁剪预览（技能索引 / 命中 / 加载 / 第一次工具调用）。

## 结果（来自 ui_smoke.mjs 输出）

| 断言 | 实际 |
|---|---|
| 运行模式 | 火山方舟 API（live） |
| 状态 | 空闲（run 完成，无 error run） |
| 步骤卡片 `.step` | 15 |
| 技能索引卡片 `.step.skill-index` | 1 |
| 技能命中的卡片 `.step.skill-match` | 1 |
| 技能加载卡片 `.step.skill-load` | 1（meta：规则命中 · 自动注入 · 3004 字） |
| 侧栏技能行 `#skillName` | `daily_news · 索引 178 字` |
| `.run.done` / `.run.error` | 1 / 0 |
| 最终回答字符数 | 2,339 |
| 截图 | outputs/figures/web-ui-live.png（1440 × 8777） |

## 这次 Web 运行发生了什么

1. 页面加载 `/api/health`，侧栏显示 `daily_news` 与其描述/触发词卡片（5 个示例问题，第一个是「今天有什么新闻？」）。
2. 点击示例后，服务端 `ChatSession` 在后台线程跑 `Harness`；事件按 250ms 轮询渲染：
   - `skill.index`：常驻索引 1 个技能 / 178 字；
   - `skill.match`：`daily_news` 命中「今天有什么新闻」（score 1）；
   - `skill.load`：规则命中自动注入 SKILL.md 正文 3004 字；
   - `llm.request`：携带 4 个工具、已加载技能 `daily_news`、system 3675 字；
   - 模型依次调用 `run_skill_script`（抓取新闻）以及 2 次 `web_search`（补充细节），最后给出简报；
   - `run.completed`：15 个事件 / 15 张步骤卡片（包含 4 轮模型请求/响应、3 次工具调用）。
3. 截图可见技能索引卡、命中卡、加载卡（含可展开的 SKILL.md 正文）、请求模型、工具调用/结果、最终回答。

## 备注

- 无头浏览器用本机 Edge（`msedge.exe --headless=new` + CDP），只依赖 Node 22 自带 `fetch`/`WebSocket`，不安装 Playwright。
- 调试时同一次冒烟还验证了 `UI_SMOKE_PROMPT=...` 覆盖与 `UI_SMOKE_ALLOW_NO_SKILL=1` 放宽开关（web-builder 用契约 mock 验证）。
- 冒烟结束后服务已停止，8000 端口已释放；服务进程不保留会话，事件由截图 + 脚本断言 JSON 记录。
