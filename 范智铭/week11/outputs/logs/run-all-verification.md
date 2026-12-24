# `run_all.ps1` 全量运行验证（2026-12-24 12:32）

## 命令与环境

```powershell
cd F:\八斗AI学习\2026下半年正课\作业\hub-fCYf\范智铭\week11
.\run_all.ps1
```

- Shell：Windows PowerShell 5.1（`$PSVersionTable.PSVersion` = 5.1.26100.7462）；没有 `pwsh`/`powershell` 命令在 PATH，直接在当前会话执行 `.\run_all.ps1`。
- 脚本为 ASCII-only，规避 PS 5.1 把无 BOM UTF-8 中文当 ANSI 的解析问题；`$ErrorActionPreference='Continue'` + 显式检查 `$LASTEXITCODE`，避免 PS 5.1 把 unittest 的 stderr 当终止错误。
- 开始：2026-12-24 12:32:02（Asia/Shanghai）；退出码 **0**。

## 三步结果

| 步骤 | 结果 |
|---|---|
| [1/3] 单元测试 | `Ran 133 tests in 3.2s — OK (skipped=2)`；2 个 skip 为 symlink 权限（junction 逃逸已实测通过） |
| [2/3] JS 语法 | `node --check web/app.js`、`node --check scripts/ui_smoke.mjs` 均通过 |
| [3/3] 真实 Harness 运行（`python main.py --news`） | exit 0；耗时 36.0 秒（事件首尾 04:32:08Z–04:32:44Z）；**未触发 429**；4 轮、4 次工具调用；20 条事件；技能 `daily_news` 加载成功 |
| 产物核对 | `outputs/news/2026-12-24.md` 7.1 KB；`outputs/logs/live-daily-news-2026-12-24.json` 107.7 KB；`outputs/news/raw/2026-12-24.json` 219.0 KB — 3/3 OK |

## 这次真实运行（也是仓库里保留的最终产物）

| 项 | 实测 |
|---|---|
| 事件顺序 | `skill.index` → `skill.match`（命中 3 个触发词：每日新闻、新闻简报、今天有什么新闻）→ `skill.load`（source=rule，3004 字）→ `llm.request`（第 1 轮） |
| 轮次 / 工具 | 4 轮 / 4 次：`run_skill_script`（fetch_news.py，5.7 s，stdout 8,375 字）→ `read_skill_file("references/briefing-format.md")`（2,667 字，**第三层按需读取的真实证据**）+ `web_search`（国际要闻头条）→ `web_search`（俄乌停火核实）→ 最终回答 |
| 消息数变化 | 2 → 4 → 7 → 9 条（每轮 `llm.request`） |
| 产出简报 | 3,787 字符；16 条；5 栏 3/3/3/4/3；今日速览 5 条；每条带 `[来源 · HH:MM](url)`（16/16，含 2 条「补充检索」标注）；有来源与时效 |
| 抓取统计 | 16 源成功 / 0 失败；原始 537 → 窗口内 345 → 去重后 312 → 候选 40；digest 8,374 字符；抓取时间 12:32 |
| 可追溯率 | 16/16 去重 URL 都能在该次 tool 结果原文中找到（100%） |
| 耗时 | 36.0 s（事件首尾差；模型生成 + 抓取 5.7s + 2 次 web_search；无 429 等待） |

## 与先前运行的差异（如实记录）

- 之前 12:11 的第一次 CLI 尝试在第 2 轮遇到 `HTTP 429 TPM limit exceeded`，当时未加重试逻辑；给 `LLMClient` 加 429 等待重试后，12:12 的运行成功（110.6 秒，含约 65 秒等待），生成过一版 18 事件 / 16 条 / 3,599 字符的简报。
- 12:32 `run_all.ps1` 全量重跑（本文件）得到 20 事件 / 16 条 / 3,787 字符；模型这次额外调用了 `read_skill_file`（好证据），但「来源与时效」里有一处统计笔误：写成「国际动态、财经商业各有 2 条来自补充检索」，实际各 1 条（共 2 条）。**保留模型原文未改**，在 README「失败分析 / 已知限制」中明确记录；这正说明「来源与时效」的自检仍需加强（数字类自报要与 trace 对账）。
- 更早的 12:12 版简报与 trace 备份在临时目录（未入库）；仓库最终统一采用 12:32 `run_all.ps1` 这次运行的产物，因此 README / briefing-eval 的数字均对齐 12:32。

## 复现提示

- 全量日志（含测试 stderr 噪声）未入库；本文件与 `live-cli-output.txt`（12:32 运行从 `[Mini Harness]` 起的控制台原文）为整理后的证据。
- 若你重跑 `.\run_all.ps1`，新闻会更新、模型输出可能有随机差异，数字会变；请以当次输出与 `scripts/check_briefing.py` 的结果为准。
