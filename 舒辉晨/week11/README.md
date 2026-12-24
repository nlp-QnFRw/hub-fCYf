# work · 本地 Ollama Agent harness

一个最小可用的 Agent 骨架：**模型跑在本机 Ollama 上，技能索引常驻 system、正文按需读取，工具循环 + 逐轮上下文报账。**

不用 `openai` SDK，只依赖 `requests` + `pyyaml`；不联网，不花钱。

---

## 快速开始

```powershell
# 1) 确认 Ollama 在跑，模型已拉
ollama list                      # 本机有 qwen3.5:4b / deepseek-r1:8b

# 2) 看技能索引（不调模型）
D:\sdk\miniconda3\envs\py312\python.exe main.py --list-skills

# 3) 跑一轮：CSV 数据体检（模型自己调 read_skill → 工具 → 写报告）
D:\sdk\miniconda3\envs\py312\python.exe main.py "帮我看看 data/sales_2026q1.csv 的数据质量怎么样"

# 4) 跑一轮：周报（--auto-skill：规则命中 trigger，harness 直接注入正文）
D:\sdk\miniconda3\envs\py312\python.exe main.py "把下面这些整理成周报：……" --auto-skill

# 5) 看这一轮到底发了什么给模型
D:\sdk\miniconda3\envs\py312\python.exe main.py "……" --show-context

# 6) 离线测试（不调模型，21 项）
D:\sdk\miniconda3\envs\py312\python.exe -m unittest discover -s tests -v
```

常用参数：`--model`（默认 `qwen3.5:4b`）、`--think`（开思考模式）、`--budget`（默认 8192）、
`--max-steps`（默认 8）、`--auto-skill`、`--show-context`、`--list-skills`。
Ollama 地址用环境变量 `HARNESS_OLLAMA_HOST`（默认 `127.0.0.1:11434`）；
**不读 `OLLAMA_HOST`**——本机它被设成服务端监听地址 `0.0.0.0`，拿来当客户端地址会连不上。

---

## 目录

```
work/
├── main.py                  命令行入口
├── harness/
│   ├── config.py            路径、默认值、token 估算（只用于裁剪；报账以实测为准）
│   ├── llm.py               OllamaClient：/api/chat（tools + thinking），错误转成可读提示
│   ├── skills.py            SkillRegistry：扫 skills/*/SKILL.md、frontmatter、索引块、trigger 匹配
│   ├── tools.py             ToolRegistry + 6 个内置工具（带沙箱：读 work/、写只许 outputs/）
│   ├── context.py           ContextManager：五块账本、预算阈值、按整轮裁剪
│   └── loop.py              AgentLoop：问 → 执行 → 回填，重复调用拦截，轨迹落盘
├── skills/
│   ├── csv_profile/         SKILL.md + references/checklist.md（三层披露的完整样本）
│   ├── weekly_report/       SKILL.md
│   └── meeting_minutes/     SKILL.md
├── data/sales_2026q1.csv    演示数据（23 行，埋了缺失/重复/口径错/异常值）
├── outputs/                 生成的报告与 traces/trace_*.json
└── tests/test_harness.py    21 项离线测试
```

## 一轮是怎么跑的

```
用户问题
  │
  ├─(可选 --auto-skill) trigger 命中 → 把技能正文注入 system
  │
  ▼
ContextManager.build()  ──▶  [system(base + 技能索引 + 注入) , 历史...]
  │                          五块账本：system / 技能索引 / 工具 schema / 注入 / 历史
  ▼
OllamaClient.chat()  ──▶ 有 tool_calls？ ──是──▶ 执行工具 → 结果回填历史 → 下一轮
                              │
                              否
                              ▼
                          最终回答 + 轨迹落盘 outputs/traces/
```

**窗口里的固定开销**（8,192 预算，实测）：

| 块 | tokens | 说明 |
|---|---|---|
| system 基础提示 | 243 | 角色 + 日期 + 工具名清单（防止把技能名当工具调） |
| 技能索引 | 291 | 3 个技能各一行「是什么 + 何时用」，常驻 |
| 工具 schema | 792 | 6 个工具的 JSON schema，每轮都发 |
| **固定合计** | **1,326** | 占 8,192 的 **16.2%** |
| 技能正文（按需） | 490~575 / 个 | `read_skill` 才进窗口；`--auto-skill` 时进「注入」块 |

## 技能怎么写

`skills/<name>/SKILL.md`，frontmatter 必填 `name`（须等于目录名）、`description`、`when_to_use`，可选 `triggers`：

```markdown
---
name: weekly_report
description: 把零散的工作记录整理成结构化周报
when_to_use: 用户要写周报、周总结，或者贴了一堆零散事项让你整理成汇报时
triggers: [周报, 周总结, 本周工作]
---
## 步骤 / ## 格式 / ## 红线 / ## 验收
```

三条约定：

- **索引只写「是什么 + 何时用」**，正文永远不进索引；正文里写**步骤 + 红线 + 验收**，不写背景介绍。
- `triggers` 只给规则注入用，`when_to_use` 给模型判断用——两者分开写。
- 细节下沉到 `references/`（如 `csv_profile/references/checklist.md`），正文里给路径，需要时用 `read_file` 读。

两条加载路径（都实现了，用 `--auto-skill` 切换）：

| | 默认：按需读 | `--auto-skill`：规则注入 |
|---|---|---|
| 谁决定用不用 | 模型看索引后自己调 `read_skill` | harness 按 trigger 命中直接注入 system |
| 多花多少 | 一次工具往返 + 正文 tokens | 0 次往返，正文直接进固定开销（本轮） |
| 风险 | 模型可能不读、或把技能名当工具名（实测会，已在 system 里列工具名兜住） | 关键词误命中就白付正文 |

## 工具（6 个）

| 工具 | 做什么 | 明确不用于 |
|---|---|---|
| `read_skill(name)` | 读技能正文 | 查文件、算数 |
| `list_dir(path)` | 列 work/ 下目录 | — |
| `read_file(path)` | 读文本文件（>8000 字符截断） | 统计 CSV 用 `run_python` |
| `write_file(path, content)` | 写文件，**只许 outputs/** | 改源码/技能 |
| `run_python(code)` | 用当前解释器跑代码，cwd=work/，30s 超时 | 简单算式用 `calc` |
| `calc(expr)` | 纯算术（AST 白名单，不 eval） | 读文件 |

沙箱：路径解析后必须落在 `work/` 内，写操作必须落在 `outputs/` 内，越界返回可读错误给模型。

## 上下文管理

- **账本**：每次组装都报 `system / 技能索引 / 工具 / 注入 / 历史 / 合计 / 占预算%`，`--show-context` 可看每条消息。
- **裁剪**：阈值 = (预算 − 1,200) × 80% = 5,594（8k 预算）。超了就从最旧的**整轮**丢，不拆散「assistant(tool_calls) + tool 结果」，不丢用户原话。
- **重复调用拦截**：同一轮里参数完全相同的调用再次出现时，不重复执行、不把同样结果再塞一遍，回一句「重复调用，结果已在上下文中」。
- **实测 vs 估算**：估算偏低约 5~10%（qwen 对英文/JSON 的分词比 4 字符/token 更细）。裁剪用估算，**报账以 Ollama 返回的 `prompt_eval_count` 为准**，两者都记在 trace 里。

## 实测（qwen3.5:4b，8,192 预算，本机）

| 场景 | 步数 | 工具调用 | 耗时 | 末轮估算 / 实测 tokens |
|---|---|---|---|---|
| CSV 体检（`data/sales_2026q1.csv`） | 5 | 4（read_skill / list_dir / run_python / write_file） | 23.3s | 3,309 / 3,595（40%） |
| 周报（`--auto-skill`） | 2 | 1（write_file） | 5.5s | 2,605 / —（32%） |
| 会议纪要 | 3 | 2（read_skill / write_file） | 5.6s | 2,170 / —（27%） |

CSV 体检这一轮读到的真实问题：23 行 × 8 列；region、quantity 各缺 1 行；索引 22 完全重复（SO-1012）；
SO-1015 金额比「数量×单价」少 200；SO-1022 数量 180 / 金额 432,000 是异常值。

## 已知限制

- **小模型执行不稳定**：`qwen3.5:4b` 偶尔把技能名当工具名调（第 1 轮报「没有这个工具」，第 2 轮自己改对）、
  偶尔猜错列名（假设主键叫 `id`）、偶尔同一脚本重复跑。前两条靠提示词与技能红线压住，第三条由重复调用拦截兜住；
  仍不保证每次都完美。**`deepseek-r1:8b` 能连能答，但工具调用不可靠**（实测把调用写成 JSON 文本或声称调过却没调），不建议用。
- **单轮内无法裁剪**：裁剪粒度是整轮，一个 user 问题里工具调很多次时只能靠 `max_steps` 兜底，没有做「旧工具结果外置成句柄 + recall」。
- **估算只用于裁剪**：`est_tokens` 偏低 5~10%，阈值留了 1,200 的余量，但极端长结果仍可能顶到 `num_ctx`。
- **`run_python` 没有真隔离**：和 harness 同一用户同一解释器，只是限了 cwd、超时和输出长度；别把不可信输入喂进来。
- **无流式输出**：一轮请求完才打印，长任务看着像卡住；轨迹里有每步耗时。

## 可以接着做

1. 把「旧工具结果外置成句柄 + `recall_result` 取回」补进 ContextManager，解决单轮内裁剪。
2. `read_skill` 读正文后缓存一轮，避免重复读同一技能；技能正文里加 `references` 指针并做一次 `read_file` 的验收测试。
3. 加一个 `--model` 切换 + 简单评测集（3 个技能各 2 题，看是否读了技能、是否写了文件、数字是否对得上）。
