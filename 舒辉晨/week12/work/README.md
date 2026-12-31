# work · 可派发子代理的本地 Agent harness

在 `../week11-deeplearning/work` 的 harness 基座（技能索引常驻、上下文账本、沙箱工具、轨迹落盘）上，
加了 **子代理派发**；子代理角色来自 `../code` 的 **投研六角色分工**（planner / retriever_rag / retriever_kg /
analyst / writer / reviewer）。既能被主代理自由派发，也有一套固定编排的 `--team` 流程。

- 模型跑本机 Ollama（默认 `qwen3.5:4b`）；依赖仍只有 `requests` + `pyyaml`（不需要 openai / langgraph）。
- 离线测试（47 项）与离线团队流程**不需要模型**，结果完全确定。

## 快速开始

```powershell
$PY = "D:\sdk\miniconda3\envs\py312\python.exe"
cd D:\Baidu\BaiduNetdiskDownload\week12-deeplearning\work

& $PY -m unittest discover -s tests -v      # 47 项离线测试，不调模型
& $PY main.py --list-skills                 # 技能索引（不调模型）
& $PY main.py --list-agents                 # 子代理索引 + 每个角色的白名单工具/步数上限
& $PY main.py --samples                     # 团队示例问题（7 个）
& $PY main.py --team                        # 离线团队流程（默认题，确定性）
& $PY main.py --team --all-samples          # 离线跑全部 7 个示例
& $PY main.py --team --live                 # 真模型团队：planner/analyst/writer 经子代理派发
& $PY main.py "海康威视 2024 年的总资产是多少？派 analyst 子代理去查" --show-context   # 主代理自由派发
```

常用参数沿用 week11：`--model` `--host` `--think` `--max-steps` `--budget` `--auto-skill` `--show-context`；
新增 `--team` `--live` `--list-agents` `--samples` `--all-samples`。
Ollama 地址用 `HARNESS_OLLAMA_HOST`（默认 `127.0.0.1:11434`，不读 `OLLAMA_HOST`）。

## 目录

```
work/
├── main.py                    CLI：自由派发（默认）/ --team 团队流程 / --list-*
├── agents/                    子代理角色规格（6 个 .md，frontmatter + 角色正文）
│   ├── planner.md  retriever_rag.md  retriever_kg.md
│   └── analyst.md  writer.md         reviewer.md
├── harness/
│   ├── config.py              路径、默认值、est_tokens（多了 AGENTS_DIR、MAX_SUBAGENT_CHARS）
│   ├── llm.py                 OllamaClient：/api/chat（tools + thinking），原样沿用
│   ├── skills.py              SkillRegistry（原样沿用）
│   ├── agents.py              【新】AgentSpec / AgentRegistry / SubagentDispatcher
│   ├── tools.py               沙箱工具 + 子代理工具白名单裁剪 + 5 个投研工具 + dispatch_subagent
│   ├── context.py             上下文账本（多了「子代理索引」块；子代理换 base_prompt、关技能索引）
│   ├── loop.py                主循环（dispatch_subagent 特判 → 起隔离子循环；trace 嵌套）
│   └── research/              【新，从 ../code 移植】
│       ├── corpus.py          语料/图谱加载、四步关键词检索、LINE_ITEMS、lookup_item
│       ├── rtools.py          search_report / query_graph / calculate / overview（返回 {ok, content, data}）
│       ├── rules.py           范围判定、关键词挑项、派生值、离线撰稿模板、四条审查规则
│       └── team.py            六角色团队流程 TeamRunner / run_team
├── skills/                    沿用 week11 三件套（csv_profile / meeting_minutes / weekly_report）
├── data/
│   ├── sales_2026q1.csv       沿用 week11 的 CSV 体检演示数据
│   ├── corpus/                4 份年报切片（从 ../code/data/corpus 复制）
│   └── graph/                 nodes.jsonl / edges.jsonl（从 ../code/data/graph 复制）
├── outputs/                   team_run.json、traces/、live_samples.txt
└── tests/test_harness.py      47 项离线测试
```

## 玩法 A：主代理自由派发（默认）

主代理工具 = 6 个基础工具（`read_skill` `list_dir` `read_file` `write_file` `run_python` `calc`）
+ `dispatch_subagent`；system 里常驻「技能索引 + 子代理索引」。投研数据工具不直接给主代理，必须经子代理。

实测（`qwen3.5:4b`，`main.py "海康威视 2024 年的总资产是多少？派 analyst 子代理去查，给出原值与页码。"`）：

```
固定开销 2,250 tokens（system 387 + 技能索引 291 + 子代理索引 539 + 工具 schema 1033）｜预算 8,192（27.5%）
    ⇢ 派发子代理 analyst：目标：查询海康威视 2024 年的总资产数值 …
        → lookup_item({"company": "海康威视", "year": "2024", "name": "总资产"})  ✓ 64 字符
    ⇠ 子代理 analyst 返回：2 步 / 1 次工具调用 / 1.8s
    → dispatch_subagent(...)  ✓ 75 字符
[回答] 海康威视 2024 年的总资产是 **132,016,200,156.14**，出自年报第 9 页。
[统计] 2 步 / 工具调用 1 次 / 4.7s
```

子代理跑过的 `lookup_item` 原文（64 字符）**没有**进主代理的上下文，主代理只看到子代理的结论；
轨迹里主步骤的 `tool_calls[0]["subagent"]` 挂着子代理完整的 2 步。

## 玩法 B：固定编排的团队流程（`--team`）

把 `../code` 的六角色分工搬进 harness。编排不用 langgraph，直接按下面的顺序调度：

```
planner → retriever_rag ∥ retriever_kg（顺序执行，都汇入 analyst）→ analyst → writer → reviewer
                                                                    ↑          │ 不通过（最多退回 2 次）
                                                                    └── writer ┘
```

| 角色 | 离线（默认） | `--live` | 白名单工具 | 步数上限 |
|---|---|---|---|---|
| `planner` | 确定性规则认公司/年份 + 关键词拆题 | **子代理派发**（JSON：companies / years / subquestions） | `corpus_overview` | 3 |
| `retriever_rag` | 纯代码（四步检索 + `_best_line` 只留一行） | 同左（与 code 一致，不走模型） | `search_report` | 4 |
| `retriever_kg` | 纯代码（图谱一跳） | 同左 | `query_graph` | 3 |
| `analyst` | 关键词 + 排除词挑行项目 | **子代理派发**（从菜单挑名，JSON `{"items":[…]}`） | `corpus_overview` `available_items` `lookup_item` `calc` | 6 |
| `writer` | 模板稿（第 1 稿故意删出处 + 编造 30.00% 演示退回） | **子代理派发**（给证据/数字/派生值/缺口/上轮 issues） | 无 | 1 |
| `reviewer` | 纯代码 4 条规则（数值可追溯、带来源、公司覆盖、无前瞻词） | 同左（确定性规则，与 code 一致） | （`agents/reviewer.md` 供自由派发用） | 1 |

与 `../code` 的对应：
- `agents/*.md` 的正文 = code 里 `PLAN_PROMPT` / `ITEMS_PROMPT` / `WRITER_PROMPT` 的立场，改成角色说明；
- `harness/research/rules.py` 逐条移植了 `nodes.py` 的确定性部分（`ITEM_KEYWORDS`、`_detect_scope`、`_derived`、
  `_refusal_reason`、`_offline_draft`、reviewer 四条规则与 `_NUMBER` 正则）；
- `corpus.py` 的检索 / 图谱 / `lookup_item` 与 `code/common/corpus.py` 同算法；
- 离线结果与 week12 code 对齐：默认题 **8 步**（退回 1 次）、**6 个数字 / 5 个派生值 / 20 条证据**，
  第 1 稿被退回 4 条；7 个示例 4 答 3 拒；
- `--live` 的子代理派发等价于 code 真模型模式的三次模型调用（规划 1 次 + 挑项 1 次 + 撰稿 1 次）。

## 子代理机制（5 条隔离规则）

1. **空白上下文**：子代理用全新的 `ContextManager`（不带主对话历史、不带技能索引），只拿到一份 `task`；
2. **工具白名单**：按 `agents/*.md` 的 `tools:` 裁剪注册表，越权调用会得到「没有这个工具」；
   子代理永远拿不到 `dispatch_subagent`（默认最多 1 层，不搞套娃）；
3. **步数上限**：每个角色自带 `max_steps`，跑不完就按上限收尾；
4. **只回结论**：子代理最终 `answer` 截到 `MAX_SUBAGENT_CHARS = 4000` 字符，加一行
   `[子代理 name 完成：N 步 / 工具调用 M 次]` 作为工具结果还给主代理；中间工具结果不进主上下文；
5. **可追溯**：主 trace 的 `tool_calls[i]["subagent"]` 里存子代理的 `steps / tool_calls / trace / tokens`。

`agents/<name>.md` 格式（frontmatter 必填 `name`（= 文件名）、`description`、`when_to_use`、`tools`）：

```markdown
---
name: retriever_rag
description: 年报检索员，按子问题查年报切片，只回「结论 + 出处」
when_to_use: 需要从年报里找上下文证据或核对某个说法时
tools: [search_report]
max_steps: 4
---
你是投研小组的年报检索员……
```

## 工具清单

- 主代理（7 个）：`read_skill` `list_dir` `read_file` `write_file` `run_python` `calc` `dispatch_subagent`
- 子代理可用的池子（11 个）：上面 6 个基础工具 + 5 个投研工具
  `search_report` `query_graph` `lookup_item` `available_items` `corpus_overview`
- 沙箱沿用 week11：读允许 `work/` 内任意位置，写只许 `outputs/`；`calc` 是 ast 白名单；`run_python` 子进程 30s 超时。
- 投研工具的 11 项行项目菜单（`corpus.LINE_ITEMS`）与 `../code` 完全一致；取不到的项只报缺口不补数。

## 上下文账本

仍是 week11 的「固定开销 + 历史、超阈值整轮裁剪」，只是固定块多了一格「子代理索引」：

| 块 | tokens（实测 8,192 预算下） |
|---|---:|
| system 基础提示 | 387 |
| 技能索引（3 个技能） | 291 |
| 子代理索引（6 个角色） | 539 |
| 工具 schema（7 个） | 1,033 |
| **固定合计** | **2,250（27.5%）** |

## 实测（2026-12-31，本机，qwen3.5:4b）

| 场景 | 结果 |
|---|---|
| 离线测试 `unittest discover -s tests` | **47 项全部通过**（0.6s） |
| `--team` 离线默认题 | 8 步 / 退回 1 次 / 6 数字 / 5 派生 / 20 证据；第 1 稿退回 4 条后第 2 稿通过 |
| `--team --all-samples` 离线 | 7 个示例全部符合预期：4 个答（8 步、退回 1）、3 个拒（6 步、退回 0、审查通过） |
| `--team --live` 默认题 | 6 步 / 退回 0 / 通过：planner 1 次调用、analyst 子代理 5 次工具调用、writer 1 次调用 |
| `--team --live --all-samples` | 7 个里 **6 个**按预期完成（4 个答 + 2 个拒）；1 个（「应拒答：预测明年」）在 planner 调用时 Ollama 返回 500：`XML syntax error … element <function> closed by </parameter>`（小模型把工具调用写坏，非 harness 逻辑） |
| 主代理派发 analyst（手测） | 2 步 / 1 次派发 / 4.7s，子代理取到 `132,016,200,156.14`（第 9 页），主代理原样引用 |

真模型 7 示例逐条结果留档在 `outputs/live_samples.txt`。

**一个真实踩到的坑（已修）**：第一版 `analyst.md` 结尾写死「只输出 JSON {"items": [...]}」。
主代理派它去「查总资产数值」时，它取到了 `132,016,200,156.14`，但交回的结论只是 `{"items": ["总资产"]}`——
主代理没看到数字却回答「总资产是 **2,385.67 亿元**」（纯编的，还换了单位）。
改法是让 analyst 按任务要求输出（任务只要挑项就回 JSON；任务要数值就原样报数值+页码），
并在主代理 system 里加「子代理交回的数字原样引用，不要换算单位」。复测后主代理正确引用原值。
教训与 `../code` 的「数字不交给模型写」一脉相承：**子代理的结论也是模型写的，主代理照样可能在此基础上编数**。

## 已知限制

- 子代理只回结论，结论质量取决于子代理；小模型仍可能答非所问（见上面的坑）。没有做子代理输出的结构化校验。
- 默认只允许 1 层派发（`max_depth=1`），且同一批多个工具调用是顺序执行的，没有并发派发。
- 离线团队的第 1 稿故意注入错误来演示退回，这是机制演示，不代表模型能力。
- `reviewer` 的代码规则只核对带小数的数字、来源字样、公司提及、前瞻词；整数与非语义错误仍抓不到。
- 沿用 week11 的限制：单轮内无法裁剪、`run_python` 非真隔离、估算偏低 5–10%、无流式输出。
- 主代理仍可能越权直接答数据题（没有投研工具时只能靠派发；派发错了由模型自己负责）。

## 与 week11 / week12 的关系

| 来源 | 复用了什么 | 改了什么 |
|---|---|---|
| `../week11-deeplearning/work` | harness 六模块骨架、三层技能披露、上下文裁剪、6 个沙箱工具、trace 格式、3 个技能、CSV 数据 | `context.py` 加子代理索引块与可换 base_prompt；`tools.py` 加白名单裁剪与投研工具；`loop.py` 支持子代理派发与嵌套 trace；`tests` 扩到 47 项 |
| `../code` | 4 份年报切片与图谱数据、检索/图谱/取数算法、11 项菜单、六角色分工与全部确定性规则、7 个示例题 | 把 langgraph 图编排换成 harness 直接调度；模型角色改成 `agents/*.md` 子代理规格 |
