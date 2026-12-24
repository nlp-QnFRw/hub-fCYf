# Week11 每日新闻 Skill × Mini Harness：技能渐进式披露与真实运行

![Web UI：技能索引 → 命中 → 加载 → 工具调用](outputs/figures/web-ui-live-top.png)

> 一句话：把 week10 的 Mini Harness 拿来做本周的底座，给它加上 **Skill 渐进式披露**（索引常驻 → 命中自动加载正文 → references/scripts 按需），
> 再做一个自己每天用得上的 **`daily_news` 技能**：抓取 16 个公开 RSS 源 → 去重排序 → 模型按技能正文组稿 → 产出带来源与时间的每日新闻简报。
>
> **真实跑通了**：`python main.py --news` 一次生成 [outputs/news/2026-12-24.md](outputs/news/2026-12-24.md)；Web 页面每一步可见（15 张步骤卡片、3 张技能卡）。

- 真实简报：[outputs/news/2026-12-24.md](outputs/news/2026-12-24.md)
- 技能：[skills/daily_news/SKILL.md](skills/daily_news/SKILL.md)
- 一键复现：`.\run_all.ps1`
- Web 观察页：`python server.py` → <http://127.0.0.1:8000/>
- 技术文档：[TECHNICAL.md](TECHNICAL.md)

---

## 1. 作业目标

| 项 | 内容 |
|---|---|
| 题目 | 自己制作一个自己用得上的 skill，然后运行一套 harness 来加载使用它；创建一个**获取每日新闻**的 skill，将**上周的 harness** 拿来本周用 |
| 我的选题 | `daily_news` 每日新闻简报：一句话（「今天有什么新闻？」）得到 2 分钟读完、覆盖 5 个栏目、每条都带来源/时间/链接的简报 |
| 输入 | 用户问题（如「今天有什么新闻？」「来一份每日新闻简报」「昨天有什么新闻？」）+ 可选日期/领域；默认今天（Asia/Shanghai） |
| 输出 | Markdown 每日新闻简报；同时保留抓取素材 `outputs/news/raw/<date>.json`、事件轨迹 `outputs/logs/live-daily-news-<date>.json` |
| 技能本体 | `skills/daily_news/`：`SKILL.md` + `scripts/fetch_news.py` + `scripts/sources.json` + 3 份 `references/*.md` |
| 复用来源 | week10 的 `harness/`（`LLMClient`、`ToolRegistry`、`Harness` Agent Loop、`EventLog`、`web_search`、`web/` 前端、`server.py` 骨架） |
| 评价指标（自定） | ① 技能加载链路真实发生（事件顺序 + 截图）② 触发词回归准确率 ③ 渐进式披露 token 账 ④ 简报结构合规率 / 完整引用率 / URL 可追溯率 ⑤ 与无技能基线的对比 ⑥ 自动化测试与真实运行通过 |

**本周交付的 5 件事**

1. 一个可复用的 `daily_news` skill（真抓新闻、真能给每天用）；
2. 给 week10 Harness 新增技能层：`SkillRegistry` + `load_skill` / `read_skill_file` / `run_skill_script` 三个工具 + 事件；
3. Agent Loop 改造：索引常驻、规则命中自动注入正文、未命中可由模型按需 `load_skill`；
4. 真实端到端运行：CLI 生成简报 + Web UI 浏览器冒烟 + 无技能基线对照；
5. 文档、评测、轨迹、截图、测试、一键复现脚本。

---

## 2. 环境

| 项目 | 说明 |
|---|---|
| 操作系统 | Windows（本机实测 Windows PowerShell 5.1；`run_all.ps1` 写成 ASCII-only，避免 5.1 把无 BOM UTF-8 中文当 ANSI） |
| Python | 3.12.7 |
| 依赖 | 仅 `requests>=2.31.0`（见 [requirements.txt](requirements.txt)）；标准库提供 HTTP 服务、RSS 解析、子进程执行 |
| 前端 | 原生 HTML/CSS/JS，无构建；Node 22 仅用于 `node --check` 与可选的浏览器冒烟（用本机 Edge headless + CDP） |
| 模型 | 火山方舟 `deepseek-v4-1-flash-1214-261214`（Chat Completions，OpenAI 兼容） |
| 搜索 | DeepSeek 官方 Search API（`web_search` 工具，用于补充/核验） |
| 硬件 | 纯 CPU；无 GPU 要求；不下载模型权重 |
| 随机种子 | 不训练模型，无随机种子；模型输出本身有随机性（temperature 0.3），新闻是实时数据 |
| 配置 | 不写死 Key：`ARK_API_KEY`（或完整 `HSYQ_KEY` / Ark CLI 登录态）→ 模型；`DEEPSEEK_KEY` / `DEEPSEEK_API_KEY` → `web_search`。见 [.env.example](.env.example) |
| token 计量 | 沿用 week10 的 `qwen3-embedding-0.6b/tokenizer.json`（只读借用，只用于 `scripts/measure_tokens.py`，不参与运行、不复制进仓库） |

> 本周不需要 torch / transformers / numpy / 知识库模型；week10 的 `knowledge_search` 没有带过来（见「结论与失败分析」）。

---

## 3. 目录结构

```text
week11/
├── README.md / TECHNICAL.md / requirements.txt / .env.example / .gitignore / run_all.ps1
├── config.py                       # 模型/搜索 Key、路径、system prompt（含 {today}）
├── runtime.py                      # 组装 LLM + web_search + 技能三工具 + SkillRegistry；--no-skill 基线开关
├── main.py                         # CLI：--news 一键生成；--once；--no-skill；保存答案/轨迹
├── server.py                       # 标准库 Web 服务（复用 week10 骨架，新增技能元数据/事件）
├── harness/
│   ├── events.py  tool.py  urls.py          # week10 原样复用
│   ├── llm_client.py                        # week10 + HTTP 429 等待重试（最多 2 次，约 65s/次）
│   ├── web_search.py                        # week10 原样复用（DeepSeek 官方 Search API）
│   ├── harness.py                           # ★ 改造：技能索引常驻 / 命中自动注入 / skill.* 事件 / {today}
│   ├── skills.py                            # ★ 新增：SkillRegistry（解析/索引/匹配/加载/安全读文件/脚本解析）
│   └── skill_tools.py                       # ★ 新增：load_skill / read_skill_file / run_skill_script
├── skills/
│   └── daily_news/
│       ├── SKILL.md                         # 第二层：步骤 / 输出格式 / 红线 / 自检（3004 字）
│       ├── references/
│       │   ├── briefing-format.md           # 完整模板 + 占位示例 + 常见返工点
│       │   ├── sources.md                   # 16 个启用源、已排除的陈旧/失效源、维护方法
│       │   └── pitfalls.md                  # 时区/去重/摘要/写稿红线等踩坑
│       └── scripts/
│           ├── sources.json                 # 16 个 RSS 源（5 栏目、权重、lang）
│           └── fetch_news.py                # 抓取→清洗→窗口过滤→去重→选条→digest+JSON（1135 行）
├── web/                            # index.html / app.js / styles.css（技能三类事件卡片 + 技能侧栏）
├── scripts/
│   ├── measure_tokens.py           # Qwen3 tokenizer 精确账本
│   ├── eval_triggers.py            # 24 条正/负例触发词评测
│   ├── check_briefing.py           # 简报结构合规 + 可追溯率 + 基线对比
│   └── ui_smoke.mjs                # Edge/Chrome headless + CDP 真实浏览器冒烟（默认点「今天有什么新闻？」）
├── tests/                          # 133 个 unittest（见 §7.1）
├── outputs/
│   ├── news/2026-12-24.md          # ★ 真实运行生成的简报（带技能）
│   ├── news/raw/2026-12-24.json    # 抓取脚本落盘的素材（312 条去重后 + stats）
│   ├── figures/web-ui-live.png     # Web 整页截图（1440×8777）；-top.png 为顶部 1440×2500 裁剪
│   └── logs/                       # 轨迹、基线、验证记录、评测 JSON/MD
```

---

## 4. 数据与技能设计

### 4.1 新闻数据

- **来源**：16 个公开 RSS（无需 Key/登录），每源归属 5 个栏目之一：
  国内要闻（中新网·国内/即时）、国际动态（中新网·国际）、财经商业（中新网·财经/虎嗅/钛媒体）、
  科技与AI（少数派/爱范儿/Solidot/IT之家/The Verge/Ars Technica/Hacker News）、生活与体育（中新网·社会/体育/环球网·体育）。
  完整表、权重、原因见 [references/sources.md](skills/daily_news/references/sources.md)。
- **已排除**：人民网/新华网/新浪 RSS 返回 200 但内容是 2025/2022/2018 年；36氪 feed 是 HTML；BBC/FT/NYT 超时；联合早报/澎湃/界面/一财/财联社/央视 RSS 返回 HTML 或 404（详见 sources.md）。
- **时间窗口**：目标日期 `[00:00, 次日 00:00)` Asia/Shanghai（固定 UTC+8，不依赖系统时区/tzdata）；无时区时间按 +08:00；时间解析失败的条目丢弃并计数。
- **去重**：标题归一后完全相同，或字符 bigram Jaccard ≥ 0.62；保留权重高/更早的主条，其他来源记 `also_from`（实测 345 → 312，约 −9.6%）。
- **落盘**：`outputs/news/raw/2026-12-24.json`（约 220 KB，312 条去重后条目 + 16 条源状态 + stats + digest 字符信息）；digest 同时作为 `run_skill_script` 工具结果进入模型上下文（约 8,300 字符）。
- **实时性**：12:07 → 12:12 → 12:14 → 12:32 四次抓取，窗口内 336 → 338 → 339 → 345；重跑数字会波动。仓库内保留当次快照供核对。

### 4.2 Skill 三层渐进式披露

| 层 | 文件 | 何时进窗口 | 字符 | Qwen3 tokens |
|---|---|---|---:|---:|
| ① 索引（常驻） | `SkillRegistry.index_block()` | 每轮 system prompt 末尾 | 178 | 105 |
| ② 正文 | `skills/daily_news/SKILL.md` | 规则命中自动注入；或模型调 `load_skill` | 3,004 | 1,782 |
| ③ 参考 | `references/briefing-format.md` / `sources.md` / `pitfalls.md` | 只有正文提到且模型 `read_skill_file` 才读 | 2,619 / 2,653 / 2,314 | 1,690 / 1,582 / 1,567 |
| ③ 脚本 | `scripts/fetch_news.py`（1,135 行）+ `sources.json` | 只由 `run_skill_script` 执行，源码不进上下文 | 43,216 / 2,611 | 不读入（执行） |

- **触发词**（给规则用，单独一行、不进索引）：`每日新闻,今日新闻,新闻简报,新闻早报,新闻晚报,早报,晚报,今日要闻,每日要闻,今天有什么新闻,今天新闻,今天发生了什么,今天有什么大事,昨天有什么新闻,最近新闻,新闻速览,新闻汇总,今天 AI,今天AI,AI 新闻,AI新闻,科技新闻,财经新闻,今天财经,今天科技,今天国际,今天国内`。
- **when_to_use**（给模型看的人话）与 **triggers**（给 `SkillRegistry.match` 做子串命中）分离——这是老师 week11 讲过的坑：拿整句 `when_to_use` 做子串永远不命中。
- **两条加载路径**：
  1. **规则命中（默认）**：`Harness.run` 在调模型前 `match(question)` → `load(name)` → 把正文拼进本轮 system → 发 `skill.load {source:"rule"}`。零工具往返、可解释。
  2. **模型主动**：未命中时仍可在 system 里看到索引，由模型调 `load_skill({"name": "daily_news"})` → 工具结果带回正文 → Harness 追加 `skill.load {source:"tool"}`。
- **下一轮**：`_apply_system` 每轮用「base + 索引 + 本轮命中正文」重写 `messages[0]`；上一轮自动注入的正文不会永久占窗口。多轮历史里的 user/assistant/tool 保留。
- **为什么这个 skill 自己用得上**：每天一句话（或 `python main.py --news`）就能拿到固定结构、可点回原文、失败源有交代的简报；日更结果保存在 `outputs/news/<date>.md`，可归档、可 diff、可回查；换领域/日期只需自然语言（如「昨天有什么新闻？」「今天 AI 与科技领域有什么大事？」）或改 `sources.json`。

### 4.3 技能正文怎么把模型「管住」

`SKILL.md` 写死了步骤、输出格式、红线、自检；细节（完整模板、来源维护、坑表）下沉 `references/`。核心约束：
1. 必须 `run_skill_script(name="daily_news", script="fetch_news.py", args=["--date","YYYY-MM-DD","--per-category","8"])`，不能跳过抓取凭记忆写；
2. 只依据 digest 素材写，**不编造标题/摘要/时间/来源/链接/数字**；摘要 1–2 句，只压缩不添因果/评论；
3. 每条 `[来源名 · HH:MM](url)`；精选 12–16 条；5 个栏目；今日速览 3–5 条；必须有「来源与时效」；
4. 最多 2 次 `web_search` 补全/核验，并在条目与「来源与时效」注明「补充检索」；
5. 自检清单逐项过；最终回答直接是 Markdown 正文，无开场白、无整篇代码围栏。

---

## 5. 复现

### 5.1 一键

```powershell
# 在 week11 目录下；需要可用的方舟 Key（或 Ark CLI 登录态）+ 可选 DEEPSEEK_KEY
pip install -r requirements.txt
.\run_all.ps1
```

`run_all.ps1` 做三件事：① 全部离线单测 + `node --check`；② `python main.py --news` 真实运行（加载技能 → 抓取 → 写简报）；③ 核对 `outputs/news/<date>.md`、`outputs/logs/live-daily-news-<date>.json`、`outputs/news/raw/<date>.json`。
预计耗时：单测约 4 秒；真实运行正常 30–40 秒（`run_all.ps1` 全量实测 36.0 秒、exit 0）；若遇到 TPM 429，每次等待约 65 秒（最多重试 2 次），实测一次 110.6 秒。只要离线部分：`.\run_all.ps1 -SkipLive`。若执行策略阻止脚本，先在本会话 `Set-ExecutionPolicy -Scope Process Bypass` 再运行。

### 5.2 分步

```powershell
# 1) 自动化测试（133 个；约 4 秒；不联网）
python -X utf8 -m unittest discover -s tests -v

# 2) 单独抓新闻（不调模型）
python -X utf8 skills\daily_news\scripts\fetch_news.py --date 2026-12-24 --per-category 8 --out outputs\news\raw\2026-12-24.json

# 3) 真实运行 CLI（技能命中 → 自动注入 → 抓取 → 可选的 web_search → 写简报）
python -X utf8 main.py --news
# 等价于：--once "请生成今天的每日新闻简报（今天有什么新闻？）" --save-answer outputs/news/<date>.md --trace-out outputs/logs/live-daily-news-<date>.json

# 4) Web UI（另开终端）
python -X utf8 server.py --port 8000
node scripts\ui_smoke.mjs http://127.0.0.1:8000/ outputs/figures/web-ui-live.png

# 5) 无技能基线（对照）
python -X utf8 main.py --no-skill --once "请生成今天的每日新闻简报（今天有什么新闻？）" `
  --save-answer outputs/logs/baseline-no-skill-2026-12-24.md `
  --trace-out outputs/logs/baseline-no-skill-2026-12-24.json

# 6) 账本与评测（都不调模型、不联网；token 账本需要 week10 artifacts 里的 Qwen3 tokenizer）
python -X utf8 scripts\measure_tokens.py
python -X utf8 scripts\eval_triggers.py
python -X utf8 scripts\check_briefing.py
```

> `run_all.ps1` 的 `--news` 产物以运行当天日期命名；本仓库的验证产物是 2026-12-24 那次真实运行（below）。

---

## 6. 结果

> 口径声明：新闻是 2026-12-24 当天实时数据；真实运行各 1 次，**未多次取均值**；结构/合规/可追溯指标由确定性脚本 `scripts/check_briefing.py` 计算；token 用 Qwen3 tokenizer（`qwen3-embedding-0.6b`）精确计数。不训练模型，无训练指标。

### 6.1 自动化测试

`python -X utf8 -m unittest discover -s tests -v` → **Ran 133 tests, OK (skipped=2)**；约 3.6 秒。
2 个 skip 是本机不允许创建 symlink 的安全测试（另用 Windows junction 逃逸测试实际通过）。

| 测试文件 | 覆盖 |
|---|---|
| `test_events.py` / `test_tool.py` / `test_web_search.py` / `test_llm_client.py` | week10 原有用例 + 429 等待重试（不真睡） |
| `test_harness.py` / `test_harness_skills.py` | Agent Loop 原有不变量；规则命中自动注入、未命中 `load_skill`、多轮/重置后正文不残留、`skill.*` 事件顺序、`{today}` 时区 |
| `test_skills.py`（49 项） | frontmatter 解析、索引不含正文、触发词 match、热更新、坏目录跳过、路径穿越/绝对路径/symlink/junction 逃逸拦截、三工具、超时/截断、真实技能只读冒烟 |
| `test_daily_news.py`（23 项） | RSS/Atom 解析、HTML 清洗、时区与日界、去重（精确/近似/also_from）、栏目排序、stale/empty/error 隔离、digest 预算、JSON 原子写、CLI 退出码 0/2/3 且失败不覆盖旧数据 |
| `test_runtime.py` / `test_server.py` | 依赖装配、`--no-skill` 基线；Web API/事件顺序/技能字段/增量轮询/错误码 |

### 6.2 真实运行（CLI，带技能）

`.\run_all.ps1` 的 [3/3] 步骤（即 `python -X utf8 main.py --news`）→ **exit 0**；2026-12-24 12:32:08–12:32:44；模型 `deepseek-v4-1-flash-1214-261214`。仓库里的最终产物就是这次全量运行生成的（见 [run-all-verification.md](outputs/logs/run-all-verification.md)）。

| 项 | 实测 |
|---|---|
| 技能事件 | `skill.index`（1 个技能 / 178 字）→ `skill.match`（daily_news 命中 3 个触发词：每日新闻、新闻简报、今天有什么新闻）→ `skill.load`（source=rule，自动注入 3,004 字）→ 才 `llm.request` |
| 轮次 / 工具调用 | 4 轮 / 4 次：`run_skill_script`（抓取，5.7 s，stdout 8,375 字）→ `read_skill_file("references/briefing-format.md")`（2,667 字，**第三层按需读取**）与 `web_search`（国际要闻头条）→ `web_search`（俄乌停火核实）→ 最终回答 |
| 事件总数 | 20 条（见轨迹；4 次 `llm.request` / 4 次 `llm.response` / 4 组 `tool.call`+`tool.result`） |
| 产出 | `outputs/news/2026-12-24.md`：3,787 字符、16 条新闻、5 个栏目（3/3/3/4/3）、今日速览 5 条、来源与时效 |
| 抓取统计（该次 digest） | 16 源成功 / 0 失败；原始 537 → 窗口内 345 → 去重后 312 → 候选 40；素材覆盖 5 栏 |
| 耗时 / 成本 | 36.0 秒（事件首尾差；未触发 429）；第一次成功运行曾因 429 等待 110.6 秒（见 §7）；`usage` 未逐轮打印，未精确计费 |
| 来源可追溯 | 16/16 去重 URL 能在该次 tool 结果原文中找到（100%，忽略 utm_*/spm 等跟踪参数后比较） |

**简报可直接看**：[outputs/news/2026-12-24.md](outputs/news/2026-12-24.md)（开头如下）

```markdown
# 每日新闻简报 · 2026-12-24（星期四）
> 信息截至 12:32（Asia/Shanghai）｜来源 16 个｜精选 16 条
## 今日速览
- 俄国防部称，自24日零时起在整条交火线实施临时停火，为期两天：[新浪网 · 07:41｜补充检索](...)
- 国家粮食和物资储备局：2026年全年粮食收购量达4亿吨。[中新网·国内 · 11:52](...)
...
## 来源与时效
- 抓取窗口：2026-12-24 00:00–24:00（Asia/Shanghai）；抓取时间：12:32。
- 来源：16 个源成功；失败源：无；陈旧源：无；空栏目：无。
- 去重与取舍：原始 537 条 → 窗口内 345 条 → 去重后 312 条（本包候选 40 条）；精选 16 条。
- 补充检索：2 次 ...
```

真实终端输出：[outputs/logs/live-cli-output.txt](outputs/logs/live-cli-output.txt)；完整事件轨迹（含 digest 原文、web_search 结果、最终回答）：[outputs/logs/live-daily-news-2026-12-24.json](outputs/logs/live-daily-news-2026-12-24.json)。

### 6.3 触发词回归

`python -X utf8 scripts/eval_triggers.py` → **Accuracy 100%（24/24）、Precision 100%（12/12）、Recall 100%（12/12）**。
数据：人工构造 12 条应触发（今天有什么新闻/每日新闻简报/今天 AI 与科技…/昨天有什么新闻/早报/新闻速览…）+ 12 条不应触发（天气/快排/Transformer/会议纪要/起标题/请假邮件/今天股市/SQL…）。规则确定性，单次。明细：[outputs/logs/skill-trigger-eval.md](outputs/logs/skill-trigger-eval.md)。

### 6.4 渐进式披露 token 账本

`python -X utf8 scripts/measure_tokens.py`（Qwen3 tokenizer 精确计数，非估算）。明细：[outputs/logs/token-budget.md](outputs/logs/token-budget.md)。

| 场景 | 组成 | 字符 | tokens | 对比「全常驻」 |
|---|---|---:|---:|---:|
| 索引常驻、未命中（不调 `load_skill`） | system 280 + 工具 schema 765 + 索引 105 | 2,788 | **1,150** | **−6,621（−85.2%）** |
| 规则命中 `daily_news` | 固定开销 + SKILL.md 正文 1,782 | 5,792 | **2,932** | **−4,839（−62.3%）** |
| 反事实：正文 + 全部 references 常驻 | 固定开销 + 正文 + 3 份参考 | 13,378 | 7,771 | 基线 |

- 命中时多付 1,782 tokens（正文），但省掉一次模型选技能的工具往返；未命中而模型调 `load_skill` 时，多一次往返 + 正文 tokens。
- references（4,839 tokens）与脚本源码（12,521 tokens）不主动进窗口：前者按需 `read_skill_file`，后者只执行不读入。
- 对比 week10：工具 schema 从 3 个本地工具变为 4 个（765 tokens）；新增索引仅 105 tokens。

### 6.5 与无技能基线对比

同一 Harness、同一模型、同一提问「请生成今天的每日新闻简报（今天有什么新闻？）」，各跑 1 次；带技能组由规则命中自动加载 `daily_news`，基线组 `--no-skill` 只留 `web_search`。明细：[outputs/logs/briefing-eval.md](outputs/logs/briefing-eval.md)。

| 指标 | 带技能（daily_news） | 无技能基线（仅 web_search） |
|---|---:|---:|
| 规定栏目覆盖 | **5/5** | 1/5（自拟：国内要闻/国际要闻/财经与市场/科技前沿/今日提示） |
| 今日速览 | 有（`## 今日速览`，5 条） | 有（加粗一段） |
| 来源与时效 | **有** | 无 |
| 编号条目数 | 16 | 13（另有大量未编号 bullet） |
| 条目含来源+时间+链接 | **16/16（100%）** | 0/13（0%；只有日期，无 HH:MM） |
| 回答字符数 | **3,787** | 7,694 |
| 去重 URL / 可追溯率 | 16 / **100%** | 23 / **100%** |
| 模型轮次 / 工具调用 | 4 / 4（1 抓取 + 1 read_skill_file + 2 web_search） | 3 / 4（4 次 web_search） |
| 运行耗时（事件首尾） | 36.0 s（无 429 等待） | 34.2 s |

**怎么读**：基线也能搜到真新闻、URL 也可追溯（100%）——差别不在「能不能查到」，而在**流程与格式纪律**：带技能组严格落在 5 个规定栏目、有来源与时效、16/16 条带发布时间与链接、篇幅约一半（3,787 vs 7,694 字符）；基线是自由发挥，栏目/引用格式不固定、无逐条发布时间、无来源说明。代价是带技能组多一次抓取（约 6 秒）、一次 `read_skill_file` 与 2 次 web_search（基线 4 次 web_search）；本次带技能 36.0 秒、基线 34.2 秒，耗时接近。

### 6.6 Web UI 真实浏览器冒烟

`node scripts/ui_smoke.mjs http://127.0.0.1:8000/ outputs/figures/web-ui-live.png` → **exit 0，32.9 秒**。

| 断言 | 实测 |
|---|---|
| 运行模式 / 状态 | 火山方舟 API / 空闲（无 error run） |
| 步骤卡片 `.step` | 15 |
| 技能卡：索引 / 命中 / 加载 | 1 / 1 / 1（加载 meta：规则命中 · 自动注入 · 3004 字） |
| 侧栏技能 | `daily_news · 索引 178 字` |
| 最终回答 | 2,339 字符（本次 UI 运行模型输出比 CLI 短，属模型随机性） |
| 截图 | [outputs/figures/web-ui-live.png](outputs/figures/web-ui-live.png)（1440×8777）；顶部预览 [web-ui-live-top.png](outputs/figures/web-ui-live-top.png)（1440×2500） |

验证记录：[outputs/logs/ui-smoke-verification.md](outputs/logs/ui-smoke-verification.md)；脚本输出：[outputs/logs/ui-smoke-result.json](outputs/logs/ui-smoke-result.json)。

### 6.7 抓取脚本实测

见 [outputs/logs/news-fetch-verification.md](outputs/logs/news-fetch-verification.md)：四次抓取均 16/16 源成功、0 失败；原始 529–537 → 窗口内 336–345 → 去重后 303–312 → 每栏 8 条候选；digest 7,990–8,374 字符（预算 18,000）；单次抓取约 4–10 秒（HN 4.4–8.4 秒；其余多数 <1.5 秒）。

---

## 7. 结论与失败分析

### 7.1 结论

1. **技能加载链路是真的、三层都真实发生了**：事件顺序 `skill.index → skill.match → skill.load(source=rule) → llm.request` 在 CLI 轨迹与 Web 截图里都能逐条对上；模型随后调用了 `run_skill_script` 执行 `daily_news` 的脚本；12:32 这次还按需调用了 `read_skill_file("references/briefing-format.md")`（第三层按需读取），而不是把技能文本一次性塞满窗口。
2. **渐进式披露省得明显**：固定开销 1,150 tokens；命中时 2,932 tokens；若把正文 + 3 份 references 全常驻是 7,771 tokens——未命中省 85.2%，命中省 62.3%。
3. **技能把流程写死，产出更可控**：规定栏目 5/5 vs 1/5、完整引用 16/16 vs 0/13、篇幅 3,787 vs 7,694 字符；两组 URL 可追溯率都 100%，说明基线不是查不到，而是没有稳定遵守格式与口径。
4. **真实可用**：16 个 RSS 源当天全成功；简报 16 条、5 栏、每条带来源+时间+链接，2 条补充检索有标注与出处；`outputs/news/2026-12-24.md` 可直接读。小瑕疵：12:32 版「来源与时效」把补充检索条数写成「国际动态、财经商业各有 2 条」（实际各 1 条、共 2 条），正文与 trace 是对的，保留原文并记入下方失败表。
5. **工程收口**：133 个测试、24/24 触发词、token 账本、结构检查、UI 冒烟、失败分析与限制都落盘可复现。

### 7.2 失败与修复（真实踩过的坑）

| 现象 | 根因 | 处理 / 结果 |
|---|---|---|
| 第一次真实 CLI 在第 2 轮报 `HTTP 429: TPM (Tokens Per Minute) limit ... exceeded`，退出码 1 | 单次运行 4 轮请求在 1 分钟内累计 prompt 超过模型 TPM；第 1 轮 ~3k + 第 2 轮 ~8k（含 8k 字符 digest） | 给 `LLMClient` 加 429 等待重试（最多 2 次，默认 65 秒/次，优先 `Retry-After`），原样重发同一轮、不丢工具结果/历史；第二次运行成功（110.6 秒，含约 65 秒等待）。若单请求本身超过 TPM，只会重试仍失败；可调小 `--per-category` 或换模型 |
| 连续抓取统计 529→530→531→537、336→338→339→345 | 12 点档新闻持续更新；实时数据没有固定快照 | 在 `news-fetch-verification.md` 记录 4 次快照；简报数字以当次 digest 为准；`check_briefing` 明确「单次运行、实时数据」 |
| `run_all.ps1` 全量运行（12:32）的「来源与时效」写成「国际动态、财经商业各有 2 条来自补充检索」，实际各 1 条、共 2 条 | 模型自报统计没有和正文/trace 对账；自检清单未覆盖「条数自报」 | 保留模型原文未改，在 README 与本表明确记录；改进方向：SKILL.md 自检加「补充检索条数 = 正文标注数」并可由 Harness 自动核对；不把它当事实错误 |
| 中新网各频道同一事件重复 | 国内/即时/国际/财经/社会/体育互相转载 | 标题归一 + bigram Jaccard ≥ 0.62 去重，主条保留权重高/更早的，`also_from` 记其他来源（345 → 312） |
| 人民网/新华网/新浪 RSS HTTP 200 却是旧闻 | RSS 端点已停止更新，但服务器仍返回 200 | `analyze_source` 以「窗口内是否有条目」判 `stale` 并列入 digest；这些源不放进 `sources.json`；已排除清单写入 references/sources.md |
| 第一次成功运行（12:12）把「民营企业参与重大项目」放进「财经商业」，来源仍写「中新网·国内」 | 该素材来自 `cn-china`（国内要闻），但内容偏财经；模型做了编辑归类，来源标注未造假 | 12:32 运行把它放回「国内要闻」；视为可接受的编辑取舍（来源真实）；如需严格按源栏目，可在 `SKILL.md` 写死「不得跨栏目移动」，但会增加僵硬 |
| 模型把每栏编号从 1 重新开始，而原 `briefing-format.md` 规则 1 要求全文连续 | 规则过细、与人类简报习惯不一致 | 放宽规则：允许每栏从 1 重来或全文连续，同栏内连续即可；保留输出、不返工 |
| 技能正文初稿中 `discut` 拼写、`__pycache__` 出现在技能目录列表 | 手工笔误；测试导入脚本生成 `.pyc`，`os.walk` 把它列进 `list_files` | 修正拼写；`SkillRegistry.list_files` 显式跳过 `__pycache__`/隐藏文件/`.pyc`；`.gitignore` 已忽略 `__pycache__/` |
| 引用 URL 与工具结果原文差 `?scm=...&spm=...` 等 | 基线模型引用时删了跟踪参数；12:12 版带技能也删过 `ifanr` 的 `utm_campaign` | 可追溯率比较前统一去掉 `utm_*/spm/scm/wfr/spss/vt/f/from` 等跟踪参数与 fragment，保留 `id` 等语义参数；最终两组均 100%（不归一则是 12:12 带技能 94%、基线 70%，口径假差异） |
| 基线组内容较长且有「AI 数据中心…」等评论句 | 没有技能约束，模型自由发挥 | 对比中如实说明：基线信息更杂、篇幅约 2 倍；结构指标只衡量「是否遵守规定格式」，不直接等于新闻质量 |
| 浏览器整页截图高达 8777px | 页面把技能正文、digest、web_search 原文都完整展示 | `ui_smoke.mjs` 自动拉高视口以纳入整条 run；另裁顶部 1440×2500 供 README 预览；原始工具输出仍保留折叠区 |

### 7.3 没做的 / 与 week10 的差别

- 去掉 `knowledge_search`（双塔 + cross-encoder）与 1.66 GB 本地模型：本周主题是技能 + 每日新闻，保留它只会多依赖、多启动开销；week10 的知识库仍在原目录可单独运行。
- 去掉 `--demo` 离线 LLM：本周真实运行是核心证据；单测用 `ScriptedLLM` + 临时技能、离线 RSS fixture；`--no-skill` 用于真实基线。
- 没有做长期记忆（SQLite/entries.md）——虽然课程周主题是「记忆系统」，但用户布置的作业明确是「制作 skill + harness 加载使用」，本周只做技能层；这是已知范围取舍，不是宣称记忆已实现。

---

## 8. 产物位置

### 8.1 仓库内（全部进 git）

| 产物 | 路径 |
|---|---|
| 作业说明（本文件） | [README.md](README.md) |
| 技术文档 | [TECHNICAL.md](TECHNICAL.md) |
| 每日新闻技能 | [skills/daily_news/SKILL.md](skills/daily_news/SKILL.md)；[scripts/fetch_news.py](skills/daily_news/scripts/fetch_news.py)；[scripts/sources.json](skills/daily_news/scripts/sources.json)；[references/briefing-format.md](skills/daily_news/references/briefing-format.md)、[sources.md](skills/daily_news/references/sources.md)、[pitfalls.md](skills/daily_news/references/pitfalls.md) |
| 技能层代码 | [harness/skills.py](harness/skills.py)、[harness/skill_tools.py](harness/skill_tools.py)、[harness/harness.py](harness/harness.py)、[runtime.py](runtime.py)、[main.py](main.py)、[server.py](server.py)、[config.py](config.py) |
| Web | [web/index.html](web/index.html)、[web/app.js](web/app.js)、[web/styles.css](web/styles.css)、[scripts/ui_smoke.mjs](scripts/ui_smoke.mjs) |
| 真实简报 | [outputs/news/2026-12-24.md](outputs/news/2026-12-24.md) |
| 原始素材 | [outputs/news/raw/2026-12-24.json](outputs/news/raw/2026-12-24.json) |
| CLI 轨迹 / 终端输出 | [outputs/logs/live-daily-news-2026-12-24.json](outputs/logs/live-daily-news-2026-12-24.json)、[outputs/logs/live-cli-output.txt](outputs/logs/live-cli-output.txt) |
| 基线对比 | [outputs/logs/baseline-no-skill-2026-12-24.md](outputs/logs/baseline-no-skill-2026-12-24.md)、[.json](outputs/logs/baseline-no-skill-2026-12-24.json)、[outputs/logs/briefing-eval.md](outputs/logs/briefing-eval.md)、[.json](outputs/logs/briefing-eval.json) |
| 评测 / 账本 | [token-budget.md](outputs/logs/token-budget.md)、[skill-trigger-eval.md](outputs/logs/skill-trigger-eval.md)、[news-fetch-verification.md](outputs/logs/news-fetch-verification.md)、[ui-smoke-verification.md](outputs/logs/ui-smoke-verification.md)、[ui-smoke-result.json](outputs/logs/ui-smoke-result.json)、[run-all-verification.md](outputs/logs/run-all-verification.md) |
| 截图 | [web-ui-live.png](outputs/figures/web-ui-live.png)（整页 1440×8777）、[web-ui-live-top.png](outputs/figures/web-ui-live-top.png)（顶部 1440×2500） |
| 复现 / 评测脚本 | [run_all.ps1](run_all.ps1)、[scripts/measure_tokens.py](scripts/measure_tokens.py)、[scripts/eval_triggers.py](scripts/eval_triggers.py)、[scripts/check_briefing.py](scripts/check_briefing.py)、[scripts/ui_smoke.mjs](scripts/ui_smoke.mjs) |

**体积自检**：单文件最大约 1.56 MB（Web 截图）；`outputs/` 合计约 2.45 MB；全目录（不含 `__pycache__`）约 60 个文件、2.92 MB（远低于单文件 20 MB / 单周 50 MB 红线）。无权重/训练产物。

### 8.2 仓库外 artifacts

- 本周**没有**需要外置的大产物（不训练、无权重、无大数据集）；未向 `artifacts` 迁移任何文件。
- 仅只读借用 week10 的 tokenizer 做 token 计量：`F:\八斗AI学习\2026下半年正课\作业\artifacts\范智铭\week10\models\qwen3-embedding-0.6b\tokenizer.json`（不复制、不进仓库；不存在时 `measure_tokens.py` 退回字符数）。
- 本周 MANIFEST（说明「无外置产物」+ 只读借用）：[F:\八斗AI学习\2026下半年正课\作业\artifacts\范智铭\week11\MANIFEST.md](<F:/八斗AI学习/2026下半年正课/作业/artifacts/范智铭/week11/MANIFEST.md>)

---

## 9. 已知限制

1. **实时数据不是固定评测集**：四次抓取数字不同；模型单次输出有随机性（UI 运行 2,339 字符、第一次 CLI 3,599 字符、最终 CLI 3,787 字符）；所有对比均为**单次运行**，未做多次均值/置信区间；未做人工逐条事实核查或多评委打分，「结构合规」不等于「新闻写得最好」。12:32 版「来源与时效」还有一处补充检索条数自报笔误（见 §7.2）。
2. **可追溯率是文本级检查**：只验证回答中的 URL 是否出现在该次工具结果文本里（去跟踪参数后），不验证页面当前是否可访问、内容是否与摘要一致；文中数字/摘要与原文的一致性靠「只基于素材」的 prompt 约束 + 人工抽查（本次抽查 16 条标题/摘要均能在 digest 或 web_search 结果找到出处）。
3. **TPM 限流**：默认模型在当前账号 TPM 较低；一次完整运行（4 轮、含 8k 字符 digest）可能触发 429。已加 65 秒 × 最多 2 次重试；若仍失败会抛 `LLMError`（CLI 不保存半成品）。降低 `--per-category`、减少 `web_search` 或换更高配额模型可缓解；重试期间耗时明显增加（第一次成功运行 110.6 秒；`run_all.ps1` 全量运行 36.0 秒未触发）。
4. **新闻源会变**：RSS 端点随时可能改版/停更（人民网/新华网就是例子）；`stale/empty/error` 会被标出但不会自动换源；sources.json 需人工维护。Hacker News 等海外源偶发慢（四次抓取中 4.4–8.4 秒）。
5. **抓取未做正文抽取/事实核验**：摘要来自 RSS description/content（截 140 字），可能带媒体电头或编辑性措辞；脚本只做清洗与截断，不做纠错；标题党/摘要不完整时以原文链接为准。
6. **去重是标题级**：bigram Jaccard + 归一标题；同一事件不同标题可能漏合，或高相似不同事件误合并（阈值 0.62 可调，未做标注集评测）。
7. **技能只有 1 个**：规则触发词表覆盖常见说法，但长尾表达（如「来点资讯」「最近有啥新鲜事」）可能不命中；未命中时依赖模型看索引后主动 `load_skill`，本次 live 主路径未触发该分支（单测覆盖了 `load_skill` 路径；web-builder 的 mock 也验证了 tool 加载路径）。
8. **Web 会话在内存**：刷新/重启后历史丢失；无流式 token、无取消、无登录、无并发保护；每会话独立 Harness 但共享 `LLMClient`，多会话同时跑会叠加 TPM 压力；Web 模式不自动把简报写入 `outputs/news/`（仅 CLI `--news` / `--save-answer` 保存）。
9. **无长期记忆/跨天去重**：不记得昨天报过什么（课程「记忆系统」的长期记忆部分本周未做，见 §7.3）；每日简报不自动标「昨日已报」。
10. **`{today}` 在 Harness 初始化/每轮 `_render_base_system` 时计算**：长期运行的 Web 服务跨午夜后，下一轮会更新日期（因为每轮重算）；但技能脚本默认日期由子进程启动时算，跨午夜临界点可能差一天（显式传 `--date` 可避免）。
11. **cli 的 `--news` 默认文件名按当天**：同一天重跑会覆盖 `outputs/news/<date>.md` 与 `outputs/logs/live-daily-news-<date>.json`（不保留同一天多版本；需要多版本请用 `--save-answer`/`--trace-out` 指定路径）。
12. **Token 账本依赖外部 tokenizer 路径**：换机器若没有 week10 artifacts，只能退回字符数（脚本会标明 `exact: false`），不能跨口径比较。

---

## 10. 参考资料

- 上周实现：[week10 README](../week10/README.md)、[week10 TECHNICAL](../week10/TECHNICAL.md)（直接复用其 `harness/` 核心、`web_search`、Web 前端与 `server.py` 骨架）
- 课程 week11 材料：`第十一周 记忆系统/week11-记忆与技能`（技能三层渐进式披露、`skills/registry.py` 的 `triggers` 与 `when_to_use` 分离、规则优先 + 模型兜底）
- 火山方舟 Chat Completions 工具调用；DeepSeek Search API：<https://api-docs.deepseek.com/zh-cn/guides/search/>
- 参考源：中国新闻网 RSS、虎嗅、钛媒体、IT之家、爱范儿、Solidot、少数派、The Verge、Ars Technica、Hacker News（详见 `references/sources.md`）
