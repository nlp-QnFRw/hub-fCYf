# TECHNICAL · Week11：为 Mini Harness 加装 Skill 渐进式披露，并用 daily_news 技能跑通每日新闻

> 配套 [README.md](README.md)。本文记录技术方案、事件契约、接口、评测口径与踩坑，给想复现/改代码的人看。

> **week12 说明**：本文件是 week11 底座（Mini Harness + Skill 渐进式披露 + daily_news）的技术文档，保留备查；week11 的 133 个测试与技能功能在 week12 仍保留并通过。week12 新增的**异步 Subagent 小队调度器、ToolGuardHook、V1–V7 评测、真实 LLM 三城演示**见 [README.md](README.md) 与 [WALKTHROUGH.md](WALKTHROUGH.md)；本文中的「本周」指 week11。

## 1. 范围与取舍

本周把 week10 的 Mini Harness 拿来做底座，做三件事：

1. **技能层**：`harness/skills.py`（注册表：索引/匹配/加载/安全读文件/脚本解析）+ `harness/skill_tools.py`（`load_skill`、`read_skill_file`、`run_skill_script`）。
2. **Agent Loop 接线**：`harness/harness.py` 在每轮调模型前做「索引常驻 → 命中自动注入正文 → `skill.*` 事件」；未命中时模型可调 `load_skill` 按需加载。
3. **一个真实技能**：`skills/daily_news/`（`SKILL.md` + `references/` + `scripts/fetch_news.py` + `scripts/sources.json`），以及真实 CLI/Web 运行、基线对照与评测。

**原样复用 week10（未改动）**：`harness/events.py`、`harness/tool.py`、`harness/urls.py`、`harness/web_search.py`、`web` 的 Markdown 渲染/轮询/XSS 转义逻辑、`server.py` 的 HTTP 会话骨架。
**复用但改动**：`harness/llm_client.py`（仅加 429 重试）、`harness/harness.py`（技能接线 + `{today}`）、`config.py`（路径/提示词）、`runtime.py`、`main.py`、`server.py`、`web/*`、`scripts/ui_smoke.mjs`、`tests/test_harness.py`、`tests/test_runtime.py`、`tests/test_server.py`、`tests/test_llm_client.py`。
**未沿用 week10**：`harness/knowledge_search.py`、`knowledge_base/`、`tests/test_knowledge_search.py`、`harness/demo.py`、`--demo`、`PROJECT-MAP.md`/`worklog`（按 2026-12-22 用户约定不写 worklog）。

**为什么去掉知识库与 demo**：本周主题是技能 + 每日新闻；`knowledge_search` 需要 torch/transformers 与 1.66 GB 本地模型，保留只会让依赖、启动和测试都变重。真实运行是本周核心证据，离线单测用 `ScriptedLLM` + 临时技能/离线 RSS fixture 即可，不需要 demo LLM。`--no-skill` 作为真实基线开关保留。

## 2. 架构与请求生命周期

```text
CLI: python main.py --news                     Web: 浏览器 -> POST /api/sessions/{id}/messages
        |                                                   |
        v                                                   v
runtime.build_components(enable_skills=True)      ChatSession 后台线程
  LLMClient(Ark)                                  -> Harness.run(text, emit=EventLog)
  ToolRegistry: web_search, load_skill, read_skill_file, run_skill_script
  SkillRegistry(skills/)
        |
        v
Harness.run(user_input):
  1. _render_base_system(): 替换 {today} + 追加 index_block()  [常驻，~105 tokens]
  2. emit skill.index {count, names, chars, index}
  3. hits = registry.match(user_input)    [规则：触发词子串，score=命中数]
     emit skill.match {query, hits}
  4. for hit in hits[:skill_auto_load_max]:
        body = registry.load(hit.name)
        emit skill.load {name, source:"rule", chars, path, body, matched}
  5. system = base + index + 本轮命中的【技能正文：name】
     _apply_system(system)   # 重写 messages[0]，保留历史
  6. loop round=1..max_rounds:
        emit llm.request {round, message_count, tools, model, skills, system_chars, skill_index_chars}
        resp = llm.chat(messages, tools=registry.get_schemas())
        emit llm.response {...}
        for call in resp.tool_calls:
            emit tool.call {round,id,name,arguments}
            result = registry.get(name).execute(args, ToolContext)
            emit tool.result {round,id,name,ok,content,metadata,error}
            if name == "load_skill" and ok: emit skill.load {source:"tool", ...}
            messages.append(tool message)
        if no tool_calls: emit assistant.message {content, rounds, tool_calls, skills}; return
        else continue
  7. 到达 max_rounds: 返回 fallback（也带 skills 字段）
```

**关键不变量（保持 week10）**
- 每个 `assistant.tool_call` 都跟一条同 `tool_call_id` 的 `tool` 消息；
- 工具失败/参数解析失败/未注册工具/技能脚本非零退出都转为「工具错误结果」回填给模型，不炸循环；
- 最多 `max_rounds` 轮（默认 10）；每步写事件。

**本周新增/变化的不变量**
- `messages[0]` 的 system 每轮由 `base + index + auto_loaded bodies` 重新生成；上一轮自动注入的正文不会残留在下一轮（多轮、reset 都有测试）。
- 自动加载正文只来自 `registry.load(name)`；索引只含 `name/description/when_to_use`；triggers 不进索引。
- `skill.load(source="tool")` 只由 `load_skill` 工具成功事件触发；其他工具不冒充技能加载。
- `run.completed` / `assistant.message` 带 `skills: [loaded names]`，便于 UI/评测核对。
- `enable_skills=False`（`--no-skill`）时不创建 `SkillRegistry`、不注册技能三工具、不注入索引、不发 `skill.*` 事件；`Harness` 行为退回 week10（除 system prompt 仍替换 `{today}`）。

## 3. 技能注册表 `harness/skills.py`

### 3.1 SKILL.md frontmatter

```yaml
---
name: daily_news                  # 必须 ^[a-z][a-z0-9_]{2,40}$；缺省用目录名
description: ...                   # 进索引（一句话）
when_to_use: ...                   # 进索引（给模型看的人话）
triggers: 每日新闻,新闻简报,...      # 只给规则用；中文/英文逗号、顿号、分号切分
version: 2
---
正文…
```

- 兼容 `\r\n` / `\r`、UTF-8 BOM、值两侧引号、键大小写、YAML 行内/块列表 triggers；缺省 version="1"。
- 坏目录（缺 SKILL.md / 无 frontmatter / 非法 name / 重名）只跳过自己并写 `registry.warnings`；隐藏目录（`.` 开头）静默忽略。
- `list_skills()` 每次调用重新扫描 `skills/`（1 个技能成本可忽略）；新增技能热生效。

### 3.2 API

| 方法 | 返回 / 说明 |
|---|---|
| `SkillRegistry(skills_dir=None)` | 默认 `week11/skills`（`Path(__file__).resolve().parent.parent / "skills"`） |
| `list_skills() -> list[Skill]` | 按 name 排序；`Skill(name, description, when_to_use, triggers: tuple[str,...], version, body, path)` |
| `names() / get(name)` | `get` 不存在返回 None |
| `index_block() -> str` | 标题行 `【可用技能】…` + 每行 `- name：description｜何时用：when_to_use`；无技能返回 `""` |
| `index_stats()` | `{count, names, chars}` |
| `match(question, *, threshold=1)` | `[{"name","score","matched":[...]}]`；英文大小写不敏感；score=命中触发词数；按 (-score, name) 排；threshold<=0 按 1 |
| `load(name)` | 正文 strip；不存在返回 `""`（不抛） |
| `list_files(name)` | `references/` 与 `scripts/` 下文件（posix 相对路径，排序）；跳过 `__pycache__`/隐藏文件/`.pyc` |
| `read_file(name, relative_path, *, max_bytes=200_000)` | 仅 `references/` 或 `scripts/` 下文本；拒绝绝对路径/盘符/UNC/`..`/`:`/越界 symlink/junction；UTF-8 errors="replace"；超大/不存在抛 `SkillError` |
| `resolve_script(name, script)` | 仅 `scripts/` 下 `.py`；容忍 `scripts/` 前缀与 `\`；resolve 后再查 `.py` 与包含关系；抛 `SkillError` |
| `Skill.to_public_dict()` | `{name, description, when_to_use, triggers:[...], version, chars, path:"skills/<name>/SKILL.md"}`（**不含正文**，给事件/UI） |

### 3.3 安全边界（为什么 `run_skill_script` 不是「任意命令执行」）

- 只有 `skills/<name>/scripts/` 下、`.py` 结尾、resolve 后仍在 scripts 目录内的普通文件可执行；`../`、绝对路径、盘符、UNC、`references/`、非 `.py`、逃逸 symlink/junction 全部拒绝。
- 启动命令是 `[sys.executable, "-X", "utf8", str(path), *args]`，`shell=False`；`args` 必须是 `list[str]`（不是 shell 字符串）；`cwd` = week11 项目根（`registry.skills_dir.parent` 或显式 `project_root`）；timeout 默认 180s；环境补 `PYTHONUTF8=1`、`PYTHONIOENCODING=utf-8`。
- stdout > 28,000 字符截断保留开头并标注总长；非零退出/超时抛 `SkillScriptError`，消息带退出码 + stderr 尾部（≤1200 字）+ stdout 尾部（≤600 字）。
- `SkillRegistry.read_file` 同样做过路径/链接/大小检查；`SKILL.md` 本身只能经 `load_skill` 读正文。

### 3.4 三个工具 schema（给模型看）

| 工具 | 参数 | 用途 | 说明 |
|---|---|---|---|
| `load_skill` | `name`（string，enum=当前技能） | 第二层 | 索引命中但正文未注入、或用户明确看技能时用；返回正文 + 技能目录清单；`metadata` 带 `skill/body_chars/body/files/path` |
| `read_skill_file` | `name`, `path`（如 `references/briefing-format.md`） | 第三层 | 只读 references/scripts 文本；返回 `【技能文件：name/path】` + 原文 |
| `run_skill_script` | `name`, `script`（如 `fetch_news.py`）, `args`（list[str]，可省） | 第三层 | 跑技能脚本；返回 stdout（截断）；`metadata` 带 exit_code/duration_ms/stdout_chars/truncated |

**工具 schema 的 token 成本**：4 个工具合计 765 tokens（Qwen3 tokenizer；JSON 紧凑序列化，见 `outputs/logs/token-budget.md`）。`load_skill` 的 enum 是动态 property；`run_skill_script.description` 显示实际 timeout。

## 4. Agent Loop 的事件契约（给前端/评测）

一次带技能的 run：

| 顺序 | 事件 | 关键 data |
|---|---|---|
| 1 | `user.message` | `content` |
| 2 | `run.started` | `message, model, mode, tools, web_search:false, key_source, skills:[public...], skill_index_chars` |
| 3 | `skill.index` | `count, names, chars, index`（每 run 必发） |
| 4 | `skill.match` | `query, hits:[{name,score,matched}]`（可为 `[]`） |
| 5 | `skill.load` | `name, source:"rule", chars, path, body, matched`（在 `llm.request` 前） |
| 6 | `llm.request` | `round, message_count, tools, model, web_search, skills:[已加载], system_chars, skill_index_chars` |
| 7 | `llm.response` | `round, content, tool_calls, finish_reason, usage, annotations, web_search_count` |
| 8+ | `tool.call` / `tool.result`（可多组） | 原有字段；`run_skill_script` 的 metadata 有 `exit_code/duration_ms/stdout_chars/truncated`；`load_skill` 后有追加的 `skill.load {source:"tool", chars, path}` |
| 末 | `assistant.message` | `content, rounds, tool_calls, skills` |
| 末尾 | （Web）`run.completed` | `answer, elapsed_ms, rounds, tool_calls, skills`；出错则 `run.error` |

- 未命中时：`skill.index → skill.match(hits=[]) → llm.request …`；若模型调 `load_skill`：在 `tool.result` 后追加 `skill.load(source="tool")`，下一轮 `llm.request.skills` 包含它。
- 无 registry（`--no-skill`）时：不产生任何 `skill.*` 事件，`llm.request.skills=[]`。

## 5. `LLMClient` 429 重试

```python
LLMClient(..., max_retries_429=2, rate_limit_wait_seconds=65.0, sleep=time.sleep)
```

- 响应 `status_code == 429` 且还有重试次数：`wait = Retry-After`（若可解析）否则 `rate_limit_wait_seconds`，Clamp 到 `[1, 120]` 秒；`sleep(wait)` 后**原样重发同一请求**（同一 payload / messages / tools）。
- 轮次与历史不丢：429 是限流不是请求错；重发不会重复执行工具（工具结果已在 messages 里）。
- 重试耗尽仍 429 → 原有 `LLMError("Chat Completions 返回 HTTP 429: …")`。
- `last_retry_waits` 记录实际等待；单测注入 `sleep=lambda …` 不真睡。
- 实测：CLI 第一次 12:11 在第 2 轮 429 失败（未加重试前的旧代码）；加重试后第二次 12:12 运行 110.6 秒成功（等待约 65 秒）。`run_all.ps1` 全量运行（12:32）36.0 秒成功（未触发）。UI 冒烟 32.9 秒（未触发）。基线 35.2 秒（未触发）。

> 更一般地：如果之后要压成本，可给 Harness 加 token 预算/历史压缩（week11 记忆系统主题），本项目未做。

## 6. 每日新闻抓取 `skills/daily_news/scripts/fetch_news.py`

### 6.1 数据流

```text
sources.json (16)
   -> fetch_all: ThreadPoolExecutor(max_workers=min(8, n)) + requests.get(timeout=12, UA)
       每个源 -> FetchResult(source, raw, http_status, error, elapsed_ms)
   -> analyze_source: parse_feed -> normalize_items -> (items, report)
       parse_feed: ElementTree；RSS <item> / Atom <entry>；CDATA、命名空间、HTML
       parse_published: RFC2822 -> ISO8601 -> 10/13位时间戳；无时区按 +08:00；转 +08:00
       normalize_items: clean_text -> 缺标题/链接 bad_fields；无时间 bad_time；窗口 [start,end) 外丢弃
                       item = {id: n+sha1(norm_title)[:12], title, url, source_id, source_name,
                               category, published_at, summary, also_from, weight, selected, lang}
       report: status ok/empty/stale/error; items_total/in_window/bad_time/bad_fields/latest/error/elapsed_ms
   -> dedupe_items(threshold=0.62, source_rank): 按 (weight desc, published_at asc, 源顺序, id) 排序主条候选
       归一标题完全相同或 bigram Jaccard>=0.62 归簇；链式重复也并；主条无摘要借重复摘要
   -> select_items(per_category=8): 按栏目顺序；组内 (-weight, -published_at, id)；每栏 top N selected=True
   -> build_stats + payload {target_date, weekday, timezone, utc_offset, window_start, window_end,
                             generated_at, stats, sources, items}
   -> fit_digest_budget(max 18000): 摘要 140 -> 100 -> 70 -> 逐条减候选（先减最多栏目末尾）；写 payload["digest"]
   -> write_json: 校验必填键 + round-trip + tmp + os.replace 原子写
   -> stdout digest（--format json 时输出 JSON）；落盘路径提示走 stderr
```

### 6.2 退出码与失败语义

| 退出码 | 条件 | 行为 |
|---:|---|---|
| 0 | 至少 1 源成功且窗口内 ≥1 条 | 写 JSON + 输出 digest；stderr 写落盘路径 |
| 2 | 全部源失败；或 sources 配置/参数/未知 `--source` 错误 | 打印原因 + 各源状态；**不写/不覆盖 `--out`**；`--format json` 时 stdout 输出合法错误 JSON |
| 3 | 有源成功，但窗口内 0 条（日期不对/源全陈旧） | 打印「无可用新闻」+ 各源状态（陈旧源列最新时间）；**不写/不覆盖 `--out`** |
| 1 | 写 JSON 失败 | 打印错误；不输出半截文件 |

### 6.3 源与权重（`sources.json`）

- 16 个源，全部公开 RSS；字段 `id/name/url/category/weight/lang`；`category` 必须是 `CATEGORY_ORDER` 之一，否则 `load_sources` 直接报配置错误。
- 权重只影响组内排序与去重主条，不代表可信度评分。
- 实测（12:07 / 12:12 / 12:14 / 12:32 四次）：16/16 成功；原始 529–537 → 窗口内 336–345 → 去重后 303–312 → 40 候选；digest 7,990–8,374 字符；耗时约 4–10 秒（HN 4.4–8.4 秒）。
- 已排除与原因见 `references/sources.md`（人民网/新华网/新浪陈旧；36氪 HTML；BBC/FT/NYT 超时；联合早报/澎湃/界面/一财/财联社/央视 404/HTML；德国之声 RST；格隆汇/极客公园 403）。

### 6.4 digest 预算（`fit_digest_budget`）

- 预算 18,000 字符（模型上下文友好；小于 `run_skill_script` 28,000 截断上限）。
- 先试摘要上限 140 → 100 → 70；仍超则从「当前入选最多栏目」末尾逐条去掉候选（并列先砍靠后栏目），同步 `selected` 与 `stats.selected`；末尾 `篇幅说明` 注明。
- 本次 16 源 40 候选 8k 字符，远低于预算，未触发压缩；单测验证了触发路径。

## 7. Web 服务与前端

### 7.1 API（沿用 week10 + 技能字段）

- `GET /api/health`：`ok, mode, model, tools, skills:[public], skill_index_chars, api_key_configured, key_source, web_search_enabled:false, search_key_source, warnings, ready`
- `POST /api/sessions`：同上技能字段 + `session_id, events:[], running:false`
- `GET /api/sessions/{id}?after=N`：`snapshot` 含 `running, active_run_id, last_error, updated_at, mode, model, tools, skills, skill_index_chars, web_search_enabled, key_source, search_key_source, events`
- `POST /api/sessions/{id}/messages` `{message}` → 202 `{session_id, run_id, running:true}`；`run` 在后台线程；`run.completed` / `run.error` 结尾。
- **注意**：POST 先读请求体再判会话是否存在/是否 ready。原因：Windows 上未读完 body 就回 404，客户端（urllib）偶发 `WinError 10053` 而不是 404；`test_unknown_session_is_404` 实测抓到过，修复后稳定。
- `create_http_server(host, port, *, model=None, spec=None)`：`spec` 可注入假 LLM/临时技能用于测试（`mode="live"`、`api_key_configured=True`）。

### 7.2 前端新增渲染（`web/app.js`）

| 事件 | DOM / 呈现 |
|---|---|
| `skill.index` | `.step.skill-index`；标题「技能索引 · 常驻」；meta `N 个技能 · X 字`；技能 chips；`<details open>` 索引原文 |
| `skill.match` | `.step.skill-match`；标题「技能命中 · 规则匹配」；meta `N 个技能命中` / `未命中触发词`；`.skill-hits > .skill-hit`（name、score、`.trigger-chip` 触发词）；未命中提示由模型按索引决定是否 `load_skill` |
| `skill.load` | `.step.skill-load`；标题「加载技能 · name」；meta `规则命中 · 自动注入 · N 字` / `模型调用 load_skill · N 字`；命中触发词；`details.raw` 显示正文（若有 `body`） |
| `llm.request` | 原 chips + `.chip.skill-chip`（已加载技能）+ `.chip.meta-chip`（system N 字） |
| `run.completed` | foot 增加 `技能 daily_news` |

- 侧栏：`#skillName`（`daily_news · 索引 178 字`）、`#skillCard/#skillList`（名称、版本、描述、when_to_use、触发词 chips）、legend 加「技能索引 / 加载」；空状态与示例改为每日新闻，第一个示例必须为「今天有什么新闻？」（`ui_smoke.mjs` 校验并默认点击）。
- 原 Markdown 渲染、XSS 转义（escapeHtml / safeUrl）、250ms 增量轮询、`localStorage` 会话恢复保持。
- `ui_smoke.mjs`：Edge/Chrome headless + CDP，默认点第一个 `.example`；等 run done/error（240s）、状态空闲、`.step>=4`；断言 `.step.skill-index/.skill-match/.step.skill-load` 各 ≥1、侧栏非未加载、answer ≥200 字；截图前自动拉高视口至完整内容（≤9000px）。实测 15 steps、3 技能卡、answer 2339 字、1440×8777。

### 7.3 会话并发与 TPM

- 每会话独立 `Harness` 历史与 `EventLog`；共享同一 `LLMClient`；同一会话上一条未完成再发会 409。
- 多会话同时运行会叠加 TPM；429 重试在共享 client 上按请求等待，能恢复但会拖慢。

## 8. 评测方法

### 8.1 触发词回归（`scripts/eval_triggers.py`）

- 24 条人工构造：12 正例（含 5 个 UI 示例、早报、新闻速览、今日要闻、昨天…、AI 新闻、科技新闻）+ 12 负例（天气、快排、Transformer、会议纪要、起标题、推荐书、请假邮件、数学题、爬山、翻译、股市、SQL）。
- 指标：`match(q)` 是否把 `daily_news` 返回；Accuracy / Precision / Recall。
- 结果 24/24 = 100%；规则确定性、单次。**不是公开基准**；只证明词表覆盖这些说法，长尾未测。

### 8.2 Token 账本（`scripts/measure_tokens.py`）

- 用 `tokenizers.Tokenizer.from_file(week10 artifacts 的 qwen3-embedding-0.6b/tokenizer.json)`，`encode(text, add_special_tokens=False)` 精确计数；与 week10 的 Qwen3 tokenizer 同源。
- 固定开销 = system prompt（471 字符；把 `{today}` 替换为 2026-12-24）280 + 4 个工具 schema JSON（紧凑）765 + 索引 178 字符/105 = 1,150 tokens。
- 命中 = 固定 + 正文 1,782 = 2,932 tokens；反事实全常驻 = 固定 + 正文 + 3 份 references 4,839 = 7,771 tokens。
- 脚本源码（12,521 tokens）与 sources.json 只执行不读入，不计入；若按「全部静态内容都塞进 prompt」则远不止。
- 限制：tokenizer 与真实方舟模型分词器不完全同源（同 Qwen3 家族），作为口径一致的相对比较；API 实际 prompt tokens 以 usage 为准（本次未逐轮打印）。

### 8.3 简报结构与可追溯（`scripts/check_briefing.py`）

- 输入：带技能 `outputs/news/2026-12-24.md` + trace；基线 `outputs/logs/baseline-no-skill-2026-12-24.md` + trace。
- 确定性规则：
  - **栏目覆盖**：`##` 标题里是否含 5 个规定栏目关键字（`## 一、国内要闻` 记国内要闻；`## 国际要闻` 不算「国际动态」）。
  - **编号条目**：`### N. 标题` 或 `**N. 标题**`；块=到下一个标题/`---`；**完整引用**=块内匹配 `[来源 · HH:MM](url)`。
  - **可追溯率**：回答去重 URL 是否出现在该次 trace 的所有 `tool.result` 文本（digest + web_search 结果）中；比较前去 `utm_* / spm / scm / wfr / spss / vt / f / from ...` 跟踪参数与 fragment，保留 `id` 等语义参数。**不加归一前**：带技能 94%、基线 70%（差在 ifanr `utm_campaign`、搜狐 `scm/spm`、百度 `wfr/for` 等被引用时删了），归一后两组均 100%——这是口径假差异，不是编造。
- 结果（带技能采用 12:32 `run_all.ps1` 的最终产物）：带技能 5/5 栏目、16 条、16/16 完整引用、3,787 字符；基线 1/5 栏目、13 编号条目、0/13 完整引用、7,694 字符；可追溯率均 100%；轮次 4 vs 3，工具 4（1 脚本 + 1 `read_skill_file` + 2 web_search）vs 4（全 web_search）；耗时 36.0 vs 34.2 秒。
- **设计成对**：同一问题、同一模型、各 1 次；仅 `--no-skill` 不同（技能工具/索引/正文全关，只留 web_search）。不控制新闻抓取时点（12:32 vs 12:15），实时数据，所以只比较结构与流程，不做「哪组新闻更准」的统计断言。
- 带技能 12:32 版「来源与时效」有一处自报笔误（把补充检索写成「国际动态、财经商业各有 2 条」，实际各 1 条）；正文 2 条「补充检索」标注与 trace 里 2 次 web_search 一致；保留原文并记入 README 失败分析。
- 未做：人工事实核查、多评委盲评、多次重复均值/置信区间。

### 8.4 Web 冒烟（`scripts/ui_smoke.mjs`）

见 [outputs/logs/ui-smoke-verification.md](outputs/logs/ui-smoke-verification.md)；真实服务 + 真实模型 + 真实抓取，无 mock；用 Edge headless CDP；断言技能卡/完成状态/回答长度并截图。

## 9. 测试策略

- 总数 **133**（2 skip：symlink 权限；junction 逃逸测试替代通过）。
- **完全离线**：所有 `tests/*` 不访问网络；模型调用用 `ScriptedLLM` 或 `DemoLLM`（server 测试）；RSS 用内联 fixture；技能脚本用临时目录的 `echo_skill.py` / `fetch_news.py`（离线只测纯函数与 mock `fetch_all`）。
- `tests/test_daily_news.py` 用 `importlib` 加载 `fetch_news.py`（脚本不是包）；因此可能生成 `skills/.../__pycache__`；`.gitignore` 忽略、`list_files` 跳过。提交前清理。
- 真实网络路径不在 `unittest` 里：由 `main.py --news`、`ui_smoke.mjs`、`fetch_news.py --date` 等手工/脚本验证；`outputs/logs/*` 存档。
- `tests/test_llm_client.py` 新增 429 重试/unittest 用 `sleep` 注入避免 65s 真等。

## 10. 关键工程决策与坑

| 问题 | 决策/根因 | 结果 |
|---|---|---|
| 索引常驻 vs 全量注入技能 | 索引只放 name/description/when_to_use（105 tokens）；正文命中才进（1,782） | 命中省 62.3%，未命中省 85.2% |
| 规则命中自动注入 vs 模型 `load_skill` | 本周只有 1 个技能、触发词可枚举：规则优先零成本可解释；同时保留 `load_skill` 兜底 | 真实运行走规则；单测覆盖 tool 路径；mock 冒烟覆盖 tool 路径 |
| 触发词与 when_to_use 混用 | 整句 when_to_use 做子串永远不命中（老师踩过） | 独立 `triggers` 行；eval 24/24 |
| 系统提示每轮重写 | 命中正文只在本轮 system；下一轮重算，避免永久占窗口 | 多轮/reset 测试验证旧正文不残留 |
| 模型调用不存在的工具/坏 JSON | 沿用 week10：工具错误回填不炸循环 | 测试覆盖 |
| 技能脚本是否给 bash | 不给通用 shell；只允许 `run_skill_script` 白名单 .py；args 数组 | 可审计、无注入面；跨平台（sys.executable） |
| `os.walk(followlinks=False)` 在 Windows 仍进 junction | 真实坑（harness-builder 发现）：`list_files` 能列出 junction 外文件名 | 显式剪枝 symlink/junction/越界目录；junction 逃逸测试实际通过 |
| `SkillScriptError` 是 RuntimeError 不是 ValueError | 工具失败由 Harness `except Exception` 捕获为工具错误 | 无问题；调用方注意 |
| `__pycache__` 被 `list_files` 列出 | 测试 import 脚本生成 .pyc | 跳过 `__pycache__`/隐藏/`.pyc`；.gitignore 忽略 |
| 429 TPM | 第 2 轮 8k 字符 digest 使 1 分钟累计 prompt 超过限流 | LLMClient 等待重试；成功；文档提示可减 `--per-category` |
| RSS 200 但旧闻 | 端点停更 | stale 判定 + 排除清单 |
| 跨频道重复 | 中新网互转 | 归一标题 + bigram Jaccard 去重 + also_from |
| 模型编号不连续 | 每栏从 1 重新编号 | 规则放宽为每栏从 1 或全文连续均可；不返工 |
| 12:32 版自报补充检索条数错误 | 「来源与时效」写国际/财经各 2 条（实际各 1、共 2）；模型自检未与 trace 对账 | 保留原文并在 README 失败表记录；可在 SKILL.md 自检增加「自报条数 = 正文标注数」并由 harness 校验 |
| 12:12 版跨栏目归类（民营企业→财经商业） | 编辑取舍，来源仍真实；12:32 版放回国内要闻 | 接受并在 README 说明 |
| 基线 URL 跟踪参数差异 | 引用时删了 `utm_campaign/scm/spm/wfr` | 归一后比；两组 100% |
| 未读 body 回 404 导致 WinError 10053 | `test_unknown_session_is_404` 偶发连接中止 | POST 先 `_read_json()` 再判会话；稳定 |
| 截图 8777px 太高 | 页面完整展示 digest/正文 | smoke 自动拉高；另裁顶部 2500 预览；原文保留折叠 |
| 大截图/大日志进 git | 1.56MB 截图、187KB 基线 trace、219KB raw JSON | 均远低于 20MB 单文件/50MB 周；无需 artifacts（MANIFEST 已说明） |

## 11. 后续可做

- 记忆：`outputs/news/` 归档 + 跨天去重（「昨天已报」）；偏好（关注领域）常驻或长期记忆；本周未做。
- 评测：多次运行取均值、人工盲评、事实一致性核对（claims vs source）；把 24 条触发集扩到长尾/对抗例。
- 成本：动态 `--per-category`（如 6/8）、digest 去重压缩、缓存抓取结果（同一日期只抓一次）、429 退避策略（Retry-After 窗口）。
- 多技能：索引会随技能数增长；`skill_auto_load_max` 已有上限；多命中时可加模型选技能（本周 1 个技能不需要）。
- Web：保存每次 UI 运行 trace；流式；会话持久化。
- 抓取：正文抽取（trafilatura 等）替代 RSS 摘要；源健康检查脚本（stale 预警）。
