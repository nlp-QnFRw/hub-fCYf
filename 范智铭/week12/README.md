# Week12：给 Mini Harness 加「异步 Subagent 小队调度器」

> **一句话**：在 week11 的 Mini Harness 上把 Subagent 做成工具——`spawn_agent` 立即返回、主继续干别的；子代理在**独立 Harness + 独立线程 + 独立 LLMClient + 受限工具表**里跑自己的 ReAct，中间过程只写 `outbox/<agent_id>.jsonl`；主上下文只收五字段 `{id,status,summary,steps,elapsed_ms}`；支持并发上限 3 与排队、取消、`max_steps`/`timeout`、depth、完成通知注入、主停子不停。
>
> **边界**：官方作业要求「自己写 Harness、subagent 做成工具、独立 Harness 循环、结果作为工具返回、不阻塞主链路、只派发一层」；**V1–V7 是 AI 自拟拓展（非官方作业）**。加分项做了「主停子不停」「ToolGuardHook」「每子代理可指定 model」；**失败自动重试未做**。

- 讲解/自测：[WALKTHROUGH.md](WALKTHROUGH.md)　·　评测：[trace/test_report.json](trace/test_report.json)　·　Demo：[demo/demo-output.json](demo/demo-output.json)
- live：[trace](outputs/logs/live-subagents-20270101.json) / [回答](outputs/logs/live-subagents-20270101-answer.md)　·　底座：[TECHNICAL.md](TECHNICAL.md)（week11+banner）　·　一键：`.\run_all.ps1`（`-SkipLive` 约 16s）

---

## 1. 作业目标

### 1.1 官方作业与实现对照

老师原话：「做一个有派发 Subagent 能力的 Harness，可基于前几周改造」「subagent 本质是工具……执行逻辑相当于单独 Harness……返回作工具返回」「不阻塞主 Harness 正常链路……最后汇总」「只派发一轮……不允许再派发 Subagent」。**未明说**：截止、提交格式、语言/框架、是否必须真实 LLM、评分表、截图。

| 官方要求 | 本周实现 |
|---|---|
| 自己写 Harness、不用 DSH | week11 Mini Harness + 新增 `harness/subagents.py`、`subagent_tools.py`、`hooks.py`；不 import DSH |
| Subagent 是工具；独立 Harness、结果作工具返回 | 主 registry 注册 4 个编排工具、子工具表不含它们；`_build_child()` 新建 `Harness`（独立 `messages`/`ToolRegistry`/`LLMClient`/outbox 回调，`max_rounds=max_steps`）；主上下文只见五字段 result，中间事件只进 `outbox/<id>.jsonl` |
| 不阻塞主链路、最后汇总 | `spawn()` 登记+入队+起 daemon 线程即返回；主继续 ReAct；`wait_on_finish=True` 收尾等齐再汇总；`wait_for_subagents=False` 先返回、下次 run 收 |
| 只派发一层 | `max_depth=1`；子工具表无编排工具；`_build_child` 拒绝全部 4 个编排工具；`spawn` depth 校验；`denied_tools` **先于 registry 的硬闸门**（已注册同名也拒） |

**输入/输出**：自然语言任务（`--once`/`--subagent-demo`/评测脚本）→ 主代理汇总回答 + 可审计产物（trace、outbox、评测报告、demo 证据）。

### 1.2 AI 自拟拓展 V1–V7（非官方，自动评测）

| # | 通过线（自动测试） | 本周结果（`trace/test_report.json`） |
|---|---|---|
| V1 非阻塞 | spawn 立即返回 `running`（<100ms）；主在子结束前 ≥2 次普通工具调用 | **PASS**：S1 spawn 0–2ms、3 个 running；主 2 次 `echo` 早于子完成 |
| V2 并行 | 3 个 ~3s 子任务墙钟 <5s、≥2 个并行；串行 ~9s | **PASS**：S1 墙钟约 2.8–3.1s（典型 ~2.8s；高负载最新 3125ms）、峰值 3、串行基线和约 8.4–9.4s（8411–9384ms） |
| V3 隔离与交付 | 中间结果只写各自 outbox；主仅五字段 result | **PASS**：S2 marker 只在 outbox、主 `messages` 无 marker/工具名；result 恰 5 键 |
| V4 完成注入 | 下一轮注入通知+结果、主可继续 ReAct；只投递一次 | **PASS**：S2 `delivered` 恰 1 次、注入 1 次；重复 drain 空、重复 finalize 忽略、二次 run 不重注入 |
| V5 深度与预算 | 子 registry 无 `spawn_agent`、强行调用被拒；超预算返回 `exceeded`/`timeout` | **PASS**：S3 子工具表 `[sleep_tool, echo]`；强制调 spawn→`depth_exceeded`；0.35s→`timeout`；`max_steps=2`→`exceeded`；**timeout→cancelled 竞态已修+测试** |
| V6 并发上限与取消 | 最多 3 个活跃、其余排队；`cancel_agent` 只取消指定，其它继续且有回执 | **PASS**：S4 前 3 running 后 2 queued；004 取消后未启动；002 取消后其余 3 个 completed；5 通知各 1 次（**状态级并发：槽位 ≤3；真实在途可短暂超过 3，见 §9.6**） |
| V7 评测可复跑 | 一条命令跑 5 个固定场景（含超时/报错）输出 PASS/FAIL；不挂死主进程 | **PASS**：5/5 场景、7/7 验收点、53/53 checks、`verdict=PASS` |

**加分项**：主停子不停、Hook 入参校验、per-agent model/预算 **已做/机制已支持**（单测+demo；无真实模型对照）；失败自动重试 **未做**。

### 1.3 架构一图

```mermaid
flowchart LR
    U[用户/任务] --> H[主 Harness / ReAct]
    H --> R[主 ToolRegistry：web_search + 技能工具 + 4 编排工具]
    R --> M[SubagentManager：状态表/队列/收件箱/事件]
    M -->|状态级 ≤3 槽位| W[worker daemon 线程：独立子 Harness + 独立 LLMClient + 受限工具表]
    M --> Q[(queued FIFO)]
    W --> O[outbox/<agent_id>.jsonl：全部中间事件]
    M -->|完成通知：五字段 result| H
    H -->|下一轮作为 user 消息注入| L[主 LLM]
    W -. 超时 .-> T[Timer：置 timeout 终态 + cancel_event]
```

不变量：子代理对外只是一次工具调用+一条结果；`spawn` 不 join；终态不可逆、通知至多一次；`tool_call` 始终有配对 `tool` 消息（取消/超时只在整轮工具配对后的安全点生效）；并发上限是状态级口径。

### 1.4 分工声明

代码、测试、评测、demo 与文档由 **AI 编码代理（DeepSeek Harness）** 协助完成：lead 实现/集成并执行真实 LLM，docs 写文档；本人负责题目理解、取舍与验收（如实写明，不声称逐行手写）。

---

## 2. 环境

| 项目 | 说明 |
|---|---|
| 系统/Python | Windows；Python 3.12.7（`python -X utf8`）；`run_all.ps1` ASCII-only 兼容 PowerShell 5.1；依赖仅 `requests>=2.31.0`（[requirements.txt](requirements.txt)），Node 22 仅可选 `node --check` |
| 模型/搜索 | 方舟 `deepseek-v4-1-flash-1214-261214`；`web_search` 走 DeepSeek Search API（无 `DEEPSEEK_KEY` 则主/子少该工具） |
| Key 解析 | 方舟：`ARK_API_KEY`→完整 `HSYQ_KEY`→`ARKCLI_PLATFORM_API_KEY`→`~/.arkcli/.env`；搜索：`DEEPSEEK_KEY`/`DEEPSEEK_API_KEY`；不落盘不打印；live 实测 `ARKCLI_ENV`+`DEEPSEEK_KEY` |
| 硬件/随机性 | 纯 CPU、无 GPU、不训练无权重；mock 无随机性（仅墙钟抖动）；真实 LLM 采样随机、未固定 seed、单次运行 |
| 默认参数 | `max_depth=1`、`max_active=3`、`default_max_steps=6`（1..50）、`default_timeout=120s`（可被 spawn 覆盖，上限 3600s）；`SUBAGENT_*` 可用环境变量调 |

---

## 3. 目录结构

```text
week12/
├── README.md / WALKTHROUGH.md / TECHNICAL.md(week11+banner) / run_all.ps1 / requirements.txt / .env.example
├── config.py / runtime.py / main.py   # SUBAGENT_*、build_components(enable_subagents=...)、CLI（--with-subagents/--subagent-demo/--once/--trace-out）
├── server.py / web/          # week11 Web（保留；未接 subagent，§9）
├── harness/
│   ├── subagents.py          # ★ Manager/Record/五字段/队列/线程/Timer/outbox/收件箱/cancel/wait/shutdown 闸门
│   ├── subagent_tools.py     # ★ spawn_agent / wait_agent / cancel_agent / list_agents
│   ├── hooks.py              # ★ ToolGuardHook
│   ├── harness.py            # ★ 通知注入、wait_on_finish、denied_tools 硬闸门、tool_hook、last_stopped、安全点 check_abort、max_rounds 工具轮预算
│   └── tool.py events.py llm_client.py web_search.py urls.py skills.py skill_tools.py   # 底座/技能保留
├── scripts/eval_subagents.py # ★ V1–V7 固定 5 场景评测 → trace/test_report.json + trace/s1..s5 + outbox/v*
├── tests/test_subagents.py   # ★ 27 个新测试（22+2+3）；tests/ 共 160 个
├── demo/ · trace/ · outbox/ · outputs/logs/live-subagents-20270101*   # ★ demo（三城+主停子不停）、报告、子轨迹、真实 run
├── skills/daily_news/、scripts/ 其余、outputs/{news,logs,figures}  # week11 保留
```

---

## 4. 数据

- **无训练数据/模型权重**；评测与 demo 用脚本内嵌 mock 响应 + 假工具（`SleepTool`/`EchoTool`/`SecretNoteTool`/`FailingTool`/`ClassifyTool`），不联网。
- **live 数据是实时新闻**：2027-01-01 经 `web_search` 检索三城最近三天新闻；持续更新，**同一天重跑也不同**，本文只引用 2027-01-01 12:32–12:33 那次。
- **仓库内小产物**（均 <20MB 红线）：`trace/` 约 142KB、`outbox/` 约 660KB（最大 live outbox 约 249KB）、`demo/` 约 20KB、live trace 约 148KB + answer 8KB。格式：trace=JSON 事件数组；outbox=JSONL（`{ts,agent_id,type,data}`）；report/demo=JSON。
- **大数据/外置 artifacts**：本周无权重/大数据/超 20MB 文件，未迁移任何东西；`artifacts/范智铭/week12/` 未使用（§8.2）。

---

## 5. 复现

```powershell
cd F:\八斗AI学习\2026下半年正课\作业\hub-fCYf\范智铭\week12
pip install -r requirements.txt

.\run_all.ps1 -SkipLive   # 离线：160 单测 + JS 语法 + eval + demo；exit 0，约 16s
.\run_all.ps1             # 全量：再加 [4/4] live 三城（约 30s+；需 Key）
# 执行策略阻止脚本时：Set-ExecutionPolicy -Scope Process Bypass
```

`run_all.ps1`：`[1/4]` unittest（160）→ `[2/4]` `node --check` → `[3/4]` eval+demo → `[4/4]`（`-SkipLive` 跳过）live；`--subagent-demo` 隐含 `--with-subagents` 并用内置三城 query；live 按当天日期命名、重跑覆盖。**口径**：`[4/4]` live 本次未在整脚本里重跑，记录的是等价的 `--with-subagents --once` 单独运行；`-SkipLive` 已实测 exit 0（约 16s）。

```powershell
python -X utf8 -m unittest discover -s tests -v          # 160 个，约 8–10s
python -X utf8 scripts\eval_subagents.py                   # 5 场景，约 5.3s；退出码 0=全过
python -X utf8 demo\demo_subagents.py                      # 约 1–2s
python -X utf8 main.py --with-subagents --once "请同时派 3 个子代理，分别调研北京、上海、广州最近三天的新闻……最后汇总三地结果。" `
  --trace-out outputs\logs\live-subagents-20270101.json --save-answer outputs\logs\live-subagents-20270101-answer.md
# 便捷入口：--subagent-demo 隐含 --with-subagents 并用内置同一 query（run_all.ps1 的 [4/4] 用它；接线经离线 mock 验证，未单独再跑 live）
```

耗时：单测 8–10s；eval 约 5.3s（5.3–5.6s）；demo 1–2s；`run_all -SkipLive` 16s；live 约 30s（实测 29.7s，受网络/模型/搜索影响）。

---

## 6. 结果

> 口径：离线 = mock LLM+假工具、5 个固定场景、重复 2–3 次均 PASS；计时有毫秒级抖动，下表标「某次」或范围，**以 `trace/test_report.json` 最新一次为准，未做多次均值/置信区间**。live 为**单次**演示、新闻实时，不作稳定 PASS/FAIL 判据。

### 6.1 自动化测试

`python -X utf8 -m unittest discover -s tests -v` → **Ran 160 tests / OK (skipped=2)**，约 9s（8–10s；lead 9.1s、docs 8.973s）；`run_all.ps1 -SkipLive` **exit 0**。2 个 skip 为 week11 原有 symlink 安全测试。

新增 [tests/test_subagents.py](tests/test_subagents.py) **27 个**：`SubagentManagerTests` 22（原 19 + shutdown / timeout 竞态 / max_rounds）、`RuntimeSubagentWiringTests` 2、`HarnessAbortHistoryTests` 3（安全点+配对+denied 硬闸门）；week11 原有 133 个保留通过。

### 6.2 V1–V7 固定场景评测

`python -X utf8 scripts/eval_subagents.py` → **5/5 场景、7/7 验收点、53/53 checks、`verdict=PASS`**，总时长约 **5.3–5.6s**（典型 ~5.3s；高负载可达 ~5.6s；以 `trace/test_report.json` 为准），退出码 0。产物：`trace/test_report.json` + `trace/s1..s5_*.json` + `outbox/v*`。

| 场景 | 关键实测（某次；以报告为准） |
|---|---|
| **S1** 非阻塞+并行（V1/V2） | 3 个 `sleep 2.8s` 任务：spawn 0–2ms 均 running；主在子完成前 `echo A/B`；峰值 3（状态级）；墙钟约 **2.8–3.1s**、串行基线和约 **8.4–9.4s**；通知第 5 轮注入 |
| **S2** 隔离+注入/幂等（V3/V4） | marker 只在子 outbox、主 `messages` 无；result 恰 5 键、steps=2；主 1 条完成通知；`delivered`=1；重复 drain 空、重复 finalize 忽略、二次 run 不重注入 |
| **S3** 深度与预算（V5/V7） | 子工具表仅 `[sleep_tool, echo]`；强制调 spawn→`depth_exceeded`；`spawn(depth=1)` 被拒；timeout elapsed≈353–363ms；`max_steps=2`→`exceeded`；3 条投递 |
| **S4** 并发上限与取消（V6） | 5 个 1.2s 任务：3 running、2 queued；**先 cancel 004(queued) 再 cancel 002(running)** → 004 未启动（无 outbox）、005 补位；事件重放峰值 3（**状态级**）；1/3/5 completed、2/4 cancelled；5 通知各 1 次；墙钟约 1.2s |
| **S5** 容错+Hook（V7+加分） | `failing_tool` 异常转 tool 错误后子继续 completed；子 LLM 崩溃→`failed` 且照常投递；Hook 子 D 被拦（未执行）、B 放行→completed；墙钟 0–16ms；3 通知各 1 次 |

评测层容错：每场景独立 daemon 线程 + `join(25s)`，超时/异常记 FAIL 并继续；**初版真实失败**：12:29:59 报告 4/5 场景、6/7 验收点 FAIL（S4 取消顺序，§7.2），修正后复跑 PASS。

### 6.3 最小 Demo

`python -X utf8 demo/demo_subagents.py` → **DEMO PASS**，证据 [demo/demo-output.json](demo/demo-output.json)（`all_passed=true`；重跑时间戳会变）。① 三城：墙钟约 0.6s（某次 594ms、重跑 610ms），子 elapsed 604/603/603ms，marker 只在 outbox，`delivered_events=3`；② 主停子不停：首 run `wait_for_subagents=False` **0.0ms** 返回、子仍 running，wait 后 completed，第二次 run 收通知并汇总（`injected=1`、`delivered=1`、`bonus_passed=true`）。

### 6.4 真实 LLM 运行（单次，2027-01-01 12:32:33–12:33:02）

本次 live 实跑命令是 `main.py --with-subagents --once "<三城 query>"`（见 §5）；`--subagent-demo` 是内置同一 query 的便捷入口，接线经离线 mock 验证、**未单独再跑 live**。模型 `deepseek-v4-1-flash-1214-261214`，Key 来源 `ARKCLI_ENV` + `DEEPSEEK_KEY`。

| 项 | 实测 |
|---|---|
| 总耗时/轮次/工具 | 约 **29.7s**；4 轮；6 次工具 = 3×`spawn_agent` + 2×`web_search`（第 2 轮，**主在子结束前自己查了全国背景**）+ 1×`wait_agent(timeout=120)` |
| 子代理 | 3 个均 completed；模型给的 `max_steps=6, timeout=90`；北京 steps=2/9,445ms、上海 3/8,526ms、广州 3/9,600ms |
| 通知/回答 | 3 条 `delivered`，第 4 轮一次注入 3 条；最终回答 **4,314 字符**（三地要点+来源链接，标注个别条目时间差）；主附全国背景 |
| 轨迹 | 主 trace **36 条事件**；`outbox/live-20270101-123233-agent-00{1,2,3}.jsonl`（10/14/14 行，约 149/227/249KB）；`skills=[]` |

真实时序也复现了非阻塞；但为**单次观测**，不计入 V1–V7 PASS/FAIL。

### 6.5 与串行基线对比与口径

- **S1**：串行等价（3 个子 elapsed 之和）约 **8.4–9.4s**（8411–9384ms），并行墙钟约 **2.8–3.1s**（典型 ~2.8s；高负载最新 3125ms）→ 约 3×；阈值 <5s；固定 mock、未多次均值。**真实 LLM 三城未测串行基线，不宣称真实加速比**。
- **口径**：160 测试（新增 27、原有 133）；5 个自建固定场景、53 checks、7/7 PASS（复跑 5.3–5.6s）；live 单次仅作可用性证据；不训练、无公开基准。

---

## 7. 结论与失败分析

### 7.1 结论

1. 官方要求全部落地（自己的 Harness、subagent 是工具、独立上下文/循环、结果作工具返回且主只见五字段、spawn 不阻塞、子不能再派发）；V1–V7 是可复跑评测（5 场景/53 checks），初版抓到真实 S4 失败，修正后 PASS。
2. 隔离与幂等经得起对照：S2 marker 只在 outbox、`delivered` 至多一次、重复 drain/finalize 不重注入；V6 证明只取消目标、排队者不误启动。
3. 真实模型能按工具描述工作：主动派发 3 子、等待时自己搜索、`wait_agent`、第 4 轮消费通知写出 4,314 字符带来源汇总；`run_all.ps1` 一条命令收口测试/eval/demo（可选 live）。

### 7.2 失败与踩坑（真实发生过）

- **S4 取消顺序**：先 cancel running 的 002 会立刻释放槽位、队首 004 起跑 → `V6_cancelled_queued_agent4_never_started=false`（初版 4/5 场景、6/7 验收点 FAIL）；改为**先 cancel 排队 004 再 cancel 运行 002**，004 从未启动，复跑 PASS。
- **快速子代理时序竞争（S2/S5）**：主 spawn 后立刻收尾时，通知可能在第 2/3 轮注入 → 主脚本 spawn 后加一轮 `echo('main-progress')`，通知稳定在收尾前注入。
- **取消检查位置 / 历史配对**：每工具前检查会留下无配对 `tool` 消息 → `check_abort` 移到整轮工具配对后；`_build_child` 改查 4 个编排工具；`denied_tools` 变硬闸门；代价是多工具轮取消延迟生效。
- **timeout 状态 vs 线程退出**：0.35s 超时、elapsed≈358ms，而 `sleep 1.2s` 的旧线程更晚退出（协作式取消，§9.6）；timeout 被 worker 抢标 cancelled 的竞态已修（§7.3）。

### 7.3 独立验证与修复（verifier）

独立验证者（verifier）在**临时目录**做了 **12 组**压力测试（**未入库**）；结论：**V1–V7 无硬 FAIL**，修复 5 项并补单测（全量 133→160、新增 23→27）：① **shutdown 启动 queued / cancel=False 晾住 queued** → `_shutting_down` 拒新派发 + `_halt_dispatch`（仅 cancel=True）禁补位、`cancel=False` 既有队列排空（`test_shutdown_never_starts_queued_agents`）；② **timeout 误标 cancelled** → `_on_timeout` 直接 finalize timeout、不提前 set cancel_event（`test_timeout_not_mislabeled_as_cancelled_when_worker_reaches_safe_point`）；③ **max_rounds 计入等待轮** → 只数工具轮、fallback `rounds=last_rounds`（`test_waiting_for_subagents_does_not_consume_tool_round_budget`）；④ **denied_tools 仅未注册生效** → 先于 registry 的硬闸门（`test_denied_tools_is_a_hard_gate_even_for_registered_tool`）；⑤ **timeout NaN/±inf 未拒** → `math.isfinite`→`invalid_budget`，2.9→2 截断接受（`test_spawn_validation_and_depth_rejection` 扩展）。

**剩余边界**：状态级并发（槽位/事件峰值 ≤ `max_active=3`）成立；真实在途线程/工具可短暂超过 3、取消后副作用仍可能完成（§9.6）。S1 时间线断言已加强为真实顺序（仍 53 checks）。

### 7.4 未做/未尝试

未做/未入库：失败自动重试、真实模型对照、Web 接 subagent、跨进程持久化、子代理间通信/多级递归、token 预算、仓库内压测脚本（12 组压测只在临时目录；影响见 §9）。

---

## 8. 产物位置

### 8.1 仓库内（全部进 git，均小文件）

| 产物 | 路径 |
|---|---|
| 核心代码 | [harness/subagents.py](harness/subagents.py)、[subagent_tools.py](harness/subagent_tools.py)、[hooks.py](harness/hooks.py)、[harness.py](harness/harness.py)、[runtime.py](runtime.py)、[main.py](main.py)、[config.py](config.py)、[run_all.ps1](run_all.ps1) |
| 测试/评测 | [tests/test_subagents.py](tests/test_subagents.py)（27 个，总计 160）、[scripts/eval_subagents.py](scripts/eval_subagents.py)、[trace/test_report.json](trace/test_report.json)、`trace/s1..s5_*.json` |
| 子轨迹/Demo | `outbox/v1-/v3-/v5-/v6-/v7-agent-*.jsonl`、`demo-cities-*`、`demo-stop-*`、`live-20270101-123233-agent-00{1,2,3}.jsonl`；[demo/demo_subagents.py](demo/demo_subagents.py)、[demo/demo-output.json](demo/demo-output.json) |
| 真实运行 | [live-subagents-20270101.json](outputs/logs/live-subagents-20270101.json)、[live-subagents-20270101-answer.md](outputs/logs/live-subagents-20270101-answer.md) |
| week11 保留 | `skills/daily_news/`、`web/`、`server.py`、`scripts/` 其余、`outputs/` |

体积：新增最大 live outbox 约 249KB；`trace/` 142KB、`outbox/` 660KB、`demo/` 20KB，均远低于 20MB/50MB 红线；无权重。**提交状态**：只改 `范智铭/week12/`，未 commit/push，提交由本人按课程流程完成。

### 8.2 仓库外 artifacts

本周无需外置大产物（无权重/大数据/超 20MB），未向 artifacts 迁移、无需 MANIFEST；`artifacts/范智铭/week12/` 未使用。仅 week11 只读借用 week10 tokenizer，不参与 week12。

---

## 9. 已知限制

1. **未做失败自动重试**（加分项）：失败/超时/超步/取消直接作为终态通知主模型，由主决定是否重新 spawn；manager 不重试/退避。
2. **自动评测不含真实 Token**：V1–V7 由 mock 验证调度语义，不证明真实模型每次都会 spawn/汇总；live 单次、无多次统计/成本核算；5 个自建固定场景、阈值按本机调，无公开基准/置信区间；**仓库内未收录压测脚本**（verifier 临时目录 12 组）；超时线程 daemon 不可强杀。
3. **新闻实时不可复现**：2027-01-01 实时搜索结果，换天/重跑会变；准确性依赖模型与搜索源，未独立核查；本次 `skills=[]`。
4. **Web 未接 subagent**：`server.py` 仍 `build_components(model)`（不启用 subagents），前端无 `subagent.*` 卡片；多会话 manager 隔离未设计；能力通过 CLI/eval/demo 展示。
5. **仅进程内持久**：records/队列/收件箱/delivered 在内存，重启即丢（outbox 在但不会重放）。「主停子不停」只在**同进程、主 run 停而 manager/子线程存活**时成立；进程退出 daemon 线程即终止。
6. **状态级并发 ≠ 真实在途；协作式取消/超时不能强杀线程、只在安全点生效**：槽位与事件峰值 ≤ `max_active=3` 是**状态级**口径；旧 worker 可能仍在 LLM HTTP（默认 120s）或长工具（技能脚本 180s > 子默认 120s）里收尾，而槽位已释放、新代理补位，**真实在途线程/工具可短暂超过 3，取消后副作用仍可能完成**。取消只在每轮开始/LLM 返回后/**整轮工具配对后**检查（多工具轮先跑完再停）；状态可能早于线程退出（0.35s 超时、elapsed≈353–363ms，sleep 1.2s 线程更晚退出）。`shutdown(cancel=True)` 不启动 queued；`cancel=False` 只关新派发、既有队列排空。
7. **等待策略与预算**：默认 `SUBAGENT_WAIT_ON_FINISH=True`（主想收尾但仍有活跃/未投递子代理时等齐，下一轮注入后汇总）；`wait_for_subagents=False` 先返回、下次 run 收。`max_rounds` **只数带工具调用的轮次**，等待后的收尾/汇总轮不占预算；fallback `rounds=last_rounds`。`subagent_wait_timeout` 到期仍有活跃会继续等待/再问直到子代理终态（受其 timeout 约束）；仅构造参数可设，设很小（如 0.02s 而子代理 0.45s）会多次收尾重试，建议默认 `None`。`wait_agent(timeout)` 超时只停等、不取消。
8. **无 token 预算/限流；模型对照未做**：`max_steps`=工具轮预算（子 Harness `max_rounds`；`steps` 统计实际 LLM 轮数）、`timeout`=墙钟，不限 token/费用；只靠 `max_active=3` 控并发，无 TPM/RPM 退避（仅原有 429 重试）；`spawn_agent(model,...)` 已支持并单测透传，但 live 全用默认模型，无模型对照。
9. **继承口径**：子代理无主对话历史、无技能索引/自动加载（子 Harness 不传 `skill_registry`），但 registry 复用 `web_search`+技能三工具（同一只读 `SkillRegistry`）；本 Mini Harness 不读/不注入 AGENTS.md；task 必须自包含。
10. **结构与产物**：单主+单层（`max_depth=1`），子代理间不通信/不协商，不做对等 Multi-agent；outbox 每 agent 一个 JSONL，每条事件打开/追加/关闭（首条 w、后续 a）、未 fsync、不轮转不清理；`TECHNICAL.md` 仍是 week11 底座文档（有 week12 banner）。

---

## 10. 设计取舍复盘（约 300 字）

为上下文隔离，每个子代理新建独立 Harness 与 messages，工具表排除 4 个编排工具，`_build_child` 拒绝误装、`denied_tools` 是先于 registry 的硬闸门；主上下文只拿五字段 result，中间事件只写 `outbox/<id>.jsonl`——对应「执行返回要作为一个工具返回」。为通知注入，结果放 manager 收件箱，主 Harness 每轮开头 drain 并作为 user 消息注入，`delivered` 标记 + 幂等 finalize 保证至多一次——对应「最后再把 subagent 发回来的结果汇总」。为深度限制，`max_depth=1`、子工具表缺失、`_build_child` 拒绝、`denied_tools` 硬闸门四道防线——对应「Subagent 就不允许再派发 Subagent」。为并发安全，用 RLock+Condition 管状态/队列/槽位，终态先到者赢，`shutdown(cancel=True)` 不启动 queued（`cancel=False` 仅关新派发、队列排空）；超时用 daemon Timer + 协作式 `cancel_event`，`_on_timeout` 直接 finalize timeout 避免误标，取消检查放在整轮工具配对后的安全点——宁可晚一点停也不留下残缺的 tool_call/tool 序列。

---

**参考**：官方作业原话 `F:\八斗AI学习\dsh课程记录\课堂笔记\作业与高阶拓展-20261227-下午.md`；[WALKTHROUGH.md](WALKTHROUGH.md)；[week11 README](../week11/README.md)。
