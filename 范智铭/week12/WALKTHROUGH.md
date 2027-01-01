# WALKTHROUGH · Week12：异步 Subagent 小队调度器（Subagent Orchestrator）

> 配套 [README.md](README.md)（作业口径与最终结果）与 [TECHNICAL.md](TECHNICAL.md)（week11 技术底稿，含 week12 banner；week12 新增接口以代码和本文为准）。
> 本文面向「要交作业 / 复习 / 想改这份代码」的人：先看题目地图，再按 Step 0…N 一步步读实现。
> 每一步统一写清五件事：**目标 → 做了什么（文件与函数）→ 知识点 → 易错点 → 怎么验证**。

---

## 0. 一分钟版

- **官方作业**：在自己写的 Harness 里，把 **Subagent 做成一个工具**——子代理有自己独立的 Harness 循环与上下文，最终结果作为工具结果返回给主 Harness；派发**不阻塞**主 Harness 的正常链路；子代理**不能再派发子代理**（只派发一层即可）。
- **本周实现**（week11 Mini Harness 之上扩展）：`spawn_agent` 立即返回；**状态层面**最多 3 个子代理活跃（running/queued 槽位 ≤3）、其余排队（timeout/cancel 是协作式的，真实在途线程可短暂超过 3，见 Step 4/5）；每个子代理跑在**独立 Harness + 独立线程 + 独立 LLMClient + 受限工具表**里；中间轨迹只写 `outbox/<agent_id>.jsonl`；主上下文只收到固定五字段 `{id, status, summary, steps, elapsed_ms}`；支持 `cancel_agent`、`timeout`、`max_steps`、depth 限制、完成通知注入、主停子不停、`shutdown` 闸门、`denied_tools` 硬闸门。
- **AI 自拟拓展 V1–V7 不是老师布置的作业**：本周把它做成可复跑的自动评测（`scripts/eval_subagents.py`，5 个固定场景，输出 `trace/test_report.json`），另用真实 LLM 跑 `python main.py --with-subagents` 做端到端演示；真实 LLM 不计入确定性 PASS/FAIL。
- **一句话设计原则**：子代理对外**只是一次工具调用 + 一条最终结果**；中间执行过程进 outbox，不回主上下文。

---

## 1. 题目地图：官方作业 vs AI 自拟拓展 V1–V7

### 1.1 老师原话（官方作业）

来源：`F:\八斗AI学习\dsh课程记录\课堂笔记\作业与高阶拓展-20261227-下午.md`（回环录音转写 16:30:42–16:32:17，同音字已按课件术语校正）。

| 时间 | 原话要点 | 落地含义 |
|---|---|---|
| 16:30:42–16:30:57 | 「今天作业就是我要让大家自己尝试**做一个有派发 Subagent 能力的 Harness**，可以基于前面几周的 Harness 做改造」 | 必须是自己写的 Harness（不直接用 DSH），可以在前几周自己的 Harness 上改；本周底座是 week11 Mini Harness |
| 16:31:01–16:31:54 | 「subagent 本质是个工具……它的执行逻辑相当于是一个单独的 Harness……代码层面可以给你的主 Harness 是一样的；但是它的执行返回要作为一个工具返回……返回给你主 Harness 的结果；同时这个过程要不阻塞你主 Harness 的正常链路……主 Harness 是可以干别的的，可以继续调别的工具，然后最后再把这个 subagent 发回来的结果汇总」 | ① 对主模型来说 subagent 是一个普通工具；② 子代理有独立 Harness 循环；③ 子过程不整段并回主上下文，只回最终结果；④ 派发非阻塞；⑤ 之后汇总结果 |
| 16:31:59–16:32:17 | 「不用 DeepSeek Harness，自己写一套能派发 Subagent 的这个 Harness……你可以就是只派发一轮那种，就是 Subagent 就不允许再派发 Subagent，你可以试一下做这个控制」 | 不 import/调用 DSH；深度控制可以简化为「只派发一层」——但要有控制，不能靠模型自觉 |

### 1.2 官方要求拆解（只列原话支持的）

| # | 官方要求 | 本周实现 | 在哪看 |
|---|---|---|---|
| 1 | 自己实现一套 Harness，不直接用 DeepSeek Harness | week11 Mini Harness + week12 新增 `harness/subagents.py`、`harness/subagent_tools.py`、`harness/hooks.py`，不 import DSH | `harness/` |
| 2 | 把 Subagent 做成一个工具 | 主代理注册 `spawn_agent` / `wait_agent` / `cancel_agent` / `list_agents` 四个标准 function tool | `harness/subagent_tools.py`、`runtime.py` |
| 3 | 子代理执行逻辑 = 单独的 Harness，有独立上下文与工具循环 | `SubagentManager._build_child()` 为每个子代理新建 `Harness` 实例，独立 `messages`、独立 `ToolRegistry`、独立 `LLMClient`、独立 outbox 事件回调 | `harness/subagents.py`、`runtime.py` |
| 4 | 子代理最终结果作为工具返回给主 Harness，不把子过程整段并进主上下文 | 主上下文只收五字段 `{id,status,summary,steps,elapsed_ms}`（完成通知 / 工具结果）；子中间事件只进 `outbox/<agent_id>.jsonl` | `harness/harness.py` 的 `format_subagent_notifications`；`harness/subagents.py` 的 `_result_payload`、`drain_notifications` |
| 5 | 不阻塞主链路：主继续干别的、调别的工具，最后汇总 | `spawn()` 只登记 + 入队 + 起后台线程后立即返回；主在子完成前可继续 ReAct；默认主收尾时再等齐并汇总 | `SubagentManager.spawn`、`Harness.run` 的 `wait_on_finish` 分支 |
| 6 | 深度控制：先做「只派发一轮」 | 默认 `max_depth=1`；子代理工具表不含编排工具；`_build_child()` 拒绝全部 4 个编排工具；`denied_tools` 是先于 registry 的硬闸门（已注册同名也拒）；`spawn()` 再做 depth 校验 | `config.SUBAGENT_MAX_DEPTH`、`SubagentManager.DEFAULT_DENIED_TOOLS`、`spawn`、`_build_child`、`Harness.run` |
| 7 | README 写清启动方式、依赖、最少一次可重放演示 | `README.md`（9 节结构 + 复盘）+ 本文 Step 11 的命令 + `demo/` + `scripts/eval_subagents.py` + `run_all.ps1` | `README.md`、`WALKTHROUGH.md`、`demo/`、`run_all.ps1` |

### 1.3 老师没有明说的

以下都**不是**官方要求，不要冒充：截止时间、提交格式/仓库、编程语言/框架、是否必须真实 LLM、评分表、是否必须交运行截图。

所以本文的写法是：官方要求单独成表（§1.2）；V1–V7 明确标注「AI 自拟、非官方作业」（§1.4）；真实 LLM 演示只当端到端可用性证据，不当作官方验收标准。

### 1.4 AI 自拟拓展 V1–V7（不是官方作业）

> 性质：AI 自拟、非官方作业，仅作能力进阶；不需要向老师当成布置的作业提交。建议在官方作业可运行后再做。可用 mock LLM / 假工具做确定性调度测试，不要求为测试烧真实 Token。

挑战一句话：把「能派一个、不阻塞」升级为一个小型 **Agent Orchestrator**——并发管理 3 个子代理、控制深度与预算、接收完成通知、支持取消与超时、只把最终结果注入主上下文、全程可审计。

| # | 场景 | 通过线（可自动测试） | 需要证据 | 本周结果 |
|---|---|---|---|---|
| V1 | 非阻塞 | `spawn_agent(task)` 立即返回 `agent_id/status=running`（如 <100ms）；主 Harness 在子代理结束前完成 ≥2 次普通工具调用 | 时间戳轨迹：spawn → 主工具 A → 主工具 B → 子完成通知 | **PASS**：S1 spawn 返回延迟 `0–2ms`（某次 `0/1/0`）、3 个均 `running`；主 2 次 `echo` 都早于最早子完成 |
| V2 | 并行 | 3 个各耗时约 3s 的 mock 子任务同时跑，总墙钟 <5s（显式需要至少 2 个同时处于 running）；串行基线约 9s | 墙钟计时 + 启动/结束时间线 | **PASS**：S1 墙钟约 `2.8–3.1s`（典型 ~2.8s；高负载最新 `3125ms`；3 个 ~2.8s 子任务并行，`max_simultaneous_running=3`（状态级）；串行基线和 `8411–9384ms`） |
| V3 | 隔离与交付 | 子代理中间工具结果只写各自 `outbox/agent_id.jsonl`；主上下文仅收到结构化最终结果五字段，不含中间 transcript | 主会话 transcript 与子轨迹文件对照 | **PASS**：S2 内部 marker 只出现在 `outbox/v3-agent-001.jsonl`，主 `messages` 不含 marker/`fetch_secret_note`；result 键恰为五字段 |
| V4 | 完成注入 | Harness 在下一轮把「完成通知 + 最终结果」作为新输入交给主 Agent；主 Agent 可继续 ReAct；结果只投递一次（幂等，不重复触发） | 事件日志中每个 agent 恰有一次 `delivered`；重复通知被去重 | **PASS**：S2 注入 1 次（`delivered_events=1`），第二次 drain 为空、重复 finalize 被忽略、第二次 run 不重注入；S1 也验证每个 agent delivered 恰一次 |
| V5 | 深度与预算 | 子代理 tool registry 不含 `spawn_agent`；若强行调用被运行时拒绝并返回结构化错误。每子代理有 `max_steps` 与 `timeout`，超出返回 `timeout/exceeded` 而非静默丢失 | 试图 depth+1 的日志、超时/超步测试日志 | **PASS**：S3 子工具表 `[sleep_tool, echo]` 无编排工具；强调 `spawn_agent` → `depth_exceeded`；`timeout=0.35s` → `timeout`（约 353–363ms，某次 353ms）；`max_steps=2` → `exceeded`；**timeout→cancelled 竞态窗口已修并有确定性测试** |
| V6 | 并发上限与取消 | 同时最多 3 个活跃，其余排队；`cancel_agent(id)` 只取消指定子代理，其它继续；取消后主 Harness 收到明确状态 | 队列状态记录、取消前后状态表、其它 agent 仍完成的日志 | **PASS**：S4 前 3 个 `running`、后 2 个 `queued`；**状态级并发（running/queued 槽位 ≤3；真实在途可短暂超过 3，见 Step 4/5 与 README §9.6）**，事件时间线峰值 3；004 排队时被取消、从未启动；002 被取消后其余 001/003/005 `completed`；5 条通知各一次；墙钟约 `1.2s`（某次 1219ms，最新约 1203–1218ms） |
| V7 | 评测可复跑 | 一条命令跑 5 个固定场景（含 1 个故意超时 / 1 个工具报错），输出 PASS/FAIL 汇总；崩溃或异常不挂死主进程 | `trace/test_report.json`、README 重跑命令 | **PASS**：S1–S5 5/5 场景全跑完（53/53 checks）；S5 工具报错→子继续 completed、LLM 崩溃→failed、主进程不挂；报告 `verdict=PASS`、`duration_ms` 约 5.3–5.6s（典型 ~5.3s；最近一次约 5.28s） |

**加分但非必须**（原文）：模拟「主 Agent 被停止」——子代理继续运行并将结果留在收件箱，恢复主会话后能收到完成通知；给每个 agent 分配不同模型/预算；用一条 hook 在执行工具前校验入参并记录非法调用；失败重试一次并把失败原因写回主上下文。

本周对加分项的取舍见 §16（Step 12 局限与未做项），不要默认「全做了」。

**常见失分点**（原文，也是本文的易错点主线）：

1. `spawn_agent` 内直接 `join()` / 同步阻塞到结束，只是把单线程改名叫 Subagent；
2. 子代理完成后把整段 mid transcript 塞回主上下文，破坏隔离；
3. 只隐藏工具但未做运行时拒绝，或 depth 判断形成无限递归；
4. 完成结果被后续通知多次注入，主 Agent 重复执行副作用；
5. 取消主线程时把后台 worker 一起清掉，或相反无法单独停止子任务而无状态回执。

### 1.5 读法：先保官方，再看拓展

官方作业的最小闭环是：**spawn 不阻塞 → 子代理自己跑完 → 结果回到主 → 主汇总 → 子不能再生子**。
V1–V7 是在这个闭环上加强：并发上限、取消、超时/超步预算、可观测、可复跑评测。复习时如果时间有限，优先记住 Step 2、3、7、8（隔离、非阻塞、幂等投递、主停子不停），它们同时支撑官方要求和失分点。

---

## 2. 概念打底：Subagent 与 Multi-agent 不是一回事

### 2.1 一张表

| 维度 | Subagent（子代理） | Multi-agent（多代理系统） |
|---|---|---|
| 拓扑 | 单主 + N 个下属子代理（本周固定 1 层） | 多个 Agent 平级或分层（planner / executor / reviewer 等），可形成网络 |
| 决策权 | 主 Agent 是唯一编排者与汇总者；子 Agent 只完成被指派的任务 | 多个 Agent 都有自主决策权，可能需要协商、投票、转交 |
| 上下文 | 每个子代理有独立 messages；主上下文只收最终 result，收不到子代理的中间步骤 | 各自独立上下文，或共享黑板/消息总线/全局状态；上下文共享程度由设计决定 |
| 通信 | 单向回主：工具结果 + 完成通知；子代理之间不直接通信 | 常常需要 Agent 间通信协议、任务队列、共享记忆、冲突合并规则 |
| 失败影响 | 子代理失败/超时/被取消只影响它自己的 result，主可继续并如实汇总 | 失败可能传播到协作链路，需要全局重试/仲裁/降级策略 |
| 实现复杂度 | 较低：一个调度器 + 子 Harness + 线程/队列 + 收件箱 | 高：角色分工、协议、全局预算、调度与一致性问题都不少 |
| 典型用途 | 把上下文密集、彼此独立、可并行的子任务外包出去（如分别调研三座城市） | 复杂任务的协作式求解（规划-执行-审查、多专家会诊、对抗辩论等） |

### 2.2 本作业在哪一格

- 最小官方作业 = **一个主 Harness + 一个可派发的 subagent 工具**，属于 Subagent 模式，还谈不上「多代理系统」。
- 本周的 V1–V7 扩展 = **单主的异步 Subagent 小队调度器**：有并发上限、队列、取消、超时、预算、收件箱、审计。仍然不是完整 Multi-agent：子代理之间不通信、不协商、不共享黑板，只有主 Agent 汇总；子代理被禁止再派发。
- 为什么不做对等 Multi-agent：老师原话只要求「主派发子、只派发一层」；单主结构能让「上下文隔离、通知注入、深度限制、并发安全」四个难点各自清晰，评测也更确定。

### 2.3 「Subagent 本质是工具」的三个推论

1. **模型视角**：对主 LLM 来说，`spawn_agent` 就是 `tools` 数组里的一个 function schema；调用、参数解析、错误回填、事件记录，与其他工具完全同构。所以模型能按 ReAct 自然使用，不需要特殊的「多代理协议」。
2. **边界视角**：工具调用天然有输入/输出边界。工具的输出就是子代理交给主上下文的全部内容——这从机制上保证了「子过程不整段进主上下文」，不靠 prompt 约束。
3. **实现视角**：既然是一个工具，就能被 `ToolRegistry`、`ToolResult`、`tool.result` 事件、`denied_tools`、`tool_hook` 这些已有机制统一管理；异常也可以按「工具失败」回填给模型，而不是炸循环。

### 2.4 四个关键词：异步、隔离、预算、可观测

| 关键词 | 含义 | 对应实现 |
|---|---|---|
| 异步（非阻塞） | 派发立即返回；主链路继续跑；完成结果后到 | 后台 daemon 线程 + 队列 + 收件箱；`spawn` 不 join |
| 隔离 | 子代理有独立上下文、独立工具表、独立轨迹文件；主只见五字段结果 | `_build_child`、受限 `tool_factory`、`outbox/<id>.jsonl`、`format_subagent_notifications` |
| 预算/边界 | 深度、步数、时间、并发槽位、取消都有硬上限且可回执 | `max_depth`、`max_steps`、`timeout` Timer、`max_active`、`cancel_agent` |
| 可观测/幂等 | 每一步有事件/轨迹可查；终态不可逆；通知只投递一次 | `EventLog`、`manager.events`、outbox JSONL、`finalize` 幂等、`delivered` 标记 |

---

## 3. 架构总览

### 3.1 组件图

```mermaid
flowchart LR
    U[用户] --> H[主 Harness<br/>Harness.run]
    H --> L[主 LLM]
    H --> R[主 ToolRegistry<br/>普通工具 + 4 个编排工具]
    R --> T[spawn / wait / cancel / list]
    T --> M[SubagentManager<br/>状态表 + 队列 + 收件箱 + 事件]
    M --> W1[worker 线程 1<br/>子 Harness]
    M --> W2[worker 线程 2<br/>子 Harness]
    M --> W3[worker 线程 3<br/>子 Harness]
    M --> Q[(queued 队列)]
    W1 --> O1[outbox/agent-001.jsonl]
    W2 --> O2[outbox/agent-002.jsonl]
    W3 --> O3[outbox/agent-003.jsonl]
    M -- 完成通知（五字段 result） --> H
    H -- 作为 user 消息注入下一轮 --> L
```

- **主代理**：`Harness`（`harness/harness.py`）。新增 `subagent_manager`、`wait_for_subagents`、`denied_tools`、`tool_hook`、`last_stopped`。
- **调度器**：`SubagentManager`（`harness/subagents.py`）。所有并发状态与生命周期都在这里：`spawn` / `_dispatch_locked` / `_run_agent` / `_on_timeout` / `finalize` / `drain_notifications` / `wait` / `wait_all` / `cancel_agent` / `shutdown`。
- **编排工具**：`harness/subagent_tools.py` 的 `SpawnAgentTool` / `WaitAgentTool` / `CancelAgentTool` / `ListAgentsTool`，只注册给主代理；`register_subagent_tools()` 一次性装配。
- **子代理**：每个 running 子代理 = 一个 `Harness` 实例 + 一个 daemon worker 线程 + 一个 daemon Timer（超时）+ 一个 outbox 文件。子 Harness 由 `_build_child()` 用 `llm_factory(model)`、`tool_factory(depth)`、`system_prompt`、`max_rounds=max_steps`、`denied_tools`、`tool_hook` 构造。
- **装配**：`runtime.build_components(enable_subagents=True)` 先快照「不含编排工具」的基础工具，再用 `_child_registry_factory` 给子代理发这些工具；`_child_llm_factory` 给每个子代理新建 `LLMClient`（可用 `model` 覆盖）。`main.py --with-subagents` 打开它。
- **Hook**：`harness/hooks.py` 的 `ToolGuardHook` 是确定性入参校验；通过 `Harness(tool_hook=...)` 在执行工具前调用，被拦下时回结构化错误并记 `hook.blocked`。

### 3.2 一次典型 run 的时序（派发 3 个子代理并汇总）

```mermaid
sequenceDiagram
    participant U as 用户
    participant H as 主 Harness
    participant M as SubagentManager
    participant W as 子代理 worker
    U->>H: run(question, wait_for_subagents=True)
    H->>M: drain_notifications()（空）
    H->>H: round1: llm.chat
    H->>M: tool spawn_agent(task A/B/C)
    M->>W: 起线程 + Timer，立即返回 agent_id/status=running
    H->>H: tool.result（立即返回，本轮结束）
    H->>H: round2: llm.chat → 主继续调普通工具 A、B
    W->>W: 子 Harness 跑自己的 ReAct；事件写 outbox/<id>.jsonl
    H->>H: tool.result A / B（时间戳早于子完成）
    W->>M: finalize(completed, summary=最终答案, steps, elapsed_ms)
    M->>H: 事件 subagent.completed（经绑定的事件 sink）
    H->>H: roundN: 模型返回无 tool_calls 的收尾答案
    H->>M: has_active()/has_undelivered()？是 → wait_all()
    H->>M: roundN+1 开始前 drain_notifications() → 五字段 result
    H->>H: 把「完成通知」作为 user 消息注入，再调模型
    H->>U: 汇总所有子代理结果的最终回答
```

注意两个容易混淆的「等」：
- `spawn` 里**不等**（工具立即返回）；
- 主代理想收尾时若还有子代理在跑，`Harness.run` 的 `wait_on_finish` 分支会挂起当前收尾、`wait_all()`，再进入下一轮带着通知让主模型汇总。这是 run 级汇总，不是把 spawn 变成同步调用。`wait_for_subagents=False` 则直接返回当前答案，结果留到下次 run 收件箱注入。

### 3.3 子代理状态机

```mermaid
stateDiagram-v2
    [*] --> queued: spawn() 登记并入队
    queued --> running: _dispatch_locked() 有空槽
    queued --> cancelled: cancel_agent() 直接终态
    running --> completed: 子 Harness 正常返回且未 last_stopped
    running --> exceeded: 子 Harness 达到 max_steps（last_stopped=True）
    running --> timeout: Timer 到点（_on_timeout）或 RunTimeout
    running --> cancelled: cancel_agent() / RunCancelled
    running --> failed: 子 Harness 或调度层抛异常
    completed --> [*]
    exceeded --> [*]
    timeout --> [*]
    cancelled --> [*]
    failed --> [*]
```

- 终态集合：`TERMINAL_STATUSES = {completed, failed, timeout, exceeded, cancelled}`；活跃集合：`ACTIVE_STATUSES = {queued, running}`。
- **终态不可逆**：`finalize()` 一旦写入终态，后续 worker/Timer/上层再调用只会得到 `subagent.duplicate_ignored`，不会改写状态、不会重复入收件箱。
- 进入终态时写五字段 `result`，然后才（或同时）释放槽位、唤醒等待者、发终态事件。

### 3.4 文件 / 事件 / 工具速查

| 类别 | 名字 | 说明 |
|---|---|---|
| 新模块 | `harness/subagents.py` | `SubagentManager`、`SubagentRecord`、`_result_payload`、`TERMINAL_STATUSES`、`ACTIVE_STATUSES`、`DEFAULT_DENIED_TOOLS` |
| 新模块 | `harness/subagent_tools.py` | `SpawnAgentTool`、`WaitAgentTool`、`CancelAgentTool`、`ListAgentsTool`、`register_subagent_tools` |
| 新模块 | `harness/hooks.py` | `ToolGuardHook`（入参枚举校验） |
| 改造 | `harness/harness.py` | `Harness` 新增 `subagent_manager` / `subagent_wait_on_finish` / `subagent_wait_timeout` / `denied_tools` / `tool_hook` / `last_stopped`；新增 `RunCancelled` / `RunTimeout` / `format_subagent_notifications` |
| 改造 | `runtime.py` / `config.py` / `main.py` | `enable_subagents`、`--with-subagents`、`SUBAGENT_*` 配置、`OUTBOX_DIR` |
| 编排工具 | `spawn_agent` / `wait_agent` / `cancel_agent` / `list_agents` | 只注册到主代理；子代理拿不到 |
| 调度事件 | `subagent.spawned` / `subagent.started` / `subagent.rejected` / `subagent.completed` / `subagent.failed` / `subagent.timeout` / `subagent.exceeded` / `subagent.cancelled` / `subagent.duplicate_ignored` / `subagent.delivered` / `subagent.injected` / `subagent.wait` | `subagent.*` 走主事件日志；`subagent.child.start` / `subagent.child.orphaned` 只写 outbox |
| 拒绝/钩子事件 | `tool.denied` / `hook.blocked` | 被运行时拒绝 / 被 hook 拦截的工具调用 |
| 结果五字段 | `{id, status, summary, steps, elapsed_ms}` | 主上下文能看到的子代理终态结构 |
| 子轨迹文件 | `outbox/<agent_id>.jsonl` | 每行一个 JSON 事件：`{ts, agent_id, type, data}`；真实运行默认在 `week12/outbox/`（`config.OUTBOX_DIR`），评测用独立目录 |

---

## 4. Step 0：底座盘点——week11 的 Mini Harness 已经有什么，缺什么

### 目标

知道要改哪里、哪些不变量不能碰；不重复造轮子，也不把 week11 的技能/工具循环改坏。

### 做了什么

- 读 `harness/harness.py`：`Harness.run()` 的 ReAct 循环（`llm.chat` → `tool_calls` → 逐个 `tool.execute` → 回填 `role=tool` 消息 → 下一轮），`_assistant_history_message()`、`max_rounds` fallback、`messages` 列表、`last_rounds` / `last_tool_calls` / `last_skills_loaded`。
- 读 `harness/tool.py`：`Tool`（`name`/`description`/`parameters`/`run()`/`to_schema()`）、`ToolRegistry`（重名拒绝、`get`、`get_schemas`）、`ToolContext`、`ToolResult(content, data)`。
- 读 `harness/events.py`：`EventLog.append()` 用 `threading.Lock` 保护 `seq` 递增；`make_event_emitter()` 把日志适配成 `emit(type, data)`。
- 读 `runtime.py` / `config.py` / `main.py`：CLI/Web 共用的装配；key 解析；system prompt；`--once` / `--news` 等入口。
- 盘点 week11 已有能力：`SkillRegistry` + 三个技能工具 + `daily_news` 技能（本周保留，不回归）。

**原样保留的不变量**（收尾时要能背出来）：

1. 每条 assistant 的 `tool_call` 都必须跟一条同 `tool_call_id` 的 `tool` 消息，否则下一次 Chat Completions 会 400；
2. 工具失败/参数坏 JSON/未注册工具/技能脚本非零退出 → 都变成「工具错误结果」回填给模型，不炸循环；
3. 最多 `max_rounds` 个带工具调用的轮次（等待/汇总轮不占；fallback 的 `rounds` 用 `last_rounds`）；
4. 每个阶段 `emit` 事件，前端/轨迹只靠事件重建过程。

**缺什么（本周要加）**：

| 缺口 | 补在哪 |
|---|---|
| 没有「子 Harness」构建逻辑、没有独立工具表 | `SubagentManager._build_child()`、`runtime._child_registry_factory()` |
| 没有后台执行/队列/并发上限 | `SubagentManager._dispatch_locked()`、daemon worker 线程、`_queue`、`_active` |
| 没有取消/超时/步数预算 | `cancel_event`、`deadline`、`threading.Timer`、`max_steps` → `max_rounds` |
| 没有 outbox / 收件箱 / 完成通知 | `outbox_emit`、`finalize()`、`drain_notifications()`、`Harness.run` 里注入 user 消息 |
| 没有编排工具与运行时拒绝/钩子 | `spawn_agent` 等 4 个工具、`denied_tools`、`tool_hook` |
| 没有自动评测场景 | `scripts/eval_subagents.py` |

### 知识点

- **Harness 是什么**：把 LLM、工具、上下文消息、事件串成一个循环的胶水；核心是 ReAct：模型决策 → 工具执行 → 结果回填 → 再决策。
- **为什么子代理能复用同一个 `Harness` 类**：老师原话「代码层面可以和主 Harness 一样」。复用是「同一个类、不同实例、不同配置」：独立 `messages`、工具表子集、`max_rounds=max_steps`、独立 `emit`（写 outbox）、`denied_tools`、`tool_hook`。
- **事件驱动可观测**：主链路有 `EventLog`；子代理事件写 outbox 文件；调度器只把少量 `subagent.*` 事件转发到主日志。

### 易错点

- 把**主 Harness 对象本身**交给子代理用：`messages`、`registry`、`last_*` 都被共享，并发下必然串上下文/互相污染；正确做法是新建实例（`_build_child`）。
- 为了接 subagent 改坏原有不变量：比如被拒绝的 `tool_call` 没有补 `role=tool` 消息（Chat Completions 下一次请求直接 400）；或者把 `spawn_agent` 当作特殊分支绕过 `tool.result` 事件。
- 子代理默认继承主 system prompt 的全部内容（含技能索引/汇总指令），既浪费 token 又诱导它尝试派发。本周子代理用精简的 `config.SUBAGENT_SYSTEM_PROMPT`。

### 怎么验证

```powershell
# 在 week12 目录下；改造前后都跑，确认旧能力不回归
python -X utf8 -m unittest discover -s tests -v
```

- 结果（2027-01-01 实测）：`Ran 160 tests` → `OK (skipped=2)`，约 9 秒（8–10s；lead 9.1s；docs 复跑 8.973s）；133 个 week11 用例 + 27 个 `test_subagents.py` 新用例（`SubagentManagerTests` 22 + `RuntimeSubagentWiringTests` 2 + `HarnessAbortHistoryTests` 3）；2 个 skip 是 week11 原有的 Windows symlink 权限测试。单独跑子代理：`Ran 23 tests` → `OK`。`run_all.ps1 -SkipLive` 实测 exit 0（含 160 单测 + eval + demo，约 16s）。
- 对照阅读：`tests/test_harness.py`、`tests/test_harness_skills.py`、`tests/test_tool.py`、`tests/test_events.py` 里原有的不变量测试。

---

## 5. Step 1：先定契约——状态机与五字段结果

### 目标

给每个子代理一个有限、可判定、不可逆的状态集合，以及一个对外统一的终态结构；调度器、工具、主 Harness、评测脚本都只依赖这个契约。

### 做了什么（`harness/subagents.py`）

| 位置 | 内容 |
|---|---|
| `TERMINAL_STATUSES` / `ACTIVE_STATUSES` | 终态 `{completed, failed, timeout, exceeded, cancelled}`；活跃 `{queued, running}` |
| `_result_payload(agent_id, status, summary, steps, elapsed_ms)` | 固定返回五字段：`{id, status, summary, steps, elapsed_ms}`，注释写明「主上下文唯一能看到的子代理终态结构」 |
| `SubagentRecord`（dataclass） | `id/task/name/depth/parent_id/max_steps/timeout/model`、`status`、`started_at/finished_at`、`steps`、`result`、`error`、`delivered`、`slot_held`、`cancel_event`、`timer`、`thread`；`elapsed_ms()` 把 `finished_at - started_at` 换成毫秒；`snapshot(include_result=False)` 默认不暴露 result 正文 |
| `spawn()` | 校验后创建 `SubagentRecord(status='queued')`，入队，`_dispatch_locked()` 决定 running/queued |
| `finalize()` | 只在非终态时写入终态、`result`、`finished_at`、`error`，释放槽位/取消 Timer/唤醒等待者/发终态事件；已是终态 → 记 `subagent.duplicate_ignored` 并返回 `False` |

各字段的含义（复习会被问）：

- `id`：`<id_prefix>-agent-<seq:03d>`，如 `agent-agent-001`（默认 prefix `agent`）或真实运行的 `live-<timestamp>-agent-001`；全局唯一、可读、按创建顺序。
- `status`：上述终态之一；只有进入终态才生成 `result`。
- `summary`：给主模型看的最终结论或失败/超时说明。正常完成时就是子 Harness 的最终回答 `answer`；超步时是 fallback 文本加说明（见 Step 5）；失败/超时/取消是固定说明文案；`error` 字段（`cancelled`/`timeout`/`max_steps_exceeded`/异常名）**不在五字段里**，只存在 manager 内部与 `subagent.*` 事件中。
- `steps`：子代理的 **LLM 轮数**（`outbox_emit` 每收到一次 `llm.request` 就把 `record.steps += 1`，加锁），不是工具调用次数；还没跑到第一轮就失败/取消时为 0。
- `elapsed_ms`：从 `started_at` 到 `finished_at` 的墙钟毫秒（`time.time()`）；仍在 queued 就被取消 → `started_at is None` → 0。等待/超时判定用 `time.monotonic()`（不受系统时钟回拨影响），但展示耗时用墙钟。

### 知识点

- **契约先行**：并发系统里最怕每个组件对「完成」有不同理解。统一状态和五字段之后：`wait`/`cancel`/`list`/通知/评测全都能写成同一套断言。
- **终态不可逆（幂等的地基）**：worker 正常完成与 Timer 超时/上层 cancel 会竞争同一个 record。谁先 `finalize` 谁赢，后来者只得到 `duplicate_ignored`；所以状态、结果、通知都只产生一次。
- **区分「请求取消」与「已取消」**：`cancel_agent` 会 `cancel_event.set()` 并立刻 `finalize(cancelled)`（状态层面立即生效）；工作线程要等到下一个检查点才会真正退出（见 Step 5）。
- **活跃 vs 终态**：`queued` 也是活跃（还没完成）；`wait_all` 等的是「没有任何 ACTIVE」，所以取消/超时/失败都算「等到了」。

### 易错点

- 状态字符串不统一（`done`/`success`/`completed` 混用）→ 评测断言和通知逻辑全乱；枚举成集合、只在 `finalize` 里赋值。
- 把 `failed`/`timeout`/`cancelled` 当作「没完成」继续等 → `wait` 永远不返回、主 Agent 挂死；终态集合必须包含所有非正常结束。
- 把五字段以外的东西（子 transcript、outbox 全文、异常堆栈）塞进 `summary` → 破坏 V3 隔离；`summary` 只放结论。
- 在 `finalize` 之外直接改 `record.status`/`record.result` → 绕过幂等与事件；所有终态必须走 `finalize()`。
- 用 `time.time()` 做超时判断 → 系统时钟跳变时误判；本周 `deadline`/`wait` 用 `time.monotonic()`，只有展示用墙钟。

### 怎么验证

- `tests/test_subagents.py` 中关于 `finalize` 幂等、`result` 键集合、状态合法值、`duplicate_ignored` 的用例（见 §13）。
- `scripts/eval_subagents.py` 的 V3/V4/V5 场景断言：`set(result.keys()) == {id,status,summary,steps,elapsed_ms}`；每个 agent 终态事件恰一次；重复 finalize 不重复通知。
- 结果：`test_spawn_is_immediate_and_result_has_exactly_five_keys`、`test_notification_delivered_once_and_duplicate_finalize_ignored` 通过；eval S2/S3 的 result 键均为五字段（见 Step 10）。

---

## 6. Step 2：独立子 Harness——上下文隔离、工具表、depth 三重防线

### 目标

让每个子代理是「一个单独的 Harness」：自己的 `messages`、自己的工具循环；子代理工具表不含派发/编排工具；即使模型硬调 `spawn_agent`，也被结构化拒绝；depth 不可能递归爆炸。

### 做了什么

**1）_build_child（`SubagentManager._build_child`）**

```python
registry = self._tool_factory(record.depth)
if not isinstance(registry, ToolRegistry):
    raise TypeError('tool_factory 必须返回 ToolRegistry')
leaked = sorted(set(registry.list_tools()) & {'spawn_agent', 'wait_agent', 'cancel_agent', 'list_agents'})
if leaked:
    raise RuntimeError(f'子代理的 tool_factory 返回了编排工具 {leaked}；子代理工具表必须禁止编排/派发工具')
llm = self._llm_factory(record.model)
return Harness(llm, registry, system_prompt=self.system_prompt,
               max_rounds=record.max_steps, denied_tools=self.denied_tools,
               tool_hook=self.tool_hook)
```

- 每个子代理一个新 `Harness` → 新 `messages`（空历史 + 子 system + 任务 user 消息）；不继承主对话历史。
- 子 Harness **不传** `skill_registry`，**不传** `subagent_manager`：所以子代理没有技能索引自动注入，也不会自己等收件箱/注入通知。
- 子 Harness 继承 `denied_tools`（默认把 4 个编排工具都列入）与 `tool_hook`（入参守卫）；`max_rounds = record.max_steps`。
- `llm_factory(record.model)`：真实运行时 `_child_llm_factory` 每个子代理**新建** `LLMClient`（可选不同模型）。独立 client 也避免了「多个线程共用同一会话/消息」的问题；主模型和子模型是各自独立的请求。

**2）工具表：runtime 先快照再排除（`runtime.build_components` 的 `enable_subagents` 分支）**

```python
base_tools = [registry.get(name) for name in registry.list_tools()]   # 注册编排工具之前快照
orchestration_names = {'spawn_agent', 'wait_agent', 'cancel_agent', 'list_agents'}
def _child_registry_factory(depth):
    child = ToolRegistry()
    for tool in base_tools:
        if tool is not None and tool.name not in orchestration_names:
            child.register(tool)
    return child
```

子代理拿到的工具 = 主代理在注册 4 个编排工具**之前**已有的普通工具：`web_search`（有 DeepSeek Key 时）、`load_skill` / `read_skill_file` / `run_skill_script`（`enable_skills=True` 时）。子代理**拿不到** `spawn_agent` / `wait_agent` / `cancel_agent` / `list_agents`。

**3）depth 校验（`SubagentManager.spawn`）**

- `max_depth` 默认 1（`config.SUBAGENT_MAX_DEPTH=1`）；`new_depth = depth + 1`；主代理的 `SpawnAgentTool(depth=0)` → 子代理 depth=1。
- 若 `new_depth > max_depth`：发 `subagent.rejected` 事件，返回 `{ok: False, error: {code: 'depth_exceeded', message: '子代理不能再派发子代理：请求 depth=…，max_depth=…'}, depth, max_depth}`；不会创建 record/线程。
- `_build_child` 的 `tool_factory` 守卫：检查子工具表是否与**全部 4 个编排工具** `{spawn_agent, wait_agent, cancel_agent, list_agents}` 有交集；误装任何一个 → 直接 `RuntimeError`（消息列出 leaked 工具名）→ 子代理终态 `failed`（不会静默嵌套，也不会让子代理拿到 `wait/cancel/list`）。
- 子 Harness 的 `denied_tools` 默认映射：`spawn_agent → depth_exceeded`，`wait_agent/cancel_agent/list_agents → not_allowed`（`DEFAULT_DENIED_TOOLS`）。

**4）运行时拒绝：`denied_tools` 是硬闸门（`Harness.run` 的工具分支）**

```python
denied_code = self.denied_tools.get(name)
tool = None if denied_code is not None else self.registry.get(name)
if denied_code is not None:
    # 先于 registry 查询：即使同名工具已注册，也拒绝、不执行
    # 回给模型 JSON：{ok:false,error:{code:denied_code, message:'工具 X 在当前代理被运行时拒绝（denied_tools）'}}
    # metadata={'denied': True, 'error_code': denied_code}; ok=False; 发 tool.denied 事件
elif tool is None:
    # 普通未注册工具错误
```

**重要细节**：`denied_tools` 是**先于 registry 查询的硬闸门**——命中即拒绝、不执行、发 `tool.denied` 事件、回结构化 `{ok:false,error:{code,...}}`；**即使同名工具已注册也不会放行**（`test_denied_tools_is_a_hard_gate_even_for_registered_tool`：注册了 `echo` 仍被 `denied_tools={'echo':'denied_for_test'}` 拒绝，主消息里没有 `echo:SHOULD_NOT_RUN`）。因此深度/能力边界是四层：`spawn` 的 depth 校验 + 子工具表物理缺失 + `_build_child` 拒绝任何编排工具 + `denied_tools` 硬闸门。prompt 只是提示，不是边界。

### 子代理的系统提示 / AGENTS.md / 技能继承取舍

| 东西 | 主代理 | 子代理 | 为什么 |
|---|---|---|---|
| 对话历史 `messages` | 有 | **无**（全新空历史 + 任务） | 隔离；task 必须自包含 |
| system prompt | `config.SYSTEM_PROMPT` + 技能索引 + `SUBAGENT_MAIN_HINT`（协作规则） | `config.SUBAGENT_SYSTEM_PROMPT`（精简：独立完成、不编造、按时交付、不要派发子代理） | 子代理不需要主的汇总/协作指令；减少 token 与误导 |
| 技能索引 / 技能正文自动注入 | 有（`SkillRegistry`） | **不自动注入**（子 Harness 不传 `skill_registry`） | 子任务通常不需要主技能；避免技能正文占满子窗口 |
| 技能工具（`load_skill` 等） | 有 | **有**（从基础工具快照继承，同一个 `SkillRegistry`） | 子代理若确实需要技能，可显式调工具；只读共享，无状态冲突 |
| `web_search` | 有（有 Key 时） | 有（同一个工具对象） | 子任务常要查外部事实；工具内部无会话状态 |
| AGENTS.md / 全局约定 | 运行时人工遵守/课程约定 | **不读取、不继承** | AGENTS.md 是给人和主助手的项目约定（如「不写 worklog」「提交规范」），对子任务大多是噪声甚至冲突；子代理只拿任务说明 |
| 编排工具 | 有 | **无** | 深度控制 |
| outbox / 事件 | 主 `EventLog` | 各自 `outbox/<id>.jsonl` | 隔离与审计 |
| 模型 | 主 client | 每个子代理新建 client，支持 `model` 覆盖 | 支持「简单环节便宜模型、分析环节强模型」的加分项；独立 client 避免共享状态 |

> 取舍说人话：**能力可以继承（工具），上下文必须隔离（messages/索引/对话）；约定类文本（AGENTS.md）不继承，需要就让 task 写明。** 如果以后要让子代理自动吃技能正文，可给子 Harness 传 `skill_registry` 或把技能索引拼进子 system——本周没做，保持更小更可控。

### 知识点

- **上下文隔离是目的，工具隔离是边界**：两者都靠「不给/不给用」，而不是「告诉模型不要」。
- **同一类、不同实例**：子 Harness 复用 `Harness` 的循环/工具/事件/异常处理，只通过构造参数改变行为；这是官方「代码层面可以和主 Harness 一样」的落地。
- **能力清单要快照**：主 registry 之后还会注册更多工具；子代理拿的是快照（`base_tools`），而不是指向主 registry 的引用——避免「主后来注册的工具对子代理可见」与并发修改。
- **depth/能力不是 prompt 约束**：是 `spawn` 的 depth 校验 + 子工具表物理缺失 + `_build_child` 拒绝 + `denied_tools` 硬闸门四层。

### 易错点

- 直接 `child_harness = Harness(llm, self.registry)` 共享主 registry/messages → 并发污染，子代理甚至能调 `spawn_agent` 递归。
- 只从 schema 隐藏 `spawn_agent`，但 `registry.get('spawn_agent')` 仍能拿到 → 模型幻觉出调用就能成功；必须真正不注册 + `_build_child` 守卫 + 运行时拒绝。
- 以为 `denied_tools` 只能拦「未注册」工具 → 已修正：它先于 registry 查询，已注册同名工具也会被拒（硬闸门）；但仍不能只靠它，工具表缺失与 `_build_child` 才是结构保证。
- 给子代理整段主 system prompt（含「你可以派发子代理」、技能索引 178 字、汇总指令）→ 诱导被拒调用、浪费步数/token。
- 子代理继承主对话历史 → 破坏隔离，主上下文/子上下文都变脏；task 设计要自包含。
- `runtime` 先 `register_subagent_tools` 再快照 `base_tools` → 子代理工具表里就带上了编排工具（幸好 `_build_child` 与 `denied_tools` 硬闸门还能拦住，但这是设计错误）。代码里顺序是「先快照、后注册」。

### 怎么验证

- 单测：`manager.list_agents()` 的 `depth`；`_build_child` 对含任一编排工具的 `tool_factory` 抛错（`test_child_registry_has_no_spawn_tool_and_forced_call_is_denied`）；子 ScriptedLLM 强行发 `spawn_agent` tool_call → 子 outbox 中出现 `tool.denied`（code=`depth_exceeded`）、`tool.result.ok=False`、JSON 错误，且没有新 agent 被创建。
- 直接调 `manager.spawn('x', depth=1)`（等价于子代理再派发）→ 返回 `depth_exceeded`，manager 事件里有 `subagent.rejected`，`all_ids()` 不增加。
- `scripts/eval_subagents.py` 的 V5 场景（见 Step 10）：断言子工具表不含 `spawn_agent` + 运行时拒绝 + depth 日志。
- 结果：`test_child_registry_has_no_spawn_tool_and_forced_call_is_denied`、`test_spawn_validation_and_depth_rejection` 通过；eval S3 实测子注册表 `[sleep_tool, echo]`、强调被拒 `depth_exceeded`、`manager.spawn(depth=1)` 返回 `depth_exceeded` 且记录数不变。

---

## 7. Step 3：spawn 为什么必须立即返回——线程、GIL、daemon

### 目标

`spawn_agent(task)` 返回时子代理还远没结束，主 Harness 能继续调普通工具、继续 ReAct；3 个约 3s 的 mock 子任务能同时等待，总墙钟 <5s。

### 做了什么（`SubagentManager.spawn` / `_dispatch_locked` / `_run_agent`）

1. **spawn 只做校验 + 登记 + 入队 + 尝试起线程**，全部在 `self._lock` 内很快完成：
   - 校验 `task` 非空、depth、`max_steps`（1..50，默认 6；小数经 `int()` 截断，如 2.9→2 被接受）、`timeout`（必须是**有限**数字且落在 `(0, 3600]`；`NaN`/`±inf` 一律 `invalid_budget`）；`_shutting_down` 时直接返回 `{ok:false,error:{code:'shutting_down'}}`；
   - 生成 `agent_id`，创建 `SubagentRecord(status='queued')` 放进 `self._records` 与 `self._queue`；
   - 发 `subagent.spawned`；
   - `_dispatch_locked()`：有空槽就 `status='running'`、记 `started_at`、`slot_held=True`、`_active += 1`，起一个 daemon `threading.Timer(timeout, _on_timeout)` 和一个 daemon `threading.Thread(_run_agent)`，发 `subagent.started`；
   - 返回 `{ok: true, agent_id, name, status, depth, max_steps, timeout, message: '已派发；不要等待结果…'}`。
2. **子 Harness 的构造放在 worker 线程里**（`_run_agent` → `_build_child`），不在 spawn 调用链上；spawn 的耗时只有少量校验/加锁/起线程，不包含读技能、建 LLMClient、建 Harness 等重活。这让 V1 的「<100ms 返回」容易满足。
3. **worker 线程**（`_run_agent`）：进线程后先在锁内做**起跑闸门检查**——只检查 `record.status in TERMINAL_STATUSES` 或 `record.cancel_event.is_set()`（**不检查 `_shutting_down`**：`shutdown(cancel=False)` 时已启动的 running 与既有 queued 仍应跑完；`shutdown(cancel=True)` 会先把 ACTIVE finalize 成终态/置 cancel_event），命中**直接 return**（不写 outbox、不调 `tool_factory`/`llm_factory`、不发 `child.start`）；通过后按事件写 `outbox/<id>.jsonl`（首条 `w`、后续 `a`，每条事件开关一次文件）→ 写 `subagent.child.start` → `_build_child` → `deadline = time.monotonic() + timeout` → `child.run(task, emit=outbox_emit, run_id=agent_id, cancel_event=record.cancel_event, deadline=deadline)`；捕获 `RunCancelled` / `RunTimeout` / 其他异常并 `finalize` 成对应终态；正常返回时看 `record.status` 是否已被 Timer 抢先置终态（是 → 写 `subagent.child.orphaned` 并返回），否则看 `child.last_stopped` 判 exceeded，最后 `completed`。
4. **没有任何 `join()` 在 spawn/工具/主循环里**；`join` 只出现在 `shutdown()`（带 `join_timeout`，测试清理用）和 `wait_all()` 的 Condition 轮询里（等的是状态，不是直接 join 线程）。

### 知识点

- **为什么不能 join**：`join()` 会把「派发」变成「同步调用」。时间线从「spawn 返回 → 主调工具 A/B → 子完成」变成「spawn → 等子完成 → 主继续」，V1 直接失败，也违背官方原话「这个过程要不阻塞你主 Harness 的正常链路」。注意「主收尾时再等齐」（`wait_on_finish`）与「spawn 时 join」是两回事：前者在主已经干完别的事、准备收尾时汇总；后者让主从第一步就没法干别的。
- **GIL**：CPython 同一时刻只有一个线程执行 Python 字节码；但线程在阻塞 IO（`requests` 等 HTTP 请求、`time.sleep`、等待子进程）时会释放 GIL。LLM 调用与 mock 的 `sleep` 都属于「等待」，所以 3 个 3s 子任务能并行等待（约 3s 墙钟）；纯 Python CPU 密集任务不会因线程变快——这不是本作业的瓶颈（瓶颈是 LLM/网络等待）。
- **daemon 线程**：`daemon=True` 的 worker 与 Timer 不会阻止进程退出；若主进程结束时子代理还没跑完，它们会被直接终止。好处是 CLI/评测不会遗留线程卡住进程；代价是**不能依赖 daemon 线程完成收尾**：outbox 在正常路径由 worker 自己写完；需要结果时显式 `wait_all()` / `run(wait_for_subagents=True)` / `shutdown()`。「主停子不停」只在**进程还活着、只是主 run 停了**时成立，进程退出则子代理也停。
- **线程安全**：`self._lock` 是 `RLock`，`self._cond = Condition(RLock)`；状态表、队列、`_active`、`events`、`record.steps` 都在锁内改。`outbox` 文件独享（每个 agent 一个文件、只有它的 worker 写），不需要文件锁；`EventLog.append` 自己带锁，所以后台 `finalize` 发事件到主日志是线程安全的。
- **每 running 子代理 2 个 daemon 线程**（worker + Timer）；`max_active=3` 时**状态层面**最多 3 个 running 槽位，Timer 只是等待事件，不占 CPU。注意这是**状态级并发**，不是「任何时刻最多 3 个工具在跑」：cancel/timeout 后槽位立即释放、新 worker 可补位，而旧 worker 可能还在当前阻塞调用里收尾（见 Step 4 / Step 5 的边界说明）。

### 易错点

- 在 `SpawnAgentTool.run()`、`_run_agent` 之外或 `spawn()` 里 `thread.join()` / `manager.wait_all()` → 阻塞，V1 失败；
- 在 spawn 里同步构造子 Harness / 读技能目录 / 建 HTTP 客户端 → spawn 返回慢，可能超过 100ms；正确做法是把重活放进 worker（本周如此）；
- 把 worker 设成非 daemon → 进程/测试退出被长任务拖住；
- 认为「线程 = 一定并行」：CPU 密集任务受 GIL 限制；本作业靠 IO 等待释放 GIL；
- 用 `time.time()` 算 deadline（时钟回拨）→ 使用 `time.monotonic()`；
- worker 直接改主 Harness 的 `messages`/`last_*` → 线程安全问题；子代理只写自己 outbox + manager 状态，主上下文由主线程在轮次间注入。

### 怎么验证

- V1（`scripts/eval_subagents.py` 场景 1）：spawn 工具结果的返回耗时（毫秒）远小于子任务耗时；主事件时间线中两次普通工具调用在子完成/通知之前。
- V2（场景 2）：3 个约 3s 的 mock 子任务，墙钟 <5s；子代理的 `started_at`/`finished_at` 区间至少 2 个重叠（同时 running）。
- 单测：spawn 立即返回（可用耗时上界断言）；后台线程在 `sleep` 期间不阻塞主线程。
- 结果：`test_spawn_is_immediate_and_result_has_exactly_five_keys`（spawn < 0.1s）、`test_three_children_run_in_parallel` 通过；eval S1 实测 spawn `0–2ms`（某次 `[0, 1, 1]`）、墙钟约 `2.8–3.1s`（某次 `2813ms`、高负载最新 `3125ms`；串行和 `8424–9384ms`）。

---

## 8. Step 4：max_active=3 队列与「cancel 只取消指定」

### 目标

状态层面同时最多 3 个子代理活跃（`_active ≤ max_active=3`；running/queued 槽位口径），其余 FIFO 排队；`cancel_agent(id)` 只影响指定 agent，其他继续跑；取消后主能拿到明确状态回执。真实在途线程/工具可短暂超过 3（协作式取消，见下）。

### 做了什么（`SubagentManager._dispatch_locked` / `finalize` / `cancel_agent` / `wait` / `wait_all`）

**队列与槽位**

- `max_active` 默认 3（`config.SUBAGENT_MAX_ACTIVE=3`）；`_active` 计数 + `_queue`（FIFO）。
- `spawn` 末尾 `_dispatch_locked()`：开头 **`if self._halt_dispatch: return`**（只有 `shutdown(cancel=True)` 才永久关闭补位；`cancel=False` 只关新派发，既有队列仍随 running 完成而排空）；`while self._active < self.max_active and self._queue:` 取队首；跳过非 `queued` 的记录（例如排队期间已被 cancel 的）；设为 `running`、起 Timer + Thread、`_active += 1`、发 `subagent.started {active, queued}`。
- `finalize()` 里若 `record.slot_held`：置 False、`_active -= 1`（记录 `released_slot=True`）→ `self._cond.notify_all()` 唤醒 `wait`/`wait_all` → 发终态事件 → 最后才 `_dispatch_locked()` 补位。**先记「完成」事件、再让排队者启动**，所以事件时间线里不会出现「并发数瞬时超过 max_active」的假象。**槽位释放发生在终态写入时**（不是线程对象彻底结束时）。
- 因此：第 1–3 个 spawn 立即 running；第 4 个起 queued；任一活跃者进入终态（完成/超时/取消/失败/超步）后，队列自动补位。

**取消**

```python
def cancel_agent(self, agent_id):
    record = self._records.get(agent_id)
    if record is None: return {ok: False, error: {code: 'not_found', ...}}
    if record.status in TERMINAL_STATUSES:
        return {ok: True, agent_id, status: record.status, already_terminal: True, ...}
    previous = record.status
    record.cancel_event.set()
    self.finalize(agent_id, 'cancelled', summary='子代理被 cancel_agent 取消（只影响该 agent，其它子代理继续）', error='cancelled')
    return {ok: True, agent_id, status: record.status, previous_status: previous, already_terminal: False}
```

- 只对目标 record 的 `cancel_event` 置位，只调用目标 id 的 `finalize`；其他 record 完全不受影响。
- **queued 被取消**：`finalize` 不持有槽位（`slot_held=False`），`_active` 不变；那条 id 仍留在 `_queue` 里但已经终态，之后 dispatch 会跳过它。不会启动线程。
- **running 被取消**：状态立即终态 `cancelled`、释放槽位（可能立刻启动下一个 queued），并 `cancel_event.set()`；worker 线程在下一次检查点抛出 `RunCancelled`、随后 `finalize(cancelled)` 被幂等忽略并退出。
- 已是终态再 cancel：返回 `already_terminal: True` 与当前状态，不报错、不重复改状态。未知 id：返回结构化 `not_found`，不抛异常。

**shutdown（关闭闸门）**

- `shutdown(cancel=True)`（默认）：先在锁内把 `self._shutting_down = True`（之后 `spawn` 拒绝新派发），再设 `self._halt_dispatch = True`（`_dispatch_locked` 开头直接 return，finalize 释放槽位时也**不再补位**），然后逐个 `cancel_event.set()` + `finalize('cancelled')` 所有 ACTIVE（running 与 queued）。
- queued 没有 worker 线程、不写 outbox、不调 `tool_factory`/`llm_factory`；`_run_agent` 的起跑闸门兜住「线程已创建但尚未真正运行」的窗口：`cancel=True` 已把 record 置终态/置 cancel_event，命中直接 return。
- `shutdown(cancel=False)`：只置 `_shutting_down = True`（关「新派发」，之后 `spawn` 返回 `shutting_down`），**不设 `_halt_dispatch`、不取消既有任务**；既有 running 继续跑完，既有 queued 随槽位释放继续排空直到完成（不会被永久晾住）。所以 `_dispatch_locked` 看的是 `_halt_dispatch`（不是 `_shutting_down`），`_run_agent` 起跑闸门也不看 `_shutting_down`。
- shutdown 之后（无论 cancel 取值）`spawn()` 返回结构化 `{ok:false,error:{code:'shutting_down',message:'调度器正在关闭，不能派发新子代理'}}`（入口与锁内各检查一次）。
- 测试 `test_shutdown_never_starts_queued_agents`（同一方法，不增计数）覆盖两段：① `cancel=True`：`max_active=2` 派 4 个后 shutdown → `subagent.started` 只有前两个、3/4 无 outbox、4 个全部 `cancelled`、4 条通知、shutdown 后 `spawn` 得 `shutting_down`；② `cancel=False`：`max_active=1` 派 2 个后 `shutdown(cancel=False)` → 新派发被拒、两个任务最终都 `completed`、收到 2 条通知（既有队列排空）。
- 对比 `cancel_agent` 路径：`cancel_agent` 对 queued 也是直接 `finalize('cancelled')`（不启动、不写 outbox）；对 running 会释放槽位并让队列继续补位（这是正常取消语义）。**两条路径都保证被取消的 queued 从未启动**；区别是 shutdown 会永久关闭调度、不再接受新派发。

**等待**

- `wait(agent_ids=None, timeout=None)`：目标 = 指定 ids，或当前所有 ACTIVE（queued+running）；只要目标里还有 ACTIVE 就 `cond.wait(min(remaining, 0.05))`，到 `timeout` 或全终态返回 `{agent_id: {agent_id, name, status, steps, elapsed_ms}}`。**不返回 result 正文**（result 只通过通知注入）。
- `wait_all(timeout=None)`：等所有 ACTIVE 变终态，返回 bool（超时返回 False）。
- `wait` 每 0.05s 醒来检查一次（并靠 `notify_all` 立即唤醒），不是忙轮询，且不会因为单个子代理卡住而漏掉其他完成。

### 知识点

- **并发上限是闸门**：控制同时活跃数 = 控制 LLM 并发/成本/限流压力；多余任务排队而不是拒绝，保留突发流量。
- **取消粒度是 agent_id**：共享一个全局 `cancel_event` 是错的；每个 `SubagentRecord` 有自己的 Event。
- **状态级并发 vs 真实在途**：`_active` 统计的是「持有槽位、状态 running」的子代理（`running/queued` 槽位 ≤ `max_active=3`）。timeout/cancel 是协作式的：finalize 时槽位立即释放、新代理可补位；旧 worker 可能仍在当前 LLM/工具阻塞调用里收尾，因此**真实在途线程/工具可短暂超过 3，副作用也可能在取消后完成**。事件时间线重放得到的峰值 ≤3 是状态级口径，不是「任何时刻最多 3 个工具在跑」。
- **FIFO + 自动补位**：队列是 `list`，`pop(0)`；补位在 finalize 内同步完成，保证不会漏启动。
- **锁里不做阻塞等待**：`cancel_agent`/`finalize`/`_dispatch_locked` 都在 `RLock` 内完成，只做 O(1)/O(n) 操作和起线程，不 join/不 sleep。

### 易错点

- 只在工具层判断上限，`spawn()` 仍直接起线程 → 并发超过 3，V6 失败；上限必须在 manager 强制。
- 用全局取消标志/全局 `stop()` → cancel 一个把其他也停了，或取消后队列里其他永远不启动。
- 从队列取下一个时忘了 `_active` 加减，或取消 queued 后误把它算成占槽 → 队列卡死/并发失真。
- cancel 未知 id 抛异常、cancel running 后不置终态/不发通知 → 主得不到明确回执；应在 manager 层返回结构化结果。
- `wait(agent_ids=[...])` 把已终态的也当等待目标 → 永远等不到；`wait` 只对 ACTIVE 状态等待。
- 取消 running 后以为线程已死 → 它可能仍在当前 LLM/工具调用里收尾一段时间（outbox 已是每条事件开关文件，不长期占句柄）；测试/退出用 `shutdown(join_timeout=...)` 收敛。
- `shutdown(cancel=True)` 未先置 `_halt_dispatch=True` 就逐个 finalize → 释放槽位时 `_dispatch_locked` 会把 queued 启动；且 `_dispatch_locked` 必须看 `_halt_dispatch` 而非 `_shutting_down`（否则 `cancel=False` 会把既有 queued 永久晾住）。起跑闸门只查终态/`cancel_event`，不查 `_shutting_down`。
- 把「并发峰值 ≤3」说成「任何时刻最多 3 个工具在跑」→ 错；正确口径是「状态级并发 ≤3；真实在途可短暂超过，见 Step 5 与 README §9.6」。

### 怎么验证

- V6（场景 4）：一起 spawn 4 个 1s 左右的 mock 子任务 → 开始阶段最多 3 个 running、1 个 queued；取消其中一个（queued 或 running）后：被取消者 status=`cancelled`、事件 `subagent.cancelled`、通知/`wait` 有回执；其余 3 个最终 `completed`。
- 单测：`test_max_active_queue_and_dispatch`（max_active=2，峰值 2）、`test_cancel_running_only_cancels_target`、`test_cancel_queued_agent_never_starts`（被取消的 queued 子代理不产生 outbox 文件、从未出现在 `subagent.started`）、`test_cancel_unknown_and_terminal`、**`test_shutdown_never_starts_queued_agents`**（shutdown 不启动 queued、不写 outbox、不调 factory、全部 cancelled、4 条通知、shutdown 后 spawn 被拒）通过；eval S4 见 Step 10（含取消顺序的坑；并发峰值是状态级口径，不等于真实在途线程数）。

---

## 9. Step 5：预算与终止——max_steps→exceeded；timeout watchdog 与协作式取消的边界

### 目标

子代理有步数与时间预算；超限必须返回 `exceeded` / `timeout` 的明确终态与结果，而不是静默丢失；主进程/主 run 不能被卡死。

### 做了什么

**max_steps → exceeded**

- `max_steps` 在 `spawn` 校验（1..50，默认 6），作为子 Harness 的 `max_rounds`。**`max_rounds` 在 Harness 里的口径是「带工具调用的轮次预算」**：循环 `while tool_rounds < max_rounds`，只有带 `tool_calls` 的轮次才 `tool_rounds += 1`；模型 final 后的等待/汇总轮不占工具预算（Step 8 详述）。
- 子 Harness 每轮开始发 `llm.request`；`outbox_emit` 收到 `llm.request` 就把 `record.steps += 1`（加锁）。所以 `steps` = 实际 LLM 轮数（含 final/等待轮），与「工具轮预算」不是同一口径。
- 子 Harness 的带工具调用轮次达到 `max_rounds` 仍没得到 final → 走 fallback 分支：追加固定 fallback 文本、设 `last_stopped=True`、发 `assistant.message {stopped: True}`（`rounds` 用 `last_rounds`，即实际 LLM 轮数）。
- `_run_agent` 正常返回后检查 `child.last_stopped`：为 True → `finalize(agent_id, 'exceeded', summary=f'子代理达到 max_steps={max_steps} 仍未自然结束；已保留其最后输出：{answer}', steps=record.steps, error='max_steps_exceeded')`。
- 事件：`subagent.exceeded`；result.status=`exceeded`；summary 含最后输出；通知照常投递（主模型能看到「超步了 + 最后说了什么」）。

**timeout**

- `_dispatch_locked` 在启动时建 `threading.Timer(record.timeout, self._on_timeout, args=(agent_id,))`（daemon），到点触发。
- `_on_timeout`：持锁检查；若已是终态直接返回（不覆盖）；否则**直接 `finalize('timeout')`，不预先 `set cancel_event`**。`finalize` 在同一把锁里对 `timeout/cancelled` 置 `cancel_event`。**已修复竞态窗口**：旧实现先 `set cancel_event` 再释放锁去 finalize，worker 可能在安全点先抛 `RunCancelled` → 以 `cancelled` 抢先 finalize，把 timeout 误标成 cancelled。新测试 `test_timeout_not_mislabeled_as_cancelled_when_worker_reaches_safe_point` 用延时 finalize 放大窗口，断言终态/result.summary 均为 timeout、且无 `subagent.cancelled` 事件。
- `finalize` 取消 Timer、释放槽位、唤醒等待者、发 `subagent.timeout`。
- 同时子 Harness 的 `child.run` 传入 `deadline = time.monotonic() + timeout`；`check_abort` 只在**轮次级安全点**检查 `cancel_event` 与 `deadline`：① 每轮开始（`round-N-start`）；② LLM 返回后（`round-N-after-llm`）；③ **本轮所有工具执行完、且每个 `tool_call` 都补好配对 `tool` 消息之后**（`round-N-after-tools`）。先命中 cancel → 抛 `RunCancelled`；否则 deadline 到 → 抛 `RunTimeout`。
- `_run_agent` 捕获：`RunCancelled` → 尝试 `finalize('cancelled')`（若 Timer 已置 timeout，则被幂等忽略，状态保持 timeout）；`RunTimeout` → `finalize('timeout')`（若尚未终态）；其他异常 → `finalize('failed')`。Timer 路径同锁内先写 timeout + set cancel_event，worker 的 RunCancelled 只会落到 `duplicate_ignored`。
- 因此 timeout 有两条路径（Timer 主导 / deadline 异常）；**先前「worker 抢先以 cancelled 结束」的竞态窗口已修复**（`_on_timeout` 不再提前 set cancel_event，`finalize` 同锁置位），并有上述确定性测试覆盖；最终终态是 `timeout`，且只产生一条终态/通知。

**取消**

- `cancel_agent` 置目标 `cancel_event` 并 `finalize('cancelled')`；`shutdown(cancel=True)` 先置 `_shutting_down`（拒新派发）与 `_halt_dispatch`（禁止补位），再对其余 ACTIVE 逐个取消（见 Step 4）；`shutdown(cancel=False)` 只拒新派发，既有 running/queued 继续跑完/排空。running 子代理在下一个安全点停；queued（cancel=True 时）直接终态、不写 outbox、不调 factory。
- `RunCancelled` / `RunTimeout` 定义在 `harness/harness.py`，是 `RuntimeError` 子类；调用方（manager）捕获，不让异常炸掉 worker 或主进程。

**各类非正常终态对照表**

| 终态 | 触发条件 | 谁 finalize | result.summary 要点 | 事件 |
|---|---|---|---|---|
| `exceeded` | 子 Harness 达到 `max_steps`（`last_stopped=True`） | worker | 达到 max_steps 仍未自然结束 + 最后输出 | `subagent.exceeded` |
| `timeout` | Timer 到点 / `RunTimeout` | Timer 或 worker | 超时秒数 + 不会静默丢失 | `subagent.timeout` |
| `cancelled` | `cancel_agent(id)` / `shutdown` / `RunCancelled` | 调用方（立即）或 worker | 被取消（只影响该 agent） | `subagent.cancelled` |
| `failed` | 子 Harness 执行异常 / 调度异常 / `_build_child` 异常 | worker | 异常类型与消息 | `subagent.failed` |
| `completed` | 子 Harness 正常返回且未超步 | worker | 子代理最终回答 | `subagent.completed` |

### 协作式取消的边界（必须诚实理解）

- **Python 不能安全地强制杀死线程**（没有公开的 `Thread.kill`；`_stop` 之类是危险内部接口，不能用）。所以 timeout/cancel 都是**协作式**的：Timer/watchdog 或 `cancel_agent` 先改状态、置 `cancel_event`；worker 线程必须运行到下一个 `check_abort` 安全点才会退出。
- **为什么检查点放在「整轮工具之后」而不是「每个工具之前」**：一轮里模型可能同时发出多个 `tool_call`；如果在第 1 个工具执行前/后就抛 `RunCancelled`，历史里会留下「有 `tool_call` 却没有配对 `tool` 消息」的残缺序列，下一次 Chat Completions 直接 400。现在的做法是：本轮所有工具仍执行并回填结果（即使中途 `cancel_event` 已被置位），整轮配对完成后才抛 `RunCancelled`/`RunTimeout`。代价是取消/超时在「一轮多工具」期间会晚一点生效；换来消息序列始终合法。`HarnessAbortHistoryTests`（3 个）锁住了两点安全点行为 + denied_tools 硬闸门（见 Step 9）：① 预置 `cancel_event` 时连 LLM 都不调用、直接 `RunCancelled`，历史只剩 `[system, user]`；② 多工具轮中第 1 个工具触发取消，第 2 个工具仍执行，最终 `assistant.tool_calls` 与 `role=tool` 一一配对后才抛异常（`len(llm.calls)==1`）。
- 如果子代理正卡在一次 HTTP 请求 / 长工具调用（例如 `run_skill_script` 子进程 `timeout=180s` 大于子代理默认 timeout）里：超时/取消后**状态和通知会按时产生**（Timer 直接 finalize），槽位立刻释放、下一个排队者可以启动；但**旧线程要等阻塞调用返回才会真正结束**。因此这是**状态级并发**：`running/queued` 槽位与事件时间线峰值 ≤ `max_active=3`，**真实在途线程/工具可短暂超过 3，且取消/超时后副作用仍可能完成**。`shutdown` 的闸门只保证不再启动排队者，不能强杀在途线程。
- 缓解措施：LLM 客户端/工具自身应带超时；mock 的超时场景用可被检查点打断的 sleep；退出/测试用 `shutdown(join_timeout=2.0)` 尽力收敛；worker/Timer 都是 daemon，不会阻止进程退出。
- 换句话说：**timeout 保证的是「状态/通知/槽位按时收敛」，不保证「线程被即时强杀」**。文档、评测和 README 的「已知限制」都应这样写，不能宣称硬实时。

### 知识点

- **预算硬约束**：步数/时间不靠模型自觉，由 Harness（`max_rounds`/`check_abort`）与 manager（Timer）在循环层强制。
- **watchdog + 协作标志 + 终态幂等** = 可靠的超时语义；先定终态，再停线程。
- **超时用 monotonic**，不用墙钟；Timer 到点后要 `cancel()`（自然完成时）避免无谓唤醒。
- **超步 vs 超时**：前者是工具轮预算（子 Harness 的 `max_rounds=max_steps`，只数带工具调用的轮次），后者是墙钟预算（`timeout`）；可同时存在，先到终态者赢（幂等）。`steps` 统计实际 LLM 轮数（`llm.request`），不等于 `max_steps` 的工具轮口径。

### 易错点

- 超步后把 fallback 当正常回答返回 `completed` → 主以为子代理成功；应 `exceeded` 并说明。
- 超时只返回 None/不 finalize → 主 `wait_all` 永远等；worker 与 Timer 竞争同一终态 → 必须幂等（先到者赢）。**`_on_timeout` 不要先 set cancel_event 再去 finalize**：那样 worker 可能在安全点先抛 `RunCancelled` 把 timeout 抢成 cancelled（已修，见 `test_timeout_not_mislabeled_as_cancelled_when_worker_reaches_safe_point`）。
- 在 Timer/watchdog/主线程里 `join()` 或直接杀线程 → 阻塞或危险；Timer 回调只做状态收尾，不 join。
- 只在 LLM 调用前检查取消、不在整轮工具后检查 → 取消延迟或残缺历史；现在检查点是每轮开始 / LLM 返回后 / 整轮工具配对后（不能在一轮多工具中途抛异常）。
- 不取消 Timer：自然完成后 Timer 到点又触发 → 靠 `finalize` 幂等兜住，但会多一条 duplicate_ignored；正常路径应 `timer.cancel()`（代码在 finalize 里做了）。
- 把 `steps` 写成工具调用数，或把 `max_steps` 当成「LLM 总轮数」→ 与 `max_rounds` 的「工具轮」口径不一致；`steps` 统计的是 `llm.request` 轮数。

### 怎么验证

- V5（场景 3）：子代理 ScriptedLLM 反复调用工具直到耗尽 `max_steps` → `status=exceeded`、`subagent.exceeded` 事件、通知含说明；另一个子代理超时（mock 工具 sleep 超过 timeout）→ `status=timeout`、`subagent.timeout`；主进程正常结束。
- V7（场景 5）：故意超时/工具报错不挂死主进程，5 个场景全部跑完并输出报告。
- 单测：`test_max_steps_exceeded_returns_terminal_result`（steps=2、通知 status=exceeded）、`test_timeout_watchdog_marks_timeout_and_delivers`（0.2s 超时、1s 慢工具，`wait_all` <0.9s 返回 timeout）、`test_timeout_while_llm_is_blocked`（0.15s 超时 + 0.8s 阻塞 LLM：状态在 0.7s 内收敛为 timeout，线程要等阻塞返回后退出）、**`test_timeout_not_mislabeled_as_cancelled_when_worker_reaches_safe_point`**（延时 finalize 放大窗口：终态/summary 仍为 timeout、无 `subagent.cancelled` 事件）通过；`HarnessAbortHistoryTests`（3 个）验证安全点与硬闸门；eval S3 实测 timeout 约 353–363ms（某次 353ms）、exceeded steps=2。

---

## 10. Step 6：outbox JSONL 与「主上下文只见五字段」

### 目标

子代理的中间步骤（每次 LLM 请求/响应、每次工具调用/结果、技能事件）只写各自的 `outbox/<agent_id>.jsonl`；主上下文只收到结构化五字段最终结果，不被中间 transcript 污染。

### 做了什么

**写入（`_run_agent` 里的 `outbox_emit`）**

```python
outbox_path = Path(self.outbox_dir) / f'{agent_id}.jsonl'
first_write = True
def outbox_emit(event_type, data):
    nonlocal first_write
    if event_type == 'llm.request':
        with self._lock:
            record.steps += 1
    line = {'ts': utc_now_iso(), 'agent_id': agent_id, 'type': event_type, 'data': data}
    mode = 'w' if first_write else 'a'
    with outbox_path.open(mode, encoding='utf-8') as handle:   # 每条事件开关一次文件
        handle.write(json.dumps(line, ensure_ascii=False, default=str) + '\n')
    first_write = False
outbox_emit('subagent.child.start', {...})   # 先记任务/深度/预算/模型
child = self._build_child(record)
child.run(record.task, emit=outbox_emit, run_id=agent_id, cancel_event=..., deadline=...)
```

- 每行一个完整 JSON（JSONL）：`{ts, agent_id, type, data}`；`ensure_ascii=False` 保留中文可读；`default=str` 处理不可序列化对象。**每条事件打开/写入/关闭一次（首条 `w`、后续 `a`），不长期占文件句柄**（Windows 上取消/超时后目录仍可清理/移动）；未 `fsync`。
- 一个 agent 一个文件、一个写者（它的 worker 线程），不需要文件锁；agent_id 唯一，不会重名。
- 写失败（`OSError`/`ValueError`）被吞掉，不让 outbox 故障反过来弄挂子代理（代价是可能缺轨迹）。
- **起跑闸门**：`_run_agent` 在写 outbox / 调 factory 之前就检查「已终态 / `cancel_event`」（**不看 `_shutting_down`**，否则 `cancel=False` 会误杀已启动任务），命中直接 return；因此 queued 被 cancel 或 `shutdown(cancel=True)` 取消时不会创建 outbox、不会调 `tool_factory`/`llm_factory`、不会发 `child.start`。
- 第一个事件是 `subagent.child.start`（含 task/depth/max_steps/timeout/model）；随后是子 Harness 的常规事件（`skill.*`、`llm.request`、`llm.response`、`tool.call`、`tool.result`、`assistant.message` 等）；若 Timer 已抢先终态，worker 补一行 `subagent.child.orphaned`。
- 真实运行 outbox 在 `config.OUTBOX_DIR = week12/outbox/`，id 形如 `live-<timestamp>-agent-001`；评测/测试用独立临时目录（见 Step 10），避免互相覆盖。

**不进入主上下文的东西**

- 子代理的 `messages`（中间 tool 结果/LLM 输出）永远不 append 到主 `messages`。
- 主事件日志里只有调度事件 `subagent.*`（`subagent.completed` 等事件 data 里会带五字段 `result`，给 UI/审计看；不是主上下文的消息）；子 `tool.call`/`tool.result` 只进 outbox。
- 编排工具返回结果也不带子结果正文：`spawn_agent` 只返回 id/status/预算等；`wait_agent` 只返回状态；`list_agents` 用 `include_result=False`（不返回 result 正文与 error）；只有完成通知带五字段 result。

**主上下文里能看到什么（V3 的判据）**

1. `spawn_agent` 工具结果（JSON 含 ok/agent_id/name/status/depth/max_steps/timeout/message）——不含任务结果；
2. 若干条 `role=user` 的「[子代理完成通知]」消息——每条含 `{agent_id, name, status, task, result}`，其中 `result` 就是五字段；**不含** `task` 以外的子过程内容（`task` 是主自己写的，用于对应）；
3. 主自己的工具结果/LLM 消息。

任何子代理中间工具返回的标记字符串都不应出现在主 `messages` 中——这是评测可以精确断言的隔离检查。

### 知识点

- **两个通道**：文件通道（outbox，可全量、可审计）与消息通道（主上下文，必须收敛）。很多实现失败在把这两个通道混在一起——日志全量回灌主上下文，或只留结果却没有过程可查。
- **JSONL**：一行一事件，首条 `w`、后续 `a`，每次写完关闭；逐行可解析，崩溃时已落盘的行仍在（未 `fsync`，掉电可能丢末尾几行）；文件按 agent 分开，天然避免并发写交错。
- **结构化五字段**：主模型拿到的是可推理的结论（summary）+ 元信息（status/steps/elapsed_ms），而不是一大段 transcript；这是「汇总」而不是「把子的上下文搬过来」。
- **summary 不是唯一证据**：中间过程的审计在 outbox，评测断言在 trace；主模型读不到不代表没有记录。

### 易错点

- 把子代理的 `emit` 直接接到主 `EventLog`，或完成后把子 `messages`/outbox 全文拼进通知 → V3 失败，主上下文爆炸，UI 还会把子步骤混进主时间线。
- 多个子代理写同一个 outbox 文件 / 追加写同一个文件 → 行交错、JSON 解不开；必须按 agent 分文件，单写者。
- JSONL 用 `indent=2` 或 `print` 多行写 → 一行不是完整 JSON，解析失败；必须 `json.dumps` 单行。
- outbox 打开/写入失败就让你看不到轨迹（本周单条写失败被吞、不阻断子代理；`_build_child`/factory 失败则走外层异常处理 finalize `failed`）——这是可观测性取舍，要在设计里明确。
- 以为「queued 被取消后仍会有一个空 outbox 文件」→ 不会：起跑闸门命中时 worker 直接 return，不创建文件（`test_shutdown_never_starts_queued_agents` / `test_cancel_queued_agent_never_starts`）。
- 在 spawn 返回/工具里把 `result` 提前暴露 → 结果还没产生；`list_agents` 用 `include_result=False` 防止泄漏未投递结果。
- 评测只检查 outbox 存在，不检查主上下文没有子中间内容 → 假 PASS；V3 要两边对照。

### 怎么验证

- V3（场景 3）：一个子代理内部调用带唯一标记的 mock 工具（如 `CHILD_SECRET_MARKER`），完成后检查：
  - 主子代理 outbox 文件里 `tool.result` 内容含该标记；
  - 主 `messages`/主上下文 dump 中不含该标记；
  - 完成通知中的 `result` 键集合恰好是五字段。
- 单测：`test_main_harness_gets_only_structured_result_and_outbox_keeps_intermediate`、`test_list_and_wait_tools_do_not_leak_result_summary` 通过；eval S2 实测 marker 只在子 outbox、主 messages 11 条且不含 marker/工具名。

---

## 11. Step 7：完成通知——下一轮注入、delivered 幂等、重复 finalize 去重

### 目标

子代理完成后，主 Harness 在「下一轮」拿到「完成通知 + 最终结果」作为新输入，可以继续 ReAct 汇总；每个 agent 的通知只投递一次；重复 finalize / 重复 drain 不重复注入。

### 做了什么（`SubagentManager.finalize` / `drain_notifications` / `Harness.run` / `format_subagent_notifications`）

**1）终态即入箱（没有单独的 inbox 列表）**

- 收件箱不是另一个容器，而是「状态表里 `status in TERMINAL_STATUSES and not delivered` 的 record」。
- `finalize()` 在锁内一步完成：检查是否终态 → 写 `status/finished_at/error/result` → 对 `cancelled/timeout` 置 `cancel_event` → `timer.cancel()` → 若持有槽位则 `slot_held=False`、`_active -= 1`（记 `released_slot`）→ `_cond.notify_all()` → 按终态映射事件名发事件（`completed→subagent.completed`、`failed→subagent.failed`、`timeout→subagent.timeout`、`exceeded→subagent.exceeded`、`cancelled→subagent.cancelled`，data 里带 `result` 五字段）→ 若 `released_slot` 再 `_dispatch_locked()` 补位 → 返回 True。
- 已是终态再调 `finalize`：发 `subagent.duplicate_ignored {agent_id, existing_status, incoming_status}`，返回 False；不改 record、不再入箱、不发终态事件。未知 id 直接返回 False。

**2）drain 是唯一出口（`drain_notifications`）**

```python
with self._lock:
    records = [r for r in self._records.values()
               if r.status in TERMINAL_STATUSES and not r.delivered]
    records.sort(key=lambda r: (r.finished_at or 0.0, r.id))
    for r in records:
        r.delivered = True
        notification = {'type': 'subagent.notification', 'agent_id': r.id, 'name': r.name,
                        'task': r.task, 'depth': r.depth, 'status': r.status,
                        'result': dict(r.result or {})}
        notifications.append(notification)
        emit('subagent.delivered', {agent_id, name, status, result})
    return notifications
```

- 锁内筛选 + 标记 `delivered=True` + 构造通知 + 发 `subagent.delivered` 事件；第二次调用时已经没有 `not delivered` 的终态，返回 `[]`。
- 排序 `(finished_at, id)`：先完成先投递，稳定可测。

**3）主 Harness 在每轮「下一轮」开头注入**

`Harness.run` 的 `for round_index in range(1, max_rounds + 1)` 循环里，在 `llm.request` **之前**：

```python
if self.subagent_manager is not None:
    self.subagent_manager.bind_emitter(emit)
    notifications = self.subagent_manager.drain_notifications()
    if notifications:
        injected = format_subagent_notifications(notifications)
        self.messages.append({'role': 'user', 'content': injected})
        self.last_subagent_notifications += len(notifications)
        emit('subagent.injected', {round, count, agent_ids, statuses, content: injected})
```

- 注入的是 **`role: 'user'` 消息**（不是伪造的 `tool` 消息）：它发生在工具调用之间/新一轮开始，语义是「Harness 给主模型的新输入」，模型据此继续 ReAct。
- 通知格式（`format_subagent_notifications`）：`[子代理完成通知]` 开头，说明有 N 个子代理结束、中间工具调用与工具结果没有进入主上下文；每个子代理一行 JSON：`{agent_id, name, status, task, result}`；结尾要求根据结果继续任务/向用户汇总。
- 事件：`subagent.delivered`（每个 agent 一条，在 drain 时）与 `subagent.injected`（每批一条，带轮次与 content）。
- 「下一轮」有三个落点：① 本次 run 的下一 LLM 轮（子代理在 main 干活期间完成）；② 主准备收尾时 `wait_on_finish` 挂起后进入的下一轮（见 Step 8）；③ `wait_for_subagents=False` 时，下一次 `run()` 的 round 1（主停子不停，见 Step 8）。

### 为什么这样是幂等的（复习重点）

- **重复 finalize**：worker 与 Timer（或 cancel 调用）可能都调 `finalize`。锁内「是否终态」判断 + 写入是原子的（`RLock`），只有第一个成功；第二个返回 False 并发 `duplicate_ignored`。→ 终态、`result`、终态事件各一次。
- **重复 drain**：`delivered` 标记在同一把锁内置 True 并取走记录；第二次没有可取的 → `[]`。→ `subagent.delivered` 每个 agent 恰一次。
- **主 Agent 不重复执行副作用**：通知只注入一次，`messages` 里只有一条对应 agent 的完成通知；模型不会因重复通知再次汇总/再次调工具。
- **`delivered` 先于注入**：代码在 drain 时就置位；所以极端情况下（注入前进程崩溃）通知会丢而不会重复——这是「at-most-once」的取舍；本周在内存内运行，没有跨进程持久化。

### 知识点

- **恰好一次投递**不是靠「小心别重复」，而是靠**锁内状态机 + 已投递标记**；结果可以被多次尝试产生（finalize 竞争），但投递只有一次。
- **事件与消息分离**：`subagent.delivered`/`subagent.injected` 是给审计/UI 的事件；真正进入 LLM 上下文的是那条 user 消息。
- **通知里带 `task`** 方便主模型把结果对应回子任务（主自己写过的任务文本）；`result` 严格保持五字段。
- **通知是「追加」而非「替换」**：主的历史（含已发出的最终回答/工具结果）仍保留；`messages` 顺序必须合法（assistant 无工具调用后可跟 user 通知）。

### 易错点

- worker 正常完成与 Timer 超时竞争，后写覆盖先写 → 状态从 completed 被改成 timeout（或反过来）；必须 CAS 式 finalize。
- 通知用了 `pop`/清空列表但忘了 `delivered` 标记（或相反）→ 下一轮重复注入或通知丢失；本周二者在同一锁内同时完成（标记 + 取出）。
- 通知只在 run 结束时发一次：子代理在 main 等待期间陆续完成时收不到 → 应在每轮开头都 drain（本周如此）。
- 把子代理中间 transcript 塞进通知 → V3 失败；通知只放五字段 result + 标识信息。
- 在 worker/后台线程里直接 `harness.messages.append(...)` → 主线程正在 `llm.chat` 读 messages，线程不安全且顺序不可控；必须走收件箱，由主线程在轮次边界注入。
- 多个通知拼成多条 user 消息还是合并一条？本周合并成一条（一次 drain 一批），带 N 条 JSON 行；两种都可，但要保证每个 agent 只出现一次。
- 忘记在 `run` 开头重置 `last_subagent_notifications` → 统计跨 run 累加。

### 怎么验证

- V4（场景 1/5 之一）：trace 中每个 agent 恰有一条 `subagent.delivered`；`subagent.injected` 的 `agent_ids` 覆盖全部；重复调用 `finalize`/`drain_notifications` 后 delivered 计数不变、drain 返回 `[]`；主模型（ScriptedLLM）在收到通知后继续 ReAct 并输出汇总。
- 单测：`test_notification_delivered_once_and_duplicate_finalize_ignored` 通过；eval S2 实测 `delivered_events=1`、second drain `[]`、duplicate finalize 返回 False、第二次 run 不重注入、`subagent.injected` 总计 1 次。

---

## 12. Step 8：Harness 接线——run(wait_for_subagents)、收件箱恢复、主停子不停

### 目标

把 manager 接进 `Harness`：主链路不阻塞；完成通知在正确时机注入；默认主收尾时等齐并汇总；支持「主先停、子继续跑、下次 run 收结果」；记录停止原因 `last_stopped`。

### 做了什么（`harness/harness.py`）

**1）构造参数（`Harness.__init__`）**

| 参数 | 默认 | 作用 |
|---|---|---|
| `subagent_manager` | `None` | 传了才启用子代理通知/等待；week11 行为完全不变 |
| `subagent_wait_on_finish` | `True` | run 结束时主模型想收尾、但还有子代理活跃/未投递时，是否挂起等齐再继续一轮 |
| `subagent_wait_timeout` | `None` | 等齐的上限（秒）；`None` 表示等到全部终态。到期仍有活跃 → 下一轮继续等/再问，直到子代理终态（受子代理自身 timeout 约束） |
| `denied_tools` | `{}` | 运行时拒绝映射（**硬闸门**）：工具名 → 错误码；先于 registry 查询，已注册同名工具也拒绝、不执行 |
| `tool_hook` | `None` | 执行已注册工具前的确定性校验 `(name, arguments, context) -> Optional[str]`；返回字符串＝拒绝原因 |

实例属性：`last_stopped`（是否因**工具轮预算** `max_rounds` 耗尽被截断）、`last_subagent_notifications`（本次 run 注入了多少条通知）、`last_rounds`（实际 LLM 轮次，含 final/等待/汇总轮）/`last_tool_calls`/`last_skills_loaded`（原有）。

**2）`run()` 的新参数与主流程**

```python
def run(self, user_input, *, emit=None, run_id=None,
        wait_for_subagents: Optional[bool] = None,
        cancel_event: Any = None, deadline: Optional[float] = None) -> str:
```

- `wait_on_finish = self.subagent_wait_on_finish if wait_for_subagents is None else bool(wait_for_subagents)`：单次 run 可覆盖默认（`--with-subagents` 的 CLI 用默认 `True`；测试/「主停」用 `False`）。
- `cancel_event` / `deadline`：供外部/manager 停止本次 run。`check_abort(stage)` 只在轮次安全点检查：每轮开始、LLM 返回后、**整轮工具全部执行并完成 `tool_call ↔ tool` 配对后**（`round-N-after-tools`）；cancel 命中 → 抛 `RunCancelled`；deadline 到 → 抛 `RunTimeout`。这样不会把残缺的消息序列留给下一次请求；这两个异常会传给调用方（子代理由 manager 捕获映射成 cancelled/timeout）。
- 循环每轮开头：`bind_emitter(emit)` → `drain_notifications()` → 有通知就注入 user 消息并 `subagent.injected`（详情见 Step 7）→ 发 `llm.request` → `llm.chat` → `check_abort` → 处理 `tool_calls` 或收尾。
- **`max_rounds` 口径（已修）**：`round_index` 是实际 LLM 轮次（含 final/等待/汇总轮）；`tool_rounds` 只统计带 `tool_calls` 的轮次，循环条件 `while tool_rounds < self.max_rounds`。模型 final 后因等待子代理而 `continue` 的收尾轮**不占工具预算**；fallback 的 `rounds` 用 `last_rounds`（实际轮次）。因此 `max_rounds=2` 时「spawn（1 个工具轮）→ 中间 final（不占）→ 等通知 → 最终汇总」可以正常完成（`test_waiting_for_subagents_does_not_consume_tool_round_budget`），不会因为「最后一轮 final 撞等待」就 fallback、把结果留在收件箱。

**3）收尾分支：`wait_on_finish`（核心，见 `Harness.run` 的 `if not calls:`）**

```python
if not calls:
    if (self.subagent_manager is not None and wait_on_finish
            and (self.subagent_manager.has_active()
                 or self.subagent_manager.has_undelivered())):
        self.messages.append(_assistant_history_message(message))   # 保留这版收尾草稿
        active_ids = self.subagent_manager.active_ids()
        emit('subagent.wait', {round, active: active_ids,
                               reason: 'main_final_deferred_until_subagents_done'})
        if active_ids:
            self.subagent_manager.wait_all(timeout=self.subagent_wait_timeout)
        continue      # 下一轮开头会 drain → 注入通知 → 再调模型 → 汇总
    self.messages.append(_assistant_history_message(message))
    emit('assistant.message', {...})
    return content
```

- 触发条件有两个：**还有活跃子代理**（`has_active`：queued/running）或**还有已终态但未投递的通知**（`has_undelivered`）。
- 主模型这一轮返回了最终回答（无 tool_calls），但 Harness 不把它当最终交付：先把这条 assistant 消息记入历史（它可能已经写了一半汇总），发 `subagent.wait`，调用 `wait_all()`；随后 `continue` 进入下一轮，开头 drain 注入完成通知，模型带着结果重新作答。
- `active_ids` 为空但 `has_undelivered` 为真（比如上一轮刚完成、还没投递）：不发 `wait` 的真实等待（`if active_ids` 跳过 `wait_all`），但依然 `continue`，下一轮注入后汇总。
- `wait_for_subagents=False`（或 `subagent_wait_on_finish=False`）：跳过整个分支，直接返回当前 `content`。子代理继续跑；结果留在收件箱。
- 注意：`wait_all()` 的返回值没有在 Harness 里使用；如果 `subagent_wait_timeout` 到期仍有活跃子代理，`continue` 后的下一轮会再次 drain/等待（模型若又 final 还会再等），直到子代理终态（受子代理自身 timeout 约束）；这些等待/汇总轮**不消耗工具轮预算**，不会触发 fallback。`--with-subagents` 用默认 `wait_timeout=None`，靠每个子代理自己的 timeout 收敛。

**4）`last_stopped`**

- 只有走到循环末尾的 fallback（**工具轮预算** `max_rounds` 用尽）才置 `True`，并追加 fallback 文本、发 `assistant.message {stopped: True, rounds: last_rounds}`。
- 子代理侧用 `child.last_stopped` 区分「正常完成」与「超步」→ `exceeded`（Step 5）。
- 主侧：`harness.last_stopped` 为 True 表示本次回答是截断 fallback（工具轮预算耗尽；注意等待/汇总轮**不再**占用预算，所以不会因为「等子代理」而 fallback）。属于正常完成时为 False；`RunCancelled`/`RunTimeout` 是抛异常，不靠 `last_stopped` 表达。

**5）主停子不停 / 恢复（两种「主停」）**

| 场景 | 怎么做 | 子代理命运 | 结果去哪 | 下次 run 怎么收 |
|---|---|---|---|---|
| 主 run 正常先返回（不等子） | `harness.run(q, wait_for_subagents=False)`（或构造时 `subagent_wait_on_finish=False`） | **继续跑**（manager 未 shutdown；线程 daemon 但进程还活着） | 完成后 `finalize` 入收件箱（`delivered=False`） | 下次 `harness.run(...)` 的 round 1 开头 drain → 作为 user 通知注入，`delivered` 置 True |
| 主 run 被外部取消/超时 | `harness.run(q, cancel_event=ev)` 或 `deadline=...` → 抛 `RunCancelled`/`RunTimeout` | **不联动取消**；manager 与子代理照常 | 同上 | 调用方捕获异常后，下次 `run()` 收件箱注入 |

- 关键代码事实：`Harness.run` 的 `check_abort` 只检查传入的 `cancel_event`/`deadline`，**没有**在任何地方调用 `manager.cancel_agent` 或 `manager.shutdown`；`reset()` 也只清主消息/计数，不清 manager 的 records 或 delivered 标记。所以主停不会连带杀子。
- 恢复时：`harness.run()` 先把新 `user_input` 追加为 user 消息，round 1 开头再把通知作为另一条 user 消息追加；模型这一轮能看到「新问题 + 之前子代理的完成通知」，继续汇总或据此回答。
- 进程退出则是另一回事：worker/Timer 都是 daemon，进程结束即被终止；「主停子不停」只在**同一进程、主 run 停而 manager/子线程仍存活**的语义下成立（见 Step 3 / Step 12 局限）。

**6）`reset()` 与多轮**

- `reset()` 重写 messages（system + 空历史）、清零 `last_rounds/last_tool_calls/last_skills_loaded/last_stopped/last_subagent_notifications`；不触碰 manager。
- 已终态但未投递的通知在 reset 后依然会在下一次 run 注入（它们是 manager 的状态，不是主消息）；已 `delivered` 的不会再来。

### 知识点

- **spawn 不 join，收尾可等齐**：官方要求「派发不阻塞主链路」；主已经干完/准备收尾时，等子代理完成并汇总不违背它。区别在于等待发生的位置：`spawn` 里等 = 同步化；`run` 收尾时等 = 汇总。
- **`wait_for_subagents` 是 run 级开关**：`True` 让一次 run 闭环（主模型能基于子结果给最终答复）；`False` 把汇总推迟到下一次 run，模拟「主停子不停」。
- **收件箱是 manager 的状态，不是主 messages**：这样主停/恢复、多线程写入、幂等投递才能统一在一个地方。
- **异常作为停止信号**：`RunCancelled`/`RunTimeout` 把「停止」从字符串/布尔提升为可传播的控制流，子 Harness 的调用方（manager）能精确映射终态；同时不污染正常返回路径。

### 易错点

- 在 `wait_on_finish` 分支里直接 `return content`（不等）或直接 `wait_all()` 后仍 `return content` 而不 `continue` → 主模型永远看不到通知、不会基于子结果汇总；必须把通知注入进下一轮再让模型作答。
- 等齐后忘了保留这版 assistant 草稿或忘了在下一轮消费通知 → 历史缺消息/旧结果覆盖新结果。
- 只在 run 开始 drain 一次 → 主等待期间完成的子代理通知要等到下次 run 才被看到；应在每轮开头 drain。
- `wait_for_subagents=False` 时误把 manager `shutdown()`/取消子代理 → 主停子也停，违背「主停子不停」。
- 主 run 被取消时把 manager 也 cancel → 同上；`check_abort` 只停自己。
- 把 `max_rounds` 当「LLM 总轮数」→ 错：它只数带工具调用的轮次，等待/汇总轮不占；但若模型一直调工具，工具轮预算耗尽仍会 fallback（`last_stopped=True`，`rounds` 用 `last_rounds` 实际轮次）。
- 多个并发 run 共用同一个 `Harness` 实例（Web 每会话一个 Harness，但同一会话上一条未完成不能发第二条；单测/评测注意每个场景新 Harness）→ messages 交叉；这是原有约束。
- 主 run 结束后后台 `finalize` 仍通过 `bind_emitter` 往最后一次绑定的 sink 发事件；如果调用方在 run 返回时就序列化 EventLog（trace），可能漏掉之后才到的 `subagent.completed`。`wait_for_subagents=True` 时不会；`False` 时要等 `manager.wait_all()` 后再取，或读 `manager.events_snapshot()`。

### 怎么验证

- 单测（`tests/test_subagents.py`）：
  - 主 spawn 一个延迟完成的子代理 → `run(q, wait_for_subagents=True)` 在子完成后返回，`last_subagent_notifications >= 1`，主 messages 含通知；
  - `run(q, wait_for_subagents=False)` 立即返回当前答案；等子完成后再 `run('还有呢？')` → 通知在 round 1 注入，`delivered` 计数仍为 1；
  - 主带 `cancel_event`/`deadline` 被停止 → 抛 `RunCancelled`/`RunTimeout`，子代理仍完成并可被后续 run 收集（主停子不停）；
  - `last_stopped`：工具轮预算用尽时为 True；等待/汇总轮不占预算；正常完成 False；子代理超步 → `exceeded`；`test_waiting_for_subagents_does_not_consume_tool_round_budget`（`max_rounds=2`：spawn → 中间 final → 等通知 → 最终汇总，不 fallback、`last_stopped=False`、injected=1）通过。
- 结果：`test_wait_for_subagents_false_returns_early_and_next_run_delivers`（首 run <0.3s 返回、子代理仍在跑且未注入；`wait_all` 后 `has_undelivered()` 为真；第二次 run 注入且 `last_subagent_notifications=1`、`delivered` 恰一次；第三次 run 不再注入）、`test_waiting_for_subagents_does_not_consume_tool_round_budget`、`test_llm_crash_marks_failed_and_main_still_finishes` 通过；`HarnessAbortHistoryTests`（3 个：预置 cancel 不调 LLM；多工具轮取消后 `assistant.tool_calls` 与 `role=tool` 仍一一配对、`len(llm.calls)==1`；denied_tools 硬闸门）通过；eval S1 的事件线断言已加强为 `spawn.call < echo A.call < echo B.call < 第一个 subagent.completed`，并验证第 5 轮 `subagent.injected` → echo C → 汇总，V4 每条通知恰一次。

---

## 13. Step 9：工具层——4 个编排工具、denied_tools、tool_hook、工具异常不炸循环

### 目标

让主模型通过普通工具调用管理子代理；工具失败/非法调用不炸主循环；提供确定性的入参守卫机制（加分项）。

### 做了什么（`harness/subagent_tools.py` / `harness/hooks.py` / `harness/harness.py`）

**1）四个编排工具（只注册到主代理）**

| 工具 | 参数（JSON Schema） | 行为 | 返回 `ToolResult.content` |
|---|---|---|---|
| `spawn_agent` | `task`（必填）、`name`、`max_steps`（1..50）、`timeout`（0.1..3600）、`model` | 调 `manager.spawn(..., depth=self.depth)`；**立即返回**，不等待 | JSON：`{ok, agent_id, name, status, depth, max_steps, timeout, message}` |
| `wait_agent` | `agent_ids?`（string[]）、`timeout?`（0.1..3600） | 不传 ids 且当前无活跃 → 立即返回；否则 `manager.wait(ids, timeout)` | JSON：`{ok, statuses: {id: {agent_id,name,status,steps,elapsed_ms}}, message}`；**不含 result 正文** |
| `cancel_agent` | `agent_id`（必填） | `manager.cancel_agent(id)` | JSON：`{ok, agent_id, status, previous_status, already_terminal}` 或 `not_found` |
| `list_agents` | 无 | `manager.list_agents(include_result=False)` | JSON：`{ok, agents: [snapshot 不含 result/error]}` |

- 工具描述就是给模型看的说明书：`spawn_agent` 明说「立即返回、不会阻塞等待结果、task 必须自包含、完成后通知注入下一轮、适合彼此独立可并行的子任务、有依赖的不要并行」；`wait_agent` 说「只返回状态，不返回结果正文，不要忙轮询」；`cancel_agent` 说「只取消指定一个，其他继续」；`list_agents` 说「不含未投递的结果正文」。
- `SpawnAgentTool` 的 `depth` 默认 0（主代理层）；真实运行里只有主代理注册它。若误装到子代理，`manager.spawn` 会因 `new_depth > max_depth` 拒绝。
- 每个工具返回 `ToolResult(content=json.dumps(...), data=result)`：`content` 进模型上下文，`data` 进 `tool.result` 事件的 `metadata`。
- `register_subagent_tools(registry, manager, depth=0)` 一次注册 4 个；`runtime` 只在 `enable_subagents=True` 时调用，并把它放在 `base_tools` 快照之后。

**2）运行时拒绝 `denied_tools`（`Harness.run`）**

- **判定先于 registry 查询**：`denied_code = self.denied_tools.get(name)`；命中就拒绝——**即使同名工具已注册**（`tool = None if denied_code is not None else registry.get(name)`），不执行、不调 `tool_hook`。返回结构化 JSON：`{"ok": false, "error": {"code": "depth_exceeded"|"not_allowed"|自定义, "message": "工具 … 在当前代理被运行时拒绝（denied_tools）"}}`，`ok=False`，`metadata={"denied": True, "error_code": code}`，额外发 `tool.denied {round, id, name, code}` 事件；随后照常发 `tool.result` 并补 `role=tool` 消息（不破坏 tool_call 配对）。
- 所以它是**硬闸门**，不是「未注册工具」的兜底：`test_denied_tools_is_a_hard_gate_even_for_registered_tool` 注册了 `echo` 仍配置 `denied_tools={'echo':'denied_for_test'}`，结果 `tool.result.ok=False`、`metadata.error_code=denied_for_test`、发 `tool.denied`、主消息含 `denied_for_test` 错误且没有 `echo:SHOULD_NOT_RUN`。子代理场景里「工具表不含编排工具」仍是第一道结构防线，`_build_child` 拒绝任何编排工具是第二道，硬闸门是第三/四道（即使误注册也拦）。
- 默认映射（`SubagentManager.DEFAULT_DENIED_TOOLS`）：`spawn_agent→depth_exceeded`，`wait_agent/cancel_agent/list_agents→not_allowed`；manager 把它传给子 Harness（主 Harness 的 `denied_tools` 为空）。

**3）`tool_hook`（`harness/hooks.py` 的 `ToolGuardHook` 是现成实现）**

```python
# 例：只允许 classify(level) 的 level 是 A/B/C
hook = ToolGuardHook({'classify': {'level': ('A', 'B', 'C')}})
harness = Harness(llm, registry, tool_hook=hook)
```

- 调用时机：在 `tool = registry.get(name)` 成功之后、`tool.execute()` 之前；签名 `(name, arguments, context) -> Optional[str]`；返回 `None` 放行，返回非空字符串＝拒绝原因。
- 被拒绝：不执行工具；`result_content` = JSON `{ok: false, error: {code: 'hook_blocked', message: reason}}`；`ok=False`；`metadata={'blocked_by_hook': True}`；`error=reason`；额外发 `hook.blocked {round, id, name, arguments, reason}`；照常发 `tool.result` + 回填 tool 消息，模型可据此改参数重试。
- Hook 自己抛异常：被捕获，`hook_reason='tool_hook 异常: …'`，同样按拒绝处理（不炸循环）。
- `ToolGuardHook` 的规则：`{工具名: {参数名: 允许值集合}}`；参数**缺失**时跳过（不报错，required 由 schema/调用方负责）；值不在集合里 → 返回中文原因（含允许值/实际值/未执行/请修正）；没配规则的工具直接放行。只做确定性校验，不调模型。
- 子代理也继承同一 `tool_hook`（`_build_child` 传给子 Harness），所以守卫对子代理的工具调用同样生效。

**4）异常处理（沿用并扩展原来的不变量）**

| 失败点 | 处理 | 结果 |
|---|---|---|
| `arguments` 不是合法 JSON / 不是对象 | `parse_error` | `[工具参数错误] name: …`；`ok=False`；不执行 |
| `denied_tools` 命中（无论工具是否已注册） | **硬闸门（先于 registry）**：不执行、不调 hook | 结构化 JSON `{ok:false,error:{code,...}}` + `metadata.denied/error_code` + `tool.denied` 事件 |
| 工具未注册且未被 deny | 原逻辑 | `[错误] 未注册的工具: name`；`ok=False` |
| `tool_hook` 抛异常/返回原因 | 拦截 | 结构化 JSON `hook_blocked` + `hook.blocked` 事件 |
| `tool.execute()` 抛异常 | `except Exception` | `[工具执行错误] Type: msg`；`ok=False`；附 `error` |
| 子 Harness 内部工具抛异常 | 子 Harness 同样的 try/except | 子模型继续决策；不影响主 |
| 子代理运行抛非取消/超时异常 | `_run_agent` 外层 `except Exception` | `finalize('failed', summary='子代理执行异常/调度异常…')`；主收到失败通知 |
| 子代理 `_build_child` 失败（如 tool_factory 返回含 spawn_agent） | 外层 except | `failed`，summary 写明原因 |
| 事件接收端（emit sink）抛异常 | `_emit_locked` 的 try/except 吞掉 | 不能反过来弄挂子代理生命周期 |

- 所有工具分支最终都会发 `tool.call` →（可选 `tool.denied`/`hook.blocked`）→ `tool.result` 并 append `role=tool`；主循环继续，不会因单个工具失败挂死。
- 子代理 `failed`/`timeout`/`cancelled`/`exceeded` 也会照常 `finalize` 并进入收件箱 → 主拿到明确状态，不会一直等。

### 知识点

- **薄工具层 + 厚 manager**：工具只做参数适配/序列化，队列/线程/取消/通知都在 manager；这样 manager 可以脱离 LLM 单测，工具也可以在 ScriptedLLM 下精确测试。
- **「拒绝」也要可观测、可回填**：不是抛异常让调用方崩，而是返回结构化错误给模型 + 事件给审计；模型能改参数重试，评测能断言拒绝发生。
- **hook 与 denied_tools 分工**：`denied_tools` 管「这个代理不该有这个工具」（能力边界，按名字）；`tool_hook` 管「这个工具有了这个参数不该执行」（确定性校验/审计）。
- **异常分级**：模型可恢复的（参数错、工具报错、被拒、hook 拦截）→ tool 错误结果；子代理级失败 → 终态 `failed` + 通知；主循环只在**工具轮预算** `max_rounds` 耗尽或外部停止时结束。

### 易错点

- 在 `SpawnAgentTool.run` 里调用 `manager.wait_all()` / `join()` 企图拿到结果 → 阻塞主链路。
- `wait_agent` 不传 `timeout` 又去等一个会卡很久/被模型误设大 timeout 的子代理 → 主当前轮被长时间占用（子代理自身 timeout 会兜底；也可在描述里引导别滥用）。
- `wait_agent` 超时后把子代理取消掉 → 语义错误：等待超时只是不等了，子代理继续跑，结果稍后通知。本周 `wait()` 超时只返回当前状态，不取消。
- `cancel_agent` 未知 id 抛异常、`spawn` 遇到非法预算抛异常 → 更好是结构化错误；本周 `spawn`/`cancel` 都返回 `{ok:false,error:{code,message}}`，工具层原样回填给模型。
- 以为 `denied_tools` 只拦未注册工具 → 错：它先于 registry 查询，已注册也会拒（`test_denied_tools_is_a_hard_gate_even_for_registered_tool`）；但也不能只靠它，工具表缺失 + `_build_child` 才是结构保证。
- `tool_hook` 写在 `tool.execute()` 之后 / 只检查 schema 不检查值 / 抛异常不处理 → 拦不住或炸循环；本周放在执行前并捕获异常。
- 被拒绝的 `tool_call` 不回填 tool 消息 → 下一次请求 400；本周所有分支都统一走 `tool.result` + append。
- 在工具里把 `list_agents` 写成 `include_result=True` 或自己拼 result → 泄漏未投递结果，破坏 V3/V4 的「只通过通知交付」。

### 怎么验证

- 单测：4 个工具的参数/返回值；`spawn_agent` 非空校验、预算范围校验；`cancel_agent` 未知 id / 终态幂等；`wait_agent` 无活跃时立即返回、带 timeout 的行为。
- `denied_tools`：子 ScriptedLLM 发 `spawn_agent` → `tool.denied` + `ok=False` + JSON `depth_exceeded`；主 Harness 若配了 `denied_tools` 同样生效；**硬闸门**：已注册 `echo` 仍被 `denied_tools={'echo':'denied_for_test'}` 拒绝（`test_denied_tools_is_a_hard_gate_even_for_registered_tool`）。
- `tool_hook`：`ToolGuardHook({'classify': {'level': ('A','B','C')}})`，传 `D` → `hook.blocked`、工具未真正执行、模型收到 `hook_blocked` 并可第二轮改 `A` 成功；hook 抛异常也被转成拒绝。
- 工具抛异常：主循环继续并最终返回；子代理内部工具异常只影响子结果，不炸主进程。
- 结果：`test_tool_guard_hook_blocks_invalid_and_allows_valid`（D 被拦、outbox 无 `classified:D`、B 通过）、`test_tool_error_becomes_tool_result_and_child_continues` 通过；eval S5 实测 `hook.blocked` 1 次、`hook_blocked` 结构化错误、B 放行。

---

## 14. Step 10：评测——5 个固定场景、V1–V7 断言、PASS/FAIL 与 `test_report.json`

### 目标

一条命令离线、确定性地跑完 5 个固定场景，覆盖 V1–V7；每个场景给出逐条 check 的 PASS/FAIL 与可复盘的 trace/metrics；任何场景异常或卡死都不能挂死主进程。

命令：`python -X utf8 scripts/eval_subagents.py`（在 week12 目录；不需要 API Key、不烧真实 token；Python 3.12.7）。

### 评测脚本怎么搭的（`scripts/eval_subagents.py`）

| 组件 | 作用 |
|---|---|
| `one_call` / `multi_call` / `final` | 构造 mock `LLMResponse`：调一个工具 / 同一轮调多个工具 / 直接给最终回答 |
| `ScriptedLLM` | **主代理**用的固定脚本 LLM：按顺序吐出预设响应，并记录每次收到的 `messages` 和 `tools`（用来证明通知确实进了主上下文） |
| `TaskRoutedLLM` | 每个子代理一个实例：按 task 文本里的关键字选该子代理的响应脚本，模拟不同子代理各自的 ReAct；脚本用完默认收尾 |
| `SleepTool` / `EchoTool` | 受控耗时（`time.sleep`）与普通主/子工具（V1/V2/V4） |
| `SecretNoteTool` | 返回带内部标记 `INTERNAL_ONLY_V3_SECRET_9f3a` 的结果，专门检验隔离（V3） |
| `FailingTool` | 永远抛 `RuntimeError('模拟上游 500…')`，检验工具异常不炸子循环（V7） |
| `ClassifyTool` | `classify_item(level)`，配合 `ToolGuardHook` 只允许 A/B/C（加分项） |
| `make_tool_factory(tools, registry_sink)` | 给 manager 的 `tool_factory`：每个子代理拿到一份只含普通工具的新 `ToolRegistry`；可选把工具名清单记到 `registry_sink`，用于断言子代理工具表不含编排工具（V5） |
| `EventRecorder` | 线程安全事件收集器（`seq/ts/type/data`）；主 Harness 的 `emit` 与 manager 的 `on_event` 都汇到这里，事件带墙钟时间戳，用于重放并发数/先后顺序 |
| `_make_main_harness` | 组装主 Harness：普通工具（默认 `EchoTool`）+ `register_subagent_tools` + `ScriptedLLM` + `subagent_manager` + `wait_on_finish=True` |
| `_clean_outbox(prefix)` / `_read_jsonl` / `_outbox_records` | 每个场景前清掉自己 prefix 的旧 outbox（`v1/v3/v5/v6/v7`），场景之间不串场；读取 JSONL 证据 |

每个场景返回 `{prefix, covers, checks, metrics, trace}`；`trace` 包含 `events`（主+调度器）、`agents`（manager 快照含 result）、`main_messages`（主上下文 dump）、`outbox_files` 清单，写到 `trace/s1…s5_*.json`。

**Runner（`_run_one` / `main`）的可靠性设计**：

- 每个场景在自己的 daemon 线程里跑，`thread.join(SCENARIO_TIMEOUT_SECONDS=25.0)`；超时 → 该场景 `passed=False`、check `scenario_finished_before_timeout=False`，继续下一个；场景抛异常 → 记录 traceback、`passed=False`，继续下一个。**主进程不挂死**。
- 场景内 `passed = all(bool(v) for v in checks.values())`；任一 check 失败即场景 FAIL。
- 验收点聚合：对 V1–V7，取所有 `covers` 含它的场景，**全部通过**才算该验收点 PASS（`all(...)` 且至少有一个覆盖场景）。
- `summary`：`scenarios_total/passed/failed`、`criteria_passed/total`、`verdict`（全部场景通过才 PASS）、`duration_ms`；退出码 0（全过）/ 1（有 FAIL）。
- 产物：`trace/test_report.json` + `trace/s1…s5_*.json` + `outbox/<prefix>-agent-NNN.jsonl`。

### 5 个固定场景（按当前脚本）

| 场景 | 覆盖 | 怎么演 | 关键 checks | 实测（某次运行示例；毫秒级抖动，以 `trace/test_report.json` 为准） |
|---|---|---|---|---|
| **S1** `s1_nonblocking_parallel.json` | V1、V2（checks 里也验了 V4 的 delivered once） | 主一轮 `multi_call` 派发 3 个子代理（北京/上海/广州，各 `sleep 2.8s`）；下一轮主调 `echo A`、`echo B`；再给一版“已派发”收尾（触发 `wait_on_finish` 等待）；通知注入后主调 `echo post-notification`；最后给汇总答案 | spawn 延迟 <100ms×3；spawn 状态 `running×3`；主 2 个 echo 都发生在最早子完成前；**`V1_timeline_spawn_tool_tool_then_completion` 现在真正断言事件顺序：`spawn.call < echo A.call < echo B.call < 第一个 subagent.completed`（不再只查全部 completed）**；并行区间重叠 ≥2（实测 3）；墙钟 <5s 且 < 子 elapsed 之和；每个 agent `delivered` 恰一次；通知在 post-notification 工具调用之前；最终答案含汇总 | 某次：`wall_ms=3125`（高负载；区间 2797–3125）；串行基线（3 个子 elapsed 之和）`8411–9384ms`；spawn 延迟 `0–2ms`（某次 `[0, 1, 1]`）；`max_simultaneous_running=3`；子 elapsed 约 `[3129, 3128, 3127]ms`（某次）；`injected_rounds=[5]`；final_answer=“三地调研汇总…” |
| **S2** `s2_isolation_delivery.json` | V3、V4 | 主派发 1 个“隔离测试”子代理；下一轮主先调 `echo('main-progress')` 继续做事（避免 1–3ms 快速子代理与主收尾的时序竞争）；子调 `fetch_secret_note`（marker）→ 只返回归纳结论；主收尾被推迟 → 通知注入 → 主给汇总；随后再 `drain_notifications()`、重复 `finalize()`、再跑一次 `run('再汇总一次')` | marker 在子 outbox、不在主 `messages`；主 dump 不含 `fetch_secret_note`；result 键恰五字段且不含 transcript/marker；主上下文只有 1 条“子代理完成通知”user 消息；主继续 ReAct 输出汇总；`delivered` 恰一次；第二次 drain 为 `[]`；重复 finalize 返回 False 且不增加 delivered；第二次 run 不再注入；outbox 含 `tool.result` 与 `llm.request` | `v3-agent-001`：steps=2、elapsed_ms 约 1–4（毫秒级，随重跑变化）；`main_messages_contain_secret=false`；主消息 11 条；outbox 8 个事件（child.start、2×llm、tool.call/result、assistant.message）；`delivered_events=1`；`injected_total_after_second_run=1` |
| **S3** `s3_depth_budget.json` | V5（+ V7 的 timeout） | 主一次派发 3 个子：**nested**（脚本先非法调 `spawn_agent`，收到拒绝后改直接作答）、**timeout**（`sleep 1.2s`，但 `timeout=0.35s`）、**exceeded**（不停 `echo`，`max_steps=2`）；另直接 `manager.spawn(depth=1)` 再试一次嵌套 | 子工具表不含 `spawn_agent` 及 4 个编排工具；nested 的 outbox 有 `tool.result` 且 `metadata.error_code=depth_exceeded`；manager 直接 `depth=1` 再派发被拒（code=depth_exceeded）且 `all_ids()` 不增加；timeout 终态/结果 status=timeout 且 elapsed<1500ms；exceeded 终态 status=exceeded 且 steps==2；3 个 delivered 各一次；nested 被拒后仍 completed；最终答案含 V5 汇总 | `wall_ms` 约 344–375（某次 359；高负载可到 ~375）；status `001=completed / 002=timeout / 003=exceeded`；steps `2/1/2`；elapsed 约 `4–6 / 353–363 / 2–6 ms`（某次 `6/353/6`）；`child_registries=[[sleep_tool, echo]×3]`；`direct_reject={ok:false, error.code:depth_exceeded, depth:2, max_depth:1}`；timeout_result 含“0.35s 未完成…不会静默丢失”；exceeded_result 含 fallback 文本 + steps=2 |
| **S4** `s4_concurrency_cancel.json` | V6 | 主一次派发 5 个 `sleep 1.2s` 子任务（前 3 个 running，004/005 queued）；下一轮**先** `cancel_agent(004)`（queued）**再** `cancel_agent(002)`（running）；主 final → 等待 → 汇总 | spawn 状态 `running×3 + queued×2`；按事件时间线重放并发峰值 ≤3 且 ==3；005 在槽位释放后 started；**004 从未 started**；`subagent.cancelled` 目标恰为 {002,004}；001/003/005 completed，002/004 cancelled；5 个 delivered 各一次且 result.status ∈ {completed,cancelled}；墙钟 <3s；最终答案含汇总 | `wall_ms` 约 1203–1219（某次 1219，最新约 1203–1218）；`spawn_statuses=[running,running,running,queued,queued]`；`cancel_order=[[v6-agent-004,cancelled],[v6-agent-002,cancelled]]`；`started_ids=[001,002,003,005]`；`max_simultaneous_running=3`（**状态级口径**）；elapsed 约 1.2s（001/003/005）、2–3ms（002）、0（004）；5 个 delivered |
| **S5** `s5_fault_tolerance_hook.json` | V7 + Hook 加分项 | 主派发 3 个子：**工具报错恢复**（先调 `failing_tool` 抛异常，再总结）、**崩溃测试**（子 LLM 第一次 `chat` 抛 `RuntimeError('mock LLM 崩溃…')`）、**Hook 校验**（先 `classify_item(level=D)` 被拦，再 `level=B` 通过）；主 spawn 后先调 `echo('main-progress')` 再收尾（消除快速子代理的时序竞争）；manager 配 `tool_hook=ToolGuardHook({'classify_item': {'level': ('A','B','C')}})` | 工具报错子 completed 且 outbox 有 `ok=false` 的 `tool.result` 含“模拟上游 500”；崩溃子 failed 且 result 含“mock LLM 崩溃”；failed 结果也 delivered；主最终回答含“容错汇总”；墙钟 <3s；`hook.blocked` 记录 D；被拦结果含 `hook_blocked`；B 放行且 `classified:B`；Hook 子 completed；3 个 delivered | `wall_ms` 0–16（无 sleep，毫秒级；随重跑波动）；status `001=completed / 002=failed / 003=completed`；steps `2/1/3`；elapsed 3–7ms；`hook_blocked_count=1`，reason=“参数 level 只允许 A/B/C，收到 'D'…”；`child_crash_outbox_event_types=[subagent.child.start, llm.request]`（崩溃在第一次 LLM 调用，没有 llm.response） |

**评测汇总**（`python -X utf8 scripts/eval_subagents.py`；多次复跑均 PASS、总时长约 5.3–5.6s（典型 ~5.3s，高负载时可到 ~5.6s）；磁盘上的 `trace/test_report.json` 始终是最近一次运行）：

```text
scenarios 5/5 passed; criteria 7/7 passed (V1–V7 全 PASS); verdict=PASS; duration≈5.3–5.6s（典型 ~5.3s；最近一次约 5.28s）
```

场景 checks 数为 10 + 12 + 10 + 11 + 10 = 53 条，全部为 true。`trace/` 下 5 个场景 trace 与该报告一起落盘；`outbox/` 下 `v1-/v3-/v5-/v6-/v7-agent-*.jsonl` 是各场景的子代理轨迹。

### 这次评测里真实踩到的坑（比结论更值得看）

1. **S4 取消顺序**（初版报告 12:29:59 FAIL → 修正后 12:30:11 PASS，随后多次复跑（含 verifier 修复后的最终版）均 PASS）：
   - 初版在第二轮先 `cancel_agent(v6-agent-002)`（running）再 `cancel_agent(v6-agent-004)`（queued）。`cancel_agent` 对 running 会立刻 `finalize('cancelled')` → **释放槽位 → `_dispatch_locked()` 让队首 004 起跑**；于是随后取消 004 时它已是 running 且已经 started，check `V6_cancelled_queued_agent4_never_started` 为 false，5 场景里 4 过 1 挂、verdict=FAIL。
   - 结论：这不是 manager 的 bug，而是「running 取消立即释放槽位、队列立即补位」的语义必然结果。要测「queued 取消后不启动」，**必须先取消排队中的 004，再取消 running 的 002**（脚本里也写了注释说明）。修正后 `started_ids=[001,002,003,005]`，004 从未启动。
   - 这段值得记住：**事件顺序会改变并发结果**；写多线程测试时，如果断言依赖「某任务没跑」，要先确认它被取消时还处在 queued。
2. **timeout 的「状态收敛」与「线程退出」不同步**：S3 的 timeout 子代理 `timeout=0.35s`、工具 `sleep 1.2s`。Timer 在 0.35s 把状态置 `timeout`、释放槽位、发通知；子线程要等 `sleep(1.2)` 返回后才在下一个检查点退出，所以 `elapsed_ms≈353–363`（某次 358；≈0.35s 状态收敛），而不是 1200ms。V5 断言用 `<1500ms` 检查的是「状态按时收敛」，不是「线程被杀掉」。
3. **毫秒级场景的墙钟不可当主指标**：S5 没有 sleep，`wall_ms` 在 0–16ms 之间（某次 16ms、某次 0.0）；这不是没跑——checks 全 true、子代理 elapsed 只有 3–7ms。看报告要看 checks/metrics，不要只看墙钟。
4. **快速子代理的时序竞争（S2/S5）**：子代理 1–4ms 就完成；如果主在 spawn 后立刻收尾，通知在第 2 轮还是第 3 轮注入取决于谁先到，脚本化响应会被消费到不同轮次。修法：S2/S5 的脚本在 spawn 后加一轮 `echo('main-progress')`（主代理继续做事），既符合官方「主继续做别的事」，又让通知稳定在收尾之前注入。
5. **崩溃子的 outbox 只到 `llm.request`**：S5 的 crash 子代理第一次调 LLM 就抛异常，outbox 里是 `[subagent.child.start, llm.request]`，没有 `llm.response`/`assistant.message`；但 `_run_agent` 捕获异常后 `finalize('failed')` 仍产生五字段 result 并投递，主正常收尾。这说明「子代理崩溃」不等于「调度器/主进程崩溃」。

### 知识点

- **场景（scenario）与验收项（criteria）解耦**：一个场景可覆盖多个 V（S1→V1+V2，S2→V3+V4），一个 V 也可由多个场景覆盖（V7→S3+S5）；聚合规则在 `criteria` 里显式写清，避免「某条 V 没场景测」被漏掉。
- **断言基于可观察证据**：事件时间线重放（并发峰值、先后顺序）、outbox JSONL（子过程）、主 `messages` dump（隔离）、manager 快照（状态/result）——不读私有变量，失败时 trace 能复盘。
- **评测层容错**：每场景独立 daemon 线程 + 25s join 超时 + 异常捕获，保证「故意超时/工具报错/LLM 崩溃」只让对应场景 FAIL，不影响其余场景，也满足 V7「崩溃或异常不挂死主进程」。
- **阈值有物理意义**：V1 的 100ms 对应「spawn 不干重活」；V2 的 5s 对应「3 个 2.8s 子任务并行而非串行 8.4s」；V5 的 1.5s 对应「0.35s 超时按时收敛」；S4 的 3s 对应「两波 1.2s 内的 sleep + 取消补位」。

### 易错点

- 取消顺序/断言假设错误（见坑 1）——先想清楚 queued/running 被取消时的状态与槽位行为。
- 场景间共享 outbox 前缀/不清旧文件 → 读到上次的文件、断言假通过/假失败；本周 `_clean_outbox(prefix)` + 每场景独立 prefix。
- 评测阈值为本机调过：机器很慢/负载高时 S1 的 2.8s 子任务 + 调度可能逼近 5s；不要靠放宽阈值掩盖调度串行化。
- 场景线程超时后仍在后台跑（daemon 无法强杀，和 Step 5 同一道理）；它可能继续写 outbox。报告已判 FAIL 并继续下一个场景，收尾时留意残余线程。
- 只打印 PASS 不落盘 trace/报告 → 无法复盘；本周 trace + test_report.json 全落盘。
- 用真实 LLM 做评测 → 不可复现、烧钱、受限流；本脚本全 mock。
- 只看 `verdict` 不看 `checks`：V4 的 `delivered once` 也在 S1 checks 里，但 `criteria` 的 V4 只归到 S2——要理解 covers 映射，别误读。

### 怎么验证

```powershell
python -X utf8 scripts/eval_subagents.py
Get-Content trace\test_report.json -Encoding UTF8 | Select-String 'verdict|criteria_passed|scenarios_passed|duration_ms'
Get-ChildItem trace,outbox | Select-Object Name,Length | Format-Table
```

- 最新实际结果（上面已写）：**5/5 场景、7/7 验收项、PASS、总时长约 5.3–5.6s（典型 ~5.3s）**；退出码 0；`trace/s1…s5` 与 `outbox/v*` 存在。
- 计时类指标（墙钟、elapsed_ms）每次运行会抖动几毫秒到几十毫秒，高负载时更明显（例如 S1 墙钟 2797–3125ms、S3 timeout elapsed 353–363ms、S4 墙钟 1203–1219ms；个别复跑总时长达 ~5.6s）；`trace/test_report.json` 是最新一次运行的权威记录，本文数字标注为「某次」或范围。

<!-- STEP10END -->


---

## 15. Step 11：mock 与真实 LLM 的取舍；`main.py --with-subagents`

### 目标

说清楚哪些结论由确定性 mock 支撑、哪些由真实 LLM 演示支撑；真实运行走通但不把它当稳定断言。

### 两种运行方式

| | 确定性单测 / 场景评测（mock） | 真实 LLM 演示（live） |
|---|---|---|
| 入口 | `python -X utf8 -m unittest discover -s tests -v`；`python -X utf8 scripts/eval_subagents.py`；`python -X utf8 demo/demo_subagents.py` | `python -X utf8 main.py --with-subagents --once "…"` |
| LLM | 脚本化假 LLM（按预设返回 tool_calls / 最终回答） | 火山方舟 `deepseek-v4-1-flash-1214-261214`（`config.MODEL`，可用 `--model` 或子代理 `model` 覆盖） |
| 子任务耗时 | 受控 mock 工具（如 `sleep` 3s、可协作取消的分片 sleep） | 真实 web_search / 技能脚本 / 模型思考，耗时波动 |
| 证明什么 | 调度语义：非阻塞、并行、隔离、幂等、深度/预算/取消、不挂死 | 端到端可用性：模型能读懂 4 个工具、主动派发、等待/汇总；真实 outbox 与 trace 可审计 |
| 不能证明什么 | 真实模型会不会在合适时机 spawn、task 写得好不好、总结质量 | 不能作为 V1–V7 的稳定 PASS/FAIL 判据（模型可能这次不 spawn、下次多 spawn；时序/耗时不可控） |
| 成本/稳定性 | 零 token、离线、可重复（秒级） | 消耗 token、受 TPM/限流/网络影响；结果只能按当次运行记录 |

### 真实运行怎么装配（`main.py --with-subagents`）

```powershell
# 全写形式（--once 可换任意任务）：
python -X utf8 main.py --with-subagents --once "请同时派 3 个子代理，分别调研北京、上海、广州最近三天的新闻。每个子代理用 web_search 查证后返回 2-3 条要点；你派发后先做别的事，最后汇总三地结果。" `
  --trace-out outputs\logs\live-subagents-20270101.json `
  --save-answer outputs\logs\live-subagents-20270101-answer.md

# 便捷入口：--subagent-demo 隐含 --with-subagents 并使用内置的同一三城 query（run_all.ps1 的 [4/4] 用它，ps1 保持 ASCII-only）
# 注意：本次记录的 live 实跑用的是上面的 --with-subagents --once 形式；--subagent-demo 的接线只用离线 mock 验证过，未单独再跑一次 live
python -X utf8 main.py --subagent-demo `
  --trace-out outputs\logs\live-subagents-20270101.json `
  --save-answer outputs\logs\live-subagents-20270101-answer.md
```

- `main.py` 的 `--subagent-demo`：置 `with_subagents=True`；若未给 `--once` 且不是 `--news`，使用内置 `_DEFAULT_SUBAGENT_QUERY`（就是上面那条三城 query）。`--with-subagents` 本身仍可用任意 `--once` 任务。**口径说明**：2027-01-01 记录的 live 实跑命令是 `--with-subagents --once "<三城 query>"`；`--subagent-demo` 是内置同一 query 的便捷入口，接线（参数解析/隐含开关/内置 query）用离线 mock 验证过，但未单独用 `--subagent-demo` 再跑一次 live。
- `run_all.ps1`（week12 版）：`[1/4]` `python -X utf8 -m unittest discover -s tests -v`（当前 160 个）；`[2/4]` `node --check web\app.js` 与 `scripts\ui_smoke.mjs`（无 node 则跳过）；`[3/4]` `scripts/eval_subagents.py` + `demo/demo_subagents.py`；`[4/4]` 可选 live：`main.py --subagent-demo --trace-out outputs\logs\live-subagents-<date>.json --save-answer ...-answer.md`。`-SkipLive` 跳过 live（实测 exit 0，约 16s）；`-SkipTests` 跳过单测/语法检查；脚本文案不再写死测试数量。

- `parse_args` 的 `--with-subagents` 传给 `build_components(..., enable_subagents=True)`：
  - 主代理注册 `web_search`（有 DeepSeek Key）+ 技能三工具 + 4 个编排工具；
  - 创建 `SubagentManager`：`_child_llm_factory` 每个子代理新建 `LLMClient`；`_child_registry_factory` 只给「编排工具注册之前」的基础工具；`system_prompt=config.SUBAGENT_SYSTEM_PROMPT`；`max_depth=1`、`max_active=3`、`default_max_steps=6`、`default_timeout=120.0`、`outbox_dir=week12/outbox`、`id_prefix='live-<YYYYMMDD-HHMMSS>'`；
  - 主 system prompt 追加 `config.SUBAGENT_MAIN_HINT`（何时派发、task 自包含、不要忙轮询、最终回答要汇总并如实说明失败/超时/取消）；
  - `Harness(..., subagent_manager=spec.subagent_manager, subagent_wait_on_finish=config.SUBAGENT_WAIT_ON_FINISH)`（默认 True）；
  - CLI printer 额外打印 `subagent.spawned/started/rejected/delivered/injected/wait/completed?/failed/timeout/exceeded/cancelled` 与 `hook.blocked`/`tool.denied`；
  - 产出的 `outbox/live-<timestamp>-agent-00N.jsonl` 是每个子代理的完整轨迹；`--trace-out` 是主事件轨迹。
- **真实运行实测（2027-01-01 12:32:33–12:33:02，单次；lead 执行）**：`main.py --with-subagents --once "<三城 query>"`（不是 `--subagent-demo`）跑了一次三城调研，产物如下：
  - 主 trace：[outputs/logs/live-subagents-20270101.json](outputs/logs/live-subagents-20270101.json)（36 条事件）；最终回答：[outputs/logs/live-subagents-20270101-answer.md](outputs/logs/live-subagents-20270101-answer.md)（4,314 字符）。
  - 子代理轨迹：`outbox/live-20270101-123233-agent-001.jsonl`（北京，152,900 B / 10 行）、`-002.jsonl`（上海，232,046 B / 14 行）、`-003.jsonl`（广州，254,545 B / 14 行）。
  - Key 来源：`ARKCLI_ENV`（方舟）+ `DEEPSEEK_KEY`（web_search）；模型 `deepseek-v4-1-flash-1214-261214`。
  - query（trace 的 `query` 字段）：「请同时派 3 个子代理，分别调研北京、上海、广州最近三天的新闻。每个子代理用 web_search 查证后返回 2-3 条要点；你派发后先做别的事，最后汇总三地结果。」
  - 事件线（UTC）：第 1 轮 `llm.response` 返回 3 个 `spawn_agent`（04:32:39.855）→ 3 个子代理依次 `running`（04:32:39.856–858；模型给每个子代理 `max_steps=6, timeout=90`）→ 主第 2 轮在 04:32:41.140 / 41.492 调 2 次 `web_search`（**此时子代理仍在跑**）→ 第 3 轮 04:32:42.818 调 `wait_agent(timeout=120)` → 子代理完成：002 上海 04:32:48.382（steps=3，8,526ms）、001 北京 04:32:49.300（steps=2，9,445ms）、003 广州 04:32:49.456（steps=3，9,600ms），全部 `completed` → 04:32:49.457 第 4 轮 `subagent.injected`（3 条）→ 04:33:02.865 最终回答。
  - 观测：4 轮 LLM、6 次工具调用（3 `spawn_agent` + 2 `web_search` + 1 `wait_agent`）；总耗时约 29.7s；3/3 子代理 `completed`、0 failed/timeout；子代理 steps 为 001 北京=2、002 上海=3、003 广州=3，elapsed 分别 9,445 / 8,526 / 9,600ms；3 条 `subagent.delivered`（第 4 轮 `subagent.injected` 一次注入）；主回答 4,314 字符，给出三地要点与来源链接，并如实标注个别条目「事件发生时间与稿件发布时间相差一天」；`skills=[]`（未触发 daily_news，week11 技能能力保留但未参与本次任务）。
  - 本次 `spawn_agent` 的 `max_steps=6, timeout=90` 是模型显式给子代理的预算（默认 `SUBAGENT_TIMEOUT=120s`，模型覆盖为 90s）。
  - **口径**：以上只是**这一次**真实运行的观测，模型的行为/耗时/输出不可复现为固定断言；之后重跑 live 会用当天日期覆盖 `outputs/logs/live-subagents-<date>*`，以最新 trace 与 README 引用为准。
- Web 服务（`server.py`）调用 `build_components(model)` 未开启 `enable_subagents`，前端也没有渲染 `subagent.*` 事件——本周 Web 仍保持 week11 的技能/新闻功能；子代理能力通过 CLI、评测脚本和 `demo/` 展示（见 Step 12 局限）。

### 为什么真实 LLM 不能替代自动评测

- 模型行为不确定：可能不调 `spawn_agent`、可能串行派发、可能等待后不汇总、可能重复派发——每次运行不一样，无法写稳定的 100ms/5s 断言。
- 时序不可控：真实 LLM 的思考/网络延迟远大于调度开销，V2 的并行墙钟断言会被模型延迟淹没。
- 成本与限流：评测若依赖真实 API，复跑要花钱、可能 429；`tests/` 必须离线。
- 反过来，mock 不能证明 prompt/工具描述写得好、模型会用；所以真实运行是必要的演示，但它只记录「这一次」的结果与 trace，不写进 PASS/FAIL 计数（除非单独标注 live 验证）。

### 知识点

- **测试金字塔**：单测（模块不变量）→ 场景评测（调度语义，mock）→ 真实 LLM 冒烟（可用性/prompt 质量）。三层回答不同问题，不能互相冒充。
- **工具描述是接口的一部分**：`spawn_agent.description` 明确「立即返回、结果稍后通知、task 自包含、适合独立可并行任务」；`SUBAGENT_MAIN_HINT` 明确汇总要求；真实运行是在检验这些文字是否把模型引导对。
- **mock 子任务要「可控但不作弊」**：脚本化主 LLM 在 spawn 后要安排至少两次普通工具调用（V1）；子任务用固定时长的 sleep 来验证并行（V2）；不能让 mock 主代理直接返回「已完成」绕过真实调度。

### 易错点

- 拿 mock 全绿宣称「真实 LLM 也稳定这样」；或拿一次真实运行模型没 spawn 就断定机制失败——都不对。
- 把已记录的 live 说成是 `--subagent-demo` 跑的 → 实际是 `--with-subagents --once` 三城 query；`--subagent-demo` 接线只用离线 mock 验证过，未单独跑 live。
- 真实运行不带 `--trace-out`，事后只剩终端输出，无法审计事件顺序；建议总是保存 trace + outbox。
- 子代理 `model` 覆盖：`spawn_agent(model=...)` 会传给 `llm_factory`；不传则用主 `--model`/`config.MODEL`；如果换了一个不支持工具调用/上下文太小的模型，子代理可能失败——属于模型能力问题，不是调度器问题。
- 真实运行默认 `max_steps=6`、`timeout=120s`：子任务太大或 web_search 慢时可能 timeout/exceeded；演示前把 task 写小，或显式传 `max_steps`/`timeout`（上限 50 步 / 3600s）。
- `outbox/` 里真实运行文件名带时间戳前缀；同一秒启动两个进程理论上可能重名（同进程内 manager seq 保证唯一）；评测/测试用独立目录避免互相覆盖。

### 怎么验证

- 离线：`python -X utf8 -m unittest discover -s tests -v` → `Ran 160 tests` / `OK (skipped=2)`，约 9 秒（8–10s；lead 9.1s；docs 复跑 8.973s）；`scripts/eval_subagents.py` → 5/5 场景、7/7 验收项、PASS、约 5.3–5.6s（典型 ~5.3s；最近一次约 5.28s，以报告为准；见 Step 10）。
- demo：`python -X utf8 demo/demo_subagents.py` → `DEMO PASS`，产物 `demo/demo-output.json`（`all_passed=true`）：三城演示墙钟约 0.6s（某次 594ms、重跑 610ms）、3 个子代理各约 603–604ms、`raw_marker_only_in_outbox=true`、`delivered_events=3`；主停子不停演示首 run 返回 0ms、主返回瞬间子代理状态 `running`、wait 后 `completed`、第二次 run 收到通知并汇总、`injected=1`、`delivered=1`、`bonus_passed=true`。
- live：`--with-subagents` 实跑（2027-01-01 12:32:33–12:33:02）：trace 中 `tool.call` 有 3 个 `spawn_agent`（第 1 轮）、2 个 `web_search`（第 2 轮，早于子代理完成）、1 个 `wait_agent`（第 3 轮）；`subagent.spawned/started/completed/delivered` 各 3 条、`subagent.injected` 1 条（第 4 轮，3 个 id）；主最终回答 4,314 字符并汇总三地结果；`outbox/live-20270101-123233-agent-00{1,2,3}.jsonl` 存在。详见上文。

---

## 16. Step 12：收口——测试、文档、局限与未做项

### 目标

交付可用、可复现、边界讲清楚的作业：代码 + 自动评测 + 真实演示 + 文档，并把「没做什么」写明白。

### 做了什么

- 新增 `harness/subagents.py`、`harness/subagent_tools.py`、`harness/hooks.py`；改造 `harness/harness.py`（通知注入、`wait_on_finish`、**`denied_tools` 硬闸门（先于 registry）**、`tool_hook`、`RunCancelled`/`RunTimeout`、`last_stopped`、**`max_rounds` 只数带工具调用的轮次 + fallback `rounds=last_rounds`**、**安全点 `check_abort`（整轮工具配对后）**）、`harness/__init__.py`、`runtime.py`、`config.py`、`main.py`；`_build_child` 拒绝全部 4 个编排工具；
- `subagents.py` 修复 shutdown（`_shutting_down` 拒新派发 + `_halt_dispatch` 仅 cancel=True 禁止补位；`cancel=False` 既有队列排空；起跑闸门查终态/cancel；shutdown 后 `spawn` 返回 `shutting_down`）、timeout 误标（`_on_timeout` 直接 finalize timeout，不提前 set cancel_event）、timeout 有限数校验（NaN/±inf → `invalid_budget`）、outbox 每条事件开关文件；
- 新增 `scripts/eval_subagents.py`（5 个固定场景、V1–V7 断言、`trace/test_report.json`；S1 时间线断言已加强为真实事件顺序）与 `tests/test_subagents.py`（27 个新测试，全量 160）；
- 新增 `demo/demo_subagents.py`（三城调研 + 主停子不停两个演示）与证据 `demo/demo-output.json`；
- `run_all.ps1` 更新为 week12 流程（unittest → eval → demo → 可选 live），`main.py` 新增 `--subagent-demo`；
- 真实运行产物（trace / answer / outbox）落盘；`README.md` 按 week12 重写（作业目标、环境、目录、数据、复现、结果、结论与失败分析、产物、已知限制、约 300 字复盘）；`TECHNICAL.md` 保留 week11 底座内容并加 banner 指向本周文档；
- 按 AGENTS.md 约定：不写 worklog、不动别人的目录、不 `git add -A`；本周无权重/大产物，无需 artifacts。

### 局限与未做项（如实写，不夸大）

| # | 限制 / 未做 | 说明 |
|---|---|---|
| 1 | **未做失败自动重试**（加分项） | 子代理 `failed`/`timeout`/`exceeded`/`cancelled` 直接作为终态通知主模型，由主模型决定是否重新 `spawn_agent`；manager 不自动重试。官方/拓展都没把重试列为必须。 |
| 2 | 未做子代理之间的通信/协商、未做 Multi-agent 对等协作 | 只有主代理是编排者与汇总者；子代理之间、子代理与主之间不共享上下文；子代理不能再生子（depth=1）。这符合官方「只派发一轮」。 |
| 3 | 状态/收件箱只在进程内存 | `SubagentManager` 的 records/queue/delivered 不落盘；进程重启后历史与未投递通知丢失（outbox 文件还在，但不会被重新投递）。没有跨进程恢复。 |
| 4 | daemon 线程随进程退出而终止 | 「主停子不停」只在**同一进程、主 run 停而进程仍存活**时成立；Ctrl+C / 进程退出时子代理被终止，不能保证把结果写入收件箱。 |
| 5 | 协作式取消/超时不能强杀线程，且只在安全点生效；**状态级并发 ≠ 真实在途** | Timer 按时置 `timeout`/`cancelled` 并释放槽位，但如果子代理卡在 LLM HTTP（`LLMClient` 默认 timeout=120s）或长工具（技能脚本 timeout=180s > 子代理默认 120s）里，旧线程要等阻塞调用返回才真正退出。**状态级并发**：running/queued 槽位（及事件时间线重放的峰值）≤ `max_active=3`；**真实在途**线程/工具可短暂超过 3，取消/超时后副作用仍可能完成。取消检查只在轮次安全点（每轮开始 / LLM 返回后 / 整轮工具配对后）：一轮多工具会先全部执行完再停（为了不破坏 `tool_call ↔ tool` 配对），所以一轮多工具/长工具期间取消会延迟生效。`shutdown` 的闸门保证不再启动 queued，但不能强杀在途线程。timeout→cancelled 竞态已修（`_on_timeout` 直接 finalize timeout、`finalize` 同锁置 cancel_event），有确定性测试。 |
| 6 | 没有 token 预算/成本上限 | `max_steps` 是**工具轮预算**（子 Harness 的 `max_rounds`，只数带工具调用的轮次；`steps` 统计实际 LLM 轮数）、`timeout` 是墙钟预算；都不限制 token/费用，子代理可能单轮吃很长上下文。 |
| 7 | 未做 per-agent 独立工具集（仅按 depth 给同一套子工具） | `tool_factory(depth)` 预留了按 depth 定制能力，但真实运行对所有子代理给同一套基础工具（web_search + 技能工具）；「子代理 A 用搜索、子代理 B 只读文件」未做。 |
| 8 | 未做子代理的模型/预算对照矩阵 | 机制支持 `spawn_agent(model=..., max_steps=..., timeout=...)`：`model` 原样传给 `llm_factory`，每子代理独立 `LLMClient`；`test_per_agent_budget_and_model_are_forwarded` 验证透传。但真实运行没有做「便宜模型 vs 强模型」的对照实验；2027-01-01 三城演示全部用默认模型（`model=null`）。 |
| 9 | 技能继承是「工具继承、索引不继承」 | 子代理可调 `load_skill` 等工具，但子 Harness 不传 `skill_registry`，没有技能索引自动注入/规则自动加载；AGENTS.md 也不继承。需要技能时要在 task 里写清或由主把相关正文写进 task。 |
| 10 | Web UI 未接子代理 | `server.py` 仍用 `build_components(model)`（`enable_subagents=False`），前端没有 `subagent.*` 事件卡片；子代理运行靠 CLI/评测完成，trace 用 JSON 查看。 |
| 11 | 评测是固定自建场景，不是公开基准 | 5 个场景使用脚本化 LLM 与受控 mock 工具，断言阈值（<100ms、<5s 等）针对本机环境；负载高时墙钟抖动明显（曾见 5.28s→5.6s）；没有多次统计/置信区间；**仓库内未收录压测脚本**；独立验证者在临时目录做过 12 组并发/隔离/取消/回收/幂等压力测试（发现 5 项并已修复，见下），未入库。 |
| 12 | 真实 LLM 演示为单次运行 | 2027-01-01 三城调研：3/3 completed、约 29.7s、回答 4,314 字符（见 Step 11）；模型输出、是否 spawn、耗时、成本随运行变化，只作为 live 证据记录，不进入 PASS/FAIL 稳定性结论；未做多次均值或成本统计。 |
| 13 | outbox 不轮转、不清理、非 fsync 持久 | 每个 agent 一个 `.jsonl`，每条事件打开/追加/关闭（首条 `w`、后续 `a`），不长期占句柄；未 `fsync`，断电/崩溃可能丢末尾几行；不轮转不清理，历史运行文件会累积。 |
| 14 | 子代理 `steps` 口径是 LLM 轮数 | 不是工具调用次数；一轮内多个 tool_calls 只算 1。用 `last_tool_calls` 若要统计工具次数需另记。 |
| 15 | `subagent_wait_timeout` 未在 CLI 暴露 | `Harness` 支持该参数，但 `main.py` 未加 CLI 开关；`--with-subagents` 默认等到全部终态（靠子代理自身 timeout 收敛）。若 `wait_timeout` 到期仍有活跃子代理，会继续等待/再问直到子代理终态（等待轮不占工具预算）；`wait_agent(timeout)` 超时只停等、不取消子代理。 |
| 16 | 多会话共享 manager 未做 | 每个进程/装配一个 manager；`server.py` 多会话共用 `build_components` 的同一 registry/manager 的话需要额外设计；本周子代理能力不接 Web。 |
| 17 | 仓库内未收录压测脚本/大规模长时间测试 | `max_steps_limit=50`、`max_timeout=3600`、`max_active` 可配，但评测只到 4–5 个子代理规模；独立验证者曾在临时目录做 12 组并发/隔离/取消/回收/幂等压力测试（未入库，修复 5 项）；更大规模/长时间的内存/线程增长未测。 |

> 一条总原则：**官方要求 + V1–V7 的确定性机制都做了并自动验证；加分项只做了「主停子不停」「tool_hook 入参校验」「每子代理可指定 model」；失败重试、多模型对照矩阵未做。** 不要把这些未做项写成已完成。

### 怎么验证

- 对照 §17 的文件清单逐项存在；`tests/` 与 `scripts/eval_subagents.py` 的结果见 §18；README 已按 week12 重写，其「已知限制」与本节一致。

### 独立验证与修复（verifier）

独立验证者（verifier）在**临时目录**做了 **12 组**并发/隔离/取消/回收/幂等压力测试（未入库）；结论：**V1–V7 无硬 FAIL**，发现并已修复以下 5 项（均补单测；全量测试 133 → 160、新增 23→27）：

| # | 发现的问题 | 修复 | 对应测试 |
|---|---|---|---|
| 1 | `shutdown()` 逐个 finalize 时释放槽位，`_dispatch_locked` 会把 queued 启动；`shutdown(cancel=False)` 会把既有 queued 永久晾住 | `_shutting_down` 拒新派发 + `_halt_dispatch`（仅 `cancel=True`）禁止补位；`_run_agent` 起跑闸门只查终态/cancel；`cancel=False` 只关新派发、既有队列排空并完成；shutdown 后 `spawn` 返回 `shutting_down` | `test_shutdown_never_starts_queued_agents`（同一方法两段：cancel=True 时 started 仅前两个、3/4 无 outbox、全 cancelled、4 条通知、spawn 被拒；cancel=False 时新派发被拒、既有两个都 completed、2 条通知） |
| 2 | timeout 可能被 worker 的 `RunCancelled` 抢先 finalize 成 `cancelled` | `_on_timeout` 不再预先 `set cancel_event`，直接 `finalize('timeout')`（`finalize` 同锁内对 timeout/cancelled 置 `cancel_event`），消除窗口 | `test_timeout_not_mislabeled_as_cancelled_when_worker_reaches_safe_point`（延时 finalize 放大窗口：终态/summary 均 timeout、无 cancelled 事件） |
| 3 | `max_rounds` 把等待/汇总轮也计入，最后一轮 final 撞等待会 fallback、结果留在收件箱 | 循环改为 `while tool_rounds < max_rounds`，只数带工具调用的轮次；等待/汇总轮不占预算；fallback 的 `rounds` 用 `last_rounds`（实际轮次） | `test_waiting_for_subagents_does_not_consume_tool_round_budget`（max_rounds=2：spawn→中间 final→等通知→最终汇总通过、`last_stopped=False`、injected=1） |
| 4 | `denied_tools` 只在工具未注册时生效 | 改为**先于 registry 查询的硬闸门**：命中即拒绝、不执行、发 `tool.denied`；已注册同名工具也拦 | `test_denied_tools_is_a_hard_gate_even_for_registered_tool`（注册 `echo` 仍被 `denied_for_test` 拒绝，消息无 `echo:SHOULD_NOT_RUN`） |
| 5 | `timeout=NaN/±inf` 未被拒绝 | 加 `math.isfinite` 校验 → `invalid_budget`；`max_steps` 小数 `int()` 截断（2.9→2，接受） | `test_spawn_validation_and_depth_rejection`（已扩展） |

另外，eval S1 的 `V1_timeline_spawn_tool_tool_then_completion` 已从「只查全部 completed」加强为真实顺序断言：`spawn.call < echo A.call < echo B.call < 第一个 subagent.completed`（检查数仍 53）。

**剩余已知边界（不是 bug，但要讲清）**：状态级并发（`running/queued` 槽位与事件时间线峰值 ≤ `max_active=3`）成立；但 timeout/cancel 是协作式的，旧 worker 可能仍在当前阻塞调用/工具里收尾，而新代理已补位，**真实在途线程/工具可短暂超过 3，取消后的副作用仍可能完成**。压测只在临时目录、未入库；仓库内保留的是 160 单测 + 5 场景评测 + demo。

---

## 17. 附录 A：文件索引与职责

| 路径 | 职责 |
|---|---|
| `WALKTHROUGH.md` | 本文：题目地图 + 逐步实现讲解 + 易错点 + 验证 |
| `README.md` | 作业说明（week12 重写）：目标/官方 vs 拓展、环境、目录、数据、复现、结果、结论与失败分析、产物、限制、约 300 字复盘 |
| `TECHNICAL.md` | week11 技术底稿（技能/新闻）；week12 新增接口以代码与本文为准 |
| `harness/subagents.py` | `SubagentManager` / `SubagentRecord` / `_result_payload` / 状态集合 / 默认 `denied_tools`；调度、`_shutting_down`+`_halt_dispatch` 闸门、线程、Timer、起跑闸门（查终态/cancel）、outbox（每条事件开关文件）、收件箱、取消、等待、shutdown、有限数校验 |
| `harness/subagent_tools.py` | 4 个编排工具 + `register_subagent_tools` |
| `harness/hooks.py` | `ToolGuardHook`（入参枚举校验，加分项） |
| `harness/harness.py` | Agent Loop + 通知注入 + `wait_on_finish` + **`max_rounds` 只数工具轮 / `tool_rounds`** + **`denied_tools` 硬闸门（先于 registry）** + `tool_hook` + `RunCancelled`/`RunTimeout` + `last_stopped` + 安全点 `check_abort` |
| `harness/tool.py` / `events.py` / `urls.py` / `web_search.py` / `llm_client.py` / `skills.py` / `skill_tools.py` | 底座（工具、事件、搜索、LLM 客户端、技能），week12 未改或仅原样复用 |
| `runtime.py` | 装配：`enable_subagents`、主/子工具表、子 LLM 工厂、manager、提示词 |
| `config.py` | 模型/Key/路径、`SUBAGENT_*` 配置、`OUTBOX_DIR`、主/子/Hint 提示词 |
| `main.py` | CLI：`--with-subagents`、`--subagent-demo`（内置三城 query 的便捷入口）、`--once`、`--trace-out`、`--save-answer`、`--news` 等 |
| `scripts/eval_subagents.py` | 5 个固定场景的自动评测 → `trace/test_report.json` |
| `tests/test_subagents.py` | 27 个新单测（`SubagentManagerTests` 22 + `RuntimeSubagentWiringTests` 2 + `HarnessAbortHistoryTests` 3）；总计 160 |
| `tests/test_*.py`（其余） | week11 原有测试（工具/事件/技能/新闻/服务/运行时），回归用 |
| `demo/demo_subagents.py` + `demo/demo-output.json` | 最小可复现实例（离线 mock）：① 三城调研（非阻塞/并行/隔离/通知注入）；② 主停子不停/恢复收件箱；证据在 `demo-output.json` |
| `trace/` | 评测输出：`test_report.json` + `s1_nonblocking_parallel.json` / `s2_isolation_delivery.json` / `s3_depth_budget.json` / `s4_concurrency_cancel.json` / `s5_fault_tolerance_hook.json` |
| `outbox/` | 子代理轨迹：评测 `v1-/v3-/v5-/v6-/v7-agent-*.jsonl`、demo `demo-cities-*` / `demo-stop-*`、真实运行 `live-20270101-123233-agent-00{1,2,3}.jsonl` |
| `skills/daily_news/`、`web/`、`server.py`、`scripts/eval_triggers.py` 等 | week11 保留能力（技能/新闻/Web/触发词评测） |

---

## 18. 附录 B：复现命令与结果

```powershell
# 在 week12 目录下执行；只跑离线实验，不需要 Key
python -X utf8 -m unittest discover -s tests -v
python -X utf8 scripts/eval_subagents.py

# 看评测报告
Get-Content trace\test_report.json -Encoding UTF8

# 真实 LLM 演示（需要火山方舟 Key；可选 DeepSeek Key 才有 web_search）
# 已记录的 live 实跑用的是这条（--with-subagents --once 三城 query）：
python -X utf8 main.py --with-subagents --once "请同时派 3 个子代理，分别调研北京、上海、广州最近三天的新闻。每个子代理用 web_search 查证后返回 2-3 条要点；你派发后先做别的事，最后汇总三地结果。" `
  --trace-out outputs\logs\live-subagents-20270101.json `
  --save-answer outputs\logs\live-subagents-20270101-answer.md
# 便捷入口：--subagent-demo 隐含 --with-subagents 并用同一内置 query（接线经离线 mock 验证；未单独再跑 live）
```

**结果汇总（2027-01-01 实测；命令与产物均在仓库内）**：

| 项 | 命令 | 结果 |
|---|---|---|
| 全量单测 | `python -X utf8 -m unittest discover -s tests -v` | `Ran 160 tests in 8.973s` → `OK (skipped=2)`（docs 复跑 8.973s；lead ~9.1s；8–10s 区间；133 个原有用例 + 27 个 `test_subagents.py`：22 + 2 + 3；2 个 skip 为 week11 原有 symlink 测试） |
| 子代理单测 | `python -X utf8 -m unittest discover -s tests -p test_subagents.py -v` | `Ran 27 tests` → `OK`，约 6.0 秒（docs 6.056s；lead ~6.0s） |
| 一键离线 | `.\run_all.ps1 -SkipLive` | exit 0，约 16s（160 单测 + eval + demo；不跑 live） |
| 5 场景评测 | `python -X utf8 scripts/eval_subagents.py` | **5/5 场景、7/7 验收项（V1–V7 全 PASS）、verdict=PASS、约 5.3–5.6s（典型 ~5.3s；最近一次约 5.28s，以报告为准）**（`trace/test_report.json`，退出码 0；高负载复跑可达 ~5.6s） |
| V1–V7 | 见 `trace/test_report.json` 的 `criteria` 与 `checks` | 53/53 checks 通过；明细见 Step 10 |
| demo | `python -X utf8 demo/demo_subagents.py` | `DEMO PASS`（`demo/demo-output.json`，`all_passed=true`）：三城 wall 594ms、3 条 delivered、marker 只在 outbox；主停子不停 `bonus_passed=true`、injected=1、delivered=1 |
| 真实 LLM | `python -X utf8 main.py --with-subagents --once "<三城调研 query>" --trace-out outputs/logs/live-subagents-20270101.json --save-answer outputs/logs/live-subagents-20270101-answer.md` | 跑通：2027-01-01 12:32:33–12:33:02，4 轮 LLM、6 次工具调用，3/3 子代理 completed（8.5–9.6s），主在子完成前完成 2 次 web_search，通知第 4 轮注入，回答 4,314 字符；单次运行，不作为 PASS/FAIL 判据。**记录的 live 不是 `--subagent-demo` 跑的**；后者接线仅离线 mock 验证 |

> 真实运行的 query 原文见 Step 11；本次为单次 live 演示，若之后重跑，以 `outputs/logs/` 下最新 trace 为准。独立验证者的 12 组压力测试在**临时目录**运行、**未入库**；仓库内只保留 160 单测 + 5 场景评测 + demo。

---

## 19. 附录 C：失分点自查与自测

### 常见失分点 → 本周处理

| 失分点（原文） | 本周怎么避免 | 对应步骤 |
|---|---|---|
| `spawn_agent` 内直接 `join()` / 同步阻塞到结束 | `spawn()` 只登记/入队/起线程即返回；主收尾时才 `wait_all` 汇总 | Step 3 / Step 8 |
| 完成后把整段 mid transcript 塞回主上下文 | 中间事件只写 `outbox/<id>.jsonl`；主上下文只见五字段 result 的通知 | Step 6 / Step 7 |
| 只隐藏工具但未做运行时拒绝，或 depth 判断无限递归 | 工具表不含编排工具 + `_build_child` 拒绝 4 个编排工具 + `spawn` depth 校验 + `denied_tools` **先于 registry 的硬闸门**（已注册同名也拒）+ `spawn` 参数的 depth 上限 | Step 2 / Step 9 |
| 完成结果被后续通知多次注入 | `finalize` 幂等（先到终态者赢）+ `delivered` 标记 + drain 原子取出 | Step 7 |
| 取消主线程时把后台 worker 一起清掉，或无法单独停止且无回执 | 主 `check_abort` 只停自己、不碰 manager；`cancel_agent` 只取消指定 id 并立即 finalize 回执；每个终态都有 result/通知 | Step 4 / Step 8 |

### 复习自测（能答出来说明读懂了）

1. 为什么 `spawn` 里不能 `join`？那 `wait_for_subagents=True` 不也是在等吗，两者区别是什么？
   - 要点：`spawn` 里等会让主从一开始就无法继续调工具（同步化，违背官方「不阻塞主链路」；V1 时间线失败）；`wait_on_finish` 是主已经做完别的工具/准备收尾时等齐再汇总，等待位置不同。
2. 3 个 `sleep(3)` 的线程为什么总耗时约 3s 而不是 9s？什么情况下线程不能带来并行加速？
   - 要点：`time.sleep` 阻塞等待时释放 GIL，三个线程可同时等；纯 Python CPU 密集任务受 GIL 限制，不会加速（本作业瓶颈是 IO 等待）。
3. `daemon=True` 的好处与代价？「主停子不停」在什么情况下不成立？
   - 要点：不阻止进程退出；进程退出时子线程被直接终止、来不及写结果；仅当进程存活、只是主 run 停止时成立。
4. 子代理工具表里没有 `spawn_agent`，为什么还要 `denied_tools` 和 `_build_child` 的检查？`denied_tools` 能屏蔽已注册的同名工具吗？
   - 要点：多层防线——工具表物理缺失、`_build_child` 拒绝 4 个编排工具防误注册、`spawn` depth 校验、`denied_tools` **硬闸门**（先于 registry 查询；已注册同名工具也会被拒绝、不执行、发 `tool.denied`，`test_denied_tools_is_a_hard_gate_even_for_registered_tool`）。
5. 为什么五字段里没有 `error`/transcript？`steps` 数的是什么？
   - 要点：隔离——主上下文只拿结论和元信息；过程在 outbox；`error` 在 manager/事件里；`steps` 是 LLM 轮数（`llm.request` 计数），不是工具调用数。
6. worker 正常完成和 Timer 超时同时发生，怎么保证状态/通知只产生一次？后来者会怎样？
   - 要点：`finalize` 在 RLock 内检查是否终态，CAS 式写入；后来者返回 False 并发 `subagent.duplicate_ignored`；drain 用 `delivered` 标记，每个 agent 至多一次 `subagent.delivered`。**timeout 不会再被 worker 的 `RunCancelled` 抢先标成 cancelled**：`_on_timeout` 直接 finalize timeout，不提前 set cancel_event（`finalize` 同锁置位）；`test_timeout_not_mislabeled_as_cancelled_when_worker_reaches_safe_point` 覆盖。
7. 为什么 `cancel_agent` 后子代理状态立刻是 `cancelled`，但线程可能还没退出？这算 bug 吗？
   - 要点：协作式取消——状态/槽位/通知按时收敛，线程等当前阻塞调用返回后在安全点退出；Python 不能安全强杀线程；需要工具/HTTP 自身超时配合。**状态级并发 ≤3，但真实在途线程/工具可短暂超过 3，取消后副作用仍可能完成**；安全点在「整轮工具配对后」，一轮多工具会先全部跑完再停（保持历史配对）。
8. `wait_for_subagents=False` 时，子代理结果在哪里？下一次 `run()` 怎么收到？主被 `cancel_event` 停止时子代理会怎样？
   - 要点：终态 record 留在 manager 收件箱（`delivered=False`）；下次 `run()` 的 round 1 开头 drain 并作为 user 消息注入；主停止只停自己（`check_abort` 不联动 manager），子继续。
9. 为什么评测必须用 mock/脚本化 LLM？真实 LLM 演示能证明什么、不能证明什么？
   - 要点：确定性/时序可控/离线零成本；真实 LLM 证明工具描述与 prompt 能驱动模型、端到端可用；不能作为 100ms/5s/恰好一次等稳定断言。
10. 队列满了之后第 4 个 spawn 返回什么状态？它什么时候变成 running？如果排队时被 cancel 呢？
   - 要点：`queued`；任一活跃者终态释放槽位（`finalize` 里先发终态事件再 `_dispatch_locked` 补位）时按 FIFO 启动；排队时 cancel 直接 `finalize('cancelled')`，不占槽位、不写 outbox、不调 factory，之后 dispatch 跳过它。
11. `shutdown()` 时排队者会不会被顺带启动？`shutdown(cancel=False)` 呢？shutdown 后还能 `spawn` 吗？
   - 要点：`shutdown(cancel=True)`（默认）先置 `_shutting_down=True`（拒新派发，spawn 得 `shutting_down`）与 `_halt_dispatch=True`（`_dispatch_locked` 直接返回、不再补位），再逐个取消 ACTIVE；queued 不启动、无 outbox、不调 factory；`_run_agent` 起跑闸门只查终态/cancel。`shutdown(cancel=False)` 只关新派发，不设 `_halt_dispatch`、不取消既有任务，既有 running/queued 会跑完/排空（因此 `_dispatch_locked` 看 `_halt_dispatch` 而非 `_shutting_down`）。`test_shutdown_never_starts_queued_agents` 同一方法覆盖两段（cancel=True：started 仅前两个、3/4 无 outbox、全 cancelled、4 通知；cancel=False：两个既有任务 completed、2 通知）。
12. `max_rounds` 数的是什么？等待子代理的收尾轮会不会把预算用光？
   - 要点：`max_rounds` 只数**带工具调用的轮次**（`while tool_rounds < max_rounds`）；模型 final 后等待子代理的轮次与汇总轮不占预算；fallback 的 `rounds` 用 `last_rounds`（实际 LLM 轮次）。`max_rounds=2` 可以「spawn（1 个工具轮）→ 中间 final → 等通知 → 最终汇总」（`test_waiting_for_subagents_does_not_consume_tool_round_budget`）。

---

*本文与代码同步更新；如果实现与文字有出入，以 `harness/` 下源码与 `trace/test_report.json` 的实际输出为准，并欢迎指出需要修正的地方。*



