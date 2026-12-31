# week12 作业：在 Harness 中派发 Subagent

> 作业原文：**「实现在 harness 中派发 subagent」**
> 做法：在发票 / 餐补助理的 LangChain harness 里加一个 `api_delegate(task)` 工具 ——
> 主代理（父）调用它 → 新建一个**独立子代理**（新上下文、自己的系统提示、受限工具集）
> → 子代理干完只把**最后一段结论**交回父代理。

---

## 一、实现：代码在哪、怎么派

全部在 `main.py`（约 L600 起）：

| 组件 | 内容 |
|---|---|
| `SUBAGENT_TOOLS` | 子代理的工具子集：`api_current_date` / `api_workday` / `api_workday_batch` / `api_invoice_check` / `api_amount_upper` / `api_web_search` / `load_skill`。**没有** `api_reimburse` / `api_merge2up` / `api_delegate` |
| `SUBAGENT_PROMPT` | 子代理自己的系统提示：「你只做交给你的那一件任务，看不到主对话，只有下面这段任务说明。先 load_skill("fapiao-guide") 再按规则用工具。最后只回一段结论：关键数字 + 依据（文件名/出处）+ 哪些没确认。不要写过程。」 |
| `_get_subagent()` | 惰性创建 `create_agent(model=llm, tools=SUBAGENT_TOOLS, system_prompt=SUBAGENT_PROMPT)` |
| `api_delegate(task)` | 工具本体：`_get_subagent().invoke({"messages": [HumanMessage(content=task)]}, config={"recursion_limit": 8})` → 取 `messages[-1].content` → 截 4000 字返回 |
| `SUBAGENT_STATS` | 最近一次派发的统计：`n_messages` / `n_tool_calls` / `chars` / `final_chars` / `tools` |

主 agent 的 `tools` 里加了 `api_delegate`；系统提示词里的**路由规则**：

- **一次要核对 ≥3 张发票时，必须先用 `api_delegate` 把整批交给子代理**（不要在父对话里逐张调 `api_invoice_check`）
- 其他情况（<3 张发票、单件小事）直接调对应工具，不要用 `api_delegate`

### 对应 week12 的「子代理六问」

| 六问 | 本实现 |
|---|---|
| 初始上下文 | **全新 `messages`，只有 task 一句话** —— 看不到父对话 |
| 生命周期 | **同步**：`api_delegate` 等子代理 `invoke` 返回 |
| 预算与深度 | `recursion_limit=8`；`SUBAGENT_TOOLS` 没有 `api_delegate` → **只能 1 层** |
| 工具与权限 | 只读子集（无 `api_reimburse` / `api_merge2up`）→ 权限只减不增 |
| 产出 | 一段文本结论（最后一条 `content`，截 4000 字）|
| 隔离与传输 | 同进程、独立 `messages`；父代理只收到最后那段 `content` |

---

## 二、一个坑：提示词不说「必须」，模型不派

| 版本 | 结果 |
|---|---|
| 初版：「≥3 张发票**可考虑**用 api_delegate」 | 自然提问（4 张发票）→ 模型**没派**，直接 `api_invoice_check` 一次传 4 个路径（`SUBAGENT_STATS = {}`）|
| 改成：「≥3 张**必须**先用 api_delegate」 | 同一个自然提问 → `load_skill → load_skill → api_delegate` ✅（没有在问题里提 api_delegate）|

所以「有没有工具」和「模型会不会用」是两回事，**路由规则要写到确定**，然后拿评测验证。

---

## 三、实测：4 张发票（inv_113 / inv_113b / inv_mismatch / inv_weak）

| | 直接查（没派） | 派子代理（加强提示词后） |
|---|---:|---:|
| 父 tool 序列 | `load_skill`×2 → `api_invoice_check` | `load_skill`×2 → `api_delegate` |
| 父 messages | 7 条 / **5701 字** | 7 条 / **6083 字** |
| 子代理内部 | — | 7 条 / **6316 字**（父看不到）|
| 子代理调了什么 | — | `load_skill`×2 + `api_invoice_check`（4 张一次）|
| 回传父的结论 | 工具结果 **1200 字** | **1423 字** |
| 耗时 | **7.4 s** | **10.0 s** |

**上下文隔离确实生效**：子代理里装了 6316 字（两次 load_skill + 4 张发票的工具结果），父对话只收到 1423 字结论（约 1/4.4）。

**但这次不划算**：直接查时 `api_invoice_check` 一次就能传 4 个路径，工具结果才 1200 字；子代理把 skill 又读了一遍还多一次模型循环 → 总字数 6083+6316 vs 5701，耗时 10.0 vs 7.4 秒。
（详细数据见 `outputs/subagent_run.json`）

**什么时候才值**：中间过程远大于结论（要翻很多页 / 查很多轮）、要并行派多个互不相关的任务、或者要一个权限更小的角色。

---

## 四、顺手修的一个 bug：工具异常会把整轮打断

第一次 15 条评测 **14/15** —— L3-02（「2026 年 13 月有几个工作日」）失败，`error` 是
`ValueError: 月份不合法：月份超出支持范围：2026-13`。

- 根因：这次模型真的去调了 `api_workday("2026-13")` → 我们的工具函数抛 `ValueError` →
  LangGraph `ToolNode` 的默认 `_default_handle_tool_errors` **只接 ToolInvocationError，其它异常 re-raise** → 整轮抛出
- 之前 13 条能过，是因为模型当时没调工具直接回答了 —— 是运气，不是稳
- 修复：在 `@tool` 外再包一层 —— **任何工具异常 → 返回标准错误 dict**
  `{"ok": False, "error_type": "ValueError", "error": "月份不合法：…"}`，不中断这一轮
- 修复后 L3-02 变成：先调 `api_workday(2026-13)` 拿到错误 → 自己改口说「没有 13 月」→ **通过**

> 这正是 week12 清单里那句：「工具出错回标准格式、压缩失败留住原始报错、子代理只回结论」。

---

## 五、评测：15 / 15

按 week9 的四级标准，`agent_eval/` 现在 **15 条**（新增 2 条子代理用例）+ 规则判分 + 判分器自检。

| 级别 | 通过 | 新用例 |
|---|---|---|
| L1 单工具·参数正确 | 5 / 5 | **L1-05**：单张发票 → 必须 `api_invoice_check`，**禁止** `api_delegate` |
| L2 多步·编排 | 4 / 4 | **L2-04**：4 张发票批量核对 → **必须** `api_delegate`，答 319 并标不可信 |
| L3 失败·恢复 | 4 / 4 | （同 week11）|
| L4 边界·拒答 | 2 / 2 | （同 week11）|

- 基础分 100% / 可靠分 100%；平均 2.87 次工具调用 / 4.44 秒 / 题
- 判分器新增判据 `forbid_tools`（这些工具不许被调用）
- 判分器自检：**14 个错误全拦住 + 14 个正确全放行**
- 报告：`agent_eval/reports/agent_eval_20261230_175816.md`

**两条新用例的实测**：

- **L2-04**（自然提问，没提 api_delegate）→ `['load_skill','load_skill','api_delegate']` 3 次调用 → 通过
- **L1-05**（就这一张发票可信吗）→ `['load_skill','api_invoice_check']`，**没有**派子代理 → 通过

---

## 六、复盘

- 子代理机制 ✅：新上下文、只回结论、不能套娃、权限只减不增。
- 但对这个发票场景「不划算」—— 工具本身能批量（一次 4 个路径），没有需要隔离的大过程。
  更适合：大过程小结论的任务、并行任务、权限隔离。
- 教训 1：提示词要写「必须」而不是「可以」，评价驱动的路由规则才可靠。
- 教训 2：**模型某次没触发错误路径 ≠ 健壮**；这次靠 L3-02 的偶发调用才发现工具异常会崩 —— 要把错误路径当正常路径测。

---

## 七、怎么跑

```bash
pip install -r requirements.txt
copy .env.example .env          # 填 MODEL_*（WEB_SEARCH_* 可留空）

python main.py                  # 直接问：这 4 张发票帮我批量核对一下……
python agent_eval/selftest.py   # 14 错全拦 + 14 对全放行
python agent_eval/run_eval.py   # 15 条
```

---

## 八、本次改动文件

| 文件 | 改了什么 |
|---|---|
| `main.py` | `api_delegate` / `SUBAGENT_TOOLS` / `SUBAGENT_PROMPT` / `_get_subagent` / `SUBAGENT_STATS`；提示词加派发规则；**`@tool` 异常包装（标准错误 dict）** |
| `agent_eval/cases.json` | 新增 `L2-04`、`L1-05` |
| `agent_eval/judge.py` | 新增 `forbid_tools` 判据 |
| `agent_eval/selftest.py` | 补 2 真 + 2 错（现 14 + 14）|
| `agent_eval/reports/` | 本轮 15 条报告（`agent_eval_20261230_175816.*`）|
| `outputs/subagent_run.json` | 一次实测数据（父/子上下文统计）|
