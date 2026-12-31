# Sub-Agent 工具新增与修改记录

> 记录时间：2026-12-31
> 需求：新增一个 sub-agent 工具；工具运行时**不阻塞主 Agent**；因为是第一次做 sub-agent 功能，记录尽量写细，把「改了哪里、为什么这么改、怎么验证的」都交代清楚。

---

## 1. 先搞清楚改动前的架构

动手前先读了这几处，确认「加工具」在这个项目里到底要动哪些地方：

| 文件 | 作用 | 和本次改动的关系 |
| --- | --- | --- |
| `tools/registry.py` | 工具注册表：`TOOL_IMPLS`（怎么执行）+ `TOOL_SPECS`（模型看到的 schema），`dispatch()` 统一执行 | 必须在这里注册，否则模型看不到、也调不到 |
| `harness/react.py` | 主 Agent 的 ReAct 循环：`llm_client.chat()` → 解析 `tool_calls` → `await provider.call()` → 回填 tool 消息 | 决定「不阻塞」怎么实现：主循环是串行 `await` 每个工具调用 |
| `modes/function_call/runner.py` | `FunctionCallProvider.call()` 直接同步调用 `registry.dispatch()` | Web 服务与命令行默认模式走这条路，新增工具自动生效 |
| `service/app.py` | Web 服务，`/meta` 动态遍历 `registry.get_specs()`；`/turn` 用 `FunctionCallProvider` 跑一轮 | 动态读取清单，无需改代码就能显示新工具 |
| `modes/cli/runner.py`、`modes/mcp/server.py` | CLI / MCP 两种接法，分别有白名单与显式 `@mcp.tool` 声明 | 本次**不**接入，原因见第 3 节 |
| `tools/test_recall_tools.py` | 离线自测，含「清单里有 9 个工具」的硬断言 | 数量断言必须同步改，否则测试会红 |

关键结论：原来 `registry.dispatch()` 是同步执行的，主循环里 `await provider.call()` 实际就是等这个同步函数返回。**如果 sub_agent 工具内部老老实实跑完一整条子循环，主 Agent 会被卡住几十秒，和调一次慢检索没有区别。** 所以要专门设计「非阻塞」机制。

---

## 2. 设计思路：为什么是「后台线程启动 + task_id 轮询」

### 2.1 拆分两个动作，但对外仍是一个工具

把 `sub_agent` 做成一个工具、用 `op` 参数区分三种操作（沿用项目里 `query_graph` 用 `op` 分 `chain/listed/related/exists` 的风格）：

- `op="launch"`：创建任务、起一个后台线程，**毫秒级返回 `task_id`**，不等待子 Agent；
- `op="status"`：带 `task_id` 查某个子任务的状态、结论与已执行步骤；
- `op="list"`：列出最近的子任务，方便主 Agent 找回之前放出去的任务。

这样只往模型工具清单里加 1 个工具，就同时解决了「启动」和「取结果」两件事，也和 `recall_result` 的「句柄」思路一致：`launch` 给句柄，`status` 凭句柄取回。

### 2.2 为什么用线程，而不是 asyncio 子进程或 `asyncio.create_task`

- 主循环虽然在 `async def` 里，但 `FunctionCallProvider.call()` 是同步调 `registry.dispatch()`，子任务里要调用的 `llm_client.chat()`、`search_report`、`read_report_section` 等也全是同步阻塞函数。用 `asyncio.create_task()` 包同步函数，依然会卡住事件循环，等于没异步。
- 用 `threading.Thread(daemon=True)` 起独立线程，同步阻塞函数可以原样复用，不用把整套工具和 LLM 客户端改成 async；`daemon=True` 保证后台任务不会拖住进程退出。
- 多个子 Agent 可以各自一个线程并行跑；主 Agent 在它们运行期间照常查数据、回答用户。

### 2.3 上下文与线程隔离

- 子 Agent 有自己的一份 `messages`（system + 分派给它的 question），**看不到主 Agent 的对话历史**，所以 schema 描述里明确要求 `question` 必须自带公司、年份、口径等完整信息。
- 子 Agent 的工具清单从 `registry.get_python_schema()` 现取，然后**排除两个工具**：
  - `sub_agent`：防止子 Agent 再开子 Agent 形成无限递归；
  - `recall_result`：外置结果存在主线程的 `threading.local` 里（`tools/recall_tools.py`），后台线程读不到，给了也只会报错。
- `memory_tools` 同样用 `threading.local` 绑定会话，但 `_store()` 在未绑定时会回退到默认 `MemoryStore()`，所以子 Agent 调 `memory_search` / `session_search` 可以正常工作，只是写入来源不会带主线程那轮消息的 `msg:<index>`。

---

## 3. 逐文件修改明细

### 3.1 新增 `tools/sub_agent.py`（核心实现）

按「数据结构 → 后台执行 → 对外入口」三段组织：

1. **模块常量与任务表**
   - `EXCLUDED_TOOLS = {"sub_agent", "recall_result"}`：子 Agent 工具黑名单。
   - `MAX_TASKS = 100`、`MAX_STEPS_LIMIT = 8`、`STEP_OBS_CHARS = 300`：任务表上限、步数上限、单步观察截断长度。
   - `_TASKS: dict[str, SubAgentTask]` + `_LOCK = threading.RLock()`：进程内任务表与互斥锁。所有对 `_TASKS` 和 `task` 字段的读写都在锁内，避免主线程轮询与后台线程写状态竞争。
   - `_trim_tasks()`：超过 100 条时优先淘汰已完成/失败的旧任务，防止长跑漏内存。

2. **`SubAgentTask` 数据类**
   字段：`task_id`、`question`、`max_steps`、`status`（`running` / `done` / `error`）、`answer`、`steps`、`error`、`started_at`、`finished_at`、`elapsed_ms`。
   `brief()` 返回给主 Agent 的精简视图，其中每一步的 `observation` 截断到 300 字符——**子 Agent 的窗口内容不能原样塞回主窗口**，否则「拆出去省上下文」的意义就没了。

3. **`_system_prompt()`**
   给子 Agent 单独写的角色提示：今天是哪一天、涉及数字必须调工具并写明来源、工具失败如实说、不做投资建议、结论要简明可直接被主 Agent 引用。

4. **`_run_task(task, timeout)`（后台线程主体）**
   - 从 `registry.get_python_schema()` 取工具清单并过滤 `EXCLUDED_TOOLS`；注意 `from tools import registry` 写在函数内部，避免 `registry.py` 导入 `sub_agent.py` 时形成循环导入。
   - 跑一条精简 ReAct 循环，最多 `task.max_steps` 步：
     - `llm_client.chat(messages, tools=tools, timeout=timeout)`；
     - 没有 `tool_calls` → `task.answer = msg.content`，`status = "done"`，返回；
     - 有 `tool_calls` → 先把 assistant 的整体 `tool_calls` 消息回填一次，再逐条 `registry.dispatch(name, args)` 并把结果作为 `role="tool"` 消息追加（与 `harness/react.py` 一致，否则下一次请求消息序列不合法）；
     - 每步记录 `{step, tool, args, ok, error_type, latency_ms, observation}`，参数解析失败也转成结构化结果而不是抛异常。
   - 步数耗尽：`status = "done"`，并在 `answer` 里写明「已用完 N 步，未形成最终结论，可参考 steps」，让主 Agent 知道做到哪一步。
   - 任何异常：`status = "error"`，`error = "类型: 原因"`，**绝不让异常冒出线程**（冒出去主 Agent 也收不到，只会看到永远的 running）。
   - `finally`：写 `finished_at` 与 `elapsed_ms`。

5. **三个对外函数**
   - `launch_subagent(question, max_steps=4, timeout=90.0)`：校验参数 → 生成 `sa-<8位hex>` 的 `task_id` → 建档 → `threading.Thread(..., daemon=True).start()` → 立刻返回 `{ok, content, error_type, latency_ms, data:{task_id,status,question}}`。返回文案里直接告诉模型「需要结果时调 `sub_agent(op='status', task_id='...')`」。
   - `get_status(task_id="", limit=10)`：带 `task_id` 返回单个任务的完整 `brief()` 与可读文本；不带则返回最近任务列表；不存在的 id 返回 `error_type="empty"` 的结构化失败。
   - `sub_agent(op, question, task_id, max_steps, timeout, limit)`：给 `registry.dispatch` 的统一入口，按 `op` 路由，未知 `op` 返回 `bad_args`。

### 3.2 修改 `tools/registry.py`

1. 顶部 docstring：工具数 `9` → `10`，分组说明新增「协作层 `sub_agent` 后台启动一个独立子 Agent（非阻塞），按 task_id 查进度/结果」。
2. 导入区新增 `from . import sub_agent`。
3. `TOOL_IMPLS` 新增 `"sub_agent": sub_agent.sub_agent`，放在 `recall_result` 之前、执行层之后。
4. `TOOL_SPECS` 末尾（在 `recall_result` 的 append 之前）新增完整 OpenAI function-calling schema：
   - `description` 按项目约定写清三件事：**什么时候用**（可独立完成的子任务、并行核对多家、耗时通读拆出去）、**什么时候别用**（一句话单点事实、依赖主对话上下文、强依赖必须等结果的步骤）、**返回什么形状**（launch 立即给 task_id，status 查结论）；
   - 还特别提醒「launch 后不要原地空转反复 status，应先做别的事再取结果」，并说明子 Agent 不能用哪两个工具；
   - `parameters`：`op`（enum `launch/status/list`，required）、`question`、`task_id`、`max_steps`、`timeout`、`limit`。
5. `dispatch()` 本身一行没改——它已经保证「不抛异常、失败转结构化结果」，新工具自动享受这个兜底。

### 3.3 修改 `tools/test_recall_tools.py`

第 4 节清单断言由「清单里有 9 个工具」改为「清单里有 10 个工具」，并新增 `check("sub_agent 在清单里", "sub_agent" in names)`。
MCP 仍声明 8 个工具，因此第 5 节的 `len(mcp_names) == 8` 断言保持不变（本次未改 MCP）。

### 3.4 新增 `tools/test_sub_agent.py`（离线自测）

不调用真实模型，用 `monkeypatch llm_client.chat` 模拟慢模型（每次睡 0.5 秒）来验证「非阻塞」本身：

- `[1]` `launch` 毫秒级返回（断言 < 200ms）、返回 `sa-` 开头的 `task_id` 且初始 `running`；主线程可继续做别的事；`status` 最终变成 `done` 且带回结论与步骤；捕获子 Agent 收到的 `tools` 清单，断言不含 `sub_agent` / `recall_result`、含常规工具。
- `[2]` `list`、不存在的 `task_id`、未知 `op`、空 `question` 的分支。
- `[3]` 步数耗尽收尾、模型抛异常转成 `error` 状态。

### 3.5 为什么没有改 CLI / MCP

- **CLI 模式**（`modes/cli/runner.py`）：每个工具调用都起一个短命子进程执行 `toolcli.py`，进程一退出，后台线程和内存任务表就都没了，非阻塞子 Agent 无法成立；它的白名单刻意保持原样。
- **MCP 模式**（`modes/mcp/server.py`）：MCP 服务是独立进程，任务表与 Web/Function Call 进程不共享，且 `_wrap()` 是单次请求-响应语义。本次只做「一个工具」，先接入主用的 Function Call / Web 路径；若以后要支持 MCP，需单独在 server 进程里维护任务表并加 `@mcp.tool` 声明。
- Web 服务（`service/app.py`）用 `FunctionCallProvider` 且 `/meta` 动态读清单，所以**无需改一行代码**就自动拥有 `sub_agent`，页面上能看到第 10 个工具。

---

## 4. 一次完整调用的时序

```
主 Agent 循环                      sub_agent 工具                 后台子 Agent 线程
    │  model 返回 tool_calls: launch
    ├──────────────────────────────► 建任务 + start()
    │                                 ├──────────────────────────► 独立 ReAct 循环
    │◄── 毫秒级返回 task_id=sa-xxxx ──┤                              │ (慢：多次模型/工具调用)
    │  主循环继续：调 terminal / search_report ...                  │
    │  model 返回 tool_calls: status(sa-xxxx)                       │
    ├──────────────────────────────► 读 _TASKS[sa-xxxx] ◄──────────┤ 写 status/answer/steps
    │◄── 返回 running 或 done + 结论 ─┤                              │
    │  主 Agent 据此收尾回答用户                                      │
```

要点：`launch` 这一步只花「建对象 + 起线程」的时间；真正的 LLM 与主循环后续步骤是并行推进的。

---

## 5. 验证过程与结果

测试环境：`/d/miniconda3/envs/langgraph/python.exe`（Python 3.14，含 `openai` / `fastapi` / `pydantic` 等依赖）。

### 5.1 新工具离线自测

```bash
python -m tools.test_sub_agent
```

结果：**18 通过 / 0 失败**。其中 `launch` 耗时断言 < 200ms 通过，后台 `running → done`、结论与步骤取回、防递归与线程隔离、参数/异常分支均通过。

### 5.2 主循环集成验证（模拟主 Agent + 慢子 Agent）

用 monkeypatch 让子 Agent 的模型调用睡 0.8 秒，主 Agent 依次执行：
`sub_agent(launch)` → `terminal(echo main-keeps-running)` → `sub_agent(status)` → 收尾。

实测轨迹：`[('sub_agent', True), ('terminal', True), ('sub_agent', True)]`，
`terminal` 返回 `main-keeps-running`，此时 `status` 显示子 Agent 仍为 `running`，主循环总耗时 **90ms**（远小于 800ms）——证明主 Agent 确实没有被阻塞。

### 5.3 注册表与 Web 服务

```bash
python -m tools.test_recall_tools
python -c "import service.app as a; print(len(a.meta()['tools']))"
```

- 注册表一致性检查通过：`清单里有 10 个工具`、`sub_agent 在清单里`、`清单里的每个工具都有实现`、`每个实现都在清单里`。
- `service.app` 导入正常，`/meta` 返回 10 个工具。

### 5.4 预先存在的失败项（本次未改动，如实记录）

运行 `python -m tools.test_recall_tools` 时还有两组**改动前就已存在**的失败：

1. `[3]` 中 `read_file` 的两条断言：`tools/registry.py` 的 schema 传 `file_path`，而 `tools/read_file.py:76` 的函数签名是 `read_file(path, start_line=1, ...)`，参数名漂移导致 `unexpected keyword argument 'file_path'`。这是既有代码状态，与 sub_agent 无关，本次未顺手修改。
2. `[5]` 中 `from modes.mcp.server import mcp`：当前环境装的是 `mcp 2.x`，`FastMCP` 已改名，而 `modes/mcp/server.py` 用的是 v1 写法。属于环境依赖版本差异，与本次改动无关。

---

## 6. 第一次做 Sub-Agent，需要记住的几个点

1. **「子 Agent」不是「慢工具」**：关键不在起没起另一个模型，而在**有没有把主 Agent 的等待解开**。同步跑完子循环 = 阻塞；后台启动 + 句柄轮询 = 非阻塞。
2. **上下文要隔离，也要控制回流**：子 Agent 有自己的消息窗口；它的步骤观察截断后再交给主 Agent，否则主窗口照样被撑爆。
3. **防递归**：子 Agent 的工具清单里必须去掉「能再启动子 Agent」的工具，否则一次分派可能无限套娃。
4. **线程安全**：共享任务表要加锁；用到 `threading.local` 的绑定（记忆、外置句柄）不会自动传给子线程，要显式决定哪些工具可用。
5. **错误不能丢**：后台线程里抛异常，主 Agent 是收不到的；必须在线程最外层捕获并写进 `status="error"`，让主 Agent 看到失败原因而不是永远 `running`。
6. **任务表生命周期**：目前存在进程内存里，服务重启即清空；多线程并发读写由 `_LOCK` 保护，最多保留 100 条。
7. **什么时候值得开子 Agent**：可独立、可并行、结论能浓缩成一小段话的子任务（如「并行核对五家公司某一项」「通读一整节并提炼两条主线」）。单点数字直接检索更快，不必绕一圈。

---

## 7. 已知限制与后续可做的改进

- 任务表是进程内全局字典，Web 服务多会话之间能看到彼此的 `task_id`；若要严格隔离，可在 `launch` 时传入 `session_id` 并按会话过滤。
- 任务结果不落盘，服务重启丢失；如需可追溯，可把任务摘要写进 `outputs/` 或 SQLite。
- 主 Agent 若不等后台任务就结束本轮，后台线程仍会继续跑完（daemon 线程不阻塞退出，但进程退出时会被终止）。
- CLI / MCP 模式尚未暴露 `sub_agent`，接入方式见第 3.5 节。
- 当前 `launch` 返回后立即由主 Agent 自己决定何时 `status`；若想更自动，可以在 `service/app.py` 的 SSE 事件里推送子任务完成通知。
