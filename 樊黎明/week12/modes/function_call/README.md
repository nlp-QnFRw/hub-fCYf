# modes/function_call —— 进程内函数调用（最短路径）

**一句话定位**：把工具 schema 原样交给模型，模型返回 `tool_calls`，我们在同一个进程里直接调 Python 函数。

**怎么跑**

```powershell
python main.py "5+3 等于几" --mode function_call
python main.py "帮我判断这两句话是不是一个意思：'贵州茅台发布年报' 和 '茅台公布年度报告'" --mode function_call

# 启用子 Agent 派发：工具清单里多出 dispatch_subagent
python main.py "把这几步交给子 Agent：先算 (12.5*4)/2，再判断两句话是否同义" --subagent
```

**子 Agent（`--subagent`）**

`harness/subagent.py` 用 `SubagentProvider` 给普通 Provider 包了一层，多暴露一个 `dispatch_subagent(task)`：

- 子 Agent 跑的是**同一个 ReAct 循环**，只是消息列表从零开始——它看不到当前对话，所以 `task` 必须自包含；
- 回填给父 Agent 的只有「结论 + 工具名摘要」，逐步观察留在子轨迹里，父上下文只付一次结论的价钱；
- 默认 `max_depth=1`：子 Agent 手里没有派发工具，不能再往下套；子 Agent 另有 6 步预算，派发只占父 Agent 一步。

**这一层只有 29 行**：`openai_tools()` 返回 `registry.get_specs()`；`call()` 直接 `registry.dispatch()`。
没有子进程、没有协议层、没有序列化 —— 所以它最快（实测热连接 17 ms），也最适合起步。

**代价**：工具清单每轮都要进 prompt，工具越多越贵；schema 写不严谨时模型会「自己凑参数」。

**产物**：终端打印轨迹；`--json` 输出完整轨迹 JSON。
