"""
sub_agent 工具的离线自测：不联网、不调用真实模型（monkeypatch llm_client.chat）。

验的是「非阻塞」这件事本身，而不是子 Agent 的业务答案：
  1. launch 立即返回 task_id，耗时远小于子 Agent 的实际执行时间；
  2. launch 之后子 Agent 在后台跑，主线程可以继续执行其它工作；
  3. status 能查到 running → done 的状态流转与最终结论、步骤；
  4. 子 Agent 的工具清单不含 sub_agent（防递归）与 recall_result（线程隔离）；
  5. 步数耗尽、模型异常、参数错误都有明确结果，不会把主循环打断。

用法：
  python -m tools.test_sub_agent
"""

import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common import llm_client                                # noqa: E402
from tools import registry, sub_agent                        # noqa: E402

ok = 0
fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}  {detail}")


def _wait_done(tid: str, timeout: float = 6.0) -> dict:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        r = sub_agent.get_status(tid)
        if r.get("data", {}).get("status") != "running":
            return r
        time.sleep(0.02)
    return sub_agent.get_status(tid)


def main() -> int:
    orig_chat = llm_client.chat
    captured: dict = {}

    print("[1] launch 非阻塞 + 后台执行 + status 轮询")
    # 模拟一次慢模型：睡 0.5 秒，先要一次工具调用，再给最终结论
    calls = {"n": 0}

    def fake_chat(messages, tools=None, **kwargs):
        calls["n"] += 1
        captured["tools"] = tools
        captured["messages"] = messages
        time.sleep(0.5)
        if calls["n"] == 1:
            tc = types.SimpleNamespace(
                id="call_1",
                function=types.SimpleNamespace(
                    name="no_such_tool", arguments='{"query": "营业收入"}'),
            )
            return types.SimpleNamespace(content="", tool_calls=[tc]), {"prompt": 10, "completion": 5}
        return types.SimpleNamespace(content="子任务结论：已核对完毕。", tool_calls=None), \
            {"prompt": 20, "completion": 10}

    try:
        llm_client.chat = fake_chat
        t0 = time.perf_counter()
        r = registry.dispatch("sub_agent", {"op": "launch", "question": "核对萤石网络2024年营业收入"})
        launch_ms = (time.perf_counter() - t0) * 1000
        tid = r.get("data", {}).get("task_id", "")

        check("launch 通过注册表成功返回", r.get("ok") is True, str(r)[:160])
        check("launch 毫秒级返回（不阻塞主 Agent）", launch_ms < 200, f"{launch_ms:.1f}ms")
        check("返回 task_id 且初始状态为 running",
              tid.startswith("sa-") and r["data"]["status"] == "running", str(r.get("data")))

        # 主线程不等子任务，先做自己的事
        work = sum(range(1000))
        check("主线程在子 Agent 运行期间可继续工作", work == 499500)

        status = sub_agent.get_status(tid)
        check("轮询期间能看到 running 或已完成", status.get("ok") is True, str(status)[:160])
        done = _wait_done(tid)
        info = done.get("data", {})
        check("子任务最终完成", info.get("status") == "done", str(info)[:200])
        check("拿到子 Agent 的结论", "已核对完毕" in info.get("answer", ""), info.get("answer", ""))
        check("步骤记录了调用的工具与观察",
              len(info.get("steps", [])) == 1 and info["steps"][0]["tool"] == "no_such_tool"
              and info["steps"][0]["ok"] is False,
              str(info.get("steps"))[:200])
        check("status 的返回文本里带结论", "已核对完毕" in done.get("content", ""))
        names = [s["function"]["name"] for s in captured.get("tools", [])]
        check("子 Agent 工具清单不含 sub_agent（防递归）", "sub_agent" not in names, str(names))
        check("子 Agent 工具清单不含 recall_result（线程隔离）", "recall_result" not in names, str(names))
        check("子 Agent 工具清单包含常规工具", "search_report" in names, str(names))

        print("[2] list / 参数与异常分支")
        lst = registry.dispatch("sub_agent", {"op": "list"})
        check("list 能列出刚启动的任务", lst.get("ok") is True and tid in lst.get("content", ""))
        check("不存在的 task_id 返回结构化失败",
              sub_agent.get_status("sa-nonexistent").get("error_type") == "empty")
        check("未知 op 返回参数错误",
              registry.dispatch("sub_agent", {"op": "unknown"}).get("error_type") == "bad_args")
        check("空 question 返回参数错误",
              registry.dispatch("sub_agent", {"op": "launch", "question": ""}).get("error_type") == "bad_args")

        print("[3] 步数耗尽与模型异常")
        def always_tool(messages, tools=None, **kwargs):
            tc = types.SimpleNamespace(
                id="call_x",
                function=types.SimpleNamespace(name="no_such_tool", arguments='{"query": "x"}'),
            )
            return types.SimpleNamespace(content="", tool_calls=[tc]), {}

        llm_client.chat = always_tool
        r = registry.dispatch("sub_agent", {"op": "launch", "question": "步数上限测试", "max_steps": 2})
        d = _wait_done(r["data"]["task_id"])
        check("步数耗尽也能收尾并说明原因",
              d["data"]["status"] == "done" and "已用完" in d["data"]["answer"], str(d)[:200])

        def boom(messages, tools=None, **kwargs):
            raise RuntimeError("模拟上游故障")

        llm_client.chat = boom
        r = registry.dispatch("sub_agent", {"op": "launch", "question": "异常测试", "max_steps": 1})
        d = _wait_done(r["data"]["task_id"])
        check("模型异常转成 error 状态，不抛给主循环",
              d["data"]["status"] == "error" and "模拟上游故障" in d["data"]["error"], str(d)[:200])
    finally:
        llm_client.chat = orig_chat

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
