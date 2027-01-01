"""Agent Loop：把用户输入、LLM、技能加载、工具执行和事件串起来。

核心不变量：
1. 每条 assistant 的 tool_call 都必须有一条 tool 消息与之配对；
2. 工具失败不会炸掉循环，而是变成模型可读的错误结果；
3. 最多 max_rounds 轮，避免模型无限调用工具；
4. 每个阶段都通过 emit 发出事件，Web 页面据此渲染每一步。

week11 的「技能渐进式披露」：
- 索引（name/description/when_to_use）常驻 system prompt；
- 用户问题命中触发词时，harness 自动把该技能 SKILL.md 正文注入本轮 system，
  并发出 skill.index -> skill.match -> skill.load 事件；
- 未命中时模型仍可按索引调用 load_skill 工具取正文（会追加一条 skill.load，source=tool）；
- references / scripts 不主动进窗口，由模型按正文用 read_skill_file / run_skill_script 按需读取。

week12 的「异步 Subagent 扩展」：
- 传入 subagent_manager 后，每轮调模型前把已完成的子代理看次通知注入为一条 user 消息；
- 主代理准备给出最终回答时，若还有子代理未完成/结果未投递，默认先等待并继续 ReAct
  （wait_for_subagents=False 时只返回当前答案，结果留在收件箱，下次 run 再收）；
- 子代理通过 denied_tools 在运行时收到结构化拒绝（如 depth_exceeded）；
- 工具执行前可接确定性 tool_hook（如只允许 A/B/C），拦截时不执行工具而是回结构化错误；
- 被上层取消/超时（cancel_event / deadline）时抛 RunCancelled / RunTimeout。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import time
from typing import Any, Callable, Optional

from .events import EmitFn
from .llm_client import LLMClient, LLMResponse
from .tool import ToolContext, ToolRegistry, ToolResult


_TZ_SHANGHAI = timezone(timedelta(hours=8))
_WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def today_text(now: Optional[datetime] = None) -> str:
    """返回给模型看的「今天」：YYYY-MM-DD（星期X），固定 Asia/Shanghai 时区。"""
    now = now or datetime.now(_TZ_SHANGHAI)
    if now.tzinfo is None:
        now = now.replace(tzinfo=_TZ_SHANGHAI)
    now = now.astimezone(_TZ_SHANGHAI)
    return f"{now:%Y-%m-%d}（{_WEEKDAYS[now.weekday()]}）"


def _noop_emit(event_type: str, data: dict[str, Any]) -> None:
    return None


class RunCancelled(RuntimeError):
    """主循环收到取消信号（子代理 cancel / shutdown）；历史可弃用。"""


class RunTimeout(RuntimeError):
    """主循环超过 deadline（通常由子代理 timeout watchdog 触发）。"""


def format_subagent_notifications(notifications: list[dict[str, Any]]) -> str:
    """把收件箱通知格式化成主模型可读的新输入；只含结构化终态，不含子代理中间轨迹。"""
    lines = [
        "[子代理完成通知]",
        f"有 {len(notifications)} 个子代理结束。以下是 Harness 注入的结构化结果"
        "（子代理的中间工具调用与工具结果没有进入主上下文）：",
    ]
    for item in notifications:
        payload = {
            "agent_id": item.get("agent_id"),
            "name": item.get("name"),
            "status": item.get("status"),
            "task": item.get("task"),
            "result": item.get("result"),
        }
        lines.append(json.dumps(payload, ensure_ascii=False, default=str))
    lines.append("请根据这些结果继续当前任务；如果全部子代理都已结束，请向用户汇总。")
    return "\n".join(lines)


def _assistant_history_message(message: dict[str, Any]) -> dict[str, Any]:
    """只保留模型下一轮需要的 assistant 字段，避免把 UI/专有字段回传。"""
    history: dict[str, Any] = {
        "role": "assistant",
        "content": message.get("content"),
    }
    if message.get("reasoning_content"):
        history["reasoning_content"] = message["reasoning_content"]
    if message.get("tool_calls"):
        history["tool_calls"] = message["tool_calls"]
    return history


def _parse_arguments(raw: Any) -> tuple[dict[str, Any], Optional[str]]:
    if raw is None or raw == "":
        return {}, None
    if isinstance(raw, dict):
        return raw, None
    if not isinstance(raw, str):
        return {}, f"arguments 不是字符串而是 {type(raw).__name__}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return {}, f"arguments 不是合法 JSON: {exc.msg}"
    if not isinstance(parsed, dict):
        return {}, f"arguments 必须是 JSON 对象，实际是 {type(parsed).__name__}"
    return parsed, None


def _sources_from_annotations(annotations: Any) -> list[dict[str, Any]]:
    """把方舟 Chat Completions 的 citations（annotations）归一化成来源列表。"""
    if not isinstance(annotations, list):
        return []
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for annotation in annotations:
        if not isinstance(annotation, dict) or annotation.get("type") != "url_citation":
            continue
        payload = annotation.get("url_citation")
        payload = payload if isinstance(payload, dict) else annotation
        url = payload.get("url")
        if not isinstance(url, str) or not url or url in seen:
            continue
        seen.add(url)
        title = payload.get("title")
        summary = payload.get("summary") or payload.get("snippet") or ""
        site_name = payload.get("site_name") or payload.get("site") or ""
        date = payload.get("publish_time") or payload.get("date")
        sources.append(
            {
                "title": title if isinstance(title, str) and title else url,
                "url": url,
                "snippet": summary if isinstance(summary, str) else "",
                "summary": summary if isinstance(summary, str) else "",
                "site_name": site_name if isinstance(site_name, str) and site_name else None,
                "date": date if isinstance(date, str) and date else None,
            }
        )
    return sources


class Harness:
    """简易 Agent Harness。

    使用方式：
        harness = Harness(LLMClient(...), registry, skill_registry=SkillRegistry(), system_prompt=...)
        answer = harness.run("今天有什么新闻？", emit=my_emit)
    """

    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        *,
        system_prompt: str = "",
        max_rounds: int = 8,
        enable_web_search: bool = False,
        skill_registry: Any = None,
        skill_auto_load: bool = True,
        skill_auto_load_max: int = 2,
        today: Optional[str] = None,
        subagent_manager: Any = None,
        subagent_wait_on_finish: bool = True,
        subagent_wait_timeout: Optional[float] = None,
        denied_tools: Optional[dict[str, str]] = None,
        tool_hook: Optional[Callable[[str, dict[str, Any], ToolContext], Optional[str]]] = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_rounds = max_rounds
        self.enable_web_search = enable_web_search
        # 传 None 时保持 week10 的行为：不注入技能索引、不发 skill.* 事件。
        self.skill_registry = skill_registry
        self.skill_auto_load = skill_auto_load
        self.skill_auto_load_max = max(1, int(skill_auto_load_max))
        self._today_override = today
        self.last_skills_loaded: list[str] = []
        self.subagent_manager = subagent_manager
        self.subagent_wait_on_finish = bool(subagent_wait_on_finish)
        self.subagent_wait_timeout = subagent_wait_timeout
        self.denied_tools = dict(denied_tools or {})
        self.tool_hook = tool_hook
        self.last_stopped = False
        self.last_subagent_notifications = 0
        if enable_web_search and len(registry) > 0:
            # 方舟 Chat API 中 tools 与 web_search_options 不能同时生效。
            raise ValueError("内置联网搜索模式不能同时注册本地工具")
        self.messages: list[dict[str, Any]] = []
        self.last_rounds = 0
        self.last_tool_calls = 0
        base = self._render_base_system()
        if base:
            self.messages.append({"role": "system", "content": base})

    # ------------------------------------------------------------------
    # 技能 / system prompt 组装
    # ------------------------------------------------------------------
    def _render_base_system(self) -> str:
        """常驻部分：system prompt（替换 {today}）+ 技能索引。不含任何技能正文。"""
        today = self._today_override or today_text()
        text = self.system_prompt.replace("{today}", today)
        if self.skill_registry is not None:
            index = self.skill_registry.index_block()
            if index:
                text = (text + "\n\n" + index).strip()
        return text

    def _apply_system(self, content: str) -> None:
        """把本轮 system 放回 messages[0]；保留历史里的 user/assistant/tool 消息。"""
        if content:
            if self.messages and self.messages[0].get("role") == "system":
                self.messages[0] = {"role": "system", "content": content}
            else:
                self.messages.insert(0, {"role": "system", "content": content})
        elif self.messages and self.messages[0].get("role") == "system":
            self.messages.pop(0)

    def reset(self) -> None:
        """清空会话历史，保留 system prompt（和技能索引，不含已加载的正文）。"""
        base = self._render_base_system()
        self.messages = []
        if base:
            self.messages.append({"role": "system", "content": base})
        self.last_rounds = 0
        self.last_tool_calls = 0
        self.last_skills_loaded = []
        self.last_stopped = False
        self.last_subagent_notifications = 0

    def run(
        self,
        user_input: str,
        *,
        emit: Optional[EmitFn] = None,
        run_id: Optional[str] = None,
        wait_for_subagents: Optional[bool] = None,
        cancel_event: Any = None,
        deadline: Optional[float] = None,
    ) -> str:
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError("user_input 必须是非空字符串")
        if self.max_rounds <= 0:
            raise ValueError("max_rounds 必须大于 0")

        emit = emit or _noop_emit
        user_input = user_input.strip()
        self.messages.append({"role": "user", "content": user_input})
        self.last_rounds = 0
        self.last_tool_calls = 0
        self.last_skills_loaded = []
        self.last_stopped = False
        self.last_subagent_notifications = 0
        wait_on_finish = (
            self.subagent_wait_on_finish if wait_for_subagents is None else bool(wait_for_subagents)
        )

        def check_abort(stage: str) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise RunCancelled(f"主循环被取消（{stage}）")
            if deadline is not None and time.monotonic() >= deadline:
                raise RunTimeout(f"主循环超过 deadline（{stage}）")

        # ---- 技能：索引常驻；规则命中 -> 自动加载正文（渐进式披露第 1+2 层）----
        base_system = self._render_base_system()
        auto_bodies: list[str] = []
        index_chars = 0
        if self.skill_registry is not None:
            skills = self.skill_registry.list_skills()
            index_text = self.skill_registry.index_block()
            index_chars = len(index_text)
            emit(
                "skill.index",
                {
                    "count": len(skills),
                    "names": [skill.name for skill in skills],
                    "chars": index_chars,
                    "index": index_text,
                },
            )
            hits = self.skill_registry.match(user_input)
            emit("skill.match", {"query": user_input, "hits": hits})
            if self.skill_auto_load:
                for hit in hits[: self.skill_auto_load_max]:
                    name = str(hit.get("name", ""))
                    body = self.skill_registry.load(name)
                    if not body:
                        continue
                    if name not in self.last_skills_loaded:
                        self.last_skills_loaded.append(name)
                    auto_bodies.append(f"【技能正文：{name}】\n{body}")
                    emit(
                        "skill.load",
                        {
                            "name": name,
                            "source": "rule",
                            "chars": len(body),
                            "path": f"skills/{name}/SKILL.md",
                            "body": body,
                            "matched": list(hit.get("matched", [])),
                        },
                    )
        system_content = "\n\n".join(part for part in [base_system, *auto_bodies] if part)
        self._apply_system(system_content)

        # max_rounds 只数「带工具调用的轮次」。子代理等待后的收尾轮（模型返回 final、
        # Harness 挂起等通知再继续）不占工具预算，避免 max_rounds 吃紧时把汇总截成 fallback。
        round_index = 0
        tool_rounds = 0
        while tool_rounds < self.max_rounds:
            round_index += 1
            self.last_rounds = round_index
            check_abort(f"round-{round_index}-start")
            # ---- 子代理完成通知：在下一轮调模型前作为新输入注入（每个结果只投递一次）----
            if self.subagent_manager is not None:
                self.subagent_manager.bind_emitter(emit)
                notifications = self.subagent_manager.drain_notifications()
                if notifications:
                    injected = format_subagent_notifications(notifications)
                    self.messages.append({"role": "user", "content": injected})
                    self.last_subagent_notifications += len(notifications)
                    emit(
                        "subagent.injected",
                        {
                            "round": round_index,
                            "count": len(notifications),
                            "agent_ids": [item.get("agent_id") for item in notifications],
                            "statuses": [item.get("status") for item in notifications],
                            "content": injected,
                        },
                    )
            emit(
                "llm.request",
                {
                    "round": round_index,
                    "message_count": len(self.messages),
                    "tools": self.registry.list_tools(),
                    "model": getattr(self.llm, "model", ""),
                    "web_search": self.enable_web_search,
                    "skills": list(self.last_skills_loaded),
                    "system_chars": len(system_content),
                    "skill_index_chars": index_chars,
                },
            )

            chat_kwargs: dict[str, Any] = {"tools": self.registry.get_schemas()}
            if self.enable_web_search:
                chat_kwargs["web_search"] = True
            response = self.llm.chat(self.messages, **chat_kwargs)
            if not isinstance(response, LLMResponse):
                # 兼容测试用 Fake LLM 直接返回 message dict 的情况。
                if isinstance(response, dict):
                    response = LLMResponse(message=response)
                else:
                    raise TypeError("LLM.chat 必须返回 LLMResponse 或 message dict")
            check_abort(f"round-{round_index}-after-llm")

            message = response.message
            content = message.get("content")
            content = content if isinstance(content, str) else ""
            calls = message.get("tool_calls")
            if not isinstance(calls, list):
                calls = []

            annotations = message.get("annotations")
            annotations = annotations if isinstance(annotations, list) else []
            tool_usage = response.usage.get("tool_usage") if isinstance(response.usage, dict) else {}
            web_search_count = 0
            if isinstance(tool_usage, dict):
                raw_count = tool_usage.get("web_search", 0)
                web_search_count = raw_count if isinstance(raw_count, int) and raw_count > 0 else 0

            if self.enable_web_search:
                search_sources = _sources_from_annotations(annotations)
                emit(
                    "web_search.result",
                    {
                        "round": round_index,
                        "count": web_search_count,
                        "used": bool(web_search_count or search_sources),
                        "sources": search_sources,
                    },
                )

            prepared: list[dict[str, Any]] = []
            ui_calls: list[dict[str, Any]] = []
            for index, call in enumerate(calls):
                call = call if isinstance(call, dict) else {}
                function = call.get("function")
                function = function if isinstance(function, dict) else {}
                call_id = call.get("id") or f"call_{round_index}_{index}"
                name = function.get("name")
                name = name if isinstance(name, str) else ""
                raw_arguments = function.get("arguments")
                arguments, parse_error = _parse_arguments(raw_arguments)
                prepared.append(
                    {
                        "id": call_id,
                        "name": name,
                        "arguments": arguments,
                        "parse_error": parse_error,
                    }
                )
                ui_calls.append(
                    {
                        "id": call_id,
                        "name": name,
                        "arguments": arguments,
                        "arguments_raw": raw_arguments if isinstance(raw_arguments, str) else raw_arguments,
                        "parse_error": parse_error,
                    }
                )

            emit(
                "llm.response",
                {
                    "round": round_index,
                    "content": content,
                    "tool_calls": ui_calls,
                    "finish_reason": response.finish_reason,
                    "usage": response.usage,
                    "annotations": annotations,
                    "web_search_count": web_search_count,
                },
            )

            if not calls:
                # 主代理想收尾时，如果还有子代理在跑或结果还没投递：默认先挂起等齐，
                # 下一轮带着完成通知继续 ReAct；wait_for_subagents=False 时直接返回，
                # 结果留在收件箱，下一次 run 再注入（对应课堂「主停子不停」）。
                if (
                    self.subagent_manager is not None
                    and wait_on_finish
                    and (
                        self.subagent_manager.has_active()
                        or self.subagent_manager.has_undelivered()
                    )
                ):
                    self.messages.append(_assistant_history_message(message))
                    active_ids = self.subagent_manager.active_ids()
                    emit(
                        "subagent.wait",
                        {
                            "round": round_index,
                            "active": active_ids,
                            "reason": "main_final_deferred_until_subagents_done",
                        },
                    )
                    if active_ids:
                        self.subagent_manager.wait_all(timeout=self.subagent_wait_timeout)
                    continue
                self.messages.append(_assistant_history_message(message))
                emit(
                    "assistant.message",
                    {
                        "content": content,
                        "rounds": round_index,
                        "tool_calls": self.last_tool_calls,
                        "skills": list(self.last_skills_loaded),
                    },
                )
                return content

            tool_rounds += 1
            # 先把 assistant 的 tool_call 请求记入历史，再追加对应的 tool 结果。
            self.messages.append(_assistant_history_message(message))

            # @doc *** 每个 tool_call 都必须在后面补一条同 id 的 tool 消息，
            # 否则下一轮 Chat Completions 会因缺少配对结果而报 400。
            context = ToolContext(run_id=run_id or "", original_question=user_input)
            for call in prepared:
                call_id = call["id"]
                name = call["name"]
                arguments = call["arguments"]
                parse_error = call["parse_error"]

                emit(
                    "tool.call",
                    {
                        "round": round_index,
                        "id": call_id,
                        "name": name,
                        "arguments": arguments,
                        "parse_error": parse_error,
                    },
                )

                if parse_error:
                    result_content = f"[工具参数错误] {name}: {parse_error}"
                    ok = False
                    metadata: dict[str, Any] = {}
                    error: Optional[str] = parse_error
                else:
                    # denied_tools 是硬闸门：即使同名工具已注册，也先拒绝、不执行。
                    denied_code = self.denied_tools.get(name)
                    tool = None if denied_code is not None else self.registry.get(name)
                    if denied_code is not None:
                        denied_payload = {
                            "ok": False,
                            "error": {
                                "code": denied_code,
                                "message": f"工具 {name} 在当前代理被运行时拒绝（denied_tools）",
                            },
                        }
                        result_content = json.dumps(denied_payload, ensure_ascii=False)
                        ok = False
                        metadata = {"denied": True, "error_code": denied_code}
                        error = denied_code
                        emit(
                            "tool.denied",
                            {
                                "round": round_index,
                                "id": call_id,
                                "name": name,
                                "code": denied_code,
                            },
                        )
                    elif tool is None:
                        result_content = f"[错误] 未注册的工具: {name}"
                        ok = False
                        metadata = {}
                        error = f"未注册的工具: {name}"
                    else:
                        hook_reason: Optional[str] = None
                        if self.tool_hook is not None:
                            try:
                                hook_reason = self.tool_hook(name, arguments, context)
                            except Exception as exc:  # Hook 自己坏了也要回给模型，而不是炸循环
                                hook_reason = f"tool_hook 异常: {type(exc).__name__}: {exc}"
                        if hook_reason:
                            hook_payload = {
                                "ok": False,
                                "error": {"code": "hook_blocked", "message": hook_reason},
                            }
                            result_content = json.dumps(hook_payload, ensure_ascii=False)
                            ok = False
                            metadata = {"blocked_by_hook": True}
                            error = hook_reason
                            emit(
                                "hook.blocked",
                                {
                                    "round": round_index,
                                    "id": call_id,
                                    "name": name,
                                    "arguments": arguments,
                                    "reason": hook_reason,
                                },
                            )
                        else:
                            try:
                                result = tool.execute(arguments, context)
                                if isinstance(result, ToolResult):
                                    result_content = result.content
                                    metadata = result.data
                                else:
                                    result_content = str(result)
                                    metadata = {}
                                ok = True
                                error = None
                            except Exception as exc:  # 工具失败变成工具结果，让模型继续决策
                                result_content = f"[工具执行错误] {type(exc).__name__}: {exc}"
                                ok = False
                                metadata = {}
                                error = f"{type(exc).__name__}: {exc}"

                emit(
                    "tool.result",
                    {
                        "round": round_index,
                        "id": call_id,
                        "name": name,
                        "ok": ok,
                        "content": result_content,
                        "metadata": metadata,
                        "error": error,
                    },
                )
                # 模型主动调用 load_skill：也记一条 skill.load，页面与轨迹能看见「按需加载」。
                if name == "load_skill" and ok and isinstance(metadata, dict) and metadata.get("skill"):
                    loaded_name = str(metadata["skill"])
                    if loaded_name not in self.last_skills_loaded:
                        self.last_skills_loaded.append(loaded_name)
                    emit(
                        "skill.load",
                        {
                            "name": loaded_name,
                            "source": "tool",
                            "chars": int(metadata.get("body_chars") or 0),
                            "path": metadata.get("path") or f"skills/{loaded_name}/SKILL.md",
                        },
                    )
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": result_content,
                    }
                )
                self.last_tool_calls += 1

            # 本轮的 tool_call 都已配对到 tool 结果后再检查取消/超时；
            # 避免在历史里留下「有 tool_call、没有对应 tool 消息」的残缺消息序列。
            check_abort(f"round-{round_index}-after-tools")

        fallback = (
            f"(达到最大工具调用轮次 {self.max_rounds}，仍未得到最终回答。"
            "可以缩小问题范围，或提高 HARNESS_MAX_ROUNDS / max_rounds 后重试)"
        )
        self.messages.append({"role": "assistant", "content": fallback})
        self.last_stopped = True
        emit(
            "assistant.message",
            {
                "content": fallback,
                "rounds": self.last_rounds,
                "tool_calls": self.last_tool_calls,
                "skills": list(self.last_skills_loaded),
                "stopped": True,
            },
        )
        return fallback
