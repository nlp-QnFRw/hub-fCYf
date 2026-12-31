"""投研小组六角色团队流程：planner →（rag ∥ kg）→ analyst → writer → reviewer（不通过退回 writer ≤2 次）。

与 ../code 的 LangGraph 版差别：编排由 harness 直接调度（不用 langgraph）；
真模型模式下，需要模型的三处（规划、挑行项目、撰稿）通过 SubagentDispatcher 派发子代理完成，
检索 / 精确取数 / 派生值 / 审查仍是确定性代码（和 code 版一致）。

离线模式（默认）三处模型角色走确定性函数，不需要 Ollama，结果完全可复现。
"""
from __future__ import annotations

import copy
import json
from datetime import datetime

from ..agents import AgentRegistry, SubagentDispatcher
from ..config import NUM_CTX, OUTPUTS_DIR, RESERVE
from ..llm import OllamaClient
from ..tools import build_research_tools, calc_tool
from . import corpus, rtools, rules

DEFAULT_QUESTION = "对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，给出结论并标注出处。"

# 七个示例问题（expect: answer = 材料答得了；refuse = 应该拒答）
SAMPLE_QUESTIONS = [
    {"label": "营收与研发占比", "expect": "answer", "question": DEFAULT_QUESTION},
    {"label": "跨年研发投入", "expect": "answer",
     "question": "两家公司 2023 年和 2024 年的研发投入金额分别是多少？谁的研发投入增长更快？"},
    {"label": "单家资产与每股收益", "expect": "answer",
     "question": "海康威视 2024 年的总资产、归母净资产和基本每股收益是多少？"},
    {"label": "研发资本化", "expect": "answer", "question": "两家公司的研发投入资本化情况如何？"},
    {"label": "应拒答：2025 年", "expect": "refuse", "question": "太极股份 2025 年的营业收入是多少？"},
    {"label": "应拒答：预测明年", "expect": "refuse", "question": "哪家公司明年的营收增长更快？"},
    {"label": "应拒答：市盈率", "expect": "refuse", "question": "海康威视 2024 年的市盈率是多少？"},
]

SHORT_CIRCUIT = ("planner", "retriever_rag", "retriever_kg", "analyst", "writer", "reviewer")


class TeamRunner:
    def __init__(self, question: str, *, live: bool = False, client=None,
                 budget: int = NUM_CTX, reserve: int = RESERVE, echo=print):
        self.question = (question or "").strip() or DEFAULT_QUESTION
        self.live = live
        self.budget = budget
        self.echo = echo
        if live and client is None:
            client = OllamaClient()
        self.client = client
        self.dispatcher = None
        if live:
            # 子流程只拿到投研数据工具 + calc；派发器按 agents/*.md 的白名单再裁一次
            team_tools = build_research_tools()
            team_tools.register(calc_tool())
            self.dispatcher = SubagentDispatcher(
                client, team_tools, AgentRegistry(),
                skills=None, budget=budget, reserve=reserve, max_depth=1, depth=0, echo=echo,
            )
        self.state = {
            "question": self.question, "scope": {}, "plan": [], "evidence": [], "analysis": {},
            "numbers": {"items": [], "calcs": []}, "draft": "", "review": {}, "loop_count": 0, "log": [],
        }
        self.updates: list[dict] = []

    # ---- 记账 ------------------------------------------------------------
    def _record(self, node: str, delta: dict, *, mode: str = "code", dispatch: dict | None = None) -> None:
        """合并 delta（evidence/log 按 LangGraph 的 operator.add 语义拼接，其余覆盖）并留快照。"""
        for k, v in delta.items():
            if k in ("log", "evidence") and isinstance(v, list):
                self.state[k] = list(self.state.get(k) or []) + list(v)
            else:
                self.state[k] = v
        entry = {"node": node, "delta": copy.deepcopy(delta), "state": copy.deepcopy(self.state),
                 "mode": mode}
        if dispatch is not None:
            entry["dispatch"] = dispatch
        self.updates.append(entry)

    @staticmethod
    def _summ(rec: dict) -> dict:
        trace = rec.get("trace") or {}
        return {
            "name": rec.get("name", ""), "ok": rec.get("ok", False), "steps": rec.get("steps", 0),
            "tool_calls": rec.get("tool_calls", 0), "elapsed_ms": rec.get("elapsed_total_ms", 0),
            "tokens": [[s.get("prompt_tokens"), s.get("completion_tokens")]
                       for s in trace.get("steps", [])],
            "error": rec.get("error", ""),
        }

    def _run_role(self, name: str, task: str) -> tuple[dict | None, dict]:
        rec = self.dispatcher.run(name, task)
        if not rec["ok"]:
            raise RuntimeError(f"子代理 {name} 失败：{rec['error']}")
        return rec, self._summ(rec)

    # ---- 六个角色 --------------------------------------------------------

    def _planner(self) -> None:
        q = self.question
        scope = rules.detect_scope(q)
        plan = None
        dispatch, mode = None, "code"
        if self.live:
            task = (f"用户问题：{q}\n\n"
                    f"材料覆盖：{'、'.join(corpus.companies())} 的 {'、'.join(corpus.years())} 年年报。\n"
                    "请按要求只输出 JSON（companies / years / subquestions / note）。")
            rec, dispatch = self._run_role("planner", task)
            data = rules.parse_json(rec["answer"])
            if data:
                scope = rules.merge_scope(scope, data)
                plan = [str(s).strip() for s in data.get("subquestions") or [] if str(s).strip()][:3]
            mode = "llm"
        if not plan:
            plan = rules.heuristic_plan(q, scope)
        log = [f"规划：{'、'.join(scope['companies'])} {'、'.join(scope['years'])} 年，拆成 {len(plan)} 个子问题"]
        if scope["unsupported"]:
            log.append(f"规划：材料覆盖不到 {'、'.join(scope['unsupported'])}")
        self._record("planner", {"scope": scope, "plan": plan, "log": log}, mode=mode, dispatch=dispatch)

    def _retriever_rag(self) -> None:
        scope = self.state["scope"]
        items, seen = [], set()
        for line in self.state["plan"]:
            for company in scope["companies"]:
                for year in scope["years"]:
                    res = rtools.search_report(query=line, company=company, year=year, top_k=3)
                    for hit in res.get("data", [])[:2]:
                        text = rules.best_line(hit["text"], line)
                        key = (hit["company"], hit["year"], hit["page"], text)
                        if not text or key in seen:      # 不同子问题可能命中同一行，去重
                            continue
                        seen.add(key)
                        items.append({
                            "source": "rag", "company": hit["company"], "year": hit["year"],
                            "page": hit["page"], "section": hit["section"], "text": text,
                        })
        items = items[:rules.MAX_EVIDENCE]
        self._record("retriever_rag", {"evidence": items,
                                       "log": [f"年报检索：拿到 {len(items)} 条片段（只留结论与出处）"]})

    def _retriever_kg(self) -> None:
        scope = self.state["scope"]
        text = self.question + " " + " ".join(scope["companies"])
        items, seen = [], set()
        for year in scope["years"]:
            res = rtools.query_graph(question=text, year=year)
            for e in res.get("data", []):
                key = (e["src"], e["rel"], e["dst"], e["year"])
                if key in seen:
                    continue
                seen.add(key)
                items.append({
                    "source": "graph", "company": e["doc"], "year": e["year"], "page": e["page"],
                    "section": e["rel"], "rel": e["rel"], "src": e["src"], "dst": e["dst"],
                    "text": f"{e['src']} -[{e['rel']}]-> {e['dst']}；证据：{e['evidence'][:60]}",
                })
        items = items[:rules.MAX_EVIDENCE]
        self._record("retriever_kg", {"evidence": items,
                                      "log": [f"图谱检索：拿到 {len(items)} 条关系边"]})

    def _analyst(self) -> None:
        scope = self.state["scope"]
        if scope["unsupported"]:
            self._record("analyst", {
                "analysis": {"items": [], "how": "材料覆盖不到问题要的东西"},
                "numbers": {"items": [], "calcs": []},
                "log": ["分析：材料覆盖不到问题要的东西，跳过取数"],
            })
            return

        names, how, dispatch, mode = None, "", None, "code"
        if self.live:
            items_menu = rules.menu(scope)
            task = (f"用户问题：{self.question}\n"
                    f"范围：{'、'.join(scope['companies'])} 的 {'、'.join(scope['years'])} 年\n"
                    f"当前可选菜单（只能原样选这些名字）：{'、'.join(items_menu)}\n"
                    "请只输出 JSON：{\"items\": [...]}。")
            rec, dispatch = self._run_role("analyst", task)
            data = rules.parse_json(rec["answer"])
            if data is not None and isinstance(data.get("items"), list):
                # 模型返回 [] 也是合法答案（菜单里没有能回答的项），不退回关键词
                names = rules.normalize_model_items(data["items"], items_menu)
                how = "模型从菜单里挑行项目"
            mode = "llm"
        if names is None:
            names, how = rules.pick_items_offline(self.question, scope)

        items, evidence, missing = rules.collect_numbers(names, scope)
        calcs = rules.derive(items, scope)
        log = (f"分析：{how}，取到 {len(items)} 个数字，算出 {len(calcs)} 个派生值" if names
               else "分析：菜单里没有能回答这个问题的行项目")
        if missing:
            log += f"；{len(missing)} 个行项目在语料里没取到"
        self._record("analyst", {
            "analysis": {"items": names, "how": how, "missing": missing},
            "numbers": {"items": items, "calcs": calcs}, "evidence": evidence, "log": [log],
        }, mode=mode, dispatch=dispatch)

    def _writer_task(self) -> str:
        evidence = "\n".join(f"- [{e['source']}] {e['company']} {e['year']} 第{e['page']}页：{e['text']}"
                             for e in self.state["evidence"])
        numbers = "\n".join(f"- {it['company']} {it['year']} {it['name']}：{rules.fmt(it['value'], it['unit'])}"
                            f"（{it['label']}，第{it['page']}页）" for it in self.state["numbers"]["items"])
        calcs = "\n".join(f"- {c['desc']}：{rules.fmt(c['value'], c['unit'])}（算式 {c['expr']}）"
                          for c in self.state["numbers"]["calcs"])
        parts = [f"问题：{self.question}", "", "证据：", evidence or "（无）", "", "数字：", numbers or "（无）"]
        if calcs:
            parts += ["", "派生值（由计算器算出，直接引用即可）：", calcs]
        missing = self.state["analysis"].get("missing") or []
        if missing:
            parts += ["", "下面这些行项目在材料里没取到，结论里要如实说明，不要补数字："]
            parts += [f"- {m}" for m in missing]
        issues = (self.state.get("review") or {}).get("issues") or []
        if issues:
            parts += ["", "上一稿被退回，必须逐条修正："] + [f"- {i}" for i in issues]
        return "\n".join(parts)

    def _writer(self) -> None:
        reason = rules.refusal_reason(self.state)
        if reason:
            self._record("writer", {"draft": f"无法回答：{reason}",
                                    "log": ["撰稿：材料答不了这个问题，按规则拒答"]})
            return
        if not self.live:
            self._record("writer", {"draft": rules.offline_draft(self.state),
                                    "log": [f"撰稿：第 {self.state['loop_count'] + 1} 稿"]})
            return
        rec, dispatch = self._run_role("writer", self._writer_task())
        draft = rec["answer"].strip()
        self._record("writer", {"draft": draft, "log": [f"撰稿：第 {self.state['loop_count'] + 1} 稿（子代理）"]},
                     mode="llm", dispatch=dispatch)

    def _reviewer(self) -> None:
        review = rules.reviewer_rules(self.state["draft"], self.state["scope"],
                                      self.state["evidence"], self.state["numbers"])
        passed = review["passed"]
        loop_count = self.state["loop_count"] + (0 if passed else 1)
        verdict = "通过" if passed else f"退回（{len(review['issues'])} 条问题）"
        self._record("reviewer", {"review": review, "loop_count": loop_count,
                                  "log": [f"审查：{verdict}"]})

    # ---- 主流程 ----------------------------------------------------------
    def run(self) -> dict:
        self._planner()
        self._retriever_rag()
        self._retriever_kg()
        self._analyst()
        rounds = 0
        while True:
            self._writer()
            self._reviewer()
            rounds += 1
            if rules.route_after_review(self.state["review"], self.state["loop_count"]) == "end":
                break
            if rounds > rules.MAX_LOOPS + 1:      # 双保险：route 已保证最多 3 稿
                break
        return {
            "question": self.question,
            "mode": "live" if self.live else "offline",
            "roles": list(SHORT_CIRCUIT),
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "updates": self.updates,
            "final": copy.deepcopy(self.state),
        }


def run_team(question: str = DEFAULT_QUESTION, *, live: bool = False, client=None,
             budget: int = NUM_CTX, reserve: int = RESERVE, echo=print,
             write_log: bool = True) -> dict:
    record = TeamRunner(question, live=live, client=client, budget=budget, reserve=reserve,
                        echo=echo).run()
    if write_log:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        (OUTPUTS_DIR / "team_run.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return record


def print_record(record: dict) -> None:
    print(f"问题：{record['question']}\n模式：{record['mode']}\n")
    for i, u in enumerate(record["updates"], 1):
        print(f"第 {i} 步  [{u['node']}]" + (f"（{u['mode']}）" if u.get("mode") == "llm" else ""))
        for line in u["delta"].get("log", []):
            print(f"    {line}")
    final = record["final"]
    verdict = "通过" if final["review"].get("passed") else "未通过"
    print(f"\n退回次数：{final['loop_count']}  审查：{verdict}")
    print("\n----- 最终稿 -----")
    print(final["draft"])
