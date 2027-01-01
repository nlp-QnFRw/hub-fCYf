"""技能驱动的对话 Agent：把 SKILL.md 的操作步骤映射成真实工具。

技能不再只是塞进提示词的一段固定文字：模型在对话中自己决定调用哪个工具
（Function Calling），技能正文规定操作顺序与红线，harness 只负责暴露工具
schema、执行、把结果回填、记录轨迹与 token 账本。

工具范围按技能声明：
  competitor_product_watch → competitor_status / competitor_query / competitor_mappings /
                             competitor_update / competitor_report / skill_read_reference
"""
from __future__ import annotations

import asyncio
import json
import re
import threading
from datetime import datetime
from pathlib import Path

from . import competitor as comp
from . import skills as skill_registry

AGENT_NOTE = (
    "你可以调用函数工具来执行技能流程：涉及状态、数据、更新、报告时先调用工具，再依据工具返回回答。"
    "不要声称已经抓取或更新过，除非 competitor_update 返回 ok=true；工具失败时如实说明。"
    "同一轮里不要用相同参数重复调用同一工具。"
)

_UPDATE_LOCK = threading.Lock()

CATEGORIES = ["伺服驱动", "变频器", "PLC / 控制器", "人机界面", "远程 I/O"]
REPORT_SECTIONS = {
    "summary": ("1", "2"),
    "comparison": ("3",),
    "replacement": ("4", "5", "6"),
    "all": (),
}


def _tool(name: str, description: str, parameters: dict, required: list[str] | None = None) -> dict:
    schema = {"type": "object", "properties": parameters, "additionalProperties": False}
    if required:
        schema["required"] = required
    return {"type": "function", "function": {"name": name, "description": description, "parameters": schema}}


TOOLS = [
    _tool(
        "competitor_status",
        "查看竞品库当前快照：最近抓取时间、距今天数、各系列抓取与证据校验状态、待复核项、历史快照。"
        "回答新鲜度问题或决定是否更新前先调用。",
        {},
    ),
    _tool(
        "competitor_query",
        "查询已入库的西门子竞品系列：规格、定位、亮点、生命周期、来源 URL、证据校验状态，并返回关联对标结论。"
        "不传参数则返回全部系列目录；竞品库未收录时不要编造。",
        {
            "keyword": {"type": "string", "description": "系列名/型号/品类关键词，如 V90、S200、G120、PLC、伺服"},
            "category": {"type": "string", "enum": CATEGORIES, "description": "可选品类筛选"},
        },
    ),
    _tool(
        "competitor_mappings",
        "查询西门子→汇川的对标结论、双方要点、风险、迁移步骤，以及按场景的替换路线和汇川侧参数。",
        {
            "series": {"type": "string", "description": "西门子系列关键词，如 V90、G120C、S7-1200；不传返回全部"},
            "category": {"type": "string", "enum": CATEGORIES, "description": "可选品类筛选"},
        },
    ),
    _tool(
        "competitor_update",
        "立即抓取西门子官方来源更新竞品库，并重新生成对比与替换方案报告。逐来源遵守 robots 且限速 1.5s，"
        "约需数十秒。仅在用户明确要求抓取/更新/刷新/重跑竞品库时调用。",
        {"brand": {"type": "string", "enum": ["siemens"], "description": "品牌，目前仅支持 siemens"}},
    ),
    _tool(
        "competitor_report",
        "读取最近生成的竞品对比与替换方案报告（Markdown 分节）。需要完整内容或更新后核对报告时调用。",
        {
            "section": {
                "type": "string",
                "enum": ["summary", "comparison", "replacement", "all"],
                "description": "summary=概览与产品矩阵；comparison=竞品对比；replacement=替换方案；all=全文",
            }
        },
    ),
    _tool(
        "skill_read_reference",
        "读取技能 references/ 下的补充资料：sources.md（来源与抓取策略）、schema.md（字段口径）、pitfalls.md（常见坑）。"
        "只有需要细节时再读。",
        {"file": {"type": "string", "enum": ["sources.md", "schema.md", "pitfalls.md"], "description": "references 文件名"}},
        ["file"],
    ),
]
TOOL_NAMES = [tool["function"]["name"] for tool in TOOLS]
SKILL_TOOLS = {"competitor_product_watch": TOOL_NAMES}
DELEGATE_NAME = "delegate_to_subagent"
DELEGATE_TOOL = _tool(
    DELEGATE_NAME,
    "派一个独立子代理核验竞品资料。它可使用本轮已授予的业务工具并返回结论。"
    "用户要求子代理时先派发，再根据返回结果回答。",
    {"task": {"type": "string", "minLength": 1, "maxLength": 1200,
              "description": "自包含的任务，写明要查的型号、指标及交付要求"}},
    ["task"],
)
DELEGATE_NOTE = (
    "用户明确要求派子代理时，先用 delegate_to_subagent 派发，任务里写全型号和交付要求。"
    "根据子代理的工具证据给用户最终答复，保留来源 URL；失败时如实说明。"
)


def tool_names_for(skill_name: str) -> list[str]:
    names = SKILL_TOOLS.get(skill_name, [])
    return [*names, DELEGATE_NAME] if names else []


def specs_for(skill_names: list[str]) -> list[dict]:
    """按命中的技能返回允许模型调用的工具 schema（未声明工具的技能为空）。"""
    allowed: list[str] = []
    for name in skill_names:
        for tool_name in tool_names_for(name):
            if tool_name not in allowed:
                allowed.append(tool_name)
    return [tool for tool in [*TOOLS, DELEGATE_TOOL] if tool["function"]["name"] in allowed]


def parse_arguments(function: dict) -> dict:
    args = json.loads(function.get("arguments", "{}"))
    if not isinstance(args, dict):
        raise ValueError("工具参数必须是 JSON 对象")
    return args


def tool_result_text(result: dict) -> str:
    text = json.dumps(result, ensure_ascii=False, default=str)
    if len(text) <= 8000:
        return text
    if "tool_calls" in result:
        compact = {**result, "content": result["content"][:2000], "truncated": True,
                   "tool_calls": [{"name": call["name"][:80], "ok": call["ok"]}
                                  for call in result["tool_calls"]]}
        return json.dumps(compact, ensure_ascii=False)
    return json.dumps({"ok": result.get("ok", True), "truncated": True,
                       "preview": text[:3500]}, ensure_ascii=False)


def _skill_dir(skill_name: str = "competitor_product_watch") -> Path:
    for skill in skill_registry.list_skills():
        if skill["name"] == skill_name:
            return skill["path"].parent
    return skill_registry.SKILLS_DIR / skill_name


def _days_since(stamp: str | None) -> int | None:
    if not stamp:
        return None
    try:
        moment = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    return (datetime.now() - moment).days


def _read_reference(file: str) -> dict:
    base = (_skill_dir() / "references").resolve()
    target = (base / file).resolve()
    if base not in target.parents or not target.is_file():
        available = sorted(p.name for p in base.glob("*")) if base.exists() else []
        return {"ok": False, "error": f"references 下不存在 {file}", "available": available}
    text = target.read_text("utf-8").strip()
    limit = 6000
    truncated = len(text) > limit
    return {
        "ok": True, "summary": f"已读取 references/{file}（{len(text)} 字符）",
        "file": file, "chars": len(text), "truncated": truncated,
        "content": text[:limit] + ("\n…（已截断）" if truncated else ""),
    }


def _status() -> dict:
    snapshot = comp.read_json(comp.snapshot_path("siemens"))
    meta = snapshot.get("meta") or {}
    last_fetch_at = meta.get("last_fetch_at")
    days = _days_since(last_fetch_at)
    products = []
    for product in snapshot.get("products", []):
        state = product.get("last_fetch") or {}
        products.append({
            "series": product["series"], "category_cn": product["category_cn"],
            "status": state.get("status", "未抓取"),
            "sources_ok": state.get("sources_ok"), "sources_fetched": state.get("sources_fetched"),
            "checks_missing": state.get("checks_missing") or [],
            "fetched_at": state.get("at"),
            "lifecycle": (product.get("lifecycle") or {}).get("label", ""),
        })
    needs_review = [row["series"] for row in products if row["status"] != "ok"]
    snapshots = sorted(path.name for path in comp.SNAPSHOTS.glob("siemens-*.json"))
    changes = 0
    if comp.CHANGELOG.exists():
        changes = len([line for line in comp.CHANGELOG.read_text("utf-8").splitlines() if line.strip()])
    stale = days is None or days > 7
    state = ("需要复核" if needs_review else "") or ("快照超过 7 天" if stale else "正常")
    return {
        "ok": True,
        "summary": f"最近抓取 {last_fetch_at or '未抓取'}（{days if days is not None else '?'} 天前），"
                   f"{len(products)} 个系列，待复核 {'、'.join(needs_review) or '无'}；共 {changes} 条变更记录",
        "brand_cn": snapshot.get("brand_cn", "西门子"),
        "snapshot_date": snapshot.get("updated_at"),
        "last_fetch_at": last_fetch_at,
        "days_since_fetch": days,
        "stale": stale,
        "freshness": state,
        "series_count": len(products),
        "needs_review": needs_review,
        "products": products,
        "snapshots": snapshots[-8:],
        "changelog_entries": changes,
        "report_file": f"data/competitors/reports/siemens-{comp.today()}.md",
        "report_exists": (comp.REPORTS / f"siemens-{comp.today()}.md").exists(),
    }


def _family_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[A-Za-z0-9]+(?:[- ][A-Za-z0-9]+)?", text or "")
    return [token.lower() for token in tokens if len(token) >= 2]


def _product_comparison(product: dict, comparisons: list[dict]) -> dict | None:
    for item in comparisons:
        if item["siemens_series"].lower() == product["series"].lower():
            return item
    series_low = product["series"].lower()
    for item in comparisons:
        target = item["siemens_series"].lower()
        for token in ("v90", "s200", "g120c", "g120x", "v20", "ktp700", "et 200sp", "s7-1200", "s7-200"):
            if token in series_low and token in target:
                return item
    return None


def _compact_comparison(item: dict, refs: dict) -> dict:
    return {
        "siemens_series": item["siemens_series"],
        "inovance_series": [refs[ref]["series"] if ref in refs else ref for ref in item.get("inovance_ref", [])],
        "verdict": item.get("verdict"), "confidence": item.get("confidence"),
        "siemens_edge": item.get("siemens_edge", []), "inovance_edge": item.get("inovance_edge", []),
        "risks": item.get("risks", []), "migration_steps": item.get("migration_steps", []),
    }


def _query(keyword: str | None = None, category: str | None = None) -> dict:
    snapshot = comp.read_json(comp.snapshot_path("siemens"))
    mappings = comp.read_json(comp.DATA / "mappings.json")
    refs = mappings.get("inovance_ref", {})
    comparisons = mappings.get("comparisons", [])
    products = snapshot.get("products", [])
    keyword = (keyword or "").strip().lower()
    if not keyword and not category:
        catalog = [f"{p['series']}（{p['category_cn']}）" for p in products]
        return {
            "ok": True, "summary": f"竞品库共 {len(products)} 个系列（快照 {snapshot.get('updated_at')}）",
            "mode": "catalog", "updated_at": snapshot.get("updated_at"),
            "series": catalog,
            "hint": "请传入 keyword 或 category 查询具体系列的规格与来源。",
        }
    matched: list[tuple[int, dict]] = []
    for product in products:
        if category and product.get("category_cn") != category:
            continue
        head = " ".join([product.get("series", ""), product.get("id", ""), product.get("category_cn", ""),
                         product.get("product_name", "")]).lower()
        if not keyword:
            matched.append((1, product))
            continue
        if keyword in head:
            matched.append((2, product))
        elif keyword in " ".join([product.get("positioning", ""), " ".join(product.get("highlights", [])),
                                  json.dumps(product.get("specs", {}), ensure_ascii=False)]).lower():
            matched.append((1, product))
    if not matched:
        return {
            "ok": True, "summary": "竞品库未收录该关键词", "matched": 0,
            "available": [p["series"] for p in products],
            "hint": "竞品库未收录，回答时必须说明未收录，不得编造该系列参数。",
        }
    top = max(score for score, _ in matched)
    matched = [product for score, product in matched if score == top]
    items = []
    for product in matched[:6]:
        state = product.get("last_fetch") or {}
        comparison = _product_comparison(product, comparisons)
        items.append({
            "series": product["series"], "category_cn": product["category_cn"],
            "positioning": product.get("positioning", ""),
            "specs": product.get("specs", {}), "highlights": product.get("highlights", []),
            "lifecycle": product.get("lifecycle") or {},
            "last_fetch": {
                "at": state.get("at"), "status": state.get("status", "未抓取"),
                "checks_missing": state.get("checks_missing") or [],
            },
            "sources": [
                {"title": source.get("title"), "url": source.get("url"),
                 "http_status": source.get("http_status"), "fetched_at": source.get("fetched_at"),
                 "content_hash": source.get("content_hash")}
                for source in product.get("sources", [])
            ],
            "image": (product.get("image") or {}).get("path"),
            "comparison": _compact_comparison(comparison, refs) if comparison else None,
        })
    names = "、".join(item["series"] for item in items[:4])
    return {
        "ok": True, "summary": f"查到 {len(matched)} 个系列：{names}；抓取时间见 last_fetch 与 sources",
        "updated_at": snapshot.get("updated_at"), "matched": len(matched), "items": items,
    }


def _mappings(series: str | None = None, category: str | None = None) -> dict:
    mappings = comp.read_json(comp.DATA / "mappings.json")
    refs = mappings.get("inovance_ref", {})
    comparisons = mappings.get("comparisons", [])
    routes = mappings.get("replacement_routes", [])
    category_map = {"伺服驱动": "servo", "变频器": "inverter", "PLC / 控制器": "plc", "人机界面": "hmi", "远程 I/O": "io"}
    category_key = category_map.get(category or "", "")
    picked = comparisons
    if category_key:
        picked = [item for item in picked if item.get("category") == category_key]
    if series:
        lowered = series.strip().lower()
        picked = [item for item in picked if lowered in item["siemens_series"].lower() or item["siemens_series"].lower() in lowered]
        if not picked:
            tokens = [token for token in _family_tokens(series) if token not in {"sinamics", "simatic", "hmi"}]
            picked = [item for item in comparisons
                      if any(token in item["siemens_series"].lower() for token in tokens)]
    if not picked and (series or category):
        return {
            "ok": True, "summary": "未找到对应的对标条目", "matched": 0,
            "available": [item["siemens_series"] for item in comparisons],
        }
    out = [_compact_comparison(item, refs) for item in picked]
    used_refs = sorted({ref for item in picked for ref in item.get("inovance_ref", [])})
    inovance = []
    for ref in used_refs:
        if ref in refs:
            entry = refs[ref]
            inovance.append({"id": ref, "series": entry["series"], "category": entry["category"],
                             "specs": entry.get("specs", {}), "sources": entry.get("sources", [])})
    route_items = routes
    if series or category:
        tokens = {token for item in out for edge in item["inovance_series"] for token in _family_tokens(edge)}
        if series:
            tokens |= set(_family_tokens(series)) - {"sinamics", "simatic", "hmi"}
        tokens |= {token for item in out for token in _family_tokens(item["siemens_series"])}
        route_items = [route for route in routes
                       if any(token in json.dumps(route, ensure_ascii=False).lower() for token in tokens)] or []
    names = "；".join(f"{item['siemens_series']}→{'/'.join(item['inovance_series'])}：{item['verdict']}" for item in out[:4])
    return {
        "ok": True, "summary": f"对标结论 {len(out)} 组（{names}）；场景路线 {len(route_items)} 条",
        "updated_at": mappings.get("updated_at"),
        "comparisons": out, "inovance_refs": inovance,
        "replacement_routes": route_items,
        "not_recommended": mappings.get("not_recommended", []) if not (series or category) else [],
    }


def _update(brand: str = "siemens") -> dict:
    brand = brand if brand in {"siemens"} else "siemens"
    if not _UPDATE_LOCK.acquire(blocking=False):
        return {"ok": False, "summary": "已有一次竞品库更新正在进行", "error": "已有一次竞品库更新正在进行，请稍后再试"}
    started = datetime.now()
    try:
        result = comp.fetch(brand)
        report_path = comp.report(brand)
        elapsed = round((datetime.now() - started).total_seconds(), 1)
        missing = sum(len(quotes) for quotes in (result.get("checks_missing") or {}).values())
        return {
            "ok": True,
            "summary": f"抓取完成：{result['products']} 个系列、来源 {result['sources_ok']}/{result['sources_fetched']} 成功，"
                       f"校验缺失 {missing} 条，变化 {len(result['changes'])} 项，耗时 {elapsed}s",
            "brand_cn": "西门子", "finished_at": comp.now(), "elapsed_seconds": elapsed,
            "products": result["products"],
            "sources_ok": result["sources_ok"], "sources_fetched": result["sources_fetched"],
            "checks_missing": result.get("checks_missing") or {},
            "changes": result.get("changes") or [],
            "snapshot": Path(result["snapshot"]).name,
            "report": report_path.name,
        }
    except Exception as exc:  # 抓取或写报告失败要如实返回给模型与用户
        return {"ok": False, "summary": "竞品库更新失败", "error": f"{type(exc).__name__}: {exc}"[:200]}
    finally:
        _UPDATE_LOCK.release()


def _report_section(section: str = "summary") -> dict:
    section = section if section in REPORT_SECTIONS else "summary"
    path = comp.REPORTS / f"siemens-{comp.today()}.md"
    if not path.exists():
        path = comp.report("siemens")
    text = path.read_text("utf-8")
    prefixes = REPORT_SECTIONS[section]
    if prefixes:
        parts = re.split(r"(?m)^(?=## )", text)
        chosen = [part for part in parts
                  if any(re.match(rf"^## {prefix}\.\s", part) for prefix in prefixes)]
        body = (parts[0] if parts and not parts[0].startswith("## ") else "") + "".join(chosen)
    else:
        body = text
    limit = 7000
    truncated = len(body) > limit
    return {
        "ok": True,
        "summary": f"报告 {path.name} · {section} · {len(body)} 字符",
        "file": f"data/competitors/reports/{path.name}",
        "section": section,
        "chars": len(body),
        "truncated": truncated,
        "content": body[:limit] + ("\n…（已截断，可换更小的 section 读取）" if truncated else ""),
    }


async def dispatch(name: str, args: dict | None = None) -> dict:
    """执行模型发起的工具调用；阻塞操作放到线程池，异常统一转成 ok=False。"""
    args = args if isinstance(args, dict) else {}
    try:
        if name == "skill_read_reference":
            return await asyncio.to_thread(_read_reference, str(args.get("file", "")))
        if name == "competitor_status":
            return await asyncio.to_thread(_status)
        if name == "competitor_query":
            return await asyncio.to_thread(_query, args.get("keyword"), args.get("category"))
        if name == "competitor_mappings":
            return await asyncio.to_thread(_mappings, args.get("series"), args.get("category"))
        if name == "competitor_update":
            return await asyncio.to_thread(_update, str(args.get("brand", "siemens")))
        if name == "competitor_report":
            return await asyncio.to_thread(_report_section, str(args.get("section", "summary")))
        return {"ok": False, "error": f"未知工具：{name}"}
    except Exception as exc:
        return {"ok": False, "summary": f"工具执行失败：{name}", "error": f"{type(exc).__name__}: {exc}"[:200]}
