"""无大模型时的降级模式：按症状生成检索计划 → 抓取网页 → 抽取原文摘录。

输出是一份「资料摘要 + 来源 + 建议补充信息 + 危险信号」的 Markdown，
明确标注未经大模型综合，不构成诊断或治疗建议。
"""
from __future__ import annotations

import re
from datetime import datetime

import prompts
import triage as triage_mod
from web_search import authority_score, domain_of, search
from webpage import fetch_page

_FILLERS = [
    r"你好|您好|请问|麻烦|谢谢|医生|大夫|帮我(看看|分析|判断|一下)?|我想(问|知道)|想知道|"
    r"该怎么办|怎么办|怎么回事|是什么原因|什么原因|严不严重|严重吗|要紧吗|要不要紧|"
    r"该怎么治疗|怎么治疗|如何治疗|吃什么药|用什么药|能吃什么药|该用什么药|"
    r"需要注意什么|要注意什么|有什么办法|可以怎么办",
]

_CUES = (
    "治疗", "用药", "药物", "就医", "就诊", "检查", "建议", "注意", "禁忌", "慎用",
    "副作用", "不良反应", "可能", "原因", "导致", "需要", "休息", "补液", "鉴别",
)

_ADVERTISEMENT_PATTERNS = re.compile(
    r"广告|下载\s*APP|扫码|关注公众号|版权所有|免责声明|互联网医院|在线咨询|点击查看|点击咨询|挂号|"
    r"ICP备|公网安备|ICP证|备案号|互联网药品信息服务|增值电信业务|医疗器械网络信息服务"
)


def core_phrase(text: str, limit: int = 32) -> str:
    """去掉口语化填充词与标点，保留可用于检索的核心描述（保留小数，如 38.5）。"""
    t = str(text or "").strip()
    t = re.sub(r"我(今年|最近|这两天|这几天|昨天|今天|昨晚|平时)?", " ", t)
    for pat in _FILLERS:
        t = re.sub(pat, " ", t)
    t = re.sub(r"最近|这两天|这几天|近几天|今天|昨天|昨晚|突然|忽然|一直|总是|经常", " ", t)
    t = re.sub(r"(\d)\.(\d)", r"\1<dot>\2", t)  # 保护 38.5 这类小数
    t = re.sub(r"[，。！？、；：,.!?;:\n\r\t（）()【】\[\]\"'“”‘’~～]+", " ", t)
    t = t.replace("<dot>", ".")
    t = re.sub(r"\s+", " ", t).strip()
    return t[:limit].strip()


def plan_queries(text: str) -> list[str]:
    core = core_phrase(text)
    base = core or " ".join(str(text).split())[:32]
    short = base[:22].strip()
    return [
        f"{base} 可能原因 鉴别诊断",
        f"{base} 治疗 处理 建议",
        f"{base} 用药 注意事项 禁忌",
        f"site:msdmanuals.cn {short}",
        f"site:dxy.com {short}",
        f"site:yixue.com {short}",
    ]


def _keywords(text: str) -> set[str]:
    grams: set[str] = set()
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(run) == 1:
            continue
        if len(run) <= 4:
            grams.add(run)
            grams.update(run[i : i + 2] for i in range(len(run) - 1))
        else:
            grams.update(run[i : i + 2] for i in range(len(run) - 1))
    for word in re.findall(r"[A-Za-z]{3,}", text):
        grams.add(word.lower())
    return grams


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])|\n+", text)
    out = []
    for part in parts:
        sentence = re.sub(r"\s+", " ", part).strip()
        if 12 <= len(sentence) <= 180 and not _ADVERTISEMENT_PATTERNS.search(sentence):
            out.append(sentence)
    return out


def pick_excerpts(text: str, keywords: set[str], limit: int = 4) -> list[str]:
    """按关键词与服务性线索筛选原文句子，保持原文顺序。"""
    sentences = _split_sentences(text)
    scored = []
    for idx, sentence in enumerate(sentences):
        low = sentence.lower()
        hits = sum(low.count(k) for k in keywords)
        cue = sum(0.6 for c in _CUES if c in sentence)
        score = hits + min(cue, 2.0) + (0.3 if 25 <= len(sentence) <= 120 else 0)
        if score > 0.5:
            scored.append((score, idx))
    if not scored:
        return sentences[:limit]

    top = sorted(scored, key=lambda x: (-x[0], x[1]))[:limit]
    ordered = sorted(i for _, i in top)
    return [sentences[i][:160] for i in ordered]


def offline_report(
    question: str,
    *,
    searcher=search,
    fetcher=fetch_page,
    max_fetch: int = 5,
    max_sources: int = 12,
) -> dict:
    """无大模型模式：返回 {markdown, triage, sources, queries, fetched}。"""
    triage = triage_mod.triage_symptoms(question)
    queries = plan_queries(question)
    core = core_phrase(question) or question
    keywords = _keywords(core)

    sources: list[dict] = []
    seen: set[str] = set()
    query_hits: list[tuple[str, int]] = []
    errors: list[str] = []

    for query in queries:
        result = searcher(query, max_results=5)
        if not result.get("ok"):
            errors.append(f"{query} → {result.get('error', '无结果')}")
            query_hits.append((query, 0))
            continue
        items = result.get("results", [])
        query_hits.append((query, len(items)))
        for item in items:
            url = item.get("url", "")
            if not url or url in seen or len(sources) >= max_sources:
                continue
            seen.add(url)
            sources.append(
                {
                    "title": item.get("title") or domain_of(url),
                    "url": url,
                    "domain": item.get("domain") or domain_of(url),
                    "snippet": item.get("snippet", ""),
                }
            )

    # 抓取原文：权威站点优先，其余按出现顺序；软 404 页面剔除；最多 max_fetch 篇
    candidates = sorted(
        enumerate(sources), key=lambda pair: (-authority_score(pair[1].get("domain", "")), pair[0])
    )
    dead: set[str] = set()
    fetched: list[dict] = []
    for _, src in candidates:
        if len(fetched) >= max_fetch:
            break
        page = fetcher(src["url"], focus=core[:16], max_chars=4500)
        if not page.get("ok"):
            if "页面不存在" in str(page.get("error", "")) or "HTTP 404" in str(page.get("error", "")):
                dead.add(src["url"])
            continue
        excerpts = pick_excerpts(page.get("text", ""), keywords, limit=4)
        if not excerpts:
            continue
        fetched.append(
            {
                "url": src["url"],
                "title": page.get("title") or src["title"],
                "excerpts": excerpts,
            }
        )

    sources = [s for s in sources if s["url"] not in dead]
    ref_no = {s["url"]: i for i, s in enumerate(sources, 1)}

    lines: list[str] = []
    lines.append(triage_mod.banner_markdown(triage))
    lines.append("")
    lines.append(prompts.OFFLINE_NOTE)
    lines.append("")
    lines.append(f"**你的描述**：{question.strip()}")
    lines.append("")
    lines.append(
        "**本次检索关键词**："
        + "；".join(f"`{q}`（{n} 条）" for q, n in query_hits)
    )
    lines.append("")

    lines.append("## 一、相关资料摘录（原文摘录，按来源组织）")
    lines.append("")
    if fetched:
        for entry in fetched:
            lines.append(f"### [来源 {ref_no.get(entry['url'], '?')}] {entry['title']}")
            lines.append(f"<{entry['url']}>")
            lines.append("")
            for excerpt in entry["excerpts"]:
                lines.append(f"- {excerpt}")
            lines.append("")
    else:
        lines.append("未能抓取到可读的网页正文（可能受站点反爬或网络限制）。以下是搜索摘要，请点开原链接查看：")
        lines.append("")
        for src in sources[:8]:
            lines.append(f"- **{src['title']}**（{src['domain']}）：{src['snippet'] or '（无摘要）'} - {src['url']}")
        lines.append("")

    lines.append("## 二、结合多方面因素，建议补充了解的信息")
    lines.append("")
    lines.append("- **年龄与身份**：婴幼儿、儿童、成人、老年人，不同年龄段的常见病因与就医门槛不同；是否处于妊娠期或哺乳期也会直接影响检查与用药选择。")
    lines.append("- **症状细节**：出现多久了、体温最高多少、症状是在加重还是缓解、有没有规律（如夜间加重、活动后加重）。")
    lines.append("- **伴随症状**：发热、寒战、乏力、消瘦、皮疹、呼吸困难、呕吐腹泻、尿频尿痛等，有助于缩小可能范围。")
    lines.append("- **既往病史**：糖尿病、高血压、心肺疾病、肝肾疾病、免疫抑制状态或肿瘤治疗史等。")
    lines.append("- **正在使用的药物与过敏史**：包括中药、保健品，避免重复用药或相互作用。")
    lines.append("- **近期诱因**：受凉、接触病人、饮食不洁、旅行、蚊虫叮咬等。")
    lines.append("")
    lines.append("> 就诊时把以上信息整理好告诉医生，可显著提高沟通效率。")
    lines.append("")

    lines.append("## 三、危险信号：出现以下情况立即就医")
    lines.append("")
    for item in triage_mod.red_flag_lines(limit=10):
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## 四、参考来源")
    lines.append("")
    for i, src in enumerate(sources, 1):
        lines.append(f"[{i}] {src['title']} - {src['url']}")
    lines.append("")

    if errors:
        lines.append("> 部分检索未成功：" + "；".join(errors[:4]))
        lines.append("")

    lines.append(prompts.DISCLAIMER_MD)
    lines.append("")

    markdown = "\n".join(lines).strip() + "\n"
    return {
        "markdown": markdown,
        "triage": triage,
        "sources": sources,
        "queries": [q for q, _ in query_hits],
        "fetched": len(fetched),
        "question": question,
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
