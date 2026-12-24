"""技能触发词评测：规则匹配（SkillRegistry.match）在正/负例上的准确率。

口径：一条查询只要命中 daily_news 的任一触发词即视为「触发」。
数据：人工构造 12 条应触发 + 12 条不应触发（不是公开基准，只用于回归检查词表有没有明显漏/误）。
写法：
    python -X utf8 scripts/eval_triggers.py
输出：outputs/logs/skill-trigger-eval.md / .json
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402
from harness.skills import SkillRegistry  # noqa: E402


POSITIVE = [
    "今天有什么新闻？",
    "来一份今天的每日新闻简报",
    "今天 AI 与科技领域有什么大事？",
    "今天财经领域有什么值得关注的？",
    "用 daily_news 技能生成今天的新闻简报",
    "昨天有什么新闻？",
    "来份早报",
    "帮我汇总一下今天的科技新闻",
    "最近新闻速览",
    "今日要闻有哪些",
    "今天发生了什么",
    "给我看下今天的 AI 新闻",
]

NEGATIVE = [
    "今天天气怎么样？",
    "帮我写一段快速排序的 Python 代码",
    "解释一下 Transformer 的注意力机制",
    "把这段会议纪要总结成三条待办",
    "怎么给微信公众号文章起标题？",
    "推荐几本机器学习入门书",
    "帮我写一封请假邮件",
    "这道数学题怎么解？",
    "明天适合去爬山吗？",
    "翻译这句话成英文：今天天气很好",
    "今天股市怎么样？",
    "帮我优化这段 SQL",
]


def main() -> None:
    registry = SkillRegistry(config.SKILLS_DIR)
    rows: list[dict] = []
    tp = fn = fp = tn = 0
    for q in POSITIVE:
        hits = registry.match(q)
        names = [h["name"] for h in hits]
        triggered = "daily_news" in names
        matched = next((h["matched"] for h in hits if h["name"] == "daily_news"), [])
        if triggered:
            tp += 1
        else:
            fn += 1
        rows.append({"query": q, "expected": "触发", "triggered": triggered, "matched": matched, "ok": triggered})
    for q in NEGATIVE:
        hits = registry.match(q)
        names = [h["name"] for h in hits]
        triggered = "daily_news" in names
        matched = next((h["matched"] for h in hits if h["name"] == "daily_news"), [])
        if triggered:
            fp += 1
        else:
            tn += 1
        rows.append({"query": q, "expected": "不触发", "triggered": triggered, "matched": matched, "ok": not triggered})

    total = tp + fn + fp + tn
    correct = tp + tn
    accuracy = correct / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    report = {
        "metric": "daily_news 触发词规则匹配",
        "dataset": {"positive": len(POSITIVE), "negative": len(NEGATIVE), "total": total, "note": "人工构造回归集，非公开基准；规则确定性，单次运行"},
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "accuracy": accuracy, "precision": precision, "recall": recall,
        "rows": rows,
    }
    out_dir = config.LOGS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "skill-trigger-eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 技能触发词评测",
        "",
        "- 指标：`SkillRegistry.match` 是否把查询路由到 `daily_news`（命中任一触发词即触发）。",
        f"- 数据：人工构造回归集，正例 {len(POSITIVE)} 条 + 负例 {len(NEGATIVE)} 条，共 {total} 条；规则确定性，单次运行，非公开基准。",
        "- 复现：`python -X utf8 scripts/eval_triggers.py`",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| Accuracy | {accuracy:.1%}（{correct}/{total}） |",
        f"| Precision | {precision:.1%}（{tp}/{tp + fp}） |",
        f"| Recall | {recall:.1%}（{tp}/{tp + fn}） |",
        "",
        "| 查询 | 期望 | 实际 | 命中触发词 | 判定 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        actual = "触发" if row["triggered"] else "不触发"
        matched = "、".join(row["matched"]) if row["matched"] else "—"
        lines.append(f"| {row['query']} | {row['expected']} | {actual} | {matched} | {'✅' if row['ok'] else '❌'} |")
    missed = [r["query"] for r in rows if not r["ok"]]
    lines += ["", f"- 失败例：{'；'.join(missed) if missed else '无'}"]
    (out_dir / "skill-trigger-eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[trigger-eval] accuracy={accuracy:.1%} ({correct}/{total}), precision={precision:.1%}, recall={recall:.1%}")
    for r in rows:
        if not r["ok"]:
            print("  FAIL:", r)


if __name__ == "__main__":
    main()
