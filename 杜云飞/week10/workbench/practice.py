"""Local prediction exercise using the real incident reducer and intent router."""
from datetime import datetime
from pathlib import Path

from .diagnosis import interpret
from .incident import advance


def practice():
    print("离线练习 · 预测每轮用于诊断的型号。无诊断时输入 -，直接回车退出。")
    print("本次预测和复盘只写入 .runtime/practice.md，使用虚构案例。")
    record = Path(__file__).resolve().parents[1] / ".runtime" / "practice.md"
    record.parent.mkdir(exist_ok=True)
    current = None
    correct = 0
    prompts = ["SV660N过流，之前有超调", "X轴减速时报", "E201.4", "昨天改了增益",
               "MD500 欠压报警", "看看SV660N铭牌"]
    notes = [f"\n## {datetime.now().isoformat(timespec='seconds')}\n"]
    for text in prompts:
        prediction = input(f"\n用户说「{text}」\n你的预测 > ").strip().upper()
        if not prediction:
            return
        baseline = interpret(text, [])
        current, query, reset = advance(text, [], current)
        intent = interpret(query, [])
        result = "、".join(intent["models"]) if intent else "-"
        if prediction == result:
            correct += 1
        print("只看本句的意图", baseline and baseline["name"])
        print("合并后的查询", query)
        print("沿用上轮", not reset, "本轮诊断型号", result)
        print("本轮快照", current)
        notes.append(f"- {text} · 我的预测 {prediction} · 程序输出 {result}")
    print(f"\n预测与程序一致 {correct}/{len(prompts)}。这项分数只反映对当前代码的理解。")
    print("打开 workbench/incident.py 的 advance 和 workbench/diagnosis.py 的 interpret 核对。")
    for question in ["为什么第二轮只查本句会漏掉故障？", "换设备时沿用旧报警会有什么后果？",
                     "写一个可能让当前规则误判的新说法，以及你期望的结果。"]:
        notes.append(f"\n{question}\n\n{input(question + ' > ').strip() or '待复盘'}")
    with record.open("a", encoding="utf-8") as file:
        file.write("\n".join(notes) + "\n")
    print("复盘已保存", record)


if __name__ == "__main__":
    practice()
