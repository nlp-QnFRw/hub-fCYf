# ev4a-study-notes

把“八斗学院 / 八斗精品班”下的 `.ev4a` 课程录制整理成**学生视角学习笔记**，并把最终 PDF 放回对应课程文件夹。

## 它做什么

- 扫描 `.ev4a`，把同父目录、同日期、同主题的上午/下午录制合并为一组；
- 从同目录/子目录找 PPTX、PDF、DOCX、Markdown、逐字稿、代码文档；
- 生成 `source_pack.md`，再按“学生复盘”的方式写完整笔记；
- 笔记包含：核心框架、全部知识点解释、对比表、代码/项目地图、真实坏例、30–45 道面试题、3 分钟讲法、一页速记；
- 最终 PDF 写回 `.ev4a` 所在文件夹，默认命名 `<课程文件夹>_学生视角学习笔记.pdf`。

## 不做什么

- 不破解、不伪造 `.ev4a` 逐字稿。`.ev4a` 只作为课程场次标记；没有逐字稿就用课程投影/文档/代码，并在报告里说明。
- 不按 PPT 页序写讲义，不把幻灯片要点直接抄成正文。
- 不在没有材料时编知识点或项目数字。

## 安装

把整个 `ev4a-study-notes/` 放到：

```text
~/Library/Application Support/dsh-desktop/harness/skills/ev4a-study-notes/
```

或放到项目的 `.dsh/skills/` / `.agents/skills/`，DSH 会自动发现。也可以复制到任意自定义 skill 目录。

## 快速开始

```bash
# 1. 看有哪些课程组、配套资料、目标输出
python3 scripts/discover_courses.py --json

# 2. 只处理某一周
python3 scripts/discover_courses.py --json --only "第十一周"
```

用 DSH 的 Office 运行时 Python 抽取资料：

```bash
"<office-python>" scripts/extract_materials.py \
  --root "$HOME/Desktop/八斗学院/八斗精品班" \
  --only "第十一周" --index 0 \
  --out ".dsh-work/ev4a-notes/week11/source_pack.md"
```

生成 DOCX/PDF 后校验：

```bash
python3 scripts/verify_output.py \
  --root "$HOME/Desktop/八斗学院/八斗精品班" --only "第十一周"
```

真正的写作与排版规则在 `SKILL.md`，详细骨架在 `references/`。

## 目录

```text
ev4a-study-notes/
├── SKILL.md
├── README.md
├── references/
│   ├── note-blueprint.md
│   ├── evidence-rules.md
│   └── qa-patterns.md
└── scripts/
    ├── discover_courses.py
    ├── extract_materials.py
    ├── extract_pdf.swift
    └── verify_output.py
```

## 依赖

- `python3`（只用标准库的 `discover` / `verify`）
- `python-pptx`、`python-docx`（用 DSH Office 运行时）
- macOS `swift` + PDFKit（抽 PDF 文本；首次编译会慢一些）
- DSH 的 `office-docx` skill 与随包 LibreOffice Kit（生成/校验 DOCX/PDF）
