---
name: summarize-course-pptx
description: 读取课程目录下的 .pptx 与其 code/ 参考实现，交叉核对后产出带「实际页码」的要点总结与术语表，并可按需导出为 PDF。当用户要求总结/提炼某份课件 PPTX、梳理课程要点与术语（要带页码）、或为后续周次的「ppt+代码」课程做同类解读与沉淀时使用。
when_to_use: 用户提到某份课程 pptx 的总结、要点、术语、页码、或要求把总结存成 pdf/docx 时触发。
---

# 课程 PPTX 要点与术语总结

## 何时用

- 「总结一下 weekN_xxx.pptx」「要点有哪些」「涉及哪些术语，带上页码」
- 「把总结保存为 pdf」
- 典型工作区：`weekN-*/` 下同时存在 `weekN_主题.pptx` 和 `code/`（含 `ARCHITECTURE.md`、`NOTES_*.md`、`common/*.py`）

## 工作流

1. 清点工作区 → 2. 完整抽取文本 → 3. 交叉核对 code/ → 4. 组织内容（页码/口径/冲突清单）→ 5. 输出（聊天或 PDF）

### 1. 清点

先 `ls` 工作区，记下 pptx 文件名、页数，以及是否有 `code/`、配图、设计稿。页数以实际抽取结果为准，不要凭文件名猜。

### 2. 完整抽取文本（不要只靠 read_context）

运行随附脚本，把整份 deck 导成一个 UTF-8 文本文件再 `Read`：

```
python "<skill-dir>/scripts/extract_pptx_text.py" "<deck.pptx>" --out "<scratch>/deck.txt"
```

- 脚本按 `presentation.xml` 的 `sldIdLst` 定页序，输出 `===== PAGE n =====` 分页，表格以 `TABLE:` 行块给出。
- 临时文件放系统临时目录，**不要留在用户工作区**，用完 `rm`。

为什么不用 MCP `read_context` 单独读：
- 输出 80KB+，大量几何/样式噪声；**单个页面的长文本会被截断**，列表后半段和表格尾行直接丢失（实测 P6、P24、P29、P36、P38 都被截断过）。
- 需要看某页的版式、元素、备注或 audit 时，再用 `read_slide`（对单页不截断，且带 notes/comments/charts）。

环境坑（都踩过）：
- Windows 的 git bash 里 `node` 不在 PATH，`python` 可用。
- 控制台/管道默认 GBK：脚本内部已 `reconfigure(encoding="utf-8")`；自己写 python 片段时，要么 `PYTHONIOENCODING=utf-8`，要么写文件再 `Read`。
- 幻灯片形状文本在 `p:txBody`（presentationml 命名空间），表格单元格在 `a:txBody`（drawingml 命名空间）。**按 localname 匹配**；只匹配 `a:txBody` 会让所有普通页返回空。
- 不要假设 `slideN.xml` 的顺序等于显示顺序。

校对：抽 1 页含表格、1 页长列表，与 `read_slide` 比对，确认页序/页号一致后才继续。

### 3. 交叉核对 code/

- 先读作者自己的口径文件：`ARCHITECTURE.md`、`NOTES_*.md`、`USAGE_GUIDE.md`。
- 用 Grep 搜课件里的专有名词：标签前缀（`TRG:`/`ARG:`）、指标名（`argument F1`）、函数名（`extract_event`）、超参（`lr`、`alpha`、`r=`）。命中后 Read 上下文 20–60 行。
- 分工：**code 是「系统实际怎么做」的地面真值，课件是「作者怎么讲」**。两者冲突时不要悄悄二选一，写进报告并给 `file:line`。
- 常见收益：确认缩写展开；发现课件笔误；挖出课件没写的踩坑故事（如 `NOTES_discriminative.md` 里「论元标签被刷成 TRG → F1 全 0」）。

### 4. 组织内容

**页码规则**
- 一律用实际页序（`第 N 页`，1-based）。课件内文里的 `见 P29 / P32 / P44 / P50` 是裁剪前旧版页码，常对不上，**不要照抄**；发现对不上就在文档开头说明一句。
- 每条要点、每个术语都带页码。

**内容规则**
- 按课件原有章节组织，保留章节编号与标题关键词。
- 数字必须带口径：评测集（dev 930 / n=200 / n=60）、是否压缩配置、是否已跑。
- 只用课件和代码里出现过的数字，不臆造、不外推。
- 区分「作者结论」与「实测数据」（如「性价比最高的一招」是作者评价）。
- 推断要标明依据，不能伪装成原文。
- 摘要开头先放 2–3 条最反直觉、最值钱的结论。

**必做的冲突清单**（每次专门扫一遍，写进报告末节「需要留意的口径问题」）：
1. 同一指标在不同页的数值是否一致（如 0.657 vs 0.6418）
2. 公式与给出的范围是否自洽（`O + 2×(1+角色数)` 对不上「10–19」）
3. 内文交叉引用页码是否有效
4. 临时配置 / 压缩配置 / 子集抽样是否有标注
5. 缩写首次出现是否有展开

**术语表**
- 按主题分组（任务与数据 / 序列标注与解码 / 模型路线 / 生成式 / 微调 / 系统与评测）。
- 三列：`术语 | 页码 | 一句话简述`；缩写（TRG/ARG/BIO/CRF/LoRA/SFT/PEFT…）必收。
- 中文译名与原词并列（如「论元 argument」）。
- 拿不准的译名不要编造，标注为「课件口径」。

### 5. 输出

**聊天回复**：先结论后分章要点，不要把全文贴回聊天；给出文件绝对路径链接。

**PDF**（用 `office-pdf` 的 draft 流程，不要用外部 Chrome/WeasyPrint/ReportLab）：
- `start_pdf_draft`：`authoring={format:"html"}`，`pagePolicy={margins:"normal", footer:"pageOfTotal"}`。
- 未指定主题时**不写 custom css**，用内置中性类：`grid-2/3/4`、`card`、`kpi-label`、`kpi-value`、`callout`、`muted`。
- `apply_draft_blocks` 分批：封面+概要+定位 → 分章要点 → 对比表 → 术语表 → 专题+注意事项。每批带上次回执的 `epoch` / `expectedContentRev`，换新 `operationId`。
- 大表或新章用 `breakBefore` 分页，不要用 `exactPages`。
- 末批 `complete:true`，随后 `export_pdf_draft`（`expectedContentRev` 取最新，`targetPath` 为工作区绝对路径）。
- 导出后 `read_pages` 回读 1–2 页，核对中文、表格与页脚；交付语里说明「只验证了文本层，未做人眼视觉审阅」。

HTML draft 限制（踩过的）：允许元素没有 `code`/`pre`，代码或标签示例用 `table`/`span` 呈现；CSS 只接受字面值。

## 常见坑速查

| 症状 | 原因 | 处理 |
| --- | --- | --- |
| 某些页抽取为空 | 只匹配了 `a:txBody` | 按 localname 匹配 `txBody`，或用随附脚本 |
| 打印中文乱码/`UnicodeEncodeError` | Windows 控制台 GBK | 脚本已强制 UTF-8；自写片段设 `PYTHONIOENCODING=utf-8` |
| `node: command not found` | git bash PATH 无 node | 用 `python`/`python3` |
| 要点清单缺后半段 | 依赖了被截断的 `read_context` | 用脚本抽全文；单页细节用 `read_slide` |
| 页码引用错乱 | 照抄了课件内文的旧 P 号 | 一律用实际页序并加说明 |
| PDF 里代码块样式丢失 | HTML draft 不支持 `code/pre` | 改用表格或普通段落 |

## 资源

- `scripts/extract_pptx_text.py`：按页序导出 pptx 全部文本（含表格）为 UTF-8。用法：`python extract_pptx_text.py <deck.pptx> [--pages 1,3,5-7] [--out FILE] [--no-tables]`。
