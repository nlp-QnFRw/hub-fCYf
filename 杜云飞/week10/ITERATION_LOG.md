# 迭代记录与面试复盘

每次迭代记录用户看到了什么、问题出在哪、改动和复现命令。代码摘录对应当前实现，历史决策和限制注明所属版本。

## 01 · 三端 MVP、文本 RAG 和来源显示

- **问题**：客户、应用和售前三条流程需要共用模型能力。单次语义搜索难以同时处理口语问题、故障码和型号，经验文档也需要保留来源边界。
- **解决**：FastAPI 提供流式接口，Web、Windows WebView2 和 Android WebView 共用界面。先筛角色和设备，再按关键词与本地 BGE 分别召回，用 RRF 融合。引用保留 PDF 页码，本地经验只供工程师面板查看。
- **如何复现**：在 `/lab` 问木工封边机方案，展开关键词、向量、融合和模型证据。核对问答在 Chrome、Windows 窗口和 Android 调试链路上的表现。

`workbench/index.py`

```python
for ranked, weight in [(keyword, 1.1), (semantic, 1.0)]:
    for rank, row in enumerate(ranked, 1):
        merged[row] += weight / (30 + rank)
```

面试可解释 BM25 为什么适合故障码，以及融合以后为什么还要做每份文件的命中配额。

## 02 · 产品卡片、多型号和设备组合

- **问题**：类别粒度过粗。客户常有 PLC、变频器和伺服组成的一台机器，逐次选择类别不能复用。
- **解决**：官网目录快照提供行业与产品系列。选完系列再选具体型号，支持在系列下补录铭牌。设备组合记录可重复部件，支持桌面和触屏拖拽。提交问题时用去重后的型号扩展检索。
- **如何复现**：在产品目录选 SV660N 和 AM600-CPU1608TP，拖入画布，保存组合后在会话应用，展开「识别问题与设备范围」。录音时观察音量条是否随声音变化。

`web/equipment.js`

```javascript
const parts = new Map([...this.selected, ...item.parts].map(part => [partKey(part), part]));
this.selected = [...parts.values()].slice(0, 24);
```

面试可讲产品目录未公开完整 SKU 时为什么让用户补录铭牌，以及组合对象与请求检索范围的关系。

## 03 · 型号诊断、工具循环和评测后台

- **问题**：原问题提了 SV660N 和超调，系统一轮就停，把 SV660P/C-PS 送给模型，再要求客户找手册。
- **解决**：下载官网 SV660N 中文手册。原话中明确的型号覆盖预选项。查报码与查超调分轮进行，工具结果回填规划模型。首轮异常时保留型号并改写搜索。评测用标注页的 Hit@5、MRR 和 L1–L4 逐题轨迹定位失效环节。
- **实验**：此前的 8 条固定用例覆盖 SV660N 报码、多轮超调诊断、注入故障和安全边界。最后一次端到端基线通过 8/8，事实有据率约 91.8%。模型裁判和小题集用于迭代验证，跨型号及真实业务样本仍待加入。

`workbench/diagnosis.py`

```python
messages.extend([{
    "role": "assistant", "tool_calls": [call], "content": None
}, {
    "role": "tool", "tool_call_id": call["id"],
    "content": json.dumps(observation, ensure_ascii=False)
}])
```

面试可打开 `/dev/eval` 的同一问题，对照工具输入、工具观察、实际引用页以及模型裁判的意见。

## 04 · 原手册配图、公式、语料管理

- **问题**：只提取 PDF 文本时会丢掉产品线稿、指示线和铭牌。整页截图在三栏手册上会混进其他章节。直接提取嵌入图片又会漏掉 PDF 矢量线和叠加文字。
- **解决**：用图注及标题确定列与纵向区域。用原 PDF 的矢量路径和图片坐标求裁剪框。最终由 PyMuPDF 渲染该区域并去外围白边。图注/标题进入独立的配图索引，按型号、主题、召回页路由。模型收到图注及裁剪框内可读取的文字。前端展示图片、引用编号和原手册链接。
- **公式**：Markdown 进入行解析前识别四种 LaTeX 分隔符，保护代码块，用本地 KaTeX 渲染。源字符串仍用于导出。
- **文件名与语料**：官网下载 PDF 使用英文描述文件名并保留中文标题及来源映射。迁移同时更新文本索引和评测文件引用。教材、项目笔记、官网手册分开召回。教材目录尚未导入正式教材。
- **如何复现**：运行统一入库命令 `uv run python -m workbench.index`，检查输出的文本切片数和配图数。在 `/lab` 中问「AM600-PS2 型号与铭牌怎么看？」，核对图 1 的设备轮廓、引线与铭牌，以及图 1 下的独立规格表是否被排除。再问 PID 的比例、积分、微分公式，检查渲染与导出的 LaTeX。已扫描且未修改的 PDF 图记录按指纹复用。

`workbench/figures.py`

```python
band = pymupdf.Rect(left + 4, upper - 2, right - 4, lower + 1)
clip = pymupdf.Rect(enclosing.x0-6, enclosing.y0-3, enclosing.x1+6, enclosing.y1+2) & band
pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=clip, alpha=False)
```

`workbench/app.py`

```python
illustrations = [{**item, "ref": f"F{rank}"} for rank, item in enumerate(illustrations, 1)]
yield step("figures", "召回手册配图", figures=illustrations)
```

面试可讲为什么把图注和裁剪框纳入索引，以及为什么三栏产品说明、连续编号图、无图注扫描页不能共用完全相同的裁剪策略。

## 05 · 官网下载补齐、检索对照和问答库

- **问题**：官网目录旧链接在部分文档返回 404，采集和索引缺乏可见进度。真实问答固定使用单一 Embedding 和混合策略，无法量化向量与精排收益。
- **解决**：从采集清单续跑并保留官网实际下载链接。后台按手册展示原件、解析文本和配图。检索可选 BM25、Bi-Encoder、RRF 和可选 Cross-Encoder，用同一组标注页做对照。工程师问答以 SQLite 存储，保存后立即生效。
- **验证**：在 `/dev` 选 AM600-PS2，对照原件与第 1 页解析。运行检索实测核对 Hit@5、MRR@5 和端到端检索耗时。切换应用工程师后新增测试问答，在聊天里检查「直接使用已录入的问答」事件。
- **本轮实测**：118 份官网 PDF 中有 104 份产出可检索文本，整体快照 19,757 个切片。9 条标注题中，BM25 与两种混合检索均命中 6 条，BGE 纯向量命中 3 条，MiniLM 纯向量命中 2 条。BGE 混合加 Cross-Encoder 命中 7 条，P50 由 22.1 ms 增至约 6.56 秒。当前默认保留 BGE 混合、关闭精排，后台可以切换。Qwen3 0.6B INT8 已在本机验证单次编码，全库构建尚未运行。

`workbench/index.py`

```python
vectors = self.matrix(config.embedding) if config.strategy != "bm25" else None
initial = ranking[:16]
if config.rerank and initial:
    # query 与文档同进 Cross-Encoder，以相关性输出替换前 16 位排序
    logits = dict(zip(initial, retrieval.cross_encoder().rerank(query, texts, batch_size=8)))
```

面试可对照一条高精确型号题和一条口语故障题，说明各检索策略的适用性。要区分语料覆盖、排序指标和生成质量。

## 06 · 2026-12-15 · 追问丢失故障与设备

复现时先问“SV660N 过流，之前有超调”，再说“X轴减速时报”。单独调用 interpret 识别第二句返回 None。原有短句拼接只匹配少数代词，直接扩大历史窗口又会混入旧设备。

在 workbench/app.py 中先合并本机回传的快照，再交给原有意图识别。web/app.js 用同一个 reset 字段划分交接单范围。每轮的 incident 事件可在实验台展开。当前会话的结构化信息也会随问题送在线模型，交接单汇总用户报告与最后一轮回答及引用。

~~~python
case, query, reset = advance(query, models, ask.incident)
intent = diagnosis.interpret(query, models) if ask.mode == "chat" else None
~~~

运行 .venv\Scripts\python.exe -m unittest discover -s tests -v，5 项现场记录测试和 2 项已有配图测试通过。关闭在线模型后，在 Chrome 实测四轮短追问、导出字段、390 像素宽刷新后从侧栏恢复及结束跟踪。首次脚本未打开手机侧栏，改按实际路径后通过。尚未验证在线答案质量或在原生容器中复测。

当前跟踪一个型号和轴。规则不理解任意自然语言，“负载一重就出现”可能退出跟踪。后续可将未识别的续问交给用户选择是否关联，增加负载字段。一次只留最新变更摘要，交接单保留本次历轮原话。现场线索不能当作已验证根因。

## 07 · 2026-12-16 · 角色工作台与手册阅读器

原有三个角色进入同一空对话页，手册浏览集中在开发后台。现在 web/app.js 的 dashboard 按岗位组织任务卡，首页按当前角色展示未结束的现场记录。web/manuals.js 在入口、工作台、引用三处复用。Ctrl+K 搜索会话标题、官方 PDF 标题和正文。仅查本地，按词同时出现过滤，每份最多预览十个匹配页。全文逐段扫描适用于当前演示规模。索引无文本的 PDF 可从标题进入。

~~~python
if all(word in title or word in content for word in terms):
    pages = hits.setdefault(chunk.filename, {})
~~~

阅读用 workbench/app.py 的 manual_image 复用官方文件清单校验，再按页栅格化。浏览器通过 X-Pages 控制翻页，收藏只存文件名、标题和页码。停止接收调用 AbortController，不能保证上游推理已停止计费。

桌面 Chrome 测试通过后，旧版 Android 模拟器在“正在载入工作台”停住。日志提示 app.js 第 190 行 Unexpected token .，发现可选链语法不兼容，改用显式空值检查。移动搜索自动唤起键盘导致弹窗下移，改为移动端点按输入、固定弹窗位置并补充旧版 CSS 回退。

验证覆盖 Windows WebView2 启动、Android 模拟器客户首页和 AM600 原页、Chrome 三角色入口及翻页收藏。引用跳转和停止接收用模拟响应检查，手册接口读取真实本地 PDF。第一次测试误把两位数页码用于短证书，接口返回 404，改用含“过流”的 SV660N 手册后验证成功。

## 08 · 从调试报告建立设备拓扑

入口为 /topology。应用工程师导入报告，核对主机厂、设备名称和轴。点节点对照候选来源，拖动加号连到目标节点，点线选择网络及两端端口。保存后可按主机厂或设备名检索。拓扑按角色保存在当前客户端 localStorage。角色开关用于演示，不提供组织身份认证。

PPTX 的型号文字和电机图组是独立对象，连接线未提供端点绑定。程序按轴表头读取参数，按横向顺序匹配图组与独立型号标签，只在数量一致时启用。伊瓦特第 12 页与第 13、14 页的 X1、X2 存在冲突。优先显示多来源一致的型号，并保留候选。

~~~python
counts = Counter(item[0] for item in options)
best = max(reversed(options), key=lambda item: counts[item[0]])
~~~

PDF 读取配置清单和功率表，定位含拓扑标题的页面，提取大图。该例按 MS1H4 功率段与驱动器数量推配。DOCX 拼接段落中的碎片，再解析轴、驱动器和电机。“其他轴”保留数量未知提示。逻辑连线默认待确认，图片不能确定实际端口和总线顺序。

现场上传调用 POST /api/topology/reports，在本机解析，保存时保留拓扑和提取证据。共享样例用以下命令生成，按文件指纹去重更新。

~~~powershell
.\.venv\Scripts\python.exe -m workbench.report_import "报告.pptx" "调试报告.pdf" "项目记录.docx"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

Chrome 验证两份报告同厂比对并补齐 5 个空缺电机型号、工程师多标签、角色切换、按 0.4 kW 搜索、拖拽连线、端口越界、刷新恢复和 Word 上传。Android 文件选择器原先限音频，已更新 APK。模拟器发现旧 WebView 不支持 flatMap，改为循环后确认属性面板可用。

## 后续记录格式

- 复现问题与输入
- 根因和可观测证据
- 改动、文件和关键代码
- 复现命令、验证结果与已知边界
