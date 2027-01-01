# 汇川应用助手

通用自动化本地求职演示，包含客户问答、应用工程师成长体系和售前选型及会议总结。

## 第十二周作业 · 子代理派发

验收时启动工作台，选择「应用工程师」→「技能与竞品」→「让子代理核验 V90」。也可以在 AI 对话中直接输入「请派一个子代理，用竞品库核验西门子 SINAMICS V90 的供电电压，给我来源链接。」保留技能及正文加载开关。回答后点「查看证据」，展开「派发子代理」和「子代理返回」，查看子任务、决策轮数、子代理各次工具调用及结果摘要。

### 主代理上下文 A/B 实测

用 DeepSeek Flash 分别直接执行和委派同一 V90 核验任务。两条路径依次用到竞品状态、规格查询、对标数据和对比报告，最终答案中的电压分档、对应功率段和官网来源一致。委派时这四份返回在子代理内部处理，主代理收到一次结构化结果。

| 最终作答前的主代理单次输入 | 直接调用 | 派发子代理 | 降幅 |
| --- | ---: | ---: | ---: |
| 主代理输入上下文 | 8,199 | 3,087 | 62.3% |
| 工具返回与 Agent 中间消息 | 6,273 | 1,155 | 81.6% |

数据来自两次在工作台浏览器界面直接发起的模型请求。数值按账本口径估算，取各路径最终作答前的最后一条主代理账本，子代理自身的 token 消耗另计。两张图直接截取各自的对话页，并在原图上框出证据栏里的关键数据。

![主代理直接执行的真实对话截图](docs/direct-workbench.png)

![主代理派发子代理的真实对话截图](docs/delegated-workbench.png)

- [工具注册与返回格式](workbench/agent.py)。父代理命中既有竞品技能后获得单个派发工具 delegate_to_subagent，参数是自包含的 task。
- [子代理执行](workbench/subagent.py)。异步调用等待结果，同进程使用既有 DeepSeek 客户端。子代理单独建立消息列表，只带委派任务、当前用户请求和命中的技能指令。它复用父代理当轮获准的全部六个业务工具及同一个 dispatch。
- [对话回填与轨迹](workbench/app.py)。子代理返回 JSON，包含 ok、content、error、rounds 和 tool_calls。父代理把 JSON 放到原始派发 ID 对应的 role=tool 消息，再生成最终答复。浏览器沿用现有 NDJSON 轨迹，展示子代理内部工具调用。大结果的模型回填会保留结论和调用状态并标明截断。
- 每轮用户请求最多实际派发一个子代理。子代理的业务工具表排除派发函数，最多 4 轮工具决策、6 次工具调用和 75 秒等待，预算用完后可用一次不带工具的模型请求汇总已有证据。

复现回归验证使用以下命令。自动化测试替换模型响应，实际执行竞品查询，并检查错误参数、嵌套派发拦截、调用预算和消息 ID 回填。

    uv run --locked python -m unittest discover -s tests -v

真实模型验收使用现有 DEEPSEEK_API_KEY。若第十一周实例已占用 8765，使用独立端口启动此次作业。

    pwsh -NoProfile -ExecutionPolicy Bypass -File ./Start-Workbench.ps1 -Port 8766

[打开第十二周工作台](http://127.0.0.1:8766/)

## 第十一周作业 · 记忆与技能

自制技能 `competitor_product_watch` 用于查询、比对和更新西门子竞品库。工作台常驻技能索引，命中后加载 `SKILL.md`、向模型授予 6 个工具，并按需读取 `references/`。对话服务把工具结果回填给模型，前端在轨迹和上下文账本中展示调用过程。

- [技能定义与操作步骤](skills/competitor_product_watch/SKILL.md)
- [技能索引与加载](workbench/skills.py) · [工具注册与执行](workbench/agent.py) · [对话服务与 SSE](workbench/app.py)
- [A/B 验收与更新记录](data/competitors/reports/ab-test-2026-12-24.md)
- [本次浏览器截图](data/competitors/reports/screenshots/current-workbench.png) · [技能页](data/competitors/reports/screenshots/agent-skills.png) · [工具调用轨迹](data/competitors/reports/screenshots/agent-update-trace.png) · [上下文账本](data/competitors/reports/screenshots/agent-ledger.png)

提交包包含 Python 服务、Web 界面、Windows / Android 客户端源码和构建脚本，以及技能演示所需的结构化竞品数据。启动时按下方说明安装依赖并设置本机环境变量。手册检索需要另行准备资料和建立索引，客户端安装包可通过构建脚本生成。


## 启动

```powershell
.\Start-Workbench.ps1
```

可以从首页选择身份，也可直接进入实验台观察检索。 [本地首页](http://127.0.0.1:8765/) · [检索实验台](http://127.0.0.1:8765/lab)

- Windows 在本项目内打开 `dist/windows/AutomationWorkbench.exe`。使用本机 WebView2 Runtime。重新构建运行 `.\clients\windows\Build.ps1`。
- Android 在电脑启动服务后连接模拟器或 USB 调试设备，运行 `adb reverse tcp:8765 tcp:8765`，再安装 `dist/android/AutomationWorkbench.apk`。本机 ADB 位于 `.tooling/android-sdk/platform-tools/adb.exe`。运行 `.\clients\android\Build.ps1 -Install` 可构建、安装和启动。另机重建需要 JDK 21、Android SDK 35 与 Build Tools 35.0.0。
- Python 依赖通过 `uv sync --python 3.12` 安装。服务读取 `DEEPSEEK_API_KEY` 和 `xiaomiMIMO_API_KEY`，也接受 `XIAOMI_MIMO_API_KEY`。若 PowerShell 限制脚本，使用 `powershell.exe -ExecutionPolicy Bypass -File .\Start-Workbench.ps1` 启动。

## 竞品库与技能（西门子）

- 竞品库：`data/competitors/siemens.json`（9 个西门子系列的结构化规格 + 证据短语 + 官方来源），`mappings.json`（汇川对标、逐类对比、场景替换方案）。
- 更新：`uv run python -m workbench.competitor run`（抓取官网 → 校验证据短语 → 写快照/变更日志 → 生成报告）。报告在 `data/competitors/reports/siemens-YYYY-MM-DD.md`；状态用 `python -m workbench.competitor status` 查看。定时任务可每天执行同一命令。
- 技能：`skills/competitor_product_watch/SKILL.md`（步骤/红线/输出格式/自检/坑），`workbench/skills.py` 负责索引常驻与触发匹配；命中后 `workbench/agent.py` 把技能声明的 6 个工具（`competitor_status/query/mappings/update/report`、`skill_read_reference`）以 Function Calling 授予模型，模型在对话中决定调用顺序去真实查状态、抓取更新、查参数、读报告；`GET /api/skills` 返回索引/正文/工具清单。
- 对话 Agent 循环：`workbench/app.py` 在 `skills + skills_body` 命中时进入多轮工具循环（最多 6 轮 / 10 次调用），工具结果回填后继续决策；每次模型调用前发出 SSE `ledger` 事件，SSE 轨迹包含 `tool_call` / `tool_result` 卡片（参数、结果摘要、字符数、耗时）。`competitor_update` 真实抓取 11 个官方来源并重生成报告（约 30–40s）。
- 产品图：抓取官方页面时同步下载产品图到 `data/competitors/assets/siemens/`（8/9 个系列已采集，KTP700 官方数据页无图），通过 `GET /api/competitors` 下发、`/competitor-assets/*` 访问。
- 前端展示：侧栏「上下文账本」按会话/按轮展示上下文组成（系统指令/技能索引/技能正文/工具定义/工具返回/证据/历史/问题/其他）与 token 估算；「技能与竞品」页展示常驻索引、技能卡片（触发词、正文、可调用工具）、命中状态、A/B 开关、4 个「直接指挥 Agent」示例按钮（查状态/更新库/查 S200/查 V90），以及竞品产品图卡、对比与替换方案。
- 上下文账本与徽标：`workbench/tokens.py` 按 CJK 1.39、ASCII 2.86 字/token 估算；对话消息显示「技能 · 技能名」「工具 ×N」「≈N tokens」徽标，右侧轨迹与账本页可展开分段明细。
- 技能 A/B 验收：`skills_body=false`（仅索引、无工具） vs `skills_body=true`（正文 + 工具）跑同一问题；另有对话指挥更新的 `status → update → status` 轨迹。记录见 `data/competitors/reports/ab-test-2026-12-24.md`。

## 扩充资料

```powershell
uv run python -m workbench.collect --all-solutions --all-models --limit 18
uv run python -m workbench.index
```

查阅 `.runtime/acquisition.json` 可找到待下载和需核实的来源。官网采集 PDF 位于 `.runtime/public/manuals`。手动补录的官方资料、本地经验、项目学习笔记和获准使用的教材分别放在 `汇川官方文档`、`资料`、`data/learning/notes` 和 `data/learning/textbooks`。入库命令 `uv run python -m workbench.index` 自动更新文本索引和配图索引，完成后重启服务。BGE 权重下载和编码需要时间，可先用 `--lexical-only` 建立 BM25。仅调试裁剪时可单独运行 `uv run python -m workbench.figures`。

行业和设备型号可以在客户引导或对话中选择。设备目录更新运行 `uv run python -m workbench.product_catalog`，生成 `data/products.json`。公开目录未提供精确型号时，可在该产品系列下输入实际铭牌型号。搭建设备组合时，可拖动型号卡片或点按添加，触屏可从卡片的拖动手柄拖入画布。

检索实验台顶栏可进入 [Agent 评测后台](http://127.0.0.1:8765/dev/eval)，按次查看指标、逐题工具轨迹、标注页和答案。端到端评测会调用 DeepSeek 生成和判分。

在 [检索与资料后台](http://127.0.0.1:8765/dev) 查看官网文档原件、切片及配图，调整检索策略并重跑对照。选中有本机权重的 Embedding 后可从后台构建全库向量。继续从已发现清单补采可运行 `uv run python -m workbench.collect --resume --limit 30`，完成后运行入库命令并重启。应用工程师的「问答知识库」可以随时维护问答。

架构、数据边界、解析对比方案和复现用例见 [ARCHITECTURE.md](ARCHITECTURE.md)。
版本问题、解决方法与代码摘录见 [ITERATION_LOG.md](ITERATION_LOG.md)。
