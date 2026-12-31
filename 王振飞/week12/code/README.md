# 中医知识库 ReAct 检索工作台

在老师 `../code` 的知识层与工具层结构上实现独立 V2。沿用 **FAISS**，使用本地中文 Embedding，并提供 BM25 与 RRF 混合检索。网页通过实时事件展示模型决策、Function Calling、检索观察和最终回答。

## 快速启动

在本目录执行。当前机器可先运行 `..\code\.venv\Scripts\Activate.ps1` 复用老师工程环境；新环境按以下方式安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
Copy-Item .env.example .env
```

编辑 `.env` 中的数据库和模型配置。数据库密码未设置时，导入程序依次尝试任务提供的两个本机密码；显式设置后只尝试该密码。环境变量优先于 `.env`。不要提交 `.env`。

本地模型默认 `bge-small-zh-v1.5`（512 维）。也可选择参考工程的 `Qwen3-Embedding-0.6B`（1024 维）。模型放在 `models/<模型目录名>` 或通过 `PRETRAIN_ROOT` 指向其父目录。已在当前机器下载 BGE 模型；新机器可执行：

```powershell
hf download BAAI/bge-small-zh-v1.5 --local-dir models/bge-small-zh-v1.5
```

先导出再建索引，方便审计与重复实验：

```powershell
python -m knowledge.export
python -m knowledge.ingest --input data/exports/knowledge.jsonl --batch-size 32
```

也可以直接从数据库构建：

```powershell
python -m knowledge.ingest --model bge-small --batch-size 32
```

启动网页：

```powershell
.\start.ps1
# 或 python -m uvicorn service.app:app --host 127.0.0.1 --port 8010
```

访问 `http://127.0.0.1:8010`。`start.ps1` 优先使用 V2 环境，其次使用参考工程环境。首次检索需加载索引、分词词典和模型，耗时明显高于后续查询。全量知识库使用小分段 FAISS 与磁盘 BM25，控制内存峰值；批量大小根据显存调整，当前机器 GTX 1660 Ti 上使用 32。查询会扫描分段并合并精确 Top K，因此全量检索耗时高于单个常驻内存索引。

## 流式回答与检索性能

- 网页发送 `stream_answer=true`，主代理通过 SSE 的 `answer_delta` 事件逐段返回公开正文。工具调用片段按 index 合并后执行，子代理不向对话区输出增量。最终以 `final` 事件中的完整 Markdown 为准，历史和导出不重复保存正文分片。未启用该参数的 API 和命令行保留原来行为。
- 轨迹统计按时间区间计算主代理模型调用和工具等待，并行委派不重复计时。回答首字包含之前的决策及检索等待，不能与总耗时相加。展开检索记录可查看各阶段耗时，BM25 和向量检索并行执行。
- 使用 `./start.ps1 -Port 8012` 会后台预热本地模型与索引，不调用付费接口。预热会提前占用内存和显存。设置 `$env:TCM_PRELOAD='0'` 可关闭，直接运行 uvicorn 时设为 1 可开启。
- BM25 在内存中复用文档长度，使用 NumPy 向量化评分。相同索引、相同候选数的两次向量查询在 50 毫秒内到达时合并扫描，仍分别返回各自结果。

## 可选子代理

刷新工作台，点亮“并行子代理”，点击“甘草与黄芪对比”后提交。模型自行决定是否调用 `subagent`。在“轨迹”中查看委派记录、子代理事件及相对提问时刻的执行区间。“仅原文”模式会跳过所有模型。

```powershell
.\.venv\Scripts\python.exe main.py "分别检索甘草和黄芪并比较功效记载" --subagent --top-k 2 --json
```

HTTP 请求向 `POST /api/ask` 传入 `{"question":"比较甘草和黄芪","allow_subagent":true}`。工具参数为 `{"task":"检索甘草的功效记载"}`。注册表提供工具描述，`harness/react.py` 在当前请求内执行委派。每个子任务使用独立消息列表、相同模型和检索设置，共享引用编号。子代理只可调用 search_tcm。子事件封装在 `subagent_event` 中，通过 `parent_call_id` 关联父调用。只有顶层 final 表示整次问答结束。

默认关闭。开启后最多委派两次。同一轮模型返回的两个独立子任务并行启动，谁先完成就先显示谁的结果。主代理等两者结束后，按原始调用顺序将结果交给模型汇总。跨轮产生的任务仍按先后顺序执行。向量编码共用模型锁，索引扫描及只读数据库查询可并行。每个子任务最多两次检索、三次模型请求，增加耗时与 Token 用量。主代理收到摘要及原文，未检索到依据时丢弃子代理摘要。累计用量包含子代理。

## 工具清单

左侧「工具」区域按当前提问设置展示可用数量。点击名称查看用途、权限和参数。清单来自 `/api/status` 的 `tools` 字段，按工具注册表生成。是否实际调用请查看「轨迹」。仅原文模式可直接使用知识库检索，无需模型。

## 页面操作

1. 输入中医问题，选择检索模式。点击输入框右下角的设置按钮可调整原文条数和最大轮数。
2. 按 Enter 发送，Shift + Enter 换行。启用“仅原文”可跳过模型调用。
3. 点击回答中的引用编号查看原文和检索分数。在“轨迹”标签下按时长、轮次或调用查看执行过程，支持按执行者筛选、搜索、展开原始请求与返回、导出 JSON。时间条与事件列表可联动定位。
4. 仅主代理给用户的最终回答按 Markdown 展示，支持对比表格、列表、引用和代码块。点击“复制 Markdown”获取原始文本。子代理向主代理返回纯文本摘要及原文，轨迹按原文显示。仅原文模式保留知识库原文。
5. 侧栏按会话保存。刷新时恢复上次选中的会话，顶部轮次菜单可回放任一轮回答、原文、调用轨迹。查看旧轮次时，新问题仍接在最新进度之后。

## 记忆、压缩与持久化

- 新会话相互隔离。每个会话可在“会话记忆”中维护最多 1000 字符的固定备注。追问时，主代理收到备注、最近 3 轮成功问答的摘录，以及最多 6 轮较早问答的摘录。早期记录按与当前问题重合的双字片段数和时间排序。每轮近期问题和回答分别保留最多 480 和 1120 字符，较早摘录合计最多 1600 字符。超长文本保留首尾，可能丢失中间细节。历史引用编号剔除，中医问题需重新检索。
- 历史选择与压缩在本地完成，不额外请求模型。主代理和子代理单次模型请求的工具正文分别限制为 24000 字符，按长度均分，尽量保留编号和来源。轨迹显示压缩字符数。该限制只针对工具正文，并非整个上下文的 Token 上限。
- 已结束的问答和原始轨迹保存在 data/private/sessions.sqlite3。轨迹采用 zlib 压缩，数据库未加密，已忽略 Git 提交。仅原文与失败记录不进入后续模型记忆。临时提问不读写会话库，仍按当前设置调用模型或检索。清空备注不会修改旧轨迹，删除会话会级联删除其轮次和轨迹。
- 面向本机单用户使用。浏览器通过 localStorage 中的随机工作区标识访问会话，清除浏览器数据、换端口或换浏览器后无法从该入口恢复。工作区标识用于隔离，不是账号认证。请仅绑定回环地址。使用外部模型时，选取的记忆和当前问题会发送至配置的模型服务。
- API 默认不保存。向 POST /api/ask 同时传入 X-Workspace 请求头和请求体 session_id（均为 UUID）可启用持久化。GET /api/sessions 列出会话，GET /api/sessions/{sid} 查看轮次，GET /api/sessions/{sid}/turns/{turn} 回放，PUT /api/sessions/{sid}/note 更新备注，DELETE /api/sessions/{sid} 删除会话。均需同一 X-Workspace。

模型用量来自接口 `usage`：输入、输出、总 Token 按轮累加；供应商返回的缓存与推理 Token 等详情在本轮用量中原样保留。展示模型的公开正文和结构化工具调用，不展示隐藏思维。Token 统计不包含本地 Embedding 的计算量，也不等于计费金额。

## 目录与老师工程的对应

```text
codeV2/
├── main.py                         # 命令行问答 / 仅检索
├── agent.py                        # ReAct 兼容入口
├── start.ps1                       # 启动 HTML 工作台
├── common/llm_client.py             # 复用参考工程兼容接口，增加用量详情与超时
├── harness/react.py                # Reason → Act → Observe 循环与事件记录
├── modes/function_call/runner.py    # Function Calling 入口
├── tools/registry.py               # 工具 schema / dispatch
├── tools/tcm.py                    # search_tcm
├── knowledge/
│   ├── sources.json                # 实际数据库知识表及字段映射
│   ├── source.py                   # 只读快照、过滤、清洗、分片
│   ├── export.py                   # JSONL 导出与 SHA256 清单
│   ├── ingest.py                   # 批量 Embedding、FAISS、版本发布
│   ├── retrieve.py                 # 三种检索与调试统计
│   ├── lexical.py                  # SQLite 磁盘倒排 BM25 与原文映射
│   └── local_embedding.py          # 沿用参考工程本地模型封装
├── service/app.py                  # FastAPI / SSE
├── service/static/index.html       # HTML 工作台，无外部前端 CDN
├── tests/test_pipeline.py          # 流程与事件契约测试
├── eval/smoke.py                   # 真实索引与可选真实模型验收
├── docs/数据导出与索引方案.md
├── docs/架构与接口.md
├── data/exports/                   # 本地导出，不入 Git
└── data/tcm/                       # 本地版本化索引，不入 Git
```

## 命令行与测试

```powershell
python main.py "甘草有哪些功效和使用注意？" --retrieval-mode hybrid --json
python main.py "桂枝汤的组成" --search-only --mode bm25 --top-k 5 --json
python -m unittest discover -s tests -v
python -m eval.smoke
# 下项会调用真实模型并消耗用量
python -m eval.smoke --llm
```

测试不消耗模型额度：使用小规模向量与模型响应替身验证分片覆盖、三种检索、原子发布、ReAct 回填、用量汇总、非中医直答、错误事件和 HTTP 流。真实模型与全量数据库验证情况见 `docs/验收记录.md`。

## 运行边界

默认只监听本机。页面链路包含问题、原文和完整模型输入，适合本地教学与调试。中医原文召回后会进入 `.env` 指定的模型服务；需要纯本地生成时，将其配置为本机兼容服务。模型自动路由由系统提示词和工具描述驱动，仍需通过业务问题集持续评估；默认余弦阈值 0.35 是可调参数，不是医学相关性的保证。

本版本提供全量重建，尚未实现逐行增量同步、删除事件订阅、多租户与分布式检索。更新资料后重新导出、构建新版本即可，成功后自动切换。历史医案与古籍用于知识参考，不将历史剂量直接转化为个体用药建议。
