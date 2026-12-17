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

## 页面操作

1. 输入中医问题，选择向量、BM25 或混合检索，设置条数与最大轮数。
2. 点击“检索并回答”。模型自动判断中医领域，进入 `Reason → Act → Observe → Answer` 循环。非中医问题可直接回答。
3. 右侧按真实顺序逐项展示完整模型请求（messages、工具 schema、参数）、公开响应、工具原始/实际参数、观察结果、各轮耗时和用量。
4. 左侧展示答案及召回原文，包含表名、记录 ID、字段、字符位置、向量分数与 BM25 分数。
5. 点击“导出链路 JSON”保存本次完整事件。未配置 LLM 时勾选“仅检索原文”，该模式不调用模型，Token 为 0。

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
