# 记忆功能使用与实现

## 本机启动

1. 启动 Docker Desktop。
2. 在项目根目录执行 `docker compose --env-file .env.postgres -f compose.postgres.yaml up -d --wait`。
3. 执行 `.\.venv\Scripts\python.exe run.py`，打开 `http://127.0.0.1:5173/`。

后端启动时自动执行 `database/migrations/001-memory.sql`，幂等创建业务表和启用 vector 扩展。
数据库连接串在 `.env.postgres`；模型和 Python 路径在 `.env`。这两份文件均不会进入 Git。

当前本机配置使用 `D:/miniconda3/envs/py312/python.exe` 和
`E:/project/py-project/badou/model/Qwen3-Embedding-0.6B`。
Python 环境需要 PyTorch、transformers>=4.51；当前环境已具备依赖，不需要下载模型。
模型在第一次索引或检索时加载，自动优先使用 CUDA，无 GPU 时使用 CPU。
采用最后有效 Token 池化和 L2 归一化，输出 1024 维；查询加检索任务指令，文档不加。
为控制资源，每条输入最多 1024 Token。首次加载比后续检索慢。

## 体验记忆

- 在聊天中输入：`记住：我喜欢用 Python 编写后端，回答请用中文。`
- 开启新对话，提问：`之前我喜欢用什么语言写后端？`
- 打开顶部“记忆管理”，可新增、按意思检索、修改和删除记忆。
- 展开“查看调用轨迹”，可看到自动检索及模型的 memory_search、memory_get、memory_save 调用。
- 刷新页面会从数据库恢复历史对话和保留期内的轨迹。

明确以“记住/记一下/记下来”开头的信息由服务端直接保存，并在轨迹中显示保存成功；无效或敏感内容不会保存。
其他稳定偏好和项目事实由模型按需调用 memory_save：内容必须逐字来自本轮用户消息，不能保存模型或网页的推测。
slot 表示稳定属性（例如 response.language），同一属性的新值替换旧值。
手动添加和明确记住按内容去重；需要更正旧信息时，建议在记忆管理中修改原条目。
关键词敏感信息过滤仅是基础保护，不应在长期记忆中保存任何密钥和密码。

每轮自动读取最多 3 条相关记忆和 3 条稳定偏好，Agent 可继续按需调用：

| 工具 | 参数 | 行为 |
| --- | --- | --- |
| memory_search | query, limit（1～5） | 检索当前身份的相关记忆，返回来源和时间 |
| memory_get | ids（最多 5 个） | 读取完整记忆和来源消息片段 |
| memory_save | content, category, slot | 保存用户原文片段，生成后台索引任务 |
| web_search | query, reason | 需要外部或实时信息时联网 |

记忆检索不会自动搜索全部历史消息。需要跨会话读取的信息应提取为记忆；聊天原文仍可通过历史会话查看。

## 数据表

| 表 | 内容 |
| --- | --- |
| conversations | 会话及所属身份 |
| messages | 用户原文、助手最终回答、来源、完成状态 |
| agent_runs | 每轮状态、幂等消息 ID、统计、执行进程、耗时 |
| agent_trace_events | 公开模型请求、工具参数与结果，按事件 ID 更新状态 |
| conversation_summaries | 较早对话的有界原文摘录、覆盖序号 |
| memories | 偏好、事实、决定、明确记忆、版本、1024 维向量 |
| memory_sources | 记忆到原始用户消息的关联 |
| memory_index_jobs | 后台向量任务、版本、失败重试 |

消息持久化与模型上下文分别处理：服务器读取最近 5 组有效问答，以及较早最多 12 组的有界摘录（最多 6000 字符）。
摘录是长度受限的历史参考，不是模型生成的语义总结，不保证覆盖所有历史细节。稳定信息通过长期记忆保留。
不会把完整 trace、内部推理或全部历史重复放进上下文。
trace 默认保留 14 天（启动及每小时清理），通过 TRACE_RETENTION_DAYS 调整。
消息和记忆没有自动到期策略，可以由用户删除。

向量任务每 3 秒运行，失败 30 秒后重试；更新记忆时立即清空旧向量，版本检查阻止过期任务覆盖新内容。
采用 pgvector 余弦距离精确查询，默认相似度阈值 0.35。当前规模不建近似索引，以保证小数据集查询完整性；数据增多后再评估 HNSW。
待索引记忆可以关键词匹配，向量服务失败时明确降级到关键词检索。
检索先限制所属身份，再取原始记忆，并检查版本有效性。
删除记忆同步删除向量、来源关系和任务；删除会话还会删除从该会话提取的记忆。

## 身份与恢复边界

浏览器使用服务端生成的 HttpOnly、SameSite=Strict 身份 Cookie，并在后端隔离数据。
这是本地访客身份，不是账号登录体系：同一浏览器跨会话/刷新可恢复，更换浏览器或清除 Cookie 后是新身份。
只适合当前本地使用；多人公网部署应接入正式登录和用户管理，并配置 APP_ACCESS_TOKEN 和 HTTPS。
同一实例启动会将已退出进程的未完成轮次标记为中断，不提供从中间工具继续执行的断点恢复。
聊天最终 done 事件在入库完成后发送；同一 conversationId/clientMessageId 重试会返回已保存结果。

旧浏览器对话可通过页面“导入旧对话”导入问答；原始 localStorage 保留，不自动删除。
旧 trace/统计/来源不会导入，也不会从旧回答自动提取记忆。

CLI 同样接入数据库和记忆，`.\.venv\Scripts\python.exe -m backend.cli "记住：我喜欢 Python"`；下一次命令可读取先前记忆。
CLI 使用独立稳定身份 CLI_OWNER_ID（可在 .env 配置 UUID），与浏览器访客身份分开。
`/new` 开启新会话，但保留该身份的长期记忆。

## 验证

```powershell
# 默认单元测试与无数据库 HTTP 回归
.\.venv\Scripts\python.exe -m pytest

# 在本机数据库内创建隔离的测试 schema，测试完成后删除测试 schema
$env:RUN_DB_TESTS = 'true'
.\.venv\Scripts\python.exe -m pytest

# 独立HTML页面，无构建步骤
```

自动测试使用替身聊天和向量服务，不消耗真实聊天 API。
真实本地 GPU 向量已单独验证，包含中文改写检索命中和不同身份隔离。

## 部署说明

设置 MEMORY_ENABLED=false 可切回原来的无数据库模式，CLI 和网页均沿用原 Agent 行为。
现有 Python Dockerfile 支持数据库持久化和记忆工具，默认不包含 PyTorch 和本地模型。
完整本地向量功能目前建议按本机方式运行；运行容器时，必须自行提供模型环境、模型挂载路径和数据库连接，否则检索会降级为关键词。
容器中的数据库地址不能使用 Windows 主机的 127.0.0.1，应按部署拓扑配置 DATABASE_URL。
