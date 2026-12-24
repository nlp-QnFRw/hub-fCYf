# 寻知 · Python ReAct Agent

后端使用 Python，前端为独立 HTML、CSS、原生 JavaScript 页面，不依赖 Node、React、Vite 或前端构建。页面负责展示和 HTTP 调用；模型请求、ReAct 循环、工具执行、数据库和密钥全部在 Python 后端。

沿用 PostgreSQL 表结构、API 路径、浏览器身份 cookie 和本地环境配置，已有聊天、记忆、向量及 SQL 文件可以继续使用。不要清空数据库或浏览器 cookie。

## 本地启动

需要 Python 3.12+。首次安装：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

现有 `.env`、`.env.postgres`、`.env.bizcode` 会自动加载，无需重新填写 Key。新环境从 `.env.example` 复制配置，不要提交真实密钥。

```powershell
.\.venv\Scripts\python.exe run.py
# 或前台快捷启动
.\start.ps1
# 后台独立进程启动，关闭终端后仍运行
.\start.ps1 -Background
```

- 独立静态网页：`http://127.0.0.1:5173`
- Python API：`http://127.0.0.1:3001/api/health`
- Python 后端也托管同一份网页：`http://127.0.0.1:3001`
- 后台日志：`.runtime/python-server.log`、`.runtime/python-server-error.log`

不要同时运行多份占用相同端口的服务。默认不是 Windows 注册服务，不会随系统重启自动启动。

`start.ps1` 会先检查本项目本地 PostgreSQL 的端口；数据库未运行时自动启动 Docker Desktop 和项目 PostgreSQL 容器，等待就绪后再启动 Python。直接运行 `run.py` 时需自行确保数据库已经启动。

只启动 API 和同源网页：

```powershell
.\.venv\Scripts\python.exe run.py --no-web
```

前端源码为 `web/index.html`，可单独通过任意 HTTP 静态服务部署。`web/config.js` 决定 API 地址；本地5173页面连接3001，同源部署使用相对路径。独立部署到其他域名需相应配置后端允许的前端来源。请通过 HTTP 打开网页，直接双击 `file://` 不支持 ES module 和浏览器身份持久化。

## Agent 与工具

`backend/agent.py` 实现有预算的 ReAct：模型选择工具 → Python 校验参数和执行 → 工具观察回传 → 再判断行动或回答。每轮最多4次模型、3次工具、4步、90秒，支持取消、超时、有限重试、来源、Token 和模型缓存用量轨迹；不存储模型私有推理字段。

- `web_search`：调用已配置模型服务的搜索接口，按需联网。
- `memory_search` / `memory_get` / `memory_save`：当前身份下跨会话记忆；模型只能保存本轮用户原文。
- `bizcode_inspect` / `bizcode_generate_sql`：中央 MySQL 字典检查、三语言翻译补全、SQL 文件生成，不自动写业务库。

### 命令行

```powershell
.\.venv\Scripts\python.exe -m backend.cli
.\.venv\Scripts\python.exe -m backend.cli "帮我检查 SUCCESS 的 BizCode 三语言翻译"
# 确定性只读检查，无模型请求费用
.\.venv\Scripts\python.exe -m backend.cli --inspect SUCCESS BALANCE_FUNDS
# 查看枚举目录
.\.venv\Scripts\python.exe -m backend.cli --inspect
```

CLI支持 `/new`、`/exit`，与网页共用Agent，使用独立的 `CLI_OWNER_ID`。CLI生成的SQL从输出的本地路径获取；网页文件按浏览器身份下载。

## 记忆与数据库

PostgreSQL + pgvector 保存对话、运行轨迹、摘要、长期记忆、来源和1024维向量。沿用原来的8张表，Python启动会幂等检查结构。页面“记忆管理”支持添加、语义检索、修改、删除。修改后旧向量立即失效，异步重新生成；模型不可用时关键词降级。

本地 `Qwen3-Embedding-0.6B` 由Python子进程常驻加载。`EMBEDDING_PYTHON` 可指向原有 `D:/miniconda3/envs/py312/python.exe`，主服务 `.venv` 无需重复安装 PyTorch。新模型环境按 `requirements-embedding.txt` 安装与显卡匹配的依赖，配置 `EMBEDDING_MODEL_PATH`；只加载本地模型，不自动联网下载。

本地 PostgreSQL 启动、备份说明见 [数据库说明](database/README.md)。设置 `MEMORY_ENABLED=false` 可关闭持久化，网页使用浏览器本地历史。

## BizCode 技能

技能在 [SKILL.md](skills/bizcode-sql-sync/SKILL.md)，详细示例见 [使用与测试](skills/bizcode-sql-sync/使用与测试.md)。`BIZCODE_PROJECT_ROOT` 指向Laravel项目，连接读取该项目 `.env`，业务MySQL和记忆PostgreSQL分别使用。

```text
帮我补全 COMPLETED_CAN_NOT_EDIT 的 BizCode 中文、英文、阿拉伯文翻译，生成 SQL，不执行。
```

工具只填缺失行和空翻译，保留已有非空 label。文件在 `.runtime/bizcode`，审核后在目标中央数据库执行，必要时清理Laravel字典缓存。新增业务码时先在业务PHP枚举中声明 case 和 @label。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
# 加跑隔离 PostgreSQL schema 与临时 MySQL 数据库集成测试
$env:RUN_DB_TESTS='true'
$env:RUN_BIZCODE_DB_TESTS='true'
.\.venv\Scripts\python.exe -m pytest
```

自动测试用替身模型，不产生真实模型费用。覆盖工具协议、预算、重试、取消、超时、私有推理过滤、来源、记忆来源校验、向量失效、会话幂等与身份隔离、重启恢复、旧会话导入、SQL转义与重复执行、下载授权。MySQL集成测试需要本地连接有创建和删除测试数据库权限；临时库名以 `codex_bizcode_test_` 开头，结束后清理，业务字典不写入。

## 文件结构

```text
codeV1/
  backend/             Python API、Agent、记忆、Embedding、BizCode、CLI
  web/                 独立 HTML / CSS / JavaScript，无构建步骤
  skills/              中文技能和使用说明
  database/            PostgreSQL/pgvector部署和迁移SQL
  tests_python/        Python测试
  run.py               启动API和独立网页
  start.ps1            Windows前台/后台启动
  requirements*.txt    主服务、测试、模型的独立依赖
```

旧版 Node/React 源码、`node_modules` 和旧 `dist` 已从项目清理到系统回收站。项目运行只需 Python，无需 Node.js 或前端构建。

## Docker

```powershell
docker build -t seek-chat-python .
docker run --rm -p 3001:3001 --env-file .env --env-file .env.postgres seek-chat-python
```

容器提供3001同源页面。数据库地址须为容器可访问的地址；本地模型和Laravel项目需另行挂载并配置容器内路径，镜像不打包模型、密码或主机文件。外网部署使用HTTPS反向代理和 `APP_ACCESS_TOKEN`，代理关闭流式响应缓冲并设置足够读取超时。当前限流为单进程；浏览器cookie用于本地身份隔离，不等同于正式用户账号体系。
