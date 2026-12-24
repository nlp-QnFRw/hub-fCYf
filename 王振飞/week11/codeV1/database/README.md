# 本地 PostgreSQL + pgvector

先启动 Docker Desktop。在项目根目录运行：

```powershell
docker compose --env-file .env.postgres -f compose.postgres.yaml up -d --wait
```

连接信息：

- 地址：`127.0.0.1`
- 端口：`5432`
- 数据库：`agent_test`
- 用户：`agent`
- 密码及连接串：项目根目录 `.env.postgres`（已被 Git 和 Docker 构建忽略）

初始化脚本会在首次创建数据库时启用 `vector` 扩展。后端启动时自动创建业务表，详见 [记忆功能说明](MEMORY.md)。
数据库数据保存在 Docker 卷 `seek-chat-week11-postgres-data` 中。
容器配置为 Docker 启动后自动重启；电脑重启后需要确保 Docker Desktop 已启动。

## 常用操作

```powershell
# 查看运行状态
docker compose --env-file .env.postgres -f compose.postgres.yaml ps

# 进入数据库
docker compose --env-file .env.postgres -f compose.postgres.yaml exec postgres psql -U agent -d agent_test

# 暂停数据库，保留数据
docker compose --env-file .env.postgres -f compose.postgres.yaml stop

# 重新启动
docker compose --env-file .env.postgres -f compose.postgres.yaml up -d --wait
```

不要在需要保留数据时使用 `down -v` 或删除数据卷。
已有数据卷的密码不会随 `.env.postgres` 修改自动改变，需要在数据库内修改角色密码。

如果无法连接 Docker Hub，可使用 DaoCloud 镜像代理下载，然后添加原始名称：

```powershell
docker pull docker.m.daocloud.io/pgvector/pgvector:pg18
docker tag docker.m.daocloud.io/pgvector/pgvector:pg18 pgvector/pgvector:pg18
```

向量生成仍需要 Embedding 模型；安装扩展本身不会生成文本向量。
