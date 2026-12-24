# 竞品库数据结构与命令

## 文件

| 文件 | 作用 |
|---|---|
| `data/competitors/siemens.json` | 竞品库主快照：产品、结构化规格、证据短语、来源与抓取状态 |
| `data/competitors/mappings.json` | 汇川对标数据 `inovance_ref`、逐类对比 `comparisons`、场景替换方案 `replacement_routes` |
| `data/competitors/snapshots/siemens-YYYY-MM-DD.json` | 按日快照，用于 `diff` 与历史回看 |
| `data/competitors/changelog.jsonl` | 追加式变更日志：baseline / facts_changed / source_changed / evidence_missing |
| `data/competitors/reports/siemens-YYYY-MM-DD.md` | 生成的可读报告（对比 + 替换方案 + 来源） |
| `.runtime/competitor/raw/siemens/` | 抓取原文缓存（html + 纯文本） |

## 产品字段

- `id`：`siemens_<series>` 唯一标识
- `category`：`servo` / `inverter` / `plc` / `hmi` / `io`
- `specs`：结构化字段，常用键 `power_range`、`voltage`、`comms`、`control`、`overload`、`safety`、`encoder`、`display`、`software`
- `checks`：证据短语列表，抓取时逐条在来源正文里做包含校验
- `sources`：`url`、`title`、`kind`、`fetch`；抓取后回填 `http_status`、`content_hash`、`chars`、`fetched_at`、`error`
- `last_fetch`：本轮结果 `status=ok|needs_review`、`checks_missing`
- `lifecycle`：`status`、`label`、`note`、`source_url`、`verified_by`

## 命令

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m workbench.competitor status             # 查看各系列校验状态
.\.venv\Scripts\python.exe -m workbench.competitor fetch              # 只抓取并更新快照
.\.venv\Scripts\python.exe -m workbench.competitor report             # 只生成报告
.\.venv\Scripts\python.exe -m workbench.competitor run                # 抓取 + 报告
.\.venv\Scripts\python.exe -m workbench.competitor diff old.json new.json
```

harness 接入：`workbench/app.py` 命中 `competitor_product_watch` 时，把 `workbench.competitor.brief()` 生成的摘要作为「竞品库摘要」证据放进模型输入，同时把 SKILL.md 正文拼进 system。
