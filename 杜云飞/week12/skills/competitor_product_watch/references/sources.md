# 竞品库数据源与维护规则

## 当前采集范围（西门子）

| 类别 | 系列 | 主要来源类型 | 注意 |
|---|---|---|---|
| 伺服驱动 | SINAMICS V90 | 官网产品页 | 生命周期 PM400 来自商城产品页，人工核对，`fetch:false` |
| 伺服驱动 | SINAMICS S200 | 官网产品页 | 新一代平台，含 Basic 型 |
| 变频器 | SINAMICS G120C | 官网产品页 | 功率 0.55–132kW |
| 变频器 | SINAMICS G120X | 官网产品页（+ 官方 PDF 样本） | 功率范围来自 PDF 样本，页面本身不列 |
| 变频器 | SINAMICS V20 | 官网产品页 | 单相 0.12–3kW / 三相 0.37–30kW |
| PLC | SIMATIC S7-1200 / G2 | 官网产品页 + 中国技术支持参数页 | 参数页与 G2 页分开校验 |
| PLC | SIMATIC S7-200 SMART / G2 | 下载中心 V3.0 参数页 + 产品页 | 产品页写 `MicroWIN` |
| HMI | KTP700 Basic | 工业商城技术数据接口（mmpdata） | 商城详情页是 JS 渲染，不用它抓 |
| 远程 I/O | SIMATIC ET 200SP | 官网产品页 | MultiFieldbus |

汇川侧对标数据在 `data/competitors/mappings.json` 的 `inovance_ref`，来自项目已入库官方手册（`.runtime/index.json`）与 `data/products.json`。

## 新增一个系列

1. 在 `data/competitors/siemens.json` 的 `products` 里追加对象：`id`、`category`、`series`、`positioning`、`specs`、`highlights`、`checks`、`sources`。
2. `sources` 里 `fetch: true` 的 URL 必须是静态可读 HTML（httpx 可直接拿到正文）；JS 渲染页或 PDF 设 `fetch: false`，在 `lifecycle`/`specs` 里注明来源与核对方式。
3. `checks` 选 4~7 条在页面正文里确实出现的短语（数值、型号、协议名），用来发现页面改版或下架。
4. 运行 `python -m workbench.competitor run`，确认 `status` 全是 `ok`；缺短语就回页面核对实际写法，不要把短语改没了。

## 抓取规则

- 遵守 robots.txt（`workbench/competitor.py` 内已实现），请求间隔 1.5s，单来源失败不拖垮整批。
- 原文缓存到 `.runtime/competitor/raw/siemens/*.html` 与 `*.txt`，快照按日写入 `data/competitors/snapshots/`。
- 只抓公开产品页/参数页/技术数据；不抓价格、不绕登录、不绕反爬；遇到 403/429 记录状态，改为人工核对。
- 变更日志 `data/competitors/changelog.jsonl` 只追加，不修改历史行。

## 产品图抓取

- 从已抓取的官方页面 HTML 中提取候选图片 URL（`workbench/competitor.py::image_candidates`），按 `IMAGE_KEYS` 中的系列关键词打分，排除 logo/placeholder/icon 等。
- `images.sw.cdn.siemens.com` 对非浏览器 TLS 指纹不稳定，抓取时统一改写为其同路径镜像 `assets.new.siemens.com`，可正常下载。
- 图片保存到 `data/competitors/assets/<brand>/<product_id>.<ext>`，在 `siemens.json` 的 `image` 字段记录 `url / path / sha / bytes / fetched_at`；前端通过 `/competitor-assets/<path>` 访问。
- KTP700 的官方技术数据页（mmpdata）不含产品图，目前保留占位；补图时把文件放入 assets 并补 `image` 字段即可。

## 定时更新

在 Windows 任务计划（或 cron）里每天运行一次：

```powershell
cd D:\Programs\Ai\MyProject\Inovance_assistent
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m workbench.competitor run
```

产物：`data/competitors/snapshots/siemens-YYYY-MM-DD.json`、`data/competitors/reports/siemens-YYYY-MM-DD.md`、`changelog.jsonl` 追加记录。
