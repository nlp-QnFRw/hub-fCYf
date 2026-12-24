# 数据源说明（2026-12-24 实测）

脚本默认读取 `scripts/sources.json`。16 个源均为公开 RSS，无需 Key、无需登录；实测全部 HTTP 200、当天窗口内有更新。
实测时间：2026-12-24 12:07（Asia/Shanghai）；原始 529 条 → 窗口内 336 条 → 去重后 303 条 → digest 候选 40 条。

## 当前启用（16 个）

| id | 名称 | 栏目 | 权重 | 实测（原始/窗口内） | 备注 |
|---|---|---|---:|---|---|
| cn-china | 中新网·国内 | 国内要闻 | 10 | 30 / 27 | 国内综合主力 |
| cn-scroll | 中新网·即时 | 国内要闻 | 9 | 30 / 30 | 与国内/国际/财经大量交叉，靠去重合并 |
| cn-world | 中新网·国际 | 国际动态 | 10 | 30 / 21 | 国际动态主力 |
| cn-finance | 中新网·财经 | 财经商业 | 9 | 30 / 28 | 宏观/财经 |
| huxiu | 虎嗅 | 财经商业 | 9 | 71 / 71 | 商业评论，更新快；标题偏观点 |
| tmtpost | 钛媒体 | 财经商业 | 9 | 18 / 18 | 科技商业 |
| sspai | 少数派 | 科技与AI | 10 | 10 / 1 | 当天仅 1 条窗口内；数字生活/效率 |
| ifanr | 爱范儿 | 科技与AI | 10 | 20 / 2 | 当天仅 2 条窗口内；含早报 |
| solidot | Solidot | 科技与AI | 10 | 20 / 1 | 当天仅 1 条窗口内；科技/科学 |
| ithome | IT之家 | 科技与AI | 9 | 60 / 60 | 科技数码主力，量大 |
| theverge | The Verge | 科技与AI | 9 | 10 / 7 | 英文科技 |
| arstechnica | Ars Technica | 科技与AI | 9 | 20 / 8 | 英文科技/科学 |
| hnrss | Hacker News | 科技与AI | 8 | 20 / 20 | 英文技术社区；响应可能较慢（实测 4.6s） |
| cn-society | 中新网·社会 | 生活与体育 | 10 | 30 / 30 | 社会/生活 |
| cn-sports | 中新网·体育 | 生活与体育 | 10 | 30 / 3 | 体育 |
| huanqiu-sports | 环球网·体育 | 生活与体育 | 10 | 100 / 9 | 体育；发布时间是毫秒时间戳（脚本已兼容） |

权重只影响组内排序与去重时的「主条」选择，不是事实可信度评分。组内排序 `(weight 降序, published_at 降序, id)`；去重主条按 `(weight 降序, published_at 升序, 源顺序, id)`。

## 怎么加/改源

编辑 `scripts/sources.json`（JSON 数组），每个源必须包含：

```json
{"id": "example", "name": "示例源", "url": "https://example.com/feed.xml", "category": "科技与AI", "weight": 8, "lang": "zh"}
```

- `id`：`[a-z0-9][a-z0-9_-]{1,40}`，不可重复；`--source <id>` 用它调试；
- `category`：只能是 `国内要闻 / 国际动态 / 财经商业 / 科技与AI / 生活与体育` 之一（见 `fetch_news.py` 的 `CATEGORY_ORDER`）；
- `url`：http(s) 的 RSS 2.0 或 Atom；
- 改完先单独试：`python -X utf8 skills/daily_news/scripts/fetch_news.py --date YYYY-MM-DD --source <id> --out outputs/news/raw/test.json`。

## 已探测但未采用的源（2026-12-24）

| 源 | 现象 | 处理 |
|---|---|---|
| 人民网 RSS（politics/finance/society/it 等） | HTTP 200 但内容停留在 2025-06 前后 | 排除（陈旧） |
| 新华网 RSS（politics） | HTTP 200 但条目是 2022-12 | 排除（陈旧） |
| 新浪新闻 RSS（china/world/tech） | 条目是 2018 年 | 排除（陈旧） |
| 36氪 `https://36kr.com/feed` | 返回 HTML 首页，不是 feed | 排除 |
| BBC 中文 / FT 中文 / 纽约时报中文 / 华尔街日报中文 | 连接超时 | 排除（网络不可达） |
| 联合早报 RSS、澎湃 RSS、界面 RSS、一财 RSS、财联社 RSS、央视 RSS | 返回 HTML 或 404 | 排除 |
| 德国之声 RSS | 连接被重置 | 排除 |
| 格隆汇/极客公园等 | 403 / 不可达 | 排除 |

这些源以后可能恢复；`fetch_news.py` 会把「抓取成功但最新条目不在窗口内」标为 `stale`，并在 digest 里列出「陈旧源」。如果某天启用它们，先确认 `latest` 在目标日期窗口内。

## 已知波动

- 各源更新节奏不同：中新网/IT之家/虎嗅几乎全天滚动；少数派/Solidot/爱范儿每天只有 1–3 条。
- Hacker News 的 RSS 偶发慢（实测 4.6s），`--timeout` 默认 12s。
- 12:07 抓取时当天窗口只到 12:07；当天晚些时候再跑，候选会变化。这是实时数据，不是固定测试集。
- 中新网各频道（国内/即时/国际/财经）会重复发同一事件；实测 336 → 303 就是去重效果（约 −10%）。
