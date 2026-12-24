# 技能渐进式披露：token 账本

- 口径：Qwen3 tokenizer 精确计数；tokenizer：`F:\八斗AI学习\2026下半年正课\作业\artifacts\范智铭\week10\models\qwen3-embedding-0.6b\tokenizer.json`（不参与运行，只用于测量）
- 固定开销 = system prompt + 4 个工具 schema + 技能索引；工具 schema 按 API 实际发送的 JSON 计。
- 脚本源码只运行、不读入模型上下文；这里单独列出大小，不计入“常驻反事实”。

## 逐项账本

| 分组 | 项目 | 字符数 | tokens | 何时进窗口 |
|---|---|---:|---:|---|
| fixed | system prompt（含今天日期） | 471 | 280 | 每轮常驻 |
| fixed | 工具 schema（4 个） | 2,139 | 765 | 每轮随请求发送 |
| fixed | 技能索引 index_block | 178 | 105 | 每轮常驻（仅 name/description/when_to_use） |
| skill:daily_news | 参考 references/briefing-format.md | 2,619 | 1,690 | 第三层：正文提到才 read_skill_file |
| skill:daily_news | 参考 references/pitfalls.md | 2,314 | 1,567 | 第三层：正文提到才 read_skill_file |
| skill:daily_news | 参考 references/sources.md | 2,653 | 1,582 | 第三层：正文提到才 read_skill_file |
| skill:daily_news | 脚本 scripts/fetch_news.py（源码） | 43,216 | 12,521 | 第三层：只运行不读入上下文（仅计大小） |
| skill:daily_news | 脚本 scripts/sources.json（源码） | 2,611 | 979 | 第三层：只运行不读入上下文（仅计大小） |
| skill:daily_news | SKILL.md 正文 | 3,004 | 1,782 | 第二层：规则命中或 load_skill 才进入 |

## 场景对比

| 场景 | 组成 | 字符数 | tokens |
|---|---|---:|---:|
| 索引常驻，未命中（只带索引，不调 load_skill） | 固定开销 | 2,788 | 1,150 |
| 规则命中 daily_news（索引 + 正文） | 固定开销 + SKILL.md 正文 | 5,792 | 2,932 |
| 若把正文与 references 全部常驻（反事实） | 固定开销 + 全部正文 + 全部 references | 13,378 | 7,771 |

- 只带索引比“正文+references 全常驻”每轮少 **6,621 tokens**（−85.2%）。
- 命中 daily_news 时（索引+正文）比“全常驻”每轮少 **4,839 tokens**（−62.3%）。
- 代价：命中时多一次自动注入（无工具往返），未命中且模型调 load_skill 时多一次工具往返 + 正文 tokens。

## 技能明细

### daily_news

- description：抓取并整理当天国内、国际、财经、科技与生活体育新闻，去重排序后生成带来源与时间的每日新闻简报
- when_to_use：用户说「今天有什么新闻」「每日新闻」「新闻简报」「早报/晚报」「今日要闻」，或让你汇总某天新闻、问今天发生了什么时
- triggers：每日新闻, 今日新闻, 新闻简报, 新闻早报, 新闻晚报, 早报, 晚报, 今日要闻, 每日要闻, 今天有什么新闻, 今天新闻, 今天发生了什么, 今天有什么大事, 昨天有什么新闻, 最近新闻, 新闻速览, 新闻汇总, 今天 AI, 今天AI, AI 新闻, AI新闻, 科技新闻, 财经新闻, 今天财经, 今天科技, 今天国际, 今天国内
- 正文：3,004 字符 / 1782 tokens
- 参考 `references/briefing-format.md`：2,619 字符 / 1690 tokens
- 参考 `references/pitfalls.md`：2,314 字符 / 1567 tokens
- 参考 `references/sources.md`：2,653 字符 / 1582 tokens
- 脚本 `scripts/fetch_news.py`：43,216 字符（不读入上下文）
- 脚本 `scripts/sources.json`：2,611 字符（不读入上下文）

复现：`python -X utf8 scripts/measure_tokens.py`

