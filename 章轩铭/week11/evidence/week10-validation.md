# 验证记录

日期：2026-12-17（北京时间）。

- 当前使用标准 Windows Python 3.12.7；独立 `.venv-test` 环境已安装 openai。搜索使用标准库，无需 Tavily SDK。
- Tavily Search 已接入，通过 Bearer Key 调用 POST /search，basic 搜索；支持从项目 .env 自动加载配置。
- `python -X utf8 -B offline_selfcheck.py`：13 项测试全部通过。覆盖 Agent 循环、回填、预算、参数校验、摘要归一化，以及 Tavily 请求构造、响应适配、Key 缺失和 HTTP 错误。
- 空配置下分别运行搜索入口与 Agent 入口：均显示缺失 Key 的明确提示，未发送真实请求。
- .env 和 .env.example 中 Key 及模型名称保持空白。尚未配置真实 Key，因此没有验证 Tavily 实际搜索及真实模型完整问答。
- 切换前 ddgs 真实搜索返回 DDGSException；此前的依赖未安装和离线测试受阻记录已不代表当前状态。
