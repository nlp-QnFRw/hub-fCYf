# 第十周作业：联网搜索 Agent

工作流程：用户提问 → 模型调用 search_web → Tavily 联网搜索 → 搜索摘要回填模型 → 模型整理答案并引用链接。允许调整关键词继续查询，默认最多 6 次工具调用。

## 配置

打开项目根目录 `.env`，填写以下空白项（不要提交真实 Key）：

```dotenv
LLM_API_KEY=
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=
TAVILY_API_KEY=
```

`LLM_API_KEY` 是模型服务商的 Key；`LLM_MODEL` 填该服务商支持工具调用的模型名称。更换服务商时同步修改 `LLM_BASE_URL`。
`TAVILY_API_KEY` 从 https://app.tavily.com/ 获取，是独立的搜索 Key。
程序自动读取 `.env`，已有终端环境变量优先。支持简单的 `KEY=value` 和带引号值；不做变量展开。空白项不会导入环境变量。
`.env` 已加入忽略规则；`.env.example` 是可分享的空白模板。

## 运行

在 PowerShell 中执行：

```powershell
cd "C:\百度云\课程作业\week10"
# 本机已准备好 .venv-test 环境。新电脑先执行：
# python -m venv .venv-test
# .\.venv-test\Scripts\python.exe -m pip install -r requirements.txt

# 仅测试真实搜索：只需填写搜索 Key，不调用模型
.\.venv-test\Scripts\python.exe -X utf8 tools/search.py "Python 官方教程" --max-results 3 --json

# 完整 Agent：需要两个 Key 和模型名称
.\.venv-test\Scripts\python.exe -X utf8 main.py "搜索 Python 官方教程，介绍主要内容并给出来源链接"

# 离线自检：不需要 Key 或第三方依赖
python -X utf8 -B offline_selfcheck.py
```

## 实现

`tools/search.py` 通过标准库 HTTPS 请求调用 Tavily Search，使用 basic 搜索，不请求搜索服务生成答案或返回网页全文，无需额外搜索 SDK。
保留标题、来源 URL、摘要归一化及错误处理；区分缺少 Key、鉴权错误、额度限制、限流、超时和空结果。结果统一返回 `ok/content/error_type/latency_ms/data`。
`tools/registry.py` 注册工具；`harness/react.py` 执行工具调用和结果回填循环。
搜索摘要不等于网页全文，联网需要本机能访问 Tavily 和模型服务。

API 参考：https://docs.tavily.com/documentation/api-reference/endpoint/search
验证情况见 `VALIDATION.md`。
