# DeepSeek Harness

运行 `main.py` 后输入问题并回车，DeepSeek 会在终端打印答案，然后等待下一个问题。按 `Ctrl+C` 结束。DeepSeek 可以通过 `skill` 工具自动加载匹配问题的技能，再按技能说明执行。例如，输入「过去七天有哪些 AI 新发布」会自动选择 [AI 周报技能](newest_ai_for_week/SKILL.md)，并通过网页搜索核实来源。

## 在 PowerShell 中运行

```powershell
Set-Location 'D:\workspace\study\project\hub-fCYf\肖祥龙\week11'
python -m pip install -r requirements.txt
```

如果当前终端尚未设置 `DEEPSEEK_API_KEY`，用下面的命令输入密钥。密钥仅存在于当前 PowerShell 进程和它启动的子进程中。

```powershell
$deepSeekSecret = Read-Host '请输入 DeepSeek API Key' -AsSecureString
$env:DEEPSEEK_API_KEY = [pscredential]::new('DeepSeek', $deepSeekSecret).GetNetworkCredential().Password
Remove-Variable deepSeekSecret
```

```powershell
# 启动后输入问题
python .\main.py

# 从命令行传入第一个问题
python .\main.py '用一句话解释什么是 RAG'

# 直接生成 AI 周报
python .\harness.py

# 自定义周报主题和条数
python .\main.py --skill newest_ai_for_week '汇总过去一周三个开源模型发布'

# 指定模型
python .\main.py --model deepseek-v4-pro '解释工具调用的消息流程'
```

默认模型为 `deepseek-v4-flash`。可以用 `DEEPSEEK_MODEL` 修改默认值，或用 `--model` 覆盖本次运行。对话和搜索都使用 `DEEPSEEK_API_KEY`。运行周报需要对应账号支持 DeepSeek 网页搜索接口。

## 会话记忆

同一次运行 `main.py` 时，Harness 会记住每次输入的问题及已收到的答案，后续可以直接追问。重新启动程序会开启一个新会话，同时可以查询已保存的历史问答。

DeepSeek 请求的上下文上限为 256,000 token。Harness 按 UTF-8 字节数保守估算输入，并为消息格式和模型输出预留空间。当估算达到 128,000 token 时，DeepSeek 会把较早的问答滚动压缩成摘要，最近的问答继续以原文进入上下文。每轮的原始问答保存在当前进程内。

## 历史问答

新生成的问答会追加到 `week11/history.md`，`history_index.sqlite3` 记录问题对应的原文位置。重复输入同一个问题时，终端直接显示原问题和原答案，并把这轮问答加入当前会话。历史命中可离线使用，索引可从 Markdown 自动重建。

索引按问题全文精确匹配，忽略首尾空白和 Unicode 等价写法，手动指定的 `--skill` 也参与匹配。需要重新生成答案时，运行 `python .\main.py --fresh`，本次生成的答案会成为该问题最新的历史记录。两个历史文件都保存在本地，并已加入 Git 忽略规则。

## 添加技能

把 `SKILL.md` 放进 `week11` 的一个直接子目录，使用 UTF-8 编码。文件开头用 `---` 包住 YAML 元数据，填写 `name` 和 `description`，其后编写技能说明。`name` 与子目录名一致，由小写英文字母、数字、连字符或下划线组成，以字母或数字开头。`description` 写清技能适用于哪些问题。

重新启动 `main.py` 后，Harness 会把已发现技能的名称和描述提供给 DeepSeek。模型调用 `skill` 后才会收到对应说明。也可以用 `--skill 技能名` 手动指定技能。
