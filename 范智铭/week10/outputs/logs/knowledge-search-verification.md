# 个人知识库检索验证记录

验证时间：2026-12-16 14:40–15:15（北京时间）

## 1. 知识库

- 目录：`knowledge_base/`
- 9 篇 Markdown 笔记（大模型预训练、SFT、LoRA/QLoRA、RLHF/DPO、RAG/排序、评测、推理部署、Agent、学习路线）
- 48 个切块，切块长度 89–332 字符（默认 650 字符上限）

## 2. 模型（仓库外 artifacts）

| 角色 | 模型 | 本地路径 | 大小 |
|---|---|---|---:|
| 双塔召回 | Qwen/Qwen3-Embedding-0.6B | `artifacts/范智铭/week10/models/qwen3-embedding-0.6b` | 1.19 GB |
| cross-encoder 精排 | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | `artifacts/范智铭/week10/models/mmarco-mMiniLMv2-L12-H384-v1` | 470.6 MB |

模型哈希见 `artifacts/范智铭/week10/MANIFEST.md`。模型权重不进 git。

## 3. 工具直调

```powershell
python -X utf8 -c "from harness.knowledge_search import ...; ... tool.run('LoRA 和 QLoRA 有什么区别？')"
```

- `returned = 5`
- 第 1 条：`03-LoRA与参数高效微调.md / QLoRA`，双塔 0.815，精排 0.998
- 每条结果包含标题、来源文件、双塔分数、精排分数和正文

## 4. 通过 Harness / 模型调用

```powershell
python main.py --once "LoRA 和 QLoRA 有什么区别？"
```

- 第 1 轮模型返回 2 个 `knowledge_search` tool_calls
- 工具返回 Top 5
- 第 2 轮模型再调用一次 `web_search`
- 第 3 轮生成最终回答，引用 `03-LoRA与参数高效微调.md`

## 5. 自动化测试

```text
python -X utf8 -m unittest discover -s tests -v
Ran 55 tests ... OK
```

新增覆盖：

- `tests/test_knowledge_search.py`：Markdown 切块、长文切块、Top 5 上限、工具输出/metadata
- `tests/test_runtime.py`：live 默认 `web_search` + `knowledge_search`，ark 分支空 registry

## 6. 真实 Web UI

```powershell
$env:UI_SMOKE_PROMPT='LoRA 和 QLoRA 有什么区别？'
node scripts/ui_smoke.mjs http://127.0.0.1:8000/ outputs/figures/web-ui-live-knowledge.png
```

```json
{
  "ok": true,
  "mode": "火山方舟 API",
  "status": "空闲",
  "steps": 8,
  "sources": 10,
  "answer_chars": 1150
}
```

页面显示 `knowledge_search` 的 tool.call / tool.result、10 张知识库来源卡片和最终回答。
