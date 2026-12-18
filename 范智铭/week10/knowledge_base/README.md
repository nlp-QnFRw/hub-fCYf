# 个人领域知识库

这个目录是 Mini Harness 的本地知识库，面向「大模型训练与微调」方向。内容是我在课程学习和实践中整理的主题笔记，用于给 `knowledge_search` 工具做检索。

## 当前收录主题

- 预训练目标、数据配比、Tokenizer 与缩放规律
- 指令微调 SFT 的数据格式、loss mask 和常见问题
- LoRA、QLoRA 等参数高效微调方法
- RLHF、DPO 等偏好对齐方法
- RAG、双塔召回、cross-encoder 精排
- 模型评测、幻觉与错误分析
- 推理部署、KV cache 与成本
- Agent Harness、工具调用与事件日志

## 新增知识

直接在这个目录里新增 `.md` 或 `.txt` 文件即可。建议：

1. 用 `# 标题` 和 `## 小节` 组织内容；
2. 一个段落只放一个相对独立的知识点，便于切块；
3. 不要放入个人隐私或未公开的原始数据；
4. 新增/修改后重启 Web 服务，让 `knowledge_search` 重新建索引。

## 检索流程

`knowledge_search` 使用两阶段排序：

1. **双塔召回**：query 与知识块分别编码成向量，用余弦相似度取回候选；
2. **精排**：cross-encoder 把 query 和候选块拼在一起打分，重排后返回前 5 条。

模型权重放在仓库外的 `artifacts/范智铭/week10/models`，不进 git。
