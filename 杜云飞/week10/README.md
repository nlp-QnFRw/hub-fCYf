# Week 10 · 汇川应用助手

杜云飞｜作业要求：编写一个具备联网搜索能力的 Agent。

用户询问工业设备时，助手结合设备型号、报警信息和资料回答问题。完整应用支持本地知识库检索和联网补查。这里提供一个可独立运行的联网问答示例，以及完整应用的四个核心源码文件。

## 实测结果

以 SV660N 为例，DeepSeek 搜索返回 5 条结果。示例过滤非官网链接、无摘要的结果和重复网址，最多保留 3 条，再让模型按编号引用摘要。回答区分了 SV660 系列信息与 SV660N 的具体规格。实际接线和调试请核对对应型号的正式手册。

![联网示例实际运行截图，展示 SV660N 问题、回答和官网来源](search.png)

## 运行联网示例

使用 Python 3.12，在当前目录运行以下命令。请事先在本机环境变量中设置 DEEPSEEK_API_KEY，需要能调用 DeepSeek 搜索和对话接口，可能产生费用。

~~~sh
python -m pip install httpx
python demo.py
~~~

终端输出回答和来源，浏览器打开生成的 result.html 即可查看截图中的页面。也可以运行 `python demo.py "汇川 SV660 系列有哪些调试功能？"`。搜索结果会随时间变化。示例直接联网，不加载本地 RAG。

## 核心代码导读

- [app.py](workbench/app.py) 的 pipeline 负责组织问答。用户开启联网或缺少匹配型号的手册时，符合条件的请求会触发搜索。remote_sources 过滤来源并去重。
- [providers.py](workbench/providers.py) 调用 DeepSeek 搜索和流式生成接口。工业问答限定 inovance.com，学习模式放宽域名限制。
- [retrieval.py](workbench/retrieval.py) 和 [diagnosis.py](workbench/diagnosis.py) 展示本地资料检索、设备型号匹配和故障诊断逻辑。
- [demo.py](demo.py) 复用 providers 和从 app.py 提取的来源处理函数，增加独立命令行入口与结果页。截图取自该示例。

## 未提交的内容

RAG 原始手册、教材、图片、向量与文本索引、模型权重体积较大，未随作业上传。也省略了本地数据库、采集与建库工具、其他业务模块、完整前端、桌面和安卓客户端、测试与构建产物、运行环境和密钥。因此 app.py 仅供阅读，无法从本目录启动完整服务。
