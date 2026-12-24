"""一个最小但完整的 Agent harness。

组成：
  llm.py         统一的 DeepSeek flash 客户端（OpenAI 兼容协议）
  skills.py      .qoder/skills 技能注册表（索引常驻 + 正文按需加载）
  tools.py       本地工具集与注册表（列目录 / 读文件 / 搜索 / 加载技能 / 抽 pptx）
  react.py       ReAct 主循环（问模型 → 解析工具调用 → 执行 → 回填观察 → 再问）
  trajectory.py  统一的轨迹格式（Step / Trajectory）
  main.py        命令行入口
  selftest.py    离线自测（假模型 + 真工具，不联网）

与工作区 code/ 下的课程实现同构，但去掉了记忆、上下文压缩、MCP/CLI 多接入方式等扩展，
只保留主干，并直接读取官方 .qoder/skills 目录下的技能（如 summarize-course-pptx）。
"""
