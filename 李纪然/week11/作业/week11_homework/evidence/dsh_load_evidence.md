# DSH harness 加载证据

- Harness：DSH `0.2.0-rc.2`（`dsh` CLI，web profile，DeepSeek Harness）
- 技能提供方：`@deepseek-ai/dsh-skill-filesystem`，默认扫描 `<projectRoot>/.dsh/skills/<name>/SKILL.md`（rank 100）
- 安装方式：`<项目根>/.dsh/skills/lecture-notes` → 符号链接到 `week11_homework/skill/lecture-notes`
- 证据来源：当前 DSH 会话日志 `session-1d6ac5a2-fc10-4584-a378-fcae0cafe319`（`seq` 号为日志序号）

## 1. 加载前：目录里没有这个技能（seq 10）

可用技能目录里只有内置的 `find-skills`、`frontend-design`，没有 `lecture-notes`。

## 2. 模型调用 skill 工具（seq 206）

```json
{"name": "skill", "arguments": "{\"name\": \"lecture-notes\"}"}
```

## 3. 工具返回正文（seq 207，摘录）

```text
<skill_content name="lecture-notes">
<skill_resources>
Base directory for this skill: .../.dsh/skills/lecture-notes
Resolve relative paths mentioned by this skill against the base directory ...
</skill_resources>
<skill_instructions>
# PPT 课件 → 学习笔记
...
</skill_instructions>
</skill_content>
```

整个返回值 1,617 字符（粗估约 746 tokens），只在这一次命中时进入窗口；`references/` 与 `scripts/` 的正文没有被一并塞进来，只给了资源目录指引。

## 4. 目录热更新（seq 210，摘录）

安装技能后无需重启会话，DSH 在下一条消息里追加了完整替换目录：

```text
The available skill catalog changed. This complete catalog replaces every earlier available-skills list in this session:
<available_skills>
...
- `lecture-notes`: 把课程课件（.pptx）整理成按章节组织的 Markdown 学习笔记：先用脚本逐页抽原文，再按固定结构提炼，每节配自测题，最后跑覆盖率检查。要整理课件、划重点、做复习提纲时用。
</available_skills>
```

## 5. 按加载到的正文执行

1. 跑 `scripts/extract_pptx.py` → `output/slides/week11_记忆与技能_slides.md`（42 页，约 10,820 字）
2. 按 `references/note_template.md` 的结构写 `output/notes/week11_记忆与技能_notes.md`
3. 跑 `scripts/check_coverage.py` → 6/6 PASS（见 `evidence/coverage_report.txt`）

## 三层对照

| 层 | 在本作业里的体现 | 什么时候进窗口 |
|---|---|---|
| 索引 | DSH 技能目录里的一行 `lecture-notes` | 每轮都在 |
| 正文 | `skill` 工具返回的 `SKILL.md` 正文（约 746 tokens，粗估） | 命中才加载 |
| 引用 | `references/*.md`（模板/坑表/好片段）、`scripts/*.py` | 读到那一步才读 / 跑 |
