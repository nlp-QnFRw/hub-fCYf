# week11：工作笔记转周报 Skill

本作业用 Codex 作为 harness：读取 skill 指令和真实笔记，由模型归纳并写出 Markdown 周报。无需单独编写 Agent 循环或配置额外 API Key。

## 提交材料

- `.agents/skills/notes-to-weekly-report/SKILL.md`：技能定义，名称为 `notes-to-weekly-report`。
- `.agents/skills/notes-to-weekly-report/agents/openai.yaml`：技能展示名称及默认调用提示。
- `input/work-notes.md`：根据本次会话 week10 的真实开发与测试记录整理的笔记，已注明来源和覆盖范围。
- `invocation.txt`：完整调用提示，可直接粘贴到 Codex。
- `CALL_LOG.md`：本次执行方式、读取材料、校验结果和边界。
- `output/weekly-report.md`：实际生成的周报。
- `evidence/week10-validation.md`：生成时的原始验证记录快照，方便复核。

## 在 Codex 中通过名称调用

以 `C:\百度云\课程作业\week11` 为工作目录打开 Codex 新会话，使其发现项目下 `.agents/skills/` 中的技能，然后输入：

```text
$notes-to-weekly-report
请读取 input/work-notes.md，为 2026-12-14 至 2026-12-20 生成中文周报，保存到 output/weekly-report.md。
本次笔记仅覆盖 2026-12-17，请注明覆盖范围。按事实区分代码实现、离线测试和真实联网验证；引用笔记编号。没有明确的下周承诺时，将后续动作标为建议。
```

在输入框键入 `$` 后选择 `notes-to-weekly-report` 可确认当前会话已经发现技能。若未出现，确认工作目录为 week11，再新建会话；不要把未发现技能的普通提示当作按名称调用成功。

本次创建后的执行采用当前会话显式读取 SKILL.md 的方式，已实际生成周报；未录制新会话通过 `$` 自动发现技能的界面证据。提交时建议按上述提示再调用一次，展示技能选择、读取过程及生成结果。

## 展示顺序

打开 SKILL.md 说明提取与事实约束 → 展示真实笔记及来源 → 在 Codex 输入 invocation.txt → 展示生成的周报，重点核对“13 项测试通过”与“真实联网仍待验证”被正确区分。
