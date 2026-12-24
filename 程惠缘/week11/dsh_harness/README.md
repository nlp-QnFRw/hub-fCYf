# dsh_harness —— 第二套 harness（DSH）用的同一份 skill

这里的 `fapiao-guide/` 是同一套 skill 的 **DSH 格式**副本（正文与 `skills/fapiao-guide` 一致），
用来证明「同一份 skill，换一个 harness 也能加载」。

## 装到 DSH 里

DSH 的项目 skill 根目录是 `<项目根>/.dsh/skills/`（没有 .git 时项目根 = 当前工作目录）。

本次已装到：

```
D:\Dev\Dsh work\.dsh\skills\fapiao-guide\SKILL.md
D:\Dev\Dsh work\.dsh\skills\fapiao-guide\references\*.md
```

装好之后，DSH 的「可用技能」目录里就会出现 `fapiao-guide`（不用重启，自动刷新目录），
模型可以调 DSH 内置的 `skill` 工具加载，用户也可以直接输入 `/fapiao-guide` 调用。

## 和课件格式的差别

| | 课件（week11 code/skills/registry.py） | DSH（dsh-skill-filesystem） |
|---|---|---|
| when-to-use 字段 | `when_to_use` | `whenToUse`（camelCase） |
| 触发词 | `triggers` 逗号串 | 放进 `metadata.triggers`（顶层不认识） |
| 版本 | `version` | 放进 `metadata.version` |
| 必须字段 | name + description | **name（kebab-case）+ description** |

所以这份是转换过的；两边正文完全相同。
