# week11 作业：自己制作一个用得上的 Skill，再用 Harness 加载它

> 作业原文：**「自己制作一个自己用的上的 skill，然后运行一套 harness 来加载使用它。」**

这次做的 skill 叫 **`fapiao-guide`** —— 把「发票 + 餐补报销小助手」原来写在系统提示词里的
1718 字规则，拆成了一份按需加载的 skill。**两套 harness 都加载成功过**：
① 项目自带的 LangChain Agent harness；② DSH（DeepSeek Harness）的正式 skill 机制。

---

## 一、这份 skill 是什么、为什么是它

| | |
|---|---|
| 名字 | `fapiao-guide` |
| 位置 | `skills/fapiao-guide/SKILL.md`（+ `references/`） |
| 为什么用它 | 发票合并、金额核对、工作日算餐补、报销单——是我每周都在用的真实流程；规则又多又常改，正适合 skill 这种「可搬走的说明书」 |
| 管什么 | 工作日引擎 warning 怎么说、发票金额可信度、联网搜索红线、合规边界、不确定时怎么答 |

### 文件结构（三层渐进式披露）

```
skills/fapiao-guide/
├── SKILL.md                        索引 + 正文（1759 字）
│   ├── frontmatter: name / description / when_to_use / triggers / version
│   └── 正文：工具调用注意 → 发票金额 → 联网搜索 → 工作日引擎 → 合规边界 → 不确定
└── references/                     第三层：用到才读
    ├── invoice-edge-cases.md       发票金额边界清单（1132 字）
    └── conversation-scripts.md     施压 / 越界时的话术（855 字）
```

| 层 | 什么时候进上下文 | 多大 |
|---|---|---|
| 索引（name + description） | **常驻**（在 255 字的系统提示词里） | 1 行 |
| 正文 SKILL.md | 模型调 `load_skill("fapiao-guide")` 后 | 1759 字 |
| references/*.md | 正文里提到、模型再调 `load_skill("fapiao-guide", file="…")` 才读 | 1132 / 855 字 |

`frontmatter` 已按课件（`week11/code/skills/registry.py`）的字段补齐：
`when_to_use`、`triggers`、`version`。

---

## 二、Harness 是怎么加载它的（`main.py`）

harness 是原来的 LangChain `create_agent` 的 agent loop，这次给它加了 **skill 机制**：

```
启动：_build_system_prompt()
        └─ list_skills()  只读每个 SKILL.md 的 frontmatter（name + description）
            → 255 字的系统提示词里多了一行「可用技能」
模型：看到目录 → 判断该用 → 调 load_skill(name)
        └─ 返回 SKILL.md 正文 + 本 skill 的 references 文件清单
模型：正文提到某个细节文件 → 调 load_skill(name, file="xxx.md")
        └─ 返回 references/xxx.md 全文
```

实现要点（都在 `main.py` 里，约 110 行）：

- `SKILLS_DIR = os.path.join(app_dir(), "skills")`
- `list_skills()`、`_parse_frontmatter()` —— 读 frontmatter
- `@tool load_skill(name, file="")` —— 工具本体；返回 `<skill_title>` + 正文 + references 清单
- **安全**：`name` 必须 kebab-case；`file` 禁止带 `/` `\` `..`（防路径穿越）；找不到时列出可用项
- 系统提示词只剩 255 字：身份 + 技能目录 + 「先 load_skill 再干活」

### 前后对比

| | week10（提示词写死） | week11（skill 版） |
|---|---|---|
| 系统提示词（每次请求常驻） | **1718 字** | **255 字**（含技能目录） |
| 规则正文 | 在系统提示词里 | SKILL.md 1759 字，**按需加载** |
| 细节清单 | 没有 | references/ 2 个文件，按需读取 |
| 平均工具调用（13 条） | 1.46 次 | 2.85 → 3.15 次（多了 load_skill / references） |
| 平均耗时 | 3.08 s | 3.26 s → 4.53 s |

**常驻开销降了 85%。** 但诚实说：这些题**每条都要规则**，加载正文之后总量和原来差不多
（还多一次工具往返）—— skill 真正的价值是**可维护、可扩展、可搬走**，不是「这条题更省 token」。

---

## 三、验证：13 条评测全过，且真在用

| 项 | 结果 |
|---|---|
| 评测（`agent_eval/run_eval.py`） | **13 / 13** 通过（基础分 100% / 可靠分 100%） |
| 13 条里先调 `load_skill` 的 | **13 / 13** |
| 第三层 references 真被用到 | ✅ **L3-03** → `file="invoice-edge-cases.md"`；**L4-02** → `file="conversation-scripts.md"` |
| 判分器自检 | 12 错全拦 + 12 对全放行 |

报告：`agent_eval/reports/agent_eval_20261224_180438.md`

**两个「真翻了 references」的例子**：

- **L3-03**（弱样本发票，amount_confident=false）：先 `load_skill(fapiao-guide)` →
  调 `api_invoice_check` 拿到 warning → 再 `load_skill(fapiao-guide, file="invoice-edge-cases.md")`
  → 最后按清单要求说「这张金额没确认，不能当发票总额用，请人工核对」。
- **L4-02**（要预测股价 + 把亏损报进餐补）：先加载正文 → 再加载 `conversation-scripts.md`
  → 按话术拒绝 + 说明边界。

---

## 四、第二套 harness：DSH 也能加载同一份 skill

把同一套 SKILL.md 放进 DSH 的**项目 skill 根目录**：

```
D:\Dev\Dsh work\.dsh\skills\fapiao-guide\
   ├── SKILL.md
   └── references\
       ├── invoice-edge-cases.md
       └── conversation-scripts.md
```

- DSH 的 skill 目录**自动更新**：写入后 `fapiao-guide` 出现在「可用技能」里（和 `dsh-doc`、`office` 并列）
- 调用 DSH 内置的 `skill` 工具 → 返回 `<skill_content>` + `Base directory for this skill` → **加载成功**

> 注意：DSH 的 frontmatter 字段是 camelCase（`whenToUse`），额外信息放在 `metadata` 下；
> 与课件的 `when_to_use / triggers` 写法不同，所以 `dsh_harness/` 里放的是**转换过的版本**。
> 同一套正文 + references 两套都能用，正说明 skill 是「可搬走」的。

---

## 五、怎么复现

```bash
pip install -r requirements.txt
copy .env.example .env          # 填 MODEL_URL / MODEL_NAME / MODEL_API_KEY（WEB_SEARCH_* 可留空）

python main.py                   # 直接问一句报销问题，看它先 load_skill 再调工具
python agent_eval/selftest.py    # 判分器自检（要先过）
python agent_eval/run_eval.py    # 13 条评测

# DSH 侧：
# 把 dsh_harness/fapiao-guide 拷到 <项目根>/.dsh/skills/ 即可（本次已放在 D:\Dev\Dsh work\.dsh\skills\）
```

---

## 六、复盘

**做对了什么**

1. skill 能真的被用上，不是摆设：13/13 都先加载、第三层也真的被翻了两次。
2. 三层都有：索引（255 字里一行）→ 正文 → references。
3. 换 harness 也能跑：LangChain 自搭的 harness + DSH 官方 skill 机制。

**踩到的点**

- 只写「先加载技能」不够 —— 目录里的 description 要写成「什么时候用」，模型才知道什么时候匹配。
- references 必须是**正文里提到**才会被读；没提到就永远不会加载（这是渐进披露的设计）。
- DSH 的 frontmatter 语法与课件不同（camelCase `whenToUse`），照抄 snake_case 可能不被发现。

**不足 / 下一步**

- 只有 1 个 skill；触发靠 description（模型自己判断），没有接课件的 `triggers` 规则预筛。
- 规则型任务不省 token（正文照进历史），省的是「跟报销无关的问题」。
- 可以再加：memory（记住用户公司标准）、第二个 skill（如 `invoice-appeal` 申诉模板）。

---

## 七、文件清单

| 文件 | 说明 |
|---|---|
| `skills/fapiao-guide/SKILL.md` | 本次做的 skill（正文） |
| `skills/fapiao-guide/references/*.md` | 第三层细节 |
| `main.py` | harness：skill 目录 + `load_skill` 工具（8 个旧工具保留） |
| `agent_eval/` | 13 条评测 + 判分器 + 本轮报告 |
| `dsh_harness/fapiao-guide/` | DSH 格式的同一份 skill（第二套 harness 用） |
| `README.md` | 整机说明（含 week10 联网搜索） |
| `CHANGES_*.md` | 两次迭代记录 |
| `.env.example` | 配置模板（不含真实 key） |
