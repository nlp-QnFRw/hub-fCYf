"""
本作业包：在 LangGraph harness 里实现「派发 subagent」。

入口是 run.py；本文件只做一件事——把两条 import 路径接好：
  1. 作业根目录（subagent_dispatch/），让 `import subagent` 可用；
  2. 母版 harness（code/），让 `import common`、`import tools` 可用——
     子代理照旧复用母版的语料、检索、图谱、计算器与 LLM 客户端。

母版 harness 的 data/ 与 outputs/ 由它自己的 common/paths.py 用 __file__ 反推，
所以本作业目录放在哪里都不影响取数；本作业自己的运行记录写在 subagent_dispatch/outputs/logs/。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent          # subagent_dispatch/
HARNESS_ROOT = PROJECT_ROOT.parent / "code"                    # 母版 harness（复用 common/tools/data）
LOGS = PROJECT_ROOT / "outputs" / "logs"

for _p in (str(PROJECT_ROOT), str(HARNESS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if not (HARNESS_ROOT / "common").is_dir():
    raise FileNotFoundError(
        f"找不到母版 harness：{HARNESS_ROOT}。请把本作业文件夹（subagent_dispatch/）放在 code/ 的同一级目录。"
    )
