"""全局配置：路径、默认值、token 估算。"""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILLS_DIR = ROOT / "skills"
AGENTS_DIR = ROOT / "agents"
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
TRACES_DIR = OUTPUTS_DIR / "traces"

def normalize_host(raw: str) -> str:
    """把 '127.0.0.1' / '0.0.0.0:11434' / 'http://x:11434/' 统一成可请求的 base URL。

    注意：不用 OLLAMA_HOST —— 本机它常被设成服务端的监听地址（0.0.0.0），
    拿来当客户端地址会连不上；这里读 HARNESS_OLLAMA_HOST，默认本机 11434。
    """
    raw = (raw or "").strip()
    if not raw:
        return "http://127.0.0.1:11434"
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    scheme, _, rest = raw.partition("://")
    host, slash, path = rest.partition("/")
    if ":" not in host:
        host += ":11434"
    host = host.replace("0.0.0.0", "127.0.0.1").replace("[::]", "127.0.0.1")
    return f"{scheme}://{host}{slash}{path}".rstrip("/")


OLLAMA_HOST = normalize_host(os.environ.get("HARNESS_OLLAMA_HOST") or "127.0.0.1:11434")
DEFAULT_MODEL = os.environ.get("HARNESS_MODEL", "qwen3.5:4b")
NUM_CTX = int(os.environ.get("HARNESS_NUM_CTX", "8192"))
MAX_STEPS = int(os.environ.get("HARNESS_MAX_STEPS", "8"))
RESERVE = int(os.environ.get("HARNESS_RESERVE", "1200"))
MAX_TOOL_CHARS = 6000
MAX_SUBAGENT_CHARS = 4000   # 子代理交回主上下文的结论最多留多少字符（只回结论，不回中间过程）

_CJK = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")


def est_tokens(text: str) -> int:
    """粗估 token 数：中日韩字符按 1 token/字，其余按 4 字符/token。

    只用于「这一轮会不会超预算」的裁剪判断；报账一律以 Ollama 返回的
    prompt_eval_count 为准（见 loop.py 里的实测列）。
    """
    if not text:
        return 0
    cjk = len(_CJK.findall(text))
    return int(cjk + (len(text) - cjk) / 4 + 0.5)
