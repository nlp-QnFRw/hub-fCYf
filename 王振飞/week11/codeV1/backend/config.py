import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
for name in ('.env', '.env.postgres', '.env.bizcode'):
    load_dotenv(ROOT / name, override=False)

def number(name, default, minimum, maximum):
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f'{name} 必须为 {minimum}～{maximum}')
    return value

@dataclass
class Config:
    api_key: str = field(default_factory=lambda: os.getenv('DEEPSEEK_API_KEY', ''))
    base_url: str = field(default_factory=lambda: os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/'))
    model: str = field(default_factory=lambda: os.getenv('DEEPSEEK_MODEL', 'deepseek-flash'))
    host: str = field(default_factory=lambda: os.getenv('HOST', '127.0.0.1'))
    port: int = field(default_factory=lambda: number('PORT', 3001, 1, 65535))
    database_url: str = field(default_factory=lambda: os.getenv('DATABASE_URL', ''))
    memory_enabled: bool = field(default_factory=lambda: os.getenv('MEMORY_ENABLED', 'true') != 'false' and bool(os.getenv('DATABASE_URL')))
    access_token: str = field(default_factory=lambda: os.getenv('APP_ACCESS_TOKEN', ''))
    demo: bool = field(default_factory=lambda: os.getenv('DEMO_MODE') == 'true')
    bizcode_root: str = field(default_factory=lambda: os.getenv('BIZCODE_PROJECT_ROOT', ''))
    embedding_python: str = field(default_factory=lambda: os.getenv('EMBEDDING_PYTHON', os.sys.executable))
    embedding_model_path: str = field(default_factory=lambda: os.getenv('EMBEDDING_MODEL_PATH', ''))
    embedding_device: str = field(default_factory=lambda: os.getenv('EMBEDDING_DEVICE', 'auto'))
    embedding_model: str = 'Qwen3-Embedding-0.6B:1024:v1'
    cli_owner_id: str = field(default_factory=lambda: os.getenv('CLI_OWNER_ID', 'ee74b9af-2e43-44bc-b128-6b0636e5639d'))
    max_model_calls: int = field(default_factory=lambda: number('MAX_MODEL_CALLS', 4, 2, 10))
    max_agent_steps: int = field(default_factory=lambda: number('MAX_AGENT_STEPS', 4, 2, 10))
    max_tool_calls: int = field(default_factory=lambda: number('MAX_TOOL_CALLS', 3, 1, 10))
    max_retries: int = field(default_factory=lambda: number('MAX_RETRIES', 1, 0, 2))
    request_timeout: float = field(default_factory=lambda: number('REQUEST_TIMEOUT_MS', 30000, 100, 120000) / 1000)
    turn_timeout: float = field(default_factory=lambda: number('TURN_TIMEOUT_MS', 90000, 100, 300000) / 1000)
    max_output_tokens: int = field(default_factory=lambda: number('MAX_OUTPUT_TOKENS', 2048, 128, 8192))
    search_count: int = field(default_factory=lambda: number('SEARCH_COUNT', 5, 1, 10))
    max_concurrent_turns: int = field(default_factory=lambda: number('MAX_CONCURRENT_TURNS', 4, 1, 20))
    trace_retention_days: int = field(default_factory=lambda: number('TRACE_RETENTION_DAYS', 14, 1, 365))

    def __post_init__(self):
        if not self.base_url.startswith(('https://', 'http://')):
            raise ValueError('DEEPSEEK_BASE_URL 必须为 HTTP(S) 地址')
