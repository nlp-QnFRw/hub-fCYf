"""用 LangChain 和 Chroma 存储并检索本地问答。"""

import json
import math
from hashlib import sha256
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
STATE_DIR = PROJECT_DIR / ".local_search"
SAMPLE_FILE = PROJECT_DIR / "sample_qa.jsonl"
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_THRESHOLD = 0.85
BATCH_SIZE = 64
MODEL_FILES = (
    "1_Pooling/config.json",
    "config.json",
    "config_sentence_transformers.json",
    "model.safetensors",
    "modules.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


class LocalSearchError(RuntimeError):
    """本地资料、向量模型或数据库错误。"""


def _embedding_model_path(cache_dir: Path) -> str:
    from huggingface_hub import snapshot_download, try_to_load_from_cache

    cached_config = try_to_load_from_cache(EMBEDDING_MODEL, "config.json", cache_dir=cache_dir)
    if isinstance(cached_config, str):
        snapshot = Path(cached_config).parent
        if all((snapshot / filename).is_file() for filename in MODEL_FILES):
            return str(snapshot)

    return snapshot_download(
        repo_id=EMBEDDING_MODEL, cache_dir=cache_dir, allow_patterns=list(MODEL_FILES)
    )


def read_questions(path: Path) -> dict[str, str]:
    """校验 UTF-8 JSONL 并读取问答，同一问题保留最后一条答案。"""
    questions: dict[str, str] = {}
    try:
        with path.open("rb") as source:
            for number, line in enumerate(source, start=1):
                try:
                    encoding = "utf-8-sig" if number == 1 else "utf-8"
                    text = line.decode(encoding).strip()
                    if not text:
                        continue
                    row = json.loads(text)
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise LocalSearchError(f"{path} 第 {number} 行不是有效的 UTF-8 JSON") from exc

                if not isinstance(row, dict):
                    raise LocalSearchError(f"{path} 第 {number} 行必须是 JSON 对象")
                question, answer = row.get("question"), row.get("answer")
                if not isinstance(question, str) or not question.strip():
                    raise LocalSearchError(f"{path} 第 {number} 行的 question 必须是非空文本")
                if not isinstance(answer, str) or not answer.strip():
                    raise LocalSearchError(f"{path} 第 {number} 行的 answer 必须是非空文本")
                questions[question.strip()] = answer.strip()
    except OSError as exc:
        raise LocalSearchError(f"无法读取问答文件 {path}：{exc}") from exc

    if not questions:
        raise LocalSearchError(f"问答文件没有可导入的记录：{path}")
    return questions


class LocalQuestionStore:
    def __init__(self, state_dir: Path = STATE_DIR):
        try:
            from chromadb.config import Settings
            from langchain_chroma import Chroma
            from langchain_huggingface import HuggingFaceEmbeddings

            embeddings = HuggingFaceEmbeddings(
                model_name=_embedding_model_path(state_dir / "models"),
                model_kwargs={"device": "cpu", "local_files_only": True},
                encode_kwargs={"normalize_embeddings": True},
            )
            self._store = Chroma(
                collection_name="week10_questions",
                embedding_function=embeddings,
                persist_directory=str(state_dir / "chroma"),
                client_settings=Settings(anonymized_telemetry=False),
                collection_configuration={"hnsw": {"space": "cosine"}},
            )
            empty = not self._store.get(limit=1, include=[])["ids"]
        except ImportError as exc:
            raise LocalSearchError(
                f"无法导入向量检索依赖，请运行 python -m pip install -r requirements.txt（{exc}）"
            ) from exc
        except Exception as exc:
            raise LocalSearchError(
                f"无法打开 {state_dir} 下的向量库或加载模型 {EMBEDDING_MODEL}：{exc}"
            ) from exc

        if empty:
            self.upsert_questions(read_questions(SAMPLE_FILE))

    def upsert_questions(self, questions: dict[str, str]) -> None:
        entries = list(questions.items())
        try:
            for start in range(0, len(entries), BATCH_SIZE):
                batch = entries[start : start + BATCH_SIZE]
                self._store.add_texts(
                    texts=[question for question, _ in batch],
                    metadatas=[{"answer": answer} for _, answer in batch],
                    ids=[sha256(question.encode("utf-8")).hexdigest() for question, _ in batch],
                )
        except Exception as exc:
            raise LocalSearchError(f"无法写入本地问答：{exc}") from exc

    def search(self, question: str, threshold: float = DEFAULT_THRESHOLD) -> str | None:
        try:
            matches = self._store.similarity_search_with_score(question.strip(), k=1)
            if not matches:
                return None
            document, distance = matches[0]
            similarity = 1.0 - distance
            if not math.isfinite(similarity):
                raise ValueError("返回了无效的余弦距离")
            if similarity < threshold:
                return None
            answer = document.metadata.get("answer")
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("命中的记录缺少答案")
            return answer
        except Exception as exc:
            raise LocalSearchError(f"无法查询本地向量库：{exc}") from exc
