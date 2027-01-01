"""Settings and local ONNX models used by both production retrieval and benchmarks."""
import hashlib
import json
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel

from .documents import RUNTIME, atomic_json

MODELS = {
    "bge": ("BAAI/bge-small-zh-v1.5", "bge-small-zh", "model_optimized.onnx"),
    "minilm": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "minilm-multilingual", "model_optimized.onnx"),
    "qwen": ("Qwen/Qwen3-Embedding-0.6B-Q", "qwen3-06b", "onnx/model_quantized.onnx"),
}
RERANKERS = [
    ("BAAI/bge-reranker-v2-m3-int8","bge-reranker-m3","onnx/model_int8.onnx",570727094),
    ("Xenova/ms-marco-MiniLM-L-6-v2","minilm-cross","onnx/model.onnx",None),
]
SETTINGS = RUNTIME / "retrieval-settings.json"


class Retrieval(BaseModel):
    strategy: Literal["bm25", "vector", "hybrid"] = "hybrid"
    embedding: Literal["bge", "minilm", "qwen"] = "bge"
    rerank: bool = False


def settings():
    return Retrieval.model_validate_json(SETTINGS.read_text("utf-8")) if SETTINGS.exists() else Retrieval()


def save_settings(config):
    atomic_json(SETTINGS, config.model_dump())


def fingerprint(chunks):
    return hashlib.sha256("".join(chunk.id for chunk in chunks).encode()).hexdigest()[:16]


def vector_file(chunks, name):
    signature = fingerprint(chunks)
    filename = f"vectors-{signature}.npy" if name == "bge" else f"vectors-{name}-{signature}.npy"
    return RUNTIME / filename


def weights(name):
    _, directory, model = MODELS[name]
    return RUNTIME / "models" / directory / model


def embedding_ready(name):
    path = weights(name)
    return (path.is_file() and (name != "qwen" or path.stat().st_size == 1120604114)
            and (RUNTIME / "models" / MODELS[name][1] / "tokenizer.json").is_file())


def reranker():
    for name,directory,file,size in RERANKERS:
        path = RUNTIME / "models" / directory
        weight = path / file
        if weight.is_file() and (size is None or weight.stat().st_size==size) and (path / "tokenizer.json").is_file():
            return name,path
    return None


@lru_cache(maxsize=3)
def encoder(name):
    from fastembed import TextEmbedding
    model, directory, _ = MODELS[name]
    local = RUNTIME / "models" / directory
    return TextEmbedding(model_name=model, cache_dir=str(RUNTIME / "models"), threads=3,
                         specific_model_path=str(local) if embedding_ready(name) else None)


@lru_cache(maxsize=2)
def load_cross_encoder(name, local):
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name=name, threads=3, specific_model_path=str(local))


def cross_encoder():
    return load_cross_encoder(*reranker())


def can_use(index, config):
    if config.strategy != "bm25" and not index.has_vector(config.embedding):
        raise ValueError("当前语料还没有所选 Embedding 的向量快照")
    if config.rerank and not reranker():
        raise ValueError("本机 Cross-Encoder 权重尚未就绪")


def options(index):
    return {"settings": settings().model_dump(),
            "embeddings": [{"id":key, "name":details[0], "weights":embedding_ready(key),
                            "indexed":index.has_vector(key)} for key,details in MODELS.items()],
            "reranker": {"name":reranker()[0] if reranker() else "", "ready":bool(reranker())}}


def build_vectors(chunks, name):
    import numpy as np

    target = vector_file(chunks,name)
    if target.exists():
        return target
    previous = RUNTIME / "index.json"
    known = {}
    prior_vectors = None
    if previous.exists():
        old = json.loads(previous.read_text("utf-8"))
        ids = [row["id"] for row in old["chunks"]]
        old_signature = hashlib.sha256("".join(ids).encode()).hexdigest()[:16]
        path = RUNTIME / (f"vectors-{old_signature}.npy" if name == "bge"
                          else f"vectors-{name}-{old_signature}.npy")
        if path.exists():
            prior_vectors = np.load(path, mmap_mode="r")
            if len(prior_vectors) == len(ids):
                known = {identity:row for row,identity in enumerate(ids)}
    if not known and name != "bge":
        snapshots = sorted(RUNTIME.glob(f"vectors-{name}-*.ids.json"),key=lambda path:path.stat().st_mtime_ns,reverse=True)
        for sidecar in snapshots:
            path = sidecar.with_name(sidecar.name.replace(".ids.json",".npy"))
            if not path.exists():
                continue
            ids = json.loads(sidecar.read_text("utf-8"))
            prior_vectors = np.load(path,mmap_mode="r")
            if len(prior_vectors)==len(ids):
                known = {identity:row for row,identity in enumerate(ids)}
                break
    missing = [row for row,chunk in enumerate(chunks) if chunk.id not in known]
    texts = (f"{chunks[row].title}\n{chunks[row].section}\n{chunks[row].content}" for row in missing)
    if missing:
        model = encoder(name)
        values = np.array(list(model.passage_embed(texts, batch_size=24)), dtype=np.float32)
        vectors = np.empty((len(chunks), values.shape[1]), dtype=np.float32)
        vectors[missing] = values
    else:
        vectors = np.empty((len(chunks), prior_vectors.shape[1]), dtype=np.float32)
    for row,chunk in enumerate(chunks):
        if chunk.id in known:
            vectors[row] = prior_vectors[known[chunk.id]]
    temporary = target.with_suffix(".tmp.npy")
    np.save(temporary, vectors)
    temporary.replace(target)
    if name != "bge":
        atomic_json(target.with_suffix(".ids.json"),[chunk.id for chunk in chunks])
    return target


if __name__ == "__main__":
    import argparse
    from .index import Index

    parser = argparse.ArgumentParser()
    parser.add_argument("embedding", choices=MODELS)
    args = parser.parse_args()
    index = Index.open()
    print(build_vectors(index.chunks, args.embedding))
