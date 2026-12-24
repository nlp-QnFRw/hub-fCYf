import hashlib
import json
import math
import os
import re
from time import perf_counter
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import jieba
import numpy as np
import pymupdf
from . import retrieval

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
FEW_WORDS = {"什么", "如何", "怎么", "请问", "哪些", "一下", "一个", "是否", "可以"}
ALARM_TOKEN = re.compile(r"(?<![a-z0-9])er?\.?\s*(\d{3})\s*[.．]\s*(\d)(?!\d)")


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    source: str
    filename: str
    page: int | None
    section: str
    device: str
    content: str
    url: str = ""


def tokens(text):
    lower = text.lower()
    words = jieba.lcut_for_search(lower)
    literals = [f"e{code}.{subcode}" for code,subcode in ALARM_TOKEN.findall(lower)]
    return [word for word in words if word not in FEW_WORDS and re.fullmatch(r"[\w-]{2,}", word)] + literals


def device_for(text):
    groups = {"servo": r"伺服|SV6\d\d|IS6\d\d|EtherCAT机型|660系列",
              "inverter": r"变频器|MD[235]\d\d", "plc": r"\bPLC\b|AutoShop|AM[46]00|H[35]U",
              "hmi": r"人机界面|IT7000", "io": r"远程\s*I/O|GL[12]0"}
    return next((key for key, pattern in groups.items() if re.search(pattern, text, re.I)), "")


def paragraphs(text, limit=520):
    pieces = re.split(r"(?<=[。！？；])|\n+", text)
    buffer = ""
    for piece in (part.strip() for part in pieces if part.strip()):
        while len(piece) > limit:
            if buffer:
                yield buffer
                buffer = ""
            yield piece[:limit]
            piece = piece[limit:]
        if buffer and len(buffer) + len(piece) > limit:
            yield buffer
            buffer = ""
        buffer = f"{buffer}\n{piece}".strip()
    if buffer:
        yield buffer


def parse_pdf(path, diagnostics):
    with pymupdf.open(path) as document:
        for page in document:
            text = page.get_text(sort=True)
            if len(text.strip()) < 40:
                diagnostics["thin_pages"] += 1
            candidates = [line.strip() for line in text.splitlines()[:8] if 6 <= len(line.strip()) <= 48]
            heading = candidates[0] if candidates else f"第 {page.number + 1} 页"
            yield page.number + 1, heading, text
            # Table extraction uses the ruling lines. Scanned tables stay with the OCR queue.
            if len(text) < 40 or len(text) > 8500:
                continue
            paths = [path for path in page.get_drawings() if path["type"] in {"s", "fs"}]
            line_count = sum(len(path["items"]) for path in paths)
            if not 8 <= line_count <= 160:
                continue
            for table in page.find_tables(strategy="lines_strict", paths=paths).tables:
                rows = [[" ".join(str(cell or "").split()) for cell in row] for row in table.extract()]
                if len(rows) < 3 or len(rows[0]) < 2:
                    continue
                for start in range(1, len(rows), 6):
                    header = "列名：" + " | ".join(rows[0])
                    entries = [" | ".join(row) for row in rows[start:start + 6]]
                    yield page.number + 1, f"{heading} · 表格", "\n".join([header, *entries])


def parse_text(path):
    section = path.stem
    buffer = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.startswith("#"):
            if buffer:
                yield None, section, "\n".join(buffer)
            section = line.lstrip("# ").strip()
            buffer.clear()
        else:
            buffer.append(line)
    if buffer:
        yield None, section, "\n".join(buffer)


def read_manifest():
    path = RUNTIME / "sources.json"
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def corpus():
    manifest = read_manifest()
    renamed = {meta.get("original_filename") for name,meta in manifest.items()
               if meta.get("original_filename") and name != meta["original_filename"]}
    diagnostics = {"files": 0, "duplicates": 0, "thin_pages": 0, "errors": []}
    chunks = []
    seen_files = set()
    seen_blocks = set()
    previous = defaultdict(list)
    snapshot = RUNTIME / "index.json"
    indexed_ns = snapshot.stat().st_mtime_ns if snapshot.exists() else 0
    if indexed_ns:
        old = json.loads(snapshot.read_text("utf-8"))
        for chunk in old["chunks"]:
            previous[(chunk["source"],chunk["filename"])].append(chunk)
    folders = [(ROOT / "汇川官方文档", "official"), (RUNTIME / "public", "official"),
               (ROOT / "data" / "learning" / "notes", "learning"),
               (ROOT / "data" / "learning" / "textbooks", "textbook"), (ROOT / "资料", "local")]
    for directory, source in folders:
        for path in sorted(directory.rglob("*")):
            if path.suffix.lower() not in {".pdf", ".md", ".txt"}:
                continue
            if source == "textbook" and path.suffix.lower() != ".pdf":
                continue
            if directory == RUNTIME / "public" and path.parent == directory and path.name in renamed:
                continue
            if re.search(r"(?:\bEN\b|English|英文版|全英文)", path.stem, re.I):
                continue
            with path.open("rb") as stream:
                file_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            if (source, file_hash) in seen_files:
                diagnostics["duplicates"] += 1
                continue
            seen_files.add((source, file_hash))
            meta = manifest.get(path.name, {})
            title = meta.get("title", path.stem)
            device = meta.get("device", device_for(title))
            cached = previous.get((source,path.name), [])
            if (cached and path.stat().st_mtime_ns <= indexed_ns and cached[0]["title"] == title
                    and cached[0]["url"] == meta.get("url","")):
                for row in cached:
                    digest = hashlib.sha256(re.sub(r"\s+", "", row["content"]).encode()).hexdigest()
                    key = (source, device, digest)
                    if key not in seen_blocks:
                        seen_blocks.add(key)
                        chunks.append(Chunk(**row))
                diagnostics["files"] += 1
                diagnostics["reused_files"] = diagnostics.get("reused_files",0)+1
                continue
            try:
                sections = parse_pdf(path, diagnostics) if path.suffix.lower() == ".pdf" else parse_text(path)
                for page, heading, body in sections:
                    for part in paragraphs(body):
                        compact = re.sub(r"\s+", "", part)
                        if len(compact) < 30 or len(re.findall(r"[\u3400-\u9fff]", compact)) < 8:
                            continue
                        digest = hashlib.sha256(compact.encode()).hexdigest()
                        key = (source, device, digest)
                        if key in seen_blocks:
                            continue
                        seen_blocks.add(key)
                        identity = hashlib.sha256(f"{file_hash}:{page}:{digest}".encode()).hexdigest()[:18]
                        chunks.append(Chunk(identity, title, source, path.name, page, heading,
                                            device, part, meta.get("url", "")))
                diagnostics["files"] += 1
            except (RuntimeError, ValueError, OSError) as exc:
                diagnostics["errors"].append(f"{path.name} · {type(exc).__name__}")
    return chunks, diagnostics


class Index:
    def __init__(self, chunks, diagnostics, vectors=None):
        self.chunks = chunks
        self.diagnostics = diagnostics
        self.vectors = vectors
        self.matrices = {"bge":vectors} if vectors is not None else {}
        self.postings = defaultdict(list)
        self.lengths = []
        for row, chunk in enumerate(chunks):
            words = tokens(f"{chunk.title} {chunk.section} {chunk.content}")
            self.lengths.append(len(words))
            for word, count in Counter(words).items():
                self.postings[word].append((row, count))
        self.average = sum(self.lengths) / max(1, len(chunks)) or 1

    @classmethod
    def open(cls):
        payload = json.loads((RUNTIME / "index.json").read_text("utf-8"))
        vector_file = RUNTIME / payload.get("vectors", "_no_vectors")
        vectors = np.load(vector_file) if vector_file.is_file() else None
        return cls([Chunk(**item) for item in payload["chunks"]], payload["diagnostics"], vectors)

    def has_vector(self, name):
        return name in self.matrices or retrieval.vector_file(self.chunks,name).exists()

    def matrix(self, name):
        if name not in self.matrices and self.has_vector(name):
            self.matrices[name] = np.load(retrieval.vector_file(self.chunks,name), mmap_mode="r")
        return self.matrices.get(name)

    def retrieve(self, query, role, mode, devices, models=(), families=(), broad=False, sources=None, config=None):
        config = config or retrieval.settings()
        begin = perf_counter()
        if isinstance(devices, str):
            devices = {devices} if devices else set()
        eligible = {row for row, chunk in enumerate(self.chunks)
                    if (role == "engineer" or chunk.source != "local")
                    and (mode == "learn" or chunk.source not in {"learning","textbook"})
                    and (sources is None or chunk.source in sources)
                    and (not devices or "" in devices or chunk.device in {"", *devices})}
        scores = defaultdict(float)
        for word in (set(tokens(query)) if config.strategy != "vector" else ()):
            postings = [(row, count) for row, count in self.postings[word] if row in eligible]
            idf = math.log1p((len(eligible) - len(postings) + 0.5) / (len(postings) + 0.5))
            for row, count in postings:
                norm = 1.2 * (0.25 + 0.75 * self.lengths[row] / self.average)
                scores[row] += idf * (count * 2.2) / (count + norm)
        model_patterns = [re.compile(rf"(?<![A-Z0-9]){re.escape(model)}(?![A-Z0-9-])", re.I) for model in models]
        exact_documents = {row for row in eligible if any(pattern.search(self.chunks[row].title) for pattern in model_patterns)}
        pool_size = 55 if broad else 18
        keyword = sorted(scores, key=lambda row: (-(scores[row] * (1.3 if row in exact_documents else 1)), row))[:pool_size]
        semantic = []
        similarity = {}
        vectors = self.matrix(config.embedding) if config.strategy != "bm25" else None
        if vectors is not None and eligible:
            vector = next(iter(retrieval.encoder(config.embedding).query_embed(query)))
            similarity = dict(enumerate(vectors @ vector))
            semantic = sorted(eligible, key=lambda row: (-similarity[row], row))[:pool_size]

        merged = defaultdict(float)
        for ranked, weight in [(keyword, 1.1), (semantic, 1.0)]:
            for rank, row in enumerate(ranked, 1):
                merged[row] += weight / (30 + rank)
                if self.chunks[row].device and self.chunks[row].device in devices:
                    merged[row] += 0.005
        for row in merged:
            chunk = self.chunks[row]
            text = f"{chunk.title} {chunk.section} {chunk.content}"
            if any(pattern.search(text) for pattern in model_patterns):
                merged[row] += 0.032
            elif any(family.upper() in text.upper() for family in families):
                merged[row] += 0.012
        ranking = sorted(merged, key=lambda row: (-merged[row], row))
        initial = ranking[:16]
        reranked = []
        if config.rerank and initial:
            texts = [f"{self.chunks[row].title}\n{self.chunks[row].section}\n{self.chunks[row].content}"
                     for row in initial]
            logits = dict(zip(initial,retrieval.cross_encoder().rerank(query,texts,batch_size=8)))
            reranked = sorted(initial,key=lambda row: -float(logits[row]))
            ranking = reranked + ranking[len(initial):]
        per_file = Counter()
        picked = []
        for row in ranking:
            chunk = self.chunks[row]
            if per_file[chunk.filename] < (18 if broad else 2):
                picked.append(chunk)
                per_file[chunk.filename] += 1
            if len(picked) >= (42 if broad else 7):
                break
        overview = lambda row, score: {"title": self.chunks[row].title, "page": self.chunks[row].page,
                                        "score": round(float(score), 3), "source": self.chunks[row].source}
        return picked, {
            "eligible": len(eligible),
            "keyword": [overview(row, scores[row]) for row in keyword[:5]],
            "semantic": [overview(row, similarity[row]) for row in semantic[:5]],
            "semantic_enabled": vectors is not None, "config":config.model_dump(),
            "rerank": [overview(row,logits[row]) for row in reranked[:5]],
            "retrieval_ms":round((perf_counter()-begin)*1000,1),
        }


def build(lexical_only=False):
    from .figures import scan

    RUNTIME.mkdir(exist_ok=True)
    chunks, diagnostics = corpus()
    payload = {"chunks": [asdict(chunk) for chunk in chunks], "diagnostics": diagnostics}
    if chunks and not lexical_only:
        payload["vectors"] = retrieval.build_vectors(chunks,"bge").name
    temporary = RUNTIME / "index.tmp"
    temporary.write_text(json.dumps(payload, ensure_ascii=False), "utf-8")
    os.replace(temporary, RUNTIME / "index.json")
    illustrations = scan()
    return {"chunks": len(chunks), "figures":len(illustrations), "semantic": "vectors" in payload, **diagnostics}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build(args.lexical_only), ensure_ascii=False))
