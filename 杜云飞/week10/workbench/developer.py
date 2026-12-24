"""Document inspection and repeatable retrieval-only comparisons."""
import json
import time
from collections import Counter
from dataclasses import asdict
from statistics import mean

from . import figures, retrieval
from .documents import atomic_json, manual_path
from .index import ROOT, RUNTIME, device_for, read_manifest

REPORT = RUNTIME / "retrieval-benchmarks.json"


def health():
    queue = RUNTIME / "acquisition.json"
    return dict(Counter(item["status"] for item in json.loads(queue.read_text("utf-8")))) if queue.exists() else {}


def download_url(meta):
    url = meta.get("download_url") or meta.get("url") or ""
    if meta.get("filename"):
        registered = read_manifest().get(meta["filename"], {})
        url = registered.get("download_url") or registered.get("url") or url
    if url.startswith("https://www.inovance.com/filevault-ext/"):
        return url.replace("https://www.inovance.com/filevault-ext/", "https://newweb.inovance.com/owfile/", 1)
    return url


def library(index, search=""):
    counts = Counter(chunk.filename for chunk in index.chunks)
    images = Counter(item["filename"] for item in figures.catalog().values())
    rows = []
    for name,meta in read_manifest().items():
        if not name.endswith(".pdf") or not manual_path(name).is_file():
            continue
        if search.lower() not in f"{name} {meta['title']}".lower():
            continue
        rows.append({"filename":name, "title":meta["title"], "size":manual_path(name).stat().st_size,
                     "chunks":counts[name], "figures":images[name], "download":download_url(meta)})
    return sorted(rows,key=lambda row: row["title"])


def detail(index, filename, offset=0, page=None):
    meta = read_manifest().get(filename)
    if meta is None or not filename.endswith(".pdf") or not manual_path(filename).is_file():
        return None
    chunks = [asdict(chunk) for chunk in index.chunks if chunk.filename==filename and (page is None or chunk.page==page)]
    chunks.sort(key=lambda row: row["page"] or 0)
    images = [{key:value for key,value in item.items() if key not in {"path","signature"}} |
              {"image_url":f"/api/figures/{item['id']}.png","download":download_url(meta)}
              for item in figures.catalog().values() if item["filename"]==filename and
              (page is None or item["page"]==page)]
    return {"title":meta["title"], "download":download_url(meta), "total":len(chunks),
            "chunks":chunks[offset:offset+20], "figures":images[:12]}


def benchmark_history():
    return json.loads(REPORT.read_text("utf-8")) if REPORT.exists() else []


def benchmark(index, requested):
    retrieval.can_use(index,requested)
    cases = [item for item in json.loads((ROOT / "data/agent_eval.json").read_text("utf-8")) if item.get("gold")]
    cases += json.loads((ROOT / "data/retrieval_eval.json").read_text("utf-8"))
    configurations = [retrieval.Retrieval(strategy="bm25")]
    for name in retrieval.MODELS:
        if index.has_vector(name):
            configurations.extend(retrieval.Retrieval(strategy=strategy,embedding=name) for strategy in ("vector","hybrid"))
    if retrieval.reranker() and index.has_vector(requested.embedding):
        configurations.append(retrieval.Retrieval(strategy="hybrid",embedding=requested.embedding,rerank=True))
    if requested not in configurations and (requested.strategy != "bm25" or requested.rerank):
        configurations.append(requested)
    results = []
    # Warm up each model before timing. All strategies see the same questions and page labels.
    for config in configurations:
        retrieval.can_use(index,config)
        if config.strategy != "bm25":
            next(iter(retrieval.encoder(config.embedding).query_embed("文档检索")))
        if config.rerank:
            next(iter(retrieval.cross_encoder().rerank("文档", ["检索"])))
        rows = []
        for case in cases:
            query = case["question"]
            model = case["model"]
            device = device_for(model)
            chunks,trace = index.retrieve(query,"customer","chat",{device} if device else set(),[model],
                                          config=config)
            matches = [n for n,chunk in enumerate(chunks,1)
                       if chunk.filename == case["gold"] and chunk.page in case["pages"]]
            first = matches[0] if matches else None
            rows.append({"id":case["id"],"query":query,"rank":first,"ms":trace["retrieval_ms"],
                         "gold":case["gold"],"pages":case["pages"],
                         "top":[{"title":chunk.title,"page":chunk.page} for chunk in chunks[:5]]})
        latency = sorted(row["ms"] for row in rows)
        results.append({"config":config.model_dump(),"hit5":mean(bool(row["rank"] and row["rank"]<=5) for row in rows),
                        "mrr":mean(1/row["rank"] if row["rank"] and row["rank"]<=5 else 0 for row in rows),
                        "p50_ms":latency[len(latency)//2],"p95_ms":latency[int(.95*(len(latency)-1)+.999)],
                        "cases":rows})
    report = {"time":time.time(), "chunks":len(index.chunks), "cases":len(cases), "results":results,
              "reranker":retrieval.reranker()[0] if retrieval.reranker() else ""}
    atomic_json(REPORT,[report,*benchmark_history()][:8])
    return report
