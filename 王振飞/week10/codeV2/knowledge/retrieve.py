"""FAISS 余弦检索、中文 BM25 和 RRF 融合；BM25 模式不加载模型。"""
from collections import defaultdict
import json
from pathlib import Path
import re
import threading
import time

from config import index_root, model_roots
from knowledge.lexical import LexicalIndex, tokenize


class Retriever:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.meta = json.loads((self.directory / 'meta.json').read_text(encoding='utf-8'))
        self.chunks = LexicalIndex(self.directory, self.meta['chunks'])
        self.bm25 = self.tokens = self.index = self.embedder = None
        self.lock = threading.RLock()

    def _load_bm25(self):
        if self.bm25 is None:
            self.bm25 = self.chunks

    def _load_vector(self):
        if self.embedder is None:
            from knowledge.local_embedding import get_embedder
            self.embedder = get_embedder(self.meta['model'], extra_roots=model_roots())

    def _search_vector(self, q, candidate_k):
        import faiss
        import numpy as np
        shards = self.meta.get('shards') or [dict(file='faiss.npy', offset=0, count=len(self.chunks))]
        offset, candidates = 0, []
        for shard in shards:
            if shard['offset'] != offset:
                raise ValueError('向量分段行号不连续')
            path = self.directory / shard['file']
            if path.parent != self.directory or not re.fullmatch(r'faiss(?:-\d+)?\.npy', shard['file']):
                raise ValueError('向量分段路径不合法')
            # 单次仅加载一个小分段，扫描合并等价于全量 FlatIP 精确 Top K。
            with path.open('rb') as handle:
                index = faiss.deserialize_index(np.load(handle, allow_pickle=False))
            if index.ntotal != shard['count'] or index.d != self.meta['dim']:
                raise ValueError('向量分段与元数据不一致')
            scores, ids = index.search(q, min(candidate_k, index.ntotal))
            candidates.extend((int(i) + offset, float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0)
            offset += index.ntotal
            del index
        if offset != len(self.chunks):
            raise ValueError('向量分段总数与分片数量不一致')
        return sorted(candidates, key=lambda item: (-item[1], item[0]))[:candidate_k]

    def search(self, query, mode='hybrid', top_k=5, candidate_k=40,
               vector_weight=0.5, min_vector_score=0.35, return_debug=False):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query 必须为非空字符串')
        if mode not in ('vector', 'bm25', 'hybrid'):
            raise ValueError('mode 必须是 vector、bm25 或 hybrid')
        if type(top_k) is not int or not 1 <= top_k <= 10:
            raise ValueError('top_k 必须为 1~10 的整数')
        if not 0 <= vector_weight <= 1 or not -1 <= min_vector_score <= 1:
            raise ValueError('vector_weight 需在 [0,1]，min_vector_score 需在 [-1,1]')
        candidate_k = max(top_k, candidate_k)
        debug = dict(mode=mode, candidate_k=candidate_k, vector_weight=vector_weight,
                     min_vector_score=min_vector_score, generation=self.meta['generation'],
                     model=self.meta['model'], indexed_chunks=len(self.chunks), stages=[])
        with self.lock:
            vector, lexical = [], []
            if mode in ('vector', 'hybrid') and (mode == 'vector' or vector_weight > 0):
                started = time.perf_counter()
                import faiss
                import numpy as np
                self._load_vector()
                q = np.ascontiguousarray(self.embedder.embed_query(query), dtype='float32')
                faiss.normalize_L2(q)
                debug['stages'].append(dict(name='查询向量编码（含首次模型加载）',
                                            latency_ms=int((time.perf_counter()-started)*1000), dim=int(q.shape[1])))
                started = time.perf_counter()
                vector = [(i, s) for i, s in self._search_vector(q, candidate_k) if s >= min_vector_score]
                debug['stages'].append(dict(name='FAISS 分段扫描与全局 Top K', latency_ms=int((time.perf_counter()-started)*1000), candidates=len(vector)))
            if mode in ('bm25', 'hybrid') and (mode == 'bm25' or vector_weight < 1):
                started = time.perf_counter()
                self._load_bm25()
                words = set(tokenize(query))
                entities = self.bm25.entities(query)
                lexical = self.bm25.search(words, candidate_k, entities)
                debug['matched_entities'] = entities
                debug['entity_boost'] = 2.0
                debug['query_tokens'] = sorted(words)
                debug['stages'].append(dict(name='中文分词与 BM25 召回', latency_ms=int((time.perf_counter()-started)*1000), candidates=len(lexical)))
            started = time.perf_counter()
            if mode == 'hybrid':
                fused = defaultdict(float)
                for weight, hits in ((vector_weight, vector), (1 - vector_weight, lexical)):
                    for rank, (i, _) in enumerate(hits, 1):
                        fused[i] += weight / (60 + rank)
                ranked = sorted(fused.items(), key=lambda x: (-x[1], x[0]))
            else:
                ranked = vector if mode == 'vector' else lexical
            vs, bs = dict(vector), dict(lexical)
            candidate_meta = {i: self.chunks[i] for i in (set(vs) | set(bs))}
            debug['vector_candidates'] = [dict(rank=rank, id=candidate_meta[i]['id'],
                                               title=candidate_meta[i]['title'], score=score)
                                           for rank, (i, score) in enumerate(vector, 1)]
            debug['bm25_candidates'] = [dict(rank=rank, id=candidate_meta[i]['id'],
                                             title=candidate_meta[i]['title'], score=score)
                                         for rank, (i, score) in enumerate(lexical, 1)]
            hits = []
            for rank, (i, score) in enumerate(ranked[:top_k], 1):
                chunk = candidate_meta[i]
                hits.append({**chunk, 'rank': rank, 'score': score,
                    'vector_score': vs.get(i), 'bm25_score': bs.get(i),
                    'source': f'{self.meta["database"]}.{chunk["table"]} / id={chunk["record_id"]} / {chunk["field"]} / {chunk["start"]}:{chunk["end"]}'})
            debug['stages'].append(dict(name='RRF 融合与截取' if mode == 'hybrid' else '排序与截取',
                                        latency_ms=int((time.perf_counter()-started)*1000), returned=len(hits)))
            return (hits, debug) if return_debug else hits

    def close(self):
        self.chunks.close()


_CACHE = None
_CACHE_KEY = None
_LOCK = threading.Lock()


def get_retriever():
    global _CACHE, _CACHE_KEY
    root = index_root()
    try:
        generation = (root / 'CURRENT').read_text(encoding='ascii').strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError('尚未导入中医知识，请运行 python -m knowledge.ingest') from exc
    if not re.fullmatch(r'[0-9a-f]{32}', generation):
        raise ValueError('CURRENT 索引版本指针不合法')
    key = (str(root.resolve()), generation)
    with _LOCK:
        if _CACHE_KEY != key:
            _CACHE = Retriever(root / 'generations' / generation)
            _CACHE_KEY = key
        return _CACHE
