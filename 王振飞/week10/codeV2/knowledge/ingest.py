"""python -m knowledge.ingest：批量向量化、分段 FAISS、可恢复发布。"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import uuid

from config import index_root, model_roots
from knowledge.source import SOURCES, chunk_record, connect, iter_records

log = logging.getLogger(__name__)


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


def build(records, root: Path, model='bge-small', batch_size=32,
          chunk_size=400, overlap=60, embedder=None, sample_limit=0,
          shard_size=4096, resume=None, input_fingerprint=None):
    import faiss
    import numpy as np
    from knowledge.local_embedding import get_embedder

    if batch_size < 1 or shard_size < 1 or not 0 <= overlap < chunk_size:
        raise ValueError('batch_size/shard_size 必须为正数，且 0 <= overlap < chunk_size')
    root = Path(root)
    if resume and (not re.fullmatch(r'[0-9a-f]{32}', resume) or not input_fingerprint):
        raise ValueError('断点恢复需要合法的版本 UUID 和已校验的输入文件')
    generation = resume or uuid.uuid4().hex
    out = root / 'generations' / generation
    out.mkdir(parents=True, exist_ok=bool(resume))
    options = dict(model=model, chunk_size=chunk_size, overlap=overlap,
                   input_fingerprint=input_fingerprint, sample_limit=sample_limit)
    checkpoint = out / 'checkpoint.json'
    state = json.loads(checkpoint.read_text(encoding='utf-8')) if resume else {}
    if state and state['options'] != options:
        raise ValueError('恢复参数或输入哈希与断点不一致')
    total = state.get('chunks', 0)
    done_records = state.get('processed_records', 0)
    processed = 0
    counts = Counter(state.get('records', {}))
    shards = state.get('shards', [])
    dim = state.get('dim')
    if resume:
        offset = 0
        for shard in shards:
            if shard['offset'] != offset or not re.fullmatch(r'faiss-\d+\.npy', shard['file']):
                raise ValueError('恢复断点中的分段行号或路径不合法')
            with (out / shard['file']).open('rb') as binary:
                saved = faiss.deserialize_index(np.load(binary, allow_pickle=False))
            if saved.d != dim or saved.ntotal != shard['count']:
                raise ValueError('已提交的向量分段损坏，不能恢复')
            offset += saved.ntotal
            del saved
        if offset != total or (out / 'chunks.jsonl').stat().st_size < state['chunk_bytes']:
            raise ValueError('已提交的分片数量或原文长度损坏，不能恢复')
    index, pending = None, []
    embedder = embedder or get_embedder(model, extra_roots=model_roots(), batch_size=batch_size)
    log.info('构建版本 %s；已提交分片 %d；分段目标 %d', generation, total, shard_size)

    def flush(handle):
        nonlocal index, total, dim
        if not pending:
            return
        vectors = np.ascontiguousarray(embedder.embed_documents([c['search_text'] for c in pending]), dtype='float32')
        if vectors.ndim != 2 or vectors.shape[0] != len(pending) or not np.isfinite(vectors).all():
            raise ValueError('embedding 返回的数量、维度或数值不合法')
        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError('embedding 不能为零向量')
        faiss.normalize_L2(vectors)
        if dim is not None and dim != vectors.shape[1]:
            raise ValueError('embedding 维度在批次间变化')
        dim = vectors.shape[1]
        if index is None:
            index = faiss.IndexFlatIP(dim)
        index.add(vectors)
        for chunk in pending:
            handle.write((json.dumps(chunk, ensure_ascii=False) + '\n').encode('utf-8'))
        total += len(pending)
        pending.clear()

    def commit_shard(handle):
        nonlocal index
        if index is None:
            return
        name = f'faiss-{len(shards):05d}.npy'
        with (out / name).open('wb') as binary:
            np.save(binary, faiss.serialize_index(index), allow_pickle=False)
        shards.append(dict(file=name, offset=total-index.ntotal, count=index.ntotal))
        index = None
        handle.flush()
        os.fsync(handle.fileno())
        atomic_json(checkpoint, dict(options=options, chunks=total, dim=dim,
                    processed_records=processed, records=dict(counts), shards=shards,
                    chunk_bytes=handle.tell()))
        log.info('已持久化 %d 分片，%d 个 FAISS 分段', total, len(shards))

    chunks_path = out / 'chunks.jsonl'
    with chunks_path.open('r+b' if resume else 'wb') as handle:
        if resume:
            handle.truncate(state['chunk_bytes'])
            handle.seek(state['chunk_bytes'])
        for record in records:
            processed += 1
            if processed <= done_records:
                continue
            counts[record['table']] += 1
            for chunk in chunk_record(record, chunk_size, overlap):
                pending.append(chunk)
                if len(pending) >= batch_size:
                    flush(handle)
            if index is not None and index.ntotal >= shard_size:
                flush(handle)
                commit_shard(handle)
        flush(handle)
        commit_shard(handle)
    if processed < done_records:
        raise ValueError('输入文件比断点记录少，禁止发布')
    if not total:
        raise ValueError('没有可导入的知识文本，原索引保持不变')
    meta = dict(model=model, dim=dim, chunks=total, records=dict(counts),
                chunk_size=chunk_size, overlap=overlap, shards=shards,
                input_fingerprint=input_fingerprint,
                created_at=datetime.now(timezone.utc).isoformat(),
                database=os.getenv('TCM_DB_NAME', 'zyzydev'),
                sample=bool(sample_limit), limit_per_table=sample_limit,
                lexical='BM25 / jieba / SQLite postings', generation=generation)
    atomic_json(out / 'meta.json', meta)
    from knowledge.retrieve import Retriever
    retriever = Retriever(out)
    retriever._load_bm25()
    retriever.close()
    pointer = root / f'.CURRENT-{generation}'
    pointer.write_text(generation, encoding='ascii')
    os.replace(pointer, root / 'CURRENT')
    log.info('导入完成: %d 个分片 / %d 个分段 / %s', total, len(shards), generation)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables', nargs='+', choices=list(SOURCES), default=None)
    parser.add_argument('--model', choices=['qwen3', 'bge-small'], default='bge-small')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--chunk-size', type=int, default=400)
    parser.add_argument('--overlap', type=int, default=60)
    parser.add_argument('--shard-size', type=int, default=4096)
    parser.add_argument('--resume', help='从指定版本 UUID 的已提交分段恢复；仅限 --input')
    parser.add_argument('--limit-per-table', type=int, default=0, help='仅用于抽样验证，0=全量')
    parser.add_argument('--out', type=Path, default=index_root())
    parser.add_argument('--input', type=Path, help='读取 export.py 产生的 JSONL；不连接数据库')
    args = parser.parse_args()
    if args.limit_per_table < 0 or (args.resume and not args.input):
        parser.error('limit-per-table 不能小于 0；resume 必须与 input 一起使用')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    conn = None if args.input else connect()
    try:
        if args.input:
            manifest_path = args.input.with_suffix('.manifest.json')
            manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
            with args.input.open('rb') as binary:
                digest = hashlib.file_digest(binary, 'sha256').hexdigest()
            if manifest and digest != manifest['sha256']:
                raise ValueError('导出文件 SHA256 校验失败，请重新导出')
            with args.input.open(encoding='utf-8') as handle:
                build((json.loads(line) for line in handle if line.strip()), args.out,
                      args.model, args.batch_size, args.chunk_size, args.overlap,
                      sample_limit=manifest.get('limit_per_table', 0), shard_size=args.shard_size,
                      resume=args.resume, input_fingerprint=digest)
        else:
            build(iter_records(conn, args.tables, limit=args.limit_per_table), args.out,
                  args.model, args.batch_size, args.chunk_size, args.overlap,
                  sample_limit=args.limit_per_table, shard_size=args.shard_size)
    finally:
        if conn:
            conn.close()


if __name__ == '__main__':
    main()
