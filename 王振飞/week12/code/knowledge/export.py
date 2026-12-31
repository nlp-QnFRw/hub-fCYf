"""可复现的只读知识导出：清洗后的记录 JSONL + 统计与 SHA256 清单。"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from config import ROOT
from knowledge.source import SOURCES, connect, iter_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'data/exports/knowledge.jsonl')
    parser.add_argument('--tables', nargs='+', choices=list(SOURCES))
    parser.add_argument('--limit-per-table', type=int, default=0)
    args = parser.parse_args()
    if args.limit_per_table < 0:
        parser.error('limit-per-table 不能小于0')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix('.jsonl.partial')
    conn = connect()
    counts, digest = Counter(), hashlib.sha256()
    try:
        with temp.open('wb') as handle:
            for record in iter_records(conn, args.tables, limit=args.limit_per_table):
                data = (json.dumps(record, ensure_ascii=False) + '\n').encode('utf-8')
                handle.write(data)
                digest.update(data)
                counts[record['table']] += 1
        os.replace(temp, args.out)
    finally:
        conn.close()
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), records=dict(counts),
                    total=sum(counts.values()), sha256=digest.hexdigest(),
                    sample=bool(args.limit_per_table), limit_per_table=args.limit_per_table,
                    database=os.getenv('TCM_DB_NAME', 'zyzydev'),
                    sources=SOURCES)
    args.out.with_suffix('.manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
