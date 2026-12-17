"""磁盘倒排 BM25：全量分片不驻留 Python 对象，查询只访问命中词项。"""
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import uuid
from contextlib import nullcontext, closing

# 去除问句虚词，保留功效、主治等有领域意义的标签。
STOPWORDS = frozenset('的 了 呢 吗 啊 是 有 和 与 及 或 在 对 请 请问 什么 怎么 如何 哪些 一个 一种 这个 那个 吗'.split())


def tokenize(text):
    import jieba
    return [t.lower() for t in jieba.lcut(text)
            if t not in STOPWORDS and re.search(r'[\w\u4e00-\u9fff]', t)]


def ensure_index(directory, expected, chunk_lines=None):
    directory = Path(directory)
    destination = directory / 'lexical.sqlite3'
    if destination.exists():
        return destination
    temp = directory / f'lexical-{uuid.uuid4().hex}.partial'
    conn = sqlite3.connect(temp)
    try:
        conn.executescript('''
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            PRAGMA cache_size=-16000;
            CREATE TABLE docs (id INTEGER PRIMARY KEY, data TEXT NOT NULL, dl INTEGER NOT NULL);
            CREATE TABLE postings (term TEXT NOT NULL, doc INTEGER NOT NULL, tf INTEGER NOT NULL);
            CREATE TABLE meta (key TEXT PRIMARY KEY, value REAL NOT NULL);
        ''')
        count, length = 0, 0
        pending_docs, pending_postings = [], []
        with ((directory / 'chunks.jsonl').open(encoding='utf-8') if chunk_lines is None else nullcontext(chunk_lines)) as handle:
            for line in handle:
                chunk = json.loads(line)
                terms = Counter(tokenize(chunk['search_text']))
                dl = sum(terms.values())
                pending_docs.append((count, line.strip(), dl))
                pending_postings.extend((term, count, tf) for term, tf in terms.items())
                count += 1
                length += dl
                if len(pending_postings) >= 20000:
                    conn.executemany('INSERT INTO docs VALUES (?,?,?)', pending_docs)
                    conn.executemany('INSERT INTO postings VALUES (?,?,?)', pending_postings)
                    pending_docs.clear()
                    pending_postings.clear()
        conn.executemany('INSERT INTO docs VALUES (?,?,?)', pending_docs)
        conn.executemany('INSERT INTO postings VALUES (?,?,?)', pending_postings)
        if count != expected:
            raise ValueError('分片数量与索引元数据不一致，请重建索引')
        conn.execute('CREATE INDEX term_lookup ON postings(term,doc,tf)')
        conn.execute('CREATE TABLE terms AS SELECT term, COUNT(*) AS df FROM postings GROUP BY term')
        conn.execute('CREATE UNIQUE INDEX term_name ON terms(term)')
        conn.executemany('INSERT INTO meta VALUES (?,?)', [('count', count), ('avgdl', length / max(count, 1))])
        conn.commit()
    finally:
        conn.close()
    os.replace(temp, destination)
    return destination


def ensure_entities(path):
    # 兼容已经生成的倒排库，只增加本地派生索引，不修改来源记录。
    with closing(sqlite3.connect(path)) as db:
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='entity_docs'").fetchone():
            return
        db.execute('BEGIN IMMEDIATE')
        db.execute('PRAGMA cache_size=-8000')
        db.execute('''CREATE TABLE entity_docs AS
            SELECT json_extract(data,'$.title') AS title,id AS doc FROM docs
            WHERE json_extract(data,'$.table') IN
            ('sys_herb','sys_prescription','sys_dictionary','sys_typhoid_prescription',
             'sys_typhoid_medicine','sys_foods','sys_medicineddiets','sys_medicines')''')
        db.execute('CREATE UNIQUE INDEX entity_title_doc ON entity_docs(title,doc)')
        db.commit()


class LexicalIndex:
    def __init__(self, directory, expected):
        path = ensure_index(directory, expected)
        ensure_entities(path)
        self.db = sqlite3.connect(f'{path.resolve().as_uri()}?mode=ro', uri=True, check_same_thread=False)
        self.db.execute('PRAGMA cache_size=-8000')
        stats = dict(self.db.execute('SELECT key,value FROM meta'))
        self.count, self.avgdl = int(stats['count']), max(stats['avgdl'], 1)
        if self.count != expected:
            raise ValueError('倒排索引与分片数量不一致')

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        row = self.db.execute('SELECT data FROM docs WHERE id=?', (i,)).fetchone()
        if row is None:
            raise IndexError(i)
        return json.loads(row[0])

    def entities(self, query):
        text = re.sub(r'\s+', '', query)
        # 查询最长2000字时避免超过SQLite占位符限制；只匹配问句前100字的实体。
        if len(text) > 100:
            return self.entities(text[:100])
        substrings = sorted({text[start:end] for start in range(len(text))
                             for end in range(start + 2, min(len(text), start + 30) + 1)})
        if not substrings:
            return []
        rows = self.db.execute('SELECT DISTINCT title FROM entity_docs WHERE title IN (' +
                               ','.join('?' for _ in substrings) + ')', substrings)
        generic = {'功效','主治','组成','用法','中医','中药','方剂','作用','注意','归经','原文'}
        matches = sorted((r[0] for r in rows if r[0] not in generic), key=lambda t: (-len(t), t))
        selected, covered = [], []
        for title in matches:
            spans = [(m.start(), m.start()+len(title)) for m in re.finditer('(?='+re.escape(title)+')', text)]
            if any(not any(left <= start and end <= right for left, right in covered) for start, end in spans):
                selected.append(title)
                covered.extend(spans)
        return selected

    def search(self, words, top_k, entities=None):
        # 与 Lucene 一样使用非负 IDF 的 BM25，避免高频词负分。
        words = sorted(set(words))[:64]
        if not words:
            return []
        placeholders = ','.join('?' for _ in words)
        dfs = self.db.execute(f'SELECT term,df FROM terms WHERE term IN ({placeholders})', words).fetchall()
        if not dfs:
            return []
        values, params = [], []
        for term, df in dfs:
            values.append('(?,?)')
            params.extend([term, math.log(1 + (self.count - df + 0.5) / (df + 0.5))])
        entity_cte, entity_join, boost = '', '', ''
        if entities:
            entity_cte = ', exact_entities AS (SELECT doc FROM entity_docs WHERE title IN (' + ','.join('?' for _ in entities) + '))'
            entity_join = ' LEFT JOIN exact_entities e ON e.doc=p.doc'
            boost = ' * MAX(CASE WHEN e.doc IS NOT NULL THEN 2.0 ELSE 1.0 END)'
        query = f'''WITH query_terms(term,idf) AS (VALUES {','.join(values)}){entity_cte}
            SELECT p.doc, SUM(q.idf * p.tf * 2.5 /
                (p.tf + 1.5 * (0.25 + 0.75 * d.dl / ?))){boost} AS score
            FROM query_terms q JOIN postings p ON p.term=q.term
            JOIN docs d ON d.id=p.doc {entity_join}
            GROUP BY p.doc ORDER BY score DESC,p.doc ASC LIMIT ?'''
        return [(int(i), float(score)) for i, score in self.db.execute(query, [*params, *(entities or []), self.avgdl, top_k])]

    def close(self):
        self.db.close()
