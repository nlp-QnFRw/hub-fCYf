"""只读读取白名单知识表；不导入用户、订单或日志表。"""
import html
import json
import os
import re
from html.parser import HTMLParser
from pathlib import Path

import pymysql

SOURCES = json.loads(Path(__file__).with_name('sources.json').read_text(encoding='utf-8'))


class TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.hidden += 1
        if tag in ('p', 'br', 'div', 'section', 'li', 'dd', 'dt', 'h4', 'h6'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.hidden = max(0, self.hidden - 1)
        if tag in ('p', 'div', 'section', 'li', 'dd', 'dt'):
            self.parts.append('\n')

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def clean_text(value):
    if value is None:
        return ''
    text = str(value).strip()
    if text.startswith(('[', '{')):
        try:
            obj = json.loads(text)
            text = '、'.join(str(v) for v in obj) if isinstance(obj, list) else json.dumps(obj, ensure_ascii=False)
        except ValueError:
            pass
    parser = TextParser()
    parser.feed(text)
    text = html.unescape(''.join(parser.parts))
    text = re.sub(r'\$[a-zA-Z]+\{([^{}]*)\}', r'\1', text)
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', text)
    text = re.sub(r'[^\S\n]+', ' ', text)
    return re.sub(r'\n\s*\n+', '\n', text).strip()


def connect():
    settings = dict(host=os.getenv('TCM_DB_HOST', '127.0.0.1'),
                    port=int(os.getenv('TCM_DB_PORT', '3306')),
                    user=os.getenv('TCM_DB_USER', 'root'),
                    database=os.getenv('TCM_DB_NAME', 'zyzydev'),
                    charset='utf8mb4', connect_timeout=5, read_timeout=120,
                    autocommit=False)
    # 仅未显式配置密码时尝试用户提供的两个本机密码。
    passwords = [os.environ['TCM_DB_PASSWORD']] if 'TCM_DB_PASSWORD' in os.environ else ['123456', 'root']
    for i, password in enumerate(passwords):
        try:
            conn = pymysql.connect(**settings, password=password)
            with conn.cursor() as cur:
                cur.execute('SET TRANSACTION READ ONLY')
                cur.execute('START TRANSACTION WITH CONSISTENT SNAPSHOT')
            return conn
        except pymysql.err.OperationalError as exc:
            if exc.args[0] != 1045 or i == len(passwords) - 1:
                raise


def iter_records(conn, tables=None, batch_size=500, limit=0):
    for table in (tables if tables is not None else SOURCES):
        if table not in SOURCES:
            raise ValueError(f'不在知识表白名单中: {table}')
        spec = SOURCES[table]
        with conn.cursor() as cur:
            cur.execute(f'SHOW COLUMNS FROM `{table}`')
            columns = {r[0] for r in cur.fetchall()}
        required = {'id', spec['title'], *spec['fields']}
        missing = required - columns
        if missing:
            raise ValueError(f'{table} 缺少配置字段: {sorted(missing)}')
        selected = ', '.join(f't.`{c}`' for c in sorted(required))
        conditions = ['t.is_del=0'] if 'is_del' in columns else []
        if 'audit_status' in columns:
            conditions.append('t.audit_status=1')
        join = ''
        if spec.get('book_join'):
            selected += ', b.title AS book_title, b.author AS book_author, t.book_id'
            join = ' JOIN sys_book b ON b.id=t.book_id'
            conditions += ['b.is_del=0', 'b.audit_status=1']
        sql = f'SELECT {selected} FROM `{table}` t{join}'
        if conditions:
            sql += ' WHERE ' + ' AND '.join(conditions)
        sql += ' ORDER BY t.id'
        if limit:
            sql += f' LIMIT {int(limit)}'
        with conn.cursor(pymysql.cursors.SSDictCursor) as cur:
            cur.execute(sql)
            while True:
                rows = cur.fetchmany(batch_size)
                if not rows:
                    break
                for row in rows:
                    title = clean_text(row[spec['title']]) or f'{table}/{row["id"]}'
                    fields = [(key, label, clean_text(row[key])) for key, label in spec['fields'].items()]
                    if not any(text for _, _, text in fields):
                        continue
                    yield dict(table=table, record_id=str(row['id']), title=title,
                               book_title=clean_text(row.get('book_title')),
                               book_id=str(row.get('book_id', '')),
                               author=clean_text(row.get('book_author')), fields=fields)


def chunk_record(record, chunk_size=400, overlap=60):
    if not 0 <= overlap < chunk_size:
        raise ValueError('需要 0 <= overlap < chunk_size')
    meta = {k: v for k, v in record.items() if k != 'fields'}
    seen = set()
    for field, label, text in record['fields']:
        if not text or text in seen:
            continue
        seen.add(text)
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                # 在后半段找句界，确保长文本既不会丢字符也不会停滞。
                boundaries = [text.rfind(p, start + chunk_size // 2, end) for p in '。！？；\n']
                boundary = max(boundaries)
                if boundary >= start + overlap:
                    end = boundary + 1
            content = text[start:end]
            yield {**meta, 'id': f'{record["table"]}:{record["record_id"]}:{field}:{start}',
                   'field': field, 'field_label': label, 'start': start, 'end': end,
                   'content': content,
                   'search_text': f'{record["book_title"]} {record["title"]} {label}\n{content}'}
            if end == len(text):
                break
            start = max(start + 1, end - overlap)
