"""会话级记忆。只摘录成功问答，不把历史检索或旧引用当成本轮证据。"""
import json
import re
import sqlite3
import time
import zlib
from contextlib import closing

from config import ROOT

DB = ROOT / 'data' / 'private' / 'sessions.sqlite3'
RECENT = 3
OLD_LIMIT = 1600
TOOL_LIMIT = 24000


def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(DB, timeout=10)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS sessions(
            owner TEXT, id TEXT, title TEXT NOT NULL, updated INTEGER NOT NULL,
            note TEXT NOT NULL DEFAULT '', PRIMARY KEY(owner,id));
        CREATE TABLE IF NOT EXISTS turns(
            id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT, session TEXT,
            question TEXT NOT NULL, answer TEXT NOT NULL, ok INTEGER, direct INTEGER,
            created INTEGER, trace BLOB NOT NULL,
            FOREIGN KEY(owner,session) REFERENCES sessions(owner,id) ON DELETE CASCADE);
        CREATE INDEX IF NOT EXISTS turn_lookup ON turns(owner,session,id);
    """)
    return db


def save(owner, sid, question, direct, events):
    result = events[-1]['result']
    stamp = time.time_ns() // 1000000
    packed = zlib.compress(json.dumps(events, ensure_ascii=False).encode(), level=3)
    with closing(connect()) as db, db:
        db.execute("""INSERT INTO sessions(owner,id,title,updated) VALUES(?,?,?,?)
            ON CONFLICT(owner,id) DO UPDATE SET updated=excluded.updated""",
                   (owner, sid, question[:80], stamp))
        return db.execute("""INSERT INTO turns(owner,session,question,answer,ok,direct,created,trace)
            VALUES(?,?,?,?,?,?,?,?)""", (owner, sid, question, result['answer'] if not direct else '',
                                         result['ok'], direct, stamp, packed)).lastrowid


def sessions(owner):
    with closing(connect()) as db:
        return [dict(r) for r in db.execute("""SELECT s.id,s.title,s.updated,count(t.id) AS turns
            FROM sessions s JOIN turns t ON s.owner=t.owner AND s.id=t.session
            WHERE s.owner=? GROUP BY s.id ORDER BY s.updated DESC""", (owner,))]


def transcript(owner, sid):
    with closing(connect()) as db:
        session = db.execute('SELECT note FROM sessions WHERE owner=? AND id=?', (owner, sid)).fetchone()
        if session is None:
            return None
        rows = db.execute("""SELECT id,question,ok,direct,created FROM turns
            WHERE owner=? AND session=? ORDER BY id""", (owner, sid))
        return dict(note=session['note'], turns=[dict(r) for r in rows])


def replay(owner, sid, turn):
    with closing(connect()) as db:
        row = db.execute('SELECT direct,trace FROM turns WHERE owner=? AND session=? AND id=?',
                         (owner, sid, turn)).fetchone()
        if row:
            return bool(row['direct']), json.loads(zlib.decompress(row['trace']))


def edit(owner, sid, note):
    with closing(connect()) as db, db:
        if note is None:
            return db.execute('DELETE FROM sessions WHERE owner=? AND id=?', (owner, sid)).rowcount
        return db.execute('UPDATE sessions SET note=? WHERE owner=? AND id=?', (note, owner, sid)).rowcount


def excerpt(text, limit):
    text = re.sub(r'\[\d+\]', '', text)
    text = ' '.join(text.split())
    if len(text) <= limit:
        return text
    return text[:limit * 3 // 4] + '…' + text[-(limit // 4 - 1):]


def terms(text):
    words = re.findall(r'[\w]+', text.lower())
    return {word[i:i+2] for word in words for i in range(len(word)-1)}


def recall(owner, sid, question):
    """新近对话优先，较早问答按问题相关性和时间选取，大小不随会话长度增长。"""
    with closing(connect()) as db:
        session = db.execute('SELECT note FROM sessions WHERE owner=? AND id=?', (owner, sid)).fetchone()
        if session is None:
            return None
        rows = db.execute("""SELECT id,question,answer FROM turns WHERE owner=? AND session=?
            AND ok=1 AND direct=0 ORDER BY id DESC""", (owner, sid))
        recent, older = [], []
        keys = terms(question)
        total = count = 0
        for row in rows:
            count += 1
            q, a = row['question'], row['answer']
            total += len(q) + len(a)
            if count <= RECENT:
                recent.append((excerpt(q, 480), excerpt(a, 1120)))
            else:
                score = len(keys & terms(q))
                older.append((score, row['id'], excerpt(q, 120), excerpt(a, 180)))
                older = sorted(older, reverse=True)[:6]
    kept = []
    for _, index, q, a in older:
        if sum(len(t[1])+len(t[2]) for t in kept)+len(q)+len(a) <= OLD_LIMIT:
            kept.append((index, q, a))
    pairs = [(q, a) for _, q, a in sorted(kept)] + recent[::-1]
    if not pairs and not session['note']:
        return None
    return dict(note=session['note'], pairs=pairs, total=count, recent=len(recent),
                older=len(kept), original_chars=total,
                kept_chars=sum(len(q)+len(a) for q,a in pairs))


def _budgets(lengths, limit):
    """短项完整保留，剩余空间在长项之间均分。"""
    budgets = [0] * len(lengths)
    for rank, i in enumerate(sorted(range(len(lengths)), key=lengths.__getitem__)):
        budgets[i] = min(lengths[i], limit // (len(lengths) - rank))
        limit -= budgets[i]
    return budgets


def _trim_result(text, budget):
    if len(text) <= budget:
        return text
    marker = '\n[内容已压缩，缺失部分不可引用]'
    # 工具按编号输出原文。保留各段开头的编号和来源，避免只留下子代理摘要。
    parts = re.split(r'(?m)(?=^\[\d+\] [^\n]*\n来源：)', text)
    if len(parts) > 1:
        parts = parts[1:]
    space = max(0, budget - len(marker))
    # 极小额度下只保留能够容纳来源和正文的前几条。
    parts = parts[:max(1, space // 240)]
    sizes = _budgets([len(part) for part in parts], space)
    return (''.join(part if len(part) <= n else part[:max(0,n-2)] + '…\n'
                    for part, n in zip(parts, sizes)) + marker)[:budget]


def compact_tools(messages, limit=TOOL_LIMIT):
    """只裁剪发送给模型的工具正文，保留工具调用对和完整原始轨迹。"""
    indices = [i for i, msg in enumerate(messages) if msg['role'] == 'tool']
    lengths = [len(messages[i]['content']) for i in indices]
    if sum(lengths) <= limit:
        return messages, 0
    result = list(messages)
    trimmed = 0
    for i, budget in zip(indices, _budgets(lengths, limit)):
        text = messages[i]['content']
        compact = _trim_result(text, budget)
        result[i] = {**messages[i], 'content': compact}
        trimmed += len(text) - len(compact)
    return result, trimmed
