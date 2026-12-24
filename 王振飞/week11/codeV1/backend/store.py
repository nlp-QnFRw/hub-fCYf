"""PostgreSQL persistence using the existing schema; no history migration required."""
import hashlib
import json
import os
import re
import socket
import unicodedata
from uuid import UUID, uuid4
from datetime import datetime, timezone
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from .config import ROOT

class AppError(Exception):
    def __init__(self, status, message):
        self.status, self.message = status, message
        super().__init__(message)

def uid():
    return str(uuid4())

def is_uuid(value):
    try:
        return isinstance(value, str) and str(UUID(value)) == value.lower()
    except (ValueError, TypeError, AttributeError):
        return False

def safe_memory(text):
    return isinstance(text, str) and 0 < len(text.strip()) <= 2000 and not re.search(r'(?:api[_ -]?key|password|密码|密钥|token|口令)\s*(?:是|为|[:：=])|\bsk-[a-z0-9_-]{12,}', text, re.I)

def lexical(query, text):
    text = unicodedata.normalize('NFKC', text).lower()
    terms = re.findall(r'[a-z0-9_]{2,}|[\u4e00-\u9fff]{2,}', unicodedata.normalize('NFKC', query).lower())
    return any(t in text or (len(t) >= 3 and any(t[i:i+2] in text for i in range(len(t)-1))) for t in terms)

def dto(row):
    result = {k: str(row[k]) if k == 'id' else row[k] for k in ('id', 'content', 'category', 'slot', 'version')}
    result.update(createdAt=row['created_at'], updatedAt=row['updated_at'], indexed=bool(row.get('embedding_model')), sources=row.get('sources') or [])
    if row.get('score') is not None:
        result['score'] = float(row['score'])
    return result

class Store:
    def __init__(self, config, embedder):
        self.config, self.embedder = config, embedder
        def configure(connection):
            connection.execute('SET statement_timeout=10000')
            connection.commit()
        self.pool = ConnectionPool(config.database_url, min_size=1, max_size=8, timeout=10, open=True, configure=configure, kwargs={'row_factory': dict_row, 'connect_timeout': 5})

    def init(self):
        self.pool.wait(timeout=10)
        with self.pool.connection() as c:
            c.execute("SELECT pg_advisory_xact_lock(hashtext('seek-chat-schema-v1'))")
            c.execute((ROOT / 'database/migrations/001-memory.sql').read_text(encoding='utf-8'), prepare=False)
            running = c.execute("SELECT id,runner_pid,runner_host,created_at FROM agent_runs WHERE status='running'").fetchall()
            for run in running:
                dead = (datetime.now(timezone.utc) - run['created_at']).total_seconds() > 600 or not run['runner_pid']
                if not dead and run['runner_host'] == socket.gethostname():
                    try:
                        import psutil
                        dead = not psutil.pid_exists(run['runner_pid'])
                    except ImportError:
                        dead = True
                if dead:
                    c.execute("UPDATE messages SET status='cancelled',content='服务重启，本轮执行已中断。' WHERE run_id=%s AND role='assistant'", (run['id'],))
                    c.execute("UPDATE agent_trace_events SET payload=jsonb_set(payload,'{status}','\"failed\"') WHERE run_id=%s AND payload->>'status'='running'", (run['id'],))
                    c.execute("UPDATE agent_runs SET status='cancelled',finished_at=now() WHERE id=%s", (run['id'],))
        self.cleanup()

    def cleanup(self):
        with self.pool.connection() as c:
            c.execute("DELETE FROM agent_trace_events WHERE updated_at < now() - (%s * interval '1 day')", (self.config.trace_retention_days,))

    def owned(self, c, owner, chat_id):
        if not is_uuid(chat_id):
            raise AppError(400, '会话 ID 不合法')
        row = c.execute('SELECT * FROM conversations WHERE id=%s AND owner_id=%s', (chat_id, owner)).fetchone()
        if not row:
            raise AppError(404, '会话不存在')
        return row

    def list_chats(self, owner):
        with self.pool.connection() as c:
            return [dict(id=str(r['id']), title=r['title'], messages=[], loaded=False, updatedAt=r['updated_at']) for r in c.execute('SELECT * FROM conversations WHERE owner_id=%s ORDER BY updated_at DESC LIMIT 100', (owner,)).fetchall()]

    def get_chat(self, owner, chat_id):
        with self.pool.connection() as c:
            chat = self.owned(c, owner, chat_id)
            rows = c.execute("""SELECT m.*,r.stats,r.guard,coalesce((SELECT jsonb_agg(t.payload ORDER BY t.sequence) FROM agent_trace_events t WHERE t.run_id=m.run_id AND m.role='assistant'),'[]') AS trace FROM messages m LEFT JOIN agent_runs r ON r.id=m.run_id WHERE m.conversation_id=%s ORDER BY m.sequence""", (chat_id,)).fetchall()
            return dict(id=chat_id, title=chat['title'], loaded=True, messages=[dict(id=str(m['id']), role=m['role'], content=m['content'], status=m['status'], sources=m['sources'], stats=m['stats'] or {}, trace=m['trace'], guard=m['guard'], createdAt=m['created_at']) for m in rows])

    def delete_chat(self, owner, chat_id):
        with self.pool.connection() as c:
            self.owned(c, owner, chat_id)
            c.execute('SELECT id FROM conversations WHERE id=%s FOR UPDATE', (chat_id,))
            if c.execute("SELECT 1 FROM agent_runs WHERE conversation_id=%s AND status='running'", (chat_id,)).fetchone():
                raise AppError(409, '请先停止正在执行的对话')
            c.execute('DELETE FROM memories WHERE id IN (SELECT s.memory_id FROM memory_sources s JOIN messages m ON m.id=s.message_id WHERE m.conversation_id=%s)', (chat_id,))
            c.execute('DELETE FROM conversations WHERE id=%s', (chat_id,))

    def begin_turn(self, owner, data):
        chat_id, message_id, message = (data.get(k) for k in ('conversationId', 'clientMessageId', 'message'))
        if not is_uuid(chat_id) or not is_uuid(message_id) or not isinstance(message, str) or not 0 < len(message.strip()) <= 4000:
            raise AppError(400, '会话、消息 ID 或内容无效（最多 4000 字符）')
        message = message.strip()
        with self.pool.connection() as c:
            c.execute('INSERT INTO conversations(id,owner_id,title) VALUES(%s,%s,%s) ON CONFLICT(id) DO NOTHING', (chat_id, owner, message[:20]))
            self.owned(c, owner, chat_id)
            c.execute('SELECT id FROM conversations WHERE id=%s FOR UPDATE', (chat_id,))
            old = c.execute('SELECT * FROM agent_runs WHERE conversation_id=%s AND client_message_id=%s', (chat_id, message_id)).fetchone()
            if old:
                q = c.execute("SELECT content FROM messages WHERE run_id=%s AND role='user'", (old['id'],)).fetchone()
                if q['content'] != message:
                    raise AppError(409, '同一消息 ID 不能提交不同内容')
                if old['status'] == 'running':
                    raise AppError(409, '该消息仍在处理中')
                a = c.execute("SELECT * FROM messages WHERE run_id=%s AND role='assistant'", (old['id'],)).fetchone()
                return dict(replay=dict(answer=a['content'], status=a['status'], sources=a['sources'], guard=old['guard'], stats=old['stats']))
            if c.execute("SELECT 1 FROM agent_runs WHERE conversation_id=%s AND status='running'", (chat_id,)).fetchone():
                raise AppError(409, '当前会话还有消息正在处理中')
            run, user, assistant = uid(), uid(), uid()
            c.execute('INSERT INTO agent_runs(id,conversation_id,client_message_id,runner_pid,runner_host) VALUES(%s,%s,%s,%s,%s)', (run, chat_id, message_id, os.getpid(), socket.gethostname()))
            c.execute("INSERT INTO messages(id,conversation_id,run_id,role,content,status) VALUES(%s,%s,%s,'user',%s,'completed'),(%s,%s,%s,'assistant','','running')", (user, chat_id, run, message, assistant, chat_id, run))
            c.execute('UPDATE conversations SET updated_at=now() WHERE id=%s', (chat_id,))
            return dict(runId=run, userId=user, assistantId=assistant, conversationId=chat_id, message=message)

    def context(self, owner, turn):
        with self.pool.connection() as c:
            self.owned(c, owner, turn['conversationId'])
            rows = c.execute("SELECT u.content AS question,a.content AS answer,a.sequence FROM messages u JOIN messages a ON a.run_id=u.run_id AND a.role='assistant' WHERE u.conversation_id=%s AND u.role='user' AND a.status IN ('completed','limited') AND length(a.content)<=8000 ORDER BY a.sequence", (turn['conversationId'],)).fetchall()
            messages = [m for r in rows[-5:] for m in [dict(role='user', content=r['question']), dict(role='assistant', content=r['answer'])]]
            while sum(len(m['content']) for m in messages) + len(turn['message']) > 30000:
                del messages[:2]
            messages.append(dict(role='user', content=turn['message']))
            older = rows[:-5]
            summary = '\n'.join(f"用户：{r['question'][:240]}\n助手历史回答（未经重新核实）：{r['answer'][:320]}" for r in older[-12:])[-6000:]
            if older:
                c.execute('INSERT INTO conversation_summaries(conversation_id,content,covered_sequence) VALUES(%s,%s,%s) ON CONFLICT(conversation_id) DO UPDATE SET content=excluded.content,covered_sequence=excluded.covered_sequence,updated_at=now()', (turn['conversationId'], summary, older[-1]['sequence']))
            return messages, summary

    def trace(self, run, event):
        with self.pool.connection() as c:
            c.execute('INSERT INTO agent_trace_events(id,run_id,payload) VALUES(%s,%s,%s) ON CONFLICT(id) DO UPDATE SET payload=excluded.payload,updated_at=now() WHERE agent_trace_events.run_id=excluded.run_id', (event['id'], run, Jsonb(event, dumps=lambda value: json.dumps(value, ensure_ascii=False, default=str))))

    def finish(self, turn, result):
        with self.pool.connection() as c:
            c.execute('UPDATE messages SET content=%s,status=%s,sources=%s WHERE id=%s', (result['answer'], result['status'], Jsonb(result['sources']), turn['assistantId']))
            c.execute('UPDATE agent_runs SET status=%s,stats=%s,guard=%s,finished_at=now() WHERE id=%s', (result['status'], Jsonb(result['stats']), result.get('guard', ''), turn['runId']))
            c.execute("UPDATE agent_trace_events SET payload=jsonb_set(payload,'{status}','\"failed\"') WHERE run_id=%s AND payload->>'status'='running'", (turn['runId'],))
            c.execute('UPDATE conversations SET updated_at=now() WHERE id=%s', (turn['conversationId'],))

    def save_memory(self, owner, data, source_id=None):
        content, category, slot = data.get('content'), data.get('category', 'explicit'), data.get('slot')
        if not safe_memory(content) or category not in ('preference', 'fact', 'decision', 'explicit'):
            raise AppError(400, '记忆内容无效或包含密码、密钥等敏感信息')
        content = content.strip()
        if slot is not None and (not isinstance(slot, str) or not re.fullmatch(r'[a-z0-9_.-]{1,80}', slot, re.I)):
            raise AppError(400, '记忆标识不合法')
        slot = slot or hashlib.sha256(unicodedata.normalize('NFKC', content).lower().encode()).hexdigest()
        with self.pool.connection() as c:
            if source_id:
                row = c.execute("SELECT m.content FROM messages m JOIN conversations c ON c.id=m.conversation_id WHERE m.id=%s AND c.owner_id=%s AND m.role='user'", (source_id, owner)).fetchone()
                if not row or content not in row['content']:
                    raise AppError(400, '记忆必须是当前用户消息原文')
            row = c.execute("""INSERT INTO memories(id,owner_id,content,category,slot) VALUES(%s,%s,%s,%s,%s) ON CONFLICT(owner_id,slot) DO UPDATE SET content=excluded.content,category=excluded.category,version=memories.version+CASE WHEN memories.content<>excluded.content THEN 1 ELSE 0 END,embedding=CASE WHEN memories.content=excluded.content THEN memories.embedding ELSE NULL END,embedding_model=CASE WHEN memories.content=excluded.content THEN memories.embedding_model ELSE NULL END,updated_at=now() RETURNING *""", (uid(), owner, content, category, slot)).fetchone()
            if source_id:
                c.execute('INSERT INTO memory_sources(memory_id,message_id) VALUES(%s,%s) ON CONFLICT DO NOTHING', (row['id'], source_id))
            if not row['embedding_model']:
                self._job(c, row)
            return dto(row)

    def _job(self, c, row):
        c.execute('INSERT INTO memory_index_jobs(memory_id,version) VALUES(%s,%s) ON CONFLICT(memory_id) DO UPDATE SET version=excluded.version,attempts=0,next_attempt_at=now(),updated_at=now()', (row['id'], row['version']))

    def list_memories(self, owner):
        with self.pool.connection() as c:
            return [dto(r) for r in c.execute("SELECT m.*,coalesce((SELECT jsonb_agg(jsonb_build_object('messageId',s.message_id,'conversationId',msg.conversation_id)) FROM memory_sources s JOIN messages msg ON msg.id=s.message_id WHERE s.memory_id=m.id),'[]') AS sources FROM memories m WHERE owner_id=%s ORDER BY updated_at DESC LIMIT 200", (owner,)).fetchall()]

    def get_memories(self, owner, ids):
        if not isinstance(ids, list) or not 1 <= len(ids) <= 5 or not all(is_uuid(i) for i in ids):
            raise AppError(400, '记忆 ID 不合法，最多 5 条')
        with self.pool.connection() as c:
            return [dto(r) for r in c.execute("SELECT m.*,coalesce((SELECT jsonb_agg(jsonb_build_object('messageId',s.message_id,'conversationId',msg.conversation_id,'quote',left(msg.content,2000))) FROM memory_sources s JOIN messages msg ON msg.id=s.message_id WHERE s.memory_id=m.id),'[]') AS sources FROM memories m WHERE owner_id=%s AND id=ANY(%s::uuid[])", (owner, ids)).fetchall()]

    def update_memory(self, owner, memory_id, content):
        if not is_uuid(memory_id) or not safe_memory(content):
            raise AppError(400, '记忆 ID 或内容无效')
        with self.pool.connection() as c:
            row = c.execute('UPDATE memories SET content=%s,version=version+1,embedding=NULL,embedding_model=NULL,index_error=NULL,updated_at=now() WHERE id=%s AND owner_id=%s RETURNING *', (content.strip(), memory_id, owner)).fetchone()
            if not row:
                raise AppError(404, '记忆不存在')
            self._job(c, row)
            return dto(row)

    def delete_memory(self, owner, memory_id):
        if not is_uuid(memory_id):
            raise AppError(400, '记忆 ID 无效')
        with self.pool.connection() as c:
            if not c.execute('DELETE FROM memories WHERE id=%s AND owner_id=%s', (memory_id, owner)).rowcount:
                raise AppError(404, '记忆不存在')

    def preferences(self, owner):
        with self.pool.connection() as c:
            return [dto(r) for r in c.execute("SELECT * FROM memories WHERE owner_id=%s AND category='preference' ORDER BY updated_at DESC LIMIT 3", (owner,)).fetchall()]

    def search(self, owner, query, limit=5):
        if not isinstance(query, str) or not 0 < len(query.strip()) <= 500 or type(limit) is not int or not 1 <= limit <= 5:
            raise AppError(400, '记忆检索参数无效')
        items = self.list_memories(owner)
        if not items:
            return dict(mode='empty', memories=[])
        try:
            vector = json.dumps(self.embedder.embed(query, True))
            with self.pool.connection() as c:
                relevant = c.execute('SELECT id,version,1-(embedding <=> %s::vector) AS score FROM memories WHERE owner_id=%s AND embedding_model=%s AND embedding IS NOT NULL ORDER BY embedding <=> %s::vector LIMIT %s', (vector, owner, self.config.embedding_model, vector, limit)).fetchall()
            relevant = [r for r in relevant if float(r['score']) >= .35]
            memories = self.get_memories(owner, [str(r['id']) for r in relevant]) if relevant else []
            current = []
            for m in memories:
                r = next((r for r in relevant if str(r['id']) == m['id'] and r['version'] == m['version']), None)
                if r:
                    current.append({**m, 'score': float(r['score'])})
            pending = [m for m in self.list_memories(owner) if not m['indexed']]
            return dict(mode='hybrid-pending' if pending else 'vector', memories=(current + [m for m in pending if lexical(query, m['content'])])[:limit])
        except Exception:
            return dict(mode='keyword-fallback', warning='向量服务暂不可用，使用关键词检索', memories=[m for m in items if lexical(query, m['content'])][:limit])

    def index_pending(self):
        with self.pool.connection() as c:
            jobs = c.execute('SELECT j.*,m.content FROM memory_index_jobs j JOIN memories m ON m.id=j.memory_id WHERE j.next_attempt_at<=now() ORDER BY j.updated_at LIMIT 8').fetchall()
        for job in jobs:
            try:
                vector = json.dumps(self.embedder.embed(job['content']))
                with self.pool.connection() as c:
                    c.execute('UPDATE memories SET embedding=%s::vector,embedding_model=%s,index_error=NULL WHERE id=%s AND version=%s', (vector, self.config.embedding_model, job['memory_id'], job['version']))
                    c.execute('DELETE FROM memory_index_jobs WHERE memory_id=%s AND version=%s', (job['memory_id'], job['version']))
            except Exception:
                with self.pool.connection() as c:
                    c.execute("UPDATE memory_index_jobs SET attempts=attempts+1,last_error='向量生成失败',next_attempt_at=now()+interval '30 seconds',updated_at=now() WHERE memory_id=%s AND version=%s", (job['memory_id'], job['version']))

    def import_chats(self, owner, chats):
        if not isinstance(chats, list) or len(chats) > 20:
            raise AppError(400, '一次最多导入20个旧会话')
        imported = 0
        for chat in chats:
            if not isinstance(chat, dict) or not is_uuid(chat.get('id')) or not isinstance(chat.get('title'), str) or not isinstance(chat.get('messages'), list) or len(chat['messages']) > 1000:
                raise AppError(400, '旧会话格式无效')
            for m in chat['messages']:
                if not isinstance(m, dict) or m.get('role') not in ('user', 'assistant') or not isinstance(m.get('content'), str) or len(m['content']) > 50000:
                    raise AppError(400, '旧消息格式无效')
            with self.pool.connection() as c:
                added = c.execute('INSERT INTO conversations(id,owner_id,title) VALUES(%s,%s,%s) ON CONFLICT(id) DO NOTHING RETURNING id', (chat['id'], owner, chat['title'][:200])).fetchone()
                if not added:
                    self.owned(c, owner, chat['id'])
                    continue
                for i in range(0, len(chat['messages'])-1, 2):
                    u, a = chat['messages'][i:i+2]
                    if u['role'] != 'user' or a['role'] != 'assistant':
                        continue
                    run = uid()
                    status = a.get('status') if a.get('status') in ('completed','limited','cancelled','timeout','error','demo') else 'cancelled'
                    c.execute('INSERT INTO agent_runs(id,conversation_id,client_message_id,status,finished_at) VALUES(%s,%s,%s,%s,now())', (run, chat['id'], uid(), status))
                    c.execute("INSERT INTO messages(id,conversation_id,run_id,role,content,status) VALUES(%s,%s,%s,'user',%s,'completed'),(%s,%s,%s,'assistant',%s,%s)", (uid(), chat['id'], run, u['content'], uid(), chat['id'], run, a['content'] or '旧会话未完成。', status))
                imported += 1
        return dict(imported=imported)

    def health(self):
        with self.pool.connection() as c:
            c.execute('SELECT 1')
        return dict(enabled=True, database='postgresql', embedding=self.embedder.info or dict(ready=False), model=self.config.embedding_model)

    def close(self):
        self.embedder.close()
        self.pool.close()
