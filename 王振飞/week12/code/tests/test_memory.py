import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from uuid import uuid4

from fastapi.testclient import TestClient
from harness import memory
from service.app import app


class MemoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db = patch.object(memory, 'DB', Path(tmp.name) / 'sessions.sqlite3')
        db.start()
        self.addCleanup(db.stop)
        self.owner, self.sid = str(uuid4()), str(uuid4())
        self.headers = {'X-Workspace': self.owner}

    def test_bounded_recall_and_raw_replay(self):
        for i in range(20):
            event = dict(type='final', result=dict(ok=True, answer='答案[99]'+'长'*2000))
            number = memory.save(self.owner, self.sid, '桂枝汤' if not i else str(i), False, [event])
        record = memory.recall(self.owner, self.sid, '再讲桂枝汤')
        self.assertEqual(record['total'], 20)
        self.assertEqual(record['recent'], 3)
        self.assertLessEqual(record['kept_chars'], 6400)
        self.assertIn('桂枝汤', [q for q,a in record['pairs']])
        self.assertNotIn('[99]', str(record['pairs']))
        self.assertEqual(memory.replay(self.owner, self.sid, number)[1], [event])
        self.assertIsNone(memory.recall(self.owner, 'other', '桂枝汤'))

    def test_compact_tools_preserves_protocol_and_source(self):
        messages = [dict(role='user', content='问题'),
                    dict(role='tool', content='甲'*30000, tool_call_id='a'),
                    dict(role='tool', content='乙'*4000, tool_call_id='b')]
        compact, trimmed = memory.compact_tools(messages)
        self.assertEqual(trimmed, 10000)
        self.assertEqual(compact[1]['tool_call_id'], 'a')
        self.assertEqual(compact[2], messages[2])
        self.assertEqual(len(messages[1]['content']), 30000)

    def test_persist_follow_up_and_delete(self):
        requests = []
        def chat(messages, tools=None):
            requests.append(json.dumps(messages, ensure_ascii=False))
            return SimpleNamespace(content='首轮回答 [7]', tool_calls=[]), {}
        url = '/api/sessions/'+self.sid
        with TestClient(app, headers=self.headers) as client, patch('harness.react.llm_client.chat', side_effect=chat):
            def ask(question, **kw):
                response = client.post('/api/ask', json=dict(session_id=self.sid, question=question, **kw))
                return [json.loads(s[6:]) for s in response.text.splitlines() if s.startswith('data: ')]
            first = ask('原问题')
            turn = first[-1]['saved_turn']
            self.assertEqual(client.put(url+'/note', json={'note':'偏好简洁'}).status_code, 200)
            with patch('service.app.search_tcm', return_value=dict(ok=True, content='资料', latency_ms=1)):
                ask('私有检索', search_only=True)
            follow = ask('继续')
            self.assertEqual(follow[0]['memory']['total'], 1)
            for word in ['首轮回答','原问题','偏好简洁','继续']:
                self.assertIn(word, requests[-1])
            self.assertNotIn('[7]', requests[-1])
            self.assertNotIn('私有检索', requests[-1])
            client.post('/api/ask', json={'question':'临时'})
            self.assertNotIn('原问题', requests[-1])
        with TestClient(app, headers=self.headers) as client:
            self.assertEqual(client.get('/api/sessions').json()[0]['turns'], 3)
            other = {'X-Workspace':str(uuid4())}
            self.assertEqual(client.get(url, headers=other).status_code, 404)
            self.assertEqual(client.delete(url, headers=other).status_code, 404)
            path = url+'/turns/'+str(turn)
            self.assertEqual(client.get(path).json()[-1]['answer_html'], first[-1]['answer_html'])
            self.assertEqual(client.delete(url).status_code, 200)
            self.assertEqual(client.get(path).status_code, 404)
            self.assertEqual(client.get('/api/sessions').json(), [])

    def test_parallel_evidence_keeps_sources(self):
        text = '子代理摘要\n[1] 原文甲\n来源：甲\n' + 'a'*20000 + '\n[2] 原文乙\n来源：乙\n' + 'b'*20000
        items = [dict(role='tool', content=text, tool_call_id=i) for i in ['one','two']]
        result, removed = memory.compact_tools(items)
        for item in result:
            self.assertLessEqual(len(item['content']), 12000)
            self.assertIn('[1] 原文甲\n来源：甲', item['content'])
            self.assertIn('[2] 原文乙\n来源：乙', item['content'])
        self.assertGreater(removed, 0)
