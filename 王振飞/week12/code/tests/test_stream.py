from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import json

from fastapi.testclient import TestClient
from common.llm_client import read_stream
from service.app import app


def chunk(content=None, calls=None, finish=None):
    delta = NS(content=content, tool_calls=calls, reasoning_content='private')
    return NS(choices=[NS(delta=delta, finish_reason=finish)])


def part(i, name, args):
    return NS(index=i, id=str(i) if name else None, function=NS(name=name, arguments=args))


class StreamingTests(TestCase):
    def test_tool_fragments_by_index(self):
        stream = [chunk(calls=[part(0, 'subagent', '{"task":'), part(1, 'subagent', '{"task":')]),
                  chunk(calls=[part(1, None, '"B"}'), part(0, None, '"A"}')], finish='tool_calls')]
        chunks = []
        msg, _ = read_stream(stream, chunks.append)
        self.assertEqual(chunks, [])
        self.assertEqual([json.loads(c.function.arguments)['task'] for c in msg.tool_calls], ['A', 'B'])

    def test_main_answer_and_usage(self):
        def fake(messages, tools, on_text):
            usage = NS(prompt_tokens=9, completion_tokens=2, total_tokens=11, model_dump=lambda: {})
            return read_stream([chunk(), chunk('**主'), chunk('回答**', finish='stop'),
                                NS(choices=[], usage=usage)], on_text)
        with TestClient(app) as client, patch('harness.react.llm_client.chat', side_effect=fake):
            res = client.post('/api/ask', json=dict(question='你好', stream_answer=True))
        frames = [json.loads(s[6:]) for s in res.text.splitlines() if s.startswith('data: ')]
        self.assertEqual([e['text'] for e in frames if e['type']=='answer_delta'], ['**主','回答**'])
        self.assertNotIn('private',res.text)
        self.assertEqual(frames[-1]['result']['usage']['total'],11)
        self.assertIn('<strong>主回答</strong>',frames[-1]['answer_html'])
        self.assertIsNotNone(frames[-2]['first_text_ms'])

    def test_incomplete_stream(self):
        with self.assertRaises(RuntimeError):
            read_stream([chunk('部分正文')], lambda _: None)
