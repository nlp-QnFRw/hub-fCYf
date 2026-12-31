import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from knowledge.ingest import build
from knowledge.retrieve import Retriever
from knowledge.source import clean_text, chunk_record
from harness.react import run
from tools.registry import dispatch


class FakeEmbedder:
    def embed_documents(self, texts):
        return np.array([[1, 0] if '甘草' in t else [0, 1] for t in texts], dtype='float32')

    def embed_query(self, text):
        return self.embed_documents([text])


def record(i, title, text):
    return dict(table='sys_herb', record_id=str(i), title=title, book_title='',
                book_id='', author='', fields=[('effect1', '功效', text)])


class PipelineTests(unittest.TestCase):
    def test_cleaning(self):
        self.assertEqual(clean_text('<p>甘草&nbsp;功效</p><script>bad()</script><img src="x">'), '甘草 功效')
        self.assertEqual(clean_text('["气虚", "乏力"]'), '气虚、乏力')
        self.assertEqual(clean_text('$u{甘草} $w{二两}'), '甘草 二两')

    def test_chunk_coverage_and_offsets(self):
        text = '甘草的功效。' * 100
        chunks = list(chunk_record(record(1, '甘草', text), 60, 10))
        covered = set()
        for c in chunks:
            self.assertEqual(text[c['start']:c['end']], c['content'])
            self.assertLessEqual(len(c['content']), 60)
            covered.update(range(c['start'], c['end']))
        self.assertEqual(len(covered), len(text))
        self.assertEqual(len({c['id'] for c in chunks}), len(chunks))

    def test_build_modes_and_atomic_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = build([record(1, '甘草', '补脾益气 清热解毒'), record(2, '黄连', '清热燥湿 泻火解毒')],
                         root, embedder=FakeEmbedder(), batch_size=1)
            current = (root / 'CURRENT').read_text()
            r = Retriever(root / 'generations' / current)
            with patch('knowledge.local_embedding.get_embedder', return_value=FakeEmbedder()):
                for mode in ('bm25', 'vector', 'hybrid'):
                    hits = r.search('甘草', mode=mode)
                    self.assertEqual(hits[0]['record_id'], '1')
                    self.assertIn('id=1', hits[0]['source'])
            self.assertEqual(r.search('不存在XYZ', mode='bm25'), [])
            with self.assertRaises(ValueError):
                build([], root, embedder=FakeEmbedder())
            self.assertEqual((root / 'CURRENT').read_text(), current)
            self.assertEqual(meta['chunks'], 2)
            r.close()

    def test_bad_tool_arguments(self):
        self.assertEqual(dispatch('search_tcm', {'query': '甘草', 'mode': 'oops'})['error_type'], 'bad_args')
        self.assertFalse(dispatch('search_tcm', [])['ok'])
        self.assertFalse(dispatch('unknown', {})['ok'])

    def test_exact_entities_do_not_confuse_compound_herb_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = build([record(1, '甘草', '补脾益气，清热解毒，祛痰止咳，缓急止痛，调和诸药。'),
                          record(2, '水甘草', '利尿'), record(3, '苦甘草', '清热')],
                         root, embedder=FakeEmbedder())
            retriever = Retriever(root / 'generations' / meta['generation'])
            self.assertEqual(retriever.chunks.entities('水甘草的功效'), ['水甘草'])
            self.assertEqual(set(retriever.chunks.entities('甘草和水甘草的区别')), {'甘草', '水甘草'})
            hits, debug = retriever.search('甘草的功效是什么', 'bm25', return_debug=True)
            self.assertEqual(hits[0]['title'], '甘草')
            self.assertEqual(debug['matched_entities'], ['甘草'])
            retriever.close()

    def test_react_observation_usage_and_snapshot(self):
        call = NS(id='call1', function=NS(name='search_tcm', arguments='{"query":"甘草","mode":"vector"}'))
        messages = [NS(content='', tool_calls=[call]), NS(content='回答 [1]', tool_calls=None)]
        usages = [dict(prompt=10, completion=3, total=13), dict(prompt=20, completion=5, total=25)]
        seen = []
        def chat(msgs, tools=None):
            seen.append(json.loads(json.dumps(msgs)))
            return messages.pop(0), usages.pop(0)
        with patch('harness.react.llm_client.chat', side_effect=chat), patch('harness.react.registry.dispatch', return_value=dict(ok=True, content='原文', latency_ms=1)) as tool:
            result = run('甘草', 'bm25')
        self.assertEqual(result['usage']['total'], 38)
        self.assertEqual(tool.call_args.args[1]['mode'], 'bm25')
        self.assertEqual(seen[1][-1]['role'], 'tool')
        starts = [e for e in result['events'] if e['type'] == 'model_start']
        self.assertEqual(len(starts[0]['request']['messages']), 2)
        self.assertEqual([e['type'] for e in result['events']],
                         ['start', 'model_start', 'model_end', 'tool_start', 'tool_end', 'model_start', 'model_end', 'final'])

    def test_non_tcm_direct_response(self):
        with patch('harness.react.llm_client.chat', return_value=(NS(content='你好', tool_calls=None), dict(prompt=1, completion=1, total=2))), patch('harness.react.registry.dispatch') as tool:
            result = run('你好')
            tool.assert_not_called()
            self.assertEqual(result['answer'], '你好')

    def test_model_error_is_visible(self):
        with patch('harness.react.llm_client.chat', side_effect=RuntimeError('network failed')):
            result = run('甘草')
        self.assertFalse(result['ok'])
        self.assertEqual(result['events'][-2]['type'], 'error')

    def test_citation_ids_are_stable_across_searches(self):
        call = lambda i: NS(id=f'call{i}', function=NS(name='search_tcm', arguments='{"query":"甘草"}'))
        responses = [(NS(content='', tool_calls=[call(1), call(2)]), dict(prompt=1, completion=1, total=2)),
                     (NS(content='回答 [1][2]', tool_calls=None), dict(prompt=1, completion=1, total=2))]
        results = [dict(ok=True, content='[1] 原文一', data={'hits': [dict(id='a', rank=1)]}),
                   dict(ok=True, content='[1] 原文二 [2] 原文一', data={'hits': [dict(id='b', rank=1), dict(id='a', rank=2)]})]
        with patch('harness.react.llm_client.chat', side_effect=responses), patch('harness.react.registry.dispatch', side_effect=results):
            result = run('甘草')
        self.assertEqual(result['tool_calls'][1]['result']['content'], '[2] 原文二 [1] 原文一')
        self.assertEqual(result['tool_calls'][1]['result']['data']['hits'][0]['citation_id'], 2)

    def test_step_limit_gets_final_model_call_without_tools(self):
        call = NS(id='call1', function=NS(name='search_tcm', arguments='{}'))
        responses = [(NS(content='', tool_calls=[call]), dict(prompt=1, completion=1, total=2)),
                     (NS(content='资料不足', tool_calls=None), dict(prompt=2, completion=2, total=4))]
        with patch('harness.react.llm_client.chat', side_effect=responses) as model, patch('harness.react.registry.dispatch', return_value=dict(ok=False, content='参数错误')):
            result = run('甘草', max_steps=1)
        self.assertEqual(result['answer'], '资料不足')
        self.assertIsNone(model.call_args.kwargs['tools'])
        self.assertEqual(result['usage']['total'], 6)

    def test_failed_batch_does_not_replace_published_index(self):
        class BrokenEmbedder:
            def embed_documents(self, texts):
                return np.zeros((len(texts), 2), dtype='float32')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'CURRENT').write_text('previous')
            with self.assertRaises(ValueError):
                build([record(1, '甘草', '正文')], root, embedder=BrokenEmbedder())
            self.assertEqual((root / 'CURRENT').read_text(), 'previous')

    def test_shards_resume_after_interrupted_batch(self):
        class Interrupted(FakeEmbedder):
            calls = 0
            def embed_documents(self, texts):
                self.calls += 1
                if self.calls == 2:
                    raise RuntimeError('interrupted')
                return super().embed_documents(texts)
        records = [record(1, '甘草', '补脾益气'), record(2, '黄连', '清热燥湿')]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(RuntimeError):
                build(records, root, batch_size=1, shard_size=1, embedder=Interrupted(), input_fingerprint='same-file')
            generation = next((root / 'generations').iterdir()).name
            checkpoint = json.loads((root / 'generations' / generation / 'checkpoint.json').read_text(encoding='utf-8'))
            self.assertEqual(checkpoint['chunks'], 1)
            self.assertFalse((root / 'CURRENT').exists())
            with self.assertRaises(ValueError):
                build(records, root, embedder=FakeEmbedder(), resume=generation, input_fingerprint='different-file')
            meta = build(records, root, batch_size=1, shard_size=1, embedder=FakeEmbedder(),
                         resume=generation, input_fingerprint='same-file')
            self.assertEqual(len(meta['shards']), 2)
            retriever = Retriever(root / 'generations' / generation)
            with patch('knowledge.local_embedding.get_embedder', return_value=FakeEmbedder()):
                hits = retriever.search('黄连', mode='vector')
            self.assertEqual(hits[0]['record_id'], '2')
            self.assertEqual(meta['records'], {'sys_herb': 2})
            retriever.close()

    def test_tool_catalog(self):
        from fastapi.testclient import TestClient
        from service.app import app
        from tools import registry
        with TestClient(app) as client:
            tools = client.get('/api/status').json()['tools']
        schema = registry.get_python_schema(True)
        self.assertEqual([t['name'] for t in tools], [s['function']['name'] for s in schema])
        self.assertEqual([t['parameters'] for t in tools], [s['function']['parameters'] for s in schema])
        self.assertEqual([t['name'] for t in tools if t['child']], ['search_tcm'])
        self.assertEqual([t['name'] for t in tools if t.get('delegation')], ['subagent'])

    def test_http_stream_contract(self):
        from fastapi.testclient import TestClient
        from service.app import app
        with TestClient(app) as client:
            self.assertEqual(client.get('/').status_code, 200)
            self.assertEqual(client.post('/api/ask', json=dict(question='x', mode='invalid')).status_code, 422)
            with patch('service.app.search_tcm', return_value=dict(ok=True, content='原文', latency_ms=1, data={'hits': []})):
                response = client.post('/api/ask', json=dict(question='甘草', search_only=True))
            frames = [json.loads(s[6:]) for s in response.text.split('\n\n') if s.startswith('data: ')]
            self.assertEqual([e['type'] for e in frames], ['start', 'tool_start', 'tool_end', 'final'])
            self.assertEqual(frames[-1]['result']['usage']['total'], 0)


if __name__ == '__main__':
    unittest.main()
