import json
import unittest
from threading import Barrier, Event
from types import SimpleNamespace as NS
from unittest.mock import patch

from harness.react import run


def call(name, **args):
    return NS(id=name, function=NS(name=name, arguments=json.dumps(args)))


def reply(*calls, text=''):
    return NS(content=text, tool_calls=calls), dict(prompt=2, completion=1, total=3)


class SubagentTests(unittest.TestCase):
    def test_isolated_context_and_shared_citations(self):
        responses = [
            reply(call('search_tcm', query='甲'), call('subagent', task='乙')),
            reply(call('subagent', task='禁止递归'), call('search_tcm', query='乙')),
            reply(text='乙 [2]'), reply(text='对比 [1][2]')]
        hits = [dict(ok=True, content='[1] '+key, data=dict(hits=[dict(id=key, rank=1)]))
                for key in ['甲', '乙']]
        with patch('harness.react.llm_client.chat', side_effect=responses) as chat, \
             patch('harness.react.registry.dispatch', side_effect=hits) as search:
            result = run('比较', 'bm25', 3, allow_subagent=True)
        self.assertEqual(result['usage']['total'], 12)
        self.assertEqual(search.call_count, 2)
        self.assertEqual(search.call_args.args[1], dict(query='乙', mode='bm25', top_k=3))
        self.assertEqual([t['function']['name'] for t in chat.call_args_list[1].kwargs['tools']], ['search_tcm'])
        events = result['events']
        child = [e['event'] for e in events if e['type'] == 'subagent_event']
        self.assertIn('Markdown', events[1]['request']['messages'][0]['content'])
        child_prompt = child[1]['request']['messages'][0]['content']
        self.assertIn('纯文本摘要', child_prompt)
        self.assertNotIn('Markdown', child_prompt)
        self.assertEqual(child[1]['request']['messages'][1]['content'], '乙')
        self.assertEqual(len(child[1]['request']['messages']), 2)
        self.assertEqual(sum(e['type']=='final' for e in events), 1)
        self.assertIn('[2] 乙', result['tool_calls'][1]['result']['content'])

    def test_disabled_invalid_and_empty(self):
        for enabled, task in [(False, '甲'), (True, ' '), (True, '甲')]:
            responses = [reply(call('subagent', task=task))]
            if enabled and task.strip():
                responses.append(reply(text='没有原文的摘要'))
            responses.append(reply(text='资料不足'))
            with patch('harness.react.llm_client.chat', side_effect=responses):
                result = run('比较', allow_subagent=enabled)
            tool = result['tool_calls'][0]['result']
            self.assertFalse(tool['ok'])
            self.assertNotIn('没有原文的摘要', tool['content'])
            self.assertEqual(result['answer'], '资料不足')

    def test_parallel_delegation_and_reverse_completion(self):
        both_searching = Barrier(2, timeout=5)
        second_finished = Event()
        received = []

        def emit(event):
            received.append(event)
            if event['type'] == 'tool_end' and event['call_id'] == 'b':
                second_finished.set()

        def chat(messages, tools=None):
            task = messages[1]['content']
            if task == '比较':
                if len(messages) == 2:
                    a, b = call('subagent', task='甲'), call('subagent', task='乙')
                    a.id, b.id = 'a', 'b'
                    return reply(a, b)
                return reply(text='完成')
            if len(messages) == 2:
                return reply(call('search_tcm', query=task))
            return reply(text=task)

        def search(name, args):
            both_searching.wait()
            if args['query'] == '甲' and not second_finished.wait(5):
                raise TimeoutError('未收到先完成的子代理结果')
            return dict(ok=True, content='[1] 共同 [2] 独立', latency_ms=1,
                        data=dict(hits=[dict(id='shared', rank=1), dict(id=args['query'], rank=2)]))

        with patch('harness.react.llm_client.chat', side_effect=chat), patch(
                'harness.react.registry.dispatch', side_effect=search):
            result = run('比较', emit=emit, allow_subagent=True)
        self.assertEqual(result['usage']['total'], 18)
        self.assertEqual([e['sequence'] for e in received], list(range(1, len(received)+1)))
        self.assertEqual([e['call_id'] for e in received if e['type']=='tool_end'], ['b','a'])
        self.assertEqual([e['event']['type'] for e in received if e['type']=='subagent_event'
                          and e['event']['type'] in ('start','final')], ['start','start','final','final'])
        messages = [e['request']['messages'] for e in received if e['type']=='model_start'][-1]
        self.assertEqual([m['tool_call_id'] for m in messages if m['role']=='tool'], ['a','b'])
        results = [t['result'] for t in result['tool_calls']]
        self.assertTrue(all(r['ok'] for r in results))
        self.assertIn('[1] 共同 [2] 独立', results[1]['content'])
        self.assertIn('[1] 共同 [3] 独立', results[0]['content'])
