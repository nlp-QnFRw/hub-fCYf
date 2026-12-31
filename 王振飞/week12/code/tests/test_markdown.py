import json
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from service.app import app, format_event
from harness.react import ANSWER_FORMAT


SAMPLE = """## 对比结果

| 项目 | 记录 |
| --- | --- |
| 甲 | **来源** [1] |
| 乙 | *来源* [2] |

- 第一项
- 第二项

> 引文

```python
print("[1]")
```
"""


class MarkdownTests(unittest.TestCase):
    def test_markdown_stream(self):
        def example(*args, emit, **kwargs):
            final = dict(type='final', result=dict(answer=SAMPLE, ok=True))
            emit(dict(type='subagent_event', event=final))
            emit(final)

        with TestClient(app) as client, patch('service.app.run', side_effect=example):
            response = client.post('/api/ask', json=dict(question='比较', allow_subagent=True))
        frames = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        self.assertEqual(len(frames), 2)
        self.assertNotIn('answer_html', frames[0])
        self.assertEqual(frames[0]['event']['result']['answer'], SAMPLE)
        self.assertEqual(frames[1]['result']['answer'], SAMPLE)
        for tag in ['h2', 'thead', 'tbody', 'strong', 'em', 'li', 'blockquote', 'pre']:
            self.assertIn(f'<{tag}>', frames[1]['answer_html'])
        self.assertIn('Markdown', ANSWER_FORMAT)

    def test_untrusted_markup(self):
        text = '<script>alert(1)</script> [点击](javascript:alert(1)) ![x](https://example.com/x.png)'
        event = dict(type='final', result=dict(answer=text, ok=True))
        html = format_event(event)['answer_html']
        self.assertIn('&lt;script&gt;', html)
        for tag in ['<script', '<img', 'href="javascript:']:
            self.assertNotIn(tag, html)
        self.assertNotIn('answer_html', event)
        self.assertEqual(event['result']['answer'], text)
