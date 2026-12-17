"""真实索引与可选真实模型的小规模验收；不代表完整医学质量评测。"""
import argparse
import json
from pathlib import Path
import time

from config import ROOT
from tools.tcm import search_tcm

CASES = [
    ('甘草的功效是什么', '甘草'),
    ('桂枝汤的组成与主治', '桂枝汤'),
    ('阿是穴是什么意思', '阿是穴'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llm', action='store_true', help='会消耗配置模型的真实用量')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/validation/acceptance.json')
    args = parser.parse_args()
    summary = dict(retrieval=[], agent=[], note='仅验证三个已知实体；不能推断整体检索质量')
    for mode in ('bm25', 'vector', 'hybrid'):
        for query, expected in CASES:
            started = time.perf_counter()
            result = search_tcm(query, mode, 5)
            hits = (result.get('data') or {}).get('hits', [])
            matching = [h['rank'] for h in hits if h['title'] == expected]
            case = dict(query=query, mode=mode, ok=result['ok'], expected_title=expected,
                        hit_at_5=bool(matching), reciprocal_rank=1/min(matching) if matching else 0,
                        total_ms=int((time.perf_counter()-started)*1000), result=result)
            summary['retrieval'].append(case)
            print(json.dumps({k: v for k, v in case.items() if k != 'result'}, ensure_ascii=False), flush=True)
    if args.llm:
        from harness.react import run
        for query, _ in [*CASES, ('你好，介绍一下你自己', '')]:
            result = run(query, 'hybrid')
            summary['agent'].append(dict(query=query, result=result))
            print(json.dumps(dict(query=query, ok=result['ok'], tool_calls=len(result['tool_calls']),
                                  usage=result['usage'], total_ms=result['total_ms']), ensure_ascii=False), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    if any(not r['ok'] for r in summary['retrieval']) or any(not r['result']['ok'] for r in summary['agent']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
