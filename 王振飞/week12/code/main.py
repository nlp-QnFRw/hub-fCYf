"""中医问答与无需 LLM 的检索入口。"""
import argparse
import json

from config import ROOT


def main():
    parser = argparse.ArgumentParser(description='中医知识库 RAG / Function Calling')
    parser.add_argument('question')
    parser.add_argument('--retrieval-mode', '--mode', choices=['vector', 'bm25', 'hybrid'], default='hybrid')
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--search-only', action='store_true', help='只检索原文，不调用 LLM')
    parser.add_argument('--json', action='store_true')
    parser.add_argument('--subagent', action='store_true', help='允许委派独立检索任务')
    args = parser.parse_args()
    if args.search_only:
        from tools.tcm import search_tcm
        result = search_tcm(args.question, mode=args.retrieval_mode, top_k=args.top_k)
    else:
        from agent import run
        result = run(args.question, args.retrieval_mode, args.top_k, allow_subagent=args.subagent)
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result.get('answer', result.get('content')))
    return 1 if result.get('ok') is False else 0


if __name__ == '__main__':
    raise SystemExit(main())
