"""与参考工程相同的 Function Calling 注册入口。"""
from tools.tcm import search_tcm

TOOL_IMPLS = {'search_tcm': search_tcm}
TOOL_SPECS = [{
    'type': 'function',
    'function': {
        'name': 'search_tcm',
        'description': '检索本地 zyzydev 中医知识库，返回中药、方剂、性味归经、功效主治、配伍禁忌、'
                       '中医术语、针灸穴位、辨证、古籍条文、医案和食疗的原文及来源。'
                       '用户问到这些知识时必须调用，包括只出现药名、方名或穴位名的问句。'
                       '一般聊天、编程、天气、金融及无中医语境的其他问题不调用。'
                       '结果为空时说明未找到，不编造来源。',
        'parameters': {
            'type': 'object',
            'properties': {
                'query': {'type': 'string', 'description': '包含药名、方名、症候或中医知识点的完整检索问句'},
                'mode': {'type': 'string', 'enum': ['vector', 'bm25', 'hybrid'], 'description': '默认 hybrid；vector=语义，bm25=关键词，hybrid=RRF 融合'},
                'top_k': {'type': 'integer', 'minimum': 1, 'maximum': 10, 'description': '返回原文片段数，默认5'},
                'vector_weight': {'type': 'number', 'minimum': 0, 'maximum': 1, 'description': '混合检索中向量权重，默认0.5'},
                'min_vector_score': {'type': 'number', 'minimum': -1, 'maximum': 1, 'description': '向量余弦分数下限，默认0.35，需按语料评估调整'},
            },
            'required': ['query'], 'additionalProperties': False,
        },
    },
}]


def get_python_schema():
    return TOOL_SPECS


def dispatch(name, args):
    if name not in TOOL_IMPLS:
        return dict(ok=False, content=f'未知工具：{name}', error_type='bad_args', data=None, latency_ms=0)
    if not isinstance(args, dict):
        return dict(ok=False, content='工具参数必须是 JSON 对象', error_type='bad_args', data=None, latency_ms=0)
    try:
        return TOOL_IMPLS[name](**args)
    except TypeError as exc:
        return dict(ok=False, content=f'参数错误：{exc}', error_type='bad_args', data=None, latency_ms=0)
