"""与参考工程相同的 Function Calling 注册入口。"""
from tools.tcm import search_tcm

MAX_DELEGATIONS = 2
MAX_CHILD_SEARCHES = 2
CHILD_TOOLS = frozenset({'search_tcm'})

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


SUBAGENT_SPEC = {
    'type': 'function',
    'function': {
        'name': 'subagent',
        'description': '委派一个独立的中医资料检索任务，返回子代理摘要和原文。每个任务只研究一个对象。',
        'parameters': {
            'type': 'object',
            'properties': {'task': {'type': 'string', 'minLength': 1, 'maxLength': 500}},
            'required': ['task'], 'additionalProperties': False,
        },
    },
}


def get_python_schema(allow_subagent=False):
    if not allow_subagent:
        return TOOL_SPECS
    specs = []
    for spec in TOOL_SPECS:
        fn = spec['function']
        if fn['name'] == 'search_tcm':
            fn = {**fn, 'description': '直接检索中医知识库原文和来源。简单中医问题使用本工具，复杂比较可委派 subagent。'}
        specs.append({**spec, 'function': fn})
    return [*specs, SUBAGENT_SPEC]


def catalog():
    metadata = {
        'search_tcm': dict(title='知识库检索', direct=True, needs_index=True,
                           help='按关键词、向量或混合模式检索中医知识库，返回原文、出处及分数。',
                           limit=f'主代理按设置的轮数执行，每个子代理最多检索 {MAX_CHILD_SEARCHES} 次。'),
        'subagent': dict(title='并行子代理', delegation=True, needs_index=True,
                         help='将独立的检索任务交给子代理，取回摘要和原文供主代理汇总。',
                         limit=f'每次提问最多委派 {MAX_DELEGATIONS} 次。同轮任务并行执行，子代理不能继续委派。'),
    }
    result = []
    for spec in get_python_schema(True):
        fn = spec['function']
        name = fn['name']
        result.append(dict(name=name, parameters=fn['parameters'], child=name in CHILD_TOOLS,
                           **metadata.get(name, dict(title=name, help=fn.get('description', '')))))
    return result


def dispatch(name, args):
    if name not in TOOL_IMPLS:
        return dict(ok=False, content=f'未知工具：{name}', error_type='bad_args', data=None, latency_ms=0)
    if not isinstance(args, dict):
        return dict(ok=False, content='工具参数必须是 JSON 对象', error_type='bad_args', data=None, latency_ms=0)
    try:
        return TOOL_IMPLS[name](**args)
    except TypeError as exc:
        return dict(ok=False, content=f'参数错误：{exc}', error_type='bad_args', data=None, latency_ms=0)
