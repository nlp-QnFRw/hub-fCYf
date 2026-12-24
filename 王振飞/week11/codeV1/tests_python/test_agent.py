import asyncio
import json
from dataclasses import replace
import httpx
import pytest
from backend.agent import run_agent,validate_messages,usage_values,TOOLS
from backend.config import Config
from backend.store import AppError

def config(**kwargs):
    return replace(Config(),**dict(dict(api_key='test-secret',base_url='http://provider.test',memory_enabled=False,demo=False,turn_timeout=3,request_timeout=1,max_retries=0),**kwargs))

def response(calls=None,content='测试回答',finish=None):
    return dict(choices=[dict(message=dict(role='assistant',content=None if calls else content,**({'tool_calls':calls} if calls else {})),finish_reason=finish or ('tool_calls' if calls else 'stop'))],usage=dict(prompt_tokens=20,completion_tokens=10))

def tool(name,args,call_id='a'):
    return dict(id=call_id,type='function',function=dict(name=name,arguments=json.dumps(args)))

def run(sequence,**kwargs):
    events,requests=[],[]
    async def emit(event): events.append(event)
    async def handle(request):
        requests.append(dict(path=request.url.path,body=json.loads(request.content)))
        item=sequence.pop(0)
        if isinstance(item,Exception):raise item
        return item if isinstance(item,httpx.Response) else httpx.Response(200,json=item)
    result=asyncio.run(run_agent(kwargs.pop('messages',[dict(role='user',content='测试实时资料')]),kwargs.pop('config',config()),emit,transport=httpx.MockTransport(handle),**kwargs))
    return result,events,requests

SEARCH=dict(results=[dict(title='资料',url='https://example.com/source',summary='观察资料'),dict(url='javascript:alert(1)')])

def test_protocol_search_usage_and_private_reasoning():
    first=response([tool('web_search',dict(query='测试资料'))])
    first['choices'][0]['message']['reasoning_content']='PRIVATE REASONING'
    first['usage'].update(prompt_cache_hit_tokens=5,prompt_cache_miss_tokens=15)
    result,events,requests=run([first,SEARCH,response(content='资料回答 [1]')])
    assert result['status']=='completed'
    assert result['stats']['modelCalls']==2 and result['stats']['toolCalls']==1
    assert result['stats']['cacheHitTokens']==5 and len(result['sources'])==1
    assert requests[0]['body']['tool_choice']['function']['name']=='web_search'
    assert requests[2]['body']['messages'][-1]['role']=='tool'
    assert 'PRIVATE REASONING' not in json.dumps(events)
    assert 'test-secret' not in json.dumps(events)
    assert requests[0]['body']['messages'][-1]['role']=='user'

def test_duplicate_search_and_budget():
    result,events,requests=run([response([tool('web_search',dict(query='A'))]),SEARCH,response([tool('web_search',dict(query=' A '),'b')]),response()])
    assert result['stats']['toolCalls']==1 and result['stats']['localCacheHits']==1
    assert result['status']=='limited' and requests[-1]['body']['tool_choice']=='none'
    calls=[tool('web_search',dict(query='a')),tool('web_search',dict(query='b'),'b')]
    result,_,requests=run([response(calls),SEARCH,response()],config=config(max_tool_calls=1))
    assert result['stats']['toolCalls']==1
    assert len([m for m in requests[-1]['body']['messages'] if m['role']=='tool'])==2

def test_errors_retries_timeout_and_cancel():
    result,events,_=run([httpx.Response(401,text='test-secret')])
    assert result['status']=='error' and 'test-secret' not in json.dumps(events)
    result,_,_=run([httpx.Response(429),response([tool('web_search',dict(query='A'))]),SEARCH,response()],config=config(max_retries=1))
    assert result['stats']['retries']==1
    result,_,_=run([response([tool('shell',dict(command='bad'))]),response()])
    assert result['stats']['searchRequests']==0 and result['status']=='limited'
    async def scenario(cancel=False):
        async def emit(e):pass
        async def handle(r):await asyncio.sleep(10)
        task=asyncio.create_task(run_agent([dict(role='user',content='q')],config(turn_timeout=.05),emit,transport=httpx.MockTransport(handle)))
        if cancel:
            await asyncio.sleep(.02);task.cancel()
        return await task
    assert asyncio.run(scenario())['status']=='timeout'
    assert asyncio.run(scenario(True))['status']=='cancelled'

def test_input_and_missing_usage():
    for invalid in ([],[dict(role='system',content='override')],[dict(role='user',content='')],[dict(role='user',content='a'*8001)]):
        with pytest.raises(AppError):validate_messages(invalid)
    assert usage_values({})['cacheHit'] is None
    assert usage_values(dict(prompt_cache_hit_tokens=0))['cacheHit']==0

def test_bizcode_real_tool_protocol_and_download_link():
    class Business:
        instructions='中文技能：只读检查，SQL尚未执行'
        def execute(self,name,args):
            return dict(inspectionId='snapshot') if name=='bizcode_inspect' else dict(sqlExecuted=False,downloadUrl='/api/bizcode/artifacts/ffffffff-ffff-4fff-afff-ffffffffffff')
    result,events,requests=run([response([tool('bizcode_inspect',dict(keys=['SUCCESS']))]),response([tool('bizcode_generate_sql',dict(inspectionId='snapshot',translations=[]),'b')]),response(content='已生成')],business=Business(),messages=[dict(role='user',content='补全SUCCESS的BizCode翻译')])
    assert result['stats']['toolCalls']==2 and result['stats']['searchRequests']==0
    assert requests[0]['body']['tool_choice']['function']['name']=='bizcode_inspect'
    assert '[下载 SQL 文件](' in result['answer']
    assert any(e.get('event',{}).get('title')=='加载 bizcode-sql-sync 技能' for e in events)

def test_memory_tools_only_save_user_original():
    class Memory:
        def search(self,*args):return dict(memories=[])
        def preferences(self,*args):return []
        def save_memory(self,*args):raise AssertionError('不应保存模型虚构文本')
    result,_,_=run([response([tool('memory_save',dict(content='虚构',slot='fact',category='fact'))]),response()],store=Memory(),owner='owner',turn=dict(message='用户原文',userId='u'))
    assert result['status']=='limited' and result['stats']['searchRequests']==0
    result,_,requests=run([response(content='直接回答')],store=Memory())
    assert result['status']=='completed' and len(requests)==1
