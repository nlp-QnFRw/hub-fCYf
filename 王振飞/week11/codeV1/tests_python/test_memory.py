import os
import asyncio
import json
from dataclasses import replace
import pytest
import psycopg
from psycopg.conninfo import make_conninfo
import httpx
from fastapi.testclient import TestClient
from backend.config import Config
from backend.store import Store,AppError,uid
from backend.agent import persistent_turn
from backend.app import create_app

class Embedder:
    info=dict(ready=True,dimension=1024,device='test')
    fail=False
    def embed(self,text,query=False):
        if self.fail:raise ValueError('test offline')
        return [1.0]+[0.0]*1023
    def close(self):pass

@pytest.mark.database
@pytest.mark.skipif(os.getenv('RUN_DB_TESTS')!='true',reason='set RUN_DB_TESTS=true')
def test_postgres_persistence_memory_http_recovery_and_owner_isolation():
    base=Config()
    schema='codex_py_test_'+uid().replace('-','')
    admin=psycopg.connect(base.database_url,autocommit=True)
    admin.execute(f'CREATE SCHEMA {schema}')
    config=replace(base,database_url=make_conninfo(base.database_url,options=f'-c search_path={schema},public'),memory_enabled=True,api_key='fake',access_token='',demo=False)
    embedder=Embedder()
    store=Store(config,embedder)
    try:
        store.init()
        owner,other,chat=uid(),uid(),uid()
        data=dict(conversationId=chat,clientMessageId=uid(),message='我喜欢 Python，请用中文回答')
        turn=store.begin_turn(owner,data)
        with pytest.raises(AppError):store.begin_turn(other,data)
        with pytest.raises(AppError):store.begin_turn(owner,{**data,'clientMessageId':uid()})
        memory=store.save_memory(owner,dict(content='我喜欢 Python',category='preference',slot='code.language'),turn['userId'])
        assert memory['indexed'] is False
        with pytest.raises(AppError):store.save_memory(owner,dict(content='模型编造',category='fact'),turn['userId'])
        with pytest.raises(AppError):store.save_memory(owner,dict(content='密码=root'))
        assert store.get_memories(other,[memory['id']])==[]
        assert store.search(owner,'Python')['memories'][0]['id']==memory['id']
        store.index_pending()
        assert store.list_memories(owner)[0]['indexed'] is True
        assert store.search(owner,'编程偏好')['mode']=='vector'
        trace=dict(id=uid(),kind='tool',phase='act',title='测试工具',step=1,status='running',at=1)
        store.trace(turn['runId'],trace)
        store.trace(turn['runId'],{**trace,'status':'completed','response':{'ok':True}})
        result=dict(answer='Python 示例',sources=[],status='completed',stats={'toolCalls':1},guard='')
        store.finish(turn,result)
        assert store.begin_turn(owner,data)['replay']['answer']=='Python 示例'
        with pytest.raises(AppError):store.begin_turn(owner,{**data,'message':'不同消息'})
        saved=store.get_chat(owner,chat)
        assert len(saved['messages'])==2 and len(saved['messages'][1]['trace'])==1
        assert saved['messages'][1]['trace'][0]['status']=='completed'
        updated=store.update_memory(owner,memory['id'],'我喜欢 Rust')
        assert updated['version']==2 and not updated['indexed']
        embedder.fail=True
        assert store.search(owner,'Rust')['mode']=='keyword-fallback'
        embedder.fail=False
        store.index_pending()
        # A stale indexing job cannot overwrite a newer version.
        with store.pool.connection() as c:
            c.execute('INSERT INTO memory_index_jobs(memory_id,version) VALUES(%s,1) ON CONFLICT(memory_id) DO UPDATE SET version=1',(memory['id'],))
        store.index_pending()
        assert store.list_memories(owner)[0]['version']==2
        for i in range(7):
            t=store.begin_turn(owner,dict(conversationId=chat,clientMessageId=uid(),message=f'问题{i}'))
            store.finish(t,{**result,'answer':f'回答{i}'})
        pending=store.begin_turn(owner,dict(conversationId=chat,clientMessageId=uid(),message='当前问题'))
        messages,summary=store.context(owner,pending)
        assert len(messages)==11 and '用户：' in summary
        store.finish(pending,result)
        # Restart recovery targets dead runs, preserving messages and memory.
        dead=store.begin_turn(owner,dict(conversationId=uid(),clientMessageId=uid(),message='中断消息'))
        with store.pool.connection() as c:c.execute('UPDATE agent_runs SET runner_pid=NULL WHERE id=%s',(dead['runId'],))
        store.init()
        assert store.get_chat(owner,dead['conversationId'])['messages'][-1]['status']=='cancelled'

        async def handler(request):
            body=json.loads(request.content)
            observed=any(m['role']=='tool' for m in body['messages'])
            message=dict(role='assistant',content='历史偏好：Rust') if observed else dict(role='assistant',content=None,tool_calls=[dict(id='m',type='function',function=dict(name='memory_search',arguments='{"query":"编程偏好"}'))])
            return httpx.Response(200,json=dict(choices=[dict(message=message,finish_reason='stop' if observed else 'tool_calls')]))
        with TestClient(create_app(config,supplied_store=store,transport=httpx.MockTransport(handler))) as client:
            client.cookies.set('seek-owner',owner)
            assert client.get('/api/conversations').status_code==200
            next_chat=uid()
            response=client.post('/api/chat',json=dict(conversationId=next_chat,clientMessageId=uid(),message='我以前的编程偏好是什么？'))
            events=[json.loads(line) for line in response.text.splitlines() if line.strip()]
            assert events[-1]['persisted'] is True and events[-1]['status']=='completed'
            assert 'Rust' in events[-1]['answer']
            assert client.get(f'/api/conversations/{next_chat}').json()['conversation']['messages'][-1]['content']==events[-1]['answer']
            client.cookies.set('seek-owner',other)
            assert client.get('/api/memories').json()['memories']==[]
            assert client.get(f'/api/conversations/{chat}').status_code==404
            client.cookies.set('seek-owner',owner)
            assert client.patch(f"/api/memories/{memory['id']}",json=dict(content='我喜欢 Java')).status_code==200
            assert client.delete(f"/api/memories/{memory['id']}").status_code==200
            old=uid()
            imported=dict(conversations=[dict(id=old,title='旧会话',messages=[dict(role='user',content='问题'),dict(role='assistant',content='回答')])])
            assert client.post('/api/conversations/import',json=imported).json()['imported']==1
            assert client.post('/api/conversations/import',json=imported).json()['imported']==0
        memory=store.save_memory(owner,dict(content='我喜欢 Python',category='preference'),turn['userId'])
        store.delete_chat(owner,chat)
        assert store.get_memories(owner,[memory['id']])==[]
        # Cancellation must persist the assistant termination before a final event.
        async def cancellation():
            t=store.begin_turn(owner,dict(conversationId=uid(),clientMessageId=uid(),message='挂起'))
            started=asyncio.Event()
            async def emit(e):pass
            async def hang(r):started.set();await asyncio.sleep(20)
            task=asyncio.create_task(persistent_turn(store,owner,t,config,emit,httpx.MockTransport(hang)))
            await asyncio.wait_for(started.wait(),timeout=5)
            task.cancel();result=await task
            assert result['status']=='cancelled'
            assert store.get_chat(owner,t['conversationId'])['messages'][-1]['status']=='cancelled'
        asyncio.run(cancellation())
    finally:
        store.close()
        admin.execute(f'DROP SCHEMA {schema} CASCADE')
        admin.close()
