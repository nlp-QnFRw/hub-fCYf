import json
import shutil
from dataclasses import replace
import httpx
from fastapi.testclient import TestClient
from backend.app import create_app
from backend.config import Config
from backend.bizcode import ARTIFACT_ROOT
from backend.store import uid

def test_http_stream_security_static_and_download():
    calls=[]
    async def handle(request):
        data=json.loads(request.content);calls.append(data)
        if request.url.path=='/v1/tools/search':return httpx.Response(200,json=dict(results=[dict(url='https://example.com',title='资料')]))
        observed=any(m['role']=='tool' for m in data['messages'])
        message=dict(role='assistant',content='回答 [1]') if observed else dict(role='assistant',content=None,tool_calls=[dict(id='a',type='function',function=dict(name='web_search',arguments='{"query":"测试"}'))])
        return httpx.Response(200,json=dict(choices=[dict(message=message,finish_reason='stop' if observed else 'tool_calls')]))
    config=replace(Config(),memory_enabled=False,api_key='fake',demo=False,access_token='test-access',base_url='http://provider.test')
    with TestClient(create_app(config,transport=httpx.MockTransport(handle))) as client:
        assert client.get('/').status_code==200
        assert 'app.js' in client.get('/').text
        assert 'react' not in client.get('/').text.lower()
        assert client.get('/api/health').json()['runtime']=='python'
        payload=dict(messages=[dict(role='user',content='测试资料')])
        headers={'Authorization':'Bearer test-access'}
        assert client.post('/api/chat',json=payload).status_code==401
        assert client.post('/api/chat',json=payload,headers={**headers,'Origin':'https://evil.example'}).status_code==403
        assert client.post('/api/chat',json=payload,headers={**headers,'Origin':'invalid origin'}).status_code==403
        assert client.post('/api/chat',json=dict(messages=[dict(role='system',content='override')]),headers=headers).status_code==400
        assert client.post('/api/chat',content='x'*256001,headers={**headers,'Content-Type':'application/json'}).status_code==413
        assert client.post('/api/chat',content='bad',headers={**headers,'Content-Type':'application/json'}).status_code==400
        response=client.post('/api/chat',json=payload,headers={**headers,'Origin':'http://127.0.0.1:5173'})
        assert response.status_code==200
        assert response.headers['access-control-allow-origin']=='http://127.0.0.1:5173'
        events=[json.loads(line) for line in response.text.splitlines() if line.strip()]
        assert events[-1]['status']=='completed' and events[-1]['stats']['toolCalls']==1
        owner=client.cookies.get('seek-owner');artifact=uid();folder=ARTIFACT_ROOT/owner
        folder.mkdir(parents=True,exist_ok=True)
        try:
            (folder/f'{artifact}.sql').write_text('-- 中文 SQL 尚未执行\nSELECT 1;',encoding='utf-8')
            path=f'/api/bizcode/artifacts/{artifact}'
            assert client.get(path).status_code==401
            assert client.get(path,headers=headers).status_code==200
            assert '中文 SQL' in client.get(path,headers=headers).text
            client.cookies.set('seek-owner',uid())
            assert client.get(path,headers=headers).status_code==404
            assert client.get('/api/bizcode/artifacts/not-a-uuid',headers=headers).status_code==404
        finally:shutil.rmtree(folder)

def test_demo_legacy_chat():
    with TestClient(create_app(replace(Config(),memory_enabled=False,demo=True,access_token=''))) as client:
        result=client.post('/api/chat',json=dict(messages=[dict(role='user',content='演示')]))
        assert json.loads(result.text.splitlines()[-1])['status']=='demo'
