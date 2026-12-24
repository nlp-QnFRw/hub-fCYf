import argparse
import asyncio
import sys
from .agent import persistent_turn,run_agent,dumps
from .bizcode import Bizcode
from .config import Config
from .embedding import Embedder
from .store import Store,uid,is_uuid

async def main():
    parser=argparse.ArgumentParser(description='寻知 Python Agent 命令行')
    parser.add_argument('--inspect',nargs='*',help='只读检查BizCode，不调用模型；空列表列枚举目录')
    parser.add_argument('question',nargs='*')
    args=parser.parse_args()
    config=Config()
    if args.inspect is not None:
        if not config.bizcode_root:
            parser.error('请设置 BIZCODE_PROJECT_ROOT')
        print(dumps(await asyncio.to_thread(Bizcode(config.bizcode_root,config.cli_owner_id).execute,'bizcode_inspect',dict(keys=args.inspect))))
        return
    if not is_uuid(config.cli_owner_id):
        parser.error('CLI_OWNER_ID 必须为UUID')
    store=Store(config,Embedder(config)) if config.memory_enabled else None
    if store:
        await asyncio.to_thread(store.init)
    chat_id=uid()
    history=[]
    async def emit(event):
        if event['type']=='trace' and event['event']['status']!='running':
            trace=event['event']
            print(f"[{trace['phase'].upper()} / step {trace['step']}] {trace['title']}",flush=True)
            response=trace.get('response') or {}
            if trace['kind']=='tool' and isinstance(response,dict) and response.get('file'):
                print('SQL 文件：'+response['file']+'（尚未执行）')
    try:
        question=' '.join(args.question)
        while True:
            if not question:
                question=await asyncio.to_thread(input,'\n你（/new 新会话，/exit 退出）：')
            if question.strip()=='/exit':
                break
            if question.strip()=='/new':
                chat_id=uid()
                history=[]
                question=''
                continue
            if question.strip():
                if store:
                    turn=await asyncio.to_thread(store.begin_turn,config.cli_owner_id,dict(conversationId=chat_id,clientMessageId=uid(),message=question[:4000]))
                    result=await persistent_turn(store,config.cli_owner_id,turn,config,emit)
                else:
                    messages=[*history[-10:],dict(role='user',content=question[:4000])]
                    result=await run_agent(messages,config,emit,owner=config.cli_owner_id)
                    history.extend([messages[-1],dict(role='assistant',content=result['answer'][:8000])])
                print('\n'+result['answer']+'\n状态：'+result['status'])
            if args.question:
                break
            question=''
    finally:
        if store:
            await asyncio.to_thread(store.close)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    try:
        asyncio.run(main())
    except (EOFError,KeyboardInterrupt):
        pass
