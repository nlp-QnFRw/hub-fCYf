import { API_BASE } from './config.js';

const $ = selector => document.querySelector(selector);
const uuid = () => crypto.randomUUID();
const state = { health:null, chats:[], current:null, busy:false, abort:null, panel:null, trace:null, password:sessionStorage.getItem('seek-password') || '' };
const statusText = { completed:'已完成',limited:'已触发保护',cancelled:'已停止',timeout:'已超时',error:'未完成',demo:'离线演示',running:'正在探索' };
$('#password').value=state.password;
function el(tag,className,text) { const node=document.createElement(tag); if(className)node.className=className; if(text!==undefined)node.textContent=String(text); return node; }
function button(text,action,className='') { const node=el('button',className,text); node.type='button'; node.onclick=action; return node; }
function error(message='') { $('#error').textContent=message; $('#error').hidden=!message; }
async function api(path,options={}) {
  const response=await fetch(API_BASE+path,{ credentials:'include',...options,headers:{'Content-Type':'application/json',...(state.password?{Authorization:`Bearer ${state.password}`} : {}),...options.headers} });
  const data=await response.json();
  if(!response.ok)throw new Error(data.error || `请求失败（${response.status}）`);
  return data;
}
async function act(fn) { error(); try { await fn(); } catch(e) { error(e.message); } }
function current() { return state.chats.find(c=>c.id===state.current); }
function newChat() { if(state.busy)return; const chat={id:uuid(),title:'新的对话',messages:[],loaded:true}; state.chats.unshift(chat);state.current=chat.id;state.panel=null;render();$('#question').focus(); }
function localSave() { if(!state.health?.memory?.enabled)localStorage.setItem('seek-chats',JSON.stringify(state.chats.slice(0,20))); }
function controls() { $('#send').hidden=state.busy;$('#stop').hidden=!state.busy;$('#send').disabled=!$('#question').value.trim()||!state.health?.configured;$('#new-chat').disabled=state.busy;$('#count').textContent=`${$('#question').value.length}/4000`; }
function renderChats() {
  $('#chats').replaceChildren();
  for(const chat of state.chats){
    const row=el('div','chat-row'+(chat.id===state.current?' active':''));
    const select=button('◦  '+chat.title,()=>act(async()=>{if(state.busy)return; if(!chat.loaded&&state.health?.memory?.enabled)Object.assign(chat,(await api(`/api/conversations/${chat.id}`)).conversation);state.current=chat.id;state.panel=null;render();$('.sidebar').classList.remove('open');}));
    select.disabled=state.busy;const remove=button('×',()=>act(async()=>{if(state.busy||!confirm('删除此会话及其来源记忆？'))return;if(state.health?.memory?.enabled&&chat.messages.length)await api(`/api/conversations/${chat.id}`,{method:'DELETE'});state.chats=state.chats.filter(c=>c.id!==chat.id);if(state.current===chat.id)state.current=state.chats[0]?.id;if(!state.chats.length)newChat();localSave();render();}));
    remove.setAttribute('aria-label','删除'+chat.title);remove.disabled=state.busy;row.append(select,remove);$('#chats').append(row);
  }
}
async function downloadSql(href) {
  const response=await fetch(API_BASE+href,{credentials:'include',headers:state.password?{Authorization:`Bearer ${state.password}`}:{}});
  if(!response.ok)throw new Error('SQL 下载失败，请检查浏览器身份和访问口令');
  const url=URL.createObjectURL(await response.blob()),a=el('a');a.href=url;a.download=`bizcode-${href.split('/').at(-1)}.sql`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
// Construct nodes with textContent. Model text is never inserted as HTML.
function inline(text,parent) {
  const pattern=/(`[^`\n]+`|\*\*[^*\n]+\*\*|\[[^\]\n]+\]\([^\s)]+\))/g;
  let start=0;
  for(const match of text.matchAll(pattern)){
    parent.append(document.createTextNode(text.slice(start,match.index)));
    const token=match[0];
    if(token.startsWith('`'))parent.append(el('code','',token.slice(1,-1)));
    else if(token.startsWith('**'))parent.append(el('strong','',token.slice(2,-2)));
    else {
      const parts=token.match(/^\[([^\]]+)\]\(([^)]+)\)$/),href=parts[2],a=el('a','',parts[1]);
      if(/^\/api\/bizcode\/artifacts\/[a-f0-9-]{36}$/i.test(href)){a.href=API_BASE+href;a.onclick=e=>{e.preventDefault();act(()=>downloadSql(href));};}
      else {try{const url=new URL(href);if(['http:','https:'].includes(url.protocol)){a.href=url.href;a.target='_blank';a.rel='noopener noreferrer';}}catch{}}
      parent.append(a);
    }
    start=match.index+token.length;
  }
  parent.append(document.createTextNode(text.slice(start)));
}
function markdown(text){
  const root=el('div','markdown'),lines=String(text||'').split('\n');
  for(let i=0;i<lines.length;i++){
    const line=lines[i];
    if(line.startsWith('```')){let code=[];while(++i<lines.length&&!lines[i].startsWith('```'))code.push(lines[i]);const pre=el('pre');pre.append(el('code','',code.join('\n')));root.append(pre);continue;}
    if(!line.trim())continue;
    if(line.includes('|')&&i+1<lines.length&&/^\s*\|?\s*:?-{3,}/.test(lines[i+1])){
      const table=el('table'),wrap=el('div','table-wrap');let rowIndex=0;
      const cellParts=s=>s.trim().replace(/^\||\|$/g,'').split('|').map(s=>s.trim());
      while(i<lines.length&&lines[i].includes('|')){if(rowIndex!==1){const row=el('tr');for(const cell of cellParts(lines[i])){const td=el(rowIndex===0?'th':'td');inline(cell,td);row.append(td);}table.append(row);}rowIndex++;i++;}
      i--;wrap.append(table);root.append(wrap);continue;
    }
    const heading=line.match(/^(#{1,4})\s+(.+)$/);
    if(heading){const node=el('h'+(heading[1].length+1));inline(heading[2],node);root.append(node);continue;}
    const list=line.match(/^\s*(?:[-*]|\d+\.)\s+(.+)$/);
    if(list){let ul=root.lastElementChild;if(!ul||ul.tagName!=='UL'){ul=el('ul');root.append(ul);}const li=el('li');inline(list[1],li);ul.append(li);continue;}
    const p=el('p');inline(line,p);root.append(p);
  }
  return root;
}
function renderMessages(scroll=false){
  const host=$('#messages');host.replaceChildren();const chat=current();
  if(!chat?.messages.length){
    const welcome=el('div','welcome');welcome.append(el('div','welcome-symbol','✳'),el('div','overline','YOUR CURIOUS COMPANION'));
    const h=el('h1','', '世界很大，');h.append(el('span','','尽管问。'));welcome.append(h,el('p','','从一个好奇开始，查资料、读记忆、连接你的业务。'));
    const suggestions=el('div','suggestions');for(const prompt of ['最近有哪些值得关注的 AI 新进展？','检查 SUCCESS 的 BizCode 三语言翻译是否齐全','记住：回答优先用中文，示例用 Python','帮我补全 COMPLETED_CAN_NOT_EDIT 的 BizCode 三语言翻译，生成 SQL，不执行。']){const b=button('',()=>{$('#question').value=prompt;controls();$('#question').focus();});b.append(el('span','','✧'),document.createTextNode(prompt));suggestions.append(b);}welcome.append(suggestions,el('div','welcome-features','按需联网　·　跨会话记忆　·　过程可查'));host.append(welcome);return;
  }
  for(const message of chat.messages){
    if(message.role==='user'){const row=el('div','user-message');row.append(el('div','',message.content));host.append(row);continue;}
    const article=el('article','assistant-message'),body=el('div','answer-body'),label=el('div','answer-label','寻知');label.append(el('span','',statusText[message.status]||''));body.append(label);
    if(message.status==='running')body.append(el('div','busy-text',message.trace?.at(-1)?.title||'正在连接服务…'));else body.append(markdown(message.content));
    if(message.sources?.length){const details=el('details','sources');details.append(el('summary','',`参考来源 · ${message.sources.length}`));for(const s of message.sources){try{const url=new URL(s.url);if(!['http:','https:'].includes(url.protocol))continue;const a=el('a','',`[${s.id}] ${s.title}`);a.href=url.href;a.target='_blank';a.rel='noopener noreferrer';details.append(a);}catch{}}body.append(details);}
    body.append(button(`◷ 查看调用轨迹　模型 ${message.stats?.modelCalls||0} · 工具 ${message.stats?.toolCalls||0}`,()=>{state.panel='trace';state.trace=message.id;renderPanel();},'trace-button'));
    article.append(el('span','assistant-avatar','✳'),body);host.append(article);
  }
  if(scroll)host.scrollTop=host.scrollHeight;
}
function jsonDetail(title,value){const d=el('details','json-detail');d.append(el('summary','',title),el('pre','',JSON.stringify(value,null,2)));return d;}
function exportTrace(message){const url=URL.createObjectURL(new Blob([JSON.stringify({status:message.status,stats:message.stats,events:message.trace},null,2)],{type:'application/json'}));const a=el('a');a.href=url;a.download='agent-trace.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function renderPanel(){
  $('#panel').hidden=!state.panel;if(!state.panel)return;
  const host=$('#panel-body');host.replaceChildren();
  if(state.panel==='memory'){$('#panel-title').textContent='长期记忆';void loadMemories();return;}
  $('#panel-title').textContent='Agent 执行详情';const message=current()?.messages.find(m=>m.id===state.trace);if(!message)return;
  const stats=message.stats||{},box=el('div','stats');
  for(const [key,name] of [['agentSteps','步骤'],['modelCalls','模型'],['toolCalls','工具'],['searchRequests','搜索'],['promptTokens','输入 Token'],['completionTokens','输出 Token']])box.append(el('span','',`${name} ${stats[key]??0}`));
  box.append(el('span','',`模型缓存命中 ${stats.cacheReportedCalls?stats.cacheHitTokens:'未返回'}`));host.append(box,button('导出轨迹 JSON ↓',()=>exportTrace(message)));
  for(const event of message.trace||[]){const row=el('div','trace-event '+event.status);row.append(el('div','phase',`${event.phase} · STEP ${event.step} · ${event.status}`),el('div','trace-title',event.title));if(event.detail)row.append(el('p','',event.detail));if(event.arguments)row.append(jsonDetail('工具参数',event.arguments));if(event.request)row.append(jsonDetail('模型输入 / 请求',event.request));if(event.response){row.append(jsonDetail('工具观察 / 模型输出',event.response));if(event.response.downloadUrl)row.append(button('下载 SQL',()=>act(()=>downloadSql(event.response.downloadUrl))));}if(event.usage)row.append(jsonDetail('Token 与缓存明细',event.usage));host.append(row);}
}
let memoryGeneration=0;
async function loadMemories(query=''){
  const generation=++memoryGeneration;const host=$('#panel-body');host.replaceChildren(el('p','memory-note','正在读取记忆…'));
  try{
    const data=query?await api('/api/memories/search',{method:'POST',body:JSON.stringify({query})}):await api('/api/memories');
    if(generation!==memoryGeneration||state.panel!=='memory')return;
    host.replaceChildren(el('p','memory-note','输入“记住：……”可跨对话保存。记忆支持更正和删除，请勿保存密码或密钥。'));
    const add=el('form','memory-form'),draft=el('textarea');draft.maxLength=2000;draft.placeholder='例如：回答用中文，代码示例优先用 Python';draft.setAttribute('aria-label','新增记忆');add.append(draft,button('添加记忆',()=>act(async()=>{await api('/api/memories',{method:'POST',body:JSON.stringify({content:draft.value,category:'explicit'})});await loadMemories();})));add.onsubmit=e=>e.preventDefault();host.append(add);
    const search=el('form','memory-form'),input=el('input');input.maxLength=500;input.placeholder='按意思搜索记忆';input.setAttribute('aria-label','检索记忆');input.value=query;const go=button('检索',()=>loadMemories(input.value));search.append(input,go,button('全部',()=>loadMemories()));search.onsubmit=e=>{e.preventDefault();void loadMemories(input.value);};host.append(search);
    if(data.mode)host.append(el('p','memory-note',`检索方式：${data.mode}`));
    if(!data.memories.length)host.append(el('p','memory-note','没有找到记忆。'));
    for(const item of data.memories){const card=el('article','memory-card');card.append(el('small','',`${item.category} · ${item.indexed?'已生成向量':'向量待生成'}`),el('p','',item.content),el('small','',`${new Date(item.updatedAt).toLocaleString()} · 来源 ${item.sources?.length||0} 条`));const actions=el('div');actions.append(button('修改',()=>{const content=prompt('修改记忆',item.content);if(content?.trim()&&content!==item.content)act(async()=>{await api(`/api/memories/${item.id}`,{method:'PATCH',body:JSON.stringify({content})});await loadMemories();});}),button('删除',()=>{if(confirm('删除这条记忆及其向量？'))act(async()=>{await api(`/api/memories/${item.id}`,{method:'DELETE'});await loadMemories();});}));card.append(actions);host.append(card);}
  }catch(e){if(generation===memoryGeneration&&state.panel==='memory')host.replaceChildren(el('p','notice error',e.message));}
}
function render(scroll=false){renderChats();renderMessages(scroll);renderPanel();controls();}
async function send(event){
  event?.preventDefault();if(state.busy||!$('#question').value.trim()||!state.health?.configured)return;
  error();if(!current())newChat();const chat=current(),question=$('#question').value.trim(),previous=chat.messages.filter(m=>m.status!=='running');
  const assistant={id:uuid(),role:'assistant',content:'',status:'running',trace:[],sources:[],stats:{}};
  chat.messages.push({id:uuid(),role:'user',content:question},assistant);chat.loaded=true;if(chat.title==='新的对话')chat.title=question.slice(0,20);
  $('#question').value='';state.busy=true;state.abort=new AbortController();render(true);let done=false;
  try{
    const history=previous.slice(-10).map(m=>({role:m.role,content:m.content.slice(0,8000)}));while(history.reduce((n,m)=>n+m.content.length,question.length)>35000)history.splice(0,2);
    const payload=state.health.memory.enabled?{conversationId:chat.id,clientMessageId:uuid(),message:question}:{messages:[...history,{role:'user',content:question}]};
    const response=await fetch(API_BASE+'/api/chat',{method:'POST',credentials:'include',headers:{'Content-Type':'application/json',...(state.password?{Authorization:`Bearer ${state.password}`}:{})},body:JSON.stringify(payload),signal:state.abort.signal});
    if(!response.ok){const data=await response.json();throw new Error(data.error||'请求失败');}
    const reader=response.body.getReader(),decoder=new TextDecoder();let buffer='';
    function handle(line){if(!line.trim())return;const event=JSON.parse(line);if(event.type==='accepted'){chat.persisted=true;assistant.id=event.assistantId;chat.messages.at(-2).id=event.userId;}if(event.type==='trace'){const index=assistant.trace.findIndex(e=>e.id===event.event.id);if(index<0)assistant.trace.push(event.event);else assistant.trace[index]=event.event;}if(event.type==='sources')assistant.sources=event.sources;if(event.stats)assistant.stats=event.stats;if(event.type==='error')throw new Error(event.error);if(event.type==='done'){Object.assign(assistant,{content:event.answer,status:event.status,stats:event.stats,sources:event.sources||[]});done=true;}renderMessages(true);if(state.panel==='trace')renderPanel();}
    while(true){const part=await reader.read();buffer+=decoder.decode(part.value||new Uint8Array(),{stream:!part.done});let at;while((at=buffer.indexOf('\n'))>=0){handle(buffer.slice(0,at));buffer=buffer.slice(at+1);}if(part.done){if(buffer.trim())handle(buffer);break;}}
    if(!done)throw new Error('连接提前结束，请刷新会话查看保存状态');
  }catch(e){if(!done){assistant.status=state.abort.signal.aborted?'cancelled':'error';assistant.content=state.abort.signal.aborted?'本轮已停止。':`本轮未完成：${e.message}`;for(const t of assistant.trace)if(t.status==='running'){t.status='failed';t.detail='连接中断或已停止';}}}
  finally{state.busy=false;state.abort=null;localSave();render(true);$('#question').focus();}
}
async function load(){
  const health=await api('/api/health');state.health=health;$('#model').textContent=health.model;$('#auth').hidden=!health.authRequired;$('#connection').textContent=health.configured?'● 服务已就绪':'等待 API Key';$('#memory-toggle').hidden=!health.memory.enabled;
  if(health.memory.enabled){state.chats=(await api('/api/conversations')).conversations;state.current=state.chats[0]?.id;if(state.current)Object.assign(state.chats[0],(await api(`/api/conversations/${state.current}`)).conversation);}
  else {try{const saved=JSON.parse(localStorage.getItem('seek-chats'));state.chats=Array.isArray(saved)?saved.filter(c=>c&&typeof c.id==='string'&&typeof c.title==='string'&&Array.isArray(c.messages)):[];}catch{state.chats=[];}for(const c of state.chats)for(const m of c.messages)if(m.status==='running'){m.status='cancelled';m.content='页面已刷新，本轮中断。';}state.current=state.chats[0]?.id;}
  let legacy;try{legacy=JSON.parse(localStorage.getItem('seek-chats'));}catch{}$('#legacy').hidden=!(health.memory.enabled&&Array.isArray(legacy)&&legacy.length);
  if(!state.chats.length)newChat();else render(true);
}
$('#composer').onsubmit=send;$('#question').oninput=controls;$('#question').onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();void send();}};
$('#new-chat').onclick=newChat;$('#stop').onclick=()=>state.abort?.abort();$('#panel-close').onclick=()=>{state.panel=null;renderPanel();};$('#memory-toggle').onclick=()=>{state.panel=state.panel==='memory'?null:'memory';renderPanel();};$('#menu').onclick=()=>$('.sidebar').classList.toggle('open');
$('#connect').onclick=()=>act(async()=>{state.password=$('#password').value;sessionStorage.setItem('seek-password',state.password);await load();});$('#password').onkeydown=e=>{if(e.key==='Enter')$('#connect').click();};
$('#import').onclick=()=>act(async()=>{const conversations=JSON.parse(localStorage.getItem('seek-chats')||'[]');await api('/api/conversations/import',{method:'POST',body:JSON.stringify({conversations})});await load();$('#legacy').hidden=true;});
act(load);
