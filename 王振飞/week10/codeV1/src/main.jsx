import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import Markdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import './style.css';
import './readability.css';

const prompts = ['最近有哪些值得关注的 AI 新进展？', '帮我规划一次杭州周末旅行', 'React 中 useEffect 应该怎么用？', '为什么秋天的树叶会变黄？'];
const uid = () => crypto.randomUUID();
const emptyChat = () => ({ id: uid(), title: '新的对话', messages: [] });
function readChats() {
  try {
    const saved = JSON.parse(localStorage.getItem('seek-chats'));
    if (!Array.isArray(saved) || !saved.length || !saved.every(chat => typeof chat.id === 'string' && typeof chat.title === 'string' && Array.isArray(chat.messages) && chat.messages.every(message => typeof message.id === 'string' && ['user', 'assistant'].includes(message.role) && typeof message.content === 'string'))) return [emptyChat()];
    return saved.slice(0, 20).map(chat => ({ ...chat, messages: chat.messages.map(message => message.status === 'running' ? { ...message, status: 'cancelled', content: '页面已刷新，本轮生成已中断。', trace: (message.trace || []).map(event => event.status === 'running' ? { ...event, status: 'failed', detail: '页面已刷新' } : event) } : message) }));
  } catch { return [emptyChat()]; }
}
const statusText = { completed: '已完成', limited: '已触发保护', cancelled: '已停止', timeout: '已超时', error: '未完成', demo: '离线演示' };
function Icon({ name, size = 20 }) {
  const paths = { plus: 'M12 5v14M5 12h14', arrow: 'm6 12 6-6 6 6M12 6v13', chat: 'M21 11a8 8 0 0 1-8 8H5l-3 3V11a9 9 0 0 1 19 0Z', globe: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM3 12h18M12 3c5 5 5 13 0 18-5-5-5-13 0-18Z', spark: 'm12 3 2.5 6.5L21 12l-6.5 2.5L12 21l-2.5-6.5L3 12l6.5-2.5Z', clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM12 7v5l3 2', menu: 'M4 6h16M4 12h16M4 18h16', close: 'm6 6 12 12M6 18 18 6', trash: 'M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5M14 11v5' };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name] || paths.spark}/></svg>;
}
function Stats({ stats }) { return <div className="stats"><span>Agent 步数 <b>{stats?.agentSteps || 0}</b></span><span>模型 <b>{stats?.modelCalls || 0}</b> 次</span><span>工具 <b>{stats?.toolCalls || 0}</b> 次</span><span>搜索请求 <b>{stats?.searchRequests || 0}</b> 次</span><span>重试 <b>{stats?.retries || 0}</b> 次</span><span>{((stats?.elapsedMs || 0) / 1000).toFixed(1)} s</span></div>; }
const metric = value => value == null ? '未返回' : value.toLocaleString();
function JsonDetail({ title, value, open = false }) {
  if (value === undefined) return null;
  return <details className="json-detail" open={open || undefined}><summary>{title}</summary><pre>{typeof value === 'string' ? value : JSON.stringify(value, null, 2)}</pre></details>;
}
function Trace({ message }) {
  const [filter, setFilter] = useState('all');
  const events = message.trace || [];
  const visible = events.filter(event => filter === 'all' || (filter === 'model' ? event.kind === 'model' : ['tool', 'search', 'result'].includes(event.kind)));
  const stats = message.stats || {};
  function download() {
    const blob = new Blob([JSON.stringify({ status: message.status, stats, events }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob), link = document.createElement('a'); link.href = url; link.download = 'agent-trace.json'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return <div className="trace-content"><Stats stats={stats}/>
    <div className="usage-summary"><div><span>输入 Token</span><strong>{metric(stats.promptTokens)}</strong></div><div><span>输出 Token</span><strong>{metric(stats.completionTokens)}</strong></div><div><span>模型缓存命中</span><strong>{stats.cacheReportedCalls ? metric(stats.cacheHitTokens) : '未返回'}</strong></div><div><span>模型缓存未命中</span><strong>{stats.cacheMissReportedCalls ? metric(stats.cacheMissTokens) : '未返回'}</strong></div></div>
    <div className="cache-explanation">模型缓存：上游报告的输入 Token 缓存 · 搜索结果复用：{stats.localCacheHits || 0} 次。未返回字段不计作 0。</div>
    <div className="trace-toolbar"><div role="group" aria-label="筛选轨迹">{[['all','全部'],['model','模型'],['tool','工具']].map(([value,label]) => <button key={value} className={filter === value ? 'active' : ''} onClick={() => setFilter(value)}>{label}</button>)}</div><button onClick={download}>导出 JSON ↓</button></div>
    <div className="timeline">{visible.map((event,index) => <div className={`trace-event ${event.status} kind-${event.kind}`} key={event.id}><span className="trace-dot"/><div>
      <div className="phase-label">{event.phase || event.kind} · STEP {event.step || 0}<span>{event.status === 'running' ? '进行中' : event.status === 'failed' ? '失败' : '完成'}</span></div>
      <div className="trace-title">{event.title}<small>{event.durationMs != null ? `${(event.durationMs / 1000).toFixed(2)}s` : `${(event.at / 1000).toFixed(2)}s`}</small></div>
      {event.detail && <p>{event.detail}</p>}
      {(event.attempt || event.httpStatus || event.toolCallId) && <div className="request-meta">{event.attempt && <span>尝试 {event.attempt}</span>}{event.httpStatus && <span>HTTP {event.httpStatus}</span>}{event.toolCallId && <span title={event.toolCallId}>ID: {event.toolCallId}</span>}</div>}
      {event.usage && <div className="call-usage"><span>输入 <b>{metric(event.usage.input)}</b></span><span>输出 <b>{metric(event.usage.output)}</b></span><span>缓存命中 <b>{metric(event.usage.cacheHit)}</b></span><span>未命中 <b>{metric(event.usage.cacheMiss)}</b></span><span className="cache-state">{event.usage.cacheHit == null ? '缓存状态未知' : event.usage.cacheHit > 0 ? '已命中模型缓存' : '未命中模型缓存'}</span></div>}
      {event.cache && <div className="cache-state">{event.cache === 'hit' ? '搜索缓存命中 · 复用本轮结果，无 HTTP 请求' : '搜索缓存未命中 · 执行真实请求'}</div>}
      <JsonDetail title="工具调用参数" value={event.arguments} open/>
      {event.request?.body?.messages && <JsonDetail title={`提示词与输入消息 · ${event.request.body.messages.length} 条`} value={event.request.body.messages}/>}
      <JsonDetail title={event.kind === 'model' ? '完整请求 · 模型配置与工具定义' : '搜索 HTTP 请求参数'} value={event.request}/>
      <JsonDetail title={event.kind === 'model' ? '模型输出与原始用量' : '工具返回结果 / 观察内容'} value={event.response}/>
      {!event.request && !event.response && !event.arguments && index === 0 && <span className="legacy-note">旧对话没有记录的明细无法补回，新对话会记录完整数据。</span>}
    </div></div>)}</div></div>;
}
function App() {
  const [chats, setChats] = useState(readChats), [activeId, setActiveId] = useState(() => chats[0].id);
  const [input, setInput] = useState(''), [busy, setBusy] = useState(false), [health, setHealth] = useState(null), [error, setError] = useState(''), [selectedTrace, setSelectedTrace] = useState(null), [mobileMenu, setMobileMenu] = useState(false), [password, setPassword] = useState('');
  const controller = useRef(null), bottom = useRef(null), inputRef = useRef(null), inFlight = useRef(false);
  const chat = chats.find(item => item.id === activeId) || chats[0];
  const traceMessage = chat.messages.find(message => message.id === selectedTrace);
  useEffect(() => { fetch('/api/health').then(res => res.json()).then(setHealth).catch(() => setError('无法连接后端服务，请检查是否已启动。')); return () => controller.current?.abort(); }, []);
  useEffect(() => { try { localStorage.setItem('seek-chats', JSON.stringify(chats.slice(0, 20))); } catch { setError('浏览器存储空间不足，本次对话无法保存。'); } }, [chats]);
  useEffect(() => { bottom.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }); }, [chat.messages]);
  function patchMessage(chatId, id, transform) { setChats(items => items.map(item => item.id === chatId ? { ...item, messages: item.messages.map(message => message.id === id ? transform(message) : message) } : item)); }
  function newChat() { if (busy) return; const next = emptyChat(); setChats(items => [next, ...items].slice(0, 20)); setActiveId(next.id); setSelectedTrace(null); setInput(''); setError(''); setMobileMenu(false); inputRef.current?.focus(); }
  function deleteChat(id) { if (busy || !window.confirm('删除这段对话及其调用轨迹？')) return; const next = chats.filter(item => item.id !== id); if (!next.length) next.push(emptyChat()); setChats(next); if (activeId === id) setActiveId(next[0].id); setSelectedTrace(null); }
  async function send(event) {
    event?.preventDefault(); const text = input.trim(); if (!text || inFlight.current || text.length > 4000) return;
    inFlight.current = true; setBusy(true); setInput(''); setError('');
    const chatId = chat.id, id = uid(), user = { id: uid(), role: 'user', content: text };
    const assistant = { id, role: 'assistant', content: '', trace: [], sources: [], stats: {}, status: 'running' };
    // Only completed answer text enters model history; never replay trace or tool internals.
    const previous = [];
    for (let i = 0; i < chat.messages.length - 1; i += 2) { const u = chat.messages[i], a = chat.messages[i + 1]; if (u?.role === 'user' && a?.role === 'assistant' && ['completed', 'limited'].includes(a.status) && a.content.length <= 8000) previous.push({ role: 'user', content: u.content }, { role: 'assistant', content: a.content }); }
    const history = previous.slice(-10);
    while (history.reduce((sum, item) => sum + item.content.length, text.length) > 35000) history.splice(0, 2);
    setChats(items => items.map(item => item.id === chatId ? { ...item, title: item.messages.length ? item.title : text.slice(0, 20), messages: [...item.messages, user, assistant] } : item));
    setSelectedTrace(id); const abort = new AbortController(); controller.current = abort;
    let done = false;
    try {
      const response = await fetch('/api/chat', { method: 'POST', headers: { 'Content-Type': 'application/json', ...(password ? { Authorization: `Bearer ${password}` } : {}) }, body: JSON.stringify({ messages: [...history, { role: 'user', content: text }] }), signal: abort.signal });
      if (!response.ok) throw new Error((await response.json()).error || '请求失败');
      const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = '';
      function processLine(line) {
        if (!line.trim()) return; const data = JSON.parse(line);
        if (data.type === 'error') throw new Error(data.error);
        if (data.type === 'done') done = true;
        patchMessage(chatId, id, message => {
          if (data.type === 'trace') { const trace = [...message.trace], index = trace.findIndex(item => item.id === data.event.id); if (index < 0) trace.push(data.event); else trace[index] = data.event; return { ...message, trace, stats: data.stats }; }
          if (data.type === 'sources') return { ...message, sources: data.sources, stats: data.stats };
          if (data.type === 'done') return { ...message, content: data.answer, sources: data.sources, stats: data.stats, status: data.status, guard: data.guard };
          return message;
        });
      }
      while (true) { const chunk = await reader.read(); if (chunk.done) break; buffer += decoder.decode(chunk.value, { stream: true }); let index; while ((index = buffer.indexOf('\n')) >= 0) { processLine(buffer.slice(0, index)); buffer = buffer.slice(index + 1); } }
      buffer += decoder.decode(); if (buffer.trim()) processLine(buffer); if (!done) throw new Error('连接中断，未收到完整回答');
    } catch (err) {
      if (!done) patchMessage(chatId, id, message => ({ ...message, status: abort.signal.aborted ? 'cancelled' : 'error', content: abort.signal.aborted ? '已停止本轮生成。' : `本轮未完成：${err.message}`, trace: message.trace.map(item => item.status === 'running' ? { ...item, status: 'failed', detail: abort.signal.aborted ? '用户停止' : '连接中断' } : item) }));
    } finally { setBusy(false); inFlight.current = false; controller.current = null; inputRef.current?.focus(); }
  }
  const linkComponents = { a: ({ node, ...props }) => <a {...props} target="_blank" rel="noopener noreferrer"/> };
  return <div className="app-shell">
    {mobileMenu && <button className="scrim" aria-label="关闭侧栏" onClick={() => setMobileMenu(false)}/>}
    <aside className={`sidebar ${mobileMenu ? 'open' : ''}`}><a className="brand" href="#" onClick={event => event.preventDefault()}><span className="brand-mark"><Icon name="spark" size={24}/></span>寻知<span className="brand-en">SEEK</span></a><button className="new-chat" onClick={newChat} disabled={busy}><Icon name="plus"/>开启新对话<span>↗</span></button><div className="sidebar-label">最近对话</div><nav aria-label="对话历史">{chats.map(item => <div className={`history-row ${chat.id === item.id ? 'active' : ''}`} key={item.id}><button disabled={busy} onClick={() => { setActiveId(item.id); setSelectedTrace(null); setMobileMenu(false); }}><Icon name="chat" size={17}/><span>{item.title}</span></button><button className="delete" aria-label={`删除${item.title}`} disabled={busy} onClick={() => deleteChat(item.id)}><Icon name="trash" size={14}/></button></div>)}</nav><div className="sidebar-bottom"><div className="local-note"><Icon name="clock" size={17}/><span>对话仅保存在当前浏览器<br/><small>最多保留最近 20 个对话</small></span></div><div className="profile"><span className="avatar">访</span><div>访客用户<small>探索，让知识更近一步</small></div><span className="online-dot"/></div></div></aside>
    <main><header className="topbar"><div><button className="icon-button mobile-only" aria-label="打开侧栏" onClick={() => setMobileMenu(true)}><Icon name="menu"/></button><span className="top-title">联网对话</span><span className="model-badge">{health?.model || 'DeepSeek'}</span></div><span className={`connection ${health?.configured ? 'ready' : ''}`}><i/>{health ? health.demo ? '离线演示模式' : health.configured ? '服务已就绪' : '等待配置 API Key' : '连接中'}</span></header>
    {health && !health.configured && <div className="notice">请在项目的 .env 文件中填写 DEEPSEEK_API_KEY 并重启后端。也可开启 DEMO_MODE 预览交互。</div>}
    {health?.authRequired && <div className="access-row"><label>访问口令 <input type="password" value={password} onChange={event => setPassword(event.target.value)} placeholder="输入服务端配置的访问口令" autoComplete="off"/></label></div>}
    {error && <div className="notice error" role="alert">{error}</div>}
    <div className="workspace"><section className="conversation">
      <div className={`message-scroll ${chat.messages.length ? '' : 'welcome-scroll'}`}>{!chat.messages.length ? <div className="welcome"><div className="welcome-emblem"><Icon name="spark" size={36}/></div><div className="eyebrow">YOUR CURIOUS COMPANION</div><h1>世界很大，<span>尽管问。</span></h1><p>从一个好奇开始，联网寻找有据可循的答案。</p><div className="suggestions">{prompts.map((prompt, index) => <button key={prompt} onClick={() => { setInput(prompt); inputRef.current?.focus(); }}><span className={`suggestion-icon tint-${index}`}><Icon name={['globe', 'spark', 'chat', 'clock'][index]}/></span><span>{prompt}</span><span className="suggestion-arrow">↗</span></button>)}</div><div className="welcome-features"><span><Icon name="globe" size={14}/>实时联网</span><span><Icon name="chat" size={14}/>来源可查</span><span><Icon name="clock" size={14}/>过程透明</span></div></div> : <div className="messages">{chat.messages.map(message => message.role === 'user' ? <div className="user-message" key={message.id}><div>{message.content}</div></div> : <article className="assistant-message" key={message.id}><span className="assistant-avatar"><Icon name="spark" size={21}/></span><div className="answer-body"><div className="answer-label">寻知 <span>{message.status === 'running' ? <><i className="loading-dot"/>正在探索</> : statusText[message.status]}</span></div>{message.status === 'running' ? <div className="thinking"><span className="spinner"/>{message.trace.at(-1)?.title || '正在连接服务…'}</div> : <div className="markdown"><Markdown remarkPlugins={[remarkGfm]} components={linkComponents}>{message.content}</Markdown></div>}{message.sources?.length > 0 && <details className="sources"><summary><Icon name="globe" size={15}/>参考来源 · {message.sources.length}</summary><div className="source-grid">{message.sources.map(source => <a href={source.url} target="_blank" rel="noopener noreferrer" key={source.id}><span>[{source.id}] {source.site || new URL(source.url).hostname}</span><strong>{source.title}</strong><p>{source.snippet}</p></a>)}</div></details>}<button className={`trace-button ${selectedTrace === message.id ? 'selected' : ''}`} onClick={() => setSelectedTrace(selectedTrace === message.id ? null : message.id)}><Icon name="clock" size={15}/><span>查看调用轨迹</span><span>模型 {message.stats?.modelCalls || 0} · 工具 {message.stats?.toolCalls || 0}</span><span>↗</span></button></div></article>)}</div>}<div ref={bottom}/></div>
      <div className="composer-area"><form className="composer" onSubmit={send}><textarea ref={inputRef} aria-label="输入问题" value={input} onChange={event => setInput(event.target.value)} placeholder="问点什么，让好奇发生…" maxLength={4000} rows={2} onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); send(); } }}/><div className="composer-bottom"><span className="search-chip"><Icon name="globe" size={15}/>联网搜索 <span className="chip-dot"/></span><span className="input-count">{input.length}/4000</span>{busy ? <button className="stop-button" type="button" onClick={() => controller.current?.abort()} aria-label="停止生成"><span/>停止</button> : <button className="send-button" type="submit" disabled={!input.trim() || health?.configured === false} aria-label="发送问题"><Icon name="arrow" size={21}/></button>}</div></form><div className="composer-footnote">内容由 AI 生成，请结合来源核实 <span>Enter 发送 · Shift + Enter 换行</span></div></div>
    </section>{traceMessage && <aside className="trace-panel"><div className="trace-header"><div><span className="eyebrow">EXECUTION TRACE</span><h2>Agent 执行详情</h2></div><button className="icon-button" aria-label="关闭轨迹" onClick={() => setSelectedTrace(null)}><Icon name="close" size={18}/></button></div><div className="trace-status"><i className={traceMessage.status === 'running' ? 'loading-dot' : ''}/>{traceMessage.status === 'running' ? '任务进行中' : statusText[traceMessage.status]}<span>单轮执行记录</span></div><Trace key={traceMessage.id} message={traceMessage}/><div className="limits"><Icon name="spark" size={16}/><div>有边界的探索<p>模型最多 {health?.limits?.model || 4} 次 · 工具最多 {health?.limits?.tool || 3} 次<br/>总时长上限 {(health?.limits?.timeoutMs || 90000) / 1000} 秒<br/>模型和搜索请求次数均包含重试。</p></div></div></aside>}</div></main>
  </div>;
}
createRoot(document.getElementById('root')).render(<App/>);
